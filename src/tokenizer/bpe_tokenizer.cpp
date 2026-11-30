#include "tekom/tokenizer/bpe_tokenizer.h"
#include "tekom/tokenizer/unicode_classes.h"
#include <algorithm>
#include <queue>
#include <stdexcept>

namespace tekom {

// ---------------------------------------------------------------------------
// GPT-2 byte <-> unicode tables
// ---------------------------------------------------------------------------
// Canonical table shared by openai/gpt-2 encoder.py, huggingface/tokenizers
// (bytes_char) and llama.cpp's byte-level BPE:
//   - '!'..'~' (0x21..0x7E), 0xA1..0xAC, 0xAE..0xFF map to themselves
//   - the remaining 68 bytes (incl. 0x7F) map to U+0100..U+0143 in ascending
//     byte order (space 0x20 -> U+0120 'Ġ', newline 0x0A -> U+010A 'Ċ',
//     0xAD soft hyphen -> U+0143)
const std::array<uint32_t, 256>& BPETokenizer::byte_table() {
    static const std::array<uint32_t, 256> t = [] {
        std::array<uint32_t, 256> tbl{};
        std::vector<bool> mapped(256, false);
        auto mark = [&](int b) {
            tbl[static_cast<size_t>(b)] = static_cast<uint32_t>(b);
            mapped[static_cast<size_t>(b)] = true;
        };
        for (int b = 0x21; b <= 0x7E; b++) mark(b);
        for (int b = 0xA1; b <= 0xAC; b++) mark(b);
        for (int b = 0xAE; b <= 0xFF; b++) mark(b);
        uint32_t n = 0;
        for (int b = 0; b < 256; b++) {
            if (!mapped[static_cast<size_t>(b)]) {
                tbl[static_cast<size_t>(b)] = 256 + n++;
            }
        }
        return tbl;
    }();
    return t;
}

const std::array<uint16_t, 512>& BPETokenizer::byte_inverse() {
    static const std::array<uint16_t, 512> t = [] {
        std::array<uint16_t, 512> tbl{};
        tbl.fill(0xFFFF);
        const auto& bt = byte_table();
        for (int b = 0; b < 256; b++) {
            tbl[bt[static_cast<size_t>(b)]] = static_cast<uint16_t>(b);
        }
        return tbl;
    }();
    return t;
}
// Unicode character classification for the LLAMA3 pretokenizer regex
// (\p{L}, \p{N}, \s). Full Unicode tables, generated -- see
// unicode_classes.h/.cpp. Kept as member functions for the public API
// and tests.
bool BPETokenizer::is_letter_cp(uint32_t cp) { return unicode::is_letter(cp); }
bool BPETokenizer::is_number_cp(uint32_t cp) { return unicode::is_number(cp); }
bool BPETokenizer::is_space_cp(uint32_t cp) { return unicode::is_space(cp); }

// ---------------------------------------------------------------------------
// UTF-8 helpers
// ---------------------------------------------------------------------------
namespace {

/// Decode one code point at s[i]; advances i by the sequence length.
/// Invalid bytes decode to U+FFFD and advance by 1.
uint32_t utf8_next(const std::string& s, size_t& i) {
    const auto* p = reinterpret_cast<const unsigned char*>(s.data()) + i;
    const size_t n = s.size();
    const unsigned char b0 = p[0];
    if (b0 < 0x80) { i += 1; return b0; }
    if ((b0 & 0xE0) == 0xC0) {
        if (i + 1 < n && (p[1] & 0xC0) == 0x80) {
            i += 2;
            uint32_t cp = (static_cast<uint32_t>(b0) & 0x1F) << 6 |
                          static_cast<uint32_t>(p[1] & 0x3F);
            return (cp >= 0x80) ? cp : 0xFFFD;
        }
        i += 1; return 0xFFFD;
    }
    if ((b0 & 0xF0) == 0xE0) {
        if (i + 2 < n && (p[1] & 0xC0) == 0x80 && (p[2] & 0xC0) == 0x80) {
            i += 3;
            uint32_t cp = (static_cast<uint32_t>(b0) & 0x0F) << 12 |
                          static_cast<uint32_t>(p[1] & 0x3F) << 6 |
                          static_cast<uint32_t>(p[2] & 0x3F);
            return (cp >= 0x800) ? cp : 0xFFFD;
        }
        i += 1; return 0xFFFD;
    }
    if ((b0 & 0xF8) == 0xF0) {
        if (i + 3 < n && (p[1] & 0xC0) == 0x80 && (p[2] & 0xC0) == 0x80 &&
            (p[3] & 0xC0) == 0x80) {
            i += 4;
            uint32_t cp = (static_cast<uint32_t>(b0) & 0x07) << 18 |
                          static_cast<uint32_t>(p[1] & 0x3F) << 12 |
                          static_cast<uint32_t>(p[2] & 0x3F) << 6 |
                          static_cast<uint32_t>(p[3] & 0x3F);
            return (cp >= 0x10000 && cp <= 0x10FFFF) ? cp : 0xFFFD;
        }
        i += 1; return 0xFFFD;
    }
    i += 1; return 0xFFFD;
}

void utf8_push(std::string& out, uint32_t cp) {
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

} // namespace

// ---------------------------------------------------------------------------
// Constructor
// ---------------------------------------------------------------------------

BPETokenizer::BPETokenizer(
    std::unordered_map<std::string, uint32_t> vocab,
    std::vector<std::pair<std::string, std::string>> merges,
    uint32_t unk_token_id,
    uint32_t /*end_of_word_token*/,  // reserved, unused by byte-level BPE
    bool add_bos,
    BPEOptions opts
) : vocab_(std::move(vocab)),
    unk_token_id_(unk_token_id),
    add_bos_(add_bos),
    ignore_merges_(opts.ignore_merges),
    hf_mode_(opts.hf_mode),
    byte_fallback_(opts.byte_fallback),
    hf_unk_id_(opts.hf_unk_id),
    decode_join_space_(opts.decode_join_space),
    bos_id_(opts.bos_id),
    pre_tokenizer_(std::move(opts.pre_tokenizer)),
    raw_utf8_(opts.raw_utf8) {
    if (vocab_.empty()) {
        throw std::runtime_error("BPETokenizer: vocabulary is empty");
    }

    // The legacy (embedded-GGUF) path is byte-level BPE: every vocab piece must
    // be made of GPT-2 byte characters only. Reject a non-byte-level vocab at
    // load time instead of silently mis-decoding it later. The HF path may
    // carry non-byte-level vocabs (that is its job), so the check is off there;
    // the SPM-style raw-UTF-8 mode is raw UTF-8 by design, same exemption.
    if (!hf_mode_ && !raw_utf8_) {
        for (const auto& kv : vocab_) {
            size_t p = 0;
            while (p < kv.first.size()) {
                size_t q = p;
                const uint32_t cp = utf8_next(kv.first, q);
                if (cp >= 512 || byte_inverse()[cp] == 0xFFFF) {
                    throw std::runtime_error(
                        "BPETokenizer: vocab entry is not byte-level: " + kv.first);
                }
                p = q;
            }
        }
    }

    // merge rank: concatenated pair -> priority
    merge_rank_.reserve(merges.size());
    for (size_t i = 0; i < merges.size(); i++) {
        const std::string& a = merges[i].first;
        const std::string& b = merges[i].second;
        // No vocabulary filter: llama.cpp ranks every merge entry, and the
        // sides are usually intermediate pieces that need not be standalone
        // tokens (the few results missing from the vocab — e.g. LaTeX
        // escapes — can never be final pieces, so they are harmless).
        std::string ab = a;
        ab.append(b);
        merge_rank_[std::move(ab)] = i;
    }

    // inverse vocab for decode (base + added tokens)
    size_t max_id = 0;
    for (const auto& kv : vocab_) {
        if (kv.second + 1 > max_id) max_id = kv.second + 1;
    }
    for (const auto& at : opts.added_tokens) {
        if (at.id + 1 > max_id) max_id = static_cast<size_t>(at.id) + 1;
        if (at.special) special_ids_.insert(at.id);
    }
    inv_vocab_.resize(max_id);
    for (const auto& kv : vocab_) {
        inv_vocab_[kv.second] = kv.first;
    }
    for (const auto& at : opts.added_tokens) {
        inv_vocab_[at.id] = at.content;  // added tokens override base on id
    }

    // vocab_size: legacy = base vocab count (unchanged); HF = max id + 1
    // including specials (pinned: max(base max id, max special id) + 1).
    if (opts.added_tokens.empty()) {
        vocab_size_ = vocab_.size();
    } else {
        vocab_size_ = max_id;
    }

    // added-token trie (code points), for the leftmost-longest encode scan.
    // Terminals index into added_tokens_, which carries the EFFECTIVE encode
    // id: pinned (tokenizers BPE add_tokens) — content already in the model's
    // vocab in its byte-encoded form (gpt2: "\n" -> "Ċ" -> id 198, not the
    // declared 50256) reuses the vocab id. The declared id stays valid for
    // decode (inv_vocab_ / special_ids_ above keep it).
    if (!opts.added_tokens.empty()) {
        added_tokens_.reserve(opts.added_tokens.size());
        for (const auto& at : opts.added_tokens) {
            added_tokens_.push_back(at);
            // raw_utf8 mode: content is raw UTF-8 (no byte encoding), so the
            // vocab lookup is on the content as-is.
            const std::string enc = raw_utf8_ ? at.content : chars_to_bytes(at.content);
            const auto vit = vocab_.find(enc);
            if (vit != vocab_.end()) added_tokens_.back().id = vit->second;
        }
        // Shared leftmost-longest scan machinery (see added_token_scan.h).
        added_specs_.reserve(added_tokens_.size());
        for (const auto& at : added_tokens_) {
            AddedTokenSpec spec;
            spec.content = at.content;
            spec.id = at.id;
            spec.special = at.special;
            spec.single_word = at.single_word;
            spec.lstrip = at.lstrip;
            spec.rstrip = at.rstrip;
            added_specs_.push_back(std::move(spec));
        }
        added_trie_ = build_added_token_trie(added_specs_);
    }
}

// ---------------------------------------------------------------------------
// GPT-2 byte encoding / decoding
// ---------------------------------------------------------------------------

std::string BPETokenizer::chars_to_bytes(const std::string& s) {
    static const auto& tbl = byte_table();
    std::string out;
    out.reserve(s.size() * 2);
    // The GPT-2 byte encoder maps each raw UTF-8 byte of the input to one
    // byte-table character (no UTF-8 decoding involved).
    for (size_t j = 0; j < s.size(); j++) {
        utf8_push(out, tbl[static_cast<size_t>(static_cast<unsigned char>(s[j]))]);
    }
    return out;
}

// Decode raw UTF-8 bytes to a string, mapping invalid sequences to U+FFFD
// (the from_utf8_lossy step of huggingface/tokenizers' decode chain).
std::string lossy_decode_bytes(const unsigned char* data, size_t n) {
    std::string out;
    out.reserve(n);
    for (size_t k = 0; k < n;) {
        const unsigned char b0 = data[k];
        if (b0 < 0x80) {
            out.push_back(static_cast<char>(b0));
            k += 1;
            continue;
        }
        int len = (b0 & 0xE0) == 0xC0 ? 2 : (b0 & 0xF0) == 0xE0 ? 3 : (b0 & 0xF8) == 0xF0 ? 4 : 0;
        if (len == 0 || k + static_cast<size_t>(len) > n) {
            utf8_push(out, 0xFFFD);
            k += 1;
            continue;
        }
        uint32_t cp = b0;
        bool ok = true;
        const uint32_t lo = (len == 2) ? 0x80 : (len == 3) ? 0x800 : 0x10000;
        cp &= static_cast<uint32_t>((len == 2) ? 0x1F : (len == 3) ? 0x0F : 0x07);
        cp <<= static_cast<unsigned>(6 * (len - 1));
        for (size_t t = 1; t < static_cast<size_t>(len); t++) {
            const unsigned char bt = data[k + t];
            if ((bt & 0xC0) != 0x80) { ok = false; break; }
            cp |= static_cast<uint32_t>(bt & 0x3F) <<
                  static_cast<unsigned>(6 * (len - 1 - static_cast<int>(t)));
        }
        // Surrogates (D800..DFFF) are only reachable via a 3-byte sequence
        // and are invalid UTF-8 (Python: errors='replace'). 4-byte code
        // points are always >= 0x10000, so a blanket `cp < 0xD800` test
        // would reject every emoji.
        if (ok && cp >= lo && cp <= 0x10FFFF &&
            !(cp >= 0xD800 && cp <= 0xDFFF)) {
            utf8_push(out, cp);
        } else {
            utf8_push(out, 0xFFFD);
        }
        k += static_cast<size_t>(len);
    }
    return out;
}

std::string BPETokenizer::bytes_to_chars(const std::string& bytes) {
    static const auto& tbl = byte_inverse();
    std::vector<unsigned char> buf;
    buf.reserve(bytes.size());
    size_t i = 0;
    const size_t n = bytes.size();
    while (i < n) {
        uint32_t cp = utf8_next(bytes, i);
        if (cp < 512) {
            uint16_t b = tbl[cp];
            if (b != 0xFFFF) buf.push_back(static_cast<unsigned char>(b));
        }
    }
    return lossy_decode_bytes(buf.data(), buf.size());
}

// ---------------------------------------------------------------------------
// LLAMA3 pretokenizer (hand-written, leftmost-first alternation)
// ---------------------------------------------------------------------------

std::vector<std::string> BPETokenizer::pretokenize(const std::string& text) const {
    std::vector<std::string> pieces;
    const size_t n = text.size();

    // "check before advance" consumer: extends [from, to) while the class
    // holds; to points just past the last consumed code point.
    auto extend_while = [&](size_t from, const auto& cls, int max_count = -1) {
        size_t to = from;
        int count = 0;
        while ((max_count < 0 || count < max_count) && to < n) {
            size_t tn = to;
            const uint32_t cp = utf8_next(text, tn);
            if (!cls(cp)) break;
            to = tn;
            count++;
        }
        return to;
    };

    const auto punct_cls = [](uint32_t cp) {
        return !is_space_cp(cp) && !is_letter_cp(cp) && !is_number_cp(cp);
    };

    size_t i = 0;
    while (i < n) {
        // Peek up to three code points, tracking the end offset of each:
        //   j0 = end of c0, j1 = end of c1, j2 = end of c2
        size_t j0 = i;
        uint32_t c0 = utf8_next(text, j0);
        size_t j1 = j0;
        uint32_t c1 = (j0 < n) ? utf8_next(text, j1) : 0;
        size_t j2 = j1;
        uint32_t c2 = (j1 < n) ? utf8_next(text, j2) : 0;

        auto emit = [&](size_t from, size_t to) {
            pieces.push_back(text.substr(from, to - from));
            i = to;
        };

        // Alt 1: contractions  's 't 're 've 'm 'll 'd (2nd/3rd char either case)
        if (c0 == '\'' && c1) {
            const bool two = (c1 == 's' || c1 == 'S' || c1 == 't' || c1 == 'T' ||
                              c1 == 'm' || c1 == 'M' || c1 == 'd' || c1 == 'D');
            const bool three_e = (c1 == 'r' || c1 == 'R' || c1 == 'v' || c1 == 'V') &&
                                 (c2 == 'e' || c2 == 'E');
            const bool three_ll = (c1 == 'l' || c1 == 'L') && (c2 == 'l' || c2 == 'L');
            if (two) { emit(i, j1); continue; }
            if (three_e || three_ll) { emit(i, j2); continue; }
        }

        // Alt 2: [^\r\n\p{L}\p{N}]?\p{L}+  (optional prefix char, then letters)
        {
            const bool prefix_ok = c0 != '\r' && c0 != '\n' &&
                                   !is_letter_cp(c0) && !is_number_cp(c0);
            if (prefix_ok && is_letter_cp(c1)) {
                // prefix = c0, body starts at c1
                emit(i, extend_while(j0, is_letter_cp));
                continue;
            }
            if (is_letter_cp(c0)) {
                emit(i, extend_while(i, is_letter_cp));
                continue;
            }
        }

        // Alt 3: \p{N}{1,3}
        if (is_number_cp(c0)) {
            emit(i, extend_while(i, is_number_cp, 3));
            continue;
        }

        // Alt 4:  ?[^\s\p{L}\p{N}]+[\r\n]*
        {
            bool matched = false;
            if (c0 == ' ') {
                // leading space only counts if a punctuation char follows
                if (c1 && punct_cls(c1)) {
                    size_t j = extend_while(j0, punct_cls);
                    j = extend_while(j, [](uint32_t cp) {
                        return cp == '\r' || cp == '\n';
                    });
                    emit(i, j);
                    matched = true;
                }
            } else if (punct_cls(c0)) {
                size_t j = extend_while(i, punct_cls);
                j = extend_while(j, [](uint32_t cp) {
                    return cp == '\r' || cp == '\n';
                });
                emit(i, j);
                matched = true;
            }
            if (matched) continue;
        }

        // Alt 5/6/7: \s*[\r\n]+  /  \s+(?!\S)  /  \s+
        if (is_space_cp(c0)) {
            // Maximal whitespace run [i, wend); remember where its last
            // character starts (needed for the backtracking case) and how
            // many code points it contains.
            size_t wend = i;
            size_t last_char_start = i;
            size_t wcount = 0;
            for (size_t k = i; k < n;) {
                size_t kn = k;
                const uint32_t cp = utf8_next(text, kn);
                if (!is_space_cp(cp)) break;
                last_char_start = k;
                ++wcount;
                k = kn;
                wend = k;
            }
            // \s*[\r\n]+: if the run contains a line break, the match ends at
            // the last one
            size_t last_nl = 0;
            bool has_nl = false;
            for (size_t k = i; k < wend;) {
                size_t kn = k;
                const uint32_t cp = utf8_next(text, kn);
                if (cp == '\r' || cp == '\n') { last_nl = kn; has_nl = true; }
                k = kn;
            }
            if (has_nl) {
                emit(i, last_nl);
            } else if (wend == n) {
                // \s+(?!\S) at end of text: whole run
                emit(i, wend);
            } else if (wcount >= 2) {
                // \s+(?!\S) mid-text: the greedy run is followed by a
                // non-space, so the lookahead fails and the match gives back
                // exactly one whitespace char (regex backtracking). That char
                // then re-joins the next piece (e.g. as the " " prefix of alt 2
                // or the leading space of alt 4).
                emit(i, last_char_start);
            } else {
                // Single-char run: \s+(?!\S) cannot backtrack below one
                // character, so it fails and \s+ (alt 7) consumes it.
                emit(i, wend);
            }
            continue;
        }

        // Fallback: should be unreachable; consume one char to make progress
        emit(i, j0);
    }
    return pieces;
}

// ---------------------------------------------------------------------------
// BPE merge
// ---------------------------------------------------------------------------

std::vector<uint32_t> BPETokenizer::bpe_merge(const std::string& s) const {
    // Split into byte-level characters (UTF-8 code points)
    std::vector<std::string> cur;
    cur.reserve(s.size());
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        size_t j = i;
        utf8_next(s, j);
        cur.push_back(s.substr(i, j - i));
        i = j;
    }

    if (cur.size() > 1) {
        // Deterministic min-heap merge (replaces the O(n^2) per-step linear
        // rescan). Heap key = (rank, origin), origin = index of the LEFT
        // piece in the initial char array. Origins are strictly increasing
        // along the list, so equal ranks resolve leftmost — exactly what the
        // rescan did. (Well-formed BPE assigns a unique rank to every pair,
        // so the tie-break is determinism insurance, not semantics.)
        // Pieces live in a stable node pool (doubly linked, never freed
        // during the call: indices in an index-based heap go stale when
        // erases shift pieces left). Entries are lazily invalidated by node
        // version counters: an entry is stale once either side changed or
        // the two nodes are no longer adjacent. Only the two pairs adjacent
        // to a merge are re-pushed, so the heap's LIVE entries are always
        // exactly the set of rankable adjacent pairs and the popped winner
        // matches the rescan's choice.
        struct Node {
            std::string s;
            uint32_t ver = 0;
            size_t origin = 0;
            Node* prev = nullptr;
            Node* next = nullptr;
            bool alive = true;
        };
        std::vector<Node> pool(cur.size());
        for (size_t k = 0; k < pool.size(); k++) {
            pool[k].s = std::move(cur[k]);
            pool[k].origin = k;
            if (k > 0) pool[k].prev = &pool[k - 1];
            if (k + 1 < pool.size()) pool[k].next = &pool[k + 1];
        }
        struct Entry {
            size_t rank;
            size_t origin;
            Node* l;
            Node* r;
            uint32_t lv;
            uint32_t rv;
        };
        auto better = [](const Entry& a, const Entry& b) {
            if (a.rank != b.rank) return a.rank > b.rank;  // min-heap on rank
            return a.origin > b.origin;                    // then leftmost
        };
        std::priority_queue<Entry, std::vector<Entry>, decltype(better)> pq(
            better);
        auto push = [&](Node* l) {
            Node* r = l->next;
            if (!r) return;
            std::string pair = l->s;
            pair.append(r->s);
            auto it = merge_rank_.find(pair);
            if (it == merge_rank_.end()) return;
            pq.push(Entry{it->second, l->origin, l, r, l->ver, r->ver});
        };
        for (Node* l = &pool[0]; l->next; l = l->next) push(l);
        while (!pq.empty()) {
            Entry e = pq.top();
            pq.pop();
            if (!e.l->alive || !e.r->alive || e.l->next != e.r ||
                e.l->ver != e.lv || e.r->ver != e.rv) {
                continue;  // stale: a side was merged since this push
            }
            e.l->s.append(e.r->s);
            e.l->ver++;
            e.r->alive = false;
            e.r->ver++;
            if (e.r->next) e.r->next->prev = e.l;
            e.l->next = e.r->next;
            if (e.l->prev) push(e.l->prev);  // pair (prev, l)
            push(e.l);                       // pair (l, next)
        }
        // Collect the final pieces by walking the live list (the pieces
        // were moved into the pool above). pool[0] (the original head)
        // can never die — a node dies only as a merge's RIGHT side — so
        // its next-chain is exactly the live pieces.
        std::vector<uint32_t> ids;
        ids.reserve(cur.size());
        for (Node* p = &pool[0]; p; p = p->next) {
            append_piece_ids(p->s, ids);
        }
        return ids;
    }

    std::vector<uint32_t> ids;
    ids.reserve(cur.size());
    for (const auto& piece : cur) {
        append_piece_ids(piece, ids);
    }
    return ids;
}

void BPETokenizer::append_piece_ids(const std::string& piece,
                                    std::vector<uint32_t>& ids) const {
    auto it = vocab_.find(piece);
    if (it != vocab_.end()) {
        ids.push_back(it->second);
        return;
    }
    if (!hf_mode_) {
        // Legacy path (llama.cpp): one UNK per missing piece.
        ids.push_back(unk_token_id_);
        return;
    }
    // Pinned 0.22.2 merge_word: a missing piece resolves per CHAR (the
    // reference resolves each char before merging; on files the reference
    // accepts — merge results must be in the vocab — the per-char result is
    // ID-identical). continuing_subword_prefix / end_of_word_suffix are
    // null or empty in every real file (the parser rejects non-empty).
    for (size_t i = 0; i < piece.size();) {
        size_t j = i;
        utf8_next(piece, j);
        const std::string ch = piece.substr(i, j - i);
        const auto c = vocab_.find(ch);
        if (c != vocab_.end()) {
            ids.push_back(c->second);
            i = j;
            continue;
        }
        if (byte_fallback_) {
            // Each UTF-8 byte of the char -> <0xXX> (UPPERCASE hex); all or
            // nothing per char (pinned: U+010A -> <0xC4><0x8A>).
            static const char kHex[] = "0123456789ABCDEF";
            bool all = true;
            std::vector<uint32_t> byte_ids;
            byte_ids.reserve(j - i);
            for (size_t k = i; k < j; ++k) {
                const unsigned char b = static_cast<unsigned char>(piece[k]);
                const std::string bt =
                    std::string("<0x") + kHex[b >> 4] + kHex[b & 0xF] + ">";
                const auto bi = vocab_.find(bt);
                if (bi == vocab_.end()) {
                    all = false;
                    break;
                }
                byte_ids.push_back(bi->second);
            }
            if (all) {
                ids.insert(ids.end(), byte_ids.begin(), byte_ids.end());
                i = j;
                continue;
            }
        }
        if (hf_unk_id_) {
            ids.push_back(*hf_unk_id_);
        }
        // no unk_token: the char is silently dropped (pinned).
        i = j;
    }
}

// ---------------------------------------------------------------------------
// encode / decode
// ---------------------------------------------------------------------------

std::vector<uint32_t> BPETokenizer::encode_piece(const std::string& piece) const {
    std::vector<uint32_t> ids;
    // Pluggable pre-tokenizer (HF `pre_tokenizer`), else the built-in
    // LLAMA3 scanner (legacy path).
    std::vector<std::string> pieces =
        pre_tokenizer_ ? pre_tokenizer_(piece) : pretokenize(piece);
    for (const auto& p : pieces) {
        if (p.empty()) continue;
        const std::string enc = raw_utf8_ ? p : chars_to_bytes(p);
        if (ignore_merges_) {
            // Legacy fast path: a whole piece in the vocab is emitted as-is.
            auto it = vocab_.find(enc);
            if (it != vocab_.end()) {
                ids.push_back(it->second);
                continue;
            }
        } else if (raw_utf8_ &&
                   p.find_first_not_of('\n') == std::string::npos) {
            // gemma4/MMBERT pre-type: a newline-only word is emitted as-is
            // when it is a single vocab entry (llama.cpp PR/21343).
            auto it = vocab_.find(enc);
            if (it != vocab_.end()) {
                ids.push_back(it->second);
                continue;
            }
        }
        // HF (ignore_merges=false): always run the merge loop, even when the
        // whole piece is in the vocab (pinned tokenizers v0.22.2 semantics).
        std::vector<uint32_t> merged = bpe_merge(enc);
        ids.insert(ids.end(), merged.begin(), merged.end());
    }
    return ids;
}

void BPETokenizer::encode_added_scan(const std::string& text,
                                     std::vector<uint32_t>& ids) const {
    // Shared leftmost-longest added-token scan (pinned v0.22.2 semantics;
    // see added_token_scan.h): gaps go to the pre-tokenizer + merge loop.
    added_token_scan(text, added_specs_, added_trie_,
                     [this](const std::string& gap) {
                         return encode_piece(gap);
                     },
                     ids);
}

std::vector<uint32_t> BPETokenizer::encode(const std::string& text) const {
    std::vector<uint32_t> ids;
    if (add_bos_) {
        // GGUF path: the BOS id comes from the metadata (may be 0, e.g.
        // MiniCPM5 where "<s>" is token 0 and add_bos is false anyway).
        if (bos_id_) {
            ids.push_back(*bos_id_);
        } else {
            // Convention for byte-level BPE models: BOS is the "<s>" token
            auto it = vocab_.find("<s>");
            if (it != vocab_.end()) ids.push_back(it->second);
        }
    }
    if (text.empty()) return ids;

    if (added_trie_.empty()) {
        // Legacy path: no added tokens — the whole text is one piece;
        // encode_piece applies the pre-tokenizer itself (exactly the
        // legacy pretokenize → byte-encode → vocab/merge loop).
        std::vector<uint32_t> piece_ids = encode_piece(text);
        ids.insert(ids.end(), piece_ids.begin(), piece_ids.end());
        return ids;
    }
    // HF path: added-token scan over the full text, gaps through the
    // pre-tokenizer (pinned pipeline order).
    encode_added_scan(text, ids);
    return ids;
}

std::string BPETokenizer::decode(const std::vector<uint32_t>& tokens) const {
    return decode(tokens, false);
}

std::string BPETokenizer::decode(const std::vector<uint32_t>& tokens,
                                 bool skip_special_tokens) const {
    if (decode_join_space_) {
        // No decoder in the HF file: the 0.22.2 default is to join the
        // token strings with " " (oracle-verified).
        std::string out;
        bool first = true;
        for (uint32_t id : tokens) {
            if (id >= inv_vocab_.size()) continue;
            const std::string& tok = inv_vocab_[id];
            if (tok.empty()) continue;
            if (skip_special_tokens && special_ids_.count(id)) continue;
            if (!first) out += " ";
            out += tok;
            first = false;
        }
        return out;
    }
    if (raw_utf8_) {
        // SPM-style raw-UTF-8 decode: concatenate the token strings raw,
        // re-escaping U+2581 (▁) as a plain space (llama.cpp
        // llama_unescape_whitespace). Special-token contents are skipped by
        // the shared per-token rule.
        std::string out;
        for (uint32_t id : tokens) {
            if (id >= inv_vocab_.size()) continue;
            const std::string& tok = inv_vocab_[id];
            if (tok.empty()) continue;
            if (skip_special_tokens && special_ids_.count(id)) continue;
            // Unescape ▁ -> ' ' (literal, left-to-right).
            size_t pos = 0;
            std::string piece;
            static const std::string kSpmSpace = "\xE2\x96\x81";
            size_t last = 0;
            while ((pos = tok.find(kSpmSpace, last)) != std::string::npos) {
                piece.append(tok, last, pos - last);
                piece.push_back(' ');
                last = pos + kSpmSpace.size();
            }
            piece.append(tok, last);
            out.append(piece);
        }
        return out;
    }
    // Pinned ByteLevel decode_chain: per token string — every char in the
    // GPT-2 byte table -> map each to its byte; otherwise the token's raw
    // UTF-8 bytes (this is how special tokens such as the control-byte
    // e-o-f round-trip). Concatenate, then lossy UTF-8 decode. The decoder
    // `add_prefix_space` option is ignored (oracle-verified).
    std::string bytes;
    bytes.reserve(tokens.size() * 4);
    for (uint32_t id : tokens) {
        decode_token_bytes(id, skip_special_tokens, bytes);
    }
    return lossy_decode_bytes(reinterpret_cast<const unsigned char*>(bytes.data()),
                              bytes.size());
}

void BPETokenizer::decode_token_bytes(uint32_t id, bool skip_special_tokens,
                                      std::string& out) const {
    if (id >= inv_vocab_.size()) return;
    const std::string& tok = inv_vocab_[id];
    if (tok.empty()) return;
    if (skip_special_tokens && special_ids_.count(id)) return;
    static const auto& tbl = byte_inverse();
    size_t i = 0;
    bool all_byte_chars = true;
    while (i < tok.size()) {
        size_t n = i;
        const uint32_t cp = utf8_next(tok, n);
        i = n;
        if (cp >= 512 || tbl[cp] == 0xFFFF) {
            all_byte_chars = false;
            break;
        }
    }
    if (all_byte_chars) {
        i = 0;
        while (i < tok.size()) {
            size_t n = i;
            const uint32_t cp = utf8_next(tok, n);
            i = n;
            out.push_back(static_cast<char>(static_cast<unsigned char>(tbl[cp])));
        }
    } else {
        out += tok;
    }
}

} // namespace tekom
