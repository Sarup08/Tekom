#include "tekom/tokenizer/bpe_tokenizer.h"
#include "tekom/tokenizer/unicode_classes.h"
#include "tekom/tokenizer/utf8.h"
#include <algorithm>
#include <stdexcept>

namespace tekom {

// ---------------------------------------------------------------------------
// GPT-2 byte <-> unicode tables
// ---------------------------------------------------------------------------
// Canonical table shared by openai/gpt-2 encoder.py, huggingface/tokenizers
// (bytes_char) and llama.cpp's byte-level BPE:
//   - '!'..'~' (0x21..0x7E), 0xA1..0xAC, 0xAE..0xFF map to themselves
//   - the remaining 67 bytes map to U+0100..U+0142 in ascending byte order
//     (space 0x20 -> U+0120 'Ġ', newline 0x0A -> U+010A 'Ċ')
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

/// Lenient wrapper over tekom::utf8_decode: always advances i by at least
/// one byte and maps invalid sequences to U+FFFD, so the pretokenizer makes
/// progress on any input. (utf8_decode alone does not advance on truncated
/// or interrupted sequences, which would loop forever.)
uint32_t utf8_next(const std::string& s, size_t& i) {
    const size_t before = i;
    bool valid = true;
    const uint32_t cp = utf8_decode(s, i, valid);
    if (i == before) ++i;
    return valid ? cp : 0xFFFD;
}

void utf8_push(std::string& out, uint32_t cp) {
    out.append(utf8_encode(cp));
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
    uint32_t bos_token_id
) : vocab_(std::move(vocab)),
    unk_token_id_(unk_token_id),
    add_bos_(add_bos),
    bos_token_id_(bos_token_id) {
    if (vocab_.empty()) {
        throw std::runtime_error("BPETokenizer: vocabulary is empty");
    }

    // This is a byte-level BPE: every vocab piece must be made of GPT-2
    // byte characters only. Reject a non-byte-level vocab at load time
    // instead of silently mis-decoding it later.
    for (const auto& kv : vocab_) {
        size_t p = 0;
        while (p < kv.first.size()) {
            const uint32_t cp = utf8_next(kv.first, p);
            if (cp >= 512 || byte_inverse()[cp] == 0xFFFF) {
                throw std::runtime_error(
                    "BPETokenizer: vocab entry is not byte-level: " + kv.first);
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

    // inverse vocab for decode
    size_t max_id = 0;
    for (const auto& kv : vocab_) {
        if (kv.second + 1 > max_id) max_id = kv.second + 1;
    }
    inv_vocab_.resize(max_id);
    for (const auto& kv : vocab_) {
        inv_vocab_[kv.second] = kv.first;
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
    // decode UTF-8 bytes, mapping invalid sequences to U+FFFD
    std::string raw(reinterpret_cast<const char*>(buf.data()), buf.size());
    std::string out;
    out.reserve(raw.size());
    size_t k = 0;
    while (k < raw.size()) {
        utf8_push(out, utf8_next(raw, k));
    }
    return out;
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
        // have_c1/have_c2 flag presence: a real U+0000 in the text is a
        // legitimate peek value and must not be conflated with "no char".
        size_t j0 = i;
        uint32_t c0 = utf8_next(text, j0);
        size_t j1 = j0;
        uint32_t c1 = 0;
        const bool have_c1 = j0 < n;
        if (have_c1) c1 = utf8_next(text, j1);
        size_t j2 = j1;
        uint32_t c2 = 0;
        const bool have_c2 = j1 < n;
        if (have_c2) c2 = utf8_next(text, j2);

        auto emit = [&](size_t from, size_t to) {
            pieces.push_back(text.substr(from, to - from));
            i = to;
        };

        // Alt 1: contractions  's 't 're 've 'm 'll 'd (2nd/3rd char either case)
        if (c0 == '\'' && have_c1) {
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
                if (have_c1 && punct_cls(c1)) {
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
            // \s*[\r\n]+ needs the last line break in the run; track it in
            // the same pass that finds the run end.
            size_t last_nl = 0;
            bool has_nl = false;
            for (size_t k = i; k < n;) {
                size_t kn = k;
                const uint32_t cp = utf8_next(text, kn);
                if (!is_space_cp(cp)) break;
                last_char_start = k;
                ++wcount;
                if (cp == '\r' || cp == '\n') { last_nl = kn; has_nl = true; }
                k = kn;
                wend = k;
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

    while (cur.size() > 1) {
        size_t best = SIZE_MAX;
        size_t best_idx = SIZE_MAX;
        // One reused buffer for the pair lookups: re-allocating a fresh
        // string per adjacent pair made each merge pass O(n^2) in tiny
        // allocations.
        std::string pair;
        for (size_t k = 0; k + 1 < cur.size(); k++) {
            pair.clear();
            pair.append(cur[k]);
            pair.append(cur[k + 1]);
            auto it = merge_rank_.find(pair);
            if (it != merge_rank_.end() && it->second < best) {
                best = it->second;
                best_idx = k;
            }
        }
        if (best_idx == SIZE_MAX) break;
        cur[best_idx].append(cur[best_idx + 1]);
        // difference_type, not int: best_idx narrows to int on 32-bit.
        cur.erase(std::next(cur.begin(), static_cast<long>(best_idx) + 1));
    }

    std::vector<uint32_t> ids;
    ids.reserve(cur.size());
    for (const auto& piece : cur) {
        auto it = vocab_.find(piece);
        ids.push_back(it != vocab_.end() ? it->second : unk_token_id_);
    }
    return ids;
}

// ---------------------------------------------------------------------------
// encode / decode
// ---------------------------------------------------------------------------

std::vector<uint32_t> BPETokenizer::encode(const std::string& text) const {
    std::vector<uint32_t> ids;
    if (add_bos_) {
        if (bos_token_id_ != 0) {
            ids.push_back(bos_token_id_);
        } else {
            // Convention for byte-level BPE models without an explicit id:
            // BOS is the "<s>" token
            auto it = vocab_.find("<s>");
            if (it != vocab_.end()) ids.push_back(it->second);
        }
    }
    if (text.empty()) return ids;

    for (const auto& piece : pretokenize(text)) {
        const std::string enc = chars_to_bytes(piece);
        auto it = vocab_.find(enc);
        if (it != vocab_.end()) {
            ids.push_back(it->second);
        } else {
            std::vector<uint32_t> merged = bpe_merge(enc);
            ids.insert(ids.end(), merged.begin(), merged.end());
        }
    }
    return ids;
}

std::string BPETokenizer::decode(const std::vector<uint32_t>& tokens) const {
    std::string out;
    for (uint32_t id : tokens) {
        if (id >= inv_vocab_.size()) continue;
        const std::string& tok = inv_vocab_[id];
        if (tok.empty()) continue;
        if (bos_token_id_ != 0) {
            if (id == bos_token_id_) continue;
        } else if (tok == "<s>") {
            // No explicit id was supplied: fall back to the "<s>" string
            continue;
        }
        out.append(bytes_to_chars(tok));
    }
    return out;
}

} // namespace tekom
