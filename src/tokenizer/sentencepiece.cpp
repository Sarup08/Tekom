#include "tekom/tokenizer/sentencepiece.h"
#include "tekom/tokenizer/unicode_classes.h"
#include "tekom/tokenizer/unicode_normalization.h"
#include <algorithm>
#include <cstring>
#include <fstream>
#include <queue>
#include <sstream>
#include <stdexcept>

namespace tekom {

namespace {

// ---------------------------------------------------------------------------
// Minimal proto2 wire reader (varint / length-delimited / 32-bit fixed)
// ---------------------------------------------------------------------------
class PbReader {
public:
    // Owns a copy: call sites construct readers from `r.bytes()` temporaries
    // (a reference member would dangle at the end of the full-expression).
    explicit PbReader(std::string data) : data_(std::move(data)) {}

    bool eof() const { return pos_ >= data_.size(); }

    /// Read a field tag; returns the field number, sets *wire_type.
    uint32_t tag(uint32_t* wire_type) {
        const uint32_t t = varint();
        *wire_type = t & 7;
        return t >> 3;
    }

    uint32_t varint() {
        uint64_t v = 0;
        int shift = 0;
        for (int i = 0; i < 10; i++) {
            if (pos_ >= data_.size()) fail("truncated varint");
            const uint8_t b = static_cast<uint8_t>(data_[pos_++]);
            v |= static_cast<uint64_t>(b & 0x7F) << shift;
            if (!(b & 0x80)) return static_cast<uint32_t>(v);
            shift += 7;
        }
        fail("varint too long");
    }

    std::string bytes() {
        const uint32_t len = varint();
        if (static_cast<size_t>(len) > data_.size() - pos_) fail("truncated bytes");
        const std::string out = data_.substr(pos_, len);
        pos_ += len;
        return out;
    }

    uint32_t fixed32() {
        if (pos_ + 4 > data_.size()) fail("truncated fixed32");
        const uint8_t* p = reinterpret_cast<const uint8_t*>(data_.data() + pos_);
        pos_ += 4;
        return static_cast<uint32_t>(p[0]) | static_cast<uint32_t>(p[1]) << 8 |
               static_cast<uint32_t>(p[2]) << 16 | static_cast<uint32_t>(p[3]) << 24;
    }

    void skip(uint32_t wire_type) {
        switch (wire_type) {
            case 0: varint(); break;
            case 1:
                if (pos_ + 8 > data_.size()) fail("truncated fixed64");
                pos_ += 8;
                break;
            case 2: bytes(); break;
            case 5: fixed32(); break;
            default: fail("unsupported wire type");
        }
    }

private:
    [[noreturn]] void fail(const char* what) const {
        throw std::runtime_error(std::string("SentencePiece: bad model file: ") + what);
    }
    std::string data_;
    size_t pos_ = 0;
};

// NMT whitespace map (sentencepiece builder.cc MergeNmtMap, oracle-verified):
// these code points become ' '; the NFKC-compatibility whitespace (NBSP,
// 2000-200A, 202F, 205F, 3000, ...) is already ' ' after NFKC.
bool spm_nmt_space(uint32_t cp) {
    switch (cp) {
        case 0x0009:  // TAB
        case 0x000A:  // LINE FEED
        case 0x000C:  // FORM FEED
        case 0x000D:  // CARRIAGE RETURN
        case 0x061C:  // ARABIC LETTER MARK
        case 0x1680:  // OGHAM SPACE MARK
        case 0x200B:  // ZERO WIDTH SPACE
        case 0x200E:  // LEFT-TO-RIGHT MARK
        case 0x200F:  // RIGHT-TO-LEFT MARK
        case 0x2028:  // LINE SEPARATOR
        case 0x2029:  // PARAGRAPH SEPARATOR
        case 0x2581:  // LOWER ONE EIGHT BLOCK (already-escaped space)
        case 0xFEFF:  // ZERO WIDTH NO-BREAK SPACE
        case 0xFFFD:  // REPLACEMENT CHARACTER
        case 0x200C:  // ZERO WIDTH NON-JOINER
            return true;
        default: return false;
    }
}

// NMT drop map: these are mapped to the EMPTY sequence. Note 0x000B (VT)
// is dropped, not treated as whitespace (oracle-verified).
bool spm_nmt_drop(uint32_t cp) {
    return (cp >= 0x0001 && cp <= 0x0008) || cp == 0x000B ||
           (cp >= 0x000E && cp <= 0x001F) || cp == 0x007F || cp == 0x008F ||
           cp == 0x009F;
}

/// "<0xXX>" (uppercase hex, SPM's %02X spelling) -> byte value, -1 if not.
int spm_byte_from_piece(const std::string& p) {
    if (p.size() != 6 || p[0] != '<' || p[1] != '0' || p[2] != 'x' ||
        p[5] != '>') {
        return -1;
    }
    auto hex = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;  // be lenient
        return -1;
    };
    const int hi = hex(p[3]);
    const int lo = hex(p[4]);
    if (hi < 0 || lo < 0) return -1;
    return hi * 16 + lo;
}

/// true when the piece type is mergeable (a merge RESULT of this type is
/// never applied): NORMAL / USER_DEFINED / UNUSED.
bool spm_mergeable_type(uint32_t type) {
    return type == kSpmNormal || type == kSpmUserDefined || type == kSpmUnused;
}

}  // namespace

// ---------------------------------------------------------------------------
// Parse + validate
// ---------------------------------------------------------------------------

SpmModel parse_spm_model(const std::string& data) {
    SpmModel m;
    PbReader r(data);
    while (!r.eof()) {
        uint32_t wt = 0;
        const uint32_t f = r.tag(&wt);
        if (f == 1 && wt == 2) {
            SpmModel::Piece piece;
            PbReader pr(r.bytes());
            while (!pr.eof()) {
                uint32_t w2 = 0;
                const uint32_t f2 = pr.tag(&w2);
                if (f2 == 1 && w2 == 2) {
                    piece.piece = pr.bytes();
                } else if (f2 == 2 && w2 == 5) {
                    uint32_t bits = pr.fixed32();
                    std::memcpy(&piece.score, &bits, sizeof(float));
                } else if (f2 == 3 && w2 == 0) {
                    piece.type = pr.varint();
                } else {
                    pr.skip(w2);
                }
            }
            m.pieces.push_back(std::move(piece));
        } else if (f == 2 && wt == 2) {
            // trainer_spec
            PbReader tr(r.bytes());
            while (!tr.eof()) {
                uint32_t w2 = 0;
                const uint32_t f2 = tr.tag(&w2);
                if (f2 == 3 && w2 == 0) {
                    m.model_type = tr.varint();
                } else if (f2 == 35 && w2 == 0) {
                    m.byte_fallback = tr.varint() != 0;
                } else if (f2 == 44 && w2 == 2) {
                    m.unk_surface = tr.bytes();
                } else {
                    tr.skip(w2);
                }
            }
        } else if (f == 3 && wt == 2) {
            // normalizer_spec
            m.has_normalizer = true;
            PbReader nr(r.bytes());
            while (!nr.eof()) {
                uint32_t w2 = 0;
                const uint32_t f2 = nr.tag(&w2);
                if (f2 == 1 && w2 == 2) {
                    m.normalizer_name = nr.bytes();
                } else if (f2 == 3 && w2 == 0) {
                    m.add_dummy_prefix = nr.varint() != 0;
                } else if (f2 == 4 && w2 == 0) {
                    m.remove_extra_whitespaces = nr.varint() != 0;
                } else if (f2 == 5 && w2 == 0) {
                    m.escape_whitespaces = nr.varint() != 0;
                } else {
                    nr.skip(w2);  // precompiled charsmap is ignored: the
                // nmt_nfkc rules are implemented directly (NFKC via
                // tekom's tables + the NMT map)
                }
            }
        } else if (f == 5 && wt == 2) {
            // denormalizer_spec: only the empty (or nameless) spec is supported
            std::string name;
            PbReader dr(r.bytes());
            while (!dr.eof()) {
                uint32_t w2 = 0;
                const uint32_t f2 = dr.tag(&w2);
                if (f2 == 1 && w2 == 2) {
                    name = dr.bytes();
                } else {
                    dr.skip(w2);
                }
            }
            if (!name.empty()) {
                throw std::runtime_error(
                    "SentencePiece: denormalizer spec '" + name +
                    "' is not supported");
            }
        } else {
            r.skip(wt);
        }
    }

    if (m.pieces.empty()) {
        throw std::runtime_error("SentencePiece: model has no pieces");
    }
    if (m.model_type != 2) {
        throw std::runtime_error(
            "SentencePiece: only BPE models are supported (trainer model_type "
            "= 2), got " + std::to_string(m.model_type));
    }
    if (m.has_normalizer && !m.normalizer_name.empty() &&
        m.normalizer_name != "identity" && m.normalizer_name != "nmt_nfkc") {
        throw std::runtime_error(
            "SentencePiece: unsupported normalizer '" + m.normalizer_name +
            "' (supported: nmt_nfkc, identity)");
    }

    m.type_by_id.resize(m.pieces.size());
    m.score_by_id.resize(m.pieces.size());
    m.byte_by_id.assign(m.pieces.size(), 0);
    m.byte_to_id.assign(256, 0);
    m.piece_id.reserve(m.pieces.size());

    std::vector<bool> byte_found(256, false);
    for (size_t i = 0; i < m.pieces.size(); i++) {
        const SpmModel::Piece& p = m.pieces[i];
        if (p.piece.empty()) {
            throw std::runtime_error("SentencePiece: piece must not be empty");
        }
        if (p.piece.find('\0') != std::string::npos) {
            throw std::runtime_error(
                "SentencePiece: piece must not contain NUL");
        }
        if (!m.piece_id.emplace(p.piece, i).second) {
            throw std::runtime_error("SentencePiece: duplicate piece '" +
                                     p.piece + "'");
        }
        m.type_by_id[i] = p.type;
        m.score_by_id[i] = p.score;
        if (p.type == kSpmUnknown) {
            if (m.unk_id >= 0) {
                throw std::runtime_error("SentencePiece: multiple <unk> pieces");
            }
            m.unk_id = static_cast<int>(i);
        }
        if (p.type == kSpmByte) {
            if (!m.byte_fallback) {
                throw std::runtime_error(
                    "SentencePiece: byte piece '" + p.piece +
                    "' but trainer byte_fallback is false");
            }
            const int b = spm_byte_from_piece(p.piece);
            if (b < 0) {
                throw std::runtime_error(
                    "SentencePiece: invalid byte piece '" + p.piece + "'");
            }
            byte_found[static_cast<size_t>(b)] = true;
            m.byte_by_id[i] = static_cast<uint8_t>(b);
            m.byte_to_id[static_cast<size_t>(b)] = static_cast<uint32_t>(i);
        }
        if (p.type == kSpmUserDefined) {
            m.user_defined.push_back(p.piece);
        }
    }
    // Longest user-defined prefix first (initial-segmentation matcher)
    std::sort(m.user_defined.begin(), m.user_defined.end(),
              [](const std::string& a, const std::string& b) {
                  if (a.size() != b.size()) return a.size() > b.size();
                  return a < b;
              });

    if (m.unk_id < 0 && !m.byte_fallback) {
        throw std::runtime_error(
            "SentencePiece: no <unk> piece and byte_fallback is false");
    }
    if (m.byte_fallback &&
        std::find(byte_found.begin(), byte_found.end(), false) !=
            byte_found.end()) {
        throw std::runtime_error(
            "SentencePiece: byte_fallback is true but the 256 <0xXX> byte "
            "pieces are incomplete");
    }
    return m;
}

std::unique_ptr<SentencePieceTokenizer> SentencePieceTokenizer::from_file(
    const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("SentencePiece: cannot open file: " + path);
    }
    std::ostringstream buffer;
    buffer << file.rdbuf();
    return std::unique_ptr<SentencePieceTokenizer>(
        new SentencePieceTokenizer(parse_spm_model(buffer.str())));
}

// ---------------------------------------------------------------------------
// Normalization (NormalizerSpec "nmt_nfkc")
// ---------------------------------------------------------------------------

std::string SentencePieceTokenizer::nmt_normalize(const std::string& text) const {
    if (text.empty()) return "";

    // 1. NFKC via tekom's tables (CPython semantics; SPM's nmt_nfkc charsmap
    // is NFKC + the NMT map below).
    std::vector<uint32_t> cps;
    cps.reserve(text.size());
    size_t p = 0;
    while (p < text.size()) {
        cps.push_back(unicode::utf8_next(text, p));
    }
    const unicode::detail::Normalized n = unicode::normalize(cps, /*kf=*/true);

    // 2. Per-code-point map. SPM erases the NFKC mapping of the FULLWIDTH
    // TILDE (FF5E stays FF5E, oracle-verified); distinguish it from a
    // literal '~' via the origin index (FF5E is the only input that NFKC's
    // into 0x7E).
    std::string mapped;
    mapped.reserve(n.cps.size());
    for (size_t k = 0; k < n.cps.size(); k++) {
        uint32_t cp = n.cps[k];
        if (cp == 0x7E && k < n.orig.size() && n.orig[k] < cps.size() &&
            cps[n.orig[k]] == 0xFF5E) {
            cp = 0xFF5E;
        }
        if (spm_nmt_space(cp)) {
            cp = 0x20;
        } else if (spm_nmt_drop(cp)) {
            continue;
        }
        mapped += utf8_encode(cp);
    }

    // 3. NMT whitespace rules (normalizer.cc, oracle-verified): drop the
    // leading run, prepend the space symbol, collapse internal runs, strip
    // the trailing run (all gated on remove_extra_whitespaces; the symbol is
    // U+2581 when escape_whitespaces, else plain ' ').
    const bool rws = model_.remove_extra_whitespaces;
    const std::string sp = model_.escape_whitespaces ? "\xE2\x96\x81" : " ";
    if (rws) {
        size_t i = 0;
        while (i < mapped.size() && mapped[i] == ' ') i++;
        mapped = mapped.substr(i);
        if (mapped.empty()) return "";
    }
    std::string out;
    out.reserve(mapped.size() + sp.size());
    if (model_.add_dummy_prefix) out += sp;
    bool prev_space = false;
    for (const char c : mapped) {
        if (c == ' ') {
            if (!prev_space || !rws) out += sp;
            prev_space = true;
        } else {
            out += c;
            prev_space = false;
        }
    }
    if (rws) {
        while (out.size() >= sp.size() &&
               out.compare(out.size() - sp.size(), sp.size(), sp) == 0) {
            out.resize(out.size() - sp.size());
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Encode (BPE model + processor post-pass)
// ---------------------------------------------------------------------------

std::vector<uint32_t> SentencePieceTokenizer::encode(const std::string& text) const {
    std::string normalized =
        (model_.has_normalizer && model_.normalizer_name == "nmt_nfkc")
            ? nmt_normalize(text)
            : text;  // absent spec or "identity": no normalization
    if (normalized.empty()) return {};
    return encode_bpe(normalized);
}

std::vector<uint32_t> SentencePieceTokenizer::encode_bpe(
    const std::string& normalized) const {
    struct Sym {
        std::string s;
        uint32_t ver = 0;
        size_t origin = 0;
        bool frozen = false;
        Sym* prev = nullptr;
        Sym* next = nullptr;
    };

    // 1. Initial split: longest USER_DEFINED prefix (frozen — never merged),
    //    else one UTF-8 character. Pieces live in a stable node pool (dead
    //    nodes are kept so heap pointers stay valid; see BPE merge below).
    std::vector<Sym> pool;
    pool.reserve(normalized.size());
    {
        size_t i = 0;
        while (i < normalized.size()) {
            Sym sym;
            bool matched = false;
            for (const auto& u : model_.user_defined) {
                if (normalized.compare(i, u.size(), u) == 0) {
                    sym.s = u;
                    sym.frozen = true;
                    matched = true;
                    i += u.size();
                    break;
                }
            }
            if (!matched) {
                size_t adv = i;
                unicode::utf8_next(normalized, adv);
                sym.s = normalized.substr(i, adv - i);
                i = adv;
            }
            sym.origin = pool.size();
            pool.push_back(std::move(sym));
        }
        for (size_t k = 0; k < pool.size(); k++) {
            if (k > 0) pool[k].prev = &pool[k - 1];
            if (k + 1 < pool.size()) pool[k].next = &pool[k + 1];
        }
    }

    // 2. Merge loop: min-heap keyed (score DESC, leftmost origin) with lazy
    //    invalidation by node version counters (same machinery as the
    //    byte-level BPE core). A pair merges when its concatenation is a
    //    mergeable-type vocab piece; the pair's priority is that piece's
    //    score (pinned sentencepiece bpe_model.cc). UNUSED results are
    //    recorded in rev_merge for final re-segmentation.
    std::unordered_map<std::string, std::pair<std::string, std::string>>
        rev_merge;
    if (pool.size() > 1) {
        struct Entry {
            float score;
            size_t origin;
            Sym* l;
            Sym* r;
            uint32_t lv;
            uint32_t rv;
        };
        auto better = [](const Entry& a, const Entry& b) {
            if (a.score != b.score) return a.score < b.score;  // higher first
            return a.origin > b.origin;                        // then leftmost
        };
        std::priority_queue<Entry, std::vector<Entry>, decltype(better)> pq(
            better);
        auto push = [&](Sym* l) {
            Sym* r = l->next;
            if (!r || l->frozen || r->frozen) return;
            std::string piece = l->s;
            piece.append(r->s);
            auto it = model_.piece_id.find(piece);
            if (it == model_.piece_id.end()) return;
            const uint32_t id = it->second;
            if (static_cast<int>(id) == model_.unk_id) return;
            if (!spm_mergeable_type(model_.type_by_id[id])) return;
            if (model_.type_by_id[id] == kSpmUnused) {
                rev_merge[piece] = {l->s, r->s};
            }
            pq.push(Entry{model_.score_by_id[id], l->origin, l, r, l->ver, r->ver});
        };
        for (size_t k = 0; k + 1 < pool.size(); k++) push(&pool[k]);
        while (!pq.empty()) {
            const Entry e = pq.top();
            pq.pop();
            if (e.l->ver != e.lv || e.r->ver != e.rv || e.l->next != e.r) {
                continue;  // stale: a side was merged since this push
            }
            e.l->s.append(e.r->s);
            e.l->ver++;
            e.r->ver++;
            if (e.r->next) e.r->next->prev = e.l;
            e.l->next = e.r->next;
            if (e.l->prev) push(e.l->prev);  // pair (prev, l)
            push(e.l);                       // pair (l, next)
        }
    }

    // 3. Final id assignment + processor post-pass (pinned
    //    sentencepiece 0.2.2: bpe_model.cc resegment +
    //    sentencepiece_processor.cc EncodeOptimized). UNUSED final pieces
    //    are re-segmented through rev_merge (left-first pre-order, depth
    //    capped at 100 like the reference). Post-pass: an OOV char becomes
    //    its UTF-8 bytes as <0xXX> pieces when byte_fallback is on, else a
    //    UNK token (consecutive UNKs fuse into one); CONTROL pieces pass
    //    through and reset the UNK run.
    std::vector<uint32_t> out;
    bool prev_unk = false;
    auto emit = [&](const std::string& piece, int id) {
        const bool is_control =
            (id >= 0) &&
            (model_.type_by_id[static_cast<size_t>(id)] == kSpmControl);
        if (is_control) {
            out.push_back(static_cast<uint32_t>(id));
            prev_unk = false;
            return;
        }
        const bool is_unk = (id == model_.unk_id);
        if (is_unk && model_.byte_fallback) {
            for (const char c : piece) {
                out.push_back(model_.byte_to_id[static_cast<size_t>(
                    static_cast<uint8_t>(c))]);
            }
        } else if (!prev_unk || !is_unk) {
            out.push_back(static_cast<uint32_t>(id));
        }
        prev_unk = is_unk;
    };
    struct Frame {
        std::string piece;
        int depth;
    };
    std::vector<Frame> stack;
    for (Sym* sym = &pool[0]; sym; sym = sym->next) {
        stack.clear();
        stack.push_back(Frame{sym->s, 0});
        while (!stack.empty()) {
            Frame f = std::move(stack.back());
            stack.pop_back();
            auto vit = model_.piece_id.find(f.piece);
            const int id = (vit == model_.piece_id.end()) ? model_.unk_id
                                                          : static_cast<int>(vit->second);
            if (f.depth > 100 || id < 0 ||
                model_.type_by_id[static_cast<size_t>(id)] != kSpmUnused) {
                emit(f.piece, id);
                continue;
            }
            auto p = rev_merge.find(f.piece);
            if (p == rev_merge.end()) {
                emit(f.piece, id);
                continue;
            }
            // Left-first pre-order: push right, then left (stack is LIFO).
            stack.push_back(Frame{p->second.second, f.depth + 1});
            stack.push_back(Frame{p->second.first, f.depth + 1});
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Decode (pinned sentencepiece processor DecodeOptimized)
// ---------------------------------------------------------------------------

std::string SentencePieceTokenizer::decode(
    const std::vector<uint32_t>& tokens) const {
    const SpmModel& m = model_;
    std::string out;
    std::string byteq;
    auto flush = [&]() {
        if (byteq.empty()) return;
        size_t i = 0;
        while (i < byteq.size()) {
            size_t adv = i;
            // Invalid / incomplete sequences decode to U+FFFD and advance
            // one byte (pinned string_util::IsValidDecodeUTF8 semantics).
            out += utf8_encode(unicode::utf8_next(byteq, adv));
            i = adv;
        }
        byteq.clear();
    };

    const std::string kSpace = "\xE2\x96\x81";  // U+2581
    bool is_bos_ws = true;
    for (const uint32_t id : tokens) {
        if (id >= m.pieces.size()) {
            throw std::runtime_error("SentencePiece: id out of range: " +
                                     std::to_string(id));
        }
        if (m.type_by_id[id] == kSpmByte) {
            byteq.push_back(static_cast<char>(m.byte_by_id[id]));
            continue;
        }
        flush();
        if (!out.empty()) is_bos_ws = false;
        if (m.type_by_id[id] == kSpmControl) continue;

        std::string p = m.pieces[id].piece;
        bool has_bos_ws = false;
        if (is_bos_ws && (m.add_dummy_prefix || m.remove_extra_whitespaces)) {
            has_bos_ws = p.rfind(kSpace, 0) == 0;
            if (has_bos_ws) p.erase(0, kSpace.size());
            if (m.remove_extra_whitespaces) has_bos_ws = false;
        }
        if (m.type_by_id[id] == kSpmUnknown) {
            out += m.unk_surface;
        } else {
            // All remaining space symbols become ' '.
            std::string q;
            q.reserve(p.size());
            for (size_t i = 0; i < p.size();) {
                if (p.compare(i, kSpace.size(), kSpace) == 0) {
                    q.push_back(' ');
                    i += kSpace.size();
                } else {
                    q.push_back(p[i]);
                    i += 1;
                }
            }
            out += q;
        }
        if (has_bos_ws || !out.empty()) is_bos_ws = false;
    }
    flush();
    return out;
}

}  // namespace tekom
