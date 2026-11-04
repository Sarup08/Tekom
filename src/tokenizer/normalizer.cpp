#include "tekom/tokenizer/normalizer.h"
#include "tekom/tokenizer/utf8.h"
#include "tekom/tokenizer/unicode_classes.h"
#include "tekom/tokenizer/unicode_lowercases.h"
#include "tekom/tokenizer/unicode_normalization.h"
#include <algorithm>
#include <cctype>
#include <optional>
#include <stdexcept>

namespace tekom {

namespace {

const unicode::LowercaseEntry* find_lowercase(uint32_t cp) {
    std::size_t lo = 0, hi = unicode::kLowercaseMapCount;
    while (lo < hi) {
        const std::size_t mid = lo + (hi - lo) / 2;
        if (unicode::kLowercaseMap[mid].cp <= cp) lo = mid + 1;
        else hi = mid;
    }
    if (lo && unicode::kLowercaseMap[lo - 1].cp == cp) return &unicode::kLowercaseMap[lo - 1];
    return nullptr;
}

}  // namespace

NormalizationResult LowercaseNormalizer::normalize(const std::string& text) const {
    std::string result;
    result.reserve(text.size());
    std::vector<std::pair<size_t, size_t>> offsets;
    offsets.reserve(text.size());

    size_t pos = 0;
    while (pos < text.size()) {
        size_t input_start = pos;
        bool valid = true;
        uint32_t cp = utf8_decode(text, pos, valid);

        if (!valid) {
            // Invalid UTF-8: emit U+FFFD and consume exactly one input byte.
            // utf8_decode advances pos inconsistently across its failure
            // modes (not at all when truncated, the full sequence length when
            // overlong/surrogate), so recompute from input_start instead of
            // trusting it — the old pass-through looped forever on truncated
            // sequences and silently dropped bytes on overlong ones.
            for (size_t b = 0; b < 3; ++b) {
                offsets.push_back({result.size() + b, input_start});
            }
            result += "\xEF\xBF\xBD";
            pos = input_start + 1;
            continue;
        }

        // Check if this is an uppercase ASCII letter
        std::string encoded;
        if (cp >= 0x41 && cp <= 0x5A) { // A-Z
            // Convert to lowercase (ASCII, so single byte)
            encoded = std::string(1, static_cast<char>(cp + 32));
        } else {
            // Pass through unchanged
            encoded = utf8_encode(cp);
        }
        // One offset entry per output byte (normalizer.h contract); the old
        // one-per-codepoint form left multibyte pass-throughs under-covered
        // and SequenceNormalizer indexed past the end of the vector.
        for (size_t b = 0; b < encoded.size(); ++b) {
            offsets.push_back({result.size() + b, input_start});
        }
        result += encoded;
    }

    return NormalizationResult(std::move(result), std::move(offsets));
}

NormalizationResult StripNormalizer::normalize(const std::string& text) const {
    if (text.empty()) {
        return NormalizationResult("", {});
    }

    // Find start of non-whitespace
    size_t start = 0;
    bool valid = true;
    size_t pos = 0;

    while (pos < text.size()) {
        const size_t byte_start = pos;
        uint32_t cp = utf8_decode(text, pos, valid);
        if (!valid) {
            // Invalid byte: a non-whitespace character (kept in the output),
            // so this is where the stripped text starts. utf8_decode may not
            // advance on failure (truncated / bad continuation), so force a
            // one-byte step — the old break left start at 0, keeping leading
            // whitespace in the output.
            pos = byte_start + 1;
            start = byte_start;
            break;
        }

        // Check if this is whitespace (space, tab, newline, carriage return, etc.)
        bool is_ws = (cp == 0x0020 || cp == 0x0085 || cp == 0x0009 || cp == 0x000A || cp == 0x000D ||
                      cp == 0x00A0 || cp == 0x1680 || cp == 0x2000 || cp == 0x2001 ||
                      cp == 0x2002 || cp == 0x2003 || cp == 0x2004 || cp == 0x2005 ||
                      cp == 0x2006 || cp == 0x2007 || cp == 0x2008 || cp == 0x2009 ||
                      cp == 0x200A || cp == 0x2028 || cp == 0x2029 || cp == 0x202F ||
                      cp == 0x205F || cp == 0x3000 || cp == 0xFEFF);

        if (!is_ws) {
            start = byte_start;
            break;
        }
    }

    // Find end of non-whitespace
    size_t end = text.size();
    pos = 0;
    size_t last_non_ws = 0;

    while (pos < text.size()) {
        const size_t byte_start = pos;
        uint32_t cp = utf8_decode(text, pos, valid);
        if (!valid) {
            // Invalid byte: a non-whitespace character — keep it (the old
            // break truncated the output here) and force a one-byte step
            // (utf8_decode may not advance on failure; see above).
            pos = byte_start + 1;
            last_non_ws = pos;
            continue;
        }

        bool is_ws = (cp == 0x0020 || cp == 0x0085 || cp == 0x0009 || cp == 0x000A || cp == 0x000D ||
                      cp == 0x00A0 || cp == 0x1680 || cp == 0x2000 || cp == 0x2001 ||
                      cp == 0x2002 || cp == 0x2003 || cp == 0x2004 || cp == 0x2005 ||
                      cp == 0x2006 || cp == 0x2007 || cp == 0x2008 || cp == 0x2009 ||
                      cp == 0x200A || cp == 0x2028 || cp == 0x2029 || cp == 0x202F ||
                      cp == 0x205F || cp == 0x3000 || cp == 0xFEFF);

        if (!is_ws) {
            last_non_ws = pos;
        }
    }

    end = last_non_ws;

    // Extract the stripped text
    std::string result = text.substr(start, end - start);

    // Build byte offsets
    std::vector<std::pair<size_t, size_t>> offsets;
    offsets.reserve(result.size());
    for (size_t i = 0; i < result.size(); i++) {
        offsets.push_back({i, start + i});
    }

    return NormalizationResult(std::move(result), std::move(offsets));
}

SequenceNormalizer::SequenceNormalizer(std::vector<std::unique_ptr<INormalizer>> normalizers)
    : normalizers_(std::move(normalizers)) {}

NormalizationResult SequenceNormalizer::normalize(const std::string& text) const {
    if (normalizers_.empty()) {
        std::vector<std::pair<size_t, size_t>> offsets;
        offsets.reserve(text.size());
        for (size_t i = 0; i < text.size(); i++) {
            offsets.push_back({i, i});
        }
        return NormalizationResult(text, std::move(offsets));
    }

    // Initialize with identity mapping
    NormalizationResult current;
    current.text = text;
    current.byte_offsets.reserve(text.size());
    for (size_t i = 0; i < text.size(); i++) {
        current.byte_offsets.push_back({i, i});
    }

    // Apply each normalizer in sequence
    for (const auto& normalizer : normalizers_) {
        NormalizationResult next = normalizer->normalize(current.text);

        // Update byte offsets to map back to original input
        std::vector<std::pair<size_t, size_t>> updated_offsets;
        updated_offsets.reserve(next.text.size());

        for (size_t i = 0; i < next.text.size(); i++) {
            // next.byte_offsets[i] maps output byte i to intermediate input byte
            // current.byte_offsets[intermediate_input_byte] maps intermediate input byte to original input byte
            size_t intermediate_pos = next.byte_offsets[i].second;
            if (intermediate_pos < current.byte_offsets.size()) {
                updated_offsets.push_back({i, current.byte_offsets[intermediate_pos].second});
            } else {
                updated_offsets.push_back({i, intermediate_pos});
            }
        }

        current.text = std::move(next.text);
        current.byte_offsets = std::move(updated_offsets);
    }

    return current;
}

NormalizationResult UnicodeLowercaseNormalizer::normalize(const std::string& text) const {
    std::string result;
    result.reserve(text.size());
    std::vector<std::pair<size_t, size_t>> offsets;
    offsets.reserve(text.size());

    size_t pos = 0;
    while (pos < text.size()) {
        const size_t input_start = pos;
        bool valid = true;
        const uint32_t cp = utf8_decode(text, pos, valid);
        if (!valid) {
            // Same U+FFFD convention as LowercaseNormalizer (see there):
            // consume exactly one input byte.
            for (size_t b = 0; b < 3; ++b) {
                offsets.push_back({result.size() + b, input_start});
            }
            result += "\xEF\xBF\xBD";
            pos = input_start + 1;
            continue;
        }
        std::vector<uint32_t> out(1, cp);
        if (const unicode::LowercaseEntry* e = find_lowercase(cp)) {
            out.assign(e->cps, e->cps + e->n);
        }
        for (const uint32_t o : out) {
            const std::string enc = utf8_encode(o);
            for (size_t b = 0; b < enc.size(); ++b) {
                offsets.push_back({result.size() + b, input_start});
            }
            result += enc;
        }
    }

    return NormalizationResult(std::move(result), std::move(offsets));
}

NormalizationResult StripAccentsNormalizer::normalize(const std::string& text) const {
    std::vector<uint32_t> cps;
    std::vector<std::size_t> starts;
    cps.reserve(text.size());
    starts.reserve(text.size());
    size_t p = 0;
    while (p < text.size()) {
        starts.push_back(p);
        cps.push_back(unicode::utf8_next(text, p));
    }
    // NFKD decompose, then drop the nonspacing marks (accent carriers).
    const unicode::detail::Normalized n = unicode::detail::decompose(cps, /*kf=*/true);
    std::string result;
    result.reserve(text.size());
    std::vector<std::pair<size_t, size_t>> offsets;
    offsets.reserve(text.size());
    for (size_t k = 0; k < n.cps.size(); ++k) {
        if (unicode::is_mark_nonspacing(n.cps[k])) continue;
        const std::string enc = utf8_encode(n.cps[k]);
        const std::size_t in_start = starts[n.orig[k]];
        for (size_t b = 0; b < enc.size(); ++b) {
            offsets.push_back({result.size() + b, in_start});
        }
        result += enc;
    }
    return NormalizationResult(std::move(result), std::move(offsets));
}

namespace {

// tokenizers 0.22.2 bert.rs is_chinese_char: CJK Unified Ideographs plus
// extensions (same ranges as llama.cpp's; see wordpiece_tokenizer.cpp).
bool bert_is_chinese_char(uint32_t cp) {
    return (cp >= 0x4E00 && cp <= 0x9FFF) ||
           (cp >= 0x3400 && cp <= 0x4DBF) ||
           (cp >= 0x20000 && cp <= 0x2A6DF) ||
           (cp >= 0x2A700 && cp <= 0x2B73F) ||
           (cp >= 0x2B740 && cp <= 0x2B81F) ||
           (cp >= 0x2B920 && cp <= 0x2CEAF) ||
           (cp >= 0xF900 && cp <= 0xFAFF) ||
           (cp >= 0x2F800 && cp <= 0x2FA1F);
}

// Unicode TR44 "Other" (Cc+Cf+Cn+Co) == every category outside
// L/M/N/P/S/Z. Z (separators) is is_space minus its Cc members (\t-\r,
// NEL) — the repo's fixed is_space list is exactly UCD-16 Zs+Zl+Zp plus
// those two Cc sets.
bool bert_is_other(uint32_t cp) {
    if (unicode::is_letter(cp) || unicode::is_mark(cp) || unicode::is_number(cp) ||
        unicode::is_punct(cp) || unicode::is_symbol(cp)) {
        return false;
    }
    const bool is_z = unicode::is_space(cp) && !(cp >= 0x09 && cp <= 0x0D) && cp != 0x85;
    return !is_z;
}

}  // namespace

NormalizationResult BertNormalizer::normalize(const std::string& text) const {
    struct Item {
        uint32_t cp;
        std::size_t in;  // input byte start of the source code point
    };
    std::vector<Item> items;
    items.reserve(text.size());
    size_t pos = 0;
    while (pos < text.size()) {
        const std::size_t input_start = pos;
        bool valid = true;
        const uint32_t cp = utf8_decode(text, pos, valid);
        if (!valid) {
            pos = input_start + 1;
            items.push_back({0xFFFD, input_start});
            continue;
        }
        items.push_back({cp, input_start});
    }

    // 1. clean_text (pinned 0.22.2 bert.rs do_clean_text): drop NUL / U+FFFD
    //    and "Other" code points (\t \n \r are exempt — the reference's
    //    is_control match arm), then map every Unicode whitespace to ' '.
    if (clean_text_) {
        std::vector<Item> f;
        f.reserve(items.size());
        for (const auto& it : items) {
            const uint32_t cp = it.cp;
            if (cp == 0 || cp == 0xFFFD) continue;
            const bool tab_cr_lf = (cp == 0x09 || cp == 0x0A || cp == 0x0D);
            if (!tab_cr_lf && bert_is_other(cp)) continue;
            f.push_back(unicode::is_space(cp) ? Item{' ', it.in} : it);
        }
        items = std::move(f);
    }

    // 2. handle_chinese_chars: a space on each side of every CJK ideograph
    //    so they become single-character pieces.
    if (handle_chinese_chars_) {
        std::vector<Item> f;
        f.reserve(items.size() * 2);
        for (const auto& it : items) {
            if (bert_is_chinese_char(it.cp)) {
                f.push_back({' ', it.in});
                f.push_back(it);
                f.push_back({' ', it.in});
            } else {
                f.push_back(it);
            }
        }
        items = std::move(f);
    }

    // 3. strip_accents (bert.rs do_strip_accents): NFD then drop Mn.
    //    (The file's null option already resolves to lowercase at load.)
    if (strip_accents_) {
        std::vector<uint32_t> cps;
        std::vector<std::size_t> src_in;
        cps.reserve(items.size());
        src_in.reserve(items.size());
        for (const auto& it : items) {
            cps.push_back(it.cp);
            src_in.push_back(it.in);
        }
        const unicode::detail::Normalized n = unicode::detail::decompose(cps, /*kf=*/false);
        items.clear();
        for (size_t k = 0; k < n.cps.size(); ++k) {
            if (unicode::is_mark_nonspacing(n.cps[k])) continue;
            items.push_back({n.cps[k], src_in[n.orig[k]]});
        }
    }

    // 4. lowercase (Unicode simple case mapping, wheel-pinned table).
    std::string result;
    result.reserve(text.size());
    std::vector<std::pair<size_t, size_t>> offsets;
    offsets.reserve(text.size());
    for (const auto& it : items) {
        std::vector<uint32_t> out(1, it.cp);
        if (lowercase_ && out.size() == 1) {
            if (const unicode::LowercaseEntry* e = find_lowercase(it.cp)) {
                out.assign(e->cps, e->cps + e->n);
            }
        }
        for (const uint32_t o : out) {
            const std::string enc = utf8_encode(o);
            for (size_t b = 0; b < enc.size(); ++b) {
                offsets.push_back({result.size() + b, it.in});
            }
            result += enc;
        }
    }
    return NormalizationResult(std::move(result), std::move(offsets));
}

ReplaceNormalizer::ReplaceNormalizer(std::string pattern, std::string content, bool is_regex)
    : pattern_(std::move(pattern)), content_(std::move(content)), is_regex_(is_regex) {
    if (is_regex_) splitter_ = std::make_shared<tokenizer::RegexSplitter>(pattern_);
}

NormalizationResult ReplaceNormalizer::normalize(const std::string& text) const {
    // Collect the match spans first: literal find-all (left-to-right,
    // non-overlapping) or the regex engine's leftmost-first spans.
    std::vector<std::pair<size_t, size_t>> spans;
    if (!is_regex_) {
        size_t from = 0;
        while (from + pattern_.size() <= text.size()) {
            const size_t hit = text.find(pattern_, from);
            if (hit == std::string::npos) break;
            spans.push_back({hit, hit + pattern_.size()});
            from = hit + std::max<size_t>(pattern_.size(), 1);
        }
    } else {
        spans = splitter_->find(text);
    }

    std::string result;
    result.reserve(text.size());
    std::vector<std::pair<size_t, size_t>> offsets;
    offsets.reserve(text.size());
    size_t prev = 0;
    for (const auto& [a, b] : spans) {
        for (size_t i = prev; i < a; ++i) {
            offsets.push_back({result.size(), i});
            result += text[i];
        }
        // Inserted content maps to the match start (zero-width mapping, as
        // in the reference).
        for (size_t i = 0; i < content_.size(); ++i) {
            offsets.push_back({result.size(), a});
            result += content_[i];
        }
        prev = b;
    }
    for (size_t i = prev; i < text.size(); ++i) {
        offsets.push_back({result.size(), i});
        result += text[i];
    }
    return NormalizationResult(std::move(result), std::move(offsets));
}

namespace {

// Dart double-array entry packing (spm_precompiled 0.1.3, pinned): bit 8 =
// leaf, bit 9 doubles the node offset, bits 10-30 = offset, low 8 bits =
// label (bit 31 marks an invalid label in the reference).
inline bool cm_has_leaf(uint32_t u) {
    return (u >> 8) & 1u;
}
inline uint32_t cm_value(uint32_t u) {
    return u & ((1u << 31) - 1u);
}
inline uint32_t cm_label(uint32_t u) {
    return u & ((1u << 31) | 0xFFu);
}
inline uint32_t cm_offset(uint32_t u) {
    return (u >> 10) << ((u & (1u << 9)) >> 6);
}

}  // namespace

PrecompiledNormalizer::PrecompiledNormalizer(std::string raw) {
    // [u32 LE trie byte length, u32 LE trie entries, \0-terminated strings].
    if (raw.size() < 4) {
        throw std::runtime_error("HF tokenizer: precompiled_charsmap too short");
    }
    uint32_t trie_bytes = 0;
    for (size_t i = 0; i < 4; ++i) {
        trie_bytes |= static_cast<uint32_t>(static_cast<unsigned char>(raw[i])) << (8 * i);
    }
    // 64-bit math: 4 + trie_bytes would wrap in 32 bits for a hostile
    // 0xFFFFFFFC length field, defeating the bounds check.
    if (trie_bytes % 4 != 0 ||
        raw.size() < static_cast<std::size_t>(4) + trie_bytes) {
        throw std::runtime_error("HF tokenizer: truncated precompiled_charsmap");
    }
    const size_t n = trie_bytes / 4;
    trie_.resize(n);
    for (size_t i = 0; i < n; ++i) {
        uint32_t v = 0;
        for (size_t b = 0; b < 4; ++b) {
            v |= static_cast<uint32_t>(static_cast<unsigned char>(raw[4 + 4 * i + b])) << (8 * b);
        }
        trie_[i] = v;
    }
    data_ = raw.substr(4 + trie_bytes);
    // The reference rejects non-UTF-8 replacement data; enforce it here
    // (trust boundary — the file is untrusted input).
    size_t p = 0;
    while (p < data_.size()) {
        bool valid = true;
        utf8_decode(data_, p, valid);
        if (!valid) {
            throw std::runtime_error("HF tokenizer: precompiled_charsmap data is not valid UTF-8");
        }
    }
}

std::optional<std::string> PrecompiledNormalizer::transform(const std::string& chunk) const {
    if (trie_.empty() || chunk.empty()) return std::nullopt;
    std::size_t pos = 0;
    pos ^= cm_offset(trie_[0]);
    if (pos >= trie_.size()) return std::nullopt;
    for (size_t i = 0; i < chunk.size(); ++i) {
        const uint32_t c = static_cast<unsigned char>(chunk[i]);
        if (c == 0) break;
        pos ^= c;
        if (pos >= trie_.size()) return std::nullopt;
        const uint32_t unit = trie_[pos];
        if (cm_label(unit) != c) return std::nullopt;
        pos ^= cm_offset(unit);
        if (pos >= trie_.size()) return std::nullopt;
        if (cm_has_leaf(unit)) {
            // First (shortest) prefix with a leaf wins, as in the reference.
            const uint32_t v = cm_value(trie_[pos]);
            if (v >= data_.size()) return std::nullopt;
            std::size_t j = v;
            while (j < data_.size() && data_[j] != '\0') ++j;
            return data_.substr(v, j - v);
        }
    }
    return std::nullopt;
}

NormalizationResult PrecompiledNormalizer::normalize(const std::string& text) const {
    std::string result;
    result.reserve(text.size());
    std::vector<std::pair<size_t, size_t>> offsets;
    offsets.reserve(text.size());
    size_t pos = 0;
    while (pos < text.size()) {
        const std::size_t input_start = pos;
        bool valid = true;
        const uint32_t cp = utf8_decode(text, pos, valid);
        const uint32_t eff = valid ? cp : 0xFFFD;
        if (!valid) pos = input_start + 1;
        const std::string part = utf8_encode(eff);
        const std::optional<std::string> norm = transform(part);
        const std::string& out = norm ? *norm : part;
        for (size_t b = 0; b < out.size(); ++b) {
            offsets.push_back({result.size() + b, input_start});
        }
        result += out;
    }
    return NormalizationResult(std::move(result), std::move(offsets));
}

} // namespace tekom
