#pragma once
//
// Unicode general-category range tables used by the regex splitter.
//
// HF pre-tokenizer, tiktoken and llama.cpp preset regexes use property
// classes (\p{L}, \p{Lu}, \p{N}, \p{M}, \p{P}, \p{S}, ...) which
// std::regex does not support. These tables are the exact code-point sets
// matched by those classes (generated from the `regex` module's Unicode
// tables; see the generator note in src/tokenizer/unicode_classes.cpp).
// Lookups are binary searches over (first, last) ranges.
//
#include <cstddef>
#include <cstdint>
#include <string>

namespace tekom::unicode {

struct Range {
    uint32_t first;
    uint32_t last;
};

// \p{L} -- Unicode letters (Lu, Ll, Lt, Lm, Lo).
extern const Range kLetterRanges[];
extern const std::size_t kLetterRangeCount;

// \p{N} -- Unicode numbers (Nd, Nl, No).
extern const Range kNumberRanges[];
extern const std::size_t kNumberRangeCount;

// \p{M} -- Unicode marks (Mn, Mc, Me). Used by HF pre-tokenizer regexes.
extern const Range kMarkRanges[];
extern const std::size_t kMarkRangeCount;

// \p{Mn} -- nonspacing marks (the subset \p{M} drops for accent stripping;
// BertNormalizer / StripAccents remove exactly these after decomposition).
extern const Range kNonspacingMarkRanges[];
extern const std::size_t kNonspacingMarkRangeCount;

// Letter subcategories (o200k / FLINT / GPT4O pre-tokenizer letter classes).
extern const Range kUpperLetterRanges[];
extern const std::size_t kUpperLetterRangeCount;
extern const Range kTitleCaseRanges[];
extern const std::size_t kTitleCaseRangeCount;
extern const Range kLowerLetterRanges[];
extern const std::size_t kLowerLetterRangeCount;
extern const Range kModifierLetterRanges[];
extern const std::size_t kModifierLetterRangeCount;
extern const Range kOtherLetterRanges[];
extern const std::size_t kOtherLetterRangeCount;

// \p{P} / \p{S} (llama.cpp default / DeepSeek-3 / Spark2.5 presets).
extern const Range kPunctRanges[];
extern const std::size_t kPunctRangeCount;
extern const Range kSymbolRanges[];
extern const std::size_t kSymbolRangeCount;

inline bool in_ranges(const Range* ranges, std::size_t count, uint32_t cp) {
    std::size_t lo = 0, hi = count;
    while (lo < hi) {
        const std::size_t mid = lo + (hi - lo) / 2;
        if (ranges[mid].first <= cp) {
            if (cp <= ranges[mid].last) return true;
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return false;
}

inline bool is_letter(uint32_t cp) {
    return in_ranges(kLetterRanges, kLetterRangeCount, cp);
}
inline bool is_number(uint32_t cp) {
    return in_ranges(kNumberRanges, kNumberRangeCount, cp);
}
inline bool is_mark(uint32_t cp) {
    return in_ranges(kMarkRanges, kMarkRangeCount, cp);
}
inline bool is_mark_nonspacing(uint32_t cp) {
    return in_ranges(kNonspacingMarkRanges, kNonspacingMarkRangeCount, cp);
}
inline bool is_upper_letter(uint32_t cp) {
    return in_ranges(kUpperLetterRanges, kUpperLetterRangeCount, cp);
}
inline bool is_titlecase(uint32_t cp) {
    return in_ranges(kTitleCaseRanges, kTitleCaseRangeCount, cp);
}
inline bool is_lowercase(uint32_t cp) {
    return in_ranges(kLowerLetterRanges, kLowerLetterRangeCount, cp);
}
inline bool is_modifier_letter(uint32_t cp) {
    return in_ranges(kModifierLetterRanges, kModifierLetterRangeCount, cp);
}
inline bool is_other_letter(uint32_t cp) {
    return in_ranges(kOtherLetterRanges, kOtherLetterRangeCount, cp);
}
inline bool is_punct(uint32_t cp) {
    return in_ranges(kPunctRanges, kPunctRangeCount, cp);
}
inline bool is_symbol(uint32_t cp) {
    return in_ranges(kSymbolRanges, kSymbolRangeCount, cp);
}

// Decode one UTF-8 code point at s[i]; advances i by the sequence length.
// Invalid or truncated bytes decode to U+FFFD and advance by 1. Shared by
// the regex splitter and the flat-vocab tokenizer (the BPE tokenizer keeps
// its own private copy in bpe_tokenizer.cpp).
inline uint32_t utf8_next(const std::string& s, size_t& i) {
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

inline bool is_space(uint32_t cp) {
    // Matches \s for str patterns: [\t\n\v\f\r] plus Unicode White_Space.
    return (cp >= 0x09 && cp <= 0x0D) || cp == 0x20 || cp == 0x85 || cp == 0xA0 ||
           cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 ||
           cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

}  // namespace tekom::unicode
