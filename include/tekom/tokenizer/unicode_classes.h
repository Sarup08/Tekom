#pragma once
//
// Unicode general-category range tables used by the BPE pretokenizer.
//
// The LLAMA3 pretokenizer regex uses \p{L} (letter) and \p{N} (number),
// which std::regex does not support. These tables are the exact code-point
// sets matched by those property classes (generated from the `regex`
// module's Unicode tables; see the generator note in
// src/tokenizer/unicode_classes.cpp). Lookups are binary searches over
// (first, last) ranges.
//
#include <cstddef>
#include <cstdint>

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
inline bool is_space(uint32_t cp) {
    // Matches \s for str patterns: [\t\n\v\f\r] plus Unicode White_Space.
    return (cp >= 0x09 && cp <= 0x0D) || cp == 0x20 || cp == 0x85 || cp == 0xA0 ||
           cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 ||
           cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

}  // namespace tekom::unicode
