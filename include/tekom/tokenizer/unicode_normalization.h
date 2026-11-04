#pragma once
//
// Unicode NFC/NFKC normalization for the HF "normalizer" (NFC / NFKC).
//
// Direct port of CPython 3.13's Modules/unicodedata.c normalization
// algorithm (nfd_nfkd: stack decomposition + stable canonical reordering;
// nfc_nfkc: forward composition scan with combining-class blocking and
// Hangul LVT composition), driven by the tables in
// src/tokenizer/unicode_normalization.cpp (generated from the same UCD;
// see tests/tokenizer/fixtures/gen_normalization.py). Verified against
// unicodedata.normalize in test_unicode_normalization.cpp.
//
// - kCanonicalDecompose: cp -> NFD components (Hangul syllables excluded,
//   they decompose by the LVT formula).
// - kCompatDecompose: cp -> full NFKD expansion (only when it differs from
//   the canonical one; the two tables are disjoint because a code point has
//   at most one decomposition mapping in the UCD).
// - kComposeNfc / kComposeNfk: (a, b) -> c, derived empirically so
//   Canonical_Composition_Exclusions + the NoBreak rule apply exactly.
// - kCcc: canonical combining classes (nonzero only).
//
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "tekom/tokenizer/normalizer.h"
#include "tekom/tokenizer/utf8.h"
#include "tekom/tokenizer/unicode_classes.h"

namespace tekom::unicode {

struct DecomposeEntry {
    uint32_t cp;
    uint8_t count;
    uint32_t cps[20];  // Max NFKD expansion in UCD 16 is 18 components.
};

struct ComposeEntry {
    uint64_t key;  // (a << 32) | b
    uint32_t cp;   // composed code point
};

struct CccEntry {
    uint32_t cp;
    uint8_t ccc;
};

extern const DecomposeEntry kCanonicalDecompose[];
extern const DecomposeEntry kCompatDecompose[];
extern const ComposeEntry kComposeNfc[];
extern const ComposeEntry kComposeNfk[];
extern const CccEntry kCcc[];
extern const std::size_t kCanonicalDecomposeCount;
extern const std::size_t kCompatDecomposeCount;
extern const std::size_t kComposeNfcCount;
extern const std::size_t kComposeNfkCount;
extern const std::size_t kCccCount;

// Hangul LVT constants (modern jamo only; matches the UCD formula as
// implemented by CPython 3.13 / tokenizers: the 19 modern L, 21 V and the
// 27 T jamo U+11A8..U+11C2 map to T index 1..27, T index 0 is the filler
// (no jamo); old jamo (U+1113..U+115E, U+1198..U+11A7) never compose).
constexpr uint32_t kHangulSBase = 0xAC00;
constexpr uint32_t kHangulSCount = 11172;
constexpr uint32_t kHangulLBase = 0x1100;
constexpr uint32_t kHangulLCount = 19;
constexpr uint32_t kHangulVBase = 0x1161;
constexpr uint32_t kHangulVCount = 21;
constexpr uint32_t kHangulTJamoLo = 0x11A8;
constexpr uint32_t kHangulTJamoHi = 0x11C3;  // exclusive; 27 jamo
constexpr uint32_t kHangulTCount = 28;

namespace detail {

inline const DecomposeEntry* find_decompose(const DecomposeEntry* table,
                                            std::size_t count, uint32_t cp) {
    std::size_t lo = 0, hi = count;
    while (lo < hi) {
        const std::size_t mid = lo + (hi - lo) / 2;
        if (table[mid].cp < cp) lo = mid + 1;
        else if (table[mid].cp > cp) hi = mid;
        else return &table[mid];
    }
    return nullptr;
}

inline uint8_t ccc_of(uint32_t cp) {
    std::size_t lo = 0, hi = kCccCount;
    while (lo < hi) {
        const std::size_t mid = lo + (hi - lo) / 2;
        if (kCcc[mid].cp < cp) lo = mid + 1;
        else if (kCcc[mid].cp > cp) hi = mid;
        else return kCcc[mid].ccc;
    }
    return 0;
}

inline uint32_t compose_of(const ComposeEntry* table, std::size_t count,
                           uint32_t a, uint32_t b) {
    const uint64_t key = (static_cast<uint64_t>(a) << 32) | b;
    std::size_t lo = 0, hi = count;
    while (lo < hi) {
        const std::size_t mid = lo + (hi - lo) / 2;
        if (table[mid].key < key) lo = mid + 1;
        else if (table[mid].key > key) hi = mid;
        else return table[mid].cp;
    }
    return 0;
}

// cps + parallel orig: orig[i] = index of the input code point output cp i
// derives from (first original source of composed/decomposed characters).
struct Normalized {
    std::vector<uint32_t> cps;
    std::vector<std::size_t> orig;
};

// NFD/NFKD phase: stack decomposition (canonical for NFD; canonical + full
// compatibility closure for NFKD), Hangul syllables to L V (T), then a
// stable sort to non-decreasing combining class within each maximal run of
// combining characters (CPython canonical_ordering_sort).
// shortcut: O(n^2) insertion sort per run (CPython switches to counting
// sort at 20); real text runs are a handful of marks. Upgrade if a long
// adversarial combining run ever shows up.
inline Normalized decompose(const std::vector<uint32_t>& in, bool kf) {
    Normalized out;
    out.cps.reserve(in.size() * 2);
    out.orig.reserve(in.size() * 2);
    std::vector<uint32_t> stack;
    std::vector<std::size_t> stack_o;
    stack.reserve(64);
    stack_o.reserve(64);
    for (std::size_t i = 0; i < in.size(); ++i) {
        stack.push_back(in[i]);
        stack_o.push_back(i);
        while (!stack.empty()) {
            const uint32_t code = stack.back();
            stack.pop_back();
            const std::size_t o = stack_o.back();
            stack_o.pop_back();
            // Hangul syllable -> L V (T).
            if (code >= kHangulSBase && code < kHangulSBase + kHangulSCount) {
                const uint32_t s = code - kHangulSBase;
                const uint32_t lv = s / kHangulTCount;
                const uint32_t t = s % kHangulTCount;
                out.cps.push_back(kHangulLBase + lv / kHangulVCount);
                out.orig.push_back(o);
                out.cps.push_back(kHangulVBase + lv % kHangulVCount);
                out.orig.push_back(o);
                if (t) {
                    out.cps.push_back(kHangulTJamoLo + (t - 1));
                    out.orig.push_back(o);
                }
                continue;
            }
            const DecomposeEntry* e = find_decompose(
                kCanonicalDecompose, kCanonicalDecomposeCount, code);
            if (!e && kf) {
                e = find_decompose(kCompatDecompose, kCompatDecomposeCount, code);
            }
            if (!e) {
                out.cps.push_back(code);
                out.orig.push_back(o);
                continue;
            }
            // Push components reversed so they pop in order (LIFO).
            for (int j = static_cast<int>(e->count) - 1; j >= 0; --j) {
                stack.push_back(e->cps[j]);
                stack_o.push_back(o);
            }
        }
    }
    // Canonical reordering: stable sort to non-decreasing ccc per run.
    std::size_t i = 0;
    while (i < out.cps.size()) {
        const uint8_t prev0 = ccc_of(out.cps[i]);
        if (prev0 == 0) {
            ++i;
            continue;
        }
        const std::size_t run_start = i;
        uint8_t prev = prev0;
        bool needs_sort = false;
        ++i;
        while (i < out.cps.size()) {
            const uint8_t cur = ccc_of(out.cps[i]);
            if (cur == 0) break;
            if (prev > cur) needs_sort = true;
            prev = cur;
            ++i;
        }
        if (!needs_sort) continue;
        // Insertion sort over [run_start, i).
        for (std::size_t a = run_start + 1; a < i; ++a) {
            const uint32_t code = out.cps[a];
            const std::size_t o = out.orig[a];
            const uint8_t c = ccc_of(code);
            std::size_t j = a;
            while (j > run_start && ccc_of(out.cps[j - 1]) > c) {
                out.cps[j] = out.cps[j - 1];
                out.orig[j] = out.orig[j - 1];
                --j;
            }
            out.cps[j] = code;
            out.orig[j] = o;
        }
    }
    return out;
}

// NFC/NFKC phase: single forward pass over the decomposed run — Hangul L V
// (T) composed inline, then a per-base scan that composes (base, mark)
// pairs, blocking on combining classes exactly as CPython does: a mark with
// class >= the blocker's class stays uncomposed (the blocker is emitted
// later); a mark with a higher class that IS combinable composes across the
// blocker.
inline Normalized compose(const Normalized& in, bool kf) {
    const std::vector<uint32_t>& data = in.cps;
    const std::size_t len = data.size();
    Normalized out;
    out.cps.reserve(len);
    out.orig.reserve(len);
    const ComposeEntry* table = kf ? kComposeNfk : kComposeNfc;
    const std::size_t tcount = kf ? kComposeNfkCount : kComposeNfcCount;
    std::vector<std::size_t> skipped;  // consumed mark positions in `data`
    std::size_t i = 0;
    while (i < len) {
        // Drop a position consumed by an earlier composition.
        bool dropped = false;
        for (std::size_t s = 0; s < skipped.size(); ++s) {
            if (skipped[s] == i) {
                skipped[s] = skipped.back();
                skipped.pop_back();
                ++i;
                dropped = true;
                break;
            }
        }
        if (dropped) continue;
        const uint32_t code = data[i];
        // Hangul L V (T) composition (modern jamo only).
        if (code >= kHangulLBase && code < kHangulLBase + kHangulLCount &&
            i + 1 < len && data[i + 1] >= kHangulVBase &&
            data[i + 1] < kHangulVBase + kHangulVCount) {
            const uint32_t li = code - kHangulLBase;
            const uint32_t vi = data[i + 1] - kHangulVBase;
            uint32_t syl = kHangulSBase + (li * kHangulVCount + vi) * kHangulTCount;
            std::size_t j = i + 2;
            if (j < len && data[j] >= kHangulTJamoLo && data[j] < kHangulTJamoHi) {
                syl += data[j] - kHangulTJamoLo + 1;  // jamo -> T index 1..27
                ++j;
            }
            out.cps.push_back(syl);
            out.orig.push_back(in.orig[i]);
            i = j;  // consumed V (and T) are jumped over, like CPython.
            continue;
        }
        uint32_t base = code;
        out.cps.push_back(base);
        out.orig.push_back(in.orig[i]);
        std::size_t i1 = i + 1;
        uint8_t comb = 0;  // combining class of the current blocker mark
        while (i1 < len) {
            const uint32_t code1 = data[i1];
            const uint8_t comb1 = ccc_of(code1);
            if (comb) {
                if (comb1 == 0) break;
                if (comb >= comb1) {
                    ++i1;  // blocked; keep the old blocker
                    continue;
                }
            }
            const uint32_t comp = compose_of(table, tcount, base, code1);
            if (comp == 0) {
                // not_combinable: starter ends the window, otherwise this
                // mark becomes the (higher-class) blocker.
                if (comb1 == 0) break;
                comb = comb1;
                ++i1;
                continue;
            }
            base = comp;
            out.cps.back() = base;  // replace the window's output
            skipped.push_back(i1);
            ++i1;
        }
        ++i;
    }
    return out;
}

}  // namespace detail

// NFC/NFKC a string of code points (orig[k] = input index output cp k
// derives from).
inline detail::Normalized normalize(const std::vector<uint32_t>& in, bool kf) {
    return detail::compose(detail::decompose(in, kf), kf);
}

}  // namespace tekom::unicode

namespace tekom {

/**
 * @brief Unicode NFC / NFKC / NFD / NFKD normalizer (HF "normalizer" type).
 *
 * Port of CPython's unicodedata.normalize; see unicode_normalization.h.
 * NFD / NFKD run the decomposition phase only (no composition).
 */
class UnicodeNormalizer : public INormalizer {
public:
    enum class Form { NFC, NFKC, NFD, NFKD };

    explicit UnicodeNormalizer(Form form) : form_(form) {}

    NormalizationResult normalize(const std::string& text) const override {
        // Decode input to code points, remembering each one's byte start.
        std::vector<uint32_t> cps;
        std::vector<std::size_t> starts;
        cps.reserve(text.size());
        starts.reserve(text.size());
        std::size_t p = 0;
        while (p < text.size()) {
            starts.push_back(p);
            cps.push_back(unicode::utf8_next(text, p));
        }
        const bool compose = (form_ == Form::NFC || form_ == Form::NFKC);
        const unicode::detail::Normalized n = compose
            ? unicode::normalize(cps, form_ == Form::NFKC)
            : unicode::detail::decompose(cps, form_ == Form::NFKD);
        std::string result;
        result.reserve(text.size());
        std::vector<std::pair<std::size_t, std::size_t>> offsets;
        offsets.reserve(text.size());
        for (std::size_t k = 0; k < n.cps.size(); ++k) {
            const std::string enc = utf8_encode(n.cps[k]);
            const std::size_t in_start = starts[n.orig[k]];
            for (std::size_t b = 0; b < enc.size(); ++b) {
                offsets.push_back({result.size() + b, in_start});
            }
            result += enc;
        }
        return NormalizationResult(std::move(result), std::move(offsets));
    }

private:
    Form form_;
};

}  // namespace tekom
