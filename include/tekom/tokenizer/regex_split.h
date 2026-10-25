#pragma once
//
// RegexSplitter — a small regex engine for the HF `Split` pre-tokenizer.
//
// Implements the subset of PCRE / Python-`regex` semantics that the
// tokenizer.json pre-tokenizer patterns in the wild need (Qwen, Cyber-Tiel,
// GPT-2 ByteLevel):
//   - alternation |, capturing and non-capturing groups, (?i: ...) scope
//   - lookaheads (?=...) and (?!...)
//   - greedy quantifiers ? * + {n} {n,m} (lazy/possessive: unsupported)
//   - character classes with ranges, escapes \n \r \t \f \v \\ \] \^ \- and
//     the property classes \s \S \p{L} \p{N} \p{M}
//
// Semantics are leftmost-first (PCRE backtracking), matching Python's
// `regex` module. As in finditer, an empty match advances the search by one
// code point. Unsupported constructs throw std::runtime_error.
//
#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace tekom::tokenizer {

enum class SplitBehavior {
    Isolated,  // keep only the matched pieces (HF "Isolated")
    Removed,   // keep only the unmatched gaps (HF "Removed")
};

class RegexSplitter {
public:
    struct Impl;  // pimpl; defined in regex_split.cpp

    explicit RegexSplitter(std::string pattern);
    ~RegexSplitter();                       // defined in the .cpp, where Impl
                                            // is complete (pimpl)
    RegexSplitter(RegexSplitter&&) noexcept;
    RegexSplitter& operator=(RegexSplitter&&) noexcept;
    RegexSplitter(const RegexSplitter&) = delete;
    RegexSplitter& operator=(const RegexSplitter&) = delete;

    // Non-overlapping leftmost-first match spans, UTF-8 byte offsets.
    std::vector<std::pair<std::size_t, std::size_t>> find(const std::string& text) const;

    // Split `text` per `behavior`; spans in UTF-8 byte offsets, in order.
    std::vector<std::pair<std::size_t, std::size_t>> split(
        const std::string& text, SplitBehavior behavior) const;

private:
    std::unique_ptr<Impl> impl_;
};

}  // namespace tekom::tokenizer
