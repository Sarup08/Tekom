#pragma once
//
// RegexSplitter — a small regex engine for the HF `Split` pre-tokenizer.
//
// Implements the subset of PCRE / Python-`regex` semantics that the
// tokenizer.json / tiktoken / llama.cpp pre-tokenizer patterns in the wild
// need (Qwen, Cyber-Tiel, GPT-2, cl100k, o200k, llama.cpp presets):
//   - alternation |, capturing and non-capturing groups, (?i: ...) scope
//     and unscoped (?i)
//   - lookaheads (?=...) and (?!...)
//   - greedy AND lazy quantifiers ? * + {n} {n,} {n,m} (and {n,m}?);
//     possessive (trailing +, e.g. a++ / a{2,}+) is honored: the quantifier
//     commits to the maximum repetition count and never gives back
//   - anchors ^ and $ ($ also matches before a final newline, as in Python)
//   - character classes with ranges, escapes \n \r \t \f \v \\ \] \^ \- and
//     the property classes \s \S \p{L} \p{N} \p{M} \p{Lu} \p{Lt} \p{Lm}
//     \p{Lo} \p{P} \p{S} and their \P{...} negations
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
