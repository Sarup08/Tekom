#pragma once
#include "tekom/tokenizer/unicode_classes.h"
#include <cstddef>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace tekom {

/**
 * @brief One added token for the leftmost-longest pre-encode scan.
 *
 * Pinned v0.22.2 pipeline semantics (SpecialSegmentIterator over
 * added_vocabulary, applied to the normalized text BEFORE the
 * pre-tokenizer): the text is walked leftmost-longest over the added
 * tokens; each match emits its id directly and the unmatched gaps go to
 * the core's normal piece encoder. Boundary flags (added_vocabulary.rs):
 * single_word = both adjacent chars must not be unicode \w (else the
 * match is discarded and the scan jumps past it, no shorter-prefix
 * retry); lstrip/rstrip = absorb the adjacent whitespace run.
 *
 * Shared by the BPE core and the Unigram-Viterbi core (both must match
 * the wheel); `special` is a decode-time flag (skip_special_tokens).
 */
struct AddedTokenSpec {
    std::string content;
    uint32_t id = 0;
    bool special = false;
    bool single_word = false;
    bool lstrip = false;
    bool rstrip = false;
};

/// Added-token trie node: code point -> child; `id` >= 0 marks a terminal
/// holding the index into the spec list.
struct AddedTokenTrieNode {
    std::map<uint32_t, size_t> next;
    int id = -1;
};

/// Build the code-point trie over `specs`; throws on duplicate content.
inline std::vector<AddedTokenTrieNode> build_added_token_trie(
    const std::vector<AddedTokenSpec>& specs) {
    std::vector<AddedTokenTrieNode> trie;
    trie.push_back(AddedTokenTrieNode());
    for (size_t t = 0; t < specs.size(); ++t) {
        size_t node = 0;
        const std::string& s = specs[t].content;
        for (size_t i = 0; i < s.size();) {
            size_t n = i;
            const uint32_t cp = unicode::utf8_next(s, n);
            i = n;
            auto it = trie[node].next.find(cp);
            if (it != trie[node].next.end()) {
                node = it->second;
            } else {
                const size_t new_idx = trie.size();
                trie.emplace_back();
                trie[node].next.emplace(cp, new_idx);
                node = new_idx;
            }
        }
        if (trie[node].id >= 0) {
            throw std::runtime_error(
                "duplicate added-token content: '" + s + "'");
        }
        trie[node].id = static_cast<int>(t);
    }
    return trie;
}

/**
 * @brief Leftmost-longest added-token scan (see AddedTokenSpec).
 *
 * @param text Normalized text to scan.
 * @param specs Added tokens (the trie terminals index into this list).
 * @param trie  Code-point trie over the specs (build_added_token_trie).
 * @param encode_gap Callable returning the ids for an unmatched substring.
 * @param ids   Receives the gap ids and the matched spec ids in order.
 */
template <typename GapEncoder>
void added_token_scan(const std::string& text,
                      const std::vector<AddedTokenSpec>& specs,
                      const std::vector<AddedTokenTrieNode>& trie,
                      GapEncoder encode_gap, std::vector<uint32_t>& ids) {
    // Decode text to code points + byte offsets; the trie walk is
    // leftmost-longest: at each position take the deepest terminal
    // reached, else advance one code point. Gaps go to encode_gap.
    std::vector<uint32_t> cps;
    std::vector<size_t> byte_of;
    cps.reserve(text.size());
    byte_of.reserve(text.size());
    for (size_t i = 0; i < text.size();) {
        size_t n = i;
        cps.push_back(unicode::utf8_next(text, n));
        byte_of.push_back(i);
        i = n;
    }

    const size_t n = cps.size();
    // unicode \w for single_word: letters, digits, underscore (pinned
    // v0.22.2 added_vocabulary.rs; oracle-verified incl. digits/underscore).
    const auto is_word = [](uint32_t c) {
        return c == '_' || unicode::is_letter(c) || unicode::is_number(c);
    };

    size_t gap_start = 0;  // code-point index
    size_t i = 0;
    while (i < n) {
        // Walk the trie as far as it goes, remembering the deepest
        // TERMINAL on the path (a shorter match wins when the path
        // continues through a non-terminal, e.g. tokens "ab" and "abcd"
        // on text "abc").
        size_t node = 0;
        int best_tok = -1;
        size_t best_end = i;
        size_t j = i;
        while (j < n) {
            auto it = trie[node].next.find(cps[j]);
            if (it == trie[node].next.end()) break;
            node = it->second;
            ++j;
            if (trie[node].id >= 0) {
                best_tok = trie[node].id;
                best_end = j;
            }
        }
        if (best_tok >= 0) {
            const AddedTokenSpec& at = specs[static_cast<size_t>(best_tok)];
            // single_word: the chars adjacent to the CONTENT (not the
            // lstrip/rstrip-extended span) must not be \w, else the match
            // is discarded and the scan jumps PAST the discarded match.
            if (at.single_word) {
                const bool prev_word = i > 0 && is_word(cps[i - 1]);
                const bool next_word = best_end < n && is_word(cps[best_end]);
                if (prev_word || next_word) {
                    i = best_end;
                    continue;
                }
            }
            // lstrip: absorb the preceding whitespace run (clamped at the
            // previous match end). rstrip: absorb the following run.
            size_t start = i;
            if (at.lstrip) {
                while (start > gap_start && unicode::is_space(cps[start - 1])) {
                    --start;
                }
            }
            size_t end = best_end;
            if (at.rstrip) {
                while (end < n && unicode::is_space(cps[end])) {
                    ++end;
                }
            }
            // Flush gap before the match, then emit the match.
            if (start > gap_start) {
                std::vector<uint32_t> gap_ids =
                    encode_gap(text.substr(byte_of[gap_start],
                                           byte_of[start] - byte_of[gap_start]));
                ids.insert(ids.end(), gap_ids.begin(), gap_ids.end());
            }
            ids.push_back(at.id);
            i = end;
            gap_start = end;
        } else {
            ++i;
        }
    }
    if (gap_start < n) {
        std::vector<uint32_t> gap_ids =
            encode_gap(text.substr(byte_of[gap_start],
                                   text.size() - byte_of[gap_start]));
        ids.insert(ids.end(), gap_ids.begin(), gap_ids.end());
    }
}

}  // namespace tekom
