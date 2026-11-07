#pragma once
#include "tekom/tokenizer/tokenizer_base.h"
#include <functional>
#include <unordered_map>
#include <string>
#include <vector>
#include <cstdint>

namespace tekom {

/**
 * @brief WordPiece tokenizer.
 *
 * Implements the WordPiece algorithm used in BERT and related models.
 * Uses longest-match-first greedy decoding (Max Subword Algorithm).
 *
 * Words are split into subwords using a vocabulary lookup:
 * - Try the longest possible prefix that exists in the vocabulary
 * - If no prefix matches, use the unknown token
 * - Mark subword continuations with the continuation marker (typically "##")
 */
class WordPieceTokenizer : public ITokenizer {
public:
    // Pluggable pre-tokenizer (HF path): text -> pieces. When set, encode()
    // splits on its pieces instead of whitespace / llama.cpp WPM rules.
    using PreTokenize = std::function<std::vector<std::string>(const std::string&)>;

    /**
     * @brief Construct a WordPiece tokenizer.
     *
     * @param vocab Map from token string to token ID
     * @param unk_token_id ID for unknown tokens (default: 100)
     * @param continuation_marker String marking subword continuations (default: "##")
     * @param max_chars_per_word Maximum characters to try per subword (default: 100)
     * @param word_start_marker Prepend to each word before matching (the GGUF
     *        bert WPM phantom space "▁"; empty = HF style, first subword
     *        matched as-is)
     * @param drop_word_on_oov Whole-word-UNK semantics (pinned tokenizers
     *        0.22.2 WordPiece::tokenize for the HF path; llama.cpp WPM for
     *        GGUF): a word longer than max_chars_per_word code points, or a
     *        word with any OOV fragment, yields ONE unk; false = legacy
     *        one-unk-per-codepoint
     * @param gguf_wpm llama.cpp GGUF-embedded WPM mode: words are pre-split
     *        on whitespace, punctuation, ASCII symbols and CJK (llama.cpp
     *        llm_tokenizer_wpm::preprocess), subwords are matched as raw
     *        substrings of "word_start_marker + word" (markers are baked
     *        into the stored token text; no continuation marker is
     *        synthesized), and decode unescapes the word-start marker to a
     *        space while passing the unk token through verbatim
     * @param pre_tokenize Optional pre-tokenizer (see PreTokenize)
     *
     * @throws std::runtime_error if vocab is empty
     */
    WordPieceTokenizer(
        std::unordered_map<std::string, uint32_t> vocab,
        uint32_t unk_token_id = 100,
        std::string continuation_marker = "##",
        size_t max_chars_per_word = 100,
        std::string word_start_marker = "",
        bool drop_word_on_oov = false,
        bool gguf_wpm = false,
        PreTokenize pre_tokenize = nullptr
    );

    /**
     * @brief Encode text into token IDs using WordPiece.
     *
     * Text is first split on whitespace, then each word is split into subwords
     * using longest-match-first greedy decoding.
     *
     * @param text Input text
     * @return Vector of token IDs
     */
    std::vector<uint32_t> encode(const std::string& text) const override;

    /**
     * @brief Decode token IDs back into text.
     *
     * @param tokens Vector of token IDs
     * @return Decoded text string with spaces between words
     */
    std::string decode(const std::vector<uint32_t>& tokens) const override;

    /**
     * @brief Get tokenizer type.
     * @return "wordpiece"
     */
    std::string type() const override { return "wordpiece"; }

    /**
     * @brief Get vocabulary size.
     * @return Number of tokens in the vocabulary
     */
    size_t vocab_size() const override { return vocab_.size(); }

private:
    std::unordered_map<std::string, uint32_t> vocab_;
    std::unordered_map<uint32_t, std::string> reverse_vocab_;
    uint32_t unk_token_id_;
    std::string continuation_marker_;
    size_t max_chars_per_word_;
    std::string word_start_marker_;
    bool drop_word_on_oov_;
    bool gguf_wpm_;
    PreTokenize pre_tokenize_;

    /**
     * @brief Split a single word into subwords using longest-match-first.
     *
     * @param word Input word
     * @return Vector of token IDs for the subwords
     */
    std::vector<uint32_t> split_word(const std::string& word) const;

    /**
     * @brief llama.cpp WPM word preprocessing: split text into words on
     *        whitespace, with punctuation / ASCII symbols / CJK each
     *        becoming a single-char word (mirrors
     *        llm_tokenizer_wpm::preprocess, sans strip_accents which the
     *        ASCII-only normalizer already skipped).
     */
    std::vector<std::string> preprocess_words(const std::string& text) const;
};

} // namespace tekom
