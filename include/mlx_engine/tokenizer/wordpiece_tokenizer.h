#pragma once
#include "mlx_engine/tokenizer/tokenizer_base.h"
#include <unordered_map>
#include <string>
#include <vector>
#include <cstdint>

namespace mlx_engine {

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
    /**
     * @brief Construct a WordPiece tokenizer.
     *
     * @param vocab Map from token string to token ID
     * @param unk_token_id ID for unknown tokens (default: 100)
     * @param continuation_marker String marking subword continuations (default: "##")
     * @param max_chars_per_word Maximum characters to try per subword (default: 100)
     *
     * @throws std::runtime_error if vocab is empty
     */
    WordPieceTokenizer(
        std::unordered_map<std::string, uint32_t> vocab,
        uint32_t unk_token_id = 100,
        std::string continuation_marker = "##",
        size_t max_chars_per_word = 100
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

    /**
     * @brief Split a single word into subwords using longest-match-first.
     *
     * @param word Input word
     * @return Vector of token IDs for the subwords
     */
    std::vector<uint32_t> split_word(const std::string& word) const;
};

} // namespace mlx_engine
