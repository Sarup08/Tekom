#pragma once
#include "mlx_engine/tokenizer/tokenizer_base.h"
#include <vector>
#include <string>
#include <unordered_map>
#include <cstdint>

namespace mlx_engine {

/**
 * @brief A single token piece in the unigram vocabulary.
 */
struct SentencePiece {
    std::string text;
    uint32_t id;

    SentencePiece() : id(0) {}
    SentencePiece(std::string t, uint32_t i) : text(std::move(t)), id(i) {}
};

/**
 * @brief Unigram tokenizer.
 *
 * Implements greedy longest-match-first decoding against a flat vocabulary.
 * Uses utf8_decode for safe multi-byte character iteration.
 *
 * Algorithm:
 * 1. At each position, find the longest prefix in vocab_
 * 2. If found, emit its ID and advance by match length
 * 3. If not found, emit unk_token_id_ and advance by one character
 */
class UnigramTokenizer : public ITokenizer {
public:
    /**
     * @brief Construct a unigram tokenizer.
     *
     * @param pieces Vector of sentence pieces (token string + ID)
     * @param unk_token_id ID for unknown tokens (default: 0)
     *
     * @throws std::runtime_error if pieces is empty or contains duplicate IDs
     */
    UnigramTokenizer(std::vector<SentencePiece> pieces, uint32_t unk_token_id = 0);

    /**
     * @brief Encode text into token IDs using greedy longest-match.
     * @param text Input text
     * @return Vector of token IDs
     */
    std::vector<uint32_t> encode(const std::string& text) const override;

    /**
     * @brief Decode token IDs back into text.
     * @param tokens Vector of token IDs
     * @return Decoded text string
     */
    std::string decode(const std::vector<uint32_t>& tokens) const override;

    /**
     * @brief Get tokenizer type.
     * @return "unigram"
     */
    std::string type() const override { return "unigram"; }

    /**
     * @brief Get vocabulary size.
     * @return Number of tokens in the vocabulary
     */
    size_t vocab_size() const override { return pieces_.size(); }

private:
    std::vector<SentencePiece> pieces_;
    std::unordered_map<std::string, uint32_t> vocab_;
    std::unordered_map<uint32_t, std::string> reverse_vocab_;
    uint32_t unk_token_id_;
};

} // namespace mlx_engine
