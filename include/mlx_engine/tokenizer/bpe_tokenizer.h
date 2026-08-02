#pragma once
#include "mlx_engine/tokenizer/tokenizer_base.h"
#include <unordered_map>
#include <map>
#include <vector>
#include <string>
#include <cstdint>
#include <memory>
#include <queue>
#include <functional>

namespace mlx_engine {

/**
 * @brief Byte-Pair Encoding (BPE) tokenizer.
 *
 * Implements the BPE algorithm with an optimized priority-queue-based merge
 * sequence for O(N log N) encoding complexity instead of naive O(N^2).
 *
 * Supports byte-level BPE (GPT-2/Llama style) via chars_to_bytes/bytes_to_chars.
 */
class BPETokenizer : public ITokenizer {
public:
    /**
     * @brief Construct a BPE tokenizer from vocabulary and merge rules.
     *
     * @param vocab Map from token string to token ID
     * @param merges Vector of merge pairs (left, right) in priority order (highest first)
     * @param unk_token_id ID for unknown tokens (default: 0)
     * @param end_of_word_token Optional end-of-word marker token ID
     *
     * @throws std::runtime_error if vocab is empty or merge rules reference unknown tokens
     */
    BPETokenizer(
        std::unordered_map<std::string, uint32_t> vocab,
        std::vector<std::pair<std::string, std::string>> merges,
        uint32_t unk_token_id = 0,
        uint32_t end_of_word_token = 0
    );

    /**
     * @brief Encode text into token IDs using BPE.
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
     * @return "bpe"
     */
    std::string type() const override { return "bpe"; }

    /**
     * @brief Get vocabulary size.
     * @return Number of tokens in the vocabulary
     */
    size_t vocab_size() const override { return vocab_.size(); }

    /**
     * @brief Convert a string to its byte-level representation.
     *
     * Each character is replaced by its byte values (0x00-0xFF) prefixed with
     * special markers. This is used for byte-level BPE tokenizers.
     *
     * @param s Input string
     * @return Byte-level representation
     */
    static std::string chars_to_bytes(const std::string& s);

    /**
     * @brief Convert byte-level representation back to string.
     *
     * @param bytes Byte-level representation
     * @return Original string
     */
    static std::string bytes_to_chars(const std::string& bytes);

private:
    std::unordered_map<std::string, uint32_t> vocab_;
    std::map<std::pair<uint32_t, uint32_t>, size_t> merge_rules_;
    uint32_t unk_token_id_;
    uint32_t end_of_word_token_;

    /**
     * @brief BPE encode with priority-queue optimization.
     *
     * Uses a min-heap to track the highest-priority merge rule among adjacent
     * token pairs, achieving O(N log N) instead of O(N^2).
     *
     * @param token_ids Initial token IDs (from character/byte splitting)
     * @return Merged token IDs
     */
    std::vector<uint32_t> bpe_encode(const std::vector<uint32_t>& token_ids) const;

    /**
     * @brief Priority queue node for merge tracking.
     */
    struct MergeNode {
        size_t priority;
        size_t left_index;
        size_t right_index;

        bool operator>(const MergeNode& other) const {
            return priority > other.priority;
        }
    };
};

} // namespace mlx_engine
