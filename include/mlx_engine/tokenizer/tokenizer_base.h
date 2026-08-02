#pragma once
#include <string>
#include <vector>
#include <cstdint>

namespace mlx_engine {

/**
 * @brief Abstract base interface for all tokenizers.
 *
 * Provides the core encode/decode contract. All tokenizer implementations
 * (BPE, WordPiece, etc.) inherit from this interface.
 */
class ITokenizer {
public:
    virtual ~ITokenizer() = default;

    /**
     * @brief Encode text into a sequence of token IDs.
     * @param text Input text string
     * @return Vector of token IDs (uint32_t)
     */
    virtual std::vector<uint32_t> encode(const std::string& text) const = 0;

    /**
     * @brief Decode a sequence of token IDs back into text.
     * @param tokens Vector of token IDs
     * @return Decoded text string
     */
    virtual std::string decode(const std::vector<uint32_t>& tokens) const = 0;

    /**
     * @brief Get the tokenizer type name.
     * @return String identifying the tokenizer type (e.g., "bpe", "wordpiece")
     */
    virtual std::string type() const = 0;

    /**
     * @brief Get the vocabulary size.
     * @return Number of tokens in the vocabulary
     */
    virtual size_t vocab_size() const = 0;
};

} // namespace mlx_engine
