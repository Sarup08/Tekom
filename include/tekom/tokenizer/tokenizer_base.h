#pragma once
#include <string>
#include <vector>
#include <cstdint>

namespace tekom {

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
     * @brief Decode with special-token handling (HF `skip_special_tokens`).
     *
     * Default: identical to decode(tokens) — only tokenizers with a notion
     * of special tokens (byte-level BPE with added tokens) override this.
     * @param tokens Vector of token IDs
     * @param skip_special_tokens Drop special-token contents before decoding
     */
    virtual std::string decode(const std::vector<uint32_t>& tokens,
                               bool skip_special_tokens) const {
        (void)skip_special_tokens;
        return decode(tokens);
    }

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

    /**
     * @brief Get the end-of-sequence token ID.
     *
     * The autoregressive loop uses this to know when generation should stop.
     * Default 0 = "no explicit EOS" — the caller then still stops on token 0
     * (the fallback EOS). Only the `Tokenizer` orchestrator overrides this (it
     * learns the id from GGUF metadata or a sidecar); the internal sub-tokenizers
     * keep the default since the model never holds them directly.
     * @return EOS token ID, or 0 if unset
     */
    virtual int32_t eos_token_id() const { return 0; }
};

} // namespace tekom
