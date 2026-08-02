#pragma once
#include <string>
#include <vector>
#include <memory>
#include <utility>

namespace mlx_engine {

/**
 * @brief Result of normalization: transformed text with byte offset tracking.
 *
 * byte_offsets[i] = {output_byte_pos, input_byte_pos} maps each byte in the
 * normalized string back to its position in the original input.
 */
struct NormalizationResult {
    std::string text;
    std::vector<std::pair<size_t, size_t>> byte_offsets;

    NormalizationResult() = default;
    NormalizationResult(std::string t, std::vector<std::pair<size_t, size_t>> offsets)
        : text(std::move(t)), byte_offsets(std::move(offsets)) {}
};

/**
 * @brief Abstract base class for text normalizers.
 */
class INormalizer {
public:
    virtual ~INormalizer() = default;

    /**
     * @brief Normalize text, returning transformed text with byte offset tracking.
     * @param text Input text
     * @return NormalizationResult with transformed text and byte offsets
     */
    virtual NormalizationResult normalize(const std::string& text) const = 0;
};

/**
 * @brief Converts uppercase ASCII letters to lowercase.
 *
 * Multi-byte UTF-8 characters are passed through unchanged.
 */
class LowercaseNormalizer : public INormalizer {
public:
    NormalizationResult normalize(const std::string& text) const override;
};

/**
 * @brief Strips leading and trailing whitespace.
 *
 * Uses utf8_decode to correctly identify Unicode whitespace boundaries.
 */
class StripNormalizer : public INormalizer {
public:
    NormalizationResult normalize(const std::string& text) const override;
};

/**
 * @brief Chains multiple normalizers in sequence.
 *
 * Each normalizer receives the output of the previous one, with byte offsets
 * propagated through the chain to maintain mapping to the original input.
 */
class SequenceNormalizer : public INormalizer {
public:
    /**
     * @brief Construct with a sequence of normalizers.
     * @param normalizers Owned normalizers, executed in order
     */
    explicit SequenceNormalizer(std::vector<std::unique_ptr<INormalizer>> normalizers);

    NormalizationResult normalize(const std::string& text) const override;

private:
    std::vector<std::unique_ptr<INormalizer>> normalizers_;
};

} // namespace mlx_engine
