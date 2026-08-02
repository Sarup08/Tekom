#pragma once
#include <string>
#include <vector>
#include <memory>
#include <utility>

namespace mlx_engine {

/**
 * @brief Represents a split in the tokenized text.
 *
 * start and end are byte positions in the original input string.
 */
struct Split {
    size_t start;
    size_t end;
    std::string text;

    Split() : start(0), end(0) {}
    Split(size_t s, size_t e, std::string t) : start(s), end(e), text(std::move(t)) {}
};

/**
 * @brief Abstract base class for pre-tokenizers.
 */
class IPreTokenizer {
public:
    virtual ~IPreTokenizer() = default;

    /**
     * @brief Pre-tokenize text into splits.
     * @param text Input text
     * @return Vector of splits with byte positions
     */
    virtual std::vector<Split> pre_tokenize(const std::string& text) const = 0;
};

/**
 * @brief Splits text on whitespace boundaries.
 *
 * Uses utf8_decode to correctly identify Unicode whitespace codepoints.
 * Whitespace sequences are preserved as separate splits.
 */
class WhitespacePreTokenizer : public IPreTokenizer {
public:
    std::vector<Split> pre_tokenize(const std::string& text) const override;
};

/**
 * @brief Splits text on digit boundaries.
 *
 * Consecutive digits form a single split, non-digits form separate splits.
 * Uses utf8_decode to correctly handle multi-byte digit codepoints.
 */
class DigitsPreTokenizer : public IPreTokenizer {
public:
    std::vector<Split> pre_tokenize(const std::string& text) const override;
};

/**
 * @brief Chains multiple pre-tokenizers in sequence.
 *
 * Each pre-tokenizer receives the output of the previous one.
 */
class SequencePreTokenizer : public IPreTokenizer {
public:
    /**
     * @brief Construct with a sequence of pre-tokenizers.
     * @param pre_tokenizers Owned pre-tokenizers, executed in order
     */
    explicit SequencePreTokenizer(std::vector<std::unique_ptr<IPreTokenizer>> pre_tokenizers);

    std::vector<Split> pre_tokenize(const std::string& text) const override;

private:
    std::vector<std::unique_ptr<IPreTokenizer>> pre_tokenizers_;
};

} // namespace mlx_engine
