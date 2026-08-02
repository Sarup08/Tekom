#include "mlx_engine/tokenizer/pretokenizer.h"
#include "mlx_engine/tokenizer/utf8.h"

namespace mlx_engine {

namespace {

bool is_whitespace_cp(uint32_t cp) {
    return cp == 0x0020 || cp == 0x0009 || cp == 0x000A || cp == 0x000D ||
           cp == 0x00A0 || cp == 0x1680 || cp == 0x2000 || cp == 0x2001 ||
           cp == 0x2002 || cp == 0x2003 || cp == 0x2004 || cp == 0x2005 ||
           cp == 0x2006 || cp == 0x2007 || cp == 0x2008 || cp == 0x2009 ||
           cp == 0x200A || cp == 0x2028 || cp == 0x2029 || cp == 0x202F ||
           cp == 0x205F || cp == 0x3000 || cp == 0xFEFF;
}

bool is_digit_cp(uint32_t cp) {
    // ASCII digits
    if (cp >= 0x30 && cp <= 0x39) return true;
    // Unicode digits (decimal digits in various scripts)
    if (cp >= 0x0660 && cp <= 0x0669) return true; // Arabic-Indic
    if (cp >= 0x06F0 && cp <= 0x06F9) return true; // Extended Arabic-Indic
    if (cp >= 0x0966 && cp <= 0x096F) return true; // Devanagari
    if (cp >= 0x09E6 && cp <= 0x09EF) return true; // Bengali
    if (cp >= 0x0A66 && cp <= 0x0A6F) return true; // Gurmukhi
    if (cp >= 0x0AE6 && cp <= 0x0AEF) return true; // Gujarati
    if (cp >= 0x0B66 && cp <= 0x0B6F) return true; // Oriya
    if (cp >= 0x0BE6 && cp <= 0x0BEF) return true; // Tamil
    if (cp >= 0x0C66 && cp <= 0x0C6F) return true; // Telugu
    if (cp >= 0x0CE6 && cp <= 0x0CEF) return true; // Kannada
    if (cp >= 0x0D66 && cp <= 0x0D6F) return true; // Malayalam
    if (cp >= 0x0E50 && cp <= 0x0E59) return true; // Thai
    if (cp >= 0x0ED0 && cp <= 0x0ED9) return true; // Lao
    if (cp >= 0x0F20 && cp <= 0x0F29) return true; // Tibetan
    if (cp >= 0x1040 && cp <= 0x1049) return true; // Myanmar
    if (cp >= 0x1090 && cp <= 0x1099) return true; // Myanmar Shani
    if (cp >= 0x17E0 && cp <= 0x17E9) return true; // Khmer
    if (cp >= 0x17F0 && cp <= 0x17F9) return true; // Mon
    if (cp >= 0x1810 && cp <= 0x1819) return true; // Mongolian
    if (cp >= 0x1946 && cp <= 0x194F) return true; // Limbu
    if (cp >= 0x19D0 && cp <= 0x19D9) return true; // Tai Viet
    if (cp >= 0x1A80 && cp <= 0x1A89) return true; // Tai Tham
    if (cp >= 0x1A90 && cp <= 0x1A99) return true; // Tai Tham
    if (cp >= 0x1B50 && cp <= 0x1B59) return true; // Balinese
    if (cp >= 0x1BB0 && cp <= 0x1BB9) return true; // Sundanese
    if (cp >= 0x1C40 && cp <= 0x1C49) return true; // Lepcha
    if (cp >= 0x1C50 && cp <= 0x1C59) return true; // Ol Chiki
    if (cp >= 0xA620 && cp <= 0xA629) return true; // Vai
    if (cp >= 0xA8D0 && cp <= 0xA8D9) return true; // Saurashtra
    if (cp >= 0xA900 && cp <= 0xA909) return true; // Java
    if (cp >= 0xA9D0 && cp <= 0xA9D9) return true; // Javanese
    if (cp >= 0xABF0 && cp <= 0xABF9) return true; // Meetei Mayek
    return false;
}

} // namespace

std::vector<Split> WhitespacePreTokenizer::pre_tokenize(const std::string& text) const {
    std::vector<Split> splits;
    if (text.empty()) return splits;

    size_t pos = 0;
    size_t segment_start = 0;
    bool valid = true;
    uint32_t first_cp = utf8_decode(text, pos, valid);
    bool in_whitespace = is_whitespace_cp(first_cp);

    while (pos < text.size()) {
        size_t char_start = pos;
        valid = true;
        uint32_t cp = utf8_decode(text, pos, valid);
        if (!valid) break;

        bool current_is_ws = is_whitespace_cp(cp);

        // If we're switching from whitespace to non-whitespace or vice versa
        if (current_is_ws != in_whitespace) {
            // Emit the previous segment
            splits.emplace_back(segment_start, char_start, text.substr(segment_start, char_start - segment_start));
            segment_start = char_start;
            in_whitespace = current_is_ws;
        }
    }

    // Emit the final segment
    splits.emplace_back(segment_start, text.size(), text.substr(segment_start, text.size() - segment_start));

    return splits;
}

std::vector<Split> DigitsPreTokenizer::pre_tokenize(const std::string& text) const {
    std::vector<Split> splits;
    if (text.empty()) return splits;

    size_t pos = 0;
    size_t segment_start = 0;
    bool valid = true;
    uint32_t first_cp = utf8_decode(text, pos, valid);
    bool in_digits = is_digit_cp(first_cp);

    while (pos < text.size()) {
        size_t char_start = pos;
        valid = true;
        uint32_t cp = utf8_decode(text, pos, valid);
        if (!valid) break;

        bool current_is_digit = is_digit_cp(cp);

        // If we're switching from digits to non-digits or vice versa
        if (current_is_digit != in_digits) {
            // Emit the previous segment
            splits.emplace_back(segment_start, char_start, text.substr(segment_start, char_start - segment_start));
            segment_start = char_start;
            in_digits = current_is_digit;
        }
    }

    // Emit the final segment
    splits.emplace_back(segment_start, text.size(), text.substr(segment_start, text.size() - segment_start));

    return splits;
}

SequencePreTokenizer::SequencePreTokenizer(std::vector<std::unique_ptr<IPreTokenizer>> pre_tokenizers)
    : pre_tokenizers_(std::move(pre_tokenizers)) {}

std::vector<Split> SequencePreTokenizer::pre_tokenize(const std::string& text) const {
    if (pre_tokenizers_.empty()) {
        return {Split(0, text.size(), text)};
    }

    std::vector<Split> current_splits = pre_tokenizers_[0]->pre_tokenize(text);

    // Apply remaining pre-tokenizers
    for (size_t i = 1; i < pre_tokenizers_.size(); i++) {
        // Concatenate all splits from the previous step into a single string
        std::string combined;
        combined.reserve(text.size());
        for (const auto& split : current_splits) {
            combined += split.text;
        }

        // Re-tokenize the combined string
        current_splits = pre_tokenizers_[i]->pre_tokenize(combined);
    }

    return current_splits;
}

} // namespace mlx_engine
