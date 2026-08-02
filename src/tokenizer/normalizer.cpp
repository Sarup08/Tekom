#include "mlx_engine/tokenizer/normalizer.h"
#include "mlx_engine/tokenizer/utf8.h"
#include <cctype>

namespace mlx_engine {

NormalizationResult LowercaseNormalizer::normalize(const std::string& text) const {
    std::string result;
    result.reserve(text.size());
    std::vector<std::pair<size_t, size_t>> offsets;
    offsets.reserve(text.size());

    size_t pos = 0;
    while (pos < text.size()) {
        size_t input_start = pos;
        bool valid = true;
        uint32_t cp = utf8_decode(text, pos, valid);

        if (!valid) {
            // Invalid UTF-8, pass through as-is (shouldn't happen with valid input)
            result += text[input_start];
            offsets.push_back({result.size() - 1, input_start});
            continue;
        }

        // Check if this is an uppercase ASCII letter
        if (cp >= 0x41 && cp <= 0x5A) { // A-Z
            // Convert to lowercase (ASCII, so single byte)
            char lower = static_cast<char>(cp + 32);
            result += lower;
            offsets.push_back({result.size() - 1, input_start});
        } else {
            // Pass through unchanged
            std::string encoded = utf8_encode(cp);
            result += encoded;
            offsets.push_back({result.size() - 1, input_start});
        }
    }

    return NormalizationResult(std::move(result), std::move(offsets));
}

NormalizationResult StripNormalizer::normalize(const std::string& text) const {
    if (text.empty()) {
        return NormalizationResult("", {});
    }

    // Find start of non-whitespace
    size_t start = 0;
    bool valid = true;
    size_t pos = 0;

    while (pos < text.size()) {
        uint32_t cp = utf8_decode(text, pos, valid);
        if (!valid) break;

        // Check if this is whitespace (space, tab, newline, carriage return, etc.)
        bool is_ws = (cp == 0x0020 || cp == 0x0009 || cp == 0x000A || cp == 0x000D ||
                      cp == 0x00A0 || cp == 0x1680 || cp == 0x2000 || cp == 0x2001 ||
                      cp == 0x2002 || cp == 0x2003 || cp == 0x2004 || cp == 0x2005 ||
                      cp == 0x2006 || cp == 0x2007 || cp == 0x2008 || cp == 0x2009 ||
                      cp == 0x200A || cp == 0x2028 || cp == 0x2029 || cp == 0x202F ||
                      cp == 0x205F || cp == 0x3000 || cp == 0xFEFF);

        if (!is_ws) {
            start = pos - utf8_encode(cp).size();
            break;
        }
    }

    // Find end of non-whitespace
    size_t end = text.size();
    pos = 0;
    size_t last_non_ws = 0;

    while (pos < text.size()) {
        uint32_t cp = utf8_decode(text, pos, valid);
        if (!valid) break;

        bool is_ws = (cp == 0x0020 || cp == 0x0009 || cp == 0x000A || cp == 0x000D ||
                      cp == 0x00A0 || cp == 0x1680 || cp == 0x2000 || cp == 0x2001 ||
                      cp == 0x2002 || cp == 0x2003 || cp == 0x2004 || cp == 0x2005 ||
                      cp == 0x2006 || cp == 0x2007 || cp == 0x2008 || cp == 0x2009 ||
                      cp == 0x200A || cp == 0x2028 || cp == 0x2029 || cp == 0x202F ||
                      cp == 0x205F || cp == 0x3000 || cp == 0xFEFF);

        if (!is_ws) {
            last_non_ws = pos;
        }
    }

    end = last_non_ws;

    // Extract the stripped text
    std::string result = text.substr(start, end - start);

    // Build byte offsets
    std::vector<std::pair<size_t, size_t>> offsets;
    offsets.reserve(result.size());
    for (size_t i = 0; i < result.size(); i++) {
        offsets.push_back({i, start + i});
    }

    return NormalizationResult(std::move(result), std::move(offsets));
}

SequenceNormalizer::SequenceNormalizer(std::vector<std::unique_ptr<INormalizer>> normalizers)
    : normalizers_(std::move(normalizers)) {}

NormalizationResult SequenceNormalizer::normalize(const std::string& text) const {
    if (normalizers_.empty()) {
        std::vector<std::pair<size_t, size_t>> offsets;
        offsets.reserve(text.size());
        for (size_t i = 0; i < text.size(); i++) {
            offsets.push_back({i, i});
        }
        return NormalizationResult(text, std::move(offsets));
    }

    // Initialize with identity mapping
    NormalizationResult current;
    current.text = text;
    current.byte_offsets.reserve(text.size());
    for (size_t i = 0; i < text.size(); i++) {
        current.byte_offsets.push_back({i, i});
    }

    // Apply each normalizer in sequence
    for (const auto& normalizer : normalizers_) {
        NormalizationResult next = normalizer->normalize(current.text);

        // Update byte offsets to map back to original input
        std::vector<std::pair<size_t, size_t>> updated_offsets;
        updated_offsets.reserve(next.text.size());

        for (size_t i = 0; i < next.text.size(); i++) {
            // next.byte_offsets[i] maps output byte i to intermediate input byte
            // current.byte_offsets[intermediate_input_byte] maps intermediate input byte to original input byte
            size_t intermediate_pos = next.byte_offsets[i].second;
            if (intermediate_pos < current.byte_offsets.size()) {
                updated_offsets.push_back({i, current.byte_offsets[intermediate_pos].second});
            } else {
                updated_offsets.push_back({i, intermediate_pos});
            }
        }

        current.text = std::move(next.text);
        current.byte_offsets = std::move(updated_offsets);
    }

    return current;
}

} // namespace mlx_engine
