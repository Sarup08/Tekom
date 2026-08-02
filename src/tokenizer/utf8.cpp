#include "mlx_engine/tokenizer/utf8.h"
#include <cstring>

namespace mlx_engine {

namespace {

constexpr uint32_t MAX_CODEPOINT = 0x10FFFF;
constexpr uint32_t SURROGATE_LOW = 0xD800;
constexpr uint32_t SURROGATE_HIGH = 0xDFFF;

inline bool is_continuation_byte(uint8_t b) {
    return (b & 0xC0) == 0x80;
}

inline int sequence_length(uint8_t first) {
    if (first < 0x80) return 1;
    if ((first & 0xE0) == 0xC0) return 2;
    if ((first & 0xF0) == 0xE0) return 3;
    if ((first & 0xF8) == 0xF0) return 4;
    return 0; // invalid
}

inline uint32_t compute_min_for_length(int len) {
    switch (len) {
        case 1: return 0x0000;
        case 2: return 0x0080;
        case 3: return 0x0800;
        case 4: return 0x10000;
        default: return 0;
    }
}

} // namespace

uint32_t utf8_decode(const std::string& s, size_t& pos, bool& valid) {
    if (pos >= s.size()) {
        valid = false;
        return 0;
    }

    uint8_t first = static_cast<uint8_t>(s[pos]);
    int len = sequence_length(first);

    if (len == 0) {
        // Invalid leading byte
        valid = false;
        pos++;
        return 0;
    }

    // Check we have enough bytes
    if (pos + len > s.size()) {
        valid = false;
        return 0;
    }

    // Check continuation bytes
    for (int i = 1; i < len; i++) {
        uint8_t byte = static_cast<uint8_t>(s[pos + i]);
        if (!is_continuation_byte(byte)) {
            valid = false;
            return 0;
        }
    }

    // Decode codepoint
    uint32_t cp = 0;
    switch (len) {
        case 1:
            cp = first;
            break;
        case 2:
            cp = (first & 0x1F) << 6;
            cp |= (static_cast<uint8_t>(s[pos + 1]) & 0x3F);
            break;
        case 3:
            cp = (first & 0x0F) << 12;
            cp |= (static_cast<uint8_t>(s[pos + 1]) & 0x3F) << 6;
            cp |= (static_cast<uint8_t>(s[pos + 2]) & 0x3F);
            break;
        case 4:
            cp = (first & 0x07) << 18;
            cp |= (static_cast<uint8_t>(s[pos + 1]) & 0x3F) << 12;
            cp |= (static_cast<uint8_t>(s[pos + 2]) & 0x3F) << 6;
            cp |= (static_cast<uint8_t>(s[pos + 3]) & 0x3F);
            break;
    }

    // Advance position past the sequence
    pos += len;

    // Check for overlong encoding
    uint32_t min_cp = compute_min_for_length(len);
    if (cp < min_cp) {
        valid = false;
        return 0;
    }

    // Check for surrogates
    if (cp >= SURROGATE_LOW && cp <= SURROGATE_HIGH) {
        valid = false;
        return 0;
    }

    // Check max codepoint
    if (cp > MAX_CODEPOINT) {
        valid = false;
        return 0;
    }

    return cp;
}

std::string utf8_encode(uint32_t cp) {
    std::string result;

    if (cp < 0x80) {
        result += static_cast<char>(cp);
    } else if (cp < 0x800) {
        result += static_cast<char>(0xC0 | (cp >> 6));
        result += static_cast<char>(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        if (cp >= SURROGATE_LOW && cp <= SURROGATE_HIGH) {
            // Surrogates cannot be encoded
            return "";
        }
        result += static_cast<char>(0xE0 | (cp >> 12));
        result += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        result += static_cast<char>(0x80 | (cp & 0x3F));
    } else if (cp <= MAX_CODEPOINT) {
        result += static_cast<char>(0xF0 | (cp >> 18));
        result += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
        result += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        result += static_cast<char>(0x80 | (cp & 0x3F));
    } else {
        // Invalid codepoint
        return "";
    }

    return result;
}

bool utf8_validate(const std::string& s) {
    size_t pos = 0;
    bool valid = true;

    while (pos < s.size() && valid) {
        utf8_decode(s, pos, valid);
    }

    return valid;
}

} // namespace mlx_engine
