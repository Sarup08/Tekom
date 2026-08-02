#pragma once
#include <string>
#include <cstdint>
#include <cstddef>

namespace mlx_engine {

/**
 * @brief Decode a single UTF-8 sequence starting at position pos.
 *
 * @param s Input string
 * @param pos Index into s (advanced past the decoded sequence on success)
 * @param valid Output: set to false if an invalid sequence is encountered
 * @return Decoded codepoint, or 0 on error
 */
uint32_t utf8_decode(const std::string& s, size_t& pos, bool& valid);

/**
 * @brief Encode a codepoint as UTF-8 bytes.
 *
 * @param cp Unicode codepoint (must be valid: 0..0x10FFFF, non-surrogate)
 * @return UTF-8 encoded string
 */
std::string utf8_encode(uint32_t cp);

/**
 * @brief Validate a string as well-formed UTF-8.
 *
 * Thread-safe (no global state). Returns true if every byte sequence in s
 * is a valid UTF-8 encoding of a non-surrogate codepoint <= U+10FFFF.
 */
bool utf8_validate(const std::string& s);

} // namespace mlx_engine
