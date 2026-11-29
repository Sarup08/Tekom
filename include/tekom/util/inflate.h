#pragma once

/**
 * @brief Shared zlib/deflate inflate (RFC 1950 / RFC 1951).
 *
 * tekom has zero package dependencies; image and PDF decode both need inflate
 * (PNG IDAT chunks and PDF FlateDecode streams). This file is the single
 * shared implementation.
 *
 * Handles: stored blocks, fixed Huffman blocks, dynamic Huffman blocks, and
 * the zlib wrapper (CMF/FLG header + adler32 trailer). Throws
 * std::runtime_error with a useful message on any malformed input.
 */

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace tekom::util {

/** Inflate a zlib-wrapped stream. Returns the decompressed bytes. */
std::vector<uint8_t> inflate_zlib(const uint8_t* data, size_t size);

}  // namespace tekom::util
