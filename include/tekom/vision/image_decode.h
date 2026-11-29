#pragma once

/**
 * @brief Image decoding — hand-rolled PNG + baseline JPEG, zero dependencies.
 *
 * Both formats decode into a plain (uint8 RGB, width, height) buffer ready to
 * feed the vision pipeline directly (resize_bilinear + normalize_image).
 *
 * Hand-rolled per the vision-track ADR (0002, decision 3): no libpng, no
 * libjpeg, no zlib/stb packages — tekom is dependency-free by design. The
 * zlib inflate core is shared (tekom::util, in include/tekom/util/inflate.h).
 *
 * Scope / explicit limitations:
 *   - PNG: IHDR/PLTE/IDAT/IEND/tRNS, color types 0/2/3/4/6, bit depths 8 and 16.
 *          Interlaced (Adam7) images throw (loud error, not silent wrong output).
 *          Alpha is dropped (RGB output); 16-bit channels keep the high byte.
 *   - JPEG: baseline DCT (SOF0, Huffman-coded) with Y/Cb/Cr 3:2/1:1 or 4:2:0
 *           sub-sampling, 8-bit. Progressive JPEGs, 16-bit precision, and
 *           anything else throw with context.
 *   - Both: GGUF-style defensive parsing — magic bytes, structural constraints,
 *           bounds-checked reads; every failure throws std::runtime_error with
 *           a message identifying the failing chunk/segment.
 *
 * Output is uint8 RGB (alpha dropped). 16-bit PNG/JPEG channels keep the high
 * byte (the honest 8-bit rendering: value >> 8).
 */

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace tekom {

/** Decoded image: row-major uint8 RGB buffer [height * width * 3]. */
struct DecodedImage {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgb;   // [height * width * 3] row-major
};

/**
 * Magic-detect and decode a PNG or JPEG.
 * @throws std::runtime_error with a useful message on malformed input.
 */
DecodedImage decode_image(const uint8_t* data, size_t size);

/** Same, reading from a file (throws std::runtime_error on unreadable file). */
DecodedImage decode_image_file(const std::string& path);

/** PNG decoder (magic bytes required). */
DecodedImage decode_png(const uint8_t* data, size_t size);

/** Baseline JPEG decoder (magic bytes required). */
DecodedImage decode_jpeg(const uint8_t* data, size_t size);

}  // namespace tekom
