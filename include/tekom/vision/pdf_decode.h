#pragma once

/**
 * @brief PDF decode — hand-rolled, page text + embedded images, zero deps.
 *
 * Reads a PDF document and returns per-page text and decoded images. Images of
 * a full-page-image (scanned) page are handed to the vision pipeline (the VLM
 * reads the text in the image); text pages are extracted as plain strings.
 *
 * Hand-rolled per the vision-track ADR (0002, decision 4): no poppler / PDFIO /
 * zlib-package — tekom is dependency-free by design. The shared zlib inflate
 * core (tekom::util) decodes FlateDecode streams.
 *
 * Scope / explicit limitations (loud errors, not silent wrong output):
 *   - xref table AND xref streams (both), direct-page objects, no page trees
 *     beyond recursion into /Kids.
 *   - Text: content-stream text ops (BT/ET, Tj/TJ); text is taken as literal
 *     strings (no ToUnicode font mapping — bytes are as-stored). No OCR.
 *   - Images: /Subtype /Image with /Filter /FlateDecode (raw samples, no
 *     /Predictor) or /DCTDecode (JPEG — reuses the Track-1 decoder). Color
 *     spaces /DeviceRGB, /DeviceGray, /DeviceCMYK (8-bit). JBIG2/CCITT/JPX/
 *     LZW/ASCIIHex/`Predictor`/Indexed/ICCBased — loud error.
 *   - No full-page rasterizer: a page with no extracted text and at least one
 *     decoded image is a full-page-image page; pdf_page_image() returns its
 *     largest image for the vision pipeline.
 */

#include <cstdint>
#include <string>
#include <vector>

#include "tekom/vision/image_decode.h"

namespace tekom {

/** One decoded PDF page. */
struct PdfPage {
    int page_number = 0;                 // 1-based
    int width = 0;                       // MediaBox width in points
    int height = 0;                      // MediaBox height in points
    std::string text;                     // newline-separated text objects
    std::vector<DecodedImage> images;     // decoded images drawn by the page

    /** True when the page has no extracted text and at least one image —
     *  the signature of a full-page-image (scanned) page. */
    bool is_image_page() const { return text.empty() && !images.empty(); }
};

/** Decoded PDF document. */
struct PdfDocument {
    int page_count = 0;
    std::vector<PdfPage> pages;
};

/** Magic-detect and parse a PDF buffer. Throws std::runtime_error with context. */
PdfDocument decode_pdf(const uint8_t* data, size_t size);

/** Same, reading from a file (throws std::runtime_error on unreadable file). */
PdfDocument decode_pdf_file(const std::string& path);

/**
 * Largest decoded image of a page (by pixel area) — the full-page-image hand-
 * off for the vision pipeline. Throws std::runtime_error when the page has no
 * images.
 */
DecodedImage pdf_page_image(const PdfPage& page);

}  // namespace tekom
