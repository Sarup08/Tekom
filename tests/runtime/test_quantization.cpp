// Coverage:
//   quantization GGUF size formulas, Q4_0/Q8_0/F16/BF16 dequant correctness, FP8 E4M3 + IQ8_S decode, unsupported-type errors, weight-dispatcher path selection, FP8 E5M2 subnormals, GEMV kernels, executor quant integration
// Run: ctest --output-on-failure
#include "tekom/runtime/weight_dispatcher.h"

#include <iostream>
#include <fstream>
#include <vector>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <stdexcept>
#include <memory>
#include <map>
#include <string>
#include <random>

#include "tekom/test/test_graph.h"
#include "tekom/test/test_common.h"
#include "tekom/core/types.h"
#include "tekom/core/tensor.h"
#include "tekom/core/memory.h"
#include "tekom/core/quantization.h"
#include "tekom/backend/cpu/cpu_backend.h"
#include "tekom/backend/cpu/cpu_allocator.h"
#include "tekom/runtime/transformer_executor.h"
#include "tekom/model/llama_context.h"
#include "tekom/model/llama_model.h"
#include "tekom/ir/gguf_parser.h"
#include "tekom/test/synthetic_model.h"

using namespace tekom;
using namespace tekom::test;

// ============================================================================
// GGUF File Writer Helpers
// ============================================================================

static void w_u32(std::ofstream& f, uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); }
static void w_u64(std::ofstream& f, uint64_t v) { f.write(reinterpret_cast<const char*>(&v), 8); }
static void w_i64(std::ofstream& f, int64_t v)  { f.write(reinterpret_cast<const char*>(&v), 8); }
static void w_str(std::ofstream& f, const std::string& s) {
    w_u64(f, s.size());
    f.write(s.data(), s.size());
}

// Write a minimal GGUF v2 file with one tensor of the given quant type.
// Returns the file path. The tensor data is written at the correct offset.
static std::string write_gguf_one_tensor(const std::string& path,
                                          const std::string& name,
                                          const std::vector<int64_t>& shape,
                                          uint32_t quant_type,
                                          const std::vector<uint8_t>& data) {
    std::ofstream f(path, std::ios::binary);

    // Header
    w_u32(f, 0x46554747);  // magic "gguf"
    w_u32(f, 2);           // version
    w_u64(f, 1);           // tensor_count
    w_u64(f, 0);           // metadata_count

    // Tensor info
    w_str(f, name);
    w_u32(f, static_cast<uint32_t>(shape.size()));
    for (auto d : shape) w_i64(f, d);
    w_u32(f, quant_type);

    // Per the GGUF spec, the tensor `offset` field is RELATIVE TO THE TENSOR
    // DATA SECTION — the end of the header + tensor-info table, padded up to the
    // global alignment (default 32) — NOT to the start of the file. We place this
    // single tensor right at the start of the data section, so its offset is 0.
    // Header: 4+4+8+8 = 24
    // Tensor info: name(8+len) + ndim(4) + dims(8*ndim) + type(4) + offset(8)
    size_t name_bytes = 8 + name.size();
    size_t tensor_info_bytes = name_bytes + 4 + 8 * shape.size() + 4 + 8;
    size_t infos_end = 24 + tensor_info_bytes;
    size_t data_start = (infos_end + 31) / 32 * 32;  // pad up to 32
    w_u64(f, 0);  // offset relative to the tensor data section

    // Pad the header+tensor-info region up to data_start
    size_t current = infos_end;
    while (current < data_start) { f.put(0); current++; }

    // Tensor data
    f.write(reinterpret_cast<const char*>(data.data()), data.size());
    f.close();
    return path;
}

// ============================================================================
// Reference dequantization (independent implementations for cross-check)
// ============================================================================

// Reference Q4_0 dequant: matches the canonical dequantize_row_q4_0 exactly.
static std::vector<float> ref_dequant_q4_0(const uint8_t* data, int64_t nelem) {
    std::vector<float> out(nelem, 0.0f);
    for (int64_t b = 0; b < (nelem + 31) / 32; ++b) {
        uint16_t d16;
        std::memcpy(&d16, data + b * 18, 2);
        float d = f16_to_float(d16);  // the Q4_0 scale is stored as f16 (half)
        const uint8_t* qs = data + b * 18 + 2;
        for (int64_t j = 0; j < 16 && b * 32 + j < nelem; ++j) {
            int x0 = (qs[j] & 0x0F) - 8;
            int x1 = (qs[j] >> 4) - 8;
            out[b * 32 + j] = static_cast<float>(x0) * d;
            if (b * 32 + j + 16 < nelem)
                out[b * 32 + j + 16] = static_cast<float>(x1) * d;
        }
    }
    return out;
}

// Reference Q8_0 dequant: matches the canonical dequantize_row_q8_0 exactly.
static std::vector<float> ref_dequant_q8_0(const uint8_t* data, int64_t nelem) {
    std::vector<float> out(nelem, 0.0f);
    for (int64_t b = 0; b < (nelem + 31) / 32; ++b) {
        uint16_t d16;
        std::memcpy(&d16, data + b * 34, 2);
        float d = f16_to_float(d16);  // the Q8_0 scale is stored as f16 (half)
        const int8_t* qs = reinterpret_cast<const int8_t*>(data + b * 34 + 2);
        for (int64_t j = 0; j < 32 && b * 32 + j < nelem; ++j) {
            out[b * 32 + j] = static_cast<float>(qs[j]) * d;
        }
    }
    return out;
}

// Encode a float as bf16 (truncate mantissa, no rounding needed for test values)
static uint16_t f32_to_bf16(float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, 4);
    return static_cast<uint16_t>(bits >> 16);
}

// Encode a float as f16 (IEEE binary16). The test scales are all exactly
// representable in f16 (1.0/2.0/0.5/-1.0), so only the normal range is needed.
static uint16_t f32_to_f16(float v) {
    uint32_t f;
    std::memcpy(&f, &v, 4);
    const uint32_t sign = (f >> 16) & 0x8000;
    const int32_t e = static_cast<int32_t>((f >> 23) & 0xFF) - 112;  // rebias 127 -> 15
    if (e <= 0) return static_cast<uint16_t>(sign);                // underflow -> 0
    if (e >= 0x1F) return static_cast<uint16_t>(sign | 0x7C00);    // overflow -> inf
    const uint32_t m = (f & 0x7FFFFF) >> 13;  // top 10 of the 23 mantissa bits
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e) << 10) | m);
}

// NOTE: bf16_to_float and f16_to_float are reused from core/quant_block.h (namespace
// tekom, visible via `using namespace tekom`); a local copy of either would be
// ambiguous with it. They are used here only to convert the *scale* — the decode
// (nibble/bit extraction + value formula) stays independent in each ref, and the
// roundtrip test validates the scale conversion against the independent f32_to_bf16
// / f32_to_f16 encoders above.

// ============================================================================
// Independent reference decoders for the Tier-1 (QK=32) quant block layouts.
// These mirror the reference block structures so the GEMV kernel can be cross-checked.
// Q4_1/Q5_0/Q5_1/Q8_1 are authoritative (2023 reference); Q1_0_LEGACY/Q2_0_LEGACY from
// v0.9.11;
// Q2_1/Q3_0/Q3_1/Q6_0 are self-consistent reconstructions (see ponytail notes).
// ============================================================================

// Q4_1: 20B/32 = {f16 d; f16 m; u8 qs[16]}. val = q4 (0..15); y = val*d + m.
static float ref_deq_q4_1(const uint8_t* blk, int i) {
    uint16_t d16, m16; std::memcpy(&d16, blk + 0, 2); std::memcpy(&m16, blk + 2, 2);
    int idx = (i < 16) ? i : i - 16;
    int q = (i < 16) ? (blk[4 + idx] & 0x0F) : (blk[4 + idx] >> 4);
    return static_cast<float>(q) * f16_to_float(d16) + f16_to_float(m16);
}

// Q5_0: 22B/32 = {f16 d; u32 qh; u8 qs[16]}. val = (q4 | qh_bit) - 16; y = val*d.
static float ref_deq_q5_0(const uint8_t* blk, int i) {
    uint16_t d16; std::memcpy(&d16, blk + 0, 2);
    uint32_t qh; std::memcpy(&qh, blk + 2, 4);
    int idx = (i < 16) ? i : i - 16;
    uint8_t xh0 = ((qh >> idx) << 4) & 0x10;
    uint8_t xh1 = ((qh >> (idx + 12)) ) & 0x10;
    int val = (i < 16) ? ((blk[6 + idx] & 0x0F) | xh0) - 16
                       : ((blk[6 + idx] >> 4)  | xh1) - 16;
    return static_cast<float>(val) * f16_to_float(d16);
}

// Q5_1: 24B/32 = {f16 d; f16 m; u32 qh; u8 qs[16]}. val = q4 | qh_bit; y = val*d + m.
static float ref_deq_q5_1(const uint8_t* blk, int i) {
    uint16_t d16, m16; std::memcpy(&d16, blk + 0, 2); std::memcpy(&m16, blk + 2, 2);
    uint32_t qh; std::memcpy(&qh, blk + 4, 4);
    int idx = (i < 16) ? i : i - 16;
    uint8_t xh0 = ((qh >> idx) << 4) & 0x10;
    uint8_t xh1 = ((qh >> (idx + 12)) ) & 0x10;
    int val = (i < 16) ? ((blk[8 + idx] & 0x0F) | xh0)
                       : ((blk[8 + idx] >> 4)  | xh1);
    return static_cast<float>(val) * f16_to_float(d16) + f16_to_float(m16);
}

// Q8_1: 36B/32 = {f16 d; f16 s; i8 qs[32]} (s = precomputed sum, unused). y = qs*d.
static float ref_deq_q8_1(const uint8_t* blk, int i) {
    uint16_t d16; std::memcpy(&d16, blk + 0, 2);  // f16 d (bytes 0-1); f16 s (2-3) skipped
    return static_cast<float>(static_cast<int8_t>(blk[4 + i])) * f16_to_float(d16);  // qs @ byte 4
}

// Q1_0_LEGACY: 18B/32 = {bf16 d; u8 qs[16]}. 1-bit per elem; val = bit? +1 : -1; y = val*d.
// (The real reference Q1_0, byte 41, uses an f16 scale and QK=128; it is covered by the
//  golden test, not this Tier-1 bf16 decoder set.)
static float ref_deq_q1_0_legacy(const uint8_t* blk, int i) {
    uint16_t d16; std::memcpy(&d16, blk + 0, 2);
    int bit = (blk[2 + (i >> 3)] >> (i & 7)) & 1;
    return (bit ? 1.0f : -1.0f) * bf16_to_float(d16);
}

// Q2_0_LEGACY: 18B/64 = {bf16 d; u8 qs[16]}. 2-bit per elem; val = q - 1; y = val*d.
// (The real reference Q2_0, byte 42, has the same layout with an f16 scale; it is
//  covered by the golden test, not this Tier-1 bf16 decoder set.)
static float ref_deq_q2_0_legacy(const uint8_t* blk, int i) {
    uint16_t d16; std::memcpy(&d16, blk + 0, 2);
    int q = (blk[2 + (i >> 2)] >> ((i & 3) << 1)) & 3;
    return static_cast<float>(q - 1) * bf16_to_float(d16);
}

// Q2_1: 20B/32 = {bf16 d; bf16 h; u8 qs[16]}. 2-bit (lo/hi) per elem.
// val = q - 1; y = val*d - h.
static float ref_deq_q2_1(const uint8_t* blk, int i) {
    uint16_t d16, h16; std::memcpy(&d16, blk + 0, 2); std::memcpy(&h16, blk + 2, 2);
    int idx = (i < 16) ? i : i - 16;
    int val = (i < 16) ? (blk[4 + idx] & 0x03) - 1 : ((blk[4 + idx] >> 2) & 0x03) - 1;
    return static_cast<float>(val) * bf16_to_float(d16) - bf16_to_float(h16);
}

// Q3_0: 18B/32 = {bf16 d; u32 qh; u8 qs[12]}. 3-bit stream in qs + 1-bit stream in qh.
// val = ((qh_bit << 3) | q3) - 32; y = val*d.
static float ref_deq_q3_0(const uint8_t* blk, int i) {
    uint16_t d16; std::memcpy(&d16, blk + 0, 2);
    uint32_t qh; std::memcpy(&qh, blk + 2, 4);
    const uint8_t* qs = blk + 6;
    int bit_pos = 3 * i;
    int byte = bit_pos / 8;
    int off  = bit_pos % 8;
    uint16_t tmp = qs[byte];
    if (off + 3 > 8) tmp |= (qs[byte + 1] << 8);
    int q3 = (tmp >> off) & 0x7;
    int qh_bit = (qh >> i) & 1;
    int val = ((qh_bit << 3) | q3) - 32;
    return static_cast<float>(val) * bf16_to_float(d16);
}

// Q3_1: 20B/32 = {bf16 d; bf16 h; u8 qs[16]}. 2-bit (lo/hi) per elem.
// val = q - 1; y = val*d - h. (Same layout/decode as Q2_1; "3" is nominal.)
static float ref_deq_q3_1(const uint8_t* blk, int i) {
    uint16_t d16, h16; std::memcpy(&d16, blk + 0, 2); std::memcpy(&h16, blk + 2, 2);
    int idx = (i < 16) ? i : i - 16;
    int val = (i < 16) ? (blk[4 + idx] & 0x03) - 1 : ((blk[4 + idx] >> 2) & 0x03) - 1;
    return static_cast<float>(val) * bf16_to_float(d16) - bf16_to_float(h16);
}

// Q6_0: 18B/32 = {bf16 d; u8 qs[16]}. 4-bit per elem; val = q; y = val*d.
static float ref_deq_q6_0(const uint8_t* blk, int i) {
    uint16_t d16; std::memcpy(&d16, blk + 0, 2);
    int q = (blk[2 + (i >> 1)] >> ((i & 1) << 2)) & 0x0F;
    return static_cast<float>(q) * bf16_to_float(d16);
}

// ============================================================================
// Test 1: GGUF Size Formulas
// ============================================================================
// Verify that the parser computes the correct byte size for each quant type
// by writing a GGUF with exactly the right number of data bytes and checking
// that parse() does NOT throw "Tensor data exceeds file size".
// For unsupported types, parse() should throw "Unsupported GGUF quantization
// type" (from dequantize), NOT a size-overflow error.

TEST(gguf_size_formulas) {
    struct TestCase {
        const char* name;
        uint32_t quant_type;
        std::vector<int64_t> shape;
        size_t expected_bytes;
        bool supported;  // true if dequantize handles it
        const char* desc;
    };

    // Authoritative sizes from the reference block layouts:
    // Q4_0: 18/32, Q4_1: 20/32, Q5_0: 22/32, Q5_1: 24/32, Q8_0: 34/32,
    // Q8_1: 36/32 (this codebase omits the `s` field), Q4_K: 144/256,
    // Q1_0_LEGACY: 18/32, Q2_0_LEGACY: 18/64, Q2_1: 20/32, Q3_0: 18/32, Q3_1: 20/32,
    // Q6_0: 18/32, F16: 2/elem, BF16: 2/elem
    std::vector<TestCase> cases = {
        {"q40",  2,  {32},    18,  true,  "Q4_0: 18 bytes per 32 elements"},
        {"q41",  3,  {32},    20,  true,  "Q4_1: 20 bytes per 32 elements"},
        {"q10",  100, {32},   18,  true,  "Q1_0_LEGACY: 18 bytes per 32 elements (tekom-isolated 100)"},
        {"q20",  101, {64},   18,  true,  "Q2_0_LEGACY: 18 bytes per 64 elements (QK=64, tekom-isolated 101, bf16 scale)"},
        {"q50",  6,  {32},    22,  true,  "Q5_0: 22 bytes per 32 elements"},
        {"q51",  7,  {32},    24,  true,  "Q5_1: 24 bytes per 32 elements"},
        {"q80",  8,  {32},    34,  true,  "Q8_0: 34 bytes per 32 elements"},
        {"q81",  9,  {32},    36,  true,  "Q8_1: 36 bytes per 32 elements"},
        {"q4k",  12, {256},   144, true,  "Q4_K: 144 bytes per 256 elements (dequant supported)"},
        {"q21",  102, {32},   20,  true,  "Q2_1: 20 bytes per 32 elements (tekom-isolated 102)"},
        {"q30",  103, {32},   18,  true,  "Q3_0: 18 bytes per 32 elements (tekom-isolated 103)"},
        {"q31",  104, {32},   20,  true,  "Q3_1: 20 bytes per 32 elements (tekom-isolated 104)"},
        {"q60",  105, {32},   18,  true,  "Q6_0: 18 bytes per 32 elements (tekom-isolated 105)"},
        {"f16",  1,  {4},     8,   true,  "F16: 2 bytes per element"},
        {"bf16", 30, {4},     8,   true,  "BF16: 2 bytes per element"},
        {"fp8e4m3", 107, {8},  8,   true,  "FP8_E4M3: 1 byte per element (tekom-isolated 107)"},
        {"iq8s",   106, {256}, 385, true,  "IQ8_S: 385 bytes per 256 elements (tekom-isolated 106)"},
    };

    for (auto& tc : cases) {
        std::string path = "/tmp/p616_" + std::string(tc.name) + ".gguf";
        std::vector<uint8_t> data(tc.expected_bytes, 0);
        write_gguf_one_tensor(path, "test_tensor", tc.shape, tc.quant_type, data);

        bool got_size_error = false;
        bool got_unsupported_error = false;
        bool got_other_error = false;
        bool parse_ok = false;
        try {
            auto graph = GgufParser::parse(path);
            parse_ok = true;
        } catch (const std::exception& e) {
            std::string msg = e.what();
            if (msg.find("exceeds file size") != std::string::npos)
                got_size_error = true;
            else if (msg.find("Unsupported GGUF quantization") != std::string::npos)
                got_unsupported_error = true;
            else
                got_other_error = true;
        }

        std::string label = std::string(tc.desc);

        if (tc.supported) {
            // Should parse successfully (no size overflow, no unsupported error)
            CHECK(parse_ok);
            if (!parse_ok) {
                if (got_size_error)
                    std::cout << "    -> SIZE FORMULA WRONG: " << label << std::endl;
                else if (got_unsupported_error)
                    std::cout << "    -> unexpectedly unsupported: " << label << std::endl;
                else
                    std::cout << "    -> other error: " << label << std::endl;
            }
        } else {
            // Should throw "Unsupported GGUF quantization type" (NOT a size error)
            CHECK(got_unsupported_error);
            if (got_size_error)
                std::cout << "    -> SIZE FORMULA WRONG (threw size overflow instead): " << label << std::endl;
            if (got_other_error)
                std::cout << "    -> unexpected error: " << label << std::endl;
        }
    }
}

TEST(q4_0_dequant) {
    // Build a Q4_0 tensor with known values.
    // 2 blocks of 32 elements = 64 elements, 36 bytes.
    int64_t nelem = 64;
    std::vector<uint8_t> data(2 * 18, 0);

    // Block 0: scale = 1.0f (bf16: 0x3F80), quants = 0..15 pattern
    data[0] = 0x00; data[1] = 0x3C;  // f16 1.0
    for (int j = 0; j < 16; ++j) {
        // Low nibble = j (0..15), high nibble = 15-j
        data[2 + j] = static_cast<uint8_t>((j & 0x0F) | ((15 - j) << 4));
    }

    // Block 1: scale = 2.0f (bf16: 0x4000), quants = all 8 (zero after -8)
    data[18] = 0x00; data[19] = 0x40;  // f16 2.0
    for (int j = 0; j < 16; ++j) {
        data[20 + j] = static_cast<uint8_t>(8 | (8 << 4));  // both nibbles = 8
    }

    std::string path = "/tmp/p616_q40_dequant.gguf";
    write_gguf_one_tensor(path, "w", {nelem}, 2 /*Q4_0*/, data);

    auto graph = GgufParser::parse(path);
    CHECK(graph.layers.size() == 1);
    if (graph.layers.empty()) return;

    auto& layer = graph.layers[0];

    // 4x-memory fix: quantized tensors keep only their raw bytes at parse
    // time — no eager FP32 copy (that is what made a 9 GB Q8_0 model
    // balloon to ~40 GB).
    CHECK(layer.weight_data.empty());
    CHECK(layer.raw_data == data);

    // On-demand dequant reproduces the reference values.
    auto result = GgufParser::dequantize(layer.raw_data.data(), layer.raw_data.size(),
                                         QuantType::Q4_0, nelem);
    auto ref = ref_dequant_q4_0(data.data(), nelem);

    CHECK(result.size() == nelem);

    float max_err = 0.0f;
    for (int64_t i = 0; i < nelem; ++i) {
        float err = std::abs(result[i] - ref[i]);
        if (err > max_err) max_err = err;
    }
    CHECK(max_err < 1e-6f);

    // Spot-check specific values:
    // Block 0, element 0: low nibble of data[2] = 0, (0-8)*1.0 = -8
    CHECK(std::abs(result[0] - (-8.0f)) < 1e-6f);
    // Block 0, element 15: low nibble of data[17] = 15, (15-8)*1.0 = 7
    CHECK(std::abs(result[15] - 7.0f) < 1e-6f);
    // Block 0, element 16: high nibble of data[2] = 15, (15-8)*1.0 = 7
    CHECK(std::abs(result[16] - 7.0f) < 1e-6f);
    // Block 1, element 32: low nibble = 8, (8-8)*2.0 = 0
    CHECK(std::abs(result[32] - 0.0f) < 1e-6f);

    // Verify the OLD buggy behavior would have produced different results:
    // Old code: F16 decode of 0x3F80 = 1.0 (same), but nibble order was sequential.
    // Old: elem[1] = high nibble of data[2] = 15, (15-8)*1.0 = 7
    // New: elem[1] = low nibble of data[3] = 1, (1-8)*1.0 = -7
    // So elem[1] should be -7.0 in the correct implementation.
    CHECK(std::abs(result[1] - (-7.0f)) < 1e-6f);
}

TEST(q8_0_dequant) {
    int64_t nelem = 64;
    std::vector<uint8_t> data(2 * 34, 0);

    // Block 0: scale = 0.5f (bf16: 0x3F00), quants = -128..127 pattern
    data[0] = 0x00; data[1] = 0x38;  // f16 0.5
    for (int j = 0; j < 32; ++j) {
        data[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(j - 16));
    }

    // Block 1: scale = -1.0f (bf16: 0xBF80), quants = all 1
    data[34] = 0x00; data[35] = 0xBC;  // f16 -1.0
    for (int j = 0; j < 32; ++j) {
        data[36 + j] = 1;
    }

    std::string path = "/tmp/p616_q80_dequant.gguf";
    write_gguf_one_tensor(path, "w", {nelem}, 8 /*Q8_0*/, data);

    auto graph = GgufParser::parse(path);
    CHECK(graph.layers.size() == 1);
    if (graph.layers.empty()) return;

    auto& layer = graph.layers[0];

    // 4x-memory fix: raw bytes only at parse time, no eager FP32 copy.
    CHECK(layer.weight_data.empty());
    CHECK(layer.raw_data == data);

    // On-demand dequant reproduces the reference values.
    auto result = GgufParser::dequantize(layer.raw_data.data(), layer.raw_data.size(),
                                         QuantType::Q8_0, nelem);
    auto ref = ref_dequant_q8_0(data.data(), nelem);

    CHECK(result.size() == nelem);

    float max_err = 0.0f;
    for (int64_t i = 0; i < nelem; ++i) {
        float err = std::abs(result[i] - ref[i]);
        if (err > max_err) max_err = err;
    }
    CHECK(max_err < 1e-6f);

    // Spot-checks:
    // Block 0, elem 0: qs[0] = -16, -16 * 0.5 = -8.0
    CHECK(std::abs(result[0] - (-8.0f)) < 1e-6f);
    // Block 0, elem 15: qs[15] = -1, -1 * 0.5 = -0.5
    CHECK(std::abs(result[15] - (-0.5f)) < 1e-6f);
    // Block 1, elem 32: qs[0] = 1, 1 * -1.0 = -1.0
    CHECK(std::abs(result[32] - (-1.0f)) < 1e-6f);
}

TEST(f16_bf16_dequant) {
    // --- F16 (type 1): real IEEE-754 half values ---
    {
        // Values: 1.0, -1.0, 0.5, 65504.0 (max normal), 2^-24 (min subnormal)
        uint16_t f16s[5] = {0x3C00, 0xBC00, 0x3800, 0x7BFF, 0x0001};
        float expected[5] = {1.0f, -1.0f, 0.5f, 65504.0f, 5.9604645e-8f};

        std::vector<uint8_t> data;
        for (auto h : f16s) {
            data.push_back(static_cast<uint8_t>(h & 0xFF));
            data.push_back(static_cast<uint8_t>(h >> 8));
        }
        std::string path = "/tmp/p616_f16.gguf";
        write_gguf_one_tensor(path, "w", {5}, 1 /*F16*/, data);

        auto graph = GgufParser::parse(path);
        CHECK(graph.layers.size() == 1);
        if (graph.layers.size() == 1) {
            auto& r = graph.layers[0].weight_data;
            float max_err = 0.0f;
            for (int i = 0; i < 5; ++i)
                max_err = std::max(max_err, std::abs(r[i] - expected[i]));
            CHECK(max_err < 1e-5f);
            // The OLD buggy code (bf16 shift) would give 0x3C00 -> 2.3841858e-10,
            // so this test catches the regression.
            CHECK(std::abs(r[0] - 1.0f) < 1e-6f);
        }
    }

    // --- BF16 (type 30): bf16 = top 16 bits of f32 ---
    {
        auto to_bf16 = [](float v) -> uint16_t {
            uint32_t b;
            std::memcpy(&b, &v, 4);
            return static_cast<uint16_t>(b >> 16);
        };
        // Values: 1.0, -2.0, 0.25, 123.5 (rounds to 123.5 in bf16), 3.14159f (truncates)
        float vals[5] = {1.0f, -2.0f, 0.25f, 123.5f, 3.14159f};
        std::vector<uint8_t> data;
        float expected[5];
        for (int i = 0; i < 5; ++i) {
            uint16_t h = to_bf16(vals[i]);
            data.push_back(static_cast<uint8_t>(h & 0xFF));
            data.push_back(static_cast<uint8_t>(h >> 8));
            // Expected: bf16 re-expanded to f32 (exact for these values)
            uint32_t bits = static_cast<uint32_t>(h) << 16;
            std::memcpy(&expected[i], &bits, 4);
        }
        std::string path = "/tmp/p616_bf16.gguf";
        write_gguf_one_tensor(path, "w", {5}, 30 /*BF16*/, data);

        auto graph = GgufParser::parse(path);
        CHECK(graph.layers.size() == 1);
        if (graph.layers.size() == 1) {
            auto& r = graph.layers[0].weight_data;
            float max_err = 0.0f;
            for (int i = 0; i < 5; ++i)
                max_err = std::max(max_err, std::abs(r[i] - expected[i]));
            CHECK(max_err < 1e-6f);
            CHECK(std::abs(r[0] - 1.0f) < 1e-6f);
            CHECK(std::abs(r[1] - (-2.0f)) < 1e-6f);
            // pi truncated to bf16: 0x4049 -> 3.140625
            CHECK(std::abs(r[4] - 3.140625f) < 1e-6f);
        }
    }
}

TEST(scalar_type_dequant) {
    // I8/I16/I32/I64/F64 (bytes 24-28) are plain sign-preserving casts. The e2e
    // pattern only uses positive bytes, so it cannot catch a uint-vs-int cast bug on
    // the sign bit — assert exact casts including negative values.
    {   // I8: one int8 per element
        uint8_t data[] = {0x00, 0x01, 0x7F, 0x80, 0xFF};  // 0,1,127,-128,-1
        float exp[]    = {0.0f, 1.0f, 127.0f, -128.0f, -1.0f};
        auto r = GgufParser::dequantize(data, sizeof(data), QuantType::I8, 5);
        for (int i = 0; i < 5; ++i) CHECK(r[i] == exp[i]);
    }
    {   // I16: little-endian int16
        uint16_t raw[] = {0x0000, 0x0001, 0x7FFF, 0x8000};  // 0,1,32767,-32768
        uint8_t data[sizeof(raw)];
        std::memcpy(data, raw, sizeof(raw));
        float exp[] = {0.0f, 1.0f, 32767.0f, -32768.0f};
        auto r = GgufParser::dequantize(data, sizeof(data), QuantType::I16, 4);
        for (int i = 0; i < 4; ++i) CHECK(r[i] == exp[i]);
    }
    {   // I32: little-endian int32 (2^31 rounds to ±2147483648.0f in float)
        uint32_t raw[] = {0x00000001u, 0x7FFFFFFFu, 0x80000000u};
        uint8_t data[sizeof(raw)];
        std::memcpy(data, raw, sizeof(raw));
        auto r = GgufParser::dequantize(data, sizeof(data), QuantType::I32, 3);
        CHECK(r[0] == 1.0f);
        CHECK(r[1] == 2147483648.0f);
        CHECK(r[2] == -2147483648.0f);
    }
    {   // I64: little-endian int64 (use 2^62, exactly representable in float)
        int64_t raw[] = {1, -1, 4611686018427387904LL, -4611686018427387904LL};
        uint8_t data[sizeof(raw)];
        std::memcpy(data, raw, sizeof(raw));
        auto r = GgufParser::dequantize(data, sizeof(raw), QuantType::I64, 4);
        CHECK(r[0] == 1.0f);
        CHECK(r[1] == -1.0f);
        CHECK(r[2] == std::ldexp(1.0f, 62));
        CHECK(r[3] == std::ldexp(-1.0f, 62));
    }
    {   // F64: IEEE-754 double -> float (all within float range; identical conversion)
        double raw[] = {0.0, 1.0, -1.0, 2.5, 1e30, -7.25e-9};
        uint8_t data[sizeof(raw)];
        std::memcpy(data, raw, sizeof(raw));
        auto r = GgufParser::dequantize(data, sizeof(data), QuantType::F64, 6);
        float exp[] = {0.0f, 1.0f, -1.0f, 2.5f, 1e30f, -7.25e-9f};
        for (int i = 0; i < 6; ++i) CHECK(r[i] == exp[i]);
    }
}

TEST(unsupported_types_explicit) {
    // Byte 4 is a type the reference implementation removed (it can never appear in a
    // live GGUF tensor). tekom has no layout or dequant for it, so parse must throw
    // "Unsupported GGUF quantization type", NOT silently mis-size or crash. (The
    // earlier example, 24=I8, is now fully implemented.)
    struct TC { uint32_t type; const char* name; size_t bytes; int64_t nelem; };
    std::vector<TC> tcs = {
        {4, "removed-4", 32, 8},
    };

    for (auto& tc : tcs) {
        std::string path = "/tmp/p616_unsup_" + std::to_string(tc.type) + ".gguf";
        std::vector<uint8_t> data(tc.bytes, 0);
        write_gguf_one_tensor(path, "w", {tc.nelem}, tc.type, data);

        bool got_unsupported = false;
        bool got_size_error = false;
        try {
            GgufParser::parse(path);
        } catch (const std::exception& e) {
            std::string msg = e.what();
            if (msg.find("Unsupported GGUF quantization") != std::string::npos)
                got_unsupported = true;
            else if (msg.find("exceeds file size") != std::string::npos)
                got_size_error = true;
        }

        CHECK(got_unsupported);
        CHECK(!got_size_error);
    }
}

TEST(dispatcher_path_selection) {
    auto allocator = std::make_shared<CpuMemoryAllocator>();
    CpuBackend backend;
    WeightDispatcher dispatcher(&backend, allocator);

    // Create a model with known weights
    SyntheticModel::Config cfg;
    cfg.n_layer = 1;
    cfg.n_embd = 32;
    cfg.n_head = 4;
    cfg.n_head_kv = 4;
    cfg.n_ff = 64;
    cfg.n_vocab = 100;
    cfg.ctx_size = 64;
    cfg.block_size = 8;

    auto model = SyntheticModel(cfg).create_model();

    // Tag specific tensors with quant types using the test hooks
    model->set_tensor_quant("blk.0.attn_q.weight", llama_quant_type::Q4_0);
    model->set_tensor_quant("blk.0.attn_k.weight", llama_quant_type::Q8_0);
    model->set_tensor_quant("blk.0.attn_v.weight", llama_quant_type::FP8_E5M2);
    model->set_tensor_quant("blk.0.attn_output.weight", llama_quant_type::Q4_K);
    // Leave blk.0.ffn_gate.weight as F32 (default from inject_weights)

    dispatcher.load_weights(*model);

    // Verify quant types are recorded
    auto* q4 = dispatcher.get_weight("blk.0.attn_q");
    CHECK(q4 != nullptr);
    if (q4) CHECK(q4->quant_type == llama_quant_type::Q4_0);

    auto* q8 = dispatcher.get_weight("blk.0.attn_k");
    CHECK(q8 != nullptr);
    if (q8) CHECK(q8->quant_type == llama_quant_type::Q8_0);

    auto* fp8 = dispatcher.get_weight("blk.0.attn_v");
    CHECK(fp8 != nullptr);
    if (fp8) CHECK(fp8->quant_type == llama_quant_type::FP8_E5M2);

    auto* q4k = dispatcher.get_weight("blk.0.attn_output");
    CHECK(q4k != nullptr);
    if (q4k) CHECK(q4k->quant_type == llama_quant_type::Q4_K);

    auto* f32 = dispatcher.get_weight("blk.0.ffn_gate");
    CHECK(f32 != nullptr);
    if (f32) CHECK(f32->quant_type == llama_quant_type::F32);

    // Test-hook weights carry F32 data without raw bytes, so they take the
    // FP32-view fallback (no raw device tensor). Scales stay empty (not
    // populated by the loader).
    if (q4) {
        CHECK(q4->raw_gpu_tensor == nullptr);
        CHECK(q4->gpu_tensor.device_type() != DeviceType::UNKNOWN);
        CHECK(q4->scales.empty());
    }

    dispatcher.unload_weights();
}

TEST(native_vs_fallback) {
    auto allocator = std::make_shared<CpuMemoryAllocator>();
    CpuBackend backend;
    WeightDispatcher dispatcher(&backend, allocator);

    // 4x8 weight matrix (N=4, K=8, M=1)
    const int64_t N = 4, K = 8, M = 1;
    std::vector<float> W(N * K);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto& v : W) v = dist(rng);

    std::vector<float> x(K, 1.0f);  // input row of ones
    std::vector<float> y_fallback(N, 0.0f);
    std::vector<float> y_ref(N, 0.0f);

    // Reference: y = x @ W^T (manual FP32 dot product)
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t k = 0; k < K; ++k) {
            y_ref[n] += x[k] * W[n * K + k];
        }
    }

    // For each quant type, the dispatcher falls back to FP32 matmul
    // (since raw_data is empty). The result should match the reference.
    struct TC { llama_quant_type qt; const char* name; };
    std::vector<TC> tcs = {
        {llama_quant_type::F32, "F32"},
        {llama_quant_type::Q4_0, "Q4_0"},
        {llama_quant_type::Q8_0, "Q8_0"},
        {llama_quant_type::FP8_E5M2, "FP8_E5M2"},
        {llama_quant_type::Q4_K, "Q4_K (unsupported -> fallback)"},
    };

    for (auto& tc : tcs) {
        // Fresh dispatcher for each type
        WeightDispatcher d(&backend, allocator);
        llama_model_config mc;
        llama_model model(mc);
        model.set_weight_data("w", {N, K}, W);
        model.set_tensor_quant("w", tc.qt);
        d.load_weights(model);

        y_fallback.assign(N, 0.0f);
        d.dispatch_gemm("w", x.data(), y_fallback.data(), M, K, N);

        float max_err = 0.0f;
        for (int64_t i = 0; i < N; ++i) {
            max_err = std::max(max_err, std::abs(y_fallback[i] - y_ref[i]));
        }
        CHECK(max_err < 1e-4f);
    }
}

// End-to-end routing: the real gguf parse path records the RAW quantized bytes
// and the REAL quant type (not eager F32). With those in place, dispatch_gemm
// at M=1 must route through dispatch_gemv (CPU), producing the quantized GEMV
// result rather than falling back to the eager-FP32-dequant matmul.
TEST(dispatch_gemv_routing) {
    const int64_t N = 2, K = 32;  // one quant block per row
    std::vector<float> x(K);
    for (int64_t i = 0; i < K; ++i) x[i] = static_cast<float>((i % 7) - 3);

    CpuBackend backend;
    auto allocator = std::make_shared<CpuMemoryAllocator>();

    struct Case {
        llama_quant_type qt;
        uint32_t gguf_type;
        const char* label;
        std::vector<uint16_t> scales;  // bf16, high byte first; empty for FP8
        std::vector<uint8_t> qbytes;   // quant bytes WITHOUT the scale header
    };

    std::vector<Case> cases;

    // Q4_0: 18-byte block = bf16 scale + 16 nibble bytes (nibble j -> elem j,
    // high nibble -> elem j+16). Row 0 varied, row 1 all zero (0x88).
    {
        Case c;
        c.qt = llama_quant_type::Q4_0;
        c.gguf_type = 2;
        c.label = "Q4_0";
        c.scales = {0x3C00 /*1.0 f16*/, 0x4000 /*2.0 (same in bf16 & f16)*/};
        for (int i = 0; i < 16; ++i) c.qbytes.push_back((i & 0x0F) | ((15 - i) << 4));
        for (int i = 0; i < 16; ++i) c.qbytes.push_back(0x88);
        cases.push_back(c);
    }

    // Q8_0: 34-byte block = bf16 scale + 32 int8.
    {
        Case c;
        c.qt = llama_quant_type::Q8_0;
        c.gguf_type = 8;
        c.label = "Q8_0";
        c.scales = {0x3C00 /*1.0 f16*/, 0xC000 /*-2.0 f16*/};
        for (int64_t k = 0; k < K; ++k) c.qbytes.push_back(static_cast<uint8_t>(static_cast<int8_t>(k - 16)));
        for (int64_t k = 0; k < K; ++k) c.qbytes.push_back(static_cast<uint8_t>(static_cast<int8_t>(k % 7 - 3)));
        cases.push_back(c);
    }

    // NOTE: FP8_E5M2 routing uses the SAME gate + the same-tested
    // dispatch_gemv_fp8_e5m2 kernel. It is exercised at the kernel level by
    // gemv_kernels; FP8 dequant is covered end-to-end by fp8_e4m3_decode. It
    // stays out of this table because the reference GEMV below assumes a bf16
    // scale header (Q4_0/Q8_0 layout), which scale-less FP8 does not have.

    for (auto& c : cases) {
        // Assemble the full raw tensor in reference block format (with scale header where required).
        std::vector<uint8_t> raw;
        int64_t bytes_per_row = (c.qt == llama_quant_type::Q8_0) ? 34
                    : (c.qt == llama_quant_type::Q4_0) ? 18 : K;
        int64_t qbytes_per_row = (c.qt == llama_quant_type::Q8_0) ? K : (c.qt == llama_quant_type::Q4_0 ? 16 : K);
        for (int64_t r = 0; r < N; ++r) {
            if (!c.scales.empty()) {
                raw.push_back(static_cast<uint8_t>(c.scales[r] & 0xFF));
                raw.push_back(static_cast<uint8_t>(c.scales[r] >> 8));
            }
            for (int64_t i = 0; i < qbytes_per_row; ++i)
                raw.push_back(c.qbytes[r * qbytes_per_row + i]);
        }

        // Reference GEMV: dequantize each row, dot with x.
        std::vector<float> y(N, 0.0f);
        for (int64_t r = 0; r < N; ++r) {
            float scale;
            if (c.qt != llama_quant_type::FP8_E5M2) {
                uint16_t d16;
                std::memcpy(&d16, raw.data() + r * bytes_per_row, 2);
                scale = f16_to_float(d16);  // the scale is stored as f16; the GEMV reads f16 too
            } else {
                scale = 1.0f;
            }
            for (int64_t k = 0; k < K; ++k) {
                float q;
                if (c.qt == llama_quant_type::Q4_0) {
                    uint8_t nb = c.qbytes[r * 16 + (k < 16 ? k : k - 16)];
                    q = (k < 16) ? static_cast<float>((nb & 0x0F) - 8)
                                 : static_cast<float>(((nb >> 4) & 0x0F) - 8);
                } else if (c.qt == llama_quant_type::Q8_0) {
                    q = static_cast<float>(static_cast<int8_t>(c.qbytes[r * K + k]));
                } else {
                    q = static_cast<float>(c.qbytes[r * K + k]);
                }
                y[r] += q * scale * x[k];
            }
        }

        // Write a real gguf, then load through the production parse path.
        std::string path = "/tmp/p620_" + std::string(c.label) + ".gguf";
        write_gguf_one_tensor(path, "w", {N, K}, c.gguf_type, raw);

        llama_model_config mc;
        mc.model_path = path;
        llama_model model(mc);
        model.load();

        // The whole point: parse_gguf preserved raw bytes + the real quant type.
        auto* info = model.get_tensor_info("w");
        CHECK(info != nullptr);
        if (!info) continue;
        CHECK(info->quant == c.qt);
        CHECK(!info->raw_data.empty());
        CHECK(info->raw_data.size() == raw.size());

        // Route through the dispatcher at M=1: must hit dispatch_gemv, not FP32.
        WeightDispatcher dispatcher(&backend, allocator);
        dispatcher.load_weights(model);
        std::vector<float> y_out(N, 0.0f);
        dispatcher.dispatch_gemm("w", x.data(), y_out.data(), /*M=*/1, K, N);

        float max_err = 0.0f;
        for (int64_t r = 0; r < N; ++r)
            max_err = std::max(max_err, std::abs(y_out[r] - y[r]));
        CHECK(max_err < 1e-4f);
        if (max_err >= 1e-4f)
            std::cout << "    -> " << c.label << " routing error=" << max_err << std::endl;

        dispatcher.unload_weights();
    }
}

// D1: CpuBackend advertises matmul_nk and its [N,K] override is just a host
// transpose feeding the same matmul — bit-identical to the old dispatcher path.
TEST(cpu_matmul_nk_parity) {
    CpuBackend backend;
    CHECK(backend.capabilities().matmul_nk);

    const int64_t M = 4, K = 37, N = 9;  // K not a multiple of anything
    const size_t k_sz = static_cast<size_t>(K), n_sz = static_cast<size_t>(N);
    std::vector<float> A(static_cast<size_t>(M) * k_sz), Bnk(n_sz * k_sz);
    for (size_t i = 0; i < A.size(); ++i) A[i] = static_cast<float>((i % 13) - 6) * 0.1f;
    for (size_t i = 0; i < Bnk.size(); ++i) Bnk[i] = static_cast<float>((i % 11) - 5) * 0.1f;

    std::vector<float> Bkn(k_sz * n_sz);
    for (int64_t k = 0; k < K; ++k)
        for (int64_t n = 0; n < N; ++n)
            Bkn[static_cast<size_t>(k) * n_sz + n] = Bnk[static_cast<size_t>(n) * k_sz + k];

    std::vector<float> C_kn(static_cast<size_t>(M) * n_sz), C_nk(static_cast<size_t>(M) * n_sz);
    backend.dispatch_matmul(A.data(), Bkn.data(), C_kn.data(), M, K, N);
    backend.dispatch_matmul_nk(A.data(), Bnk.data(), C_nk.data(), M, K, N);
    CHECK(C_kn == C_nk);  // same ops, same order: bit-exact
}

TEST(fp8_e5m2_subnormal) {
    CpuBackend backend;

    // Test subnormal values: exp=0, mant in {1,2,3}
    // E5M2: value = mant * 2^-16 for subnormals
    //   mant=1: 2^-16 = 1.5258789e-05
    //   mant=2: 2^-15 = 3.0517578e-05
    //   mant=3: 3*2^-16 = 4.5776367e-05

    // Build a 1x4 FP8 E5M2 matrix:
    //   [subnormal(1), subnormal(2), subnormal(3), normal(1.0)]
    // E5M2 bit layout: [sign(1)][exp(5)][mant(2)]
    // subnormal mant=1: 0b0_00000_01 = 0x01
    // subnormal mant=2: 0b0_00000_10 = 0x02
    // subnormal mant=3: 0b0_00000_11 = 0x03
    // normal 1.0: exp=15 (bias=15), mant=0: 0b0_01111_00 = 0x3C
    uint8_t A[4] = {0x01, 0x02, 0x03, 0x3C};
    float x[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    float y[1] = {0.0f};

    backend.dispatch_gemv_fp8_e5m2(A, x, y, 1, 4);

    float expected = std::ldexpf(1.0f, -16) + std::ldexpf(2.0f, -16)
                   + std::ldexpf(3.0f, -16) + 1.0f;
    float err = std::abs(y[0] - expected);
    CHECK(err < 1e-7f);

    // Test negative subnormal: sign=1, exp=0, mant=1: 0b1_00000_01 = 0x81
    uint8_t A2[1] = {0x81};
    float x2[1] = {1.0f};
    float y2[1] = {0.0f};
    backend.dispatch_gemv_fp8_e5m2(A2, x2, y2, 1, 1);
    float expected2 = -std::ldexpf(1.0f, -16);
    CHECK(std::abs(y2[0] - expected2) < 1e-9f);

    // Test zero: 0b0_00000_00 = 0x00
    uint8_t A3[1] = {0x00};
    float y3[1] = {0.0f};
    backend.dispatch_gemv_fp8_e5m2(A3, x2, y3, 1, 1);
    CHECK(y3[0] == 0.0f);
}

TEST(gemv_kernels) {
    CpuBackend backend;

    // --- Q4_0: 2 rows x 32 cols, split layout ---
    {
        const int64_t N = 2, K = 32;
        // Row 0: byte i -> low nibble = i (0..15), high nibble = 15-i
        // Row 1: all nibbles = 8 (zero)
        std::vector<uint8_t> A(2 * 16, 0);
        for (int i = 0; i < 16; ++i) A[i] = static_cast<uint8_t>((i & 0x0F) | ((15 - i) << 4));
        for (int i = 0; i < 16; ++i) A[16 + i] = 0x88;

        float scales[2] = {2.0f, 5.0f};
        std::vector<float> x(K);
        for (int64_t i = 0; i < K; ++i) x[i] = static_cast<float>(i + 1); // 1..32

        float y[2] = {0.0f, 0.0f};
        backend.dispatch_gemv_q4_0(A.data(), scales, x.data(), y, N, K);

        // Reference: dequantize row 0's nibbles directly (split layout),
        // then dot product. A has NO bf16 header here (raw nibbles only),
        // so we decode the quants ourselves to match the kernel.
        std::vector<float> ref_row0(K);
        for (int i = 0; i < 16; ++i) {
            uint8_t b = A[i];
            ref_row0[i]       = static_cast<float>((b & 0x0F) - 8);        // low nibble -> elem i
            ref_row0[i + 16]  = static_cast<float>(((b >> 4) & 0x0F) - 8); // high nibble -> elem i+16
        }
        float ref0 = 0.0f;
        for (int64_t k = 0; k < K; ++k) ref0 += ref_row0[k] * x[k];
        // Row 1 is all zeros (0x88 -> both nibbles 8 -> 0)
        CHECK(std::abs(y[0] - ref0 * scales[0]) < 1e-3f);
        CHECK(std::abs(y[1]) < 1e-6f);
    }

    // --- Q8_0: 2 rows x 32 cols ---
    {
        const int64_t N = 2, K = 32;
        std::vector<int8_t> A(2 * 32);
        for (int64_t k = 0; k < K; ++k) {
            A[k] = static_cast<int8_t>(k - 16);      // row 0: -16..15
            A[32 + k] = static_cast<int8_t>(k % 7);  // row 1: 0..6 pattern
        }
        float scales[2] = {0.5f, -2.0f};
        std::vector<float> x(K);
        for (int64_t i = 0; i < K; ++i) x[i] = static_cast<float>((i % 5) - 2);

        float y[2] = {0.0f, 0.0f};
        backend.dispatch_gemv_q8_0(A.data(), scales, x.data(), y, N, K);

        float ref0 = 0.0f, ref1 = 0.0f;
        for (int64_t k = 0; k < K; ++k) {
            ref0 += static_cast<float>(A[k]) * x[k];
            ref1 += static_cast<float>(A[32 + k]) * x[k];
        }
        CHECK(std::abs(y[0] - ref0 * scales[0]) < 1e-4f);
        CHECK(std::abs(y[1] - ref1 * scales[1]) < 1e-4f);
    }
}

// Reference dequant for a single element, dispatched by type. Mirrors the
// per-type reference decoders above (independent of the kernel's inline logic).
static float ref_val(QuantType qt, const uint8_t* blk, int i) {
    switch (qt) {
        case QuantType::Q4_1: return ref_deq_q4_1(blk, i);
        case QuantType::Q5_0: return ref_deq_q5_0(blk, i);
        case QuantType::Q5_1: return ref_deq_q5_1(blk, i);
        case QuantType::Q8_1: return ref_deq_q8_1(blk, i);
        case QuantType::Q1_0_LEGACY: return ref_deq_q1_0_legacy(blk, i);
        case QuantType::Q2_0_LEGACY: return ref_deq_q2_0_legacy(blk, i);
        case QuantType::Q2_1: return ref_deq_q2_1(blk, i);
        case QuantType::Q3_0: return ref_deq_q3_0(blk, i);
        case QuantType::Q3_1: return ref_deq_q3_1(blk, i);
        case QuantType::Q6_0: return ref_deq_q6_0(blk, i);
        default: throw std::runtime_error("ref_val: unknown type");
    }
}

// Fill one quant block with a known pattern: per-row scale (d/m/h) + quant bytes.
// Layout matches the CPU GEMV kernels byte-for-byte.
static void fill_block(QuantType qt, int row, uint8_t* blk) {
    auto put_bf16 = [](uint8_t* p, float v) {
        uint16_t h = f32_to_bf16(v);
        p[0] = static_cast<uint8_t>(h & 0xFF);
        p[1] = static_cast<uint8_t>(h >> 8);
    };
    // The real reference types (Q4_1/Q5_0/Q5_1/Q8_1) store their scale as f16; the
    // proprietary Q1_0_LEGACY..Q6_0 keep bf16. put_f16 / put_bf16 must match that split.
    auto put_f16 = [](uint8_t* p, float v) {
        uint16_t h = f32_to_f16(v);
        p[0] = static_cast<uint8_t>(h & 0xFF);
        p[1] = static_cast<uint8_t>(h >> 8);
    };
    // row 0: d=1.0; row 1: d=2.0, m/h=0.5 (exercises the offset term).
    float d = (row == 0) ? 1.0f : 2.0f;
    float mh = (row == 0) ? 0.0f : 0.5f;
    switch (qt) {
        case QuantType::Q4_1: { put_f16(blk + 0, d); put_f16(blk + 2, mh);
            for (int j = 0; j < 16; ++j) blk[4 + j] = static_cast<uint8_t>((j * 13 + row * 7) & 0xFF); break; }
        case QuantType::Q5_0: { put_f16(blk + 0, d);
            for (int j = 0; j < 4; ++j) blk[2 + j] = static_cast<uint8_t>((j * 31 + row * 5) & 0xFF); // qh
            for (int j = 0; j < 16; ++j) blk[6 + j] = static_cast<uint8_t>((j * 13 + row * 7) & 0xFF); break; }
        case QuantType::Q5_1: { put_f16(blk + 0, d); put_f16(blk + 2, mh);
            for (int j = 0; j < 4; ++j) blk[4 + j] = static_cast<uint8_t>((j * 31 + row * 5) & 0xFF); // qh
            for (int j = 0; j < 16; ++j) blk[8 + j] = static_cast<uint8_t>((j * 13 + row * 7) & 0xFF); break; }
        case QuantType::Q8_1: { put_f16(blk + 0, d); put_f16(blk + 2, 0.0f);  // f16 d; f16 s (skipped in dequant)
            for (int j = 0; j < 32; ++j) blk[4 + j] = static_cast<uint8_t>((j * 13 + row * 7) & 0xFF); break; }
        case QuantType::Q1_0_LEGACY: { put_bf16(blk + 0, d);
            for (int j = 0; j < 16; ++j) blk[2 + j] = static_cast<uint8_t>((j * 13 + row * 7) & 0xFF); break; }
        case QuantType::Q2_0_LEGACY: { put_bf16(blk + 0, d);
            for (int j = 0; j < 16; ++j) blk[2 + j] = static_cast<uint8_t>((j * 13 + row * 7) & 0xFF); break; }
        case QuantType::Q2_1: { put_bf16(blk + 0, d); put_bf16(blk + 2, mh);
            for (int j = 0; j < 16; ++j) blk[4 + j] = static_cast<uint8_t>((j * 13 + row * 7) & 0xFF); break; }
        case QuantType::Q3_0: { put_bf16(blk + 0, d);
            for (int j = 0; j < 4; ++j) blk[2 + j] = static_cast<uint8_t>((j * 31 + row * 5) & 0xFF); // qh
            for (int j = 0; j < 12; ++j) blk[6 + j] = static_cast<uint8_t>((j * 13 + row * 7) & 0xFF); break; }
        case QuantType::Q3_1: { put_bf16(blk + 0, d); put_bf16(blk + 2, mh);
            for (int j = 0; j < 16; ++j) blk[4 + j] = static_cast<uint8_t>((j * 13 + row * 7) & 0xFF); break; }
        case QuantType::Q6_0: { put_bf16(blk + 0, d);
            for (int j = 0; j < 16; ++j) blk[2 + j] = static_cast<uint8_t>((j * 13 + row * 7) & 0xFF); break; }
        default: throw std::runtime_error("fill_block: unknown type");
    }
}

// Kernel-correctness for the 10 Tier-1 types: for each, build a 2-row quant
// buffer with known scales + a deterministic pattern, compute an independent
// reference dot product, and check dispatch_gemv agrees. Catches wrong byte
// offsets, nibble/bit order, and block stride in the CPU kernels.
TEST(gemv_kernels_tier1) {
    CpuBackend backend;
    const int64_t N = 2;

    struct Spec { QuantType qt; const char* label; int64_t k; int blk_bytes; };
    std::vector<Spec> specs = {
        {QuantType::Q4_1, "Q4_1", 32, 20},
        {QuantType::Q5_0, "Q5_0", 32, 22},
        {QuantType::Q5_1, "Q5_1", 32, 24},
        {QuantType::Q8_1, "Q8_1", 32, 36},
        {QuantType::Q1_0_LEGACY, "Q1_0_LEGACY", 32, 18},
        {QuantType::Q2_0_LEGACY, "Q2_0_LEGACY", 64, 18},
        {QuantType::Q2_1, "Q2_1", 32, 20},
        {QuantType::Q3_0, "Q3_0", 32, 18},
        {QuantType::Q3_1, "Q3_1", 32, 20},
        {QuantType::Q6_0, "Q6_0", 32, 18},
    };

    for (auto& s : specs) {
        std::vector<uint8_t> A(static_cast<size_t>(N) * s.blk_bytes, 0);
        for (int64_t r = 0; r < N; ++r)
            fill_block(s.qt, static_cast<int>(r), A.data() + r * s.blk_bytes);

        std::vector<float> x(s.k);
        for (int64_t i = 0; i < s.k; ++i) x[i] = static_cast<float>((i % 7) - 3);

        std::vector<float> ref(N, 0.0f);
        for (int64_t r = 0; r < N; ++r) {
            const uint8_t* blk = A.data() + r * s.blk_bytes;
            for (int64_t i = 0; i < s.k; ++i)
                ref[r] += ref_val(s.qt, blk, static_cast<int>(i)) * x[i];
        }

        std::vector<float> y(N, 0.0f);
        backend.dispatch_gemv(s.qt, A.data(), x.data(), y.data(), N, s.k);

        for (int64_t r = 0; r < N; ++r) {
            float err = std::abs(y[r] - ref[r]);
            CHECK(err < 1e-3f * (1.0f + std::abs(ref[r])));
            if (err >= 1e-3f * (1.0f + std::abs(ref[r])))
                std::cout << "    -> " << s.label << " row" << r
                           << " MISMATCH: kernel=" << y[r] << " ref=" << ref[r]
                           << " err=" << err << std::endl;
        }
    }
}

// GGUF round-trip dequant: for each Tier-1 type, write a one-block GGUF, parse
// it (exercises GgufParser::dequantize), and verify the FP32 output matches the
// independent reference decoder. This covers the parser dequant path, which is
// separate from the CPU GEMV kernels tested above.
TEST(tier1_dequant_roundtrip) {
    struct Spec { uint32_t gguf_type; QuantType qt; const char* label; int64_t k; int blk_bytes; };
    std::vector<Spec> specs = {
        {3,   QuantType::Q4_1, "Q4_1", 32, 20},
        {6,   QuantType::Q5_0, "Q5_0", 32, 22},
        {7,   QuantType::Q5_1, "Q5_1", 32, 24},
        {9,   QuantType::Q8_1, "Q8_1", 32, 36},
        {100, QuantType::Q1_0_LEGACY, "Q1_0_LEGACY", 32, 18},
        {101, QuantType::Q2_0_LEGACY, "Q2_0_LEGACY", 64, 18},
        {102, QuantType::Q2_1, "Q2_1", 32, 20},
        {103, QuantType::Q3_0, "Q3_0", 32, 18},
        {104, QuantType::Q3_1, "Q3_1", 32, 20},
        {105, QuantType::Q6_0, "Q6_0", 32, 18},
    };
    for (auto& s : specs) {
        std::vector<uint8_t> data(static_cast<size_t>(s.blk_bytes), 0);
        fill_block(s.qt, 0, data.data());  // row 0: d=1.0, m/h=0.0
        std::string path = "/tmp/p621_" + std::string(s.label) + ".gguf";
        write_gguf_one_tensor(path, "w", {s.k}, s.gguf_type, data);

        auto graph = GgufParser::parse(path);
        CHECK(graph.layers.size() == 1);
        if (graph.layers.empty()) continue;
        auto& layer = graph.layers[0];
        // 4x-memory fix: quantized tensors parse to raw bytes only; dequant
        // on demand (the very path under test).
        CHECK(layer.weight_data.empty());
        CHECK(layer.raw_data == data);
        auto r = GgufParser::dequantize(layer.raw_data.data(), layer.raw_data.size(),
                                        s.qt, s.k);
        CHECK(r.size() == static_cast<size_t>(s.k));
        if (r.size() != static_cast<size_t>(s.k)) continue;

        float max_err = 0.0f;
        for (int64_t i = 0; i < s.k; ++i)
            max_err = std::max(max_err, std::abs(r[i] - ref_val(s.qt, data.data(), static_cast<int>(i))));
        CHECK(max_err < 1e-6f);
        if (max_err >= 1e-6f)
            std::cout << "    -> " << s.label << " dequant max_err=" << max_err << std::endl;
    }
}

// FP8 E4M3: single-byte decode (QK=1, matches the FP8_E5M2 convention). Checked
// against the E4M3FN standard with known byte->value pairs — a real formula
// check, not a self-consistent roundtrip.
TEST(fp8_e4m3_decode) {
    uint8_t bytes[8] = {0x00, 0x38, 0x39, 0x40, 0x41, 0x83, 0xC0, 0x3D};
    float expected[8] = {
        0.0f,                           // 0x00
        1.0f,                           // 0x38: 2^0 * (1 + 0/8)
        1.125f,                         // 0x39: 2^0 * (1 + 1/8)
        2.0f,                           // 0x40: 2^1 * (1 + 0/8)
        2.25f,                          // 0x41: 2^1 * (1 + 1/8)
        -3.0f * std::ldexpf(1.0f, -9),  // 0x83: subnormal, sign, mant=3
        -2.0f,                          // 0xC0: signed, 2^1 * (1 + 0/8)
        1.625f,                         // 0x3D: 2^0 * (1 + 5/8)
    };
    std::string path = "/tmp/p622_fp8e4m3.gguf";
    write_gguf_one_tensor(path, "w", {8}, 107, /*FP8_E4M3*/ std::vector<uint8_t>(bytes, bytes + 8));
    auto graph = GgufParser::parse(path);
    CHECK(graph.layers.size() == 1);
    if (graph.layers.size() == 1) {
        auto& layer = graph.layers[0];
        // 4x-memory fix: quantized tensors parse to raw bytes only; dequant
        // on demand (the very path under test).
        CHECK(layer.weight_data.empty());
        CHECK(layer.raw_data.size() == 8);
        auto r = GgufParser::dequantize(layer.raw_data.data(), layer.raw_data.size(),
                                        QuantType::FP8_E4M3, 8);
        CHECK(r.size() == 8);
        for (int i = 0; i < 8; ++i)
            CHECK(std::abs(r[i] - expected[i]) < 1e-4f * (1.0f + std::abs(expected[i])));
    }
    std::remove(path.c_str());
}

// FP8 E5M2: single-byte decode (QK=1), checked against the standard OCP E5M2
// bit layout (5 exp bits, bias 15; subnormal 2^-16) — the same convention every
// tekom kernel uses (see fp8_e5m2_subnormal). Known byte->value pairs — a real
// formula check, not a self-consistent roundtrip.
TEST(fp8_e5m2_decode) {
    uint8_t bytes[8] = {0x00, 0x04, 0x05, 0x07, 0x40, 0x45, 0xC0, 0x81};
    float expected[8] = {
        0.0f,                           // 0x00: zero
        std::ldexpf(1.0f, -14),         // 0x04: 2^1 * (1 + 0/4), e=1 -> 2^-14
        std::ldexpf(1.25f, -14),        // 0x05: 2^1 * (1 + 1/4)
        std::ldexpf(1.75f, -14),        // 0x07: 2^1 * (1 + 3/4)
        2.0f,                           // 0x40: e=16 -> 2^(16-15) * 1 = 2.0
        5.0f,                           // 0x45: e=17 -> 2^2 * (1 + 1/4)
        -2.0f,                          // 0xC0: -2.0
        -std::ldexpf(1.0f, -16),        // 0x81: subnormal, -1 * 2^-16
    };
    std::string path = "/tmp/p622_fp8e5m2.gguf";
    write_gguf_one_tensor(path, "w", {8}, 108, /*FP8_E5M2*/ std::vector<uint8_t>(bytes, bytes + 8));
    auto graph = GgufParser::parse(path);
    CHECK(graph.layers.size() == 1);
    if (graph.layers.size() == 1) {
        auto& layer = graph.layers[0];
        // 4x-memory fix: quantized tensors parse to raw bytes only; dequant
        // on demand (the very path under test).
        CHECK(layer.weight_data.empty());
        CHECK(layer.raw_data.size() == 8);
        auto r = GgufParser::dequantize(layer.raw_data.data(), layer.raw_data.size(),
                                        QuantType::FP8_E5M2, 8);
        CHECK(r.size() == 8);
        for (int i = 0; i < 8; ++i)
            CHECK(std::abs(r[i] - expected[i]) < 1e-4f * (1.0f + std::abs(expected[i])));
    }
    std::remove(path.c_str());
}

// IQ8_S: one 256-element block {i8 min[128]; i8 d; u8 qs[256]} = 385 bytes.
// Roundtrip vs an independent ref, plus two hand-computed element values.
TEST(iq8_s_roundtrip) {
    const int64_t QK = 256;
    std::vector<uint8_t> blk(385, 0);
    blk[128] = static_cast<uint8_t>(3);                      // d
    for (int j = 0; j < 128; ++j)
        blk[j] = static_cast<uint8_t>(static_cast<int8_t>((j % 7) - 3));  // min
    for (int j = 0; j < 256; ++j)
        blk[129 + j] = static_cast<uint8_t>((j * 13) & 0xFF);  // qs

    std::string path = "/tmp/p622_iq8s.gguf";
    write_gguf_one_tensor(path, "w", {QK}, 106, /*IQ8_S*/ blk);
    auto graph = GgufParser::parse(path);
    CHECK(graph.layers.size() == 1);
    if (graph.layers.size() != 1) return;
    auto& layer = graph.layers[0];
    // 4x-memory fix: quantized tensors parse to raw bytes only; dequant
    // on demand (the very path under test).
    CHECK(layer.weight_data.empty());
    CHECK(layer.raw_data == blk);
    auto r = GgufParser::dequantize(layer.raw_data.data(), layer.raw_data.size(),
                                    QuantType::IQ8_S, QK);
    CHECK(r.size() == static_cast<size_t>(QK));

    const int8_t* min = reinterpret_cast<const int8_t*>(blk.data());
    const int8_t d = reinterpret_cast<const int8_t*>(blk.data() + 128)[0];
    float max_err = 0.0f;
    for (int64_t i = 0; i < QK; ++i) {
        const float ref = static_cast<float>(blk[129 + i]) *
                          (0.5f * (static_cast<float>(min[i / 2]) - static_cast<float>(d)));
        max_err = std::max(max_err, std::abs(r[i] - ref));
    }
    CHECK(max_err < 1e-5f);

    // element 0: min[0]=-3, d=3, qs[0]=0 -> 0 * 0.5*(-3-3) = 0
    CHECK(std::abs(r[0]) < 1e-6f);
    // element 1: min[0]=-3, d=3, qs[1]=13 -> 13 * 0.5*(-6) = -39
    CHECK(std::abs(r[1] - (-39.0f)) < 1e-5f);
    std::remove(path.c_str());
}

// The Metal Q4_0/Q8_0/FP8 kernels are inline shaders compiled at runtime by
// MetalBackend::initialize_hardware(). Running them here both (a) forces the
// runtime compilation of the edited GEMV_Q4_0 shader source and (b) numerically
// validates the Metal split-layout fix against the same references as the CPU
// test. Without this, the Metal edit would only be compile-checked.

#ifdef HAVE_METAL
#include "tekom/backend/metal/metal_backend.h"

TEST(metal_gemv_kernels) {
    if (!MetalBackend::is_available()) {
        std::cout << "  SKIP: Metal not available on this machine" << std::endl;
        return;
    }

    MetalBackend backend;

    // --- Q4_0: 2 rows x 32 cols, split layout (same data as CPU test) ---
    {
        const int64_t N = 2, K = 32;
        std::vector<uint8_t> A(2 * 16, 0);
        for (int i = 0; i < 16; ++i) A[i] = static_cast<uint8_t>((i & 0x0F) | ((15 - i) << 4));
        for (int i = 0; i < 16; ++i) A[16 + i] = 0x88;

        float scales[2] = {2.0f, 5.0f};
        std::vector<float> x(K);
        for (int64_t i = 0; i < K; ++i) x[i] = static_cast<float>(i + 1);

        float y[2] = {0.0f, 0.0f};
        backend.dispatch_gemv_q4_0(A.data(), scales, x.data(), y, N, K);

        std::vector<float> ref_row0(K);
        for (int i = 0; i < 16; ++i) {
            uint8_t b = A[i];
            ref_row0[i]      = static_cast<float>((b & 0x0F) - 8);
            ref_row0[i + 16] = static_cast<float>(((b >> 4) & 0x0F) - 8);
        }
        float ref0 = 0.0f;
        for (int64_t k = 0; k < K; ++k) ref0 += ref_row0[k] * x[k];

        CHECK(std::abs(y[0] - ref0 * scales[0]) < 1e-3f);
        CHECK(std::abs(y[1]) < 1e-6f);
    }

    // --- Q8_0: 2 rows x 32 cols ---
    {
        const int64_t N = 2, K = 32;
        std::vector<int8_t> A(2 * 32);
        for (int64_t k = 0; k < K; ++k) {
            A[k] = static_cast<int8_t>(k - 16);
            A[32 + k] = static_cast<int8_t>(k % 7);
        }
        float scales[2] = {0.5f, -2.0f};
        std::vector<float> x(K);
        for (int64_t i = 0; i < K; ++i) x[i] = static_cast<float>((i % 5) - 2);

        float y[2] = {0.0f, 0.0f};
        backend.dispatch_gemv_q8_0(A.data(), scales, x.data(), y, N, K);

        float ref0 = 0.0f, ref1 = 0.0f;
        for (int64_t k = 0; k < K; ++k) {
            ref0 += static_cast<float>(A[k]) * x[k];
            ref1 += static_cast<float>(A[32 + k]) * x[k];
        }
        CHECK(std::abs(y[0] - ref0 * scales[0]) < 1e-4f);
        CHECK(std::abs(y[1] - ref1 * scales[1]) < 1e-4f);
    }

    // --- FP8 E5M2 subnormals on Metal ---
    {
        uint8_t A[4] = {0x01, 0x02, 0x03, 0x3C};
        float x[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        float y[1] = {0.0f};
        backend.dispatch_gemv_fp8_e5m2(A, x, y, 1, 4);
        float expected = std::ldexpf(1.0f, -16) + std::ldexpf(2.0f, -16)
                       + std::ldexpf(3.0f, -16) + 1.0f;
        CHECK(std::abs(y[0] - expected) < 1e-7f);
    }
}
#else
TEST(metal_gemv_kernels) {
    std::cout << "  SKIP: built without Metal (HAVE_METAL undefined)" << std::endl;
}
#endif

TEST(executor_quant_integration) {
    SyntheticModel::Config cfg;
    cfg.n_layer = 1;
    cfg.n_embd = 32;
    cfg.n_head = 4;
    cfg.n_head_kv = 4;
    cfg.n_ff = 64;
    cfg.n_vocab = 100;
    cfg.ctx_size = 64;
    cfg.block_size = 8;

    auto model = SyntheticModel(cfg).create_model();

    // Tag some weights as quantized (they still carry FP32 data)
    model->set_tensor_quant("blk.0.attn_q.weight", llama_quant_type::Q4_0);
    model->set_tensor_quant("blk.0.attn_k.weight", llama_quant_type::Q8_0);
    model->set_tensor_quant("blk.0.ffn_gate.weight", llama_quant_type::FP8_E5M2);

    auto allocator = std::make_shared<CpuMemoryAllocator>();
    CpuBackend backend;

    ModelGraph graph = make_test_graph(cfg.n_layer, cfg.n_embd, cfg.n_head,
                                       cfg.n_head_kv, cfg.n_ff, cfg.n_vocab);

    TransformerExecutor executor(graph, cfg.ctx_size, cfg.block_size, &backend, allocator);
    executor.load_weights(*model);
    executor.init_kv_cache(cfg.ctx_size);

    // Run prefill: should produce valid (non-zero, non-NaN) logits
    // even with quant tags, because the dispatcher falls back to FP32 matmul.
    llama_batch batch = llama_batch::init(4, 1);
    batch.add_token(10, 0, 0, true);
    batch.add_token(20, 1, 0, true);
    batch.add_token(30, 2, 0, true);
    batch.add_token(40, 3, 0, true);

    bool prefill_ok = false;
    float max_abs = 0.0f;
    bool has_nan = false;
    try {
        Tensor logits = executor.prefill(batch);
        auto* ptr = static_cast<float*>(logits.data_ptr());
        int64_t total = logits.shape().dims[0] * logits.shape().dims[1];
        for (int64_t i = 0; i < total; ++i) {
            if (std::isnan(ptr[i])) has_nan = true;
            max_abs = std::max(max_abs, std::abs(ptr[i]));
        }
        prefill_ok = true;
        std::cout << "  Logits max_abs: " << max_abs << std::endl;
    } catch (const std::exception& e) {
        std::cout << "  Prefill exception: " << e.what() << std::endl;
    }

    CHECK(prefill_ok);
    CHECK(!has_nan);
    CHECK(max_abs > 0.0f);

    executor.reset_kv_cache();
    executor.unload_weights();
}

TEST(raw_only_dequant) {
    // Regression test for the 4x-FP32-memory fix: the real loading path
    // (GgufParser::parse, used by llama_model::parse_gguf) must NOT eagerly
    // dequantize quantized tensors to FP32 (that made a 9 GB Q8_0 model
    // balloon to ~40 GB). It keeps the raw bytes and dequantizes on demand.

    // Write a GGUF with a Q4_0 tensor
    int64_t nelem = 32;
    std::vector<uint8_t> data(18, 0);
    data[0] = 0x00; data[1] = 0x3C;  // f16 1.0
    for (int j = 0; j < 16; ++j) data[2 + j] = 0x88;  // both nibbles = 8 -> 0.0

    std::string path = "/tmp/p616_raw_only_dequant.gguf";
    write_gguf_one_tensor(path, "test.weight", {nelem}, 2 /*Q4_0*/, data);

    // Parse via GgufParser (the path used by llama_model::parse_gguf)
    auto graph = GgufParser::parse(path);
    CHECK(graph.layers.size() == 1);
    if (graph.layers.empty()) return;

    auto& layer = graph.layers[0];
    // No eager FP32 copy; raw bytes preserved verbatim.
    CHECK(layer.weight_data.empty());
    CHECK(layer.raw_data == data);

    // On-demand dequant: all quants were 8, so all values should be 0.0.
    auto wd = GgufParser::dequantize(layer.raw_data.data(), layer.raw_data.size(),
                                     QuantType::Q4_0, nelem);
    CHECK(wd.size() == static_cast<size_t>(nelem));
    float max_val = 0.0f;
    for (auto v : wd) max_val = std::max(max_val, std::abs(v));
    CHECK(max_val < 1e-6f);

    std::cout << "  CONFIRMED: GgufParser keeps quantized tensors raw-only; "
              << "dequantize() reproduces the values on demand." << std::endl;
}

// Legacy QuantScheme INT4 (core/quantization.cpp) roundtrip: quantize_tensor ->
// dequantize_tensor. The old write/read loop used a 2-byte stride (idx*2) against
// the 17-byte block allocation, overflowing into the next block (and past the end
// of the buffer for the last block) — ASan catches the regression.
TEST(legacy_int4_roundtrip) {
    auto allocator = std::make_shared<CpuMemoryAllocator>();
    const int64_t n = 80;  // 3 blocks: 32 + 32 + 16 (exercises the partial block)
    std::vector<float> x(n);
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto& v : x) v = dist(rng);

    auto buf = std::make_shared<Buffer>(
        allocator->allocate(n * sizeof(float)), n * sizeof(float),
        allocator->get_device_id(), allocator);
    std::memcpy(buf->data, x.data(), n * sizeof(float));
    Tensor t(Shape{n}, DType::FLOAT32, buf);

    auto q = quantize_tensor(t, QuantScheme::INT4, allocator);
    CHECK(q.tensor.dtype() == DType::INT4);

    Tensor deq = dequantize_tensor(q, QuantScheme::INT4, allocator);
    auto* y = static_cast<const float*>(deq.data_ptr());
    CHECK(deq.num_elements() == n);

    // Per-block error bound: round-to-grid (s/2) + 1-byte scale truncation (<= 7*s/255).
    float max_err = 0.0f;
    for (int64_t b = 0; b < 3; ++b) {
        float block_max = 0.0f;
        int64_t start = b * 32, end = std::min(start + 32, n);
        for (int64_t i = start; i < end; ++i)
            block_max = std::max(block_max, std::abs(x[i]));
        float s = block_max / 7.0f;
        // bound = round-to-grid (s/2) + 1-byte scale truncation (|s-s'| < 1/255, |q| <= 7)
        float bound = s * 0.5f + 7.0f / 255.0f + 1e-6f;
        for (int64_t i = start; i < end; ++i) {
            float err = std::abs(y[i] - x[i]);
            CHECK(err <= bound);
            max_err = std::max(max_err, err);
        }
    }
    std::cout << "  INT4 roundtrip max_err=" << max_err << std::endl;
}

TEST_MAIN()
