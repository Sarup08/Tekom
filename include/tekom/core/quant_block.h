#pragma once
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <cmath>
#include "tekom/core/types.h"

namespace tekom {

// Geometry of one quantization block: number of elements per block (qk) and the
// raw byte size of that block. F32/F16/BF16 are treated as 1-element blocks
// (qk=1) so a single "iterate blocks" loop covers every type. qk==0 means the
// type has no known block layout (size falls back to nelem*4; dequant throws).
struct QuantLayout {
    int qk;           // elements per block (1, 32, 64, 256; 0 = unknown)
    int block_bytes;  // raw bytes per block (0 = unknown)
};

// Block geometry for a quant type. The single source of truth for "how big is a
// block of type q" — shared by the GGUF size formula, the GGUF dequantizer, and
// the CPU GEMV kernel.
QuantLayout quant_layout(QuantType q);

// Decode element i (0..qk-1) of one raw block of `q` bytes to its float value,
// with the block's scale/offset already applied. `block` points at the block's
// first byte. Throws for types without a decode. This is the single source of
// truth for the per-element dequant math.
float dequant_element(QuantType q, const uint8_t* block, int i);

// True iff dequant_element can actually decode type q. Distinct from
// quant_layout (which only describes byte geometry): a type may have a known
// block size (so a tensor can be located/read in a file) yet lack a decode
// (e.g. Q4_K) — callers that must produce values gate on this, not on qk>0.
bool can_dequant(QuantType q);

// bfloat16 -> float. The 16-bit value is the high half of a 32-bit float word.
inline float bf16_to_float(uint16_t d16) {
    uint32_t bits = static_cast<uint32_t>(d16) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

// IEEE 754 binary16 (f16) -> float. All branches are exact in float32:
//   normal:    (1 + m/1024) * 2^(e-15)
//   subnormal: m * 2^-24
//   inf/nan:   handled explicitly.
// NOT the bfloat16 `bits << 16` conversion. The reference-implementation block types (Q4_0/
// Q8_0/Q4_1/Q5_0/Q5_1/Q8_1) store their scale as f16, so this is the decode they
// use; the 6 proprietary Q1_0_LEGACY..Q6_0 keep bf16 (see quant_block.cpp).
inline float f16_to_float(uint16_t h) {
    const uint32_t sign = (h >> 15) & 1u;
    const uint32_t exp  = (h >> 10) & 0x1F;
    const uint32_t mant = h & 0x3FF;
    float v;
    if (exp == 0) {
        v = (mant == 0) ? (sign ? -0.0f : 0.0f) : std::ldexpf(static_cast<float>(mant), -24);
    } else if (exp == 31) {
        v = mant ? std::nanf("f16") : (sign ? -INFINITY : INFINITY);
    } else {
        v = std::ldexpf(1.0f + static_cast<float>(mant) / 1024.0f, static_cast<int>(exp) - 15);
    }
    if (sign && !std::isnan(v)) v = -v;
    return v;
}

// float -> IEEE 754 binary16 (f16), round-to-nearest-even. Inverse of
// f16_to_float. Overflow -> inf, underflow -> +/-0 (sign preserved).
inline uint16_t float_to_f16(float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(float));
    const uint32_t sign = (bits & 0x80000000u) >> 16;
    const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFF);
    const uint32_t mant = bits & 0x007FFFFFu;
    if (exp == 0xFF) return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x200u : 0u));
    const int32_t new_exp = exp - 127 + 15;
    if (new_exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);  // overflow -> inf
    if (new_exp <= 0) {
        if (new_exp < -10) return static_cast<uint16_t>(sign);        // underflow -> 0
        const uint32_t m = mant | 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - new_exp);
        uint32_t rounded = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (rounded & 1u))) ++rounded;
        return static_cast<uint16_t>(sign | rounded);
    }
    // RNE the 23-bit mantissa down to 10 bits. Max value 0x7FFFFF+0xFFF+1 =
    // 0x800FFF; >>13 gives at most 0x1000, i.e. it can roll into the exponent.
    uint32_t rounded = (mant + 0x0FFFu + ((mant >> 13) & 1u)) >> 13;
    if (rounded == 0x1000u) {
        return static_cast<uint16_t>(sign | (static_cast<uint32_t>(new_exp + 1) << 10));
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(new_exp) << 10) | rounded);
}

// Encode one block of type q: qk elements from x into the raw layout that
// dequant_element decodes — the inverse of dequant_element. Supported:
// FP32/F16/BF16 (1-element blocks), Q4_0/Q4_1/Q5_0/Q5_1/Q8_0 (32-element
// blocks with f16 scales, the reference GGUF layouts), and NVFP4_KV
// (16-element blocks: 8 E2M1 code bytes + 1 UE4M3 scale byte, the
// vLLM/SGLang compressed-KV convention; KV-only, never a real GGUF type).
// Anything else throws.
// Used by the KV cache to store K/V rows in the configured cache type.
void quantize_block(QuantType q, const float* x, uint8_t* blk);

}  // namespace tekom
