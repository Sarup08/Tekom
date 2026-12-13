#include "tekom/core/quant_block.h"
#include "tekom/core/quant_tables.h"
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace tekom {
namespace {

// (f16_to_float now lives in quant_block.h as inline tekom::f16_to_float, so the
// test's reference decoders can reuse the same f16 scale decode. A copy in this
// anonymous namespace would create an ambiguous unqualified name in
// dequant_element, so it was moved to the header.)

// Unpack one 6-bit scale (d) and 6-bit min (m) from the shared 12-byte k-scale
// array (Q4_K / Q5_K). Transcribed verbatim from the reference implementation's get_scale_min_k4.
void get_scale_min_k4(int j, const uint8_t* s, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = s[j] & 63;
        *m = s[j + 4] & 63;
    } else {
        *d = (uint8_t)((s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4));  // 6 bits, fits in u8
        *m = (uint8_t)((s[j + 4] >>  4) | ((s[j - 0] >> 6) << 4));  // 6 bits, fits in u8
    }
}

// 1.5625-bpw grid delta; shared by IQ1_S and IQ1_M (both use the reference IQ1S_DELTA).
constexpr float IQ1S_DELTA = 0.125f;

// Doubled OCP E2M1 FP4 codebook (kvalues = 2 * E2M1_float), shared by MXFP4 and
// NVFP4. Transcribed from the reference ggml kvalues_fp4 table (reference/llama.cpp
// ggml/src/ggml-common.h @ f1168ac); code c decodes to kvalues[c] / 2.
constexpr int8_t kvalues_fp4[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
};

// OCP E8M0 "half" decode used by MXFP4: 0.5 * 2^(e-127) = 2^(e-128) for every byte,
// with e=0/1 encoded as the two smallest f32 denormals (2^-128, 2^-127). Pairing this
// half-decode with the DOUBLED codebook above keeps every representable product exact.
// All 256 scale bytes decode to finite values (the reference does not special-case
// e=255). Transcribed from ggml_e8m0_to_fp32_half (reference ggml/src/ggml-impl.h).
float e8m0_half_to_float(uint8_t e) {
    uint32_t bits = (e < 2) ? (0x00200000u << e) : (static_cast<uint32_t>(e - 1) << 23);
    float f;
    std::memcpy(&f, &bits, sizeof f);
    return f;
}

// Unsigned E4M3 (UE4M3) sub-block scale decode used by NVFP4: E4M3FN value * 0.5
// (matching the doubled codebook). The sign bit is ignored; 0x00 and 0x7F (the
// signed-NaN pattern) decode to 0. Transcribed from ggml_ue4m3_to_fp32
// (reference ggml/src/ggml-impl.h). Distinct from fp8_e4m3_to_float, which is the
// SIGNED decode used by FP8_E4M3 tensors.
float ue4m3_to_float(uint8_t b) {
    if (b == 0 || b == 0x7F) return 0.0f;
    const int exp = (b >> 3) & 0xF;
    const int man = b & 0x7;
    float raw = (exp == 0) ? std::ldexpf(static_cast<float>(man), -9)
                           : std::ldexpf(1.0f + static_cast<float>(man) / 8.0f, exp - 7);
    return raw * 0.5f;
}

// NVFP4_KV (tekom KV cache type — vLLM/SGLang COMPRESSED_KV convention,
// reference: splash runtime/metal/kernels/common/kv_nvfp4.h). Midpoints
// between consecutive E2M1 magnitudes {0,.5,1,1.5,2,3,4,6} in scale units;
// ties go to the even code (odd midpoints compare >=, even >). Every
// midpoint × scale product is exact in fp32 (midpoints carry ≤2 mantissa
// bits, scales ≤4), so the comparisons are well-defined.
constexpr float kNvfp4Midpoints[7] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f};

// The E4M3 scale of a block's amax, rounded to nearest even: y = amax/6
// clamped to [2^-9 (the all-zero block's byte 0x01), 448], quantized to its
// binade's quantum 2^(e-3) (e ≥ -6). Host port of splash_nvfp4_scale.
float nvfp4_kv_scale(float amax) {
    const float y = std::clamp(amax * (1.0f / 6.0f), 0x1p-9f, 448.0f);
    uint32_t ybits;
    std::memcpy(&ybits, &y, sizeof(ybits));
    const uint32_t exponent = std::max(ybits >> 23, 127u - 6u) - 3u;
    uint32_t qbits = exponent << 23, ibits = (254u - exponent) << 23;
    float quantum, inverse;
    std::memcpy(&quantum, &qbits, sizeof(quantum));
    std::memcpy(&inverse, &ibits, sizeof(inverse));
    return std::nearbyint(y * inverse) * quantum;  // RN-even in the default mode
}

// The 4-bit E2M1 code of `value` at its block's `scale`: the count of
// midpoints the magnitude reaches/exceeds, plus sign bit 3 for a nonzero
// code with signbit(value). Host port of splash_nvfp4_code (fp32 input).
uint8_t nvfp4_kv_code(float value, float scale) {
    const float magnitude = std::fabs(value);
    uint32_t code = 0;
    for (int m = 0; m < 7; ++m) {
        const float mid = kNvfp4Midpoints[m] * scale;
        code += (m % 2 ? magnitude >= mid : magnitude > mid) ? 1u : 0u;
    }
    if (code != 0 && std::signbit(value)) code |= 8u;
    return static_cast<uint8_t>(code);
}

// OCP E4M3 (FN = finite, no inf/nan): [sign:1][exp:4][mant:3], bias 7.
//   normal:    (-1)^s * 2^(e-7) * (1 + m/8),  e in 1..15
//   subnormal: (-1)^s * m * 2^-9,             e == 0
float fp8_e4m3_to_float(uint8_t b) {
    const uint32_t sign = (b >> 7) & 1u;
    const uint32_t exp  = (b >> 3) & 0xF;
    const uint32_t mant = b & 0x7;
    float v = (exp == 0) ? std::ldexpf(static_cast<float>(mant), -9)
                         : std::ldexpf(1.0f + static_cast<float>(mant) / 8.0f, static_cast<int>(exp) - 7);
    return sign ? -v : v;
}

// OCP E5M2: [sign:1][exp:5][mant:2], bias 15. Matches every tekom kernel that
// decodes E5M2 (CPU/Metal/CUDA GEMV, paged attention) and the committed
// fp8_e5m2_subnormal test (0x3C == 1.0).
//   normal:    (-1)^s * 2^(e-15) * (1 + m/4),  e in 1..30
//   subnormal: (-1)^s * m * 2^-16,             e == 0
//   inf/nan:   e == 31 (inf when m == 0, nan otherwise)
float fp8_e5m2_to_float(uint8_t b) {
    const uint32_t sign = (b >> 7) & 1u;
    const uint32_t exp  = (b >> 2) & 0x1F;
    const uint32_t mant = b & 0x3;
    float v;
    if (exp == 0) {
        v = (mant == 0) ? (sign ? -0.0f : 0.0f) : std::ldexpf(static_cast<float>(mant), -16);
    } else if (exp == 31) {
        v = mant ? std::nanf("e5m2") : (sign ? -INFINITY : INFINITY);
    } else {
        v = std::ldexpf(1.0f + static_cast<float>(mant) / 4.0f, static_cast<int>(exp) - 15);
    }
    if (sign && !std::isnan(v)) v = -v;
    return v;
}

}  // namespace

QuantLayout quant_layout(QuantType q) {
    switch (q) {
        case QuantType::FP32:     return {1, 4};
        case QuantType::F16:      return {1, 2};
        case QuantType::BF16:     return {1, 2};
        case QuantType::FP8_E5M2: return {1, 1};
        case QuantType::FP8_E4M3: return {1, 1};
        case QuantType::I8:       return {1, 1};   // {i8} 1B scalar
        case QuantType::I16:      return {1, 2};   // {i16} 2B scalar
        case QuantType::I32:      return {1, 4};   // {i32} 4B scalar
        case QuantType::I64:      return {1, 8};   // {i64} 8B scalar
        case QuantType::F64:      return {1, 8};   // {f64} 8B scalar
        case QuantType::IQ8_S:    return {256, 385};  // {i8 min[128]; i8 d; u8 qs[256]}
        case QuantType::Q4_0:     return {32, 18};
        case QuantType::Q8_0:     return {32, 34};
        case QuantType::Q4_1:     return {32, 20};
        case QuantType::Q5_0:     return {32, 22};
        case QuantType::Q5_1:     return {32, 24};
        case QuantType::Q8_1:     return {32, 36};
        case QuantType::Q1_0_LEGACY: return {32, 18};
        case QuantType::Q2_0_LEGACY: return {64, 18};
        case QuantType::Q2_1:     return {32, 20};
        case QuantType::Q3_0:     return {32, 18};
        case QuantType::Q3_1:     return {32, 20};
        case QuantType::Q6_0:     return {32, 18};
        case QuantType::Q2_K:     return {256, 84};   // {u8 scales[16]; u8 qs[64]; f16 d, dmin}
        case QuantType::Q3_K:     return {256, 110};  // {u8 hmask[32]; u8 qs[64]; u8 scales[12]; f16 d}
        case QuantType::Q4_K:     return {256, 144};  // {f16 d, dmin; u8 scales[12]; u8 qs[128]}
        case QuantType::Q5_K:     return {256, 176};  // {f16 d, dmin; u8 scales[12]; u8 qh[32]; u8 qs[128]}
        case QuantType::Q6_K:     return {256, 210};  // {u8 ql[128]; u8 qh[64]; i8 scales[16]; f16 d}
        case QuantType::Q8_K:     return {256, 292};  // {f32 d; i8 qs[256]; i16 bsums[16]}
        case QuantType::IQ2_XXS:  return {256,  66};  // {f16 d; u16 qs[32]}
        case QuantType::IQ2_XS:   return {256,  74};  // {f16 d; u16 qs[32]; u8 scales[8]}
        case QuantType::IQ2_S:    return {256,  82};  // {f16 d; u8 qs[64]; u8 qh[8]; u8 scales[8]}
        case QuantType::IQ3_XXS:  return {256,  98};  // {f16 d; u8 qs[96]}
        case QuantType::IQ3_S:    return {256, 110};  // {f16 d; u8 qs[64]; u8 qh[8]; u8 signs[32]; u8 scales[4]}
        case QuantType::IQ1_S:    return {256,  50};  // {f16 d; u8 qs[32]; u16 qh[8]}
        case QuantType::IQ1_M:    return {256,  56};  // {u8 qs[32]; u8 qh[16]; u8 scales[8]}
        case QuantType::IQ4_NL:   return { 32,  18};  // {f16 d; u8 qs[16]}  (QK4_NL=32)
        case QuantType::IQ4_XS:   return {256, 136};  // {f16 d; u16 scales_h; u8 scales_l[4]; u8 qs[128]}
        case QuantType::MXFP4:    return { 32,  17};  // {u8 e (E8M0); u8 qs[16]} (QK_MXFP4=32)
        case QuantType::NVFP4:    return { 64,  36};  // {u8 d[4] (UE4M3); u8 qs[32]} (QK_NVFP4=64, sub=16)
    case QuantType::NVFP4_KV: return { 16,   9};  // {u8 qs[8]; u8 d (UE4M3)} (QK_NVFP4_KV=16, KV-only)
        case QuantType::TQ1_0:    return {256,  54};  // {u8 qs[48]; u8 qh[4]; f16 d} ternary, base-3 (QK=256)
        case QuantType::TQ2_0:    return {256,  66};  // {u8 qs[64]; f16 d} 2-bit ternary (QK=256)
        case QuantType::Q1_0:     return {128,  18};  // {f16 d; u8 qs[16]} 1-bit (QK1_0=128)
        case QuantType::Q2_0:     return { 64,  18};  // {f16 d; u8 qs[16]} 2-bit (QK2_0=64)
        default:                  return {0, 0};  // no known block layout
    }
}

float dequant_element(QuantType q, const uint8_t* blk, int i) {
    switch (q) {
        case QuantType::FP32: {
            float f;
            std::memcpy(&f, blk, 4);
            return f;
        }
        case QuantType::F16: {
            uint16_t h;
            std::memcpy(&h, blk, 2);
            return f16_to_float(h);
        }
        case QuantType::BF16:
            return bf16_to_float(*reinterpret_cast<const uint16_t*>(blk));
        case QuantType::I8: {   // {i8} — sign-preserving cast to float
            int8_t v;   std::memcpy(&v, blk, 1); return static_cast<float>(v);
        }
        case QuantType::I16: {  // {i16}
            int16_t v;  std::memcpy(&v, blk, 2); return static_cast<float>(v);
        }
        case QuantType::I32: {  // {i32}
            int32_t v;  std::memcpy(&v, blk, 4); return static_cast<float>(v);
        }
        case QuantType::I64: {  // {i64}
            int64_t v;  std::memcpy(&v, blk, 8); return static_cast<float>(v);
        }
        case QuantType::F64: {  // {f64} IEEE-754 double -> float
            double v;   std::memcpy(&v, blk, 8); return static_cast<float>(v);
        }

        case QuantType::Q4_0: {  // {f16 d; u8 qs[16]} 18B/32 (f16 scale d)
            float scale = f16_to_float(*reinterpret_cast<const uint16_t*>(blk));
            int idx = (i < 16) ? i : i - 16;
            uint8_t byte = blk[2 + idx];
            int val = (i < 16) ? (byte & 0x0F) : (byte >> 4);
            return static_cast<float>(val - 8) * scale;
        }
        case QuantType::Q8_0: {  // {f16 d; i8 qs[32]} 34B/32 (f16 scale d)
            float scale = f16_to_float(*reinterpret_cast<const uint16_t*>(blk));
            return static_cast<float>(reinterpret_cast<const int8_t*>(blk + 2)[i]) * scale;
        }
        case QuantType::Q4_1: {  // {f16 d; f16 m; u8 qs[16]} 20B/32 (f16 scale d,m)
            uint16_t d16, m16;
            std::memcpy(&d16, blk + 0, 2);
            std::memcpy(&m16, blk + 2, 2);
            float scale = f16_to_float(d16);
            float minv  = f16_to_float(m16);
            int idx = (i < 16) ? i : i - 16;
            uint8_t byte = blk[4 + idx];
            int val = (i < 16) ? (byte & 0x0F) : (byte >> 4);
            return static_cast<float>(val) * scale + minv;
        }
        case QuantType::Q5_0: {  // {f16 d; u32 qh; u8 qs[16]} 22B/32 (f16 scale d)
            uint16_t d16;
            std::memcpy(&d16, blk + 0, 2);
            float scale = f16_to_float(d16);
            uint32_t qh;
            std::memcpy(&qh, blk + 2, 4);
            int idx = (i < 16) ? i : i - 16;
            uint8_t xh0 = ((qh >> idx) << 4) & 0x10;
            uint8_t xh1 = ((qh >> (idx + 12))) & 0x10;
            int x0 = ((blk[6 + idx] & 0x0F) | xh0) - 16;
            int x1 = ((blk[6 + idx] >> 4) | xh1) - 16;
            int val = (i < 16) ? x0 : x1;
            return static_cast<float>(val) * scale;
        }
        case QuantType::Q5_1: {  // {f16 d; f16 m; u32 qh; u8 qs[16]} 24B/32 (f16 scale d,m)
            uint16_t d16, m16;
            std::memcpy(&d16, blk + 0, 2);
            std::memcpy(&m16, blk + 2, 2);
            float scale = f16_to_float(d16);
            float minv  = f16_to_float(m16);
            uint32_t qh;
            std::memcpy(&qh, blk + 4, 4);
            int idx = (i < 16) ? i : i - 16;
            uint8_t xh0 = ((qh >> idx) << 4) & 0x10;
            uint8_t xh1 = ((qh >> (idx + 12))) & 0x10;
            int x0 = (blk[8 + idx] & 0x0F) | xh0;
            int x1 = (blk[8 + idx] >> 4) | xh1;
            int val = (i < 16) ? x0 : x1;
            return static_cast<float>(val) * scale + minv;
        }
        case QuantType::Q8_1: {  // {f16 d; f16 s; i8 qs[32]} 36B/32 (s = precomputed sum, unused here)
            uint16_t d16;
            std::memcpy(&d16, blk + 0, 2);  // f16 d (bytes 0-1); f16 s (bytes 2-3) skipped
            float scale = f16_to_float(d16);
            return static_cast<float>(reinterpret_cast<const int8_t*>(blk + 4)[i]) * scale;  // qs @ byte 4
        }
        case QuantType::Q1_0_LEGACY: {  // {bf16 d; u8 qs[16]} 18B/32, 1-bit (tekom-internal legacy)
            float scale = bf16_to_float(*reinterpret_cast<const uint16_t*>(blk));
            int bit = (blk[2 + (i >> 3)] >> (i & 7)) & 1;
            return bit ? scale : -scale;
        }
        case QuantType::Q2_0_LEGACY: {  // {bf16 d; u8 qs[16]} 18B/64, 2-bit (tekom-internal legacy)
            float scale = bf16_to_float(*reinterpret_cast<const uint16_t*>(blk));
            int q = (blk[2 + (i >> 2)] >> ((i & 3) << 1)) & 3;
            return static_cast<float>(q - 1) * scale;
        }
        case QuantType::Q2_1: {  // {bf16 d; bf16 h; u8 qs[16]} 20B/32, 2-bit lo/hi
            uint16_t d16, h16;
            std::memcpy(&d16, blk + 0, 2);
            std::memcpy(&h16, blk + 2, 2);
            float scale = bf16_to_float(d16);
            float high  = bf16_to_float(h16);
            int idx = (i < 16) ? i : i - 16;
            int xl = (blk[4 + idx] & 0x03) - 1;
            int xh = ((blk[4 + idx] >> 2) & 0x03) - 1;
            int val = (i < 16) ? xl : xh;
            return static_cast<float>(val) * scale - high;
        }
        case QuantType::Q3_0: {  // {bf16 d; u32 qh; u8 qs[12]} 18B/32, 3-bit stream + 1-bit qh
            uint16_t d16;
            std::memcpy(&d16, blk + 0, 2);
            float scale = bf16_to_float(d16);
            uint32_t qh;
            std::memcpy(&qh, blk + 2, 4);
            int bit_pos = 3 * i;
            int byte = bit_pos / 8;
            int off  = bit_pos % 8;
            uint16_t tmp = blk[6 + byte];
            if (off + 3 > 8) tmp |= (static_cast<uint16_t>(blk[6 + byte + 1]) << 8);
            int q3 = (tmp >> off) & 0x7;
            int qh_bit = (qh >> i) & 1;
            int val = ((qh_bit << 3) | q3) - 32;
            return static_cast<float>(val) * scale;
        }
        case QuantType::Q3_1: {  // {bf16 d; bf16 h; u8 qs[16]} 20B/32, 2-bit lo/hi
            uint16_t d16, h16;
            std::memcpy(&d16, blk + 0, 2);
            std::memcpy(&h16, blk + 2, 2);
            float scale = bf16_to_float(d16);
            float high  = bf16_to_float(h16);
            int idx = (i < 16) ? i : i - 16;
            int xl = (blk[4 + idx] & 0x03) - 1;
            int xh = ((blk[4 + idx] >> 2) & 0x03) - 1;
            int val = (i < 16) ? xl : xh;
            return static_cast<float>(val) * scale - high;
        }
        case QuantType::Q6_0: {  // {bf16 d; u8 qs[16]} 18B/32, 4-bit
            // 16B/32 = 4-bit, self-consistent only (not the real 6-bit Q6_0 —
            // enum 105 is tekom-proprietary, isolated from real GGUF types)
            float scale = bf16_to_float(*reinterpret_cast<const uint16_t*>(blk));
            int val = (blk[2 + (i >> 1)] >> ((i & 1) << 2)) & 0x0F;
            return static_cast<float>(val) * scale;
        }

        case QuantType::FP8_E4M3:   // 1 byte = E4M3FN, no per-block scale (QK=1)
            return fp8_e4m3_to_float(*blk);

        case QuantType::FP8_E5M2:   // 1 byte = E5M2, no per-block scale (QK=1)
            return fp8_e5m2_to_float(*blk);

        case QuantType::IQ8_S: {  // {i8 min[128]; i8 d; u8 qs[256]} 385B/256
            const int8_t* min = reinterpret_cast<const int8_t*>(blk);
            const float d   = static_cast<float>(reinterpret_cast<const int8_t*>(blk + 128)[0]);
            const float q   = static_cast<float>(blk[129 + i]);
            return q * (0.5f * (static_cast<float>(min[i / 2]) - d));
        }

        case QuantType::Q8_K: {  // {f32 d; i8 qs[256]; i16 bsums[16]} 292B/256 (no min/scale split)
            float d;
            std::memcpy(&d, blk, 4);
            return d * static_cast<float>(reinterpret_cast<const int8_t*>(blk + 4)[i]);
        }

        case QuantType::Q2_K: {  // {u8 scales[16]; u8 qs[64]; f16 d, dmin} 84B/256
            const uint8_t* scales = blk;            // 0..15
            const uint8_t* qs     = blk + 16;       // 16..79
            const float d    = f16_to_float(*reinterpret_cast<const uint16_t*>(blk + 80));
            const float dmin = f16_to_float(*reinterpret_cast<const uint16_t*>(blk + 82));
            const int super = i / 128;              // 2 super-blocks of 128
            const int pos   = i % 128;
            const int j     = pos / 32;             // 4 sub-blocks of 32
            const int half  = (pos % 32) / 16;     // two 16-elem halves
            const int l     = pos % 16;
            const uint8_t sc = scales[super * 8 + j * 2 + half];
            const float dl   = d    * static_cast<float>(sc & 0xF);
            const float ml   = dmin * static_cast<float>(sc >> 4);
            const int q2     = (qs[super * 32 + half * 16 + l] >> (j * 2)) & 3;
            return dl * static_cast<float>(q2) - ml;
        }

        case QuantType::Q3_K: {  // {u8 hmask[32]; u8 qs[64]; u8 scales[12]; f16 d} 110B/256
            const uint8_t* hm   = blk;             // 0..31
            const uint8_t* qs   = blk + 32;        // 32..95
            const uint8_t* s12  = blk + 96;        // 96..107
            const float d = f16_to_float(*reinterpret_cast<const uint16_t*>(blk + 108));
            const int super = i / 128;
            const int pos   = i % 128;
            const int j     = pos / 32;
            const int half  = (pos % 32) / 16;
            const int l     = pos % 16;
            // Unpack 16 six-bit scales from the 12 packed bytes (aux trick).
            uint32_t aux[4];
            std::memcpy(aux, s12, 12);
            const uint32_t kmask1 = 0x03030303, kmask2 = 0x0F0F0F0F;
            const uint32_t tmp = aux[2];
            aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
            aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
            aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
            aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
            const int8_t* sc = reinterpret_cast<const int8_t*>(aux);
            const float dl = d * static_cast<float>(static_cast<uint8_t>(sc[super * 8 + j * 2 + half]) - 32);
            const int q2   = (qs[super * 32 + half * 16 + l] >> (j * 2)) & 3;
            const int hbit = (hm[half * 16 + l] >> (super * 4 + j)) & 1;
            return dl * static_cast<float>(q2 - (hbit ? 0 : 4));
        }

        case QuantType::Q4_K: {
            // {f16 d, dmin; u8 scales[12]; u8 qs[128]} 144B/256
            const float d    = f16_to_float(*reinterpret_cast<const uint16_t*>(blk + 0));
            const float dmin = f16_to_float(*reinterpret_cast<const uint16_t*>(blk + 2));
            const uint8_t* scales = blk + 4;       // 4..15
            const uint8_t* qs     = blk + 16;      // 16..143
            const int group = i / 64;              // 4 groups of 64
            const int sub   = (i % 64) / 32;      // two 32-elem halves
            const int l     = i % 32;
            uint8_t sc, m;
            get_scale_min_k4(group * 2 + sub, scales, &sc, &m);
            const uint8_t q4 = sub ? (qs[group * 32 + l] >> 4) : (qs[group * 32 + l] & 0xF);
            return d * static_cast<float>(sc) * static_cast<float>(q4) - dmin * static_cast<float>(m);
        }

        case QuantType::Q5_K: {  // {f16 d, dmin; u8 scales[12]; u8 qh[32]; u8 qs[128]} 176B/256
            const float d    = f16_to_float(*reinterpret_cast<const uint16_t*>(blk + 0));
            const float dmin = f16_to_float(*reinterpret_cast<const uint16_t*>(blk + 2));
            const uint8_t* scales = blk + 4;       // 4..15
            const uint8_t* qh     = blk + 16;      // 16..47
            const uint8_t* qs     = blk + 48;      // 48..175
            const int group = i / 64;              // 4 groups of 64
            const int sub   = (i % 64) / 32;
            const int l     = i % 32;
            uint8_t sc, m;
            get_scale_min_k4(group * 2 + sub, scales, &sc, &m);
            const uint8_t u   = static_cast<uint8_t>(sub ? (2 << (2 * group)) : (1 << (2 * group)));
            const uint8_t q5  = static_cast<uint8_t>(
                (sub ? (qs[group * 32 + l] >> 4) : (qs[group * 32 + l] & 0xF))
                + ((qh[l] & u) ? 16 : 0));
            return d * static_cast<float>(sc) * static_cast<float>(q5) - dmin * static_cast<float>(m);
        }

        case QuantType::Q6_K: {  // {u8 ql[128]; u8 qh[64]; i8 scales[16]; f16 d} 210B/256
            const uint8_t* ql     = blk;           // 0..127
            const uint8_t* qh     = blk + 128;     // 128..191
            const int8_t* scales  = reinterpret_cast<const int8_t*>(blk + 192);  // 192..207
            const float d = f16_to_float(*reinterpret_cast<const uint16_t*>(blk + 208));
            const int super = i / 128;             // 2 super-blocks of 128
            const int pos   = i % 128;
            const int group = pos / 32;            // 4 groups of 32 (q1..q4)
            const int l     = pos % 32;
            const int is    = l / 16;
            const uint8_t ql_byte = ql[super * 64 + l + ((group & 1) ? 32 : 0)];
            const uint8_t lo      = (group < 2) ? (ql_byte & 0xF) : (ql_byte >> 4);
            const uint8_t hi      = (qh[super * 32 + l] >> (group * 2)) & 3;
            const int q6          = (int)(lo | (hi << 4)) - 32;   // 6-bit signed, -32..31
            return d * static_cast<float>(scales[super * 8 + group * 2 + is]) * static_cast<float>(q6);
        }

        case QuantType::IQ2_XXS: {  // {f16 d; u16 qs[32]} 66B/256
            const float d = f16_to_float(*reinterpret_cast<const uint16_t*>(blk));
            const int ib32 = i / 32, pos = i % 32, l = pos / 8, j = pos % 8;
            const int base = 2 + 8 * ib32;
            const uint32_t a1 = (uint32_t)blk[base + 4] | ((uint32_t)blk[base + 5] << 8)
                              | ((uint32_t)blk[base + 6] << 16) | ((uint32_t)blk[base + 7] << 24);
            const float db = d * (0.5f + static_cast<float>(a1 >> 28)) * 0.25f;
            const uint8_t* g = reinterpret_cast<const uint8_t*>(&iq2xxs_grid[blk[base + l]]);
            const uint8_t signs = ksigns_iq2xs[(a1 >> (7 * l)) & 127];
            return db * static_cast<float>(g[j]) * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
        }

        case QuantType::IQ2_XS: {  // {f16 d; u16 qs[32]; u8 scales[8]} 74B/256
            const float d = f16_to_float(*reinterpret_cast<const uint16_t*>(blk));
            const int ib32 = i / 32, pos = i % 32, l = pos / 8, j = pos % 8;
            const uint8_t sc = blk[66 + ib32];
            const float db = d * (0.5f + static_cast<float>(l / 2 ? (sc >> 4) : (sc & 0xF))) * 0.25f;
            const uint16_t u = static_cast<uint16_t>(
                blk[2 + 8 * ib32 + 2 * l] | (blk[2 + 8 * ib32 + 2 * l + 1] << 8));
            const uint8_t* g = reinterpret_cast<const uint8_t*>(&iq2xs_grid[u & 511]);
            const uint8_t signs = ksigns_iq2xs[u >> 9];
            return db * static_cast<float>(g[j]) * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
        }

        case QuantType::IQ2_S: {  // {f16 d; u8 qs[64]; u8 qh[8]; u8 scales[8]} 82B/256
            const float d = f16_to_float(*reinterpret_cast<const uint16_t*>(blk));
            const int ib32 = i / 32, pos = i % 32, l = pos / 8, j = pos % 8;
            const uint8_t sc = blk[74 + ib32];
            const float dl = d * (0.5f + static_cast<float>(l / 2 ? (sc >> 4) : (sc & 0xF))) * 0.25f;
            const uint8_t qsb = blk[2 + 4 * ib32 + l];
            const uint8_t qhb = blk[66 + ib32];
            const uint16_t grid_idx = (uint16_t)(qsb | ((qhb << (8 - 2 * l)) & 0x300));
            const uint8_t* g = reinterpret_cast<const uint8_t*>(&iq2s_grid[grid_idx]);
            const uint8_t signs = blk[34 + 4 * ib32 + l];
            return dl * static_cast<float>(g[j]) * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
        }

        case QuantType::IQ3_XXS: {  // {f16 d; u8 qs[96]} 98B/256
            const float d = f16_to_float(*reinterpret_cast<const uint16_t*>(blk));
            const int ib32 = i / 32, pos = i % 32, l = pos / 8, j = pos % 8;
            const uint32_t aux = (uint32_t)blk[66 + 4 * ib32] | ((uint32_t)blk[67 + 4 * ib32] << 8)
                               | ((uint32_t)blk[68 + 4 * ib32] << 16) | ((uint32_t)blk[69 + 4 * ib32] << 24);
            const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
            const uint8_t* qs = blk + 2;
            const uint8_t sel = qs[8 * ib32 + 2 * l + (j >= 4 ? 1 : 0)];
            const uint8_t* g = reinterpret_cast<const uint8_t*>(&iq3xxs_grid[sel]);
            const uint8_t signs = ksigns_iq2xs[(aux >> (7 * l)) & 127];
            return db * static_cast<float>(g[j & 3]) * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
        }

        case QuantType::IQ3_S: {  // {f16 d; u8 qs[64]; u8 qh[8]; u8 signs[32]; u8 scales[4]} 110B/256
            const float d = f16_to_float(*reinterpret_cast<const uint16_t*>(blk));
            const int ib32 = i / 32, pos = i % 32, l = pos / 8, j = pos % 8;
            const uint8_t sc = blk[106 + ib32 / 2];
            const float db = d * (1.f + 2.f * static_cast<float>(ib32 % 2 ? (sc >> 4) : (sc & 0xF)));
            const uint8_t qh = blk[66 + ib32];
            const uint8_t qsb = blk[2 + 8 * ib32 + 2 * l + (j >= 4 ? 1 : 0)];
            const int shift = (j >= 4) ? (7 - 2 * l) : (8 - 2 * l);
            const uint16_t grid_idx = (uint16_t)(qsb | ((qh << shift) & 0x100));
            const uint8_t* g = reinterpret_cast<const uint8_t*>(&iq3s_grid[grid_idx]);
            const uint8_t signs = blk[74 + 4 * ib32 + l];
            return db * static_cast<float>(g[j & 3]) * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
        }

        case QuantType::IQ1_S: {  // {f16 d; u8 qs[32]; u16 qh[8]} 50B/256
            const float d = f16_to_float(*reinterpret_cast<const uint16_t*>(blk));
            const int ib = i / 32, pos = i % 32, l = pos / 8, j = pos % 8;
            const uint16_t qh = static_cast<uint16_t>(blk[34 + 2 * ib] | (blk[35 + 2 * ib] << 8));
            const float dl = d * (2.f * static_cast<float>((qh >> 12) & 7) + 1.f);
            const float delta = (qh & 0x8000) ? -IQ1S_DELTA : IQ1S_DELTA;
            const int idx = (int)blk[2 + 4 * ib + l] | (((qh >> (3 * l)) & 7) << 8);
            const int8_t* g = reinterpret_cast<const int8_t*>(&iq1s_grid[idx]);
            return dl * (static_cast<float>(g[j]) + delta);
        }

        case QuantType::IQ1_M: {  // {u8 qs[32]; u8 qh[16]; u8 scales[8]=u16[4]} 56B/256
            const uint8_t* qs = blk;                 // 0..31
            const uint8_t* qh = blk + 32;            // 32..47
            const uint16_t* sc = reinterpret_cast<const uint16_t*>(blk + 48);  // 48..55 (4 x u16)
            const int ib = i / 32, pos = i % 32, l = pos / 8, j = pos % 8;
            const uint16_t s0 = sc[0], s1 = sc[1], s2 = sc[2], s3 = sc[3];
            const uint16_t scale_u16 = (uint16_t)((s0 >> 12) | ((s1 >> 8) & 0xF0)
                                                | ((s2 >> 4) & 0xF00) | (s3 & 0xF000));
            const float d = f16_to_float(scale_u16);
            const uint16_t scv = sc[ib / 2];
            const uint8_t s6 = (scv >> (6 * (ib % 2) + (l >= 2 ? 3 : 0))) & 7;
            const float dl = d * (2.f * static_cast<float>(s6) + 1.f);
            const uint8_t qhb = qh[2 * ib + (l >= 2 ? 1 : 0)];
            const int idx = (int)qs[4 * ib + l] | ((qhb << ((l % 2) ? 4 : 8)) & 0x700);
            const int8_t* g = reinterpret_cast<const int8_t*>(&iq1s_grid[idx]);
            const float delta = (qhb & ((l % 2) ? 0x80 : 0x08)) ? -IQ1S_DELTA : IQ1S_DELTA;
            return dl * (static_cast<float>(g[j]) + delta);
        }

        case QuantType::IQ4_NL: {  // {f16 d; u8 qs[16]} 18B/32 (QK4_NL=32)
            const float d = f16_to_float(*reinterpret_cast<const uint16_t*>(blk));
            // qs[j] low nibble -> elem j, high nibble -> elem j+16 (j = 0..15)
            const int j = (i < 16) ? i : i - 16;
            const uint8_t q = blk[2 + j];
            const int idx = (i < 16) ? (q & 0xF) : (q >> 4);
            return d * static_cast<float>(kvalues_iq4nl[idx]);
        }

        case QuantType::IQ4_XS: {  // {f16 d; u16 scales_h; u8 scales_l[4]; u8 qs[128]} 136B/256
            const float d = f16_to_float(*reinterpret_cast<const uint16_t*>(blk));
            const uint16_t scales_h = static_cast<uint16_t>(blk[2] | (blk[3] << 8));
            const int ib = i / 32, pos = i % 32;
            const uint8_t sl = blk[4 + ib / 2];
            const int ls = ((sl >> (4 * (ib % 2))) & 0xF) | (((scales_h >> (2 * ib)) & 3) << 4);
            const float dl = d * static_cast<float>(ls - 32);
            const int j = pos < 16 ? pos : pos - 16;
            const uint8_t q = blk[8 + 16 * ib + j];
            const int idx = (pos < 16) ? (q & 0xF) : (q >> 4);
            return dl * static_cast<float>(kvalues_iq4nl[idx]);
        }

        case QuantType::MXFP4: {  // {u8 e (E8M0); u8 qs[16]} 17B/32 — OCP MX FP4 (E2M1)
            // Low nibble of byte j decodes element j, high nibble element j+16.
            // d = 0.5*2^(e-127) pairs with the doubled codebook (kvalues = 2*E2M1).
            const float d = e8m0_half_to_float(blk[0]);
            const int j = (i < 16) ? i : i - 16;
            const uint8_t q = blk[1 + j];
            const int code = (i < 16) ? (q & 0x0F) : (q >> 4);
            return static_cast<float>(kvalues_fp4[code]) * d;
        }

        case QuantType::NVFP4: {  // {u8 d[4] (UE4M3); u8 qs[32]} 36B/64 — 4 x 16-elem sub-blocks
            const int s = i / 16;
            const int r = i % 16;
            const float d = ue4m3_to_float(blk[s]);
            // Within sub-block s, byte s*8 + r%8 holds two codes (ref
            // dequantize_row_nvfp4): low nibble -> element r (r<8),
            // high nibble -> element r-8 (r>=8).
            const uint8_t q = blk[4 + s * 8 + (r % 8)];
            const int code = (r < 8) ? (q & 0x0F) : (q >> 4);
            return static_cast<float>(kvalues_fp4[code]) * d;
        }

        case QuantType::NVFP4_KV: {  // {u8 qs[8]; u8 d (UE4M3)} 9B/16 — KV NVFP4
            // A non-finite block is marked by the E4M3 NaN byte; every element
            // decodes NaN (Splash convention: non-finite blocks read back
            // non-finite, like a BF16 page's would).
            if (blk[8] == 0x7F) return std::numeric_limits<float>::quiet_NaN();
            // Byte j holds dims 2j (low nibble) and 2j+1 (high nibble).
            const uint8_t q = blk[i >> 1];
            const int code = (i % 2 == 0) ? (q & 0x0F) : (q >> 4);
            // Doubled codebook × 0.5 UE4M3 scale decode = the exact true value
            // (the same convention as the weight NVFP4 case above).
            return static_cast<float>(kvalues_fp4[code]) * ue4m3_to_float(blk[8]);
        }

        case QuantType::Q2_0: {  // {f16 d; u8 qs[16]} 18B/64, 2-bit — real reference Q2_0
            // Code grid: 00=-1, 01=0, 10=+1, 11=+2 (y = (q - 1) * d).
            const float scale = f16_to_float(*reinterpret_cast<const uint16_t*>(blk));
            const int q = (blk[2 + (i >> 2)] >> ((i & 3) << 1)) & 3;
            return static_cast<float>(q - 1) * scale;
        }

        case QuantType::Q1_0: {  // {f16 d; u8 qs[16]} 18B/128, 1-bit — real reference Q1_0
            const float d = f16_to_float(*reinterpret_cast<const uint16_t*>(blk));
            const uint8_t bit = (blk[2 + (i >> 3)] >> (i & 7)) & 1;
            return bit ? d : -d;
        }

        case QuantType::TQ2_0: {  // {u8 qs[64]; f16 d} 66B/256, 2-bit ternary
            const float d = f16_to_float(*reinterpret_cast<const uint16_t*>(blk + 64));
            const int g = i >> 7;      // which 128-elem half: 0 or 1
            const int off = i & 127;
            const int l = off >> 5;    // 0..3
            const int m = off & 31;    // 0..31
            const int code = (blk[g * 32 + m] >> (l * 2)) & 3;
            return static_cast<float>(code - 1) * d;
        }

        case QuantType::TQ1_0: {  // {u8 qs[48]; u8 qh[4]; f16 d} 54B/256, base-3 trits
            // Mirrors reference dequantize_row_tq1_0: q = (u8)(byte * pow3[n]),
            // xi = ((u16)q * 3) >> 8, y = (xi - 1) * d. The u8 truncation of q is
            // part of the reference math and is preserved here.
            static const uint8_t pow3[6] = {1, 3, 9, 27, 81, 243};
            const float d = f16_to_float(*reinterpret_cast<const uint16_t*>(blk + 52));
            uint8_t byte; int n;
            if (i < 160)       { n = i / 32;           byte = blk[i % 32]; }
            else if (i < 240)  { n = (i - 160) / 16;   byte = blk[32 + ((i - 160) % 16)]; }
            else               { n = (i - 240) / 4;    byte = blk[48 + ((i - 240) % 4)]; }
            const uint8_t q = byte * pow3[n];
            const int16_t xi = static_cast<int16_t>((static_cast<uint16_t>(q) * 3) >> 8);
            return static_cast<float>(xi - 1) * d;
        }

        default:
            throw std::runtime_error(
                "dequant_element: unsupported quant type " + std::to_string(static_cast<int>(q)));
    }
}

bool can_dequant(QuantType q) {
    switch (q) {
        case QuantType::FP32: case QuantType::F16: case QuantType::BF16:
        case QuantType::I8: case QuantType::I16: case QuantType::I32:
        case QuantType::I64: case QuantType::F64:
        case QuantType::Q4_0: case QuantType::Q8_0: case QuantType::Q4_1:
        case QuantType::Q5_0: case QuantType::Q5_1: case QuantType::Q8_1:
        case QuantType::Q1_0_LEGACY: case QuantType::Q2_0_LEGACY: case QuantType::Q2_1:
        case QuantType::Q3_0: case QuantType::Q3_1: case QuantType::Q6_0:
        case QuantType::FP8_E4M3: case QuantType::FP8_E5M2: case QuantType::IQ8_S:
        case QuantType::Q2_K: case QuantType::Q3_K: case QuantType::Q4_K:
        case QuantType::Q5_K: case QuantType::Q6_K: case QuantType::Q8_K:
        case QuantType::IQ2_XXS: case QuantType::IQ2_XS: case QuantType::IQ2_S:
        case QuantType::IQ3_XXS: case QuantType::IQ3_S: case QuantType::IQ1_S:
        case QuantType::IQ1_M: case QuantType::IQ4_NL: case QuantType::IQ4_XS:
        case QuantType::MXFP4: case QuantType::NVFP4: case QuantType::NVFP4_KV:
        case QuantType::Q1_0: case QuantType::TQ1_0: case QuantType::TQ2_0:
        case QuantType::Q2_0:
            return true;
        case QuantType::TURBO:
            // Vector-quant KV-cache type (codebook over a Hadamard-rotated row),
            // not a scalar quant: decoded via turbo_quant, never per-element.
            return false;
        default:
            // Not dequant-capable: only the reference-removed type bytes (4, 5,
            // 31-33, 36-38) and 43..99 (no such type).
            // The tekom-internal types 100..108 (Q1_0_LEGACY..Q6_0, IQ8_S, FP8) ARE
            // dequant-capable — they're self-consistently verified against independent
            // reference decoders and are unreachable by real GGUF files (type IDs < 31).
            // As tekom grows its own quant formats (which have no comparable external
            // source to verify against), self-consistency is the verification bar, so
            // they stay enabled here rather than refused.
            return false;  // size may be known (quant_layout) but decode is not
    }
}

namespace {

// Pack 32 five-bit codes (0..31) into the Q5_0/Q5_1 layout: qs holds the low
// 4 bits (2 per byte), qh holds the high bit — bit i of qh is the high bit of
// element i (bits 0..15 -> elements 0..15, bits 16..31 -> elements 16..31),
// the arrangement dequant_element reads.
void pack_q5(const int* q, uint8_t* qs, uint32_t* qh) {
    for (int i = 0; i < 16; ++i) {
        qs[i] = static_cast<uint8_t>((q[i] & 0x0F) | ((q[16 + i] & 0x0F) << 4));
        *qh |= static_cast<uint32_t>((q[i] >> 4) & 1) << i;
        *qh |= static_cast<uint32_t>((q[16 + i] >> 4) & 1) << (16 + i);
    }
}

}  // namespace

void quantize_block(QuantType q, const float* x, uint8_t* blk) {
    switch (q) {
        case QuantType::FP32: {
            std::memcpy(blk, x, sizeof(float));
            return;
        }
        case QuantType::F16: {
            uint16_t h = float_to_f16(x[0]);
            std::memcpy(blk, &h, 2);
            return;
        }
        case QuantType::BF16: {
            // Round-to-nearest-even on the 16-bit mantissa drop.
            uint32_t bits;
            std::memcpy(&bits, &x[0], sizeof(float));
            uint16_t b16 = static_cast<uint16_t>((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
            std::memcpy(blk, &b16, 2);
            return;
        }
        case QuantType::Q4_0: {  // {f16 d; u8 qs[16]} 18B/32
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[i]));
            uint16_t d16 = float_to_f16(amax / 8.0f);
            std::memcpy(blk, &d16, 2);
            float d = f16_to_float(d16);
            float id = d != 0.0f ? 1.0f / d : 0.0f;
            for (int i = 0; i < 16; ++i) {
                int q0 = std::clamp<int>(static_cast<int>(std::lround(x[i] * id)), -8, 7) + 8;
                int q1 = std::clamp<int>(static_cast<int>(std::lround(x[16 + i] * id)), -8, 7) + 8;
                blk[2 + i] = static_cast<uint8_t>(q0 | (q1 << 4));
            }
            return;
        }
        case QuantType::Q8_0: {  // {f16 d; i8 qs[32]} 34B/32
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[i]));
            uint16_t d16 = float_to_f16(amax / 127.0f);
            std::memcpy(blk, &d16, 2);
            float d = f16_to_float(d16);
            float id = d != 0.0f ? 1.0f / d : 0.0f;
            for (int i = 0; i < 32; ++i) {
                blk[2 + i] = static_cast<uint8_t>(
                    std::clamp<int>(static_cast<int>(std::lround(x[i] * id)), -127, 127));
            }
            return;
        }
        case QuantType::Q4_1: {  // {f16 d; f16 m; u8 qs[16]} 20B/32, val = code*d + m
            float mn = x[0], mx = x[0];
            for (int i = 1; i < 32; ++i) { mn = std::min(mn, x[i]); mx = std::max(mx, x[i]); }
            uint16_t d16 = float_to_f16((mx - mn) / 15.0f);
            uint16_t m16 = float_to_f16(mn);
            std::memcpy(blk, &d16, 2);
            std::memcpy(blk + 2, &m16, 2);
            float d = f16_to_float(d16);
            float minv = f16_to_float(m16);
            float id = d != 0.0f ? 1.0f / d : 0.0f;
            for (int i = 0; i < 16; ++i) {
                int q0 = std::clamp<int>(static_cast<int>(std::lround((x[i] - minv) * id)), 0, 15);
                int q1 = std::clamp<int>(static_cast<int>(std::lround((x[16 + i] - minv) * id)), 0, 15);
                blk[4 + i] = static_cast<uint8_t>(q0 | (q1 << 4));
            }
            return;
        }
        case QuantType::Q5_0: {  // {f16 d; u32 qh; u8 qs[16]} 22B/32
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[i]));
            uint16_t d16 = float_to_f16(amax / 16.0f);
            std::memcpy(blk, &d16, 2);
            float d = f16_to_float(d16);
            float id = d != 0.0f ? 1.0f / d : 0.0f;
            int q[32];
            for (int i = 0; i < 32; ++i) {
                q[i] = std::clamp<int>(static_cast<int>(std::lround(x[i] * id)), -16, 15) + 16;
            }
            uint32_t qh = 0;
            pack_q5(q, blk + 6, &qh);
            std::memcpy(blk + 2, &qh, 4);
            return;
        }
        case QuantType::Q5_1: {  // {f16 d; f16 m; u32 qh; u8 qs[16]} 24B/32, val = code*d + m
            float mn = x[0], mx = x[0];
            for (int i = 1; i < 32; ++i) { mn = std::min(mn, x[i]); mx = std::max(mx, x[i]); }
            uint16_t d16 = float_to_f16((mx - mn) / 30.0f);  // 30 levels fit in 5 bits
            uint16_t m16 = float_to_f16(mn);
            std::memcpy(blk, &d16, 2);
            std::memcpy(blk + 2, &m16, 2);
            float d = f16_to_float(d16);
            float minv = f16_to_float(m16);
            float id = d != 0.0f ? 1.0f / d : 0.0f;
            int q[32];
            for (int i = 0; i < 32; ++i) {
                q[i] = std::clamp<int>(static_cast<int>(std::lround((x[i] - minv) * id)), 0, 30);
            }
            uint32_t qh = 0;
            pack_q5(q, blk + 8, &qh);
            std::memcpy(blk + 4, &qh, 4);
            return;
        }
        case QuantType::NVFP4_KV: {  // {u8 qs[8]; u8 d (UE4M3)} 9B/16 — KV NVFP4
            float amax = 0.0f;
            bool nonfinite = false;
            for (int i = 0; i < 16; ++i) {
                if (!std::isfinite(x[i])) nonfinite = true;
                amax = std::max(amax, std::fabs(x[i]));
            }
            if (nonfinite) {
                // 0x7F marker; the codes are irrelevant (decode returns NaN
                // before reading them).
                std::memset(blk, 0, 8);
                blk[8] = 0x7F;
                return;
            }
            const float scale = nvfp4_kv_scale(amax);
            for (int j = 0; j < 8; ++j) {
                blk[j] = static_cast<uint8_t>(nvfp4_kv_code(x[2 * j], scale) |
                                              (nvfp4_kv_code(x[2 * j + 1], scale) << 4));
            }
            // Scale byte = the top 9 bits of half(scale/256) — exact for every
            // grid value (a 4-bit mantissa fits half's 11, subnormals to
            // 2^-24), the inverse of ue4m3_to_float's ×0.5.
            blk[8] = static_cast<uint8_t>(float_to_f16(scale * (1.0f / 256.0f)) >> 7);
            return;
        }
        default:
            throw std::runtime_error(
                "quantize_block: unsupported quant type " + std::to_string(static_cast<int>(q)));
    }
}

}  // namespace tekom
