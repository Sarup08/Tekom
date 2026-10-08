#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Metal Shading Language Kernels — Phase 2 Fused Elementwise & Quantized GEMV
// ============================================================================

// ============================================================================
// rms_norm_metal — RMS Normalization
// ============================================================================
kernel void rms_norm_kernel(
    constant const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant const int& hidden_dim [[buffer(2)]],
    constant const float& eps [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= hidden_dim) return;

    float val = x[gid];
    // Note: Full reduction requires threadgroup sync — simplified here
    y[gid] = val * rsqrt(val * val / hidden_dim + eps);
}

// ============================================================================
// swiglu_metal — Fused SwiGLU Activation
// ============================================================================
kernel void swiglu_kernel(
    constant const float* x [[buffer(0)]],
    constant const float* gate [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant const int& hidden_dim [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= hidden_dim) return;

    float x_val = x[gid];
    float gate_val = gate[gid];

    // sigmoid(x) = 1 / (1 + exp(-x))
    float sigmoid = 1.0 / (1.0 + exp(-x_val));

    y[gid] = x_val * sigmoid * gate_val;
}

// ============================================================================
// yarn_rope_metal — YaRN Rotary Position Embeddings
// ============================================================================
kernel void yarn_rope_kernel(
    device float* q [[buffer(0)]],
    device float* k [[buffer(1)]],
    constant const int32_t* positions [[buffer(2)]],
    constant const int& seq_len [[buffer(3)]],
    constant const int& head_dim [[buffer(4)]],
    constant const float& base [[buffer(5)]],
    constant const float& scale [[buffer(6)]],
    constant const float& low_freq_factor [[buffer(7)]],
    constant const float& high_freq_factor [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= seq_len * head_dim) return;

    int pos_idx = gid / head_dim;
    int dim_idx = gid % head_dim;

    int32_t pos = positions[pos_idx];

    float dim_float = float(dim_idx);
    float freq = pow(base, -dim_float / float(head_dim));

    // YaRN low/high frequency pass
    if (freq < low_freq_factor) {
        freq = freq * scale;
    } else if (freq > high_freq_factor) {
        freq = freq / scale;
    }

    float angle = float(pos) * freq;
    float cos_val = cos(angle);
    float sin_val = sin(angle);

    // Apply rotation to Q and K (interleaved)
    int qk_idx = gid * 2;
    float q_val = q[qk_idx];
    float k_val = k[qk_idx];

    q[qk_idx] = q_val * cos_val - k_val * sin_val;
    k[qk_idx] = k_val * cos_val + q_val * sin_val;
}

// ============================================================================
// gemv_q4_0_metal — Quantized GEMV with Q4_0 (4-bit nibbles)
// ============================================================================
kernel void gemv_q4_0_kernel(
    constant const uchar* A [[buffer(0)]],
    constant const float* scales [[buffer(1)]],
    constant const float* x [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant const int& n_rows [[buffer(4)]],
    constant const int& n_cols [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 tpb [[threads_per_threadgroup]]
) {
    int row_idx = gid.x;
    if (row_idx >= n_rows) return;

    constant const uchar* row = A + row_idx * (n_cols / 2);
    float scale = scales[row_idx];
    float sum = 0.0;

    // Each thread processes multiple columns
    for (int i = tid.x; i < n_cols / 2; i += tpb.x) {
        uchar nibbles = row[i];
        int a0 = int(nibbles & 0x0F) - 8;  // Lower nibble, signed
        int a1 = int((nibbles >> 4) & 0x0F) - 8;  // Upper nibble, signed

        sum += float(a0) * x[i * 2];
        sum += float(a1) * x[i * 2 + 1];
    }

    // Threadgroup reduction using simd_sum
    sum = simd_sum(sum);

    if (tid.x == 0) {
        y[row_idx] = sum * scale;
    }
}

// ============================================================================
// gemv_q8_0_metal — Quantized GEMV with Q8_0 (8-bit integers)
// ============================================================================
kernel void gemv_q8_0_kernel(
    constant const char* A [[buffer(0)]],
    constant const float* scales [[buffer(1)]],
    constant const float* x [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant const int& n_rows [[buffer(4)]],
    constant const int& n_cols [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 tpb [[threads_per_threadgroup]]
) {
    int row_idx = gid.x;
    if (row_idx >= n_rows) return;

    constant const char* row = A + row_idx * n_cols;
    float scale = scales[row_idx];
    float sum = 0.0;

    for (int i = tid.x; i < n_cols; i += tpb.x) {
        sum += float(row[i]) * x[i];
    }

    // Threadgroup reduction using simd_sum
    sum = simd_sum(sum);

    if (tid.x == 0) {
        y[row_idx] = sum * scale;
    }
}

// ============================================================================
// gemv_fp8_e5m2_metal — GEMV with FP8 E5M2 format
// ============================================================================
float fp8_e5m2_to_float(uchar val) {
    // E5M2 layout: 1 sign, 5 exponent, 2 mantissa
    uint bits = uint(val);
    uint float_bits;

    // Extract components
    uint sign = (bits >> 7) & 0x1;
    uint exp = (bits >> 2) & 0x1F;
    uint mant = bits & 0x3;

    if (exp == 0) {
        // Subnormal or zero
        if (mant == 0) {
            float_bits = sign << 31;  // +/-0
        } else {
            // Subnormal: denormalized number
            float_bits = (sign << 31) | ((0x7F - 15) << 23) | (mant << 21);
        }
    } else if (exp == 31) {
        // Inf or NaN
        if (mant == 0) {
            float_bits = (sign << 31) | (0xFF << 23);  // Inf
        } else {
            float_bits = (sign << 31) | (0xFF << 23) | (mant << 21);  // NaN
        }
    } else {
        // Normal number
        float_bits = (sign << 31) | ((exp + (127 - 15)) << 23) | (mant << 21);
    }

    return as_type<float>(float_bits);
}

kernel void gemv_fp8_e5m2_kernel(
    constant const uchar* A [[buffer(0)]],
    constant const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant const int& n_rows [[buffer(3)]],
    constant const int& n_cols [[buffer(4)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 tpb [[threads_per_threadgroup]]
) {
    int row_idx = gid.x;
    if (row_idx >= n_rows) return;

    constant const uchar* row = A + row_idx * n_cols;
    float sum = 0.0;

    for (int i = tid.x; i < n_cols; i += tpb.x) {
        float a_val = fp8_e5m2_to_float(row[i]);
        sum += a_val * x[i];
    }

    // Threadgroup reduction using simd_sum
    sum = simd_sum(sum);

    if (tid.x == 0) {
        y[row_idx] = sum;
    }
}

// ============================================================================
// Phase 1: raw-A Q8_0 / Q4_0 GEMV — real GGUF block layouts, f16 scale hoisted
// per 32-elem block. 1:1 MSL port of the CPU _hoisted kernels (cpu_backend.h).
// Mirrors the embedded GEMV_Q8_0_RAW / GEMV_Q4_0_RAW sources in
// metal_backend.mm (which are the compiled ones).
// ============================================================================
static inline float f16_to_float(uint16_t h) {
    uint32_t sign = (h >> 15) & 1u;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    float v;
    if (exp == 0u) {
        v = (mant == 0u) ? ((sign != 0u) ? -0.0f : 0.0f) : ldexp((float)mant, -24);
    } else if (exp == 31u) {
        v = (mant != 0u) ? NAN : ((sign != 0u) ? -INFINITY : INFINITY);
    } else {
        v = ldexp(1.0f + (float)mant / 1024.0f, (int)exp - 15);
    }
    if (sign != 0u && !isnan(v)) v = -v;
    return v;
}

kernel void gemv_q8_0_raw_kernel(
    constant const uint8_t* A [[buffer(0)]],
    constant const float* x [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const int& n_rows [[buffer(3)]],
    constant const int& n_cols [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n_rows) return;

    int blocks = (n_cols + 31) / 32;
    constant const uint8_t* row = A + (size_t)gid * blocks * 34;
    float sum = 0.0f;

    for (int b = 0; b < blocks; ++b) {
        constant const uint8_t* blk = row + b * 34;
        uint16_t d16 = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
        float scale = f16_to_float(d16);
        for (int i = 0; i < 32 && b * 32 + i < n_cols; ++i) {
            sum += (float)((int8_t)blk[2 + i]) * scale * x[b * 32 + i];
        }
    }

    Out[gid] = sum;
}

kernel void gemv_q4_0_raw_kernel(
    constant const uint8_t* A [[buffer(0)]],
    constant const float* x [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const int& n_rows [[buffer(3)]],
    constant const int& n_cols [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n_rows) return;

    int blocks = (n_cols + 31) / 32;
    constant const uint8_t* row = A + (size_t)gid * blocks * 18;
    float sum = 0.0f;

    for (int b = 0; b < blocks; ++b) {
        constant const uint8_t* blk = row + b * 18;
        uint16_t d16 = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
        float scale = f16_to_float(d16);
        for (int i = 0; i < 32 && b * 32 + i < n_cols; ++i) {
            int idx = (i < 16) ? i : i - 16;
            uint8_t byte = blk[2 + idx];
            int val = (i < 16) ? (byte & 0x0F) : (byte >> 4);
            sum += (float)(val - 8) * scale * x[b * 32 + i];
        }
    }

    Out[gid] = sum;
}

// ============================================================================
// Phase 2–6: raw-A K-family GEMV — 256-elem super-blocks. 1:1 MSL port of the
// CPU K math (cpu_backend.h _hoisted / dequant_element); mirrors the embedded GEMV_Q2_K /
// GEMV_Q3_K / GEMV_Q4_K / GEMV_Q5_K / GEMV_Q6_K / GEMV_Q8_K sources in
// metal_backend.mm. (This file is a readable reference; the .mm compiles its
// own embedded copies via newLibraryWithSource.)
// ============================================================================

kernel void gemv_q2_k_raw_kernel(
    constant const uint8_t* A [[buffer(0)]],
    constant const float* x [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const int& n_rows [[buffer(3)]],
    constant const int& n_cols [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n_rows) return;

    int blocks = (n_cols + 255) / 256;
    constant const uint8_t* row = A + (size_t)gid * blocks * 84;
    float sum = 0.0f;

    for (int b = 0; b < blocks; ++b) {
        constant const uint8_t* blk = row + b * 84;
        constant const uint8_t* scales = blk;           // 0..15
        constant const uint8_t* qs = blk + 16;         // 16..79
        float d    = f16_to_float((uint16_t)blk[80] | ((uint16_t)blk[81] << 8));
        float dmin = f16_to_float((uint16_t)blk[82] | ((uint16_t)blk[83] << 8));
        for (int i = 0; i < 256 && b * 256 + i < n_cols; ++i) {
            int super = i / 128;
            int pos   = i % 128;
            int j     = pos / 32;
            int hf    = (pos % 32) / 16;
            int ll    = pos % 16;
            uint8_t sc = scales[super * 8 + j * 2 + hf];
            float dl = d * (float)(sc & 0xF);
            float ml = dmin * (float)(sc >> 4);
            int q2 = (qs[super * 32 + hf * 16 + ll] >> (j * 2)) & 3;
            sum += (dl * (float)q2 - ml) * x[b * 256 + i];
        }
    }

    Out[gid] = sum;
}

kernel void gemv_q3_k_raw_kernel(
    constant const uint8_t* A [[buffer(0)]],
    constant const float* x [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const int& n_rows [[buffer(3)]],
    constant const int& n_cols [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n_rows) return;

    int blocks = (n_cols + 255) / 256;
    constant const uint8_t* row = A + (size_t)gid * blocks * 110;
    float sum = 0.0f;

    for (int b = 0; b < blocks; ++b) {
        constant const uint8_t* blk = row + b * 110;
        constant const uint8_t* hm = blk;             // 0..31
        constant const uint8_t* qs = blk + 32;       // 32..95
        constant const uint8_t* s12 = blk + 96;      // 96..107
        float d = f16_to_float((uint16_t)blk[108] | ((uint16_t)blk[109] << 8));
        // Assemble the three little-endian u32s byte-wise (110-B block is not
        // 4-byte aligned, so a raw u32 load would be misaligned).
        uint32_t a0 = s12[0] | (s12[1] << 8) | (s12[2] << 16) | (s12[3] << 24);
        uint32_t a1 = s12[4] | (s12[5] << 8) | (s12[6] << 16) | (s12[7] << 24);
        uint32_t a2 = s12[8] | (s12[9] << 8) | (s12[10] << 16) | (s12[11] << 24);
        uint32_t kmask1 = 0x03030303u, kmask2 = 0x0F0F0F0Fu;
        uint32_t o0 = (a0 & kmask2) | (((a2 >> 0) & kmask1) << 4);
        uint32_t o1 = (a1 & kmask2) | (((a2 >> 2) & kmask1) << 4);
        uint32_t o2 = ((a0 >> 4) & kmask2) | (((a2 >> 4) & kmask1) << 4);
        uint32_t o3 = ((a1 >> 4) & kmask2) | (((a2 >> 6) & kmask1) << 4);
        for (int i = 0; i < 256 && b * 256 + i < n_cols; ++i) {
            int super = i / 128;
            int pos   = i % 128;
            int j     = pos / 32;
            int hf    = (pos % 32) / 16;
            int ll    = pos % 16;
            int sidx = super * 8 + j * 2 + hf;
            uint32_t packed = (sidx < 4) ? o0 : (sidx < 8) ? o1 : (sidx < 12) ? o2 : o3;
            uint8_t sval = (packed >> ((sidx % 4) * 8)) & 0x3Fu;
            float dl = d * (float)((int)sval - 32);
            int q2 = (qs[super * 32 + hf * 16 + ll] >> (j * 2)) & 3;
            int hbit = (hm[hf * 16 + ll] >> (super * 4 + j)) & 1;
            sum += dl * (float)(q2 - (hbit ? 0 : 4)) * x[b * 256 + i];
        }
    }

    Out[gid] = sum;
}

kernel void gemv_q4_k_raw_kernel(
    constant const uint8_t* A [[buffer(0)]],
    constant const float* x [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const int& n_rows [[buffer(3)]],
    constant const int& n_cols [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n_rows) return;

    int blocks = (n_cols + 255) / 256;
    constant const uint8_t* row = A + (size_t)gid * blocks * 144;
    float sum = 0.0f;

    for (int b = 0; b < blocks; ++b) {
        constant const uint8_t* blk = row + b * 144;
        constant const uint8_t* scales = blk + 4;
        constant const uint8_t* qs = blk + 16;
        float d = f16_to_float((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
        float dmin = f16_to_float((uint16_t)blk[2] | ((uint16_t)blk[3] << 8));
        float ds[8];
        float dm[8];
        for (int h = 0; h < 8; ++h) {
            uint8_t sc, m;
            if (h < 4) {
                sc = scales[h] & 63;
                m = scales[h + 4] & 63;
            } else {
                sc = (uint8_t)((scales[h + 4] & 0xF) | ((scales[h - 4] >> 6) << 4));
                m = (uint8_t)((scales[h + 4] >> 4) | ((scales[h] >> 6) << 4));
            }
            ds[h] = d * (float)sc;
            dm[h] = dmin * (float)m;
        }
        for (int i = 0; i < 256 && b * 256 + i < n_cols; ++i) {
            int group = i / 64;
            int sub = (i % 64) / 32;
            int l = i % 32;
            uint8_t q4 = sub ? (qs[group * 32 + l] >> 4) : (qs[group * 32 + l] & 0xF);
            int h = group * 2 + sub;
            sum += ((float)q4 * ds[h] - dm[h]) * x[b * 256 + i];
        }
    }

    Out[gid] = sum;
}

kernel void gemv_q5_k_raw_kernel(
    constant const uint8_t* A [[buffer(0)]],
    constant const float* x [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const int& n_rows [[buffer(3)]],
    constant const int& n_cols [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n_rows) return;

    int blocks = (n_cols + 255) / 256;
    constant const uint8_t* row = A + (size_t)gid * blocks * 176;
    float sum = 0.0f;

    for (int b = 0; b < blocks; ++b) {
        constant const uint8_t* blk = row + b * 176;
        constant const uint8_t* scales = blk + 4;
        constant const uint8_t* qh = blk + 16;
        constant const uint8_t* qs = blk + 48;
        float d = f16_to_float((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
        float dmin = f16_to_float((uint16_t)blk[2] | ((uint16_t)blk[3] << 8));
        float ds[8];
        float dm[8];
        for (int h = 0; h < 8; ++h) {
            uint8_t sc, m;
            if (h < 4) {
                sc = scales[h] & 63;
                m = scales[h + 4] & 63;
            } else {
                sc = (uint8_t)((scales[h + 4] & 0xF) | ((scales[h - 4] >> 6) << 4));
                m = (uint8_t)((scales[h + 4] >> 4) | ((scales[h] >> 6) << 4));
            }
            ds[h] = d * (float)sc;
            dm[h] = dmin * (float)m;
        }
        for (int i = 0; i < 256 && b * 256 + i < n_cols; ++i) {
            int group = i / 64;
            int sub = (i % 64) / 32;
            int l = i % 32;
            uint8_t u = sub ? (2 << (2 * group)) : (1 << (2 * group));
            uint8_t q5 = (sub ? (qs[group * 32 + l] >> 4) : (qs[group * 32 + l] & 0xF))
                       + ((qh[l] & u) ? 16 : 0);
            int h = group * 2 + sub;
            sum += ((float)q5 * ds[h] - dm[h]) * x[b * 256 + i];
        }
    }

    Out[gid] = sum;
}

kernel void gemv_q6_k_raw_kernel(
    constant const uint8_t* A [[buffer(0)]],
    constant const float* x [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const int& n_rows [[buffer(3)]],
    constant const int& n_cols [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n_rows) return;

    int blocks = (n_cols + 255) / 256;
    constant const uint8_t* row = A + (size_t)gid * blocks * 210;
    float sum = 0.0f;

    for (int b = 0; b < blocks; ++b) {
        constant const uint8_t* blk = row + b * 210;
        constant const uint8_t* ql = blk;
        constant const uint8_t* qh = blk + 128;
        constant const int8_t* scales = (constant const int8_t*)(blk + 192);
        float d = f16_to_float((uint16_t)blk[208] | ((uint16_t)blk[209] << 8));
        for (int i = 0; i < 256 && b * 256 + i < n_cols; ++i) {
            int super = i / 128;
            int pos = i % 128;
            int group = pos / 32;
            int l = pos % 32;
            int is = l / 16;
            uint8_t qlb = ql[super * 64 + l + ((group & 1) ? 32 : 0)];
            uint8_t lo = (group < 2) ? (qlb & 0xF) : (qlb >> 4);
            uint8_t hi = (qh[super * 32 + l] >> (group * 2)) & 3;
            int q6 = (int)(lo | (hi << 4)) - 32;
            sum += d * (float)scales[super * 8 + group * 2 + is] * (float)q6 * x[b * 256 + i];
        }
    }

    Out[gid] = sum;
}

kernel void gemv_q8_k_raw_kernel(
    constant const uint8_t* A [[buffer(0)]],
    constant const float* x [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const int& n_rows [[buffer(3)]],
    constant const int& n_cols [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n_rows) return;

    int blocks = (n_cols + 255) / 256;
    constant const uint8_t* row = A + (size_t)gid * blocks * 292;
    float sum = 0.0f;

    for (int b = 0; b < blocks; ++b) {
        constant const uint8_t* blk = row + b * 292;
        uint32_t dbits = (uint32_t)blk[0] | ((uint32_t)blk[1] << 8)
                       | ((uint32_t)blk[2] << 16) | ((uint32_t)blk[3] << 24);
        float d = as_type<float>(dbits);
        constant const int8_t* qs = (constant const int8_t*)(blk + 4);
        for (int i = 0; i < 256 && b * 256 + i < n_cols; ++i) {
            sum += d * (float)qs[i] * x[b * 256 + i];
        }
    }

    Out[gid] = sum;
}

// Phase 4: Q4_1 {f16 d; f16 m; u8 qs[16]} 20B/32 (4-bit, nibble in [0,15])
kernel void gemv_q4_1_raw_kernel(
    constant const uint8_t* A [[buffer(0)]],
    constant const float* x [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const int& n_rows [[buffer(3)]],
    constant const int& n_cols [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n_rows) return;

    int blocks = (n_cols + 31) / 32;
    constant const uint8_t* row = A + (size_t)gid * blocks * 20;
    float sum = 0.0f;

    for (int b = 0; b < blocks; ++b) {
        constant const uint8_t* blk = row + b * 20;
        float scale = f16_to_float((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
        float minv  = f16_to_float((uint16_t)blk[2] | ((uint16_t)blk[3] << 8));
        for (int i = 0; i < 32 && b * 32 + i < n_cols; ++i) {
            int idx = (i < 16) ? i : i - 16;
            uint8_t byte = blk[4 + idx];
            int val = (i < 16) ? (byte & 0x0F) : (byte >> 4);
            sum += ((float)val * scale + minv) * x[b * 32 + i];
        }
    }

    Out[gid] = sum;
}

// Phase 4: Q5_0 {f16 d; u32 qh; u8 qs[16]} 22B/32 (5-bit, qh high bits, val-16)
kernel void gemv_q5_0_raw_kernel(
    constant const uint8_t* A [[buffer(0)]],
    constant const float* x [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const int& n_rows [[buffer(3)]],
    constant const int& n_cols [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n_rows) return;

    int blocks = (n_cols + 31) / 32;
    constant const uint8_t* row = A + (size_t)gid * blocks * 22;
    float sum = 0.0f;

    for (int b = 0; b < blocks; ++b) {
        constant const uint8_t* blk = row + b * 22;
        float scale = f16_to_float((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
        uint32_t qh = (uint32_t)blk[2] | ((uint32_t)blk[3] << 8)
                    | ((uint32_t)blk[4] << 16) | ((uint32_t)blk[5] << 24);
        for (int i = 0; i < 32 && b * 32 + i < n_cols; ++i) {
            int idx = (i < 16) ? i : i - 16;
            uint8_t xh0 = ((qh >> idx) << 4) & 0x10;
            uint8_t xh1 = ((qh >> (idx + 12)) & 0x10);
            int x0 = ((blk[6 + idx] & 0x0F) | xh0) - 16;
            int x1 = ((blk[6 + idx] >> 4) | xh1) - 16;
            int val = (i < 16) ? x0 : x1;
            sum += (float)val * scale * x[b * 32 + i];
        }
    }

    Out[gid] = sum;
}

// Phase 4: Q5_1 {f16 d; f16 m; u32 qh; u8 qs[16]} 24B/32 (5-bit, val*scale+m)
kernel void gemv_q5_1_raw_kernel(
    constant const uint8_t* A [[buffer(0)]],
    constant const float* x [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const int& n_rows [[buffer(3)]],
    constant const int& n_cols [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n_rows) return;

    int blocks = (n_cols + 31) / 32;
    constant const uint8_t* row = A + (size_t)gid * blocks * 24;
    float sum = 0.0f;

    for (int b = 0; b < blocks; ++b) {
        constant const uint8_t* blk = row + b * 24;
        float scale = f16_to_float((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
        float minv  = f16_to_float((uint16_t)blk[2] | ((uint16_t)blk[3] << 8));
        uint32_t qh = (uint32_t)blk[4] | ((uint32_t)blk[5] << 8)
                    | ((uint32_t)blk[6] << 16) | ((uint32_t)blk[7] << 24);
        for (int i = 0; i < 32 && b * 32 + i < n_cols; ++i) {
            int idx = (i < 16) ? i : i - 16;
            uint8_t xh0 = ((qh >> idx) << 4) & 0x10;
            uint8_t xh1 = ((qh >> (idx + 12)) & 0x10);
            int x0 = (blk[8 + idx] & 0x0F) | xh0;
            int x1 = (blk[8 + idx] >> 4) | xh1;
            int val = (i < 16) ? x0 : x1;
            sum += ((float)val * scale + minv) * x[b * 32 + i];
        }
    }

    Out[gid] = sum;
}

// Phase 4: Q8_1 {f16 d; f16 s; i8 qs[32]} 36B/32 (s unused, int8 * scale)
kernel void gemv_q8_1_raw_kernel(
    constant const uint8_t* A [[buffer(0)]],
    constant const float* x [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const int& n_rows [[buffer(3)]],
    constant const int& n_cols [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n_rows) return;

    int blocks = (n_cols + 31) / 32;
    constant const uint8_t* row = A + (size_t)gid * blocks * 36;
    float sum = 0.0f;

    for (int b = 0; b < blocks; ++b) {
        constant const uint8_t* blk = row + b * 36;
        float scale = f16_to_float((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
        constant const int8_t* qs = (constant const int8_t*)(blk + 4);
        for (int i = 0; i < 32 && b * 32 + i < n_cols; ++i) {
            sum += (float)qs[i] * scale * x[b * 32 + i];
        }
    }

    Out[gid] = sum;
}

// ============================================================================
// Phase 5: raw-A IQ-family GEMV — the 9 IQ types. Each block reads a single
// shared lookup-tables buffer (buffer 3): kmask/ksigns + the per-type value
// grids. The OFF_* u64/u32/byte offsets below mirror the host IQ_T_* constexprs
// in metal_backend.mm, so the .metal reference and the embedded sources agree.
// 1:1 MSL port of dequant_element (quant_block.cpp); reuses the shared
// f16_to_float above. 256-elem super-blocks (IQ4_NL uses 32-elem blocks).
// ============================================================================
#define OFF_KMASK_U8   0
#define OFF_KSIGNS_U8  8
#define OFF_IQ2XXS_U64 17
#define OFF_IQ2XS_U64  273
#define OFF_IQ2S_U64   785
#define OFF_IQ3XXS_U32 3618
#define OFF_IQ3S_U32   3874
#define OFF_IQ4NL_I8   17544
#define OFF_IQ1S_U64   2195

kernel void gemv_iq2xxs_raw_kernel(
    constant const uint8_t* A [[buffer(0)]],
    constant const float* x [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const uint8_t* grids [[buffer(3)]],
    constant const int& n_rows [[buffer(4)]],
    constant const int& n_cols [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n_rows) return;
    constant const uint64_t* g64 = (constant const uint64_t*)grids;
    int blocks = (n_cols + 255) / 256;
    constant const uint8_t* row = A + (size_t)gid * blocks * 66;
    float sum = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        constant const uint8_t* blk = row + b * 66;
        float d = f16_to_float((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
        for (int i = 0; i < 256 && b * 256 + i < n_cols; ++i) {
            int ib32 = i / 32, pos = i % 32, l = pos / 8, j = pos % 8;
            int base = 2 + 8 * ib32;
            uint32_t a1 = (uint32_t)blk[base + 4] | ((uint32_t)blk[base + 5] << 8)
                        | ((uint32_t)blk[base + 6] << 16) | ((uint32_t)blk[base + 7] << 24);
            float db = d * (0.5f + (float)(a1 >> 28)) * 0.25f;
            uint8_t gv = (uint8_t)((g64[OFF_IQ2XXS_U64 + blk[base + l]] >> (8u * (uint)j)) & 0xFFu);
            uint8_t signs = grids[OFF_KSIGNS_U8 + ((a1 >> (7 * l)) & 127)];
            float sg = (signs & grids[OFF_KMASK_U8 + j]) ? -1.0f : 1.0f;
            sum += db * (float)gv * sg * x[b * 256 + i];
        }
    }
    Out[gid] = sum;
}

kernel void gemv_iq2xs_raw_kernel(
    constant const uint8_t* A [[buffer(0)]],
    constant const float* x [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const uint8_t* grids [[buffer(3)]],
    constant const int& n_rows [[buffer(4)]],
    constant const int& n_cols [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n_rows) return;
    constant const uint64_t* g64 = (constant const uint64_t*)grids;
    int blocks = (n_cols + 255) / 256;
    constant const uint8_t* row = A + (size_t)gid * blocks * 74;
    float sum = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        constant const uint8_t* blk = row + b * 74;
        float d = f16_to_float((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
        for (int i = 0; i < 256 && b * 256 + i < n_cols; ++i) {
            int ib32 = i / 32, pos = i % 32, l = pos / 8, j = pos % 8;
            uint8_t sc = blk[66 + ib32];
            float db = d * (0.5f + (float)(l / 2 ? (sc >> 4) : (sc & 0xF))) * 0.25f;
            uint16_t u = (uint16_t)(blk[2 + 8 * ib32 + 2 * l] | (blk[2 + 8 * ib32 + 2 * l + 1] << 8));
            uint8_t gv = (uint8_t)((g64[OFF_IQ2XS_U64 + (u & 511)] >> (8u * (uint)j)) & 0xFFu);
            uint8_t signs = grids[OFF_KSIGNS_U8 + (u >> 9)];
            float sg = (signs & grids[OFF_KMASK_U8 + j]) ? -1.0f : 1.0f;
            sum += db * (float)gv * sg * x[b * 256 + i];
        }
    }
    Out[gid] = sum;
}

kernel void gemv_iq2s_raw_kernel(
    constant const uint8_t* A [[buffer(0)]],
    constant const float* x [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const uint8_t* grids [[buffer(3)]],
    constant const int& n_rows [[buffer(4)]],
    constant const int& n_cols [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n_rows) return;
    constant const uint64_t* g64 = (constant const uint64_t*)grids;
    int blocks = (n_cols + 255) / 256;
    constant const uint8_t* row = A + (size_t)gid * blocks * 82;
    float sum = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        constant const uint8_t* blk = row + b * 82;
        float d = f16_to_float((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
        for (int i = 0; i < 256 && b * 256 + i < n_cols; ++i) {
            int ib32 = i / 32, pos = i % 32, l = pos / 8, j = pos % 8;
            uint8_t sc = blk[74 + ib32];
            float dl = d * (0.5f + (float)(l / 2 ? (sc >> 4) : (sc & 0xF))) * 0.25f;
            uint8_t qsb = blk[2 + 4 * ib32 + l];
            uint8_t qhb = blk[66 + ib32];
            uint16_t grid_idx = (uint16_t)(qsb | (((uint32_t)qhb << (8 - 2 * l)) & 0x300u));
            uint8_t gv = grids[OFF_IQ2S_U64 * 8u + 8u * (uint)grid_idx + (uint)j];
            uint8_t signs = blk[34 + 4 * ib32 + l];
            float sg = (signs & grids[OFF_KMASK_U8 + j]) ? -1.0f : 1.0f;
            sum += dl * (float)gv * sg * x[b * 256 + i];
        }
    }
    Out[gid] = sum;
}

kernel void gemv_iq3xxs_raw_kernel(
    constant const uint8_t* A [[buffer(0)]],
    constant const float* x [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const uint8_t* grids [[buffer(3)]],
    constant const int& n_rows [[buffer(4)]],
    constant const int& n_cols [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n_rows) return;
    constant const uint32_t* g32 = (constant const uint32_t*)grids;
    int blocks = (n_cols + 255) / 256;
    constant const uint8_t* row = A + (size_t)gid * blocks * 98;
    float sum = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        constant const uint8_t* blk = row + b * 98;
        float d = f16_to_float((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
        for (int i = 0; i < 256 && b * 256 + i < n_cols; ++i) {
            int ib32 = i / 32, pos = i % 32, l = pos / 8, j = pos % 8;
            uint32_t aux = (uint32_t)blk[66 + 4 * ib32] | ((uint32_t)blk[67 + 4 * ib32] << 8)
                          | ((uint32_t)blk[68 + 4 * ib32] << 16) | ((uint32_t)blk[69 + 4 * ib32] << 24);
            float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
            uint8_t sel = blk[2 + 8 * ib32 + 2 * l + (j >= 4 ? 1 : 0)];
            uint8_t gv = (uint8_t)((g32[OFF_IQ3XXS_U32 + sel] >> (8u * (uint)(j & 3))) & 0xFFu);
            uint8_t signs = grids[OFF_KSIGNS_U8 + ((aux >> (7 * l)) & 127)];
            float sg = (signs & grids[OFF_KMASK_U8 + j]) ? -1.0f : 1.0f;
            sum += db * (float)gv * sg * x[b * 256 + i];
        }
    }
    Out[gid] = sum;
}

kernel void gemv_iq3s_raw_kernel(
    constant const uint8_t* A [[buffer(0)]],
    constant const float* x [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const uint8_t* grids [[buffer(3)]],
    constant const int& n_rows [[buffer(4)]],
    constant const int& n_cols [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n_rows) return;
    constant const uint32_t* g32 = (constant const uint32_t*)grids;
    int blocks = (n_cols + 255) / 256;
    constant const uint8_t* row = A + (size_t)gid * blocks * 110;
    float sum = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        constant const uint8_t* blk = row + b * 110;
        float d = f16_to_float((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
        for (int i = 0; i < 256 && b * 256 + i < n_cols; ++i) {
            int ib32 = i / 32, pos = i % 32, l = pos / 8, j = pos % 8;
            uint8_t sc = blk[106 + ib32 / 2];
            float db = d * (1.0f + 2.0f * (float)(ib32 % 2 ? (sc >> 4) : (sc & 0xF)));
            uint8_t qh = blk[66 + ib32];
            uint8_t qsb = blk[2 + 8 * ib32 + 2 * l + (j >= 4 ? 1 : 0)];
            int shift = (j >= 4) ? (7 - 2 * l) : (8 - 2 * l);
            uint16_t grid_idx = (uint16_t)(qsb | ((qh << shift) & 0x100));
            uint8_t gv = (uint8_t)((g32[OFF_IQ3S_U32 + grid_idx] >> (8u * (uint)(j & 3))) & 0xFFu);
            uint8_t signs = blk[74 + 4 * ib32 + l];
            float sg = (signs & grids[OFF_KMASK_U8 + j]) ? -1.0f : 1.0f;
            sum += db * (float)gv * sg * x[b * 256 + i];
        }
    }
    Out[gid] = sum;
}

kernel void gemv_iq1s_raw_kernel(
    constant const uint8_t* A [[buffer(0)]],
    constant const float* x [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const uint8_t* grids [[buffer(3)]],
    constant const int& n_rows [[buffer(4)]],
    constant const int& n_cols [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n_rows) return;
    constant const uint64_t* g64 = (constant const uint64_t*)grids;
    int blocks = (n_cols + 255) / 256;
    constant const uint8_t* row = A + (size_t)gid * blocks * 50;
    float sum = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        constant const uint8_t* blk = row + b * 50;
        float d = f16_to_float((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
        for (int i = 0; i < 256 && b * 256 + i < n_cols; ++i) {
            int ib = i / 32, pos = i % 32, l = pos / 8, j = pos % 8;
            uint16_t qh = (uint16_t)blk[34 + 2 * ib] | ((uint16_t)blk[35 + 2 * ib] << 8);
            float dl = d * (2.0f * (float)((qh >> 12) & 7) + 1.0f);
            float delta = (qh & 0x8000) ? -0.125f : 0.125f;
            int idx = (int)blk[2 + 4 * ib + l] | (((qh >> (3 * l)) & 7) << 8);
            int8_t gv = (int8_t)((g64[OFF_IQ1S_U64 + idx] >> (8u * (uint)j)) & 0xFFu);
            sum += dl * ((float)gv + delta) * x[b * 256 + i];
        }
    }
    Out[gid] = sum;
}

kernel void gemv_iq1m_raw_kernel(
    constant const uint8_t* A [[buffer(0)]],
    constant const float* x [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const uint8_t* grids [[buffer(3)]],
    constant const int& n_rows [[buffer(4)]],
    constant const int& n_cols [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n_rows) return;
    constant const uint64_t* g64 = (constant const uint64_t*)grids;
    int blocks = (n_cols + 255) / 256;
    constant const uint8_t* row = A + (size_t)gid * blocks * 56;
    float sum = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        constant const uint8_t* blk = row + b * 56;
        for (int i = 0; i < 256 && b * 256 + i < n_cols; ++i) {
            int ib = i / 32, pos = i % 32, l = pos / 8, j = pos % 8;
            uint16_t s0 = (uint16_t)blk[48] | ((uint16_t)blk[49] << 8);
            uint16_t s1 = (uint16_t)blk[50] | ((uint16_t)blk[51] << 8);
            uint16_t s2 = (uint16_t)blk[52] | ((uint16_t)blk[53] << 8);
            uint16_t s3 = (uint16_t)blk[54] | ((uint16_t)blk[55] << 8);
            uint16_t scale_u16 = (uint16_t)((s0 >> 12) | ((s1 >> 8) & 0xF0)
                                           | ((s2 >> 4) & 0xF00) | (s3 & 0xF000));
            float d = f16_to_float(scale_u16);
            uint16_t scv = (uint16_t)blk[48 + 2 * (ib / 2)] | ((uint16_t)blk[49 + 2 * (ib / 2)] << 8);
            uint8_t s6 = (scv >> (6 * (ib % 2) + (l >= 2 ? 3 : 0))) & 7;
            float dl = d * (2.0f * (float)s6 + 1.0f);
            uint8_t qhb = blk[32 + 2 * ib + (l >= 2 ? 1 : 0)];
            int idx = (int)blk[4 * ib + l] | (((uint16_t)qhb << ((l % 2) ? 4 : 8)) & 0x700);
            int8_t gv = (int8_t)((g64[OFF_IQ1S_U64 + idx] >> (8u * (uint)j)) & 0xFFu);
            float delta = (qhb & ((l % 2) ? 0x80 : 0x08)) ? -0.125f : 0.125f;
            sum += dl * ((float)gv + delta) * x[b * 256 + i];
        }
    }
    Out[gid] = sum;
}

kernel void gemv_iq4nl_raw_kernel(
    constant const uint8_t* A [[buffer(0)]],
    constant const float* x [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const uint8_t* grids [[buffer(3)]],
    constant const int& n_rows [[buffer(4)]],
    constant const int& n_cols [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n_rows) return;
    int blocks = (n_cols + 31) / 32;
    constant const uint8_t* row = A + (size_t)gid * blocks * 18;
    float sum = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        constant const uint8_t* blk = row + b * 18;
        float d = f16_to_float((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
        for (int i = 0; i < 32 && b * 32 + i < n_cols; ++i) {
            int j = (i < 16) ? i : i - 16;
            uint8_t q = blk[2 + j];
            int idx = (i < 16) ? (q & 0xF) : (q >> 4);
            float gv = (float)((int8_t)grids[OFF_IQ4NL_I8 + idx]);
            sum += d * gv * x[b * 32 + i];
        }
    }
    Out[gid] = sum;
}

kernel void gemv_iq4xs_raw_kernel(
    constant const uint8_t* A [[buffer(0)]],
    constant const float* x [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const uint8_t* grids [[buffer(3)]],
    constant const int& n_rows [[buffer(4)]],
    constant const int& n_cols [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n_rows) return;
    int blocks = (n_cols + 255) / 256;
    constant const uint8_t* row = A + (size_t)gid * blocks * 136;
    float sum = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        constant const uint8_t* blk = row + b * 136;
        float d = f16_to_float((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
        uint16_t scales_h = (uint16_t)blk[2] | ((uint16_t)blk[3] << 8);
        for (int i = 0; i < 256 && b * 256 + i < n_cols; ++i) {
            int ib = i / 32, pos = i % 32;
            uint8_t sl = blk[4 + ib / 2];
            int ls = ((sl >> (4 * (ib % 2))) & 0xF) | (((scales_h >> (2 * ib)) & 3) << 4);
            float dl = d * (float)(ls - 32);
            int j = pos < 16 ? pos : pos - 16;
            uint8_t q = blk[8 + 16 * ib + j];
            int idx = (pos < 16) ? (q & 0xF) : (q >> 4);
            float gv = (float)((int8_t)grids[OFF_IQ4NL_I8 + idx]);
            sum += dl * gv * x[b * 256 + i];
        }
    }
    Out[gid] = sum;
}

// ============================================================================
// Phase 3: FlashAttention-2 Metal Kernel
// ============================================================================

// Tile sizes
#define RA 64
#define RB 64
#define D_TILE 64

// One thread per query row. A row is a (batch, head) pair; each thread computes a full
// attention row: dot products over head_dim, a 3-pass softmax (max, sum, weighted V),
// and the causal mask on logical positions. Indexing mirrors the CPU reference
// (cpu_backend.h) so the GPU output equals the CPU output.
kernel void flash_attention_v2(
    constant const float* Q [[buffer(0)]],
    constant const float* K [[buffer(1)]],
    constant const float* V [[buffer(2)]],
    device float* Out [[buffer(3)]],
    constant const int& M [[buffer(4)]],
    constant const int& N [[buffer(5)]],
    constant const int& K_dim [[buffer(6)]],
    constant const float& scale [[buffer(7)]],
    constant const bool& is_causal [[buffer(8)]],
    constant const int& n_heads [[buffer(9)]],
    constant const int& n_kv_heads [[buffer(10)]],
    constant const int& batch_size [[buffer(11)]],
    constant const bool& has_positions [[buffer(12)]],
    constant const int32_t* positions [[buffer(13)]],
    uint gid [[thread_position_in_grid]]
) {
    int64_t row_stride = (int64_t)n_heads * M;
    int64_t total_rows = (int64_t)batch_size * row_stride;
    if ((int64_t)gid >= total_rows) return;

    int b = (int)(gid / row_stride);
    int rem = (int)(gid % row_stride);
    int h = rem / M;
    int i = rem % M;
    int kv_head = h * n_kv_heads / n_heads;

    constant const float* q_row = Q + (int64_t)(b * n_heads + h) * M * K_dim;
    constant const float* k_row = K + (int64_t)(b * n_kv_heads + kv_head) * N * K_dim;
    constant const float* v_row = V + (int64_t)(b * n_kv_heads + kv_head) * N * K_dim;
    float* out_row = Out + (int64_t)(b * n_heads + h) * M * K_dim;

    int32_t q_pos = has_positions ? positions[i] : i;

    // Local accumulator; the output row is written with '=' below, so this
    // kernel does not depend on the output buffer being zeroed beforehand.
    float acc[128];
    for (int d = 0; d < head_dim; ++d) acc[d] = 0.0f;

    float max_val = -1e30f;
    for (int j = 0; j < N; ++j) {
        float score = 0.0f;
        for (int d = 0; d < K_dim; ++d) {
            score += q_row[i * K_dim + d] * k_row[j * K_dim + d];
        }
        score *= scale;
        if (is_causal) {
            int32_t k_pos = has_positions ? positions[j] : j;
            if (k_pos > q_pos) continue;
        }
        if (score > max_val) max_val = score;
    }

    float sum = 0.0f;
    for (int j = 0; j < N; ++j) {
        float score = 0.0f;
        for (int d = 0; d < K_dim; ++d) {
            score += q_row[i * K_dim + d] * k_row[j * K_dim + d];
        }
        score *= scale;
        if (is_causal) {
            int32_t k_pos = has_positions ? positions[j] : j;
            if (k_pos > q_pos) continue;
        }
        sum += exp(score - max_val);
    }

    for (int j = 0; j < N; ++j) {
        float score = 0.0f;
        for (int d = 0; d < K_dim; ++d) {
            score += q_row[i * K_dim + d] * k_row[j * K_dim + d];
        }
        score *= scale;
        if (is_causal) {
            int32_t k_pos = has_positions ? positions[j] : j;
            if (k_pos > q_pos) continue;
        }
        float p = exp(score - max_val) / sum;
        for (int d = 0; d < K_dim; ++d) {
            acc[d] += p * v_row[j * K_dim + d];
        }
    }
    for (int d = 0; d < head_dim; ++d) {
        out_row[i * K_dim + d] = acc[d];
    }
}

// ============================================================================
// Phase 4: PagedAttention V1 Metal Kernel
// ============================================================================

kernel void paged_attention_v1(
    constant const float* Q [[buffer(0)]],
    constant const float* K_cache [[buffer(1)]],
    constant const float* V_cache [[buffer(2)]],
    device float* Out [[buffer(3)]],
    constant const int32_t* block_tables [[buffer(4)]],
    constant const int32_t* context_lens [[buffer(5)]],
    constant const int& seq_q [[buffer(6)]],
    constant const int& n_heads [[buffer(7)]],
    constant const int& n_kv_heads [[buffer(8)]],
    constant const int& head_dim [[buffer(9)]],
    constant const int& block_size [[buffer(10)]],
    constant const int& max_blocks_per_seq [[buffer(11)]],
    constant const float& scale [[buffer(12)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 tpb [[threads_per_threadgroup]]
) {
    int total_tokens = gid.x;
    int head_idx = gid.y;
    int dim_idx = tid.x;

    if (total_tokens >= seq_q || head_idx >= n_heads || dim_idx >= head_dim) return;

    // Decode batch index and sequence position
    int batch_idx = total_tokens / seq_q;
    int seq_pos = total_tokens % seq_q;

    // Get context length for this batch
    int context_len = context_lens[batch_idx];
    if (seq_pos >= context_len) return;

    // GQA/MQA: broadcast KV head to query head
    int kv_head_idx = head_idx * (n_kv_heads / n_heads);

    // Load Q token
    thread float q_val[128];
    for (int d = 0; d < head_dim; d += tpb.x) {
        int d_idx = d + tid.x;
        if (d_idx < head_dim) {
            q_val[d_idx] = Q[total_tokens * n_heads * head_dim + head_idx * head_dim + d_idx];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Online softmax state
    float m_i = -3.4028235e+38f;  // -INFINITY
    float l_i = 0.0f;
    thread float acc[128];
    for (int d = 0; d < head_dim; ++d) acc[d] = 0.0f;

    // Iterate over KV cache blocks
    int num_blocks = (context_len + block_size - 1) / block_size;
    for (int b = 0; b < num_blocks && b < max_blocks_per_seq; ++b) {
        int block_idx = block_tables[batch_idx * max_blocks_per_seq + b];
        if (block_idx < 0) break;

        // Iterate over tokens in this block
        int block_start = b * block_size;
        int block_end = min(block_start + block_size, context_len);

        for (int t = block_start; t < block_end; ++t) {
            int token_idx_in_block = t - block_start;

            // Fetch K token from non-contiguous cache
            thread float k_val[128];
            for (int d = 0; d < head_dim; d += tpb.x) {
                int d_idx = d + tid.x;
                if (d_idx < head_dim) {
                    k_val[d_idx] = K_cache[block_idx * n_kv_heads * head_dim * block_size +
                                          kv_head_idx * head_dim * block_size +
                                          d_idx * block_size + token_idx_in_block];
                }
            }

            // Compute attention score
            float score = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                score += q_val[d] * k_val[d];
            }
            score *= scale;

            // Causal masking
            if (t > seq_pos) continue;

            // Online softmax update
            float exp_score = exp(score);
            float m_new = max(m_i, score);
            float exp_diff = exp(m_i - m_new);

            l_i = l_i * exp_diff + exp_score;
            m_i = m_new;

            // Fetch V token and accumulate
            for (int d = 0; d < head_dim; d += tpb.x) {
                int d_idx = d + tid.x;
                if (d_idx < head_dim) {
                    float v_val = V_cache[block_idx * n_kv_heads * block_size * head_dim +
                                         kv_head_idx * block_size * head_dim +
                                         token_idx_in_block * head_dim + d_idx];
                    acc[d_idx] = acc[d_idx] * exp_diff + exp_score * v_val;
                }
            }
        }
    }

    // Normalize and write output
    float norm = 1.0f / l_i;
    for (int d = 0; d < head_dim; d += tpb.x) {
        int d_idx = d + tid.x;
        if (d_idx < head_dim) {
            Out[total_tokens * n_heads * head_dim + head_idx * head_dim + d_idx] = acc[d_idx] * norm;
        }
    }
}

// ============================================================================
// Phase 5: Quantized KV Cache Kernels
// ============================================================================

/**
 * @brief FP8 E5M2 to float conversion function.
 *
 * FP8 E5M2 layout: 1 sign bit, 5 exponent bits, 2 mantissa bits.
 */
float fp8_e5m2_to_float(uchar val) {
    uint bits = uint(val);
    uint float_bits;

    uint sign = (bits >> 7) & 0x1;
    uint exp = (bits >> 2) & 0x1F;
    uint mant = bits & 0x3;

    if (exp == 0) {
        if (mant == 0) {
            float_bits = sign << 31;
        } else {
            float_bits = (sign << 31) | ((0x7F - 15) << 23) | (mant << 21);
        }
    } else if (exp == 31) {
        if (mant == 0) {
            float_bits = (sign << 31) | (0xFF << 23);
        } else {
            float_bits = (sign << 31) | (0xFF << 23) | (mant << 21);
        }
    } else {
        float_bits = (sign << 31) | ((exp + (127 - 15)) << 23) | (mant << 21);
    }

    return as_type<float>(float_bits);
}

/**
 * @brief PagedAttention V1 with FP8 E5M2 quantized KV cache.
 */
kernel void paged_attention_fp8(
    constant const float* Q [[buffer(0)]],
    constant const uchar* K_cache [[buffer(1)]],
    constant const uchar* V_cache [[buffer(2)]],
    device float* Out [[buffer(3)]],
    constant const int32_t* block_tables [[buffer(4)]],
    constant const int32_t* context_lens [[buffer(5)]],
    constant const int& seq_q [[buffer(6)]],
    constant const int& n_heads [[buffer(7)]],
    constant const int& n_kv_heads [[buffer(8)]],
    constant const int& head_dim [[buffer(9)]],
    constant const int& block_size [[buffer(10)]],
    constant const int& max_blocks_per_seq [[buffer(11)]],
    constant const float& scale [[buffer(12)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 tpb [[threads_per_threadgroup]]
) {
    int total_tokens = gid.x;
    int head_idx = gid.y;
    int dim_idx = tid.x;

    if (total_tokens >= seq_q || head_idx >= n_heads || dim_idx >= head_dim) return;

    int batch_idx = total_tokens / seq_q;
    int seq_pos = total_tokens % seq_q;

    int context_len = context_lens[batch_idx];
    if (seq_pos >= context_len) return;

    int kv_head_idx = head_idx * (n_kv_heads / n_heads);

    thread float q_val[128];
    for (int d = 0; d < head_dim; d += tpb.x) {
        int d_idx = d + tid.x;
        if (d_idx < head_dim) {
            q_val[d_idx] = Q[total_tokens * n_heads * head_dim + head_idx * head_dim + d_idx];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_i = -3.4028235e+38f;
    float l_i = 0.0f;
    thread float acc[128];
    for (int d = 0; d < head_dim; ++d) acc[d] = 0.0f;

    int num_blocks = (context_len + block_size - 1) / block_size;
    for (int b = 0; b < num_blocks && b < max_blocks_per_seq; ++b) {
        int block_idx = block_tables[batch_idx * max_blocks_per_seq + b];
        if (block_idx < 0) break;

        int block_start = b * block_size;
        int block_end = min(block_start + block_size, context_len);

        for (int t = block_start; t < block_end; ++t) {
            int token_idx_in_block = t - block_start;

            // Unpack FP8 K token
            thread float k_val[128];
            for (int d = 0; d < head_dim; d += tpb.x) {
                int d_idx = d + tid.x;
                if (d_idx < head_dim) {
                    uchar k_fp8 = K_cache[block_idx * n_kv_heads * head_dim * block_size +
                                         kv_head_idx * head_dim * block_size +
                                         d_idx * block_size + token_idx_in_block];
                    k_val[d_idx] = fp8_e5m2_to_float(k_fp8);
                }
            }

            float score = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                score += q_val[d] * k_val[d];
            }
            score *= scale;

            if (t > seq_pos) continue;

            float exp_score = exp(score);
            float m_new = max(m_i, score);
            float exp_diff = exp(m_i - m_new);

            l_i = l_i * exp_diff + exp_score;
            m_i = m_new;

            // Unpack FP8 V token and accumulate
            for (int d = 0; d < head_dim; d += tpb.x) {
                int d_idx = d + tid.x;
                if (d_idx < head_dim) {
                    uchar v_fp8 = V_cache[block_idx * n_kv_heads * block_size * head_dim +
                                         kv_head_idx * block_size * head_dim +
                                         token_idx_in_block * head_dim + d_idx];
                    float v_val = fp8_e5m2_to_float(v_fp8);
                    acc[d_idx] = acc[d_idx] * exp_diff + exp_score * v_val;
                }
            }
        }
    }

    float norm = 1.0f / l_i;
    for (int d = 0; d < head_dim; d += tpb.x) {
        int d_idx = d + tid.x;
        if (d_idx < head_dim) {
            Out[total_tokens * n_heads * head_dim + head_idx * head_dim + d_idx] = acc[d_idx] * norm;
        }
    }
}

/**
 * @brief PagedAttention V1 with INT8 quantized KV cache.
 */
kernel void paged_attention_int8(
    constant const float* Q [[buffer(0)]],
    constant const char* K_cache [[buffer(1)]],
    constant const char* V_cache [[buffer(2)]],
    constant const float* K_Scales [[buffer(3)]],
    constant const float* V_Scales [[buffer(4)]],
    device float* Out [[buffer(5)]],
    constant const int32_t* block_tables [[buffer(6)]],
    constant const int32_t* context_lens [[buffer(7)]],
    constant const int& seq_q [[buffer(8)]],
    constant const int& n_heads [[buffer(9)]],
    constant const int& n_kv_heads [[buffer(10)]],
    constant const int& head_dim [[buffer(11)]],
    constant const int& block_size [[buffer(12)]],
    constant const int& max_blocks_per_seq [[buffer(13)]],
    constant const float& scale [[buffer(14)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 tpb [[threads_per_threadgroup]]
) {
    int total_tokens = gid.x;
    int head_idx = gid.y;
    int dim_idx = tid.x;

    if (total_tokens >= seq_q || head_idx >= n_heads || dim_idx >= head_dim) return;

    int batch_idx = total_tokens / seq_q;
    int seq_pos = total_tokens % seq_q;

    int context_len = context_lens[batch_idx];
    if (seq_pos >= context_len) return;

    int kv_head_idx = head_idx * (n_kv_heads / n_heads);

    thread float q_val[128];
    for (int d = 0; d < head_dim; d += tpb.x) {
        int d_idx = d + tid.x;
        if (d_idx < head_dim) {
            q_val[d_idx] = Q[total_tokens * n_heads * head_dim + head_idx * head_dim + d_idx];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_i = -3.4028235e+38f;
    float l_i = 0.0f;
    thread float acc[128];
    for (int d = 0; d < head_dim; ++d) acc[d] = 0.0f;

    int num_blocks = (context_len + block_size - 1) / block_size;
    for (int b = 0; b < num_blocks && b < max_blocks_per_seq; ++b) {
        int block_idx = block_tables[batch_idx * max_blocks_per_seq + b];
        if (block_idx < 0) break;

        float k_scale = K_Scales[block_idx * n_kv_heads + kv_head_idx];
        float v_scale = V_Scales[block_idx * n_kv_heads + kv_head_idx];

        int block_start = b * block_size;
        int block_end = min(block_start + block_size, context_len);

        for (int t = block_start; t < block_end; ++t) {
            int token_idx_in_block = t - block_start;

            // Unpack INT8 K token with scale
            thread float k_val[128];
            for (int d = 0; d < head_dim; d += tpb.x) {
                int d_idx = d + tid.x;
                if (d_idx < head_dim) {
                    char k_int8 = K_cache[block_idx * n_kv_heads * head_dim * block_size +
                                         kv_head_idx * head_dim * block_size +
                                         d_idx * block_size + token_idx_in_block];
                    k_val[d_idx] = float(k_int8) * k_scale;
                }
            }

            float score = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                score += q_val[d] * k_val[d];
            }
            score *= scale;

            if (t > seq_pos) continue;

            float exp_score = exp(score);
            float m_new = max(m_i, score);
            float exp_diff = exp(m_i - m_new);

            l_i = l_i * exp_diff + exp_score;
            m_i = m_new;

            // Unpack INT8 V token with scale and accumulate
            for (int d = 0; d < head_dim; d += tpb.x) {
                int d_idx = d + tid.x;
                if (d_idx < head_dim) {
                    char v_int8 = V_cache[block_idx * n_kv_heads * block_size * head_dim +
                                         kv_head_idx * block_size * head_dim +
                                         token_idx_in_block * head_dim + d_idx];
                    float v_val = float(v_int8) * v_scale;
                    acc[d_idx] = acc[d_idx] * exp_diff + exp_score * v_val;
                }
            }
        }
    }

    float norm = 1.0f / l_i;
    for (int d = 0; d < head_dim; d += tpb.x) {
        int d_idx = d + tid.x;
        if (d_idx < head_dim) {
            Out[total_tokens * n_heads * head_dim + head_idx * head_dim + d_idx] = acc[d_idx] * norm;
        }
    }
}

// ============================================================================
// Phase 6: Fused Kernels
// ============================================================================

/**
 * @brief Fused RMSNorm + GEMV kernel for Metal.
 *
 * Performs RMSNorm scaling and matrix-vector multiplication in a single
 * kernel pass without staging intermediate normalized outputs to memory.
 */
kernel void fused_rms_norm_gemv(
    constant const float* x [[buffer(0)]],
    constant const float* W [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const int& hidden_dim [[buffer(3)]],
    constant const int& out_dim [[buffer(4)]],
    constant const float& eps [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= out_dim) return;

    constant const float* w_row = W + gid * hidden_dim;

    // Compute RMSNorm scaling factor using threadgroup reduction
    threadgroup float sum_sq;
    sum_sq = 0.0f;

    for (int d = 0; d < hidden_dim; d += tpb.x) {
        int d_idx = d + tid.x;
        if (d_idx < hidden_dim) {
            float val = x[d_idx];
            sum_sq += val * val;
        }
    }

    // SIMDgroup reduction
    sum_sq = simd_sum(sum_sq);

    float rms = rsqrt(sum_sq / float(hidden_dim) + eps);

    // Compute dot product with scaled input
    threadgroup float dot;
    dot = 0.0f;

    for (int d = 0; d < hidden_dim; d += tpb.x) {
        int d_idx = d + tid.x;
        if (d_idx < hidden_dim) {
            dot += (x[d_idx] * rms) * w_row[d_idx];
        }
    }

    // SIMDgroup reduction
    dot = simd_sum(dot);

    if (tid.x == 0) {
        Out[gid] = dot;
    }
}

/**
 * @brief Fused Add + SwiGLU kernel for Metal.
 *
 * Computes: out = (x + bias) * sigmoid(x + bias) * gate
 * in a single kernel pass.
 */
kernel void fused_add_swiglu(
    constant const float* x [[buffer(0)]],
    constant const float* bias [[buffer(1)]],
    constant const float* gate [[buffer(2)]],
    device float* Out [[buffer(3)]],
    constant const int& hidden_dim [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= hidden_dim) return;

    float x_val = x[gid];
    if (bias) {
        x_val += bias[gid];
    }

    // sigmoid(x) = 1 / (1 + exp(-x))
    float sigmoid = 1.0 / (1.0 + exp(-x_val));

    Out[gid] = x_val * sigmoid * gate[gid];
}

// ============================================================================
// rms_norm_with_weights_metal — RMS Normalization with Learned Weights
// ============================================================================
kernel void rms_norm_with_weights_kernel(
    constant const float* x [[buffer(0)]],
    constant const float* weights [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant const int& n_tokens [[buffer(3)]],
    constant const int& hidden_dim [[buffer(4)]],
    constant const float& eps [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n_tokens) return;

    // Compute sum of squares for this token
    float sum_sq = 0.0f;
    for (int i = gid * hidden_dim; i < (gid + 1) * hidden_dim; ++i) {
        float val = x[i];
        sum_sq += val * val;
    }

    // Threadgroup reduction for sum_sq
    threadgroup float shared_sum_sq [[threadgroup_memory]];
    shared_sum_sq = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Reduce within threadgroup
    for (int offset = 32; offset > 0; offset /= 2) {
        if (threadPositionInThreadgroup.x < offset) {
            shared_sum_sq += threadgroup_shuffle_down(shared_sum_sq, offset);
        }
    }

    // Broadcast result to all threads
    if (threadPositionInThreadgroup.x == 0) {
        sum_sq = shared_sum_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Compute RMS and apply weights
    float rms = rsqrt(sum_sq / float(hidden_dim) + eps);
    for (int i = gid * hidden_dim; i < (gid + 1) * hidden_dim; ++i) {
        y[i] = x[i] * rms * weights[i % hidden_dim];
    }
}
