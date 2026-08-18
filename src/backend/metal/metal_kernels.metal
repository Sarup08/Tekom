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

    return as_float(float_bits);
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
// Phase 3: FlashAttention-2 Metal Kernel
// ============================================================================

// Tile sizes
#define RA 64
#define RB 64
#define D_TILE 64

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
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 tpb [[threads_per_threadgroup]]
) {
    int row_idx = gid.y * tpb.y + tid.y;
    int col_idx = gid.x * tpb.x + tid.x;

    if (row_idx >= M || col_idx >= K_dim) return;

    // Threadgroup memory for Q, K, V tiles
    threadgroup float smem_Q[RA][D_TILE];
    threadgroup float smem_K[RB][D_TILE];
    threadgroup float smem_V[RB][D_TILE];

    // Online softmax state
    float m_i = -3.4028235e+38f;  // -INFINITY
    float l_i = 0.0f;
    float acc = 0.0f;

    // Load Q tile into threadgroup memory
    for (int k = 0; k < K_dim; k += tpb.x) {
        int k_idx = k + tid.x;
        if (row_idx < M && k_idx < K_dim) {
            smem_Q[tid.y][k_idx] = Q[row_idx * K_dim + k_idx];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Iterate over K, V tiles
    for (int t = 0; t < (N + RB - 1) / RB; ++t) {
        int n_start = t * RB;
        int n_end = min(n_start + RB, N);
        int tile_size = n_end - n_start;

        // Load K tile
        for (int k = 0; k < K_dim; k += tpb.x) {
            int k_idx = k + tid.x;
            int n_idx = n_start + tid.y;
            if (n_idx < N && k_idx < K_dim) {
                smem_K[tid.y][k_idx] = K[n_idx * K_dim + k_idx];
            }
        }

        // Load V tile
        for (int k = 0; k < K_dim; k += tpb.x) {
            int k_idx = k + tid.x;
            int n_idx = n_start + tid.y;
            if (n_idx < N && k_idx < K_dim) {
                smem_V[tid.y][k_idx] = V[n_idx * K_dim + k_idx];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Compute attention scores
        for (int j = 0; j < tile_size; ++j) {
            int n_idx = n_start + j;

            // Causal mask
            if (is_causal && n_idx > row_idx) {
                continue;
            }

            // Dot product
            float score = 0.0f;
            for (int k = 0; k < K_dim; k += tpb.x) {
                int k_idx = k + tid.x;
                if (k_idx < K_dim) {
                    score += smem_Q[tid.y][k_idx] * smem_K[j][k_idx];
                }
            }
            score *= scale;

            // Online softmax
            float m_ij = -3.4028235e+38f;
            for (int k = 0; k < K_dim; k += tpb.x) {
                int k_idx = k + tid.x;
                if (k_idx < K_dim) {
                    m_ij = max(m_ij, score);
                }
            }
            m_ij = simd_max(m_ij);

            float exp_diff = exp(m_i - m_ij);
            l_i = l_i * exp_diff + exp(score - m_ij);
            acc = acc * exp_diff + exp(score - m_ij) * smem_V[j][tid.x];

            m_i = max(m_i, m_ij);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Normalize and write output
    if (row_idx < M && col_idx < K_dim) {
        float norm = 1.0f / l_i;
        Out[row_idx * K_dim + col_idx] = acc * norm;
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

    return as_float(float_bits);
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
