#import <Metal/Metal.h>

#include "tekom/backend/metal/metal_backend.h"
#include "tekom/backend/backend.h"
#include "tekom/core/quant_block.h"
#include "tekom/core/quant_tables.h"

#include <iostream>
#include <map>
#include <mutex>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <string>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace tekom {

// ============================================================================
// Embedded Shader Source Strings
// ============================================================================
// These are the MSL shader sources compiled at runtime using
// [device newLibraryWithSource:options:error:]

static const char* FLASH_ATTN_V2_SHADER_SOURCE = R"METAL(
#include <metal_stdlib>
using namespace metal;

// One thread per query row. A row is a (batch, head) pair; each thread computes a full
// attention row: dot products over head_dim, a 3-pass softmax (max, sum, weighted V),
// and the causal mask on logical positions. Indexing mirrors the CPU reference
// (cpu_backend.h) token-major layout: Q/Out are [batch, M, n_heads, K_dim] and
// K/V are [batch, N, n_kv_heads, K_dim] (the layout embd_to_attention produces),
// so the GPU output equals the CPU output.
kernel void flash_attention_v2(
    device const float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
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
    constant const int& window [[buffer(14)]],
    constant const bool& has_sinks [[buffer(15)]],
    device const float* sinks [[buffer(16)]],
    uint gid [[thread_position_in_grid]]
) {
    int total = batch_size * n_heads * M;
    if (gid >= (uint)total) return;
    int i = gid % M;
    int h = (gid / M) % n_heads;
    int b = gid / (M * n_heads);
    int kvh = h * n_kv_heads / n_heads;
    // Token-major: the token index is the outer row, head the inner.
    int64_t q_off = ((int64_t)b * M + i) * (int64_t)n_heads * K_dim + (int64_t)h * K_dim;
    device const float* q_row = Q + q_off;
    float* out_row = Out + q_off;
    // K/V row base for the current (batch, kv_head); the per-token offset is
    // added in each pass below.
    int64_t kv_head_off = ((int64_t)b * N) * (int64_t)n_kv_heads * K_dim + (int64_t)kvh * K_dim;
    // Query i is the (N - M + i)-th entry of `positions` (positions spans the
    // full kv range; i indexes the current batch only).
    int q_pos = has_positions ? positions[N - M + i] : i;

    for (int d = 0; d < K_dim; ++d) out_row[d] = 0.0f;
    // Sinks: seed the running max with the head's sink logit (a virtual
    // always-attended token with no V). window: each query only attends to the
    // last `window` key positions (k_pos in [q_pos-window+1, q_pos]).
    float max_val = has_sinks ? sinks[h] : -1e30f;
    for (int j = 0; j < N; ++j) {
        float score = 0.0f;
        device const float* k_row = K + kv_head_off + (int64_t)j * n_kv_heads * K_dim;
        for (int d = 0; d < K_dim; ++d) score += q_row[d] * k_row[d];
        score *= scale;
        int k_pos = has_positions ? positions[j] : j;
        if ((is_causal && k_pos > q_pos) || (window > 0 && k_pos < q_pos - window + 1)) continue;
        max_val = (score > max_val) ? score : max_val;
    }
    float sum = has_sinks ? exp(sinks[h] - max_val) : 0.0f;
    for (int j = 0; j < N; ++j) {
        float score = 0.0f;
        device const float* k_row = K + kv_head_off + (int64_t)j * n_kv_heads * K_dim;
        for (int d = 0; d < K_dim; ++d) score += q_row[d] * k_row[d];
        score *= scale;
        int k_pos = has_positions ? positions[j] : j;
        if ((is_causal && k_pos > q_pos) || (window > 0 && k_pos < q_pos - window + 1)) continue;
        sum += exp(score - max_val);
    }
    for (int j = 0; j < N; ++j) {
        float score = 0.0f;
        device const float* k_row = K + kv_head_off + (int64_t)j * n_kv_heads * K_dim;
        for (int d = 0; d < K_dim; ++d) score += q_row[d] * k_row[d];
        score *= scale;
        int k_pos = has_positions ? positions[j] : j;
        if ((is_causal && k_pos > q_pos) || (window > 0 && k_pos < q_pos - window + 1)) continue;
        float w = exp(score - max_val) / sum;
        device const float* v_row = V + kv_head_off + (int64_t)j * n_kv_heads * K_dim;
        for (int d = 0; d < K_dim; ++d) out_row[d] += w * v_row[d];
    }
}
)METAL";

// ============================================================================
// D3: quantized-KV flash attention. Same kernel as flash_attention_v2, but
// K/V stay in KV cache-type storage (raw rows) and are dequantized on the fly
// — no FP32 K/V build. Bit-exact with flash_attention_v2 on dequantized K/V:
// kv_dequant returns exactly what CPU dequant_element produces (the block
// formulas are 1:1 copies of the D1 dequant_transpose_* kernels, which are
// bit-verified against dequant_element; f16/bf16/f32 match quant_block.h's
// f16_to_float/bf16_to_float), and the pass/op order is unchanged.
//
// Buffers: Q (float) [[0]], K (raw bytes) [[1]], V (raw bytes) [[2]],
// Out (float) [[3]], M [[4]], N [[5]], K_dim [[6]], scale [[7]], is_causal [[8]],
// n_heads [[9]], n_kv_heads [[10]], batch_size [[11]], has_positions [[12]],
// positions [[13]], kv_code [[14]] (0=f32 1=f16 2=bf16 3=q8_0 4=q4_0 5=q5_0
// 6=q4_1 7=q5_1), row_stride (bytes per K/V token) [[15]], kv_row_bytes
// (bytes per KV-head row) [[16]], qk [[17]], block_bytes [[18]].
// ponytail: kv_dequant re-reads the block scale per element (3 passes);
// hoist per block if a profiler shows a KV-dequant throughput regression.
// (dequant_prolog is defined below with the D1 dequant kernels.)
static std::string dequant_prolog();

static const std::string FLASH_ATTN_Q_SHADER_SOURCE = dequant_prolog() + R"METAL(
static inline float kv_dequant(device const uint8_t* row, int idx, int kv_code,
                               int qk, int block_bytes) {
    device const uint8_t* blk = (qk == 1) ? (row + (size_t)idx * block_bytes)
                                          : (row + (size_t)(idx / 32) * block_bytes);
    int e = (qk == 1) ? 0 : (idx % 32);
    if (kv_code == 0) {
        return *(device const float*)blk;  // F32: identity
    }
    if (kv_code == 1) {                    // F16
        return f16_to_float((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
    }
    if (kv_code == 2) {                    // BF16: high half of the float word
        union { uint32_t u; float f; } t;  // MSL has no bit-cast intrinsic
        t.u = (uint32_t)((uint16_t)blk[0] | ((uint16_t)blk[1] << 8)) << 16;
        return t.f;
    }
    if (kv_code == 3) {                    // Q8_0 {f16 d; i8 qs[32]} 34B/32
        float scale = f16_to_float((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
        return (float)((int8_t)blk[2 + e]) * scale;
    }
    if (kv_code == 4) {                    // Q4_0 {f16 d; u8 qs[16]} 18B/32
        float scale = f16_to_float((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
        int val = (e < 16) ? (blk[2 + e] & 0x0F) : (blk[2 + (e - 16)] >> 4);
        return (float)(val - 8) * scale;
    }
    if (kv_code == 5) {                    // Q5_0 {f16 d; u32 qh; u8 qs[16]} 22B/32
        float scale = f16_to_float((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
        uint32_t qh = (uint32_t)blk[2] | ((uint32_t)blk[3] << 8)
                    | ((uint32_t)blk[4] << 16) | ((uint32_t)blk[5] << 24);
        // i16 = e mod 16 for every read (mirrors dequant_transpose_q5_0_kernel;
        // raw e would OOB past the 16-byte qs and mis-shift qh for e >= 16).
        int i16 = (e < 16) ? e : e - 16;
        uint8_t xh0 = ((qh >> i16) << 4) & 0x10;
        uint8_t xh1 = ((qh >> (i16 + 12)) & 0x10);
        int val = (e < 16) ? ((blk[6 + i16] & 0x0F) | xh0) - 16
                           : ((blk[6 + i16] >> 4) | xh1) - 16;
        return (float)val * scale;
    }
    if (kv_code == 6) {                    // Q4_1 {f16 d; f16 m; u8 qs[16]} 20B/32
        float scale = f16_to_float((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
        float minv  = f16_to_float((uint16_t)blk[2] | ((uint16_t)blk[3] << 8));
        int val = (e < 16) ? (blk[4 + e] & 0x0F) : (blk[4 + (e - 16)] >> 4);
        return (float)val * scale + minv;
    }
    // Q5_1 {f16 d; f16 m; u32 qh; u8 qs[16]} 24B/32 (i16 = e mod 16, see Q5_0)
    float scale = f16_to_float((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
    float minv  = f16_to_float((uint16_t)blk[2] | ((uint16_t)blk[3] << 8));
    uint32_t qh = (uint32_t)blk[4] | ((uint32_t)blk[5] << 8)
                | ((uint32_t)blk[6] << 16) | ((uint32_t)blk[7] << 24);
    int i16 = (e < 16) ? e : e - 16;
    uint8_t xh0 = ((qh >> i16) << 4) & 0x10;
    uint8_t xh1 = ((qh >> (i16 + 12)) & 0x10);
    int val = (e < 16) ? ((blk[8 + i16] & 0x0F) | xh0) : ((blk[8 + i16] >> 4) | xh1);
    return (float)val * scale + minv;
}

kernel void flash_attention_quant(
    device const float* Q [[buffer(0)]],
    device const uint8_t* K [[buffer(1)]],
    device const uint8_t* V [[buffer(2)]],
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
    constant const int& kv_code [[buffer(14)]],
    constant const int& row_stride [[buffer(15)]],
    constant const int& kv_row_bytes [[buffer(16)]],
    constant const int& qk [[buffer(17)]],
    constant const int& block_bytes [[buffer(18)]],
    uint gid [[thread_position_in_grid]]
) {
    int total = batch_size * n_heads * M;
    if (gid >= (uint)total) return;
    int i = gid % M;
    int h = (gid / M) % n_heads;
    int b = gid / (M * n_heads);
    int kvh = h * n_kv_heads / n_heads;
    int64_t q_off = ((int64_t)b * M + i) * (int64_t)n_heads * K_dim + (int64_t)h * K_dim;
    device const float* q_row = Q + q_off;
    float* out_row = Out + q_off;
    // K/V row base for the current (batch, kv_head), in bytes.
    int64_t kv_head_off = ((int64_t)b * N) * (int64_t)row_stride + (int64_t)kvh * kv_row_bytes;
    // Query i is the (N - M + i)-th entry of `positions` (same as v2).
    int q_pos = has_positions ? positions[N - M + i] : i;

    for (int d = 0; d < K_dim; ++d) out_row[d] = 0.0f;
    float max_val = -1e30f;
    for (int j = 0; j < N; ++j) {
        float score = 0.0f;
        device const uint8_t* k_row = K + kv_head_off + (int64_t)j * row_stride;
        for (int d = 0; d < K_dim; ++d) {
            score += q_row[d] * kv_dequant(k_row, d, kv_code, qk, block_bytes);
        }
        score *= scale;
        int k_pos = has_positions ? positions[j] : j;
        if (is_causal && k_pos > q_pos) continue;
        max_val = (score > max_val) ? score : max_val;
    }
    float sum = 0.0f;
    for (int j = 0; j < N; ++j) {
        float score = 0.0f;
        device const uint8_t* k_row = K + kv_head_off + (int64_t)j * row_stride;
        for (int d = 0; d < K_dim; ++d) {
            score += q_row[d] * kv_dequant(k_row, d, kv_code, qk, block_bytes);
        }
        score *= scale;
        int k_pos = has_positions ? positions[j] : j;
        if (is_causal && k_pos > q_pos) continue;
        sum += exp(score - max_val);
    }
    for (int j = 0; j < N; ++j) {
        float score = 0.0f;
        device const uint8_t* k_row = K + kv_head_off + (int64_t)j * row_stride;
        for (int d = 0; d < K_dim; ++d) {
            score += q_row[d] * kv_dequant(k_row, d, kv_code, qk, block_bytes);
        }
        score *= scale;
        int k_pos = has_positions ? positions[j] : j;
        if (is_causal && k_pos > q_pos) continue;
        float w = exp(score - max_val) / sum;
        device const uint8_t* v_row = V + kv_head_off + (int64_t)j * row_stride;
        for (int d = 0; d < K_dim; ++d) {
            out_row[d] += w * kv_dequant(v_row, d, kv_code, qk, block_bytes);
        }
    }
}
)METAL";

static const char* FUSED_RMS_NORM_GEMV_SHADER_SOURCE = R"METAL(
// DEBUG: v2 - using direct indexing
#include <metal_stdlib>
using namespace metal;

kernel void fused_rms_norm_gemv(
    device const float* x [[buffer(0)]],
    device const float* W [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const int& hidden_dim [[buffer(3)]],
    constant const int& out_dim [[buffer(4)]],
    constant const float& eps [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= out_dim) return;

    // Compute RMSNorm scaling factor
    float sum_sq = 0.0f;
    for (int d = 0; d < hidden_dim; d++) {
        float val = x[d];
        sum_sq += val * val;
    }

    float rms = rsqrt(sum_sq / float(hidden_dim) + eps);

    // Compute dot product with scaled input
    float dot = 0.0f;
    int w_offset = gid * hidden_dim;
    for (int d = 0; d < hidden_dim; d++) {
        dot += (x[d] * rms) * W[w_offset + d];
    }

    Out[gid] = dot;
}
)METAL";

static const char* FUSED_ADD_SWIGLU_SHADER_SOURCE = R"METAL(
#include <metal_stdlib>
using namespace metal;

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
)METAL";

static const char* ADD_SHADER_SOURCE = R"METAL(
#include <metal_stdlib>
using namespace metal;

kernel void add_kernel(
    constant const float* a [[buffer(0)]],
    constant const float* b [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const int& n [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) return;
    Out[gid] = a[gid] + b[gid];
}
)METAL";

static const char* MUL_SHADER_SOURCE = R"METAL(
#include <metal_stdlib>
using namespace metal;

kernel void mul_kernel(
    constant const float* a [[buffer(0)]],
    constant const float* b [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const int& n [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) return;
    Out[gid] = a[gid] * b[gid];
}
)METAL";

static const char* FILL_SHADER_SOURCE = R"METAL(
#include <metal_stdlib>
using namespace metal;

kernel void fill_kernel(
    device float* data [[buffer(0)]],
    constant const float& value [[buffer(1)]],
    constant const int& n [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) return;
    data[gid] = value;
}
)METAL";

static const char* MATMUL_SHADER_SOURCE = R"METAL(
#include <metal_stdlib>
using namespace metal;

// D1: b_is_nk selects the B layout — 0: B is [K,N] (matmul), 1: B is [N,K]
// (weight-native, rows = outputs) and C = A @ B^T. Same op order either way.
kernel void matmul_kernel(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const int& M [[buffer(3)]],
    constant const int& K [[buffer(4)]],
    constant const int& N [[buffer(5)]],
    constant const int& b_is_nk [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    int row = gid / N;
    int col = gid % N;

    if (row >= M) return;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        float b = b_is_nk ? B[col * K + k] : B[k * N + col];
        sum += A[row * K + k] * b;
    }
    Out[row * N + col] = sum;
}
)METAL";

// Vision encoder clamped matmul: same one-output-element-per-thread scheme as
// matmul_kernel, with per-element input clamps (x in [inp_min, inp_max]) and a
// final output clamp [out_min, out_max]. Used by the gemma4v encoders (every
// Gemma-4 weight is Gemma4ClippableLinear). B is [K, N] row-major.
static const char* MATMUL_CLAMPED_SHADER_SOURCE = R"METAL(
#include <metal_stdlib>
using namespace metal;

kernel void matmul_clamped_kernel(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const int& M [[buffer(3)]],
    constant const int& K [[buffer(4)]],
    constant const int& N [[buffer(5)]],
    constant const float& inp_min [[buffer(6)]],
    constant const float& inp_max [[buffer(7)]],
    constant const float& out_min [[buffer(8)]],
    constant const float& out_max [[buffer(9)]],
    uint gid [[thread_position_in_grid]]
) {
    int row = gid / N;
    int col = gid % N;

    if (row >= M) return;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        float x = A[row * K + k];
        x = clamp(x, inp_min, inp_max);
        sum += x * B[k * N + col];
    }
    Out[row * N + col] = clamp(sum, out_min, out_max);
}
)METAL";

// Q3: FP32 GEMV for N == 1 (the decode shape). The generic matmul kernel is
// one output element per thread, which degenerates to one thread per row
// streaming the full K here; this is the D5 split-K pattern instead — one
// 32-thread threadgroup per row, lanes striding K. B's column 0 is B[k] in
// both layouts (B[k*N] and B[0*K+k]), so b_is_nk is irrelevant at N == 1.
static const char* GEMV_FP32_SHADER_SOURCE = R"METAL(
#include <metal_stdlib>
using namespace metal;

kernel void gemv_fp32_kernel(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const int& M [[buffer(3)]],
    constant const int& K [[buffer(4)]],
    uint gid [[thread_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tpt [[threads_per_threadgroup]]
) {
    int row = (int)gid / (int)tpt;
    if (row >= M) return;

    float sum = 0.0f;
    for (int k = (int)tid; k < K; k += (int)tpt) {
        sum += A[row * K + k] * B[k];
    }

    threadgroup float partial[32];
    partial[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float s = 0.0f;
        for (uint i = 0; i < tpt; ++i) s += partial[i];
        Out[row] = s;
    }
}
)METAL";

static const char* RMS_NORM_SHADER_SOURCE = R"METAL(
#include <metal_stdlib>
using namespace metal;

kernel void rms_norm_kernel(
    constant const float* x [[buffer(0)]],
    device float* Out [[buffer(1)]],
    constant const int& hidden_dim [[buffer(2)]],
    constant const float& eps [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= hidden_dim) return;

    // Compute sum of squares
    float sum_sq = 0.0f;
    for (int i = 0; i < hidden_dim; i++) {
        float val = x[i];
        sum_sq += val * val;
    }

    float rms = rsqrt(sum_sq / float(hidden_dim) + eps);
    Out[gid] = x[gid] * rms;
}
)METAL";

static const char* RMS_NORM_WITH_WEIGHTS_SHADER_SOURCE = R"METAL(
#include <metal_stdlib>
using namespace metal;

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

    // Compute RMS and apply weights
    float rms = rsqrt(sum_sq / float(hidden_dim) + eps);
    for (int i = gid * hidden_dim; i < (gid + 1) * hidden_dim; ++i) {
        y[i] = x[i] * rms * weights[i % hidden_dim];
    }
}
)METAL";

static const char* SWIGLU_SHADER_SOURCE = R"METAL(
#include <metal_stdlib>
using namespace metal;

kernel void swiglu_kernel(
    device const float* x [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const int& hidden_dim [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= hidden_dim) return;

    float x_val = x[gid];
    float gate_val = gate[gid];

    // sigmoid(x) = 1 / (1 + exp(-x))
    float sigmoid = 1.0 / (1.0 + exp(-x_val));

    Out[gid] = x_val * sigmoid * gate_val;
}
)METAL";

// gpt-oss SwiGLU-OAI (same arg order as swiglu_kernel: x=gate, gate=up).
// x = min(gate, 7); u = clamp(up, -7, 7); out = x/(1+exp(-1.702*x)) * (u+1).
static const char* SWIGLU_OAI_SHADER_SOURCE = R"METAL(
#include <metal_stdlib>
using namespace metal;

kernel void swiglu_oai_kernel(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const int& hidden_dim [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= hidden_dim) return;

    const float alpha = 1.702f, limit = 7.0f;
    float x = min(gate[gid], limit);
    float u = clamp(up[gid], -limit, limit);
    Out[gid] = x / (1.0 + exp(-alpha * x)) * (u + 1.0);
}
)METAL";

// D4: RoPE in attention layout — one thread per (token, head, pair). The host
// precomputes the per-pair frequency table + magnitude scale from the model's
// RopeSpec (standard / NTK / YaRN), so the kernel only needs cos/sin and the
// consecutive-pair rotation. Q and K are launched separately (GQA: different
// head counts).
static const char* YARN_ROPE_SHADER_SOURCE = R"METAL(
#include <metal_stdlib>
using namespace metal;

kernel void yarn_rope_kernel(
    device float* data [[buffer(0)]],
    constant const int32_t* positions [[buffer(1)]],
    constant const float* freqs [[buffer(2)]],
    constant const int& n_tokens [[buffer(3)]],
    constant const int& n_heads [[buffer(4)]],
    constant const int& head_dim [[buffer(5)]],
    constant const float& mscale [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    int n_pairs = head_dim / 2;
    if (gid >= n_tokens * n_heads * n_pairs) return;

    int d = gid % n_pairs;
    int h = (gid / n_pairs) % n_heads;
    int t = gid / (n_pairs * n_heads);
    float angle = float(positions[t]) * freqs[d];
    float c = cos(angle) * mscale;
    float s = sin(angle) * mscale;

    int idx = (t * n_heads + h) * head_dim + 2 * d;
    float x0 = data[idx];
    float x1 = data[idx + 1];
    data[idx]     = x0 * c - x1 * s;
    data[idx + 1] = x1 * c + x0 * s;
}
)METAL";

static const char* GEMV_FP8_E5M2_SHADER_SOURCE = R"METAL(
#include <metal_stdlib>
using namespace metal;

// FP8 E5M2 -> float. E5M2: 1 sign, 5 exponent (bias 15), 2 mantissa.
// Subnormal (exp==0, mant!=0) value = mant * 2^-16.
static inline float fp8_e5m2_to_float(uint8_t val) {
    uint32_t sign = (val >> 7) & 0x1;
    uint32_t exp = (val >> 2) & 0x1F;
    uint32_t mant = val & 0x3;

    float result;
    if (exp == 0) {
        if (mant == 0) {
            result = (sign == 1) ? -0.0f : 0.0f;
        } else {
            // Subnormal: mant * 2^-16
            result = float(mant) * 0.0000152587890625f; // 2^-16
            if (sign) result = -result;
        }
    } else if (exp == 31) {
        // Inf or NaN - return a large value (not tested in practice)
        result = (sign == 1) ? -1e38f : 1e38f;
    } else {
        // Normal: 2^(exp-15) * (1 + mant/4)
        result = pow(2.0f, float(exp) - 15.0f) * (1.0f + float(mant) * 0.25f);
        if (sign) result = -result;
    }
    return result;
}

kernel void gemv_fp8_e5m2_kernel(
    constant const uint8_t* A [[buffer(0)]],
    constant const float* x [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const int& n_rows [[buffer(3)]],
    constant const int& n_cols [[buffer(4)]],
    uint gid [[thread_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tpt [[threads_per_threadgroup]]
) {
    int row_idx = gid / (int)tpt;
    if (row_idx >= n_rows) return;

    constant const uint8_t* row = A + (size_t)row_idx * n_cols;
    float sum = 0.0f;

    // D5: one 32-thread threadgroup per row; element-level split-K (no block
    // structure to hoist).
    for (int e = (int)tid; e < n_cols; e += (int)tpt) {
        sum += fp8_e5m2_to_float(row[e]) * x[e];
    }

    threadgroup float partial[32];
    partial[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float s = 0.0f;
        for (uint i = 0; i < tpt; ++i) s += partial[i];
        Out[row_idx] = s;
    }
}
)METAL";

// Phase 1: raw-A Q8_0 GEMV. Reads the real GGUF Q8_0 layout {f16 d; i8 qs[32]}
// (34 B per 32-elem block) directly — the f16 scale is hoisted once per block.
// 1:1 MSL port of CPU gemv_q8_0_hoisted (cpu_backend.h). The scale is read as two
// bytes (not a uint16_t load) because 34-byte blocks are not 2-byte aligned past
// block 0. One thread per output row. f16_to_float mirrors quant_block.h (MSL
// cannot include C++ headers).
static const char* GEMV_Q8_0_RAW_SHADER_SOURCE = R"METAL(
#include <metal_stdlib>
using namespace metal;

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
    uint gid [[thread_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tpt [[threads_per_threadgroup]]
) {
    int row_idx = gid / (int)tpt;
    if (row_idx >= n_rows) return;

    int blocks = (n_cols + 31) / 32;
    constant const uint8_t* row = A + (size_t)row_idx * blocks * 34;
    float sum = 0.0f;

    // D5: element-level split-K; the 34-byte block's f16 scale is cheap, so it
    // is recomputed per element (no per-thread block hoisting).
    for (int e = (int)tid; e < n_cols; e += (int)tpt) {
        int b = e / 32, i = e % 32;
        constant const uint8_t* blk = row + b * 34;
        uint16_t d16 = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
        float scale = f16_to_float(d16);
        sum += (float)((int8_t)blk[2 + i]) * scale * x[e];
    }

    threadgroup float partial[32];
    partial[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float s = 0.0f;
        for (uint i = 0; i < tpt; ++i) s += partial[i];
        Out[row_idx] = s;
    }
}
)METAL";

// Phase 1: raw-A Q4_0 GEMV. Reads the real GGUF Q4_0 layout {f16 d; u8 qs[16]}
// (18 B per 32-elem block) directly; byte i holds element i (low nibble) and
// element i + 16 (high nibble). 1:1 MSL port of CPU gemv_q4_0_hoisted.
// f16_to_float mirrors quant_block.h (MSL cannot include C++ headers).
static const char* GEMV_Q4_0_RAW_SHADER_SOURCE = R"METAL(
#include <metal_stdlib>
using namespace metal;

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

kernel void gemv_q4_0_raw_kernel(
    constant const uint8_t* A [[buffer(0)]],
    constant const float* x [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const int& n_rows [[buffer(3)]],
    constant const int& n_cols [[buffer(4)]],
    uint gid [[thread_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tpt [[threads_per_threadgroup]]
) {
    int row_idx = gid / (int)tpt;
    if (row_idx >= n_rows) return;

    int blocks = (n_cols + 31) / 32;
    constant const uint8_t* row = A + (size_t)row_idx * blocks * 18;
    float sum = 0.0f;

    // D5: element-level split-K; the 18-byte block's f16 scale is cheap, so it
    // is recomputed per element (no per-thread block hoisting).
    for (int e = (int)tid; e < n_cols; e += (int)tpt) {
        int b = e / 32, i = e % 32;
        constant const uint8_t* blk = row + b * 18;
        uint16_t d16 = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
        float scale = f16_to_float(d16);
        int idx = (i < 16) ? i : i - 16;
        uint8_t byte = blk[2 + idx];
        int val = (i < 16) ? (byte & 0x0F) : (byte >> 4);
        sum += (float)(val - 8) * scale * x[e];
    }

    threadgroup float partial[32];
    partial[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float s = 0.0f;
        for (uint i = 0; i < tpt; ++i) s += partial[i];
        Out[row_idx] = s;
    }
}
)METAL";

// Phase 2: raw-A Q4_K GEMV. Reads the real GGUF Q4_K layout
// {f16 d, dmin; u8 scales[12]; u8 qs[128]} (144 B / 256 elems) directly. The 12
// scale bytes pack 8 six-bit (scale,min) pairs (k4 packing); d/dmin are hoisted
// once per 256-elem super-block and the 8 pairs pre-expanded. 1:1 MSL port of
// CPU gemv_q4_k_hoisted (one thread per row, same op order).
static const char* GEMV_Q4_K_SHADER_SOURCE = R"METAL(
#include <metal_stdlib>
using namespace metal;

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

kernel void gemv_q4_k_raw_kernel(
    constant const uint8_t* A [[buffer(0)]],
    constant const float* x [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const int& n_rows [[buffer(3)]],
    constant const int& n_cols [[buffer(4)]],
    uint gid [[thread_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tpt [[threads_per_threadgroup]]
) {
    int row_idx = gid / (int)tpt;
    if (row_idx >= n_rows) return;

    int blocks = (n_cols + 255) / 256;
    constant const uint8_t* row = A + (size_t)row_idx * blocks * 144;
    float sum = 0.0f;

    // D5: block-level split-K — each thread owns whole 256-elem super-blocks,
    // so the hoisted 6-bit scales stay hoisted.
    for (int b = (int)tid; b < blocks; b += (int)tpt) {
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

    threadgroup float partial[32];
    partial[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float s = 0.0f;
        for (uint i = 0; i < tpt; ++i) s += partial[i];
        Out[row_idx] = s;
    }
}
)METAL";

// Phase 2: raw-A Q5_K GEMV. Q4_K plus a 32-byte qh field (one high bit per
// 32-elem half); layout {f16 d, dmin; u8 scales[12]; u8 qh[32]; u8 qs[128]}
// = 176 B / 256 elems. 1:1 MSL port of CPU gemv_q5_k_hoisted.
static const char* GEMV_Q5_K_SHADER_SOURCE = R"METAL(
#include <metal_stdlib>
using namespace metal;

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

kernel void gemv_q5_k_raw_kernel(
    constant const uint8_t* A [[buffer(0)]],
    constant const float* x [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const int& n_rows [[buffer(3)]],
    constant const int& n_cols [[buffer(4)]],
    uint gid [[thread_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tpt [[threads_per_threadgroup]]
) {
    int row_idx = gid / (int)tpt;
    if (row_idx >= n_rows) return;

    int blocks = (n_cols + 255) / 256;
    constant const uint8_t* row = A + (size_t)row_idx * blocks * 176;
    float sum = 0.0f;

    // D5: block-level split-K — each thread owns whole 256-elem super-blocks,
    // so the hoisted 6-bit scales stay hoisted.
    for (int b = (int)tid; b < blocks; b += (int)tpt) {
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

    threadgroup float partial[32];
    partial[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float s = 0.0f;
        for (uint i = 0; i < tpt; ++i) s += partial[i];
        Out[row_idx] = s;
    }
}
)METAL";

// Phase 2: raw-A Q6_K GEMV. Layout {u8 ql[128]; u8 qh[64]; i8 scales[16];
// f16 d} = 210 B / 256 elems. 6-bit value = ql nibble | qh 2 bits, biased -32.
// Only the f16 d is hoisted; the 16 i8 sub-scales are cheap byte reads.
// 1:1 MSL port of CPU gemv_q6_k_hoisted.
static const char* GEMV_Q6_K_SHADER_SOURCE = R"METAL(
#include <metal_stdlib>
using namespace metal;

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

kernel void gemv_q6_k_raw_kernel(
    constant const uint8_t* A [[buffer(0)]],
    constant const float* x [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const int& n_rows [[buffer(3)]],
    constant const int& n_cols [[buffer(4)]],
    uint gid [[thread_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tpt [[threads_per_threadgroup]]
) {
    int row_idx = gid / (int)tpt;
    if (row_idx >= n_rows) return;

    int blocks = (n_cols + 255) / 256;
    constant const uint8_t* row = A + (size_t)row_idx * blocks * 210;
    float sum = 0.0f;

    // D5: block-level split-K — whole 256-elem super-block per thread (only the
    // f16 d is hoisted; the 16 i8 sub-scales are cheap byte reads).
    for (int b = (int)tid; b < blocks; b += (int)tpt) {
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

    threadgroup float partial[32];
    partial[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float s = 0.0f;
        for (uint i = 0; i < tpt; ++i) s += partial[i];
        Out[row_idx] = s;
    }
}
)METAL";

// Phase 3: raw-A Q8_K GEMV. Layout {f32 d; i8 qs[256]; i16 bsums[16]} =
// 292 B / 256 elems. d is a plain f32 super-block scale (byte-assembled,
// little-endian, matching the CPU memcpy); bsums is not used in GEMV.
// 1:1 MSL port of CPU gemv_q8_k_hoisted.
static const char* GEMV_Q8_K_SHADER_SOURCE = R"METAL(
#include <metal_stdlib>
using namespace metal;

kernel void gemv_q8_k_raw_kernel(
    constant const uint8_t* A [[buffer(0)]],
    constant const float* x [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const int& n_rows [[buffer(3)]],
    constant const int& n_cols [[buffer(4)]],
    uint gid [[thread_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tpt [[threads_per_threadgroup]]
) {
    int row_idx = gid / (int)tpt;
    if (row_idx >= n_rows) return;

    int blocks = (n_cols + 255) / 256;
    constant const uint8_t* row = A + (size_t)row_idx * blocks * 292;
    float sum = 0.0f;

    // D5: block-level split-K — whole 256-elem super-block per thread; the f32
    // super-block scale d stays hoisted.
    for (int b = (int)tid; b < blocks; b += (int)tpt) {
        constant const uint8_t* blk = row + b * 292;
        uint32_t dbits = (uint32_t)blk[0] | ((uint32_t)blk[1] << 8)
                       | ((uint32_t)blk[2] << 16) | ((uint32_t)blk[3] << 24);
        float d = as_type<float>(dbits);
        constant const int8_t* qs = (constant const int8_t*)(blk + 4);
        for (int i = 0; i < 256 && b * 256 + i < n_cols; ++i) {
            sum += d * (float)qs[i] * x[b * 256 + i];
        }
    }

    threadgroup float partial[32];
    partial[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float s = 0.0f;
        for (uint i = 0; i < tpt; ++i) s += partial[i];
        Out[row_idx] = s;
    }
}
)METAL";

// Phase 6: raw-A Q2_K GEMV. Layout {u8 scales[16]; u8 qs[64]; f16 d, dmin} = 84 B
// / 256 elems. 2 super-blocks of 128, 4 sub-blocks of 32, two 16-elem halves. The
// per-16 scale byte carries a 4-bit scale (low) + 4-bit min (high); the 2-bit qs
// value is spread across the 4 sub-blocks. 1:1 MSL port of CPU dequant_element.
static const char* GEMV_Q2_K_SHADER_SOURCE = R"METAL(
#include <metal_stdlib>
using namespace metal;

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

kernel void gemv_q2_k_raw_kernel(
    constant const uint8_t* A [[buffer(0)]],
    constant const float* x [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const int& n_rows [[buffer(3)]],
    constant const int& n_cols [[buffer(4)]],
    uint gid [[thread_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tpt [[threads_per_threadgroup]]
) {
    int row_idx = gid / (int)tpt;
    if (row_idx >= n_rows) return;

    int blocks = (n_cols + 255) / 256;
    constant const uint8_t* row = A + (size_t)row_idx * blocks * 84;
    float sum = 0.0f;

    // D5: block-level split-K — whole 256-elem super-block per thread; the f16
    // d/dmin stay hoisted.
    for (int b = (int)tid; b < blocks; b += (int)tpt) {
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

    threadgroup float partial[32];
    partial[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float s = 0.0f;
        for (uint i = 0; i < tpt; ++i) s += partial[i];
        Out[row_idx] = s;
    }
}
)METAL";

// Phase 6: raw-A Q3_K GEMV. Layout {u8 hmask[32]; u8 qs[64]; u8 scales[12]; f16 d}
// = 110 B / 256 elems. The 12 scale bytes unpack to 16 six-bit scales via the aux
// bit-rearrangement (computed once per 256-elem block, then indexed); the 3-bit
// value = 2-bit qs + 1-bit hmask. 1:1 MSL port of CPU dequant_element.
static const char* GEMV_Q3_K_SHADER_SOURCE = R"METAL(
#include <metal_stdlib>
using namespace metal;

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

kernel void gemv_q3_k_raw_kernel(
    constant const uint8_t* A [[buffer(0)]],
    constant const float* x [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const int& n_rows [[buffer(3)]],
    constant const int& n_cols [[buffer(4)]],
    uint gid [[thread_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tpt [[threads_per_threadgroup]]
) {
    int row_idx = gid / (int)tpt;
    if (row_idx >= n_rows) return;

    int blocks = (n_cols + 255) / 256;
    constant const uint8_t* row = A + (size_t)row_idx * blocks * 110;
    float sum = 0.0f;

    // D5: block-level split-K — whole 256-elem super-block per thread; the
    // 16-scale unpack stays per-block.
    for (int b = (int)tid; b < blocks; b += (int)tpt) {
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
        // Unpack 16 six-bit scales via the aux bit-rearrangement.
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

    threadgroup float partial[32];
    partial[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float s = 0.0f;
        for (uint i = 0; i < tpt; ++i) s += partial[i];
        Out[row_idx] = s;
    }
}
)METAL";

// Phase 4: raw-A 32-elem-block family (Q4_1, Q5_0, Q5_1, Q8_1). Same one-thread-
// per-row structure as the Q4_0/Q8_0 raw kernels; only the block layout differs.
// 1:1 MSL port of the CPU dequant_element / gemv_q5_1_hoisted math.

static const char* GEMV_Q4_1_SHADER_SOURCE = R"METAL(
#include <metal_stdlib>
using namespace metal;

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

kernel void gemv_q4_1_raw_kernel(
    constant const uint8_t* A [[buffer(0)]],
    constant const float* x [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const int& n_rows [[buffer(3)]],
    constant const int& n_cols [[buffer(4)]],
    uint gid [[thread_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tpt [[threads_per_threadgroup]]
) {
    int row_idx = gid / (int)tpt;
    if (row_idx >= n_rows) return;

    int blocks = (n_cols + 31) / 32;
    constant const uint8_t* row = A + (size_t)row_idx * blocks * 20;
    float sum = 0.0f;

    // D5: element-level split-K; the two cheap f16 block scales are recomputed
    // per element (no per-thread block hoisting).
    for (int e = (int)tid; e < n_cols; e += (int)tpt) {
        int b = e / 32, i = e % 32;
        constant const uint8_t* blk = row + b * 20;
        float scale = f16_to_float((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
        float minv  = f16_to_float((uint16_t)blk[2] | ((uint16_t)blk[3] << 8));
        int idx = (i < 16) ? i : i - 16;
        uint8_t byte = blk[4 + idx];
        int val = (i < 16) ? (byte & 0x0F) : (byte >> 4);
        sum += ((float)val * scale + minv) * x[e];
    }

    threadgroup float partial[32];
    partial[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float s = 0.0f;
        for (uint i = 0; i < tpt; ++i) s += partial[i];
        Out[row_idx] = s;
    }
}
)METAL";

static const char* GEMV_Q5_0_SHADER_SOURCE = R"METAL(
#include <metal_stdlib>
using namespace metal;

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

kernel void gemv_q5_0_raw_kernel(
    constant const uint8_t* A [[buffer(0)]],
    constant const float* x [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const int& n_rows [[buffer(3)]],
    constant const int& n_cols [[buffer(4)]],
    uint gid [[thread_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tpt [[threads_per_threadgroup]]
) {
    int row_idx = gid / (int)tpt;
    if (row_idx >= n_rows) return;

    int blocks = (n_cols + 31) / 32;
    constant const uint8_t* row = A + (size_t)row_idx * blocks * 22;
    float sum = 0.0f;

    // D5: element-level split-K; the f16 scale + u32 qh are cheap, so they are
    // recomputed per element (no per-thread block hoisting).
    for (int e = (int)tid; e < n_cols; e += (int)tpt) {
        int b = e / 32, i = e % 32;
        constant const uint8_t* blk = row + b * 22;
        float scale = f16_to_float((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
        uint32_t qh = (uint32_t)blk[2] | ((uint32_t)blk[3] << 8)
                    | ((uint32_t)blk[4] << 16) | ((uint32_t)blk[5] << 24);
        int idx = (i < 16) ? i : i - 16;
        uint8_t xh0 = ((qh >> idx) << 4) & 0x10;
        uint8_t xh1 = ((qh >> (idx + 12)) & 0x10);
        int x0 = ((blk[6 + idx] & 0x0F) | xh0) - 16;
        int x1 = ((blk[6 + idx] >> 4) | xh1) - 16;
        int val = (i < 16) ? x0 : x1;
        sum += (float)val * scale * x[e];
    }

    threadgroup float partial[32];
    partial[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float s = 0.0f;
        for (uint i = 0; i < tpt; ++i) s += partial[i];
        Out[row_idx] = s;
    }
}
)METAL";

static const char* GEMV_Q5_1_SHADER_SOURCE = R"METAL(
#include <metal_stdlib>
using namespace metal;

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

kernel void gemv_q5_1_raw_kernel(
    constant const uint8_t* A [[buffer(0)]],
    constant const float* x [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const int& n_rows [[buffer(3)]],
    constant const int& n_cols [[buffer(4)]],
    uint gid [[thread_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tpt [[threads_per_threadgroup]]
) {
    int row_idx = gid / (int)tpt;
    if (row_idx >= n_rows) return;

    int blocks = (n_cols + 31) / 32;
    constant const uint8_t* row = A + (size_t)row_idx * blocks * 24;
    float sum = 0.0f;

    // D5: element-level split-K; the two f16 scales + u32 qh are cheap, so they
    // are recomputed per element (no per-thread block hoisting).
    for (int e = (int)tid; e < n_cols; e += (int)tpt) {
        int b = e / 32, i = e % 32;
        constant const uint8_t* blk = row + b * 24;
        float scale = f16_to_float((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
        float minv  = f16_to_float((uint16_t)blk[2] | ((uint16_t)blk[3] << 8));
        uint32_t qh = (uint32_t)blk[4] | ((uint32_t)blk[5] << 8)
                    | ((uint32_t)blk[6] << 16) | ((uint32_t)blk[7] << 24);
        int idx = (i < 16) ? i : i - 16;
        uint8_t xh0 = ((qh >> idx) << 4) & 0x10;
        uint8_t xh1 = ((qh >> (idx + 12)) & 0x10);
        int x0 = (blk[8 + idx] & 0x0F) | xh0;
        int x1 = (blk[8 + idx] >> 4) | xh1;
        int val = (i < 16) ? x0 : x1;
        sum += ((float)val * scale + minv) * x[e];
    }

    threadgroup float partial[32];
    partial[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float s = 0.0f;
        for (uint i = 0; i < tpt; ++i) s += partial[i];
        Out[row_idx] = s;
    }
}
)METAL";

static const char* GEMV_Q8_1_SHADER_SOURCE = R"METAL(
#include <metal_stdlib>
using namespace metal;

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

kernel void gemv_q8_1_raw_kernel(
    constant const uint8_t* A [[buffer(0)]],
    constant const float* x [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const int& n_rows [[buffer(3)]],
    constant const int& n_cols [[buffer(4)]],
    uint gid [[thread_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tpt [[threads_per_threadgroup]]
) {
    int row_idx = gid / (int)tpt;
    if (row_idx >= n_rows) return;

    int blocks = (n_cols + 31) / 32;
    constant const uint8_t* row = A + (size_t)row_idx * blocks * 36;
    float sum = 0.0f;

    // D5: element-level split-K; the 36-byte block's f16 scale is cheap, so it
    // is recomputed per element (no per-thread block hoisting).
    for (int e = (int)tid; e < n_cols; e += (int)tpt) {
        int b = e / 32, i = e % 32;
        constant const uint8_t* blk = row + b * 36;
        float scale = f16_to_float((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
        constant const int8_t* qs = (constant const int8_t*)(blk + 4);
        sum += (float)qs[i] * scale * x[e];
    }

    threadgroup float partial[32];
    partial[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float s = 0.0f;
        for (uint i = 0; i < tpt; ++i) s += partial[i];
        Out[row_idx] = s;
    }
}
)METAL";

// ============================================================================
// Phase 5: IQ GEMV — raw-A kernels for all 9 IQ types. Each is a 1:1 MSL port
// of the CPU dequant_element case, sharing one concatenated lookup-tables buffer
// (grids, buffer(3)). The offsets below are the single source of truth for both
// the host-side memcpy (byte offsets) and the generated MSL #defines (unit
// offsets); every table size is a multiple of 8, so the u64/u32 grid views stay
// naturally aligned and need no padding.
// ============================================================================
constexpr size_t IQ_T_KMASK   = 0;
constexpr size_t IQ_T_KSIGNS  = IQ_T_KMASK   + sizeof(kmask_iq2xs);    //    8
constexpr size_t IQ_T_IQ2XXS  = IQ_T_KSIGNS  + sizeof(ksigns_iq2xs);   //  136
constexpr size_t IQ_T_IQ2XS   = IQ_T_IQ2XXS  + sizeof(iq2xxs_grid);    // 2184
constexpr size_t IQ_T_IQ2S    = IQ_T_IQ2XS   + sizeof(iq2xs_grid);     // 6280
constexpr size_t IQ_T_IQ3XXS  = IQ_T_IQ2S    + sizeof(iq2s_grid);      // 14472
constexpr size_t IQ_T_IQ3S    = IQ_T_IQ3XXS  + sizeof(iq3xxs_grid);    // 15496
constexpr size_t IQ_T_IQ4NL   = IQ_T_IQ3S    + sizeof(iq3s_grid);      // 17544
constexpr size_t IQ_T_IQ1S    = IQ_T_IQ4NL   + sizeof(kvalues_iq4nl);  // 17560
constexpr size_t IQ_TABLES_TOTAL = IQ_T_IQ1S + sizeof(iq1s_grid);      // 33944

// f16_to_float is the same body embedded in the Phase 1-4 kernels (MSL cannot
// include C++ headers, so each source carries its own copy). The D1
// dequant+transpose kernels share this prolog (include + f16 helper) instead
// of embedding it 13 times; iq_prolog appends the IQ grid #defines to it.
static std::string dequant_prolog() {
    std::string s;
    s += "#include <metal_stdlib>\nusing namespace metal;\n\n";
    s += "static inline float f16_to_float(uint16_t h) {\n";
    s += "    uint32_t sign = (h >> 15) & 1u;\n";
    s += "    uint32_t exp = (h >> 10) & 0x1Fu;\n";
    s += "    uint32_t mant = h & 0x3FFu;\n";
    s += "    float v;\n";
    s += "    if (exp == 0u) {\n";
    s += "        v = (mant == 0u) ? ((sign != 0u) ? -0.0f : 0.0f) : ldexp((float)mant, -24);\n";
    s += "    } else if (exp == 31u) {\n";
    s += "        v = (mant != 0u) ? NAN : ((sign != 0u) ? -INFINITY : INFINITY);\n";
    s += "    } else {\n";
    s += "        v = ldexp(1.0f + (float)mant / 1024.0f, (int)exp - 15);\n";
    s += "    }\n";
    s += "    if (sign != 0u && !isnan(v)) v = -v;\n";
    s += "    return v;\n";
    s += "}\n\n";
    return s;
}

static std::string iq_prolog() {
    std::string s = dequant_prolog();
    s += "#define OFF_KMASK_U8   " + std::to_string(IQ_T_KMASK)    + "\n";
    s += "#define OFF_KSIGNS_U8  " + std::to_string(IQ_T_KSIGNS)   + "\n";
    s += "#define OFF_IQ2XXS_U64 " + std::to_string(IQ_T_IQ2XXS / 8) + "\n";
    s += "#define OFF_IQ2XS_U64  " + std::to_string(IQ_T_IQ2XS / 8)  + "\n";
    s += "#define OFF_IQ2S_U64   " + std::to_string(IQ_T_IQ2S / 8)   + "\n";
    s += "#define OFF_IQ3XXS_U32 " + std::to_string(IQ_T_IQ3XXS / 4) + "\n";
    s += "#define OFF_IQ3S_U32   " + std::to_string(IQ_T_IQ3S / 4)   + "\n";
    s += "#define OFF_IQ4NL_I8   " + std::to_string(IQ_T_IQ4NL)      + "\n";
    s += "#define OFF_IQ1S_U64   " + std::to_string(IQ_T_IQ1S / 8)   + "\n";
    return s;
}
static const std::string IQ_PROLOG = iq_prolog();

static const std::string GEMV_IQ2_XXS_SHADER_SOURCE = IQ_PROLOG + R"METAL(
kernel void gemv_iq2xxs_raw_kernel(
    constant const uint8_t* A [[buffer(0)]],
    constant const float* x [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const uint8_t* grids [[buffer(3)]],
    constant const int& n_rows [[buffer(4)]],
    constant const int& n_cols [[buffer(5)]],
    uint gid [[thread_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tpt [[threads_per_threadgroup]]
) {
    int row_idx = gid / (int)tpt;
    if (row_idx >= n_rows) return;
    constant const uint64_t* g64 = (constant const uint64_t*)grids;
    int blocks = (n_cols + 255) / 256;
    constant const uint8_t* row = A + (size_t)row_idx * blocks * 66;
    float sum = 0.0f;
    // D5: block-level split-K — whole 256-elem super-block per thread.
    for (int b = (int)tid; b < blocks; b += (int)tpt) {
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
    threadgroup float partial[32];
    partial[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float s = 0.0f;
        for (uint i = 0; i < tpt; ++i) s += partial[i];
        Out[row_idx] = s;
    }
}
)METAL";

static const std::string GEMV_IQ2_XS_SHADER_SOURCE = IQ_PROLOG + R"METAL(
kernel void gemv_iq2xs_raw_kernel(
    constant const uint8_t* A [[buffer(0)]],
    constant const float* x [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const uint8_t* grids [[buffer(3)]],
    constant const int& n_rows [[buffer(4)]],
    constant const int& n_cols [[buffer(5)]],
    uint gid [[thread_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tpt [[threads_per_threadgroup]]
) {
    int row_idx = gid / (int)tpt;
    if (row_idx >= n_rows) return;
    constant const uint64_t* g64 = (constant const uint64_t*)grids;
    int blocks = (n_cols + 255) / 256;
    constant const uint8_t* row = A + (size_t)row_idx * blocks * 74;
    float sum = 0.0f;
    // D5: block-level split-K — whole 256-elem super-block per thread.
    for (int b = (int)tid; b < blocks; b += (int)tpt) {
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
    threadgroup float partial[32];
    partial[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float s = 0.0f;
        for (uint i = 0; i < tpt; ++i) s += partial[i];
        Out[row_idx] = s;
    }
}
)METAL";

static const std::string GEMV_IQ2_S_SHADER_SOURCE = IQ_PROLOG + R"METAL(
kernel void gemv_iq2s_raw_kernel(
    constant const uint8_t* A [[buffer(0)]],
    constant const float* x [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const uint8_t* grids [[buffer(3)]],
    constant const int& n_rows [[buffer(4)]],
    constant const int& n_cols [[buffer(5)]],
    uint gid [[thread_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tpt [[threads_per_threadgroup]]
) {
    int row_idx = gid / (int)tpt;
    if (row_idx >= n_rows) return;
    constant const uint64_t* g64 = (constant const uint64_t*)grids;
    int blocks = (n_cols + 255) / 256;
    constant const uint8_t* row = A + (size_t)row_idx * blocks * 82;
    float sum = 0.0f;
    // D5: block-level split-K — whole 256-elem super-block per thread.
    for (int b = (int)tid; b < blocks; b += (int)tpt) {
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
    threadgroup float partial[32];
    partial[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float s = 0.0f;
        for (uint i = 0; i < tpt; ++i) s += partial[i];
        Out[row_idx] = s;
    }
}
)METAL";

static const std::string GEMV_IQ3_XXS_SHADER_SOURCE = IQ_PROLOG + R"METAL(
kernel void gemv_iq3xxs_raw_kernel(
    constant const uint8_t* A [[buffer(0)]],
    constant const float* x [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const uint8_t* grids [[buffer(3)]],
    constant const int& n_rows [[buffer(4)]],
    constant const int& n_cols [[buffer(5)]],
    uint gid [[thread_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tpt [[threads_per_threadgroup]]
) {
    int row_idx = gid / (int)tpt;
    if (row_idx >= n_rows) return;
    constant const uint32_t* g32 = (constant const uint32_t*)grids;
    int blocks = (n_cols + 255) / 256;
    constant const uint8_t* row = A + (size_t)row_idx * blocks * 98;
    float sum = 0.0f;
    // D5: block-level split-K — whole 256-elem super-block per thread.
    for (int b = (int)tid; b < blocks; b += (int)tpt) {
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
    threadgroup float partial[32];
    partial[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float s = 0.0f;
        for (uint i = 0; i < tpt; ++i) s += partial[i];
        Out[row_idx] = s;
    }
}
)METAL";

static const std::string GEMV_IQ3_S_SHADER_SOURCE = IQ_PROLOG + R"METAL(
kernel void gemv_iq3s_raw_kernel(
    constant const uint8_t* A [[buffer(0)]],
    constant const float* x [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const uint8_t* grids [[buffer(3)]],
    constant const int& n_rows [[buffer(4)]],
    constant const int& n_cols [[buffer(5)]],
    uint gid [[thread_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tpt [[threads_per_threadgroup]]
) {
    int row_idx = gid / (int)tpt;
    if (row_idx >= n_rows) return;
    constant const uint32_t* g32 = (constant const uint32_t*)grids;
    int blocks = (n_cols + 255) / 256;
    constant const uint8_t* row = A + (size_t)row_idx * blocks * 110;
    float sum = 0.0f;
    // D5: block-level split-K — whole 256-elem super-block per thread.
    for (int b = (int)tid; b < blocks; b += (int)tpt) {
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
    threadgroup float partial[32];
    partial[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float s = 0.0f;
        for (uint i = 0; i < tpt; ++i) s += partial[i];
        Out[row_idx] = s;
    }
}
)METAL";

static const std::string GEMV_IQ1_S_SHADER_SOURCE = IQ_PROLOG + R"METAL(
kernel void gemv_iq1s_raw_kernel(
    constant const uint8_t* A [[buffer(0)]],
    constant const float* x [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const uint8_t* grids [[buffer(3)]],
    constant const int& n_rows [[buffer(4)]],
    constant const int& n_cols [[buffer(5)]],
    uint gid [[thread_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tpt [[threads_per_threadgroup]]
) {
    int row_idx = gid / (int)tpt;
    if (row_idx >= n_rows) return;
    constant const uint64_t* g64 = (constant const uint64_t*)grids;
    int blocks = (n_cols + 255) / 256;
    constant const uint8_t* row = A + (size_t)row_idx * blocks * 50;
    float sum = 0.0f;
    // D5: block-level split-K — whole 256-elem super-block per thread.
    for (int b = (int)tid; b < blocks; b += (int)tpt) {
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
    threadgroup float partial[32];
    partial[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float s = 0.0f;
        for (uint i = 0; i < tpt; ++i) s += partial[i];
        Out[row_idx] = s;
    }
}
)METAL";

static const std::string GEMV_IQ1_M_SHADER_SOURCE = IQ_PROLOG + R"METAL(
kernel void gemv_iq1m_raw_kernel(
    constant const uint8_t* A [[buffer(0)]],
    constant const float* x [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const uint8_t* grids [[buffer(3)]],
    constant const int& n_rows [[buffer(4)]],
    constant const int& n_cols [[buffer(5)]],
    uint gid [[thread_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tpt [[threads_per_threadgroup]]
) {
    int row_idx = gid / (int)tpt;
    if (row_idx >= n_rows) return;
    constant const uint64_t* g64 = (constant const uint64_t*)grids;
    int blocks = (n_cols + 255) / 256;
    constant const uint8_t* row = A + (size_t)row_idx * blocks * 56;
    float sum = 0.0f;
    // D5: block-level split-K — whole 256-elem super-block per thread.
    for (int b = (int)tid; b < blocks; b += (int)tpt) {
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
    threadgroup float partial[32];
    partial[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float s = 0.0f;
        for (uint i = 0; i < tpt; ++i) s += partial[i];
        Out[row_idx] = s;
    }
}
)METAL";

static const std::string GEMV_IQ4_NL_SHADER_SOURCE = IQ_PROLOG + R"METAL(
kernel void gemv_iq4nl_raw_kernel(
    constant const uint8_t* A [[buffer(0)]],
    constant const float* x [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const uint8_t* grids [[buffer(3)]],
    constant const int& n_rows [[buffer(4)]],
    constant const int& n_cols [[buffer(5)]],
    uint gid [[thread_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tpt [[threads_per_threadgroup]]
) {
    int row_idx = gid / (int)tpt;
    if (row_idx >= n_rows) return;
    int blocks = (n_cols + 31) / 32;
    constant const uint8_t* row = A + (size_t)row_idx * blocks * 18;
    float sum = 0.0f;
    // D5: block-level split-K — whole 32-elem block per thread; the f16 scale
    // stays hoisted per block.
    for (int b = (int)tid; b < blocks; b += (int)tpt) {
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
    threadgroup float partial[32];
    partial[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float s = 0.0f;
        for (uint i = 0; i < tpt; ++i) s += partial[i];
        Out[row_idx] = s;
    }
}
)METAL";

static const std::string GEMV_IQ4_XS_SHADER_SOURCE = IQ_PROLOG + R"METAL(
kernel void gemv_iq4xs_raw_kernel(
    constant const uint8_t* A [[buffer(0)]],
    constant const float* x [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const uint8_t* grids [[buffer(3)]],
    constant const int& n_rows [[buffer(4)]],
    constant const int& n_cols [[buffer(5)]],
    uint gid [[thread_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tpt [[threads_per_threadgroup]]
) {
    int row_idx = gid / (int)tpt;
    if (row_idx >= n_rows) return;
    int blocks = (n_cols + 255) / 256;
    constant const uint8_t* row = A + (size_t)row_idx * blocks * 136;
    float sum = 0.0f;
    // D5: block-level split-K — whole 256-elem super-block per thread.
    for (int b = (int)tid; b < blocks; b += (int)tpt) {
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
    threadgroup float partial[32];
    partial[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float s = 0.0f;
        for (uint i = 0; i < tpt; ++i) s += partial[i];
        Out[row_idx] = s;
    }
}
)METAL";

// ============================================================================
// D1: fused dequant + transpose kernels (M>1 GEMM path).
//
// WeightDispatcher::dispatch_gemm (M>1) needs an FP32 [K,N] view of a raw-only
// quantized weight. Instead of CPU-dequantizing into a shared scratch + host-
// transposing K*N floats per GEMM, one kernel does both on the GPU: one thread
// per weight row n walks the raw blocks and stores Out[(b*qk+i)*N + n] = E,
// where E is the dequant value from the matching gemv_*_raw kernel (1:1 copy —
// bit-exact with CPU dequant_element; the GEMV kernel only ever multiplies E by
// x[i], it never re-rounds it). The [K,N] output feeds matmul_kernel unchanged.
//
// Buffers: A (raw [N,K] weight bytes) [[0]], Out (K*N floats) [[1]], N [[2]],
// K [[3]]; the IQ family additionally binds the shared lookup-tables buffer at
// [[1]] (Out -> [[2]], N -> [[3]], K -> [[4]]), same tables as the IQ GEMV
// kernels. One threadgroup-wide grid of N threads, 256 threads/threadgroup.
// ============================================================================
static const std::string DEQUANT_F16_HELPER = dequant_prolog();

static const std::string DEQUANT_Q4_0_SHADER_SOURCE = DEQUANT_F16_HELPER + R"METAL(
kernel void dequant_transpose_q4_0_kernel(
    constant const uint8_t* A [[buffer(0)]],
    device float* Out [[buffer(1)]],
    constant const int& N [[buffer(2)]],
    constant const int& K [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= N) return;
    int blocks = (K + 31) / 32;
    constant const uint8_t* row = A + (size_t)gid * blocks * 18;
    for (int b = 0; b < blocks; ++b) {
        constant const uint8_t* blk = row + b * 18;
        uint16_t d16 = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
        float scale = f16_to_float(d16);
        for (int i = 0; i < 32 && b * 32 + i < K; ++i) {
            int idx = (i < 16) ? i : i - 16;
            uint8_t byte = blk[2 + idx];
            int val = (i < 16) ? (byte & 0x0F) : (byte >> 4);
            Out[(size_t)(b * 32 + i) * N + gid] = (float)(val - 8) * scale;
        }
    }
}
)METAL";

static const std::string DEQUANT_Q8_0_SHADER_SOURCE = DEQUANT_F16_HELPER + R"METAL(
kernel void dequant_transpose_q8_0_kernel(
    constant const uint8_t* A [[buffer(0)]],
    device float* Out [[buffer(1)]],
    constant const int& N [[buffer(2)]],
    constant const int& K [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= N) return;
    int blocks = (K + 31) / 32;
    constant const uint8_t* row = A + (size_t)gid * blocks * 34;
    for (int b = 0; b < blocks; ++b) {
        constant const uint8_t* blk = row + b * 34;
        uint16_t d16 = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
        float scale = f16_to_float(d16);
        for (int i = 0; i < 32 && b * 32 + i < K; ++i) {
            Out[(size_t)(b * 32 + i) * N + gid] = (float)((int8_t)blk[2 + i]) * scale;
        }
    }
}
)METAL";

static const std::string DEQUANT_Q4_1_SHADER_SOURCE = DEQUANT_F16_HELPER + R"METAL(
kernel void dequant_transpose_q4_1_kernel(
    constant const uint8_t* A [[buffer(0)]],
    device float* Out [[buffer(1)]],
    constant const int& N [[buffer(2)]],
    constant const int& K [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= N) return;
    int blocks = (K + 31) / 32;
    constant const uint8_t* row = A + (size_t)gid * blocks * 20;
    for (int b = 0; b < blocks; ++b) {
        constant const uint8_t* blk = row + b * 20;
        float scale = f16_to_float((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
        float minv  = f16_to_float((uint16_t)blk[2] | ((uint16_t)blk[3] << 8));
        for (int i = 0; i < 32 && b * 32 + i < K; ++i) {
            int idx = (i < 16) ? i : i - 16;
            uint8_t byte = blk[4 + idx];
            int val = (i < 16) ? (byte & 0x0F) : (byte >> 4);
            Out[(size_t)(b * 32 + i) * N + gid] = ((float)val * scale + minv);
        }
    }
}
)METAL";

static const std::string DEQUANT_Q5_0_SHADER_SOURCE = DEQUANT_F16_HELPER + R"METAL(
kernel void dequant_transpose_q5_0_kernel(
    constant const uint8_t* A [[buffer(0)]],
    device float* Out [[buffer(1)]],
    constant const int& N [[buffer(2)]],
    constant const int& K [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= N) return;
    int blocks = (K + 31) / 32;
    constant const uint8_t* row = A + (size_t)gid * blocks * 22;
    for (int b = 0; b < blocks; ++b) {
        constant const uint8_t* blk = row + b * 22;
        float scale = f16_to_float((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
        uint32_t qh = (uint32_t)blk[2] | ((uint32_t)blk[3] << 8)
                    | ((uint32_t)blk[4] << 16) | ((uint32_t)blk[5] << 24);
        for (int i = 0; i < 32 && b * 32 + i < K; ++i) {
            int idx = (i < 16) ? i : i - 16;
            uint8_t xh0 = ((qh >> idx) << 4) & 0x10;
            uint8_t xh1 = ((qh >> (idx + 12)) & 0x10);
            int x0 = ((blk[6 + idx] & 0x0F) | xh0) - 16;
            int x1 = ((blk[6 + idx] >> 4) | xh1) - 16;
            int val = (i < 16) ? x0 : x1;
            Out[(size_t)(b * 32 + i) * N + gid] = (float)val * scale;
        }
    }
}
)METAL";

static const std::string DEQUANT_Q5_1_SHADER_SOURCE = DEQUANT_F16_HELPER + R"METAL(
kernel void dequant_transpose_q5_1_kernel(
    constant const uint8_t* A [[buffer(0)]],
    device float* Out [[buffer(1)]],
    constant const int& N [[buffer(2)]],
    constant const int& K [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= N) return;
    int blocks = (K + 31) / 32;
    constant const uint8_t* row = A + (size_t)gid * blocks * 24;
    for (int b = 0; b < blocks; ++b) {
        constant const uint8_t* blk = row + b * 24;
        float scale = f16_to_float((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
        float minv  = f16_to_float((uint16_t)blk[2] | ((uint16_t)blk[3] << 8));
        uint32_t qh = (uint32_t)blk[4] | ((uint32_t)blk[5] << 8)
                    | ((uint32_t)blk[6] << 16) | ((uint32_t)blk[7] << 24);
        for (int i = 0; i < 32 && b * 32 + i < K; ++i) {
            int idx = (i < 16) ? i : i - 16;
            uint8_t xh0 = ((qh >> idx) << 4) & 0x10;
            uint8_t xh1 = ((qh >> (idx + 12)) & 0x10);
            int x0 = (blk[8 + idx] & 0x0F) | xh0;
            int x1 = (blk[8 + idx] >> 4) | xh1;
            int val = (i < 16) ? x0 : x1;
            Out[(size_t)(b * 32 + i) * N + gid] = ((float)val * scale + minv);
        }
    }
}
)METAL";

static const std::string DEQUANT_Q8_1_SHADER_SOURCE = DEQUANT_F16_HELPER + R"METAL(
kernel void dequant_transpose_q8_1_kernel(
    constant const uint8_t* A [[buffer(0)]],
    device float* Out [[buffer(1)]],
    constant const int& N [[buffer(2)]],
    constant const int& K [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= N) return;
    int blocks = (K + 31) / 32;
    constant const uint8_t* row = A + (size_t)gid * blocks * 36;
    for (int b = 0; b < blocks; ++b) {
        constant const uint8_t* blk = row + b * 36;
        float scale = f16_to_float((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
        constant const int8_t* qs = (constant const int8_t*)(blk + 4);
        for (int i = 0; i < 32 && b * 32 + i < K; ++i) {
            Out[(size_t)(b * 32 + i) * N + gid] = (float)qs[i] * scale;
        }
    }
}
)METAL";

static const std::string DEQUANT_Q2_K_SHADER_SOURCE = DEQUANT_F16_HELPER + R"METAL(
kernel void dequant_transpose_q2_k_kernel(
    constant const uint8_t* A [[buffer(0)]],
    device float* Out [[buffer(1)]],
    constant const int& N [[buffer(2)]],
    constant const int& K [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= N) return;
    int blocks = (K + 255) / 256;
    constant const uint8_t* row = A + (size_t)gid * blocks * 84;
    for (int b = 0; b < blocks; ++b) {
        constant const uint8_t* blk = row + b * 84;
        constant const uint8_t* scales = blk;           // 0..15
        constant const uint8_t* qs = blk + 16;         // 16..79
        float d    = f16_to_float((uint16_t)blk[80] | ((uint16_t)blk[81] << 8));
        float dmin = f16_to_float((uint16_t)blk[82] | ((uint16_t)blk[83] << 8));
        for (int i = 0; i < 256 && b * 256 + i < K; ++i) {
            int super = i / 128;
            int pos   = i % 128;
            int j     = pos / 32;
            int hf    = (pos % 32) / 16;
            int ll    = pos % 16;
            uint8_t sc = scales[super * 8 + j * 2 + hf];
            float dl = d * (float)(sc & 0xF);
            float ml = dmin * (float)(sc >> 4);
            int q2 = (qs[super * 32 + hf * 16 + ll] >> (j * 2)) & 3;
            Out[(size_t)(b * 256 + i) * N + gid] = (dl * (float)q2 - ml);
        }
    }
}
)METAL";

static const std::string DEQUANT_Q3_K_SHADER_SOURCE = DEQUANT_F16_HELPER + R"METAL(
kernel void dequant_transpose_q3_k_kernel(
    constant const uint8_t* A [[buffer(0)]],
    device float* Out [[buffer(1)]],
    constant const int& N [[buffer(2)]],
    constant const int& K [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= N) return;
    int blocks = (K + 255) / 256;
    constant const uint8_t* row = A + (size_t)gid * blocks * 110;
    for (int b = 0; b < blocks; ++b) {
        constant const uint8_t* blk = row + b * 110;
        constant const uint8_t* hm = blk;             // 0..31
        constant const uint8_t* qs = blk + 32;       // 32..95
        constant const uint8_t* s12 = blk + 96;      // 96..107
        float d = f16_to_float((uint16_t)blk[108] | ((uint16_t)blk[109] << 8));
        uint32_t a0 = s12[0] | (s12[1] << 8) | (s12[2] << 16) | (s12[3] << 24);
        uint32_t a1 = s12[4] | (s12[5] << 8) | (s12[6] << 16) | (s12[7] << 24);
        uint32_t a2 = s12[8] | (s12[9] << 8) | (s12[10] << 16) | (s12[11] << 24);
        uint32_t kmask1 = 0x03030303u, kmask2 = 0x0F0F0F0Fu;
        uint32_t o0 = (a0 & kmask2) | (((a2 >> 0) & kmask1) << 4);
        uint32_t o1 = (a1 & kmask2) | (((a2 >> 2) & kmask1) << 4);
        uint32_t o2 = ((a0 >> 4) & kmask2) | (((a2 >> 4) & kmask1) << 4);
        uint32_t o3 = ((a1 >> 4) & kmask2) | (((a2 >> 6) & kmask1) << 4);
        for (int i = 0; i < 256 && b * 256 + i < K; ++i) {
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
            Out[(size_t)(b * 256 + i) * N + gid] = dl * (float)(q2 - (hbit ? 0 : 4));
        }
    }
}
)METAL";

static const std::string DEQUANT_Q4_K_SHADER_SOURCE = DEQUANT_F16_HELPER + R"METAL(
kernel void dequant_transpose_q4_k_kernel(
    constant const uint8_t* A [[buffer(0)]],
    device float* Out [[buffer(1)]],
    constant const int& N [[buffer(2)]],
    constant const int& K [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= N) return;
    int blocks = (K + 255) / 256;
    constant const uint8_t* row = A + (size_t)gid * blocks * 144;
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
        for (int i = 0; i < 256 && b * 256 + i < K; ++i) {
            int group = i / 64;
            int sub = (i % 64) / 32;
            int l = i % 32;
            uint8_t q4 = sub ? (qs[group * 32 + l] >> 4) : (qs[group * 32 + l] & 0xF);
            int h = group * 2 + sub;
            Out[(size_t)(b * 256 + i) * N + gid] = ((float)q4 * ds[h] - dm[h]);
        }
    }
}
)METAL";

static const std::string DEQUANT_Q5_K_SHADER_SOURCE = DEQUANT_F16_HELPER + R"METAL(
kernel void dequant_transpose_q5_k_kernel(
    constant const uint8_t* A [[buffer(0)]],
    device float* Out [[buffer(1)]],
    constant const int& N [[buffer(2)]],
    constant const int& K [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= N) return;
    int blocks = (K + 255) / 256;
    constant const uint8_t* row = A + (size_t)gid * blocks * 176;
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
        for (int i = 0; i < 256 && b * 256 + i < K; ++i) {
            int group = i / 64;
            int sub = (i % 64) / 32;
            int l = i % 32;
            uint8_t u = sub ? (2 << (2 * group)) : (1 << (2 * group));
            uint8_t q5 = (sub ? (qs[group * 32 + l] >> 4) : (qs[group * 32 + l] & 0xF))
                       + ((qh[l] & u) ? 16 : 0);
            int h = group * 2 + sub;
            Out[(size_t)(b * 256 + i) * N + gid] = ((float)q5 * ds[h] - dm[h]);
        }
    }
}
)METAL";

static const std::string DEQUANT_Q6_K_SHADER_SOURCE = DEQUANT_F16_HELPER + R"METAL(
kernel void dequant_transpose_q6_k_kernel(
    constant const uint8_t* A [[buffer(0)]],
    device float* Out [[buffer(1)]],
    constant const int& N [[buffer(2)]],
    constant const int& K [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= N) return;
    int blocks = (K + 255) / 256;
    constant const uint8_t* row = A + (size_t)gid * blocks * 210;
    for (int b = 0; b < blocks; ++b) {
        constant const uint8_t* blk = row + b * 210;
        constant const uint8_t* ql = blk;
        constant const uint8_t* qh = blk + 128;
        constant const int8_t* scales = (constant const int8_t*)(blk + 192);
        float d = f16_to_float((uint16_t)blk[208] | ((uint16_t)blk[209] << 8));
        for (int i = 0; i < 256 && b * 256 + i < K; ++i) {
            int super = i / 128;
            int pos = i % 128;
            int group = pos / 32;
            int l = pos % 32;
            int is = l / 16;
            uint8_t qlb = ql[super * 64 + l + ((group & 1) ? 32 : 0)];
            uint8_t lo = (group < 2) ? (qlb & 0xF) : (qlb >> 4);
            uint8_t hi = (qh[super * 32 + l] >> (group * 2)) & 3;
            int q6 = (int)(lo | (hi << 4)) - 32;
            Out[(size_t)(b * 256 + i) * N + gid] = d * (float)scales[super * 8 + group * 2 + is] * (float)q6;
        }
    }
}
)METAL";

// No f16 helper: Q8_K's super-block scale is a plain f32.
static const char* DEQUANT_Q8_K_SHADER_SOURCE = R"METAL(
#include <metal_stdlib>
using namespace metal;

kernel void dequant_transpose_q8_k_kernel(
    constant const uint8_t* A [[buffer(0)]],
    device float* Out [[buffer(1)]],
    constant const int& N [[buffer(2)]],
    constant const int& K [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= N) return;
    int blocks = (K + 255) / 256;
    constant const uint8_t* row = A + (size_t)gid * blocks * 292;
    for (int b = 0; b < blocks; ++b) {
        constant const uint8_t* blk = row + b * 292;
        uint32_t dbits = (uint32_t)blk[0] | ((uint32_t)blk[1] << 8)
                       | ((uint32_t)blk[2] << 16) | ((uint32_t)blk[3] << 24);
        float d = as_type<float>(dbits);
        constant const int8_t* qs = (constant const int8_t*)(blk + 4);
        for (int i = 0; i < 256 && b * 256 + i < K; ++i) {
            Out[(size_t)(b * 256 + i) * N + gid] = d * (float)qs[i];
        }
    }
}
)METAL";

// FP8 E5M2: 1:1 MSL port of CPU fp8_e5m2_to_float (quant_block.cpp) — the
// bit-exact version (ldexp-based; inf/nan on exp==31), NOT the GEMV kernel's
// pow()/±1e38 variant.
static const char* DEQUANT_FP8_E5M2_SHADER_SOURCE = R"METAL(
#include <metal_stdlib>
using namespace metal;

static inline float fp8_e5m2_to_float(uint8_t b) {
    uint32_t sign = (b >> 7) & 0x1u;
    uint32_t exp = (b >> 2) & 0x1Fu;
    uint32_t mant = b & 0x3u;
    float v;
    if (exp == 0u) {
        v = (mant == 0u) ? ((sign != 0u) ? -0.0f : 0.0f) : ldexp((float)mant, -16);
    } else if (exp == 31u) {
        v = (mant != 0u) ? NAN : ((sign != 0u) ? -INFINITY : INFINITY);
    } else {
        v = ldexp(1.0f + (float)mant / 4.0f, (int)exp - 15);
    }
    if (sign != 0u && !isnan(v)) v = -v;
    return v;
}

kernel void dequant_transpose_fp8_e5m2_kernel(
    constant const uint8_t* A [[buffer(0)]],
    device float* Out [[buffer(1)]],
    constant const int& N [[buffer(2)]],
    constant const int& K [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= N) return;
    constant const uint8_t* row = A + (size_t)gid * K;
    for (int i = 0; i < K; ++i) {
        Out[(size_t)i * N + gid] = fp8_e5m2_to_float(row[i]);
    }
}
)METAL";

// IQ family: same lookup-tables buffer (buffer(1)) as the IQ GEMV kernels;
// Out/N/K shift to buffers (2)/(3)/(4).
static const std::string DEQUANT_IQ2_XXS_SHADER_SOURCE = IQ_PROLOG + R"METAL(
kernel void dequant_transpose_iq2xxs_kernel(
    constant const uint8_t* A [[buffer(0)]],
    constant const uint8_t* grids [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const int& N [[buffer(3)]],
    constant const int& K [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= N) return;
    constant const uint64_t* g64 = (constant const uint64_t*)grids;
    int blocks = (K + 255) / 256;
    constant const uint8_t* row = A + (size_t)gid * blocks * 66;
    for (int b = 0; b < blocks; ++b) {
        constant const uint8_t* blk = row + b * 66;
        float d = f16_to_float((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
        for (int i = 0; i < 256 && b * 256 + i < K; ++i) {
            int ib32 = i / 32, pos = i % 32, l = pos / 8, j = pos % 8;
            int base = 2 + 8 * ib32;
            uint32_t a1 = (uint32_t)blk[base + 4] | ((uint32_t)blk[base + 5] << 8)
                        | ((uint32_t)blk[base + 6] << 16) | ((uint32_t)blk[base + 7] << 24);
            float db = d * (0.5f + (float)(a1 >> 28)) * 0.25f;
            uint8_t gv = (uint8_t)((g64[OFF_IQ2XXS_U64 + blk[base + l]] >> (8u * (uint)j)) & 0xFFu);
            uint8_t signs = grids[OFF_KSIGNS_U8 + ((a1 >> (7 * l)) & 127)];
            float sg = (signs & grids[OFF_KMASK_U8 + j]) ? -1.0f : 1.0f;
            Out[(size_t)(b * 256 + i) * N + gid] = db * (float)gv * sg;
        }
    }
}
)METAL";

static const std::string DEQUANT_IQ2_XS_SHADER_SOURCE = IQ_PROLOG + R"METAL(
kernel void dequant_transpose_iq2xs_kernel(
    constant const uint8_t* A [[buffer(0)]],
    constant const uint8_t* grids [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const int& N [[buffer(3)]],
    constant const int& K [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= N) return;
    constant const uint64_t* g64 = (constant const uint64_t*)grids;
    int blocks = (K + 255) / 256;
    constant const uint8_t* row = A + (size_t)gid * blocks * 74;
    for (int b = 0; b < blocks; ++b) {
        constant const uint8_t* blk = row + b * 74;
        float d = f16_to_float((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
        for (int i = 0; i < 256 && b * 256 + i < K; ++i) {
            int ib32 = i / 32, pos = i % 32, l = pos / 8, j = pos % 8;
            uint8_t sc = blk[66 + ib32];
            float db = d * (0.5f + (float)(l / 2 ? (sc >> 4) : (sc & 0xF))) * 0.25f;
            uint16_t u = (uint16_t)(blk[2 + 8 * ib32 + 2 * l] | (blk[2 + 8 * ib32 + 2 * l + 1] << 8));
            uint8_t gv = (uint8_t)((g64[OFF_IQ2XS_U64 + (u & 511)] >> (8u * (uint)j)) & 0xFFu);
            uint8_t signs = grids[OFF_KSIGNS_U8 + (u >> 9)];
            float sg = (signs & grids[OFF_KMASK_U8 + j]) ? -1.0f : 1.0f;
            Out[(size_t)(b * 256 + i) * N + gid] = db * (float)gv * sg;
        }
    }
}
)METAL";

static const std::string DEQUANT_IQ2_S_SHADER_SOURCE = IQ_PROLOG + R"METAL(
kernel void dequant_transpose_iq2s_kernel(
    constant const uint8_t* A [[buffer(0)]],
    constant const uint8_t* grids [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const int& N [[buffer(3)]],
    constant const int& K [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= N) return;
    constant const uint64_t* g64 = (constant const uint64_t*)grids;
    int blocks = (K + 255) / 256;
    constant const uint8_t* row = A + (size_t)gid * blocks * 82;
    for (int b = 0; b < blocks; ++b) {
        constant const uint8_t* blk = row + b * 82;
        float d = f16_to_float((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
        for (int i = 0; i < 256 && b * 256 + i < K; ++i) {
            int ib32 = i / 32, pos = i % 32, l = pos / 8, j = pos % 8;
            uint8_t sc = blk[74 + ib32];
            float dl = d * (0.5f + (float)(l / 2 ? (sc >> 4) : (sc & 0xF))) * 0.25f;
            uint8_t qsb = blk[2 + 4 * ib32 + l];
            uint8_t qhb = blk[66 + ib32];
            uint16_t grid_idx = (uint16_t)(qsb | (((uint32_t)qhb << (8 - 2 * l)) & 0x300u));
            uint8_t gv = grids[OFF_IQ2S_U64 * 8u + 8u * (uint)grid_idx + (uint)j];
            uint8_t signs = blk[34 + 4 * ib32 + l];
            float sg = (signs & grids[OFF_KMASK_U8 + j]) ? -1.0f : 1.0f;
            Out[(size_t)(b * 256 + i) * N + gid] = dl * (float)gv * sg;
        }
    }
}
)METAL";

static const std::string DEQUANT_IQ3_XXS_SHADER_SOURCE = IQ_PROLOG + R"METAL(
kernel void dequant_transpose_iq3xxs_kernel(
    constant const uint8_t* A [[buffer(0)]],
    constant const uint8_t* grids [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const int& N [[buffer(3)]],
    constant const int& K [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= N) return;
    constant const uint32_t* g32 = (constant const uint32_t*)grids;
    int blocks = (K + 255) / 256;
    constant const uint8_t* row = A + (size_t)gid * blocks * 98;
    for (int b = 0; b < blocks; ++b) {
        constant const uint8_t* blk = row + b * 98;
        float d = f16_to_float((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
        for (int i = 0; i < 256 && b * 256 + i < K; ++i) {
            int ib32 = i / 32, pos = i % 32, l = pos / 8, j = pos % 8;
            uint32_t aux = (uint32_t)blk[66 + 4 * ib32] | ((uint32_t)blk[67 + 4 * ib32] << 8)
                          | ((uint32_t)blk[68 + 4 * ib32] << 16) | ((uint32_t)blk[69 + 4 * ib32] << 24);
            float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
            uint8_t sel = blk[2 + 8 * ib32 + 2 * l + (j >= 4 ? 1 : 0)];
            uint8_t gv = (uint8_t)((g32[OFF_IQ3XXS_U32 + sel] >> (8u * (uint)(j & 3))) & 0xFFu);
            uint8_t signs = grids[OFF_KSIGNS_U8 + ((aux >> (7 * l)) & 127)];
            float sg = (signs & grids[OFF_KMASK_U8 + j]) ? -1.0f : 1.0f;
            Out[(size_t)(b * 256 + i) * N + gid] = db * (float)gv * sg;
        }
    }
}
)METAL";

static const std::string DEQUANT_IQ3_S_SHADER_SOURCE = IQ_PROLOG + R"METAL(
kernel void dequant_transpose_iq3s_kernel(
    constant const uint8_t* A [[buffer(0)]],
    constant const uint8_t* grids [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const int& N [[buffer(3)]],
    constant const int& K [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= N) return;
    constant const uint32_t* g32 = (constant const uint32_t*)grids;
    int blocks = (K + 255) / 256;
    constant const uint8_t* row = A + (size_t)gid * blocks * 110;
    for (int b = 0; b < blocks; ++b) {
        constant const uint8_t* blk = row + b * 110;
        float d = f16_to_float((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
        for (int i = 0; i < 256 && b * 256 + i < K; ++i) {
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
            Out[(size_t)(b * 256 + i) * N + gid] = db * (float)gv * sg;
        }
    }
}
)METAL";

static const std::string DEQUANT_IQ1_S_SHADER_SOURCE = IQ_PROLOG + R"METAL(
kernel void dequant_transpose_iq1s_kernel(
    constant const uint8_t* A [[buffer(0)]],
    constant const uint8_t* grids [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const int& N [[buffer(3)]],
    constant const int& K [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= N) return;
    constant const uint64_t* g64 = (constant const uint64_t*)grids;
    int blocks = (K + 255) / 256;
    constant const uint8_t* row = A + (size_t)gid * blocks * 50;
    for (int b = 0; b < blocks; ++b) {
        constant const uint8_t* blk = row + b * 50;
        float d = f16_to_float((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
        for (int i = 0; i < 256 && b * 256 + i < K; ++i) {
            int ib = i / 32, pos = i % 32, l = pos / 8, j = pos % 8;
            uint16_t qh = (uint16_t)blk[34 + 2 * ib] | ((uint16_t)blk[35 + 2 * ib] << 8);
            float dl = d * (2.0f * (float)((qh >> 12) & 7) + 1.0f);
            float delta = (qh & 0x8000) ? -0.125f : 0.125f;
            int idx = (int)blk[2 + 4 * ib + l] | (((qh >> (3 * l)) & 7) << 8);
            int8_t gv = (int8_t)((g64[OFF_IQ1S_U64 + idx] >> (8u * (uint)j)) & 0xFFu);
            Out[(size_t)(b * 256 + i) * N + gid] = dl * ((float)gv + delta);
        }
    }
}
)METAL";

static const std::string DEQUANT_IQ1_M_SHADER_SOURCE = IQ_PROLOG + R"METAL(
kernel void dequant_transpose_iq1m_kernel(
    constant const uint8_t* A [[buffer(0)]],
    constant const uint8_t* grids [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const int& N [[buffer(3)]],
    constant const int& K [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= N) return;
    constant const uint64_t* g64 = (constant const uint64_t*)grids;
    int blocks = (K + 255) / 256;
    constant const uint8_t* row = A + (size_t)gid * blocks * 56;
    for (int b = 0; b < blocks; ++b) {
        constant const uint8_t* blk = row + b * 56;
        for (int i = 0; i < 256 && b * 256 + i < K; ++i) {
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
            Out[(size_t)(b * 256 + i) * N + gid] = dl * ((float)gv + delta);
        }
    }
}
)METAL";

static const std::string DEQUANT_IQ4_NL_SHADER_SOURCE = IQ_PROLOG + R"METAL(
kernel void dequant_transpose_iq4nl_kernel(
    constant const uint8_t* A [[buffer(0)]],
    constant const uint8_t* grids [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const int& N [[buffer(3)]],
    constant const int& K [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= N) return;
    int blocks = (K + 31) / 32;
    constant const uint8_t* row = A + (size_t)gid * blocks * 18;
    for (int b = 0; b < blocks; ++b) {
        constant const uint8_t* blk = row + b * 18;
        float d = f16_to_float((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
        for (int i = 0; i < 32 && b * 32 + i < K; ++i) {
            int j = (i < 16) ? i : i - 16;
            uint8_t q = blk[2 + j];
            int idx = (i < 16) ? (q & 0xF) : (q >> 4);
            float gv = (float)((int8_t)grids[OFF_IQ4NL_I8 + idx]);
            Out[(size_t)(b * 32 + i) * N + gid] = d * gv;
        }
    }
}
)METAL";

static const std::string DEQUANT_IQ4_XS_SHADER_SOURCE = IQ_PROLOG + R"METAL(
kernel void dequant_transpose_iq4xs_kernel(
    constant const uint8_t* A [[buffer(0)]],
    constant const uint8_t* grids [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const int& N [[buffer(3)]],
    constant const int& K [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= N) return;
    int blocks = (K + 255) / 256;
    constant const uint8_t* row = A + (size_t)gid * blocks * 136;
    for (int b = 0; b < blocks; ++b) {
        constant const uint8_t* blk = row + b * 136;
        float d = f16_to_float((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
        uint16_t scales_h = (uint16_t)blk[2] | ((uint16_t)blk[3] << 8);
        for (int i = 0; i < 256 && b * 256 + i < K; ++i) {
            int ib = i / 32, pos = i % 32;
            uint8_t sl = blk[4 + ib / 2];
            int ls = ((sl >> (4 * (ib % 2))) & 0xF) | (((scales_h >> (2 * ib)) & 3) << 4);
            float dl = d * (float)(ls - 32);
            int j = pos < 16 ? pos : pos - 16;
            uint8_t q = blk[8 + 16 * ib + j];
            int idx = (pos < 16) ? (q & 0xF) : (q >> 4);
            float gv = (float)((int8_t)grids[OFF_IQ4NL_I8 + idx]);
            Out[(size_t)(b * 256 + i) * N + gid] = dl * gv;
        }
    }
}
)METAL";

// Q2_0: {f16 d; u8 qs[16]} 18B/64, 2-bit — 1:1 MSL port of the CPU dequant_element
// case (quant_block.cpp). Code grid: 00=-1, 01=0, 10=+1, 11=+2.
static const std::string DEQUANT_Q2_0_SHADER_SOURCE = DEQUANT_F16_HELPER + R"METAL(
kernel void dequant_transpose_q2_0_kernel(
    constant const uint8_t* A [[buffer(0)]],
    device float* Out [[buffer(1)]],
    constant const int& N [[buffer(2)]],
    constant const int& K [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= N) return;
    int blocks = (K + 63) / 64;
    constant const uint8_t* row = A + (size_t)gid * blocks * 18;
    for (int b = 0; b < blocks; ++b) {
        constant const uint8_t* blk = row + b * 18;
        float scale = f16_to_float((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
        for (int i = 0; i < 64 && b * 64 + i < K; ++i) {
            uint8_t q = (blk[2 + (i >> 2)] >> ((i & 3) * 2)) & 0x03;
            Out[(size_t)(b * 64 + i) * N + gid] = (float)((int)q - 1) * scale;
        }
    }
}
)METAL";

// NVFP4: 4 x 16-elem sub-blocks per 64-elem block, {u8 d[4]; u8 qs[32]} 36B/64.
// 1:1 MSL port of the CPU dequant_element case (ue4m3 decode + doubled E2M1 codebook).
static const char* DEQUANT_NVFP4_SHADER_SOURCE = R"METAL(
#include <metal_stdlib>
using namespace metal;

// Unsigned E4M3 (UE4M3) scale decode used by NVFP4: E4M3FN value * 0.5,
// matching tekom::ue4m3_to_float (quant_block.cpp).
static inline float ue4m3_to_float(uint8_t b) {
    if (b == 0u || b == 0x7Fu) return 0.0f;
    uint32_t exp = (b >> 3) & 0xFu;
    uint32_t man = b & 0x7u;
    float raw;
    if (exp == 0u) {
        raw = ldexp((float)man, -9);
    } else {
        raw = ldexp(1.0f + (float)man / 8.0f, (int)exp - 7);
    }
    return raw * 0.5f;
}

// Doubled OCP E2M1 codebook (kvalues = 2 * E2M1_float), 16 entries.
static inline float kvalues_fp4(uint32_t code) {
    switch (code & 0xFu) {
        case 0: return 0.0f;
        case 1: return 1.0f;
        case 2: return 2.0f;
        case 3: return 3.0f;
        case 4: return 4.0f;
        case 5: return 6.0f;
        case 6: return 8.0f;
        case 7: return 12.0f;
        case 8: return 0.0f;
        case 9: return -1.0f;
        case 10: return -2.0f;
        case 11: return -3.0f;
        case 12: return -4.0f;
        case 13: return -6.0f;
        case 14: return -8.0f;
        case 15: return -12.0f;
    }
    return 0.0f;
}

kernel void dequant_transpose_nvfp4_kernel(
    constant const uint8_t* A [[buffer(0)]],
    device float* Out [[buffer(1)]],
    constant const int& N [[buffer(2)]],
    constant const int& K [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= N) return;
    int blocks = (K + 63) / 64;
    constant const uint8_t* row = A + (size_t)gid * blocks * 36;
    for (int b = 0; b < blocks; ++b) {
        constant const uint8_t* blk = row + b * 36;
        for (int i = 0; i < 64 && b * 64 + i < K; ++i) {
            int s = i / 16, r = i % 16;
            float d = ue4m3_to_float(blk[s]);
            uint8_t q = blk[4 + s * 8 + (r % 8)];
            uint32_t code = (r < 8) ? (q & 0x0Fu) : (q >> 4);
            Out[(size_t)(b * 64 + i) * N + gid] = kvalues_fp4(code) * d;
        }
    }
}
)METAL";

static const char* PAGED_ATTN_V1_SHADER_SOURCE = R"METAL(
#include <metal_stdlib>
using namespace metal;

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

    int batch_idx = total_tokens / seq_q;
    int seq_pos = total_tokens % seq_q;

    int context_len = context_lens[batch_idx];
    if (seq_pos >= context_len) return;

    int kv_head_idx = head_idx / (n_heads / n_kv_heads);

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

            thread float k_val[128];
            for (int d = 0; d < head_dim; d += tpb.x) {
                int d_idx = d + tid.x;
                if (d_idx < head_dim) {
                    k_val[d_idx] = K_cache[block_idx * n_kv_heads * head_dim * block_size +
                                          kv_head_idx * head_dim * block_size +
                                          d_idx * block_size + token_idx_in_block];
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

    float norm = 1.0f / l_i;
    for (int d = 0; d < head_dim; d += tpb.x) {
        int d_idx = d + tid.x;
        if (d_idx < head_dim) {
            Out[total_tokens * n_heads * head_dim + head_idx * head_dim + d_idx] = acc[d_idx] * norm;
        }
    }
}
)METAL";

// Decode paged attention over the llama_kv_cache_view's contiguous pools
// (Q2). One query token per slot at the tail of its context — the cache holds
// exactly the causal prefix, so the kernel attends to every cached token with
// no mask. K/V are FP32; per (block, offset, layer) the row base is
//   block * n_layers * n_kv_heads * head_dim * block_size
// + (offset * n_layers + layer) * n_kv_heads * head_dim
// and token t's (block, offset) come from the per-token tables, so the kernel
// stays correct across defragmentation and shared (refcounted) blocks.
// One threadgroup of 32 lanes per (slot, head); each lane owns the head_dim
// elements [lane + 32*i] (head_dim <= 128), the per-token score is a
// threadgroup reduction, and the softmax is the online (flash) variant.
static const char* PAGED_ATTN_V2_SHADER_SOURCE = R"METAL(
#include <metal_stdlib>
using namespace metal;

kernel void paged_attention_v2(
    constant const float* Q [[buffer(0)]],          // [slot][head][dim]
    constant const float* K_pool [[buffer(1)]],     // full contiguous key pool
    constant const float* V_pool [[buffer(2)]],     // full contiguous value pool
    device float* Out [[buffer(3)]],
    constant const int32_t* block_tables [[buffer(4)]],  // [slot][token] -> block (-1 = empty)
    constant const int32_t* block_offsets [[buffer(5)]], // [slot][token] -> in-block offset
    constant const int32_t* context_lens [[buffer(6)]],  // [slot]
    constant const int& n_slots [[buffer(7)]],
    constant const int& n_heads [[buffer(8)]],
    constant const int& n_kv_heads [[buffer(9)]],
    constant const int& head_dim [[buffer(10)]],
    constant const int& block_size [[buffer(11)]],
    constant const int& max_tokens [[buffer(12)]],
    constant const int& n_layers [[buffer(13)]],
    constant const int& layer [[buffer(14)]],
    constant const float& scale [[buffer(15)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    int slot = gid.x;
    int head_idx = gid.y;
    if (slot >= n_slots || head_idx >= n_heads) return;
    int lane = tid.x;
    if (lane >= 32) return;

    int context_len = context_lens[slot];
    // GQA by division: correct for MHA (n_kv_heads == n_heads) and GQA.
    int kv_head = head_idx / (n_heads / n_kv_heads);

    int base_q = slot * n_heads * head_dim + head_idx * head_dim;
    if (context_len <= 0) {
        for (int i = 0; i < 4; ++i) {
            int d = lane + 32 * i;
            if (d < head_dim) Out[base_q + d] = 0.0f;
        }
        return;
    }

    float q_frag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = 0; i < 4; ++i) {
        int d = lane + 32 * i;
        if (d < head_dim) q_frag[i] = Q[base_q + d];
    }

    long kv_block_elems = (long)n_layers * n_kv_heads * head_dim * block_size;
    long kv_tok_layer = (long)n_kv_heads * head_dim;

    float m_i = -3.4028235e+38f;
    float l_i = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    threadgroup float tg[32];
    for (int t = 0; t < context_len; ++t) {
        int block_idx = block_tables[slot * max_tokens + t];
        if (block_idx < 0) break;
        int off = block_offsets[slot * max_tokens + t];
        long base = (long)block_idx * kv_block_elems +
                    ((long)off * n_layers + layer) * kv_tok_layer +
                    (long)kv_head * head_dim;

        float dot = 0.0f;
        for (int i = 0; i < 4; ++i) {
            int d = lane + 32 * i;
            if (d < head_dim) dot += q_frag[i] * K_pool[base + d];
        }
        tg[lane] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0) {
            float s = 0.0f;
            for (int j = 0; j < 32; ++j) s += tg[j];
            tg[0] = s * scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float score = tg[0];

        // Both exponents are relative to the running max (<= 0): raw
        // exp(score) overflows at score > ~88 and, even short of that,
        // dividing two ~exp(max) accumulators in fp32 loses significance.
        float m_new = max(m_i, score);
        float exp_diff = exp(m_i - m_new);
        float exp_score = exp(score - m_new);
        l_i = l_i * exp_diff + exp_score;
        m_i = m_new;

        for (int i = 0; i < 4; ++i) {
            int d = lane + 32 * i;
            if (d < head_dim) {
                float v_val = V_pool[base + d];
                acc[i] = acc[i] * exp_diff + exp_score * v_val;
            }
        }
    }

    float norm = 1.0f / l_i;
    for (int i = 0; i < 4; ++i) {
        int d = lane + 32 * i;
        if (d < head_dim) Out[base_q + d] = acc[i] * norm;
    }
}
)METAL";

// ============================================================================
// MetalCommandQueue — RAII wrapper around id<MTLCommandQueue>.
// ============================================================================
class MetalCommandQueue {
public:
    explicit MetalCommandQueue(id<MTLDevice> device)
        : device_(device)
    {
        queue_ = [device newCommandQueue];
        if (!queue_) {
            @throw [NSException exceptionWithName:NSInternalInconsistencyException
                                           reason:@"Failed to create MTLCommandQueue"
                                         userInfo:nil];
        }
    }

    ~MetalCommandQueue() = default;

    MetalCommandQueue(const MetalCommandQueue&) = delete;
    MetalCommandQueue& operator=(const MetalCommandQueue&) = delete;

    id<MTLCommandQueue> get() const noexcept { return queue_; }
    id<MTLDevice> device() const noexcept { return device_; }

private:
    id<MTLDevice> device_;
    id<MTLCommandQueue> queue_;
};

// ============================================================================
// MetalMemoryAllocator — IMemoryAllocator backed by MTLBuffer (shared memory).
// ============================================================================
class MetalMemoryAllocator : public IMemoryAllocator {
public:
    explicit MetalMemoryAllocator(id<MTLDevice> device)
        : device_(device)
    {
        // Optional lifetime cap on allocated bytes (env override, bytes) — the
        // watcher kills the process on system pressure, but this gives the
        // allocator itself a clean failure mode. Never set: unlimited.
        const char* env = std::getenv("TEKOM_METAL_MAX_ALLOC");
        if (env && *env) {
            try {
                max_alloc_bytes_ = std::stoull(env);
            } catch (...) {
                std::cerr << "[MetalMemoryAllocator] ignoring malformed TEKOM_METAL_MAX_ALLOC: "
                          << env << std::endl;
            }
        }
    }

    ~MetalMemoryAllocator() override = default;

    void* allocate(size_t size_bytes) override {
        if (size_bytes == 0) return nullptr;

        @autoreleasepool {
            id<MTLBuffer> buffer = nil;
            void* ptr = nullptr;
            // First choice: a pooled buffer of exactly this size. Reusing the
            // same MTLBuffer keeps the driver's per-buffer graphics backing
            // store to one region instead of minting a fresh unreclaimable one
            // every allocate (the source of the per-token GPU memory growth).
            {
                std::lock_guard<std::mutex> lock(mutex_);
                auto fl = free_list_.find(size_bytes);
                if (fl != free_list_.end() && !fl->second.empty()) {
                    buffer = fl->second.back();
                    fl->second.pop_back();
                    ptr = [buffer contents];
                }
            }
            if (!buffer) {
                if (max_alloc_bytes_ != 0 && live_bytes_ + size_bytes > max_alloc_bytes_) {
                    std::cerr << "[MetalMemoryAllocator] max allocation reached: "
                              << live_bytes_ << " + " << size_bytes
                              << " > " << max_alloc_bytes_ << " bytes" << std::endl;
                    throw std::bad_alloc();
                }
                buffer = [device_ newBufferWithLength:size_bytes
                                             options:MTLResourceStorageModeShared];
                if (!buffer) {
                    throw std::bad_alloc();
                }
                live_bytes_ += size_bytes;
                ptr = [buffer contents];
            }
            // A pooled buffer holds its previous user's bytes, but a fresh
            // newBufferWithLength is zero-filled; zero either way so callers
            // can rely on allocate_scratch returning zeroed memory (the flash
            // kernel +=-accumulates into its output, transformer_executor.cpp).
            memset(ptr, 0, size_bytes);
            // Lock like free() does: buffers_ is shared state and load can
            // run concurrently with teardown.
            {
                std::lock_guard<std::mutex> lock(mutex_);
                buffers_[ptr] = buffer;
            }

            return ptr;
        }
    }

    void free(void* ptr) override {
        if (!ptr) return;

        std::lock_guard<std::mutex> lock(mutex_);
        auto it = buffers_.find(ptr);
        if (it != buffers_.end()) {
            // Pool the buffer (don't release it) so the next same-size
            // allocate reuses the same MTLBuffer and its single driver
            // graphics region. `buffer` holds the strong ref in the pool.
            id<MTLBuffer> buffer = it->second;
            buffers_.erase(it);
            free_list_[[buffer length]].push_back(buffer);
        }
    }

    // The MTLBuffer whose contents are `ptr`, or nil. Lets MetalBackend
    // dispatch straight against allocator-owned memory with no copy.
    id<MTLBuffer> find_buffer(const void* ptr) {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = buffers_.find(const_cast<void*>(ptr));
        return it != buffers_.end() ? it->second : nil;
    }

    std::string get_device_id() const override {
        return "metal:gpu";
    }

private:
    id<MTLDevice> device_;
    std::mutex mutex_;
    std::map<void*, id<MTLBuffer>> buffers_;
    size_t max_alloc_bytes_ = 0;  // 0 = unlimited
    size_t live_bytes_ = 0;       // total bytes ever allocated (pool retained)
    // Free-list pool keyed by byte length: a released buffer is kept here (not
    // released) so the next same-size allocate reuses the same MTLBuffer. Each
    // GPU-touched MTLBuffer otherwise leaves an unreclaimable driver graphics
    // region, so recycling keeps that count bounded by the distinct scratch
    // sizes instead of growing every token.
    std::unordered_map<size_t, std::vector<id<MTLBuffer>>> free_list_;
};

// ============================================================================
// MetalBackend
// ============================================================================

MetalBackend::MetalBackend() {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device) {
        std::cerr << "[MetalBackend] No Metal device found. Falling back to CPU."
                  << std::endl;
        return;
    }

    command_queue_ = std::make_unique<MetalCommandQueue>(device);
    allocator_ = std::make_shared<MetalMemoryAllocator>(device);

}

MetalBackend::~MetalBackend() {
    // Clean up pipeline cache
    std::lock_guard<std::mutex> lock(pipeline_mutex_);
    // ARC: each cache entry holds the +1 taken via __bridge_retained in
    // compile_pipeline; transfer ownership to ARC and let it release once
    // (pre-ARC this was an explicit [release], which ARC forbids).
    for (auto& pair : pipeline_cache_) {
        id<MTLComputePipelineState> p =
            (__bridge_transfer id<MTLComputePipelineState>)pair.second;
        (void)p;  // released at end of iteration
    }
    pipeline_cache_.clear();

    // Defensive: a scope left open at destruction would leak its command
    // buffers' retained refs. The executor always closes scopes before the
    // backend goes away, so this only ever waits for an unmatched begin.
    end_gpu_scope();
}

IMemoryAllocator* MetalBackend::allocator() {
    // nullptr when no Metal device was found — callers fall back to a host
    // allocator in that case.
    return allocator_.get();
}

// In-scope noCopy wrap cache, keyed by (host ptr, length), per thread.
// While a gpu scope is open, creating a fresh noCopy mapping of an address
// whose in-scope command buffer is still in flight detaches from the live
// memory on this OS — the driver snapshots the region at wrap time instead
// of mapping it live, and the mapping is only reconciled with the live
// memory again once the in-flight work completes. Two observed failure
// modes: (1) a kernel reading through the fresh mapping sees the pre-write
// bytes (repro: two deferred buffers on one in-order queue, the second
// wrapping the first's output reads the pre-write value ~500/500); (2) a
// kernel writing through it lands in the snapshot, so a later in-scope read
// of the SAME memory through the original (owned) buffer sees a mix of
// stale and fresh bytes until the scope drains — measured as a 64-byte
// (16-float) head of an expert-MoE swiglu output row being replaced by the
// previous expert's value. Reusing the existing MTLBuffer object (owned-base
// fast path) or creating the wrap while the queue is idle (out-of-scope, or
// right after a drain) is always correct — so in-scope callers must not pass
// row sub-ranges of a buffer that in-scope dispatches are still writing,
// and the executor keeps such row loops out of scopes. Inside a scope every
// (ptr, len) is wrapped exactly once and the mapping is reused; begin_gpu_
// scope clears the cache, end_gpu_scope waits for all committed buffers and
// then releases it. GPU submission is single-threaded per process in
// practice; thread_local keeps a hypothetical second backend on another
// thread from sharing the cache.
// ponytail: linear scan over the vector — a scope wraps at most a few dozen
// distinct buffers, so this is a few comparisons per dispatch.
struct ScopeWrap { const void* ptr; size_t len; void* buffer; };
static std::vector<ScopeWrap>& scope_wraps() {
    static thread_local std::vector<ScopeWrap> wraps;
    return wraps;
}

// Wrap a CPU pointer as an MTLBuffer for a dispatch. Fast path: ptr is the
// base of a buffer `allocator` owns (it keeps the objects) — reuse the object,
// zero copy. Slow path: foreign CPU memory (std::vector scratch, test
// buffers) — newBufferWithBytesNoCopy over it (unified memory: the GPU
// reads/writes the caller's bytes directly). A plain copy buffer is the
// fallback when ptr is not 16-byte aligned (the alignment noCopy requires);
// that buffer's contents() differs from ptr, so dispatches memcpy the output
// back only in that case. All dispatches wait until completion before
// returning, so the transient buffers this hands out never outlive their
// caller's memory — except inside a gpu scope (in_scope), where the noCopy
// buffer is additionally cached until end_gpu_scope (see scope_wraps);
// the scope caller contract already requires the memory to outlive the scope.
// The copy fallback is never cached: it snapshots host memory at wrap time,
// which for an in-scope input is only correct after the producing dispatch
// has drained; all in-practice scratch is malloc-aligned, so this path is
// effectively out-of-scope.
// ponytail: exact-base lookup only — a sub-range pointer into an allocator-
// owned buffer would take the noCopy path and alias the parent buffer. No
// dispatch passes sub-ranges today; add offset-aware lookup if one does.
static id<MTLBuffer> wrap_buffer(id<MTLDevice> device, const void* ptr, size_t len,
                                 MetalMemoryAllocator* allocator, bool in_scope) {
    if (allocator) {
        id<MTLBuffer> owned = allocator->find_buffer(ptr);
        if (owned) return owned;
    }
    if (ptr && (reinterpret_cast<uintptr_t>(ptr) % 16) == 0) {
        if (in_scope) {
            for (const ScopeWrap& w : scope_wraps()) {
                if (w.ptr == ptr && w.len == len) return (__bridge id<MTLBuffer>)w.buffer;
            }
        }
        // No-op deallocator: the buffer is transient (the dispatch waits for
        // completion before returning, or the gpu scope releases it) and the
        // memory is owned by the caller.
        void (^no_op_deallocator)(void*, NSUInteger) = ^(void* p, NSUInteger l) {
            (void)p; (void)l;
        };
        // Non-const: the GPU may write through the buffer (outputs land in
        // the caller's memory — that is the point of the zero-copy path).
        id<MTLBuffer> buffer = [device newBufferWithBytesNoCopy:const_cast<void*>(ptr)
                                                       length:len
                                                     options:MTLResourceStorageModeShared
                                                   deallocator:no_op_deallocator];
        if (in_scope) scope_wraps().push_back({ptr, len, (__bridge_retained void*)buffer});
        return buffer;
    }
    // Misaligned foreign pointer: a noCopy buffer is not allowed, so copy.
    // Callers detect this via contents() != ptr and memcpy outputs back.
    return [device newBufferWithBytes:ptr length:len options:MTLResourceStorageModeShared];
}

void MetalBackend::initialize_hardware() {
    if (!command_queue_) {
        std::cerr << "[MetalBackend] initialize_hardware: Backend not initialized." << std::endl;
        return;
    }

    // Compile all kernels. Each compiles independently: a failure logs the
    // MSL compiler message to stderr and leaves the key out of
    // pipeline_cache_, so the affected dispatch warns per call and the rest
    // of the kernels still work.
    struct KernelDef { const char* source; const char* function_name; const char* cache_key; };
    const KernelDef kernels[] = {
        {FLASH_ATTN_V2_SHADER_SOURCE, "flash_attention_v2", "flash_attention_v2"},
        {FLASH_ATTN_Q_SHADER_SOURCE.c_str(), "flash_attention_quant", "flash_attention_quant"},
        {PAGED_ATTN_V1_SHADER_SOURCE, "paged_attention_v1", "paged_attention_v1"},
        {PAGED_ATTN_V2_SHADER_SOURCE, "paged_attention_v2", "paged_attention_v2"},
        {FUSED_RMS_NORM_GEMV_SHADER_SOURCE, "fused_rms_norm_gemv", "fused_rms_norm_gemv"},
        {FUSED_ADD_SWIGLU_SHADER_SOURCE, "fused_add_swiglu", "fused_add_swiglu"},
        {ADD_SHADER_SOURCE, "add_kernel", "add"},
        {MUL_SHADER_SOURCE, "mul_kernel", "mul"},
        {FILL_SHADER_SOURCE, "fill_kernel", "fill"},
        {MATMUL_SHADER_SOURCE, "matmul_kernel", "matmul"},
        {MATMUL_CLAMPED_SHADER_SOURCE, "matmul_clamped_kernel", "matmul_clamped"},
        {RMS_NORM_SHADER_SOURCE, "rms_norm_kernel", "rms_norm"},
        {RMS_NORM_WITH_WEIGHTS_SHADER_SOURCE, "rms_norm_with_weights_kernel", "rms_norm_with_weights"},
        {SWIGLU_SHADER_SOURCE, "swiglu_kernel", "swiglu"},
        {SWIGLU_OAI_SHADER_SOURCE, "swiglu_oai_kernel", "swiglu_oai"},
        {YARN_ROPE_SHADER_SOURCE, "yarn_rope_kernel", "yarn_rope"},
        {GEMV_FP32_SHADER_SOURCE, "gemv_fp32_kernel", "gemv_fp32"},
        {GEMV_FP8_E5M2_SHADER_SOURCE, "gemv_fp8_e5m2_kernel", "gemv_fp8_e5m2"},
        {GEMV_Q8_0_RAW_SHADER_SOURCE, "gemv_q8_0_raw_kernel", "gemv_q8_0_raw"},
        {GEMV_Q4_0_RAW_SHADER_SOURCE, "gemv_q4_0_raw_kernel", "gemv_q4_0_raw"},
        {GEMV_Q4_K_SHADER_SOURCE, "gemv_q4_k_raw_kernel", "gemv_q4_k"},
        {GEMV_Q5_K_SHADER_SOURCE, "gemv_q5_k_raw_kernel", "gemv_q5_k"},
        {GEMV_Q6_K_SHADER_SOURCE, "gemv_q6_k_raw_kernel", "gemv_q6_k"},
        {GEMV_Q8_K_SHADER_SOURCE, "gemv_q8_k_raw_kernel", "gemv_q8_k"},
        {GEMV_Q2_K_SHADER_SOURCE, "gemv_q2_k_raw_kernel", "gemv_q2_k"},
        {GEMV_Q3_K_SHADER_SOURCE, "gemv_q3_k_raw_kernel", "gemv_q3_k"},
        {GEMV_Q4_1_SHADER_SOURCE, "gemv_q4_1_raw_kernel", "gemv_q4_1"},
        {GEMV_Q5_0_SHADER_SOURCE, "gemv_q5_0_raw_kernel", "gemv_q5_0"},
        {GEMV_Q5_1_SHADER_SOURCE, "gemv_q5_1_raw_kernel", "gemv_q5_1"},
        {GEMV_Q8_1_SHADER_SOURCE, "gemv_q8_1_raw_kernel", "gemv_q8_1"},
        {GEMV_IQ2_XXS_SHADER_SOURCE.c_str(), "gemv_iq2xxs_raw_kernel", "gemv_iq2xxs"},
        {GEMV_IQ2_XS_SHADER_SOURCE.c_str(), "gemv_iq2xs_raw_kernel", "gemv_iq2xs"},
        {GEMV_IQ2_S_SHADER_SOURCE.c_str(), "gemv_iq2s_raw_kernel", "gemv_iq2s"},
        {GEMV_IQ3_XXS_SHADER_SOURCE.c_str(), "gemv_iq3xxs_raw_kernel", "gemv_iq3xxs"},
        {GEMV_IQ3_S_SHADER_SOURCE.c_str(), "gemv_iq3s_raw_kernel", "gemv_iq3s"},
        {GEMV_IQ1_S_SHADER_SOURCE.c_str(), "gemv_iq1s_raw_kernel", "gemv_iq1s"},
        {GEMV_IQ1_M_SHADER_SOURCE.c_str(), "gemv_iq1m_raw_kernel", "gemv_iq1m"},
        {GEMV_IQ4_NL_SHADER_SOURCE.c_str(), "gemv_iq4nl_raw_kernel", "gemv_iq4nl"},
        {GEMV_IQ4_XS_SHADER_SOURCE.c_str(), "gemv_iq4xs_raw_kernel", "gemv_iq4xs"},
        {DEQUANT_Q4_0_SHADER_SOURCE.c_str(), "dequant_transpose_q4_0_kernel", "dequant_q4_0"},
        {DEQUANT_Q8_0_SHADER_SOURCE.c_str(), "dequant_transpose_q8_0_kernel", "dequant_q8_0"},
        {DEQUANT_FP8_E5M2_SHADER_SOURCE, "dequant_transpose_fp8_e5m2_kernel", "dequant_fp8_e5m2"},
        {DEQUANT_Q2_K_SHADER_SOURCE.c_str(), "dequant_transpose_q2_k_kernel", "dequant_q2_k"},
        {DEQUANT_Q3_K_SHADER_SOURCE.c_str(), "dequant_transpose_q3_k_kernel", "dequant_q3_k"},
        {DEQUANT_Q4_K_SHADER_SOURCE.c_str(), "dequant_transpose_q4_k_kernel", "dequant_q4_k"},
        {DEQUANT_Q5_K_SHADER_SOURCE.c_str(), "dequant_transpose_q5_k_kernel", "dequant_q5_k"},
        {DEQUANT_Q6_K_SHADER_SOURCE.c_str(), "dequant_transpose_q6_k_kernel", "dequant_q6_k"},
        {DEQUANT_Q8_K_SHADER_SOURCE, "dequant_transpose_q8_k_kernel", "dequant_q8_k"},
        {DEQUANT_Q4_1_SHADER_SOURCE.c_str(), "dequant_transpose_q4_1_kernel", "dequant_q4_1"},
        {DEQUANT_Q5_0_SHADER_SOURCE.c_str(), "dequant_transpose_q5_0_kernel", "dequant_q5_0"},
        {DEQUANT_Q5_1_SHADER_SOURCE.c_str(), "dequant_transpose_q5_1_kernel", "dequant_q5_1"},
        {DEQUANT_Q8_1_SHADER_SOURCE.c_str(), "dequant_transpose_q8_1_kernel", "dequant_q8_1"},
        {DEQUANT_IQ2_XXS_SHADER_SOURCE.c_str(), "dequant_transpose_iq2xxs_kernel", "dequant_iq2xxs"},
        {DEQUANT_IQ2_XS_SHADER_SOURCE.c_str(), "dequant_transpose_iq2xs_kernel", "dequant_iq2xs"},
        {DEQUANT_IQ2_S_SHADER_SOURCE.c_str(), "dequant_transpose_iq2s_kernel", "dequant_iq2s"},
        {DEQUANT_IQ3_XXS_SHADER_SOURCE.c_str(), "dequant_transpose_iq3xxs_kernel", "dequant_iq3xxs"},
        {DEQUANT_IQ3_S_SHADER_SOURCE.c_str(), "dequant_transpose_iq3s_kernel", "dequant_iq3s"},
        {DEQUANT_IQ1_S_SHADER_SOURCE.c_str(), "dequant_transpose_iq1s_kernel", "dequant_iq1s"},
        {DEQUANT_IQ1_M_SHADER_SOURCE.c_str(), "dequant_transpose_iq1m_kernel", "dequant_iq1m"},
        {DEQUANT_IQ4_NL_SHADER_SOURCE.c_str(), "dequant_transpose_iq4nl_kernel", "dequant_iq4nl"},
        {DEQUANT_IQ4_XS_SHADER_SOURCE.c_str(), "dequant_transpose_iq4xs_kernel", "dequant_iq4xs"},
        {DEQUANT_Q2_0_SHADER_SOURCE.c_str(), "dequant_transpose_q2_0_kernel", "dequant_q2_0"},
        {DEQUANT_NVFP4_SHADER_SOURCE, "dequant_transpose_nvfp4_kernel", "dequant_nvfp4"},
    };
    for (const auto& k : kernels) {
        compile_pipeline(k.source, k.function_name, k.cache_key);
    }
}

void MetalBackend::compile_pipeline(const char* source, const char* function_name,
                                    const char* cache_key) {
    if (!command_queue_) {
        return;
    }
    id<MTLDevice> device = command_queue_->device();

    NSError* error = nil;
    id<MTLLibrary> library = [device newLibraryWithSource:[NSString stringWithUTF8String:source]
                                                    options:nil
                                                      error:&error];
    if (!library) {
        std::cerr << "[MetalBackend] Failed to compile '" << cache_key << "' shader: "
                  << error.localizedDescription.UTF8String << std::endl;
        return;
    }

    id<MTLFunction> function = [library newFunctionWithName:[NSString stringWithUTF8String:function_name]];
    if (!function) {
        std::cerr << "[MetalBackend] Failed to get '" << function_name
                  << "' function for '" << cache_key << "' shader." << std::endl;
        return;
    }

    NSError* pipeline_error = nil;
    id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:function
                                                                                  error:&pipeline_error];
    if (!pipeline) {
        std::cerr << "[MetalBackend] Failed to create '" << cache_key << "' pipeline: "
                  << pipeline_error.localizedDescription.UTF8String << std::endl;
        return;
    }

    {
        std::lock_guard<std::mutex> lock(pipeline_mutex_);
        // The header keeps the cache as void* (pure C++), so the cache takes
        // an explicit +1 via __bridge_retained; ~MetalBackend releases each
        // entry once. A plain (void*) cast would leave the cache entry
        // dangling once the ARC-owned local `pipeline` is released at return.
        pipeline_cache_[cache_key] = (__bridge_retained void*)pipeline;
    }
}


void* MetalBackend::get_or_create_pipeline(const std::string& kernel_name) {
    std::lock_guard<std::mutex> lock(pipeline_mutex_);

    auto it = pipeline_cache_.find(kernel_name);
    if (it != pipeline_cache_.end()) {
        return it->second;
    }

    // Pipeline not found — this should not happen if initialize_hardware was called
    std::cerr << "[MetalBackend] Pipeline not found: " << kernel_name << std::endl;
    return nullptr;
}


void MetalBackend::dispatch_paged_attention_fp8(
    const float* q, const uint8_t* k_cache, const uint8_t* v_cache, float* out,
    const int32_t* block_tables, const int32_t* context_lens,
    int64_t batch_size, int64_t n_heads, int64_t n_kv_heads,
    int64_t head_dim, int64_t block_size, int64_t max_blocks_per_seq,
    float scale) {
    // TODO: Implement FP8 paged attention kernel
    std::cerr << "[MetalBackend] PagedAttention FP8 not yet implemented." << std::endl;
}

void MetalBackend::dispatch_paged_attention_int8(
    const float* q, const int8_t* k_cache, const int8_t* v_cache,
    const float* k_scales, const float* v_scales, float* out,
    const int32_t* block_tables, const int32_t* context_lens,
    int64_t batch_size, int64_t n_heads, int64_t n_kv_heads,
    int64_t head_dim, int64_t block_size, int64_t max_blocks_per_seq,
    float scale) {
    // TODO: Implement INT8 paged attention kernel
    std::cerr << "[MetalBackend] PagedAttention INT8 not yet implemented." << std::endl;
}

void MetalBackend::dispatch_flash_attention(
    const float* q, const float* k, const float* v, float* out,
    int64_t batch_size, int64_t n_heads, int64_t n_kv_heads,
    int64_t seq_q, int64_t seq_k, int64_t head_dim,
    float scale, bool is_causal,
     const int32_t* positions, int64_t window, const float* sinks)
{
     if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] FlashAttention: Backend not initialized." << std::endl;
        return;
    }

    // Ensure pipelines are compiled
    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline("flash_attention_v2");
    if (!pipeline) {
        std::cerr << "[MetalBackend] FlashAttention: Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] FlashAttention: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] FlashAttention: Failed to create compute encoder." << std::endl;
        return;
    }

    // Flatten dimensions for kernel
    int64_t M = seq_q;
    int64_t N = seq_k;

    // Create MTLBuffers
    size_t q_size = M * n_heads * head_dim * sizeof(float);
    size_t k_size = N * n_kv_heads * head_dim * sizeof(float);
    size_t v_size = N * n_kv_heads * head_dim * sizeof(float);
     size_t out_size = M * n_heads * head_dim * sizeof(float);

      id<MTLDevice> device = command_queue_->device();
      id<MTLBuffer> q_buffer = wrap_buffer(device, q, q_size, allocator_.get(), scope_active_);
      id<MTLBuffer> k_buffer = wrap_buffer(device, k, k_size, allocator_.get(), scope_active_);
      id<MTLBuffer> v_buffer = wrap_buffer(device, v, v_size, allocator_.get(), scope_active_);
      id<MTLBuffer> out_buffer = wrap_buffer(device, out, out_size, allocator_.get(), scope_active_);

    // Set pipeline and encode
    [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
    [encoder setBuffer:q_buffer offset:0 atIndex:0];
    [encoder setBuffer:k_buffer offset:0 atIndex:1];
    [encoder setBuffer:v_buffer offset:0 atIndex:2];
    [encoder setBuffer:out_buffer offset:0 atIndex:3];

    // Set scalar parameters
    int m_int = (int)M;
    int n_int = (int)N;
    int head_dim_int = (int)head_dim;
    float scale_float = scale;
    bool causal_bool = is_causal;
    int batch_int = (int)batch_size;
    int heads_int = (int)n_heads;
    int kv_heads_int = (int)n_kv_heads;
    bool has_positions = (positions != nullptr);

    [encoder setBytes:&m_int length:sizeof(int) atIndex:4];
    [encoder setBytes:&n_int length:sizeof(int) atIndex:5];
    [encoder setBytes:&head_dim_int length:sizeof(int) atIndex:6];
    [encoder setBytes:&scale_float length:sizeof(float) atIndex:7];
    [encoder setBytes:&causal_bool length:sizeof(bool) atIndex:8];
    [encoder setBytes:&heads_int length:sizeof(int) atIndex:9];
    [encoder setBytes:&kv_heads_int length:sizeof(int) atIndex:10];
    [encoder setBytes:&batch_int length:sizeof(int) atIndex:11];
    [encoder setBytes:&has_positions length:sizeof(bool) atIndex:12];

    // Optional per-position causal mask (null -> logical positions j > i)
    id<MTLBuffer> pos_buffer = nullptr;
    if (positions) {
        size_t pos_size = (size_t)N * sizeof(int32_t);
        pos_buffer = wrap_buffer(device, positions, pos_size, allocator_.get(), scope_active_);
        [encoder setBuffer:pos_buffer offset:0 atIndex:13];
    } else {
        [encoder setBuffer:nullptr offset:0 atIndex:13];
    }

    // Sliding window + attention sinks (gpt-oss). window 0 / sinks null -> the
    // standard causal path (unused by every other arch).
    int window_int = (int)window;
    bool sinks_bool = (sinks != nullptr);
    [encoder setBytes:&window_int length:sizeof(int) atIndex:14];
    [encoder setBytes:&sinks_bool length:sizeof(bool) atIndex:15];
    if (sinks) {
        size_t sinks_size = (size_t)n_heads * sizeof(float);
        id<MTLBuffer> sinks_buffer = wrap_buffer(device, sinks, sinks_size, allocator_.get(), scope_active_);
        [encoder setBuffer:sinks_buffer offset:0 atIndex:16];
    } else {
        [encoder setBuffer:nullptr offset:0 atIndex:16];
    }

    // Threadgroup size; 1D grid with one thread per (batch, head) query row
     MTLSize threadgroup_size = MTLSizeMake(64, 1, 1);
     int64_t total_rows = (int64_t)batch_size * n_heads * M;
     MTLSize grid_size = MTLSizeMake((int)total_rows, 1, 1);

     [encoder dispatchThreads:grid_size threadsPerThreadgroup:threadgroup_size];

    [encoder endEncoding];
    [command_buffer commit];
    if (scope_active_) {
        pending_scope_buffers_.push_back((__bridge_retained void*)command_buffer);
    } else {
        [command_buffer waitUntilCompleted];
    }

    // Zero-copy (wrap_buffer): the kernel wrote the caller's buffer directly;
    // only the misaligned copy-fallback (contents() != out) needs a memcpy.
     if (out_buffer.contents != (const void*)out) {
         if (scope_active_) [command_buffer waitUntilCompleted];
         memcpy(out, (const float*)out_buffer.contents, out_size);
     }
}

// Map a KV cache type to the flash_attention_quant kernel's kv_code;
// throws on types the cache can never hold (the kernel covers the 8
// set_cache_type types only).
static int metal_kv_code(QuantType q) {
    switch (q) {
        case QuantType::FP32:  return 0;
        case QuantType::F16:   return 1;
        case QuantType::BF16:  return 2;
        case QuantType::Q8_0:  return 3;
        case QuantType::Q4_0:  return 4;
        case QuantType::Q5_0:  return 5;
        case QuantType::Q4_1:  return 6;
        case QuantType::Q5_1:  return 7;
        default: break;
    }
    throw std::runtime_error("dispatch_flash_attention_quant: unsupported KV type");
}

void MetalBackend::dispatch_flash_attention_quant(
    const float* q, const uint8_t* k_raw, const uint8_t* v_raw, float* out,
    QuantType kv_quant,
    int64_t batch_size, int64_t n_heads, int64_t n_kv_heads,
    int64_t seq_q, int64_t seq_k, int64_t head_dim,
    float scale, bool is_causal,
    const int32_t* positions)
{
    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] FlashAttentionQuant: Backend not initialized." << std::endl;
        return;
    }

    const int kv_code = metal_kv_code(kv_quant);  // throws if not a KV cache type
    const QuantLayout L = quant_layout(kv_quant);
    if (L.qk != 1 && head_dim % L.qk != 0) {
        throw std::runtime_error("dispatch_flash_attention_quant: head_dim " +
            std::to_string(head_dim) + " not divisible by qk " + std::to_string(L.qk));
    }

    // Ensure pipelines are compiled
    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline("flash_attention_quant");
    if (!pipeline) {
        std::cerr << "[MetalBackend] FlashAttentionQuant: Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] FlashAttentionQuant: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] FlashAttentionQuant: Failed to create compute encoder." << std::endl;
        return;
    }

    int64_t M = seq_q;
    int64_t N = seq_k;
    const int64_t kv_row_bytes = (L.qk == 1) ? head_dim * L.block_bytes
                                             : (head_dim / L.qk) * L.block_bytes;
    const int64_t row_stride = n_kv_heads * kv_row_bytes;

    size_t q_size = static_cast<size_t>(M) * static_cast<size_t>(n_heads) * static_cast<size_t>(head_dim) * sizeof(float);
    size_t k_size = static_cast<size_t>(N) * static_cast<size_t>(row_stride);
    size_t v_size = k_size;
    size_t out_size = q_size;

    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> q_buffer = wrap_buffer(device, q, q_size, allocator_.get(), scope_active_);
    id<MTLBuffer> k_buffer = wrap_buffer(device, k_raw, k_size, allocator_.get(), scope_active_);
    id<MTLBuffer> v_buffer = wrap_buffer(device, v_raw, v_size, allocator_.get(), scope_active_);
    id<MTLBuffer> out_buffer = wrap_buffer(device, out, out_size, allocator_.get(), scope_active_);

    [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
    [encoder setBuffer:q_buffer offset:0 atIndex:0];
    [encoder setBuffer:k_buffer offset:0 atIndex:1];
    [encoder setBuffer:v_buffer offset:0 atIndex:2];
    [encoder setBuffer:out_buffer offset:0 atIndex:3];

    int m_int = (int)M;
    int n_int = (int)N;
    int head_dim_int = (int)head_dim;
    float scale_float = scale;
    bool causal_bool = is_causal;
    int batch_int = (int)batch_size;
    int heads_int = (int)n_heads;
    int kv_heads_int = (int)n_kv_heads;
    bool has_positions = (positions != nullptr);
    int stride_int = (int)row_stride;
    int kv_row_int = (int)kv_row_bytes;
    int qk_int = L.qk;
    int block_bytes_int = L.block_bytes;

    [encoder setBytes:&m_int length:sizeof(int) atIndex:4];
    [encoder setBytes:&n_int length:sizeof(int) atIndex:5];
    [encoder setBytes:&head_dim_int length:sizeof(int) atIndex:6];
    [encoder setBytes:&scale_float length:sizeof(float) atIndex:7];
    [encoder setBytes:&causal_bool length:sizeof(bool) atIndex:8];
    [encoder setBytes:&heads_int length:sizeof(int) atIndex:9];
    [encoder setBytes:&kv_heads_int length:sizeof(int) atIndex:10];
    [encoder setBytes:&batch_int length:sizeof(int) atIndex:11];
    [encoder setBytes:&has_positions length:sizeof(bool) atIndex:12];

    // Optional per-position causal mask (null -> logical positions j > i)
    id<MTLBuffer> pos_buffer = nullptr;
    if (positions) {
        size_t pos_size = static_cast<size_t>(N) * sizeof(int32_t);
        pos_buffer = wrap_buffer(device, positions, pos_size, allocator_.get(), scope_active_);
        [encoder setBuffer:pos_buffer offset:0 atIndex:13];
    } else {
        [encoder setBuffer:nullptr offset:0 atIndex:13];
    }

    [encoder setBytes:&kv_code length:sizeof(int) atIndex:14];
    [encoder setBytes:&stride_int length:sizeof(int) atIndex:15];
    [encoder setBytes:&kv_row_int length:sizeof(int) atIndex:16];
    [encoder setBytes:&qk_int length:sizeof(int) atIndex:17];
    [encoder setBytes:&block_bytes_int length:sizeof(int) atIndex:18];

    // Threadgroup size; 1D grid with one thread per (batch, head) query row
    MTLSize threadgroup_size = MTLSizeMake(64, 1, 1);
    int64_t total_rows = (int64_t)batch_size * n_heads * M;
    MTLSize grid_size = MTLSizeMake((NSUInteger)total_rows, 1, 1);

    [encoder dispatchThreads:grid_size threadsPerThreadgroup:threadgroup_size];

    [encoder endEncoding];
    [command_buffer commit];
    if (scope_active_) {
        pending_scope_buffers_.push_back((__bridge_retained void*)command_buffer);
    } else {
        [command_buffer waitUntilCompleted];
    }

    // Zero-copy (wrap_buffer): the kernel wrote the caller's buffer directly;
    // only the misaligned copy-fallback (contents() != out) needs a memcpy.
    if (out_buffer.contents != (const void*)out) {
        if (scope_active_) [command_buffer waitUntilCompleted];
        memcpy(out, (const float*)out_buffer.contents, out_size);
    }
}

void MetalBackend::dispatch_paged_attention(
    const float* q, const float* k_cache, const float* v_cache, float* out,
    const int32_t* block_tables, const int32_t* context_lens,
    int64_t batch_size, int64_t n_heads, int64_t n_kv_heads,
    int64_t head_dim, int64_t block_size, int64_t max_blocks_per_seq,
    float scale)
{
    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] PagedAttention: Backend not initialized." << std::endl;
        return;
    }

    // Ensure pipelines are compiled
    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline("paged_attention_v1");
    if (!pipeline) {
        std::cerr << "[MetalBackend] PagedAttention: Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] PagedAttention: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] PagedAttention: Failed to create compute encoder." << std::endl;
        return;
    }

    // Create MTLBuffers
    size_t q_size = batch_size * n_heads * head_dim * sizeof(float);
    size_t k_cache_size = max_blocks_per_seq * n_kv_heads * head_dim * block_size * sizeof(float);
    size_t v_cache_size = max_blocks_per_seq * n_kv_heads * block_size * head_dim * sizeof(float);
    size_t out_size = batch_size * n_heads * head_dim * sizeof(float);
    size_t block_tables_size = batch_size * max_blocks_per_seq * sizeof(int32_t);
    size_t context_lens_size = batch_size * sizeof(int32_t);

    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> q_buffer = wrap_buffer(device, q, q_size, allocator_.get(), scope_active_);
    id<MTLBuffer> k_cache_buffer = wrap_buffer(device, k_cache, k_cache_size, allocator_.get(), scope_active_);
    id<MTLBuffer> v_cache_buffer = wrap_buffer(device, v_cache, v_cache_size, allocator_.get(), scope_active_);
    id<MTLBuffer> out_buffer = wrap_buffer(device, out, out_size, allocator_.get(), scope_active_);
    id<MTLBuffer> block_tables_buffer = wrap_buffer(device, block_tables, block_tables_size, allocator_.get(), scope_active_);
    id<MTLBuffer> context_lens_buffer = wrap_buffer(device, context_lens, context_lens_size, allocator_.get(), scope_active_);

    // Set pipeline and encode
    [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
    [encoder setBuffer:q_buffer offset:0 atIndex:0];
    [encoder setBuffer:k_cache_buffer offset:0 atIndex:1];
    [encoder setBuffer:v_cache_buffer offset:0 atIndex:2];
    [encoder setBuffer:out_buffer offset:0 atIndex:3];
    [encoder setBuffer:block_tables_buffer offset:0 atIndex:4];
    [encoder setBuffer:context_lens_buffer offset:0 atIndex:5];

    // Set scalar parameters
    int seq_q_int = (int)batch_size;  // Using batch_size as seq_q for simplicity
    int n_heads_int = (int)n_heads;
    int n_kv_heads_int = (int)n_kv_heads;
    int head_dim_int = (int)head_dim;
    int block_size_int = (int)block_size;
    int max_blocks_int = (int)max_blocks_per_seq;
    float scale_float = scale;

    [encoder setBytes:&seq_q_int length:sizeof(int) atIndex:6];
    [encoder setBytes:&n_heads_int length:sizeof(int) atIndex:7];
    [encoder setBytes:&n_kv_heads_int length:sizeof(int) atIndex:8];
    [encoder setBytes:&head_dim_int length:sizeof(int) atIndex:9];
    [encoder setBytes:&block_size_int length:sizeof(int) atIndex:10];
    [encoder setBytes:&max_blocks_int length:sizeof(int) atIndex:11];
    [encoder setBytes:&scale_float length:sizeof(float) atIndex:12];

    // Threadgroup size
    MTLSize threadgroup_size = MTLSizeMake(head_dim < 32 ? head_dim : 32, 1, 1);
    MTLSize grid_size = MTLSizeMake(batch_size, n_heads, 1);

    [encoder dispatchThreads:grid_size threadsPerThreadgroup:threadgroup_size];

    [encoder endEncoding];
    [command_buffer commit];
    if (scope_active_) {
        pending_scope_buffers_.push_back((__bridge_retained void*)command_buffer);
    } else {
        [command_buffer waitUntilCompleted];
    }

}

void MetalBackend::dispatch_paged_attention_cache(
    const float* q, const uint8_t* k_pool, const uint8_t* v_pool, float* out,
    const int32_t* block_tables, const int32_t* block_offsets,
    const int32_t* context_lens,
    int64_t n_slots, int64_t n_heads, int64_t n_kv_heads,
    int64_t head_dim, int64_t block_size, int64_t max_tokens,
    int64_t n_layers, int64_t layer, int64_t pool_blocks,
    float scale)
{
    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] PagedAttentionCache: Backend not initialized." << std::endl;
        return;
    }

    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline("paged_attention_v2");
    if (!pipeline) {
        std::cerr << "[MetalBackend] PagedAttentionCache: Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] PagedAttentionCache: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] PagedAttentionCache: Failed to create compute encoder." << std::endl;
        return;
    }

    // FP32 pool: pool_blocks * n_layers * n_kv_heads * head_dim * block_size
    // elements per pool (the view's kv_bytes_per_block() / sizeof(float)).
    const size_t q_size = static_cast<size_t>(n_slots) * static_cast<size_t>(n_heads) *
                          static_cast<size_t>(head_dim) * sizeof(float);
    const size_t pool_size = static_cast<size_t>(pool_blocks) * static_cast<size_t>(n_layers) *
                             static_cast<size_t>(n_kv_heads) * static_cast<size_t>(head_dim) *
                             static_cast<size_t>(block_size) * sizeof(float);
    const size_t table_size = static_cast<size_t>(n_slots) * static_cast<size_t>(max_tokens) *
                              sizeof(int32_t);
    const size_t lens_size = static_cast<size_t>(n_slots) * sizeof(int32_t);

    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> q_buffer = wrap_buffer(device, q, q_size, allocator_.get(), scope_active_);
    id<MTLBuffer> k_buffer = wrap_buffer(device, k_pool, pool_size, allocator_.get(), scope_active_);
    id<MTLBuffer> v_buffer = wrap_buffer(device, v_pool, pool_size, allocator_.get(), scope_active_);
    id<MTLBuffer> out_buffer = wrap_buffer(device, out, q_size, allocator_.get(), scope_active_);
    id<MTLBuffer> tables_buffer = wrap_buffer(device, block_tables, table_size, allocator_.get(), scope_active_);
    id<MTLBuffer> offsets_buffer = wrap_buffer(device, block_offsets, table_size, allocator_.get(), scope_active_);
    id<MTLBuffer> lens_buffer = wrap_buffer(device, context_lens, lens_size, allocator_.get(), scope_active_);

    [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
    [encoder setBuffer:q_buffer offset:0 atIndex:0];
    [encoder setBuffer:k_buffer offset:0 atIndex:1];
    [encoder setBuffer:v_buffer offset:0 atIndex:2];
    [encoder setBuffer:out_buffer offset:0 atIndex:3];
    [encoder setBuffer:tables_buffer offset:0 atIndex:4];
    [encoder setBuffer:offsets_buffer offset:0 atIndex:5];
    [encoder setBuffer:lens_buffer offset:0 atIndex:6];

    const int n_slots_i = (int)n_slots;
    const int n_heads_i = (int)n_heads;
    const int n_kv_heads_i = (int)n_kv_heads;
    const int head_dim_i = (int)head_dim;
    const int block_size_i = (int)block_size;
    const int max_tokens_i = (int)max_tokens;
    const int n_layers_i = (int)n_layers;
    const int layer_i = (int)layer;
    const float scale_f = scale;

    [encoder setBytes:&n_slots_i length:sizeof(int) atIndex:7];
    [encoder setBytes:&n_heads_i length:sizeof(int) atIndex:8];
    [encoder setBytes:&n_kv_heads_i length:sizeof(int) atIndex:9];
    [encoder setBytes:&head_dim_i length:sizeof(int) atIndex:10];
    [encoder setBytes:&block_size_i length:sizeof(int) atIndex:11];
    [encoder setBytes:&max_tokens_i length:sizeof(int) atIndex:12];
    [encoder setBytes:&n_layers_i length:sizeof(int) atIndex:13];
    [encoder setBytes:&layer_i length:sizeof(int) atIndex:14];
    [encoder setBytes:&scale_f length:sizeof(float) atIndex:15];

    // One 32-lane threadgroup per (slot, head) — the lanes cover head_dim,
    // so the threadgroup count IS (n_slots, n_heads). Use
    // dispatchThreadgroups (not dispatchThreads, which takes a thread count
    // that must be a multiple of the threadgroup: with n_slots = 1 nothing
    // would dispatch).
    MTLSize threadgroup_size = MTLSizeMake(32, 1, 1);
    MTLSize threadgroups = MTLSizeMake(n_slots, n_heads, 1);

    [encoder dispatchThreadgroups:threadgroups threadsPerThreadgroup:threadgroup_size];

    [encoder endEncoding];
    [command_buffer commit];
    if (scope_active_) {
        pending_scope_buffers_.push_back((__bridge_retained void*)command_buffer);
    } else {
        [command_buffer waitUntilCompleted];
    }
}

void MetalBackend::dispatch_fused_rms_norm_gemv(
    const float* x, const float* W, float* out,
    int64_t hidden_dim, int64_t out_dim, float eps)
{
    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] FusedRMSNormGEMV: Backend not initialized." << std::endl;
        return;
    }

    // Ensure pipelines are compiled
    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline("fused_rms_norm_gemv");
    if (!pipeline) {
        std::cerr << "[MetalBackend] FusedRMSNormGEMV: Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] FusedRMSNormGEMV: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] FusedRMSNormGEMV: Failed to create compute encoder." << std::endl;
        return;
    }

    // Create MTLBuffers
    size_t x_size = hidden_dim * sizeof(float);
    size_t w_size = out_dim * hidden_dim * sizeof(float);
    size_t out_size = out_dim * sizeof(float);

    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> x_buffer = wrap_buffer(device, x, x_size, allocator_.get(), scope_active_);
    id<MTLBuffer> w_buffer = wrap_buffer(device, W, w_size, allocator_.get(), scope_active_);
    id<MTLBuffer> out_buffer = wrap_buffer(device, out, out_size, allocator_.get(), scope_active_);

    // Set pipeline and encode
    [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
    [encoder setBuffer:x_buffer offset:0 atIndex:0];
    [encoder setBuffer:w_buffer offset:0 atIndex:1];
    [encoder setBuffer:out_buffer offset:0 atIndex:2];

    // Set scalar parameters
    int hidden_dim_int = (int)hidden_dim;
    int out_dim_int = (int)out_dim;
    float eps_float = eps;

    [encoder setBytes:&hidden_dim_int length:sizeof(int) atIndex:3];
    [encoder setBytes:&out_dim_int length:sizeof(int) atIndex:4];
    [encoder setBytes:&eps_float length:sizeof(float) atIndex:5];

    // Threadgroup size - total threads, not threadgroups
    MTLSize threadgroup_size = MTLSizeMake(64, 1, 1);
    MTLSize grid_size = MTLSizeMake(out_dim, 1, 1);  // Total threads

    [encoder dispatchThreads:grid_size threadsPerThreadgroup:threadgroup_size];

    [encoder endEncoding];
    [command_buffer commit];
    if (scope_active_) {
        pending_scope_buffers_.push_back((__bridge_retained void*)command_buffer);
    } else {
        [command_buffer waitUntilCompleted];
    }

    // Zero-copy (wrap_buffer): the kernel wrote the caller's buffer directly;
    // only the misaligned copy-fallback needs a memcpy back.
    if (out_buffer.contents != (const void*)out) {
        if (scope_active_) [command_buffer waitUntilCompleted];
        std::memcpy(out, (const float*)out_buffer.contents, out_size);
    }

}

void MetalBackend::dispatch_fused_add_swiglu(
    const float* x, const float* bias, const float* gate, float* out,
    int64_t hidden_dim)
{
    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] FusedAddSwiGLU: Backend not initialized." << std::endl;
        return;
    }

    // Ensure pipelines are compiled
    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline("fused_add_swiglu");
    if (!pipeline) {
        std::cerr << "[MetalBackend] FusedAddSwiGLU: Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] FusedAddSwiGLU: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] FusedAddSwiGLU: Failed to create compute encoder." << std::endl;
        return;
    }

    // Create MTLBuffers
    size_t x_size = hidden_dim * sizeof(float);
    size_t bias_size = hidden_dim * sizeof(float);
    size_t gate_size = hidden_dim * sizeof(float);
    size_t out_size = hidden_dim * sizeof(float);

    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> x_buffer = wrap_buffer(device, x, x_size, allocator_.get(), scope_active_);
    id<MTLBuffer> bias_buffer = bias ? wrap_buffer(device, bias, bias_size, allocator_.get(), scope_active_) : nil;
    id<MTLBuffer> gate_buffer = wrap_buffer(device, gate, gate_size, allocator_.get(), scope_active_);
    id<MTLBuffer> out_buffer = wrap_buffer(device, out, out_size, allocator_.get(), scope_active_);

    // Set pipeline and encode
    [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
    [encoder setBuffer:x_buffer offset:0 atIndex:0];
    [encoder setBuffer:bias_buffer offset:0 atIndex:1];
    [encoder setBuffer:gate_buffer offset:0 atIndex:2];
    [encoder setBuffer:out_buffer offset:0 atIndex:3];

    // Set scalar parameters
    int hidden_dim_int = (int)hidden_dim;
    [encoder setBytes:&hidden_dim_int length:sizeof(int) atIndex:4];

    // Threadgroup size
    MTLSize threadgroup_size = MTLSizeMake(64, 1, 1);
    MTLSize grid_size = MTLSizeMake(hidden_dim, 1, 1);  // Total threads

    [encoder dispatchThreads:grid_size threadsPerThreadgroup:threadgroup_size];

    [encoder endEncoding];
    [command_buffer commit];
    if (scope_active_) {
        pending_scope_buffers_.push_back((__bridge_retained void*)command_buffer);
    } else {
        [command_buffer waitUntilCompleted];
    }

}

// ============================================================================
// Missing Dispatch Methods — Basic Elementwise & Matrix Operations
// ============================================================================

void MetalBackend::dispatch_add(const float* a, const float* b, float* c, int64_t n) {
    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] Add: Backend not initialized." << std::endl;
        return;
    }

    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline("add");
    if (!pipeline) {
        std::cerr << "[MetalBackend] Add: Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] Add: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] Add: Failed to create compute encoder." << std::endl;
        return;
    }

    size_t a_size = n * sizeof(float);
    size_t b_size = n * sizeof(float);
    size_t c_size = n * sizeof(float);

    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> a_buffer = wrap_buffer(device, a, a_size, allocator_.get(), scope_active_);
    id<MTLBuffer> b_buffer = wrap_buffer(device, b, b_size, allocator_.get(), scope_active_);
    id<MTLBuffer> c_buffer = wrap_buffer(device, c, c_size, allocator_.get(), scope_active_);

    [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
    [encoder setBuffer:a_buffer offset:0 atIndex:0];
    [encoder setBuffer:b_buffer offset:0 atIndex:1];
    [encoder setBuffer:c_buffer offset:0 atIndex:2];

    int n_int = (int)n;
    [encoder setBytes:&n_int length:sizeof(int) atIndex:3];

    MTLSize threadgroup_size = MTLSizeMake(64, 1, 1);
    MTLSize grid_size = MTLSizeMake(n, 1, 1);

    [encoder dispatchThreads:grid_size threadsPerThreadgroup:threadgroup_size];

    [encoder endEncoding];
    [command_buffer commit];
    if (scope_active_) {
        pending_scope_buffers_.push_back((__bridge_retained void*)command_buffer);
    } else {
        [command_buffer waitUntilCompleted];
    }

    // Zero-copy (wrap_buffer): only the misaligned copy-fallback needs a memcpy.
    if (c_buffer.contents != (const void*)c) {
        if (scope_active_) [command_buffer waitUntilCompleted];
        memcpy(c, (const float*)c_buffer.contents, c_size);
    }

}

void MetalBackend::dispatch_mul(const float* a, const float* b, float* c, int64_t n) {
    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] Mul: Backend not initialized." << std::endl;
        return;
    }

    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline("mul");
    if (!pipeline) {
        std::cerr << "[MetalBackend] Mul: Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] Mul: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] Mul: Failed to create compute encoder." << std::endl;
        return;
    }

    size_t a_size = n * sizeof(float);
    size_t b_size = n * sizeof(float);
    size_t c_size = n * sizeof(float);

    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> a_buffer = wrap_buffer(device, a, a_size, allocator_.get(), scope_active_);
    id<MTLBuffer> b_buffer = wrap_buffer(device, b, b_size, allocator_.get(), scope_active_);
    id<MTLBuffer> c_buffer = wrap_buffer(device, c, c_size, allocator_.get(), scope_active_);

    [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
    [encoder setBuffer:a_buffer offset:0 atIndex:0];
    [encoder setBuffer:b_buffer offset:0 atIndex:1];
    [encoder setBuffer:c_buffer offset:0 atIndex:2];

    int n_int = (int)n;
    [encoder setBytes:&n_int length:sizeof(int) atIndex:3];

    MTLSize threadgroup_size = MTLSizeMake(64, 1, 1);
    MTLSize grid_size = MTLSizeMake(n, 1, 1);

    [encoder dispatchThreads:grid_size threadsPerThreadgroup:threadgroup_size];

    [encoder endEncoding];
    [command_buffer commit];
    if (scope_active_) {
        pending_scope_buffers_.push_back((__bridge_retained void*)command_buffer);
    } else {
        [command_buffer waitUntilCompleted];
    }

    // Zero-copy (wrap_buffer): only the misaligned copy-fallback needs a memcpy.
    if (c_buffer.contents != (const void*)c) {
        if (scope_active_) [command_buffer waitUntilCompleted];
        memcpy(c, (const float*)c_buffer.contents, c_size);
    }

}

void MetalBackend::dispatch_fill(float value, float* data, int64_t n) {
    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] Fill: Backend not initialized." << std::endl;
        return;
    }

    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline("fill");
    if (!pipeline) {
        std::cerr << "[MetalBackend] Fill: Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] Fill: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] Fill: Failed to create compute encoder." << std::endl;
        return;
    }

    size_t data_size = n * sizeof(float);

    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> data_buffer = wrap_buffer(device, data, data_size, allocator_.get(), scope_active_);

    [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
    [encoder setBuffer:data_buffer offset:0 atIndex:0];

    float value_float = value;
    int n_int = (int)n;
    [encoder setBytes:&value_float length:sizeof(float) atIndex:1];
    [encoder setBytes:&n_int length:sizeof(int) atIndex:2];

    MTLSize threadgroup_size = MTLSizeMake(64, 1, 1);
    MTLSize grid_size = MTLSizeMake(n, 1, 1);

    [encoder dispatchThreads:grid_size threadsPerThreadgroup:threadgroup_size];

    [encoder endEncoding];
    [command_buffer commit];
    if (scope_active_) {
        pending_scope_buffers_.push_back((__bridge_retained void*)command_buffer);
    } else {
        [command_buffer waitUntilCompleted];
    }

    // Zero-copy (wrap_buffer): only the misaligned copy-fallback needs a memcpy.
    if (data_buffer.contents != (const void*)data) {
        if (scope_active_) [command_buffer waitUntilCompleted];
        memcpy(data, (const float*)data_buffer.contents, data_size);
    }

}

void MetalBackend::dispatch_matmul(const float* A, const float* B, float* C,
                                    int64_t M, int64_t K, int64_t N) {
    dispatch_matmul(A, B, C, M, K, N, /*b_is_nk=*/false);
}

void MetalBackend::dispatch_matmul_nk(const float* A, const float* B_nk, float* C,
                                       int64_t M, int64_t K, int64_t N) {
    dispatch_matmul(A, B_nk, C, M, K, N, /*b_is_nk=*/true);
}

void MetalBackend::dispatch_matmul(const float* A, const float* B, float* C,
                                    int64_t M, int64_t K, int64_t N, bool b_is_nk) {
    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] MatMul: Backend not initialized." << std::endl;
        return;
    }

    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    // Q3: N == 1 is the decode GEMV shape — the one-output-element-per-thread
    // matmul kernel degenerates to one thread per row there, so route it to
    // the per-row split-K gemv_fp32 kernel instead. B's column 0 is B[k] in
    // both layouts, so b_is_nk is irrelevant at N == 1.
    id<MTLComputePipelineState> pipeline;
    if (N == 1) {
        pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline("gemv_fp32");
    } else {
        pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline("matmul");
    }
    if (!pipeline) {
        std::cerr << "[MetalBackend] MatMul: Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] MatMul: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] MatMul: Failed to create compute encoder." << std::endl;
        return;
    }

    size_t a_size = M * K * sizeof(float);
    size_t b_size = K * N * sizeof(float);
    size_t c_size = M * N * sizeof(float);

    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> a_buffer = wrap_buffer(device, A, a_size, allocator_.get(), scope_active_);
    id<MTLBuffer> b_buffer = wrap_buffer(device, B, b_size, allocator_.get(), scope_active_);
    id<MTLBuffer> c_buffer = wrap_buffer(device, C, c_size, allocator_.get(), scope_active_);

    [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
    [encoder setBuffer:a_buffer offset:0 atIndex:0];
    [encoder setBuffer:b_buffer offset:0 atIndex:1];
    [encoder setBuffer:c_buffer offset:0 atIndex:2];

    int m_int = (int)M;
    int k_int = (int)K;
    [encoder setBytes:&m_int length:sizeof(int) atIndex:3];
    [encoder setBytes:&k_int length:sizeof(int) atIndex:4];
    if (N > 1) {
        // matmul_kernel takes N and b_is_nk (buffers 5-6); gemv_fp32 does not.
        int n_int = (int)N;
        int nk_int = b_is_nk ? 1 : 0;
        [encoder setBytes:&n_int length:sizeof(int) atIndex:5];
        [encoder setBytes:&nk_int length:sizeof(int) atIndex:6];
    }

    if (N == 1) {
        MTLSize threadgroup_size = MTLSizeMake(32, 1, 1);
        MTLSize threadgroups = MTLSizeMake(static_cast<NSUInteger>(M), 1, 1);
        [encoder dispatchThreadgroups:threadgroups threadsPerThreadgroup:threadgroup_size];
    } else {
        MTLSize threadgroup_size = MTLSizeMake(1, 1, 1);
        MTLSize grid_size = MTLSizeMake(M * N, 1, 1);
        [encoder dispatchThreads:grid_size threadsPerThreadgroup:threadgroup_size];
    }

    [encoder endEncoding];
    [command_buffer commit];
    if (scope_active_) {
        pending_scope_buffers_.push_back((__bridge_retained void*)command_buffer);
    } else {
        [command_buffer waitUntilCompleted];
    }

    // Zero-copy (wrap_buffer): only the misaligned copy-fallback needs a memcpy.
    if (c_buffer.contents != (const void*)C) {
        if (scope_active_) [command_buffer waitUntilCompleted];
        std::memcpy(C, (const float*)c_buffer.contents, c_size);
    }

    // Debug: print first few values

}

void MetalBackend::dispatch_rms_norm(const float* x, float* y, int64_t hidden_dim, float eps) {
    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] RMSNorm: Backend not initialized." << std::endl;
        return;
    }

    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline("rms_norm");
    if (!pipeline) {
        std::cerr << "[MetalBackend] RMSNorm: Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] RMSNorm: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] RMSNorm: Failed to create compute encoder." << std::endl;
        return;
    }

    size_t x_size = hidden_dim * sizeof(float);
    size_t y_size = hidden_dim * sizeof(float);

    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> x_buffer = wrap_buffer(device, x, x_size, allocator_.get(), scope_active_);
    id<MTLBuffer> y_buffer = wrap_buffer(device, y, y_size, allocator_.get(), scope_active_);

    [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
    [encoder setBuffer:x_buffer offset:0 atIndex:0];
    [encoder setBuffer:y_buffer offset:0 atIndex:1];

    int hidden_dim_int = (int)hidden_dim;
    float eps_float = eps;
    [encoder setBytes:&hidden_dim_int length:sizeof(int) atIndex:2];
    [encoder setBytes:&eps_float length:sizeof(float) atIndex:3];

    MTLSize threadgroup_size = MTLSizeMake(64, 1, 1);
    MTLSize grid_size = MTLSizeMake(hidden_dim, 1, 1);  // Total threads

    [encoder dispatchThreads:grid_size threadsPerThreadgroup:threadgroup_size];

    [encoder endEncoding];
    [command_buffer commit];
    if (scope_active_) {
        pending_scope_buffers_.push_back((__bridge_retained void*)command_buffer);
    } else {
        [command_buffer waitUntilCompleted];
    }

    // Zero-copy (wrap_buffer): only the misaligned copy-fallback needs a memcpy.
    if (y_buffer.contents != (const void*)y) {
        if (scope_active_) [command_buffer waitUntilCompleted];
        std::memcpy(y, (const float*)y_buffer.contents, y_size);
    }

}

void MetalBackend::dispatch_matmul_clamped(const float* A, const float* B, float* C,
                                           int64_t M, int64_t K, int64_t N,
                                           float inp_min, float inp_max,
                                           float out_min, float out_max) {
    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] MatMulClamped: Backend not initialized." << std::endl;
        return;
    }

    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline("matmul_clamped");
    if (!pipeline) {
        std::cerr << "[MetalBackend] MatMulClamped: Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] MatMulClamped: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] MatMulClamped: Failed to create compute encoder." << std::endl;
        return;
    }

    size_t a_size = M * K * sizeof(float);
    size_t b_size = K * N * sizeof(float);
    size_t c_size = M * N * sizeof(float);

    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> a_buffer = wrap_buffer(device, A, a_size, allocator_.get(), scope_active_);
    id<MTLBuffer> b_buffer = wrap_buffer(device, B, b_size, allocator_.get(), scope_active_);
    id<MTLBuffer> c_buffer = wrap_buffer(device, C, c_size, allocator_.get(), scope_active_);

    [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
    [encoder setBuffer:a_buffer offset:0 atIndex:0];
    [encoder setBuffer:b_buffer offset:0 atIndex:1];
    [encoder setBuffer:c_buffer offset:0 atIndex:2];

    int m_int = (int)M;
    int k_int = (int)K;
    int n_int = (int)N;
    float inp_min_f = inp_min;
    float inp_max_f = inp_max;
    float out_min_f = out_min;
    float out_max_f = out_max;
    [encoder setBytes:&m_int length:sizeof(int) atIndex:3];
    [encoder setBytes:&k_int length:sizeof(int) atIndex:4];
    [encoder setBytes:&n_int length:sizeof(int) atIndex:5];
    [encoder setBytes:&inp_min_f length:sizeof(float) atIndex:6];
    [encoder setBytes:&inp_max_f length:sizeof(float) atIndex:7];
    [encoder setBytes:&out_min_f length:sizeof(float) atIndex:8];
    [encoder setBytes:&out_max_f length:sizeof(float) atIndex:9];

    MTLSize threadgroup_size = MTLSizeMake(1, 1, 1);
    MTLSize grid_size = MTLSizeMake(M * N, 1, 1);
    [encoder dispatchThreads:grid_size threadsPerThreadgroup:threadgroup_size];

    [encoder endEncoding];
    [command_buffer commit];
    if (scope_active_) {
        pending_scope_buffers_.push_back((__bridge_retained void*)command_buffer);
    } else {
        [command_buffer waitUntilCompleted];
    }

    // Zero-copy (wrap_buffer): only the misaligned copy-fallback needs a memcpy.
    if (c_buffer.contents != (const void*)C) {
        if (scope_active_) [command_buffer waitUntilCompleted];
        std::memcpy(C, (const float*)c_buffer.contents, c_size);
    }
}

void MetalBackend::dispatch_rms_norm_with_weights(const float* x, const float* weights, float* y,
                                                   int64_t n_tokens, int64_t hidden_dim,
                                                   float eps) {
    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] RMSNormWithWeights: Backend not initialized." << std::endl;
        return;
    }

    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline("rms_norm_with_weights");
    if (!pipeline) {
        std::cerr << "[MetalBackend] RMSNormWithWeights: Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] RMSNormWithWeights: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] RMSNormWithWeights: Failed to create compute encoder." << std::endl;
        return;
    }

    size_t x_size = n_tokens * hidden_dim * sizeof(float);
    size_t weights_size = hidden_dim * sizeof(float);
    size_t y_size = n_tokens * hidden_dim * sizeof(float);

    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> x_buffer = wrap_buffer(device, x, x_size, allocator_.get(), scope_active_);
    id<MTLBuffer> weights_buffer = wrap_buffer(device, weights, weights_size, allocator_.get(), scope_active_);
    id<MTLBuffer> y_buffer = wrap_buffer(device, y, y_size, allocator_.get(), scope_active_);

    [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
    [encoder setBuffer:x_buffer offset:0 atIndex:0];
    [encoder setBuffer:weights_buffer offset:0 atIndex:1];
    [encoder setBuffer:y_buffer offset:0 atIndex:2];

    int n_tokens_int = (int)n_tokens;
    int hidden_dim_int = (int)hidden_dim;
    float eps_float = eps;
    [encoder setBytes:&n_tokens_int length:sizeof(int) atIndex:3];
    [encoder setBytes:&hidden_dim_int length:sizeof(int) atIndex:4];
    [encoder setBytes:&eps_float length:sizeof(float) atIndex:5];

    MTLSize threadgroup_size = MTLSizeMake(1, 1, 1);
    MTLSize grid_size = MTLSizeMake(n_tokens, 1, 1);

    [encoder dispatchThreads:grid_size threadsPerThreadgroup:threadgroup_size];

    [encoder endEncoding];
    [command_buffer commit];
    if (scope_active_) {
        pending_scope_buffers_.push_back((__bridge_retained void*)command_buffer);
    } else {
        [command_buffer waitUntilCompleted];
    }

    // Copy output back to original buffer
    // Zero-copy (wrap_buffer): only the misaligned copy-fallback needs a memcpy.
    if (y_buffer.contents != (const void*)y) {
        if (scope_active_) [command_buffer waitUntilCompleted];
        std::memcpy(y, (const float*)y_buffer.contents, y_size);
    }

}

void MetalBackend::dispatch_swiglu(const float* x, const float* gate, float* y, int64_t hidden_dim) {
    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] SwiGLU: Backend not initialized." << std::endl;
        return;
    }

    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline("swiglu");
    if (!pipeline) {
        std::cerr << "[MetalBackend] SwiGLU: Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] SwiGLU: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] SwiGLU: Failed to create compute encoder." << std::endl;
        return;
    }

    size_t x_size = hidden_dim * sizeof(float);
    size_t gate_size = hidden_dim * sizeof(float);
    size_t y_size = hidden_dim * sizeof(float);

    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> x_buffer = wrap_buffer(device, x, x_size, allocator_.get(), scope_active_);
    id<MTLBuffer> gate_buffer = wrap_buffer(device, gate, gate_size, allocator_.get(), scope_active_);
    id<MTLBuffer> y_buffer = wrap_buffer(device, y, y_size, allocator_.get(), scope_active_);

    [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
    [encoder setBuffer:x_buffer offset:0 atIndex:0];
    [encoder setBuffer:gate_buffer offset:0 atIndex:1];
    [encoder setBuffer:y_buffer offset:0 atIndex:2];

    int hidden_dim_int = (int)hidden_dim;
    [encoder setBytes:&hidden_dim_int length:sizeof(int) atIndex:3];

    MTLSize threadgroup_size = MTLSizeMake(64, 1, 1);
    MTLSize grid_size = MTLSizeMake(hidden_dim, 1, 1);  // Total threads

    [encoder dispatchThreads:grid_size threadsPerThreadgroup:threadgroup_size];

    [encoder endEncoding];
    [command_buffer commit];
    if (scope_active_) {
        pending_scope_buffers_.push_back((__bridge_retained void*)command_buffer);
    } else {
        [command_buffer waitUntilCompleted];
    }

    // Copy output back to original buffer
    // Zero-copy (wrap_buffer): only the misaligned copy-fallback needs a memcpy.
    if (y_buffer.contents != (const void*)y) {
        if (scope_active_) [command_buffer waitUntilCompleted];
        std::memcpy(y, (const float*)y_buffer.contents, y_size);
    }

    // Debug: print first few values

}

void MetalBackend::dispatch_swiglu_oai(const float* gate, const float* up, float* y, int64_t hidden_dim) {
    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] SwiGLU_OAI: Backend not initialized." << std::endl;
        return;
    }

    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline("swiglu_oai");
    if (!pipeline) {
        std::cerr << "[MetalBackend] SwiGLU_OAI: Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] SwiGLU_OAI: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] SwiGLU_OAI: Failed to create compute encoder." << std::endl;
        return;
    }

    size_t x_size = hidden_dim * sizeof(float);
    size_t y_size = hidden_dim * sizeof(float);

    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> gate_buffer = wrap_buffer(device, gate, x_size, allocator_.get(), scope_active_);
    id<MTLBuffer> up_buffer = wrap_buffer(device, up, x_size, allocator_.get(), scope_active_);
    id<MTLBuffer> y_buffer = wrap_buffer(device, y, y_size, allocator_.get(), scope_active_);

    [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
    [encoder setBuffer:gate_buffer offset:0 atIndex:0];
    [encoder setBuffer:up_buffer offset:0 atIndex:1];
    [encoder setBuffer:y_buffer offset:0 atIndex:2];

    int hidden_dim_int = (int)hidden_dim;
    [encoder setBytes:&hidden_dim_int length:sizeof(int) atIndex:3];

    MTLSize threadgroup_size = MTLSizeMake(64, 1, 1);
    MTLSize grid_size = MTLSizeMake(hidden_dim, 1, 1);

    [encoder dispatchThreads:grid_size threadsPerThreadgroup:threadgroup_size];

    [encoder endEncoding];
    [command_buffer commit];
    if (scope_active_) {
        pending_scope_buffers_.push_back((__bridge_retained void*)command_buffer);
    } else {
        [command_buffer waitUntilCompleted];
    }

    // Zero-copy (wrap_buffer): only the misaligned copy-fallback needs a memcpy.
    if (y_buffer.contents != (const void*)y) {
        if (scope_active_) [command_buffer waitUntilCompleted];
        std::memcpy(y, (const float*)y_buffer.contents, y_size);
    }
}

void MetalBackend::dispatch_yarn_rope(float* q, float* k, const int32_t* positions,
                                       int64_t n_tokens, int64_t n_heads_q,
                                       int64_t n_heads_k, int64_t head_dim,
                                       const float* freqs, float mscale) {
    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] RoPE: Backend not initialized." << std::endl;
        return;
    }

    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline("yarn_rope");
    if (!pipeline) {
        std::cerr << "[MetalBackend] RoPE: Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] RoPE: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] RoPE: Failed to create compute encoder." << std::endl;
        return;
    }

    const size_t positions_size = static_cast<size_t>(n_tokens) * sizeof(int32_t);
    const size_t freqs_size = static_cast<size_t>(head_dim / 2) * sizeof(float);
    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> positions_buffer = wrap_buffer(device, positions, positions_size, allocator_.get(), scope_active_);
    id<MTLBuffer> freqs_buffer = wrap_buffer(device, freqs, freqs_size, allocator_.get(), scope_active_);

    // One launch per tensor: Q ([n_tokens, n_heads_q, head_dim]) and K
    // ([n_tokens, n_heads_k, head_dim]) have different head counts (GQA).
    struct Launch { float* data; int64_t n_heads; id<MTLBuffer> buffer; size_t size; };
    Launch launches[2] = {Launch{q, n_heads_q, nullptr, 0},
                          Launch{k, n_heads_k, nullptr, 0}};
    for (auto& L : launches) {
        L.size = static_cast<size_t>(n_tokens) * static_cast<size_t>(L.n_heads) *
                 static_cast<size_t>(head_dim) * sizeof(float);
        L.buffer = wrap_buffer(device, L.data, L.size, allocator_.get(), scope_active_);

        [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
        [encoder setBuffer:L.buffer offset:0 atIndex:0];
        [encoder setBuffer:positions_buffer offset:0 atIndex:1];
        [encoder setBuffer:freqs_buffer offset:0 atIndex:2];

        int n_tokens_int = (int)n_tokens;
        int n_heads_int = (int)L.n_heads;
        int head_dim_int = (int)head_dim;
        float mscale_float = mscale;
        [encoder setBytes:&n_tokens_int length:sizeof(int) atIndex:3];
        [encoder setBytes:&n_heads_int length:sizeof(int) atIndex:4];
        [encoder setBytes:&head_dim_int length:sizeof(int) atIndex:5];
        [encoder setBytes:&mscale_float length:sizeof(float) atIndex:6];

        MTLSize threadgroup_size = MTLSizeMake(64, 1, 1);
        MTLSize grid_size = MTLSizeMake(n_tokens * L.n_heads * (head_dim / 2), 1, 1);  // Total threads
        [encoder dispatchThreads:grid_size threadsPerThreadgroup:threadgroup_size];
    }

    [encoder endEncoding];
    [command_buffer commit];
    if (scope_active_) {
        pending_scope_buffers_.push_back((__bridge_retained void*)command_buffer);
    } else {
        [command_buffer waitUntilCompleted];
    }

    // Zero-copy (wrap_buffer): only the misaligned copy-fallback needs a memcpy,
    // and only after the GPU has written through the buffer.
    for (const auto& L : launches)
        if (L.buffer.contents != (const void*)L.data) {
            if (scope_active_) [command_buffer waitUntilCompleted];
            std::memcpy(L.data, (const float*)L.buffer.contents, L.size);
        }
}

void MetalBackend::dispatch_gemv_fp8_e5m2(const uint8_t* A, const float* x, float* y,
                                           int64_t n_rows, int64_t n_cols) {
    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] GEMV FP8 E5M2: Backend not initialized." << std::endl;
        return;
    }

    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline("gemv_fp8_e5m2");
    if (!pipeline) {
        std::cerr << "[MetalBackend] GEMV FP8 E5M2: Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] GEMV FP8 E5M2: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] GEMV FP8 E5M2: Failed to create compute encoder." << std::endl;
        return;
    }

    size_t a_size = n_rows * n_cols;
    size_t x_size = n_cols * sizeof(float);
    size_t y_size = n_rows * sizeof(float);

    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> a_buffer = wrap_buffer(device, A, a_size, allocator_.get(), scope_active_);
    id<MTLBuffer> x_buffer = wrap_buffer(device, x, x_size, allocator_.get(), scope_active_);
    id<MTLBuffer> y_buffer = wrap_buffer(device, y, y_size, allocator_.get(), scope_active_);

    [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
    [encoder setBuffer:a_buffer offset:0 atIndex:0];
    [encoder setBuffer:x_buffer offset:0 atIndex:1];
    [encoder setBuffer:y_buffer offset:0 atIndex:2];

    int n_rows_int = (int)n_rows;
    int n_cols_int = (int)n_cols;
    [encoder setBytes:&n_rows_int length:sizeof(int) atIndex:3];
    [encoder setBytes:&n_cols_int length:sizeof(int) atIndex:4];

    MTLSize threadgroup_size = MTLSizeMake(32, 1, 1);
    MTLSize grid_size = MTLSizeMake(static_cast<NSUInteger>(n_rows) * 32, 1, 1);

    [encoder dispatchThreads:grid_size threadsPerThreadgroup:threadgroup_size];

    [encoder endEncoding];
    [command_buffer commit];
    if (scope_active_) {
        pending_scope_buffers_.push_back((__bridge_retained void*)command_buffer);
    } else {
        [command_buffer waitUntilCompleted];
    }

    // Zero-copy (wrap_buffer): only the misaligned copy-fallback needs a memcpy.
    if (y_buffer.contents != (const void*)y) {
        if (scope_active_) [command_buffer waitUntilCompleted];
        std::memcpy(y, (const float*)y_buffer.contents, y_size);
    }


}

void MetalBackend::dispatch_gemv_q8_0_raw(const uint8_t* A, const float* x, float* y,
                                           int64_t n_rows, int64_t n_cols) {
    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] GEMV Q8_0 raw: Backend not initialized." << std::endl;
        return;
    }

    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline("gemv_q8_0_raw");
    if (!pipeline) {
        std::cerr << "[MetalBackend] GEMV Q8_0 raw: Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] GEMV Q8_0 raw: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] GEMV Q8_0 raw: Failed to create compute encoder." << std::endl;
        return;
    }

    size_t a_size = static_cast<size_t>(n_rows) * static_cast<size_t>((n_cols + 31) / 32) * 34;
    size_t x_size = static_cast<size_t>(n_cols) * sizeof(float);
    size_t y_size = static_cast<size_t>(n_rows) * sizeof(float);

    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> a_buffer = wrap_buffer(device, A, a_size, allocator_.get(), scope_active_);
    id<MTLBuffer> x_buffer = wrap_buffer(device, x, x_size, allocator_.get(), scope_active_);
    id<MTLBuffer> y_buffer = wrap_buffer(device, y, y_size, allocator_.get(), scope_active_);

    [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
    [encoder setBuffer:a_buffer offset:0 atIndex:0];
    [encoder setBuffer:x_buffer offset:0 atIndex:1];
    [encoder setBuffer:y_buffer offset:0 atIndex:2];

    int n_rows_int = (int)n_rows;
    int n_cols_int = (int)n_cols;
    [encoder setBytes:&n_rows_int length:sizeof(int) atIndex:3];
    [encoder setBytes:&n_cols_int length:sizeof(int) atIndex:4];

    MTLSize threadgroup_size = MTLSizeMake(32, 1, 1);
    MTLSize grid_size = MTLSizeMake(static_cast<NSUInteger>(n_rows) * 32, 1, 1);

    [encoder dispatchThreads:grid_size threadsPerThreadgroup:threadgroup_size];

    [encoder endEncoding];
    [command_buffer commit];
    if (scope_active_) {
        pending_scope_buffers_.push_back((__bridge_retained void*)command_buffer);
    } else {
        [command_buffer waitUntilCompleted];
    }

    // Zero-copy (wrap_buffer): only the misaligned copy-fallback needs a memcpy.
    if (y_buffer.contents != (const void*)y) {
        if (scope_active_) [command_buffer waitUntilCompleted];
        std::memcpy(y, (const float*)y_buffer.contents, y_size);
    }

}

void MetalBackend::dispatch_gemv_q4_0_raw(const uint8_t* A, const float* x, float* y,
                                           int64_t n_rows, int64_t n_cols) {
    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] GEMV Q4_0 raw: Backend not initialized." << std::endl;
        return;
    }

    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline("gemv_q4_0_raw");
    if (!pipeline) {
        std::cerr << "[MetalBackend] GEMV Q4_0 raw: Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] GEMV Q4_0 raw: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] GEMV Q4_0 raw: Failed to create compute encoder." << std::endl;
        return;
    }

    size_t a_size = static_cast<size_t>(n_rows) * static_cast<size_t>((n_cols + 31) / 32) * 18;
    size_t x_size = static_cast<size_t>(n_cols) * sizeof(float);
    size_t y_size = static_cast<size_t>(n_rows) * sizeof(float);

    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> a_buffer = wrap_buffer(device, A, a_size, allocator_.get(), scope_active_);
    id<MTLBuffer> x_buffer = wrap_buffer(device, x, x_size, allocator_.get(), scope_active_);
    id<MTLBuffer> y_buffer = wrap_buffer(device, y, y_size, allocator_.get(), scope_active_);

    [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
    [encoder setBuffer:a_buffer offset:0 atIndex:0];
    [encoder setBuffer:x_buffer offset:0 atIndex:1];
    [encoder setBuffer:y_buffer offset:0 atIndex:2];

    int n_rows_int = (int)n_rows;
    int n_cols_int = (int)n_cols;
    [encoder setBytes:&n_rows_int length:sizeof(int) atIndex:3];
    [encoder setBytes:&n_cols_int length:sizeof(int) atIndex:4];

    MTLSize threadgroup_size = MTLSizeMake(32, 1, 1);
    MTLSize grid_size = MTLSizeMake(static_cast<NSUInteger>(n_rows) * 32, 1, 1);

    [encoder dispatchThreads:grid_size threadsPerThreadgroup:threadgroup_size];

    [encoder endEncoding];
    [command_buffer commit];
    if (scope_active_) {
        pending_scope_buffers_.push_back((__bridge_retained void*)command_buffer);
    } else {
        [command_buffer waitUntilCompleted];
    }

    // Zero-copy (wrap_buffer): only the misaligned copy-fallback needs a memcpy.
    if (y_buffer.contents != (const void*)y) {
        if (scope_active_) [command_buffer waitUntilCompleted];
        std::memcpy(y, (const float*)y_buffer.contents, y_size);
    }

}

void MetalBackend::dispatch_gemv_q4_k_raw(const uint8_t* A, const float* x, float* y,
                                           int64_t n_rows, int64_t n_cols) {
    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] GEMV Q4_K raw: Backend not initialized." << std::endl;
        return;
    }

    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline("gemv_q4_k");
    if (!pipeline) {
        std::cerr << "[MetalBackend] GEMV Q4_K raw: Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] GEMV Q4_K raw: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] GEMV Q4_K raw: Failed to create compute encoder." << std::endl;
        return;
    }

    size_t a_size = static_cast<size_t>(n_rows) * static_cast<size_t>((n_cols + 255) / 256) * 144;
    size_t x_size = static_cast<size_t>(n_cols) * sizeof(float);
    size_t y_size = static_cast<size_t>(n_rows) * sizeof(float);

    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> a_buffer = wrap_buffer(device, A, a_size, allocator_.get(), scope_active_);
    id<MTLBuffer> x_buffer = wrap_buffer(device, x, x_size, allocator_.get(), scope_active_);
    id<MTLBuffer> y_buffer = wrap_buffer(device, y, y_size, allocator_.get(), scope_active_);

    [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
    [encoder setBuffer:a_buffer offset:0 atIndex:0];
    [encoder setBuffer:x_buffer offset:0 atIndex:1];
    [encoder setBuffer:y_buffer offset:0 atIndex:2];

    int n_rows_int = (int)n_rows;
    int n_cols_int = (int)n_cols;
    [encoder setBytes:&n_rows_int length:sizeof(int) atIndex:3];
    [encoder setBytes:&n_cols_int length:sizeof(int) atIndex:4];

    MTLSize threadgroup_size = MTLSizeMake(32, 1, 1);
    MTLSize grid_size = MTLSizeMake(static_cast<NSUInteger>(n_rows) * 32, 1, 1);

    [encoder dispatchThreads:grid_size threadsPerThreadgroup:threadgroup_size];

    [encoder endEncoding];
    [command_buffer commit];
    if (scope_active_) {
        pending_scope_buffers_.push_back((__bridge_retained void*)command_buffer);
    } else {
        [command_buffer waitUntilCompleted];
    }

    // Zero-copy (wrap_buffer): only the misaligned copy-fallback needs a memcpy.
    if (y_buffer.contents != (const void*)y) {
        if (scope_active_) [command_buffer waitUntilCompleted];
        std::memcpy(y, (const float*)y_buffer.contents, y_size);
    }

}

void MetalBackend::dispatch_gemv_q5_k_raw(const uint8_t* A, const float* x, float* y,
                                           int64_t n_rows, int64_t n_cols) {
    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] GEMV Q5_K raw: Backend not initialized." << std::endl;
        return;
    }

    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline("gemv_q5_k");
    if (!pipeline) {
        std::cerr << "[MetalBackend] GEMV Q5_K raw: Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] GEMV Q5_K raw: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] GEMV Q5_K raw: Failed to create compute encoder." << std::endl;
        return;
    }

    size_t a_size = static_cast<size_t>(n_rows) * static_cast<size_t>((n_cols + 255) / 256) * 176;
    size_t x_size = static_cast<size_t>(n_cols) * sizeof(float);
    size_t y_size = static_cast<size_t>(n_rows) * sizeof(float);

    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> a_buffer = wrap_buffer(device, A, a_size, allocator_.get(), scope_active_);
    id<MTLBuffer> x_buffer = wrap_buffer(device, x, x_size, allocator_.get(), scope_active_);
    id<MTLBuffer> y_buffer = wrap_buffer(device, y, y_size, allocator_.get(), scope_active_);

    [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
    [encoder setBuffer:a_buffer offset:0 atIndex:0];
    [encoder setBuffer:x_buffer offset:0 atIndex:1];
    [encoder setBuffer:y_buffer offset:0 atIndex:2];

    int n_rows_int = (int)n_rows;
    int n_cols_int = (int)n_cols;
    [encoder setBytes:&n_rows_int length:sizeof(int) atIndex:3];
    [encoder setBytes:&n_cols_int length:sizeof(int) atIndex:4];

    MTLSize threadgroup_size = MTLSizeMake(32, 1, 1);
    MTLSize grid_size = MTLSizeMake(static_cast<NSUInteger>(n_rows) * 32, 1, 1);

    [encoder dispatchThreads:grid_size threadsPerThreadgroup:threadgroup_size];

    [encoder endEncoding];
    [command_buffer commit];
    if (scope_active_) {
        pending_scope_buffers_.push_back((__bridge_retained void*)command_buffer);
    } else {
        [command_buffer waitUntilCompleted];
    }

    // Zero-copy (wrap_buffer): only the misaligned copy-fallback needs a memcpy.
    if (y_buffer.contents != (const void*)y) {
        if (scope_active_) [command_buffer waitUntilCompleted];
        std::memcpy(y, (const float*)y_buffer.contents, y_size);
    }

}

void MetalBackend::dispatch_gemv_q6_k_raw(const uint8_t* A, const float* x, float* y,
                                           int64_t n_rows, int64_t n_cols) {
    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] GEMV Q6_K raw: Backend not initialized." << std::endl;
        return;
    }

    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline("gemv_q6_k");
    if (!pipeline) {
        std::cerr << "[MetalBackend] GEMV Q6_K raw: Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] GEMV Q6_K raw: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] GEMV Q6_K raw: Failed to create compute encoder." << std::endl;
        return;
    }

    size_t a_size = static_cast<size_t>(n_rows) * static_cast<size_t>((n_cols + 255) / 256) * 210;
    size_t x_size = static_cast<size_t>(n_cols) * sizeof(float);
    size_t y_size = static_cast<size_t>(n_rows) * sizeof(float);

    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> a_buffer = wrap_buffer(device, A, a_size, allocator_.get(), scope_active_);
    id<MTLBuffer> x_buffer = wrap_buffer(device, x, x_size, allocator_.get(), scope_active_);
    id<MTLBuffer> y_buffer = wrap_buffer(device, y, y_size, allocator_.get(), scope_active_);

    [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
    [encoder setBuffer:a_buffer offset:0 atIndex:0];
    [encoder setBuffer:x_buffer offset:0 atIndex:1];
    [encoder setBuffer:y_buffer offset:0 atIndex:2];

    int n_rows_int = (int)n_rows;
    int n_cols_int = (int)n_cols;
    [encoder setBytes:&n_rows_int length:sizeof(int) atIndex:3];
    [encoder setBytes:&n_cols_int length:sizeof(int) atIndex:4];

    MTLSize threadgroup_size = MTLSizeMake(32, 1, 1);
    MTLSize grid_size = MTLSizeMake(static_cast<NSUInteger>(n_rows) * 32, 1, 1);

    [encoder dispatchThreads:grid_size threadsPerThreadgroup:threadgroup_size];

    [encoder endEncoding];
    [command_buffer commit];
    if (scope_active_) {
        pending_scope_buffers_.push_back((__bridge_retained void*)command_buffer);
    } else {
        [command_buffer waitUntilCompleted];
    }

    // Zero-copy (wrap_buffer): only the misaligned copy-fallback needs a memcpy.
    if (y_buffer.contents != (const void*)y) {
        if (scope_active_) [command_buffer waitUntilCompleted];
        std::memcpy(y, (const float*)y_buffer.contents, y_size);
    }

}

void MetalBackend::dispatch_gemv_q8_k_raw(const uint8_t* A, const float* x, float* y,
                                           int64_t n_rows, int64_t n_cols) {
    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] GEMV Q8_K raw: Backend not initialized." << std::endl;
        return;
    }

    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline("gemv_q8_k");
    if (!pipeline) {
        std::cerr << "[MetalBackend] GEMV Q8_K raw: Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] GEMV Q8_K raw: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] GEMV Q8_K raw: Failed to create compute encoder." << std::endl;
        return;
    }

    size_t a_size = static_cast<size_t>(n_rows) * static_cast<size_t>((n_cols + 255) / 256) * 292;
    size_t x_size = static_cast<size_t>(n_cols) * sizeof(float);
    size_t y_size = static_cast<size_t>(n_rows) * sizeof(float);

    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> a_buffer = wrap_buffer(device, A, a_size, allocator_.get(), scope_active_);
    id<MTLBuffer> x_buffer = wrap_buffer(device, x, x_size, allocator_.get(), scope_active_);
    id<MTLBuffer> y_buffer = wrap_buffer(device, y, y_size, allocator_.get(), scope_active_);

    [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
    [encoder setBuffer:a_buffer offset:0 atIndex:0];
    [encoder setBuffer:x_buffer offset:0 atIndex:1];
    [encoder setBuffer:y_buffer offset:0 atIndex:2];

    int n_rows_int = (int)n_rows;
    int n_cols_int = (int)n_cols;
    [encoder setBytes:&n_rows_int length:sizeof(int) atIndex:3];
    [encoder setBytes:&n_cols_int length:sizeof(int) atIndex:4];

    MTLSize threadgroup_size = MTLSizeMake(32, 1, 1);
    MTLSize grid_size = MTLSizeMake(static_cast<NSUInteger>(n_rows) * 32, 1, 1);

    [encoder dispatchThreads:grid_size threadsPerThreadgroup:threadgroup_size];

    [encoder endEncoding];
    [command_buffer commit];
    if (scope_active_) {
        pending_scope_buffers_.push_back((__bridge_retained void*)command_buffer);
    } else {
        [command_buffer waitUntilCompleted];
    }

    // Zero-copy (wrap_buffer): only the misaligned copy-fallback needs a memcpy.
    if (y_buffer.contents != (const void*)y) {
        if (scope_active_) [command_buffer waitUntilCompleted];
        std::memcpy(y, (const float*)y_buffer.contents, y_size);
    }

}

void MetalBackend::dispatch_gemv_q2_k_raw(const uint8_t* A, const float* x, float* y,
                                           int64_t n_rows, int64_t n_cols) {
    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] GEMV Q2_K raw: Backend not initialized." << std::endl;
        return;
    }

    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline("gemv_q2_k");
    if (!pipeline) {
        std::cerr << "[MetalBackend] GEMV Q2_K raw: Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] GEMV Q2_K raw: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] GEMV Q2_K raw: Failed to create compute encoder." << std::endl;
        return;
    }

    size_t a_size = static_cast<size_t>(n_rows) * static_cast<size_t>((n_cols + 255) / 256) * 84;
    size_t x_size = static_cast<size_t>(n_cols) * sizeof(float);
    size_t y_size = static_cast<size_t>(n_rows) * sizeof(float);

    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> a_buffer = wrap_buffer(device, A, a_size, allocator_.get(), scope_active_);
    id<MTLBuffer> x_buffer = wrap_buffer(device, x, x_size, allocator_.get(), scope_active_);
    id<MTLBuffer> y_buffer = wrap_buffer(device, y, y_size, allocator_.get(), scope_active_);

    [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
    [encoder setBuffer:a_buffer offset:0 atIndex:0];
    [encoder setBuffer:x_buffer offset:0 atIndex:1];
    [encoder setBuffer:y_buffer offset:0 atIndex:2];

    int n_rows_int = (int)n_rows;
    int n_cols_int = (int)n_cols;
    [encoder setBytes:&n_rows_int length:sizeof(int) atIndex:3];
    [encoder setBytes:&n_cols_int length:sizeof(int) atIndex:4];

    MTLSize threadgroup_size = MTLSizeMake(32, 1, 1);
    MTLSize grid_size = MTLSizeMake(static_cast<NSUInteger>(n_rows) * 32, 1, 1);

    [encoder dispatchThreads:grid_size threadsPerThreadgroup:threadgroup_size];

    [encoder endEncoding];
    [command_buffer commit];
    if (scope_active_) {
        pending_scope_buffers_.push_back((__bridge_retained void*)command_buffer);
    } else {
        [command_buffer waitUntilCompleted];
    }

    // Zero-copy (wrap_buffer): only the misaligned copy-fallback needs a memcpy.
    if (y_buffer.contents != (const void*)y) {
        if (scope_active_) [command_buffer waitUntilCompleted];
        std::memcpy(y, (const float*)y_buffer.contents, y_size);
    }

}

void MetalBackend::dispatch_gemv_q3_k_raw(const uint8_t* A, const float* x, float* y,
                                           int64_t n_rows, int64_t n_cols) {
    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] GEMV Q3_K raw: Backend not initialized." << std::endl;
        return;
    }

    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline("gemv_q3_k");
    if (!pipeline) {
        std::cerr << "[MetalBackend] GEMV Q3_K raw: Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] GEMV Q3_K raw: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] GEMV Q3_K raw: Failed to create compute encoder." << std::endl;
        return;
    }

    size_t a_size = static_cast<size_t>(n_rows) * static_cast<size_t>((n_cols + 255) / 256) * 110;
    size_t x_size = static_cast<size_t>(n_cols) * sizeof(float);
    size_t y_size = static_cast<size_t>(n_rows) * sizeof(float);

    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> a_buffer = wrap_buffer(device, A, a_size, allocator_.get(), scope_active_);
    id<MTLBuffer> x_buffer = wrap_buffer(device, x, x_size, allocator_.get(), scope_active_);
    id<MTLBuffer> y_buffer = wrap_buffer(device, y, y_size, allocator_.get(), scope_active_);

    [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
    [encoder setBuffer:a_buffer offset:0 atIndex:0];
    [encoder setBuffer:x_buffer offset:0 atIndex:1];
    [encoder setBuffer:y_buffer offset:0 atIndex:2];

    int n_rows_int = (int)n_rows;
    int n_cols_int = (int)n_cols;
    [encoder setBytes:&n_rows_int length:sizeof(int) atIndex:3];
    [encoder setBytes:&n_cols_int length:sizeof(int) atIndex:4];

    MTLSize threadgroup_size = MTLSizeMake(32, 1, 1);
    MTLSize grid_size = MTLSizeMake(static_cast<NSUInteger>(n_rows) * 32, 1, 1);

    [encoder dispatchThreads:grid_size threadsPerThreadgroup:threadgroup_size];

    [encoder endEncoding];
    [command_buffer commit];
    if (scope_active_) {
        pending_scope_buffers_.push_back((__bridge_retained void*)command_buffer);
    } else {
        [command_buffer waitUntilCompleted];
    }

    // Zero-copy (wrap_buffer): only the misaligned copy-fallback needs a memcpy.
    if (y_buffer.contents != (const void*)y) {
        if (scope_active_) [command_buffer waitUntilCompleted];
        std::memcpy(y, (const float*)y_buffer.contents, y_size);
    }

}

void MetalBackend::dispatch_gemv_q4_1_raw(const uint8_t* A, const float* x, float* y,
                                           int64_t n_rows, int64_t n_cols) {
    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] GEMV Q4_1 raw: Backend not initialized." << std::endl;
        return;
    }

    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline("gemv_q4_1");
    if (!pipeline) {
        std::cerr << "[MetalBackend] GEMV Q4_1 raw: Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] GEMV Q4_1 raw: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] GEMV Q4_1 raw: Failed to create compute encoder." << std::endl;
        return;
    }

    size_t a_size = static_cast<size_t>(n_rows) * static_cast<size_t>((n_cols + 31) / 32) * 20;
    size_t x_size = static_cast<size_t>(n_cols) * sizeof(float);
    size_t y_size = static_cast<size_t>(n_rows) * sizeof(float);

    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> a_buffer = wrap_buffer(device, A, a_size, allocator_.get(), scope_active_);
    id<MTLBuffer> x_buffer = wrap_buffer(device, x, x_size, allocator_.get(), scope_active_);
    id<MTLBuffer> y_buffer = wrap_buffer(device, y, y_size, allocator_.get(), scope_active_);

    [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
    [encoder setBuffer:a_buffer offset:0 atIndex:0];
    [encoder setBuffer:x_buffer offset:0 atIndex:1];
    [encoder setBuffer:y_buffer offset:0 atIndex:2];

    int n_rows_int = (int)n_rows;
    int n_cols_int = (int)n_cols;
    [encoder setBytes:&n_rows_int length:sizeof(int) atIndex:3];
    [encoder setBytes:&n_cols_int length:sizeof(int) atIndex:4];

    MTLSize threadgroup_size = MTLSizeMake(32, 1, 1);
    MTLSize grid_size = MTLSizeMake(static_cast<NSUInteger>(n_rows) * 32, 1, 1);

    [encoder dispatchThreads:grid_size threadsPerThreadgroup:threadgroup_size];

    [encoder endEncoding];
    [command_buffer commit];
    if (scope_active_) {
        pending_scope_buffers_.push_back((__bridge_retained void*)command_buffer);
    } else {
        [command_buffer waitUntilCompleted];
    }

    // Zero-copy (wrap_buffer): only the misaligned copy-fallback needs a memcpy.
    if (y_buffer.contents != (const void*)y) {
        if (scope_active_) [command_buffer waitUntilCompleted];
        std::memcpy(y, (const float*)y_buffer.contents, y_size);
    }

}

void MetalBackend::dispatch_gemv_q5_0_raw(const uint8_t* A, const float* x, float* y,
                                           int64_t n_rows, int64_t n_cols) {
    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] GEMV Q5_0 raw: Backend not initialized." << std::endl;
        return;
    }

    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline("gemv_q5_0");
    if (!pipeline) {
        std::cerr << "[MetalBackend] GEMV Q5_0 raw: Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] GEMV Q5_0 raw: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] GEMV Q5_0 raw: Failed to create compute encoder." << std::endl;
        return;
    }

    size_t a_size = static_cast<size_t>(n_rows) * static_cast<size_t>((n_cols + 31) / 32) * 22;
    size_t x_size = static_cast<size_t>(n_cols) * sizeof(float);
    size_t y_size = static_cast<size_t>(n_rows) * sizeof(float);

    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> a_buffer = wrap_buffer(device, A, a_size, allocator_.get(), scope_active_);
    id<MTLBuffer> x_buffer = wrap_buffer(device, x, x_size, allocator_.get(), scope_active_);
    id<MTLBuffer> y_buffer = wrap_buffer(device, y, y_size, allocator_.get(), scope_active_);

    [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
    [encoder setBuffer:a_buffer offset:0 atIndex:0];
    [encoder setBuffer:x_buffer offset:0 atIndex:1];
    [encoder setBuffer:y_buffer offset:0 atIndex:2];

    int n_rows_int = (int)n_rows;
    int n_cols_int = (int)n_cols;
    [encoder setBytes:&n_rows_int length:sizeof(int) atIndex:3];
    [encoder setBytes:&n_cols_int length:sizeof(int) atIndex:4];

    MTLSize threadgroup_size = MTLSizeMake(32, 1, 1);
    MTLSize grid_size = MTLSizeMake(static_cast<NSUInteger>(n_rows) * 32, 1, 1);

    [encoder dispatchThreads:grid_size threadsPerThreadgroup:threadgroup_size];

    [encoder endEncoding];
    [command_buffer commit];
    if (scope_active_) {
        pending_scope_buffers_.push_back((__bridge_retained void*)command_buffer);
    } else {
        [command_buffer waitUntilCompleted];
    }

    // Zero-copy (wrap_buffer): only the misaligned copy-fallback needs a memcpy.
    if (y_buffer.contents != (const void*)y) {
        if (scope_active_) [command_buffer waitUntilCompleted];
        std::memcpy(y, (const float*)y_buffer.contents, y_size);
    }

}

void MetalBackend::dispatch_gemv_q5_1_raw(const uint8_t* A, const float* x, float* y,
                                           int64_t n_rows, int64_t n_cols) {
    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] GEMV Q5_1 raw: Backend not initialized." << std::endl;
        return;
    }

    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline("gemv_q5_1");
    if (!pipeline) {
        std::cerr << "[MetalBackend] GEMV Q5_1 raw: Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] GEMV Q5_1 raw: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] GEMV Q5_1 raw: Failed to create compute encoder." << std::endl;
        return;
    }

    size_t a_size = static_cast<size_t>(n_rows) * static_cast<size_t>((n_cols + 31) / 32) * 24;
    size_t x_size = static_cast<size_t>(n_cols) * sizeof(float);
    size_t y_size = static_cast<size_t>(n_rows) * sizeof(float);

    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> a_buffer = wrap_buffer(device, A, a_size, allocator_.get(), scope_active_);
    id<MTLBuffer> x_buffer = wrap_buffer(device, x, x_size, allocator_.get(), scope_active_);
    id<MTLBuffer> y_buffer = wrap_buffer(device, y, y_size, allocator_.get(), scope_active_);

    [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
    [encoder setBuffer:a_buffer offset:0 atIndex:0];
    [encoder setBuffer:x_buffer offset:0 atIndex:1];
    [encoder setBuffer:y_buffer offset:0 atIndex:2];

    int n_rows_int = (int)n_rows;
    int n_cols_int = (int)n_cols;
    [encoder setBytes:&n_rows_int length:sizeof(int) atIndex:3];
    [encoder setBytes:&n_cols_int length:sizeof(int) atIndex:4];

    MTLSize threadgroup_size = MTLSizeMake(32, 1, 1);
    MTLSize grid_size = MTLSizeMake(static_cast<NSUInteger>(n_rows) * 32, 1, 1);

    [encoder dispatchThreads:grid_size threadsPerThreadgroup:threadgroup_size];

    [encoder endEncoding];
    [command_buffer commit];
    if (scope_active_) {
        pending_scope_buffers_.push_back((__bridge_retained void*)command_buffer);
    } else {
        [command_buffer waitUntilCompleted];
    }

    // Zero-copy (wrap_buffer): only the misaligned copy-fallback needs a memcpy.
    if (y_buffer.contents != (const void*)y) {
        if (scope_active_) [command_buffer waitUntilCompleted];
        std::memcpy(y, (const float*)y_buffer.contents, y_size);
    }

}

void MetalBackend::dispatch_gemv_q8_1_raw(const uint8_t* A, const float* x, float* y,
                                           int64_t n_rows, int64_t n_cols) {
    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] GEMV Q8_1 raw: Backend not initialized." << std::endl;
        return;
    }

    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline("gemv_q8_1");
    if (!pipeline) {
        std::cerr << "[MetalBackend] GEMV Q8_1 raw: Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] GEMV Q8_1 raw: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] GEMV Q8_1 raw: Failed to create compute encoder." << std::endl;
        return;
    }

    size_t a_size = static_cast<size_t>(n_rows) * static_cast<size_t>((n_cols + 31) / 32) * 36;
    size_t x_size = static_cast<size_t>(n_cols) * sizeof(float);
    size_t y_size = static_cast<size_t>(n_rows) * sizeof(float);

    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> a_buffer = wrap_buffer(device, A, a_size, allocator_.get(), scope_active_);
    id<MTLBuffer> x_buffer = wrap_buffer(device, x, x_size, allocator_.get(), scope_active_);
    id<MTLBuffer> y_buffer = wrap_buffer(device, y, y_size, allocator_.get(), scope_active_);

    [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
    [encoder setBuffer:a_buffer offset:0 atIndex:0];
    [encoder setBuffer:x_buffer offset:0 atIndex:1];
    [encoder setBuffer:y_buffer offset:0 atIndex:2];

    int n_rows_int = (int)n_rows;
    int n_cols_int = (int)n_cols;
    [encoder setBytes:&n_rows_int length:sizeof(int) atIndex:3];
    [encoder setBytes:&n_cols_int length:sizeof(int) atIndex:4];

    MTLSize threadgroup_size = MTLSizeMake(32, 1, 1);
    MTLSize grid_size = MTLSizeMake(static_cast<NSUInteger>(n_rows) * 32, 1, 1);

    [encoder dispatchThreads:grid_size threadsPerThreadgroup:threadgroup_size];

    [encoder endEncoding];
    [command_buffer commit];
    if (scope_active_) {
        pending_scope_buffers_.push_back((__bridge_retained void*)command_buffer);
    } else {
        [command_buffer waitUntilCompleted];
    }

    // Zero-copy (wrap_buffer): only the misaligned copy-fallback needs a memcpy.
    if (y_buffer.contents != (const void*)y) {
        if (scope_active_) [command_buffer waitUntilCompleted];
        std::memcpy(y, (const float*)y_buffer.contents, y_size);
    }

}

// One shared lookup-tables buffer for all 9 IQ kernels (GEMV and D1
// dequant+transpose): grids concatenated at the IQ_T_* offsets. Built once
// into a MetalBackend member (the dispatch may run asynchronously in scope
// mode, so the tables must outlive the dispatch call).
static std::vector<uint8_t> build_iq_tables() {
    std::vector<uint8_t> tables(IQ_TABLES_TOTAL);
    std::memcpy(tables.data() + IQ_T_KMASK,   kmask_iq2xs,   sizeof(kmask_iq2xs));
    std::memcpy(tables.data() + IQ_T_KSIGNS,  ksigns_iq2xs,  sizeof(ksigns_iq2xs));
    std::memcpy(tables.data() + IQ_T_IQ2XXS,  iq2xxs_grid,   sizeof(iq2xxs_grid));
    std::memcpy(tables.data() + IQ_T_IQ2XS,   iq2xs_grid,    sizeof(iq2xs_grid));
    std::memcpy(tables.data() + IQ_T_IQ2S,    iq2s_grid,     sizeof(iq2s_grid));
    std::memcpy(tables.data() + IQ_T_IQ3XXS,  iq3xxs_grid,   sizeof(iq3xxs_grid));
    std::memcpy(tables.data() + IQ_T_IQ3S,    iq3s_grid,     sizeof(iq3s_grid));
    std::memcpy(tables.data() + IQ_T_IQ4NL,   kvalues_iq4nl, sizeof(kvalues_iq4nl));
    std::memcpy(tables.data() + IQ_T_IQ1S,    iq1s_grid,     sizeof(iq1s_grid));
    return tables;
}

void MetalBackend::dispatch_gemv_iq_raw(const char* pipeline_name, QuantType quant,
                                        const uint8_t* A, const float* x, float* y,
                                        int64_t n_rows, int64_t n_cols) {
    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] GEMV IQ raw: Backend not initialized." << std::endl;
        return;
    }

    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline(pipeline_name);
    if (!pipeline) {
        std::cerr << "[MetalBackend] GEMV IQ raw (" << pipeline_name << "): Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] GEMV IQ raw: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] GEMV IQ raw: Failed to create compute encoder." << std::endl;
        return;
    }

    QuantLayout L = quant_layout(quant);
    size_t a_size = static_cast<size_t>(n_rows) * static_cast<size_t>((n_cols + L.qk - 1) / L.qk) * (size_t)L.block_bytes;
    size_t x_size = static_cast<size_t>(n_cols) * sizeof(float);
    size_t y_size = static_cast<size_t>(n_rows) * sizeof(float);

    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> a_buffer = wrap_buffer(device, A, a_size, allocator_.get(), scope_active_);
    id<MTLBuffer> x_buffer = wrap_buffer(device, x, x_size, allocator_.get(), scope_active_);
    id<MTLBuffer> y_buffer = wrap_buffer(device, y, y_size, allocator_.get(), scope_active_);

    // One shared lookup-tables buffer for all 9 IQ kernels (buffer(3)).
    // Member (lazy-built): the tables must outlive the committed command
    // buffer, which runs asynchronously in scope mode.
    if (iq_tables_.empty()) iq_tables_ = build_iq_tables();
    id<MTLBuffer> grids_buffer = wrap_buffer(device, iq_tables_.data(), iq_tables_.size(), allocator_.get(), scope_active_);

    [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
    [encoder setBuffer:a_buffer offset:0 atIndex:0];
    [encoder setBuffer:x_buffer offset:0 atIndex:1];
    [encoder setBuffer:y_buffer offset:0 atIndex:2];
    [encoder setBuffer:grids_buffer offset:0 atIndex:3];

    int n_rows_int = (int)n_rows;
    int n_cols_int = (int)n_cols;
    [encoder setBytes:&n_rows_int length:sizeof(int) atIndex:4];
    [encoder setBytes:&n_cols_int length:sizeof(int) atIndex:5];

    MTLSize threadgroup_size = MTLSizeMake(32, 1, 1);
    MTLSize grid_size = MTLSizeMake(static_cast<NSUInteger>(n_rows) * 32, 1, 1);

    [encoder dispatchThreads:grid_size threadsPerThreadgroup:threadgroup_size];

    [encoder endEncoding];
    [command_buffer commit];
    if (scope_active_) {
        pending_scope_buffers_.push_back((__bridge_retained void*)command_buffer);
    } else {
        [command_buffer waitUntilCompleted];
    }

    // Zero-copy (wrap_buffer): only the misaligned copy-fallback needs a memcpy.
    if (y_buffer.contents != (const void*)y) {
        if (scope_active_) [command_buffer waitUntilCompleted];
        std::memcpy(y, (const float*)y_buffer.contents, y_size);
    }

}

void MetalBackend::dispatch_gemv(QuantType quant, const uint8_t* A, const float* x,
                                 float* y, int64_t n_rows, int64_t n_cols) {
    // Phase 1: real dispatcher (mirrors CPU dispatch_gemv, cpu_backend.h).
    // Implemented types run their dedicated Metal kernel on the raw bytes;
    // everything else that can decode uses the CPU dequant + GPU matmul
    // fallback, so no type is unreachable once capabilities().gemv is on.
    switch (quant) {
        case QuantType::FP32:
            // y = W * x with row-major W [n_rows, n_cols], N=1 column of x.
            dispatch_matmul(reinterpret_cast<const float*>(A), x, y,
                            n_rows, n_cols, 1);
            break;

        case QuantType::FP8_E5M2:
            dispatch_gemv_fp8_e5m2(A, x, y, n_rows, n_cols);
            break;

        case QuantType::Q4_0:
            dispatch_gemv_q4_0_raw(A, x, y, n_rows, n_cols);
            break;

        case QuantType::Q8_0:
            dispatch_gemv_q8_0_raw(A, x, y, n_rows, n_cols);
            break;

        case QuantType::Q2_K:
            dispatch_gemv_q2_k_raw(A, x, y, n_rows, n_cols);
            break;

        case QuantType::Q3_K:
            dispatch_gemv_q3_k_raw(A, x, y, n_rows, n_cols);
            break;

        case QuantType::Q4_K:
            dispatch_gemv_q4_k_raw(A, x, y, n_rows, n_cols);
            break;

        case QuantType::Q5_K:
            dispatch_gemv_q5_k_raw(A, x, y, n_rows, n_cols);
            break;

        case QuantType::Q6_K:
            dispatch_gemv_q6_k_raw(A, x, y, n_rows, n_cols);
            break;

        case QuantType::Q8_K:
            dispatch_gemv_q8_k_raw(A, x, y, n_rows, n_cols);
            break;

        case QuantType::Q4_1:
            dispatch_gemv_q4_1_raw(A, x, y, n_rows, n_cols);
            break;

        case QuantType::Q5_0:
            dispatch_gemv_q5_0_raw(A, x, y, n_rows, n_cols);
            break;

        case QuantType::Q5_1:
            dispatch_gemv_q5_1_raw(A, x, y, n_rows, n_cols);
            break;

        case QuantType::Q8_1:
            dispatch_gemv_q8_1_raw(A, x, y, n_rows, n_cols);
            break;

        // Phase 5: all 9 IQ types on raw bytes, sharing one lookup-tables buffer.
        case QuantType::IQ2_XXS:
            dispatch_gemv_iq_raw("gemv_iq2xxs", quant, A, x, y, n_rows, n_cols);
            break;
        case QuantType::IQ2_XS:
            dispatch_gemv_iq_raw("gemv_iq2xs", quant, A, x, y, n_rows, n_cols);
            break;
        case QuantType::IQ2_S:
            dispatch_gemv_iq_raw("gemv_iq2s", quant, A, x, y, n_rows, n_cols);
            break;
        case QuantType::IQ3_XXS:
            dispatch_gemv_iq_raw("gemv_iq3xxs", quant, A, x, y, n_rows, n_cols);
            break;
        case QuantType::IQ3_S:
            dispatch_gemv_iq_raw("gemv_iq3s", quant, A, x, y, n_rows, n_cols);
            break;
        case QuantType::IQ1_S:
            dispatch_gemv_iq_raw("gemv_iq1s", quant, A, x, y, n_rows, n_cols);
            break;
        case QuantType::IQ1_M:
            dispatch_gemv_iq_raw("gemv_iq1m", quant, A, x, y, n_rows, n_cols);
            break;
        case QuantType::IQ4_NL:
            dispatch_gemv_iq_raw("gemv_iq4nl", quant, A, x, y, n_rows, n_cols);
            break;
        case QuantType::IQ4_XS:
            dispatch_gemv_iq_raw("gemv_iq4xs", quant, A, x, y, n_rows, n_cols);
            break;

        default: {
            if (!can_dequant(quant)) {
                throw std::runtime_error(
                    "[MetalBackend] dispatch_gemv: no kernel and no dequant for "
                    "quantization type " + std::to_string(static_cast<int>(quant)));
            }

            {
                std::lock_guard<std::mutex> lock(gemv_fallback_warned_mutex_);
                if (gemv_fallback_warned_.insert(static_cast<int>(quant)).second) {
                    std::cerr << "[MetalBackend] dispatch_gemv: no dedicated Metal kernel for "
                              << "quantization type " << static_cast<int>(quant)
                              << "; using CPU dequant + GPU matmul fallback" << std::endl;
                }
            }

            // D5: weights are static — cache the dequant per (A, quant, shape)
            // instead of re-dequantizing the full matrix on every decode step.
            QuantLayout L = quant_layout(quant);
            float* tmp = nullptr;
            for (auto& entry : gemv_fallback_cache_) {
                if (entry.a == A && entry.quant == quant &&
                    entry.n_rows == n_rows && entry.n_cols == n_cols) {
                    tmp = entry.data.data();
                    break;
                }
            }
            if (!tmp) {
                GemvFallbackEntry entry;
                entry.a = A;
                entry.quant = quant;
                entry.n_rows = n_rows;
                entry.n_cols = n_cols;
                entry.data.resize(static_cast<size_t>(n_rows) * static_cast<size_t>(n_cols));
                for (int64_t r = 0; r < n_rows; ++r) {
                    int64_t blocks = (n_cols + L.qk - 1) / L.qk;
                    const uint8_t* row = A + r * blocks * L.block_bytes;
                    for (int64_t b = 0; b < blocks; ++b) {
                        const uint8_t* blk = row + b * L.block_bytes;
                        for (int64_t i = 0; i < L.qk && b * L.qk + i < n_cols; ++i) {
                            entry.data[static_cast<size_t>(r * n_cols + b * L.qk + i)] =
                                dequant_element(quant, blk, static_cast<int>(i));
                        }
                    }
                }
                gemv_fallback_cache_.push_back(std::move(entry));
                tmp = gemv_fallback_cache_.back().data.data();
            }
            dispatch_matmul(tmp, x, y, n_rows, n_cols, 1);
            break;
        }
    }
}

bool MetalBackend::supports_dequant_transpose(QuantType quant) const {
    // Exactly the types with a raw-A GEMV kernel (the D1 fused dequant+
    // transpose kernels share their dequant bodies). Everything else —
    // including decodable-but-not-yet-ported types — stays on the
    // dispatcher's CPU dequant + host-transpose path.
    switch (quant) {
        case QuantType::Q4_0:
        case QuantType::Q8_0:
        case QuantType::FP8_E5M2:
        case QuantType::Q2_K:
        case QuantType::Q3_K:
        case QuantType::Q4_K:
        case QuantType::Q5_K:
        case QuantType::Q6_K:
        case QuantType::Q8_K:
        case QuantType::Q4_1:
        case QuantType::Q5_0:
        case QuantType::Q5_1:
        case QuantType::Q8_1:
        case QuantType::NVFP4:
        case QuantType::Q2_0:
        case QuantType::IQ2_XXS:
        case QuantType::IQ2_XS:
        case QuantType::IQ2_S:
        case QuantType::IQ3_XXS:
        case QuantType::IQ3_S:
        case QuantType::IQ1_S:
        case QuantType::IQ1_M:
        case QuantType::IQ4_NL:
        case QuantType::IQ4_XS:
            return true;
        default:
            return false;
    }
}

void MetalBackend::dispatch_dequant_transpose(const uint8_t* raw_nk, QuantType quant,
                                              float* out_kn, int64_t K, int64_t N) {
    // Pipeline name per type; nullptr = not covered (callers gate on
    // supports_dequant_transpose, so this is a defensive stop, not a fallback).
    const char* pipeline_name = nullptr;
    bool is_iq = false;
    switch (quant) {
        case QuantType::Q4_0:    pipeline_name = "dequant_q4_0"; break;
        case QuantType::Q8_0:    pipeline_name = "dequant_q8_0"; break;
        case QuantType::FP8_E5M2: pipeline_name = "dequant_fp8_e5m2"; break;
        case QuantType::Q2_K:    pipeline_name = "dequant_q2_k"; break;
        case QuantType::Q3_K:    pipeline_name = "dequant_q3_k"; break;
        case QuantType::Q4_K:    pipeline_name = "dequant_q4_k"; break;
        case QuantType::Q5_K:    pipeline_name = "dequant_q5_k"; break;
        case QuantType::Q6_K:    pipeline_name = "dequant_q6_k"; break;
        case QuantType::Q8_K:    pipeline_name = "dequant_q8_k"; break;
        case QuantType::Q4_1:    pipeline_name = "dequant_q4_1"; break;
        case QuantType::Q5_0:    pipeline_name = "dequant_q5_0"; break;
        case QuantType::Q5_1:    pipeline_name = "dequant_q5_1"; break;
        case QuantType::Q8_1:    pipeline_name = "dequant_q8_1"; break;
        case QuantType::NVFP4:   pipeline_name = "dequant_nvfp4"; break;
        case QuantType::Q2_0:    pipeline_name = "dequant_q2_0"; break;
        case QuantType::IQ2_XXS: pipeline_name = "dequant_iq2xxs"; is_iq = true; break;
        case QuantType::IQ2_XS:  pipeline_name = "dequant_iq2xs";  is_iq = true; break;
        case QuantType::IQ2_S:   pipeline_name = "dequant_iq2s";   is_iq = true; break;
        case QuantType::IQ3_XXS: pipeline_name = "dequant_iq3xxs"; is_iq = true; break;
        case QuantType::IQ3_S:   pipeline_name = "dequant_iq3s";   is_iq = true; break;
        case QuantType::IQ1_S:   pipeline_name = "dequant_iq1s";   is_iq = true; break;
        case QuantType::IQ1_M:   pipeline_name = "dequant_iq1m";   is_iq = true; break;
        case QuantType::IQ4_NL:  pipeline_name = "dequant_iq4nl";  is_iq = true; break;
        case QuantType::IQ4_XS:  pipeline_name = "dequant_iq4xs";  is_iq = true; break;
        default:
            std::cerr << "[MetalBackend] dispatch_dequant_transpose: unsupported quant type "
                      << static_cast<int>(quant) << std::endl;
            return;
    }

    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] dequant+transpose: Backend not initialized." << std::endl;
        return;
    }

    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline(pipeline_name);
    if (!pipeline) {
        std::cerr << "[MetalBackend] dequant+transpose (" << pipeline_name << "): Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] dequant+transpose: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] dequant+transpose: Failed to create compute encoder." << std::endl;
        return;
    }

    QuantLayout L = quant_layout(quant);
    size_t a_size = static_cast<size_t>(N) * static_cast<size_t>((K + L.qk - 1) / L.qk) * (size_t)L.block_bytes;
    size_t out_size = static_cast<size_t>(K) * static_cast<size_t>(N) * sizeof(float);

    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> a_buffer = wrap_buffer(device, raw_nk, a_size, allocator_.get(), scope_active_);
    id<MTLBuffer> out_buffer = wrap_buffer(device, out_kn, out_size, allocator_.get(), scope_active_);

    // IQ family: the shared lookup-tables buffer sits at [[1]], shifting
    // Out/N/K to buffers (2)/(3)/(4). `iq_tables_` is a member that outlives the
    // committed command buffer — in scope mode the kernel runs asynchronously
    // past this function's return, so a function-local `tables` would dangle.
    id<MTLBuffer> tables_buffer = nil;
    if (is_iq) {
        if (iq_tables_.empty()) iq_tables_ = build_iq_tables();
        tables_buffer = wrap_buffer(device, iq_tables_.data(), iq_tables_.size(), allocator_.get(), scope_active_);
    }

    [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
    [encoder setBuffer:a_buffer offset:0 atIndex:0];
    if (is_iq) {
        [encoder setBuffer:tables_buffer offset:0 atIndex:1];
    }
    [encoder setBuffer:out_buffer offset:0 atIndex:(is_iq ? 2 : 1)];

    int n_int = (int)N;
    int k_int = (int)K;
    [encoder setBytes:&n_int length:sizeof(int) atIndex:(is_iq ? 3 : 2)];
    [encoder setBytes:&k_int length:sizeof(int) atIndex:(is_iq ? 4 : 3)];

    MTLSize threadgroup_size = MTLSizeMake(256, 1, 1);
    MTLSize grid_size = MTLSizeMake(static_cast<NSUInteger>(N), 1, 1);

    [encoder dispatchThreads:grid_size threadsPerThreadgroup:threadgroup_size];

    [encoder endEncoding];
    [command_buffer commit];
    if (scope_active_) {
        pending_scope_buffers_.push_back((__bridge_retained void*)command_buffer);
    } else {
        [command_buffer waitUntilCompleted];
    }

    // Zero-copy (wrap_buffer): only the misaligned copy-fallback needs a memcpy.
    if (out_buffer.contents != (const void*)out_kn) {
        if (scope_active_) [command_buffer waitUntilCompleted];
        std::memcpy(out_kn, (const float*)out_buffer.contents, out_size);
    }
}

bool MetalBackend::is_available() {
    return MTLCreateSystemDefaultDevice() != nil;
}

// ============================================================================
// Kernel capabilities — Metal supports all operations with MSL kernel
// implementations. The CPU fallback covers the rest.
// ============================================================================
KernelCapability MetalBackend::capabilities() const {
    KernelCapability caps;
    caps.add = true;
    caps.mul = true;
    caps.fill = true;
    caps.matmul = true;
    caps.rms_norm = true;
    caps.swiglu = true;
    caps.yarn_rope = true;
    caps.gemv_fp8_e5m2 = true;
    // Phase 1: dispatch_gemv is a real type switch (dedicated kernels for
    // Q8_0/Q4_0/FP8_E5M2, dequant+matmul fallback for everything decodable),
    // so the dispatcher can route single-token GEMV here.
    caps.gemv = true;
    // D1: fused dequant+transpose kernels for the 24 fused types (22
    // GEMV-covered + Q2_0 and NVFP4, which have no raw-A GEMV kernel),
    // and the b_is_nk matmul path (native [N,K] weights need no host transpose).
    caps.dequant_weight = true;
    caps.matmul_nk = true;
    caps.flash_attention = true;
    // D3: quantized-KV flash attention (KV stays in cache-type storage).
    caps.flash_attention_quant = true;
    caps.paged_attention = true;
    caps.paged_attention_cache = true;
    // FP8 and INT8 paged attention are stubs — not yet implemented
    caps.paged_attention_fp8 = false;
    caps.paged_attention_int8 = false;
    caps.fused_rms_norm_gemv = true;
    caps.fused_add_swiglu = true;
    return caps;
}

// ============================================================================
// Synchronize the Metal command queue.
//
// Waits for all pending compute commands to complete. This is equivalent
// to [commandBuffer waitUntilCompleted] in Metal, ensuring that any
// kernel dispatches have finished before the caller reads results.
// ============================================================================
void MetalBackend::synchronize() {
    if (command_queue_) {
        // Create a one-shot command buffer and wait for it to complete.
        // This synchronizes the entire command queue without issuing new work.
        id<MTLCommandBuffer> sync_buffer = [command_queue_->get() commandBuffer];
        if (sync_buffer) {
            [sync_buffer commit];
            [sync_buffer waitUntilCompleted];
        }
    }
}

// ============================================================================
// GPU scopes (D6-P5).
//
// Each dispatch already commits its own command buffer; in a scope the
// blocking wait is deferred here. Waiting in submission order on a single
// serialized queue is equivalent to today's per-dispatch waits — it only
// removes the CPU-GPU round trips between dispatches of a GPU island.
// ============================================================================
void MetalBackend::begin_gpu_scope() {
    if (scope_active_ || !command_queue_) return;
    scope_active_ = true;
    scope_wraps().clear();
}

void MetalBackend::end_gpu_scope() {
    if (!scope_active_) return;
    scope_active_ = false;
    for (void* raw : pending_scope_buffers_) {
        id<MTLCommandBuffer> buffer = (__bridge id<MTLCommandBuffer>)raw;
        [buffer waitUntilCompleted];
        CFRelease(raw);
    }
    pending_scope_buffers_.clear();
    // Only safe once every in-scope command buffer has completed: the cached
    // noCopy mappings are the only extra refs keeping those buffers alive.
    for (ScopeWrap& w : scope_wraps()) CFRelease(w.buffer);
    scope_wraps().clear();
}

} // namespace tekom
