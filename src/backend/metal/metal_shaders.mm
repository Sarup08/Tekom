// Split from metal_backend.mm (QSA task #9, .plan.md 2026-12-05) — every
// embedded MSL shader source + the pipeline registration table. Mechanical
// move, no behavior change. The dispatch TUs never see these strings: they
// fetch compiled pipelines by cache key via MetalBackend::get_or_create_pipeline.
#import <Metal/Metal.h>
#include "tekom/backend/metal/metal_backend.h"
#include "metal_internal.h"
#include <string>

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
// QSA variant of flash_attention_v2: the same kernel plus an additive
// selection mask ([M, N] row-major, 0 keep / -inf drop) folded into the
// scaled score. Kept as a SEPARATE compiled kernel instead of adding a
// guarded fold to the base source: MSL FP codegen is not guaranteed stable
// across source edits (the guarded fold shifted the f16 output by 1 ulp and
// broke the quant-kernel bit-exactness pin in
// tests/runtime/test_quantized_flash_attention.cpp), so the base kernel
// stays byte-identical and only this variant changes. Keep the two in sync.
// ============================================================================
static const char* FLASH_ATTN_V2_MASKED_SHADER_SOURCE = R"METAL(
#include <metal_stdlib>
using namespace metal;

// One thread per query row. A row is a (batch, head) pair; each thread computes a full
// attention row: dot products over head_dim, a 3-pass softmax (max, sum, weighted V),
// and the causal mask on logical positions. Indexing mirrors the CPU reference
// (cpu_backend.h) token-major layout: Q/Out are [batch, M, n_heads, K_dim] and
// K/V are [batch, N, n_kv_heads, K_dim] (the layout embd_to_attention produces),
// so the GPU output equals the CPU output.
kernel void flash_attention_v2_masked(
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
    constant const bool& has_mask [[buffer(17)]],
    device const float* mask [[buffer(18)]],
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
        if (has_mask) score += mask[(int64_t)i * N + j];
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
        if (has_mask) score += mask[(int64_t)i * N + j];
        int k_pos = has_positions ? positions[j] : j;
        if ((is_causal && k_pos > q_pos) || (window > 0 && k_pos < q_pos - window + 1)) continue;
        sum += exp(score - max_val);
    }
    for (int j = 0; j < N; ++j) {
        float score = 0.0f;
        device const float* k_row = K + kv_head_off + (int64_t)j * n_kv_heads * K_dim;
        for (int d = 0; d < K_dim; ++d) score += q_row[d] * k_row[d];
        score *= scale;
        if (has_mask) score += mask[(int64_t)i * N + j];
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
// Pipeline registration (the initialize_hardware kernel table)
// ============================================================================

// Compile all kernels. Each compiles independently: a failure logs the
// MSL compiler message to stderr and leaves the key out of
// pipeline_cache_, so the affected dispatch warns per call and the rest
// of the kernels still work.
void register_all_pipelines(MetalBackend& backend) {
    struct KernelDef { const char* source; const char* function_name; const char* cache_key; };
    const KernelDef kernels[] = {
        {FLASH_ATTN_V2_SHADER_SOURCE, "flash_attention_v2", "flash_attention_v2"},
        {FLASH_ATTN_V2_MASKED_SHADER_SOURCE, "flash_attention_v2_masked", "flash_attention_v2_masked"},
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
        backend.compile_pipeline(k.source, k.function_name, k.cache_key);
    }
}

} // namespace tekom
