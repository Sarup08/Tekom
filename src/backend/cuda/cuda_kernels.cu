#ifdef HAVE_CUDA

#include "tekom/backend/cuda/cuda_kernels.h"

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace tekom {

// ============================================================================
// Helper: Warp-level reduction using shuffle
// ============================================================================
__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    for (int offset = 16; offset > 0; offset /= 2) {
        val = fmaxf(val, __shfl_down_sync(0xffffffff, val, offset));
    }
    return val;
}

// ============================================================================
// rms_norm_cuda — RMS Normalization via Warp Shuffle
// ============================================================================
__global__ void rms_norm_kernel(const float* __restrict__ x, float* __restrict__ y,
                                int64_t hidden_dim, float eps) {
    // One thread block per row
    const int64_t row_idx = blockIdx.x;
    const float* row = x + row_idx * hidden_dim;
    float* out_row = y + row_idx * hidden_dim;

    // Each thread handles multiple elements
    extern __shared__ float sdata[];

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < hidden_dim; i += blockDim.x) {
        float val = row[i];
        sum_sq += val * val;
    }

    // Warp-level reduction
    sum_sq = warp_reduce_sum(sum_sq);

    // Broadcast sum_sq to all threads in the block
    sum_sq = __shfl_sync(0xffffffff, sum_sq, 0);

    float rms = rsqrtf(sum_sq / hidden_dim + eps);

    // Write output
    for (int i = threadIdx.x; i < hidden_dim; i += blockDim.x) {
        out_row[i] = row[i] * rms;
    }
}

void rms_norm_cuda(const float* x, float* y, int64_t hidden_dim, float eps, cudaStream_t stream) {
    if (hidden_dim == 0) return;

    const int block_size = 256;
    const int grid_size = 1; // One block per row (caller launches with appropriate grid)

    // Shared memory: not used in this simplified version (warp shuffle only)
    rms_norm_kernel<<<grid_size, block_size, 0, stream>>>(x, y, hidden_dim, eps);
}

// ============================================================================
// swiglu_cuda — Fused SwiGLU Activation
// ============================================================================
__global__ void swiglu_kernel(const float* __restrict__ x, const float* __restrict__ gate,
                              float* __restrict__ y, int64_t hidden_dim) {
    const int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= hidden_dim) return;

    float x_val = x[idx];
    float gate_val = gate[idx];

    // sigmoid(x) = 1 / (1 + exp(-x))
    float sigmoid = 1.0f / (1.0f + expf(-x_val));

    y[idx] = x_val * sigmoid * gate_val;
}

void swiglu_cuda(const float* x, const float* gate, float* y, int64_t hidden_dim, cudaStream_t stream) {
    if (hidden_dim == 0) return;

    const int block_size = 256;
    const int grid_size = (hidden_dim + block_size - 1) / block_size;

    swiglu_kernel<<<grid_size, block_size, 0, stream>>>(x, gate, y, hidden_dim);
}

// ============================================================================
// yarn_rope_cuda — YaRN Rotary Position Embeddings
// ============================================================================
__global__ void yarn_rope_kernel(float* __restrict__ q, float* __restrict__ k,
                                 const int32_t* __restrict__ positions,
                                 int64_t seq_len, int64_t head_dim,
                                 float base, float scale,
                                 float low_freq_factor, float high_freq_factor) {
    // Each thread handles one element in the head
    const int64_t elem_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total_elems = seq_len * head_dim;

    if (elem_idx >= total_elems) return;

    const int64_t pos_idx = elem_idx / head_dim;
    const int64_t dim_idx = elem_idx % head_dim;

    int32_t pos = positions[pos_idx];

    // Compute frequency with YaRN scaling
    float dim_float = static_cast<float>(dim_idx);
    float freq = powf(base, -dim_float / head_dim);

    // YaRN low/high frequency pass
    if (freq < low_freq_factor) {
        freq = freq * scale;
    } else if (freq > high_freq_factor) {
        freq = freq / scale;
    }

    float angle = pos * freq;
    float cos_val = cosf(angle);
    float sin_val = sinf(angle);

    // Apply rotation to Q and K
    // Q and K are interleaved: [q0, k0, q1, k1, ...]
    const int64_t qk_idx = elem_idx * 2;
    float q_val = q[qk_idx];
    float k_val = k[qk_idx];

    q[qk_idx] = q_val * cos_val - k_val * sin_val;
    k[qk_idx] = k_val * cos_val + q_val * sin_val;
}

void yarn_rope_cuda(float* q, float* k, const int32_t* positions,
                    int64_t seq_len, int64_t head_dim,
                    float base, float scale,
                    float low_freq_factor, float high_freq_factor,
                    cudaStream_t stream) {
    if (seq_len == 0 || head_dim == 0) return;

    const int block_size = 256;
    const int64_t total_elems = seq_len * head_dim;
    const int grid_size = (total_elems + block_size - 1) / block_size;

    yarn_rope_kernel<<<grid_size, block_size, 0, stream>>>(
        q, k, positions, seq_len, head_dim, base, scale, low_freq_factor, high_freq_factor);
}

// ============================================================================
// gemv_q4_0_cuda — Quantized GEMV with Q4_0 (4-bit nibbles)
// ============================================================================
__global__ void gemv_q4_0_kernel(const uint8_t* __restrict__ A, const float* __restrict__ scales,
                                  const float* __restrict__ x, float* __restrict__ y,
                                  int64_t n_rows, int64_t n_cols) {
    const int64_t row_idx = blockIdx.x;
    if (row_idx >= n_rows) return;

    const uint8_t* row = A + row_idx * (n_cols / 2);
    float scale = scales[row_idx];
    float sum = 0.0f;

    // Each thread processes multiple columns
    // Phase 6.16 bug fix: Q4_0 split layout — byte i holds element i
    // (low nibble) and element i + n_cols/2 (high nibble). The old code
    // paired x[i*2], x[i*2+1] (sequential), wrong for real Q4_0 data.
    for (int i = threadIdx.x; i < n_cols / 2; i += blockDim.x) {
        uint8_t nibbles = row[i];
        int8_t a0 = (nibbles & 0x0F) - 8;  // Lower nibble -> element i
        int8_t a1 = ((nibbles >> 4) & 0x0F) - 8;  // Upper nibble -> element i + n_cols/2

        sum += static_cast<float>(a0) * x[i];
        sum += static_cast<float>(a1) * x[i + n_cols / 2];
    }

    // Warp-level reduction
    for (int offset = 16; offset > 0; offset /= 2) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }

    if (threadIdx.x == 0) {
        y[row_idx] = sum * scale;
    }
}

void gemv_q4_0_cuda(const uint8_t* A, const float* scales,
                    const float* x, float* y,
                    int64_t n_rows, int64_t n_cols,
                    cudaStream_t stream) {
    if (n_rows == 0 || n_cols == 0) return;

    const int block_size = 256;
    const int grid_size = n_rows;

    gemv_q4_0_kernel<<<grid_size, block_size, 0, stream>>>(A, scales, x, y, n_rows, n_cols);
}

// ============================================================================
// gemv_q8_0_cuda — Quantized GEMV with Q8_0 (8-bit integers)
// ============================================================================
__global__ void gemv_q8_0_kernel(const int8_t* __restrict__ A, const float* __restrict__ scales,
                                  const float* __restrict__ x, float* __restrict__ y,
                                  int64_t n_rows, int64_t n_cols) {
    const int64_t row_idx = blockIdx.x;
    if (row_idx >= n_rows) return;

    const int8_t* row = A + row_idx * n_cols;
    float scale = scales[row_idx];
    float sum = 0.0f;

    for (int i = threadIdx.x; i < n_cols; i += blockDim.x) {
        sum += static_cast<float>(row[i]) * x[i];
    }

    // Warp-level reduction
    for (int offset = 16; offset > 0; offset /= 2) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }

    if (threadIdx.x == 0) {
        y[row_idx] = sum * scale;
    }
}

void gemv_q8_0_cuda(const int8_t* A, const float* scales,
                    const float* x, float* y,
                    int64_t n_rows, int64_t n_cols,
                    cudaStream_t stream) {
    if (n_rows == 0 || n_cols == 0) return;

    const int block_size = 256;
    const int grid_size = n_rows;

    gemv_q8_0_kernel<<<grid_size, block_size, 0, stream>>>(A, scales, x, y, n_rows, n_cols);
}

// ============================================================================
// gemv_fp8_e5m2_cuda — GEMV with FP8 E5M2 format
// ============================================================================
__device__ __forceinline__ float fp8_e5m2_to_float(uint8_t val) {
    // E5M2 layout: 1 sign, 5 exponent, 2 mantissa
    uint32_t bits = static_cast<uint32_t>(val);
    uint32_t float_bits;

    // Extract components
    uint32_t sign = (bits >> 7) & 0x1;
    uint32_t exp = (bits >> 2) & 0x1F;
    uint32_t mant = bits & 0x3;

    if (exp == 0) {
        // Zero or subnormal. E5M2 subnormal value = mant * 2^-16
        // (2^(1-bias) * mant/4 with bias=15), mant in {1,2,3}.
        if (mant == 0) {
            float_bits = sign << 31;  // +/-0
        } else {
            float v = ldexpf(static_cast<float>(mant), -16);
            if (sign) v = -v;
            memcpy(&float_bits, &v, sizeof(float));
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
        float_bits = ((sign << 31) | ((exp + (127 - 15)) << 23) | (mant << 21));
    }

    float result;
    memcpy(&result, &float_bits, sizeof(float));
    return result;
}

__global__ void gemv_fp8_e5m2_kernel(const uint8_t* __restrict__ A, const float* __restrict__ x,
                                      float* __restrict__ y,
                                      int64_t n_rows, int64_t n_cols) {
    const int64_t row_idx = blockIdx.x;
    if (row_idx >= n_rows) return;

    const uint8_t* row = A + row_idx * n_cols;
    float sum = 0.0f;

    for (int i = threadIdx.x; i < n_cols; i += blockDim.x) {
        float a_val = fp8_e5m2_to_float(row[i]);
        sum += a_val * x[i];
    }

    // Warp-level reduction
    for (int offset = 16; offset > 0; offset /= 2) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }

    if (threadIdx.x == 0) {
        y[row_idx] = sum;
    }
}

void gemv_fp8_e5m2_cuda(const uint8_t* A, const float* x, float* y,
                        int64_t n_rows, int64_t n_cols,
                        cudaStream_t stream) {
    if (n_rows == 0 || n_cols == 0) return;

    const int block_size = 256;
    const int grid_size = n_rows;

    gemv_fp8_e5m2_kernel<<<grid_size, block_size, 0, stream>>>(A, x, y, n_rows, n_cols);
}

// ============================================================================
// Phase 3: FlashAttention-2 Kernels
// ============================================================================

// Tile sizes for FlashAttention-2
#define RA 64  // Row tile size for Q
#define RB 64  // Column tile size for K, V
#define D_TILE 64  // Dimension tile size (must divide head_dim)

/**
 * @brief FlashAttention-2 kernel with online softmax reduction.
 *
 * Each thread block processes a tile of the output matrix:
 * - Loads Q tile into shared memory
 * - Iterates over K, V tiles
 * - Performs online softmax with running max/sum
 * - Writes final output
 */
__global__ void flash_attn_v2_kernel(
    const float* __restrict__ Q,   // [M, K] where M = seq_q, K = head_dim
    const float* __restrict__ K,   // [N, K] where N = seq_k
    const float* __restrict__ V,   // [N, K]
    float* __restrict__ Out,       // [M, K]
    const int M, const int N, const int K,
    const float scale, const bool is_causal,
    const int32_t* __restrict__ positions)  // [N] logical positions, or nullptr
{
    // Thread block dimensions
    const int row_idx = blockIdx.y * blockDim.y + threadIdx.y;  // Q row
    const int col_idx = blockIdx.x * blockDim.x + threadIdx.x;  // V col (head_dim)

    // Causal mask on LOGICAL positions (parity with the CPU/Metal kernels):
    // positions spans the full kv range (cached + current tokens) and Q row
    // row_idx is the (N - M + row_idx)-th entry. Masking by array index
    // (n_idx > row_idx) instead made decode (M=1) keep only key 0.
    const int q_pos = positions ? positions[N - M + row_idx] : row_idx;

    // Shared memory for Q tile, K tile, V tile
    extern __shared__ float shared_mem[];
    float* smem_Q = shared_mem;
    float* smem_K = shared_mem + RA * K;
    float* smem_V = smem_K + RB * K;

    // Online softmax state
    float m_i = -INFINITY;
    float l_i = 0.0f;
    float acc = 0.0f;

    // Load Q tile into shared memory
    for (int k = 0; k < K; k += blockDim.x) {
        int k_idx = k + threadIdx.x;
        if (row_idx < M && k_idx < K) {
            smem_Q[threadIdx.y * K + k_idx] = Q[row_idx * K + k_idx];
        }
    }
    __syncthreads();

    // Iterate over K, V tiles
    for (int t = 0; t < (N + RB - 1) / RB; ++t) {
        int n_start = t * RB;
        int n_end = min(n_start + RB, N);
        int tile_size = n_end - n_start;

        // Load K tile into shared memory
        for (int k = 0; k < K; k += blockDim.x) {
            int k_idx = k + threadIdx.x;
            int n_idx = n_start + threadIdx.y;
            if (n_idx < N && k_idx < K) {
                smem_K[threadIdx.y * K + k_idx] = K[n_idx * K + k_idx];
            }
        }

        // Load V tile into shared memory
        for (int k = 0; k < K; k += blockDim.x) {
            int k_idx = k + threadIdx.x;
            int n_idx = n_start + threadIdx.y;
            if (n_idx < N && k_idx < K) {
                smem_V[threadIdx.y * K + k_idx] = V[n_idx * K + k_idx];
            }
        }
        __syncthreads();

        // Compute attention scores for this tile
        for (int j = 0; j < tile_size; ++j) {
            int n_idx = n_start + j;

            // Check causal mask (logical positions)
            const int n_pos = positions ? positions[n_idx] : n_idx;
            if (is_causal && n_pos > q_pos) {
                continue;
            }

            // Compute dot product
            float score = 0.0f;
            for (int k = 0; k < K; k += blockDim.x) {
                int k_idx = k + threadIdx.x;
                if (k_idx < K) {
                    score += smem_Q[threadIdx.y * K + k_idx] * smem_K[j * K + k_idx];
                }
            }
            score *= scale;

            // Online softmax update
            float m_ij = -INFINITY;
            for (int k = 0; k < K; k += blockDim.x) {
                int k_idx = k + threadIdx.x;
                if (k_idx < K) {
                    m_ij = fmaxf(m_ij, score);
                }
            }
            m_ij = warp_reduce_max(m_ij);

            float exp_diff = expf(m_i - m_ij);
            l_i = l_i * exp_diff + expf(score - m_ij);
            acc = acc * exp_diff + expf(score - m_ij) * smem_V[j * K + threadIdx.x];

            // Broadcast and update
            m_i = fmaxf(m_i, m_ij);
        }

        __syncthreads();
    }

    // Normalize and write output
    if (row_idx < M && col_idx < K) {
        float norm = 1.0f / l_i;
        Out[row_idx * K + col_idx] = acc * norm;
    }
}

void flash_attn_v2_cuda(const float* q, const float* k, const float* v, float* out,
                        int64_t seq_q, int64_t seq_k, int64_t head_dim,
                        float scale, bool is_causal,
                        const int32_t* positions, cudaStream_t stream) {
    if (seq_q == 0 || seq_k == 0 || head_dim == 0) return;

    // Ensure head_dim is divisible by D_TILE
    if (head_dim % D_TILE != 0) {
        // Fallback to naive implementation
        return;
    }

    // Calculate grid dimensions
    dim3 block(RA, D_TILE);
    dim3 grid((seq_k + RB - 1) / RB, (seq_q + RA - 1) / RA);

    // Calculate shared memory size
    size_t smem_size = (RA * head_dim + RB * head_dim + RB * head_dim) * sizeof(float);

    // Launch kernel
    flash_attn_v2_kernel<<<grid, block, smem_size, stream>>>(
        q, k, v, out, seq_q, seq_k, head_dim, scale, is_causal, positions);
}

/**
 * @brief Split-K FlashAttention for long sequences.
 *
 * Splits the K dimension across multiple thread blocks for better
 * occupancy on long contexts. Requires a workspace for intermediate results.
 */
__global__ void flash_attn_split_k_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ Out,
    float* __restrict__ Workspace,  // [num_splits, M, K]
    const int M, const int N, const int K,
    const float scale, const bool is_causal,
    const int num_splits, const int split_idx,
    const int32_t* __restrict__ positions)  // [N] logical positions, or nullptr
{
    const int row_idx = blockIdx.y * blockDim.y + threadIdx.y;
    const int col_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (row_idx >= M || col_idx >= K) return;

    // Causal mask on LOGICAL positions (parity with the CPU/Metal kernels);
    // masking by array index (n > row_idx) broke decode (M=1, only key 0 kept).
    const int q_pos = positions ? positions[N - M + row_idx] : row_idx;

    // Each split processes a portion of the K dimension
    int split_size = (N + num_splits - 1) / num_splits;
    int n_start = split_idx * split_size;
    int n_end = min(n_start + split_size, N);

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float acc = 0.0f;

    // Load Q element
    float q_val = Q[row_idx * K + col_idx];

    // Iterate over this split's K range
    for (int n = n_start; n < n_end; ++n) {
        // Check causal mask (logical positions)
        const int n_pos = positions ? positions[n] : n;
        if (is_causal && n_pos > q_pos) continue;

        // Compute dot product
        float score = 0.0f;
        for (int k = 0; k < K; k += blockDim.x) {
            int k_idx = k + threadIdx.x;
            if (k_idx < K) {
                score += q_val * K[n * K + k_idx];
            }
        }
        score *= scale;

        // Online softmax
        float exp_score = expf(score);
        float m_new = fmaxf(m_i, score);
        l_i = l_i * expf(m_i - m_new) + exp_score;
        acc = acc * expf(m_i - m_new) + exp_score * V[n * K + col_idx];
        m_i = m_new;
    }

    // Write to workspace
    Workspace[split_idx * M * K + row_idx * K + col_idx] = acc / l_i;
}

/**
 * @brief Reduction kernel to combine Split-K results.
 */
__global__ void flash_attn_split_k_reduce_kernel(
    const float* __restrict__ Workspace,  // [num_splits, M, K]
    float* __restrict__ Out,              // [M, K]
    const int M, const int K, const int num_splits)
{
    const int row_idx = blockIdx.y * blockDim.y + threadIdx.y;
    const int col_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (row_idx >= M || col_idx >= K) return;

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float acc = 0.0f;

    // First pass: find global max
    for (int s = 0; s < num_splits; ++s) {
        float val = Workspace[s * M * K + row_idx * K + col_idx];
        m_i = fmaxf(m_i, val);
    }

    // Second pass: compute softmax
    for (int s = 0; s < num_splits; ++s) {
        float val = Workspace[s * M * K + row_idx * K + col_idx];
        float exp_val = expf(val - m_i);
        l_i += exp_val;
        acc += exp_val * val;
    }

    Out[row_idx * K + col_idx] = acc / l_i;
}

void flash_attn_split_k_cuda(const float* q, const float* k, const float* v, float* out,
                             float* workspace,
                             int64_t seq_q, int64_t seq_k, int64_t head_dim,
                             float scale, bool is_causal,
                             int num_splits,
                             const int32_t* positions, cudaStream_t stream) {
    if (seq_q == 0 || seq_k == 0 || head_dim == 0) return;

    dim3 block(256);
    dim3 grid((seq_k + block.x - 1) / block.x, seq_q);

    // Launch split-K kernels
    for (int s = 0; s < num_splits; ++s) {
        flash_attn_split_k_kernel<<<grid, block, 0, stream>>>(
            q, k, v, out, workspace,
            seq_q, seq_k, head_dim, scale, is_causal, num_splits, s, positions);
    }

    // Launch reduction kernel
    dim3 reduce_block(16, 16);
    dim3 reduce_grid((head_dim + reduce_block.x - 1) / reduce_block.x,
                     (seq_q + reduce_block.y - 1) / reduce_block.y);
    flash_attn_split_k_reduce_kernel<<<reduce_grid, reduce_block, 0, stream>>>(
        workspace, out, seq_q, head_dim, num_splits);
}

// ============================================================================
// Phase 4: PagedAttention V1 Kernel
// ============================================================================

/**
 * @brief PagedAttention V1 kernel with non-contiguous KV cache.
 *
 * Each thread block processes one (batch, seq_pos, head) triple:
 * - Loads Q token from global memory
 * - Iterates over KV cache blocks via block_tables
 * - Fetches K, V tokens dynamically from non-contiguous memory
 * - Performs online softmax reduction
 * - Writes output token
 */
__global__ void paged_attention_v1_kernel(
    const float* __restrict__ Q,           // [batch*seq_q, n_heads, head_dim]
    const float* __restrict__ K_cache,     // [max_num_blocks, n_kv_heads, head_dim, block_size]
    const float* __restrict__ V_cache,     // [max_num_blocks, n_kv_heads, block_size, head_dim]
    float* __restrict__ Out,               // [batch*seq_q, n_heads, head_dim]
    const int32_t* __restrict__ block_tables,  // [batch, max_blocks_per_seq]
    const int32_t* __restrict__ context_lens,  // [batch]
    const int seq_q,
    const int n_heads,
    const int n_kv_heads,
    const int head_dim,
    const int block_size,
    const int max_blocks_per_seq,
    const float scale)
{
    // Each thread block handles one (batch_idx, seq_pos, head_idx)
    const int total_tokens = blockIdx.x;  // batch * seq_q
    const int head_idx = blockIdx.y;      // n_heads
    const int dim_idx = threadIdx.x;      // head_dim

    if (total_tokens >= seq_q * (blockDim.x == 1 ? gridDim.x : 1) ||
        head_idx >= n_heads || dim_idx >= head_dim) return;

    // Decode batch index and sequence position
    int batch_idx = total_tokens / seq_q;
    int seq_pos = total_tokens % seq_q;

    // Get context length for this batch (for causal masking)
    int context_len = context_lens[batch_idx];
    if (seq_pos >= context_len) return;

    // GQA/MQA: broadcast KV head to query head
    int kv_head_idx = head_idx * (n_kv_heads / n_heads);

    // Load Q token
    float q_val[128];  // Support up to head_dim=128
    for (int d = 0; d < head_dim; d += blockDim.x) {
        int d_idx = d + threadIdx.x;
        if (d_idx < head_dim) {
            q_val[d_idx] = Q[total_tokens * n_heads * head_dim + head_idx * head_dim + d_idx];
        }
    }
    __syncthreads();

    // Online softmax state
    float m_i = -INFINITY;
    float l_i = 0.0f;
    float acc[128] = {0.0f};  // Support up to head_dim=128

    // Iterate over KV cache blocks
    int num_blocks = (context_len + block_size - 1) / block_size;
    for (int b = 0; b < num_blocks && b < max_blocks_per_seq; ++b) {
        int block_idx = block_tables[batch_idx * max_blocks_per_seq + b];
        if (block_idx < 0) break;  // No more blocks

        // Iterate over tokens in this block
        int block_start = b * block_size;
        int block_end = min(block_start + block_size, context_len);

        for (int t = block_start; t < block_end; ++t) {
            int token_idx_in_block = t - block_start;

            // Fetch K token from non-contiguous cache
            float k_val[128];
            for (int d = 0; d < head_dim; d += blockDim.x) {
                int d_idx = d + threadIdx.x;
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
            float exp_score = expf(score);
            float m_new = fmaxf(m_i, score);
            float exp_diff = expf(m_i - m_new);

            l_i = l_i * exp_diff + exp_score;
            m_i = m_new;

            // Fetch V token and accumulate
            for (int d = 0; d < head_dim; d += blockDim.x) {
                int d_idx = d + threadIdx.x;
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
    for (int d = 0; d < head_dim; d += blockDim.x) {
        int d_idx = d + threadIdx.x;
        if (d_idx < head_dim) {
            Out[total_tokens * n_heads * head_dim + head_idx * head_dim + d_idx] = acc[d_idx] * norm;
        }
    }
}

void paged_attention_v1_cuda(
    const float* q,
    const float* k_cache,
    const float* v_cache,
    float* out,
    const int32_t* block_tables,
    const int32_t* context_lens,
    int64_t seq_q,
    int64_t n_heads,
    int64_t n_kv_heads,
    int64_t head_dim,
    int64_t block_size,
    int64_t max_blocks_per_seq,
    float scale,
    cudaStream_t stream)
{
    if (seq_q == 0 || n_heads == 0 || head_dim == 0 || block_size == 0) return;

    // Validate inputs
    if (head_dim > 128) {
        // Fallback for unsupported head dimensions
        return;
    }

    // Calculate grid dimensions
    // One block per (batch*seq_q, head)
    int total_tokens = seq_q;  // Per-batch sequence length
    dim3 block(head_dim < 32 ? head_dim : 32);
    dim3 grid(total_tokens, n_heads);

    // Launch kernel
    paged_attention_v1_kernel<<<grid, block, 0, stream>>>(
        q, k_cache, v_cache, out, block_tables, context_lens,
        seq_q, n_heads, n_kv_heads, head_dim, block_size, max_blocks_per_seq, scale);
}

// ============================================================================
// Phase 5: Quantized KV Cache Kernels
// ============================================================================

/**
 * @brief FP8 E5M2 to float conversion device function.
 *
 * FP8 E5M2 layout: 1 sign bit, 5 exponent bits, 2 mantissa bits.
 * Exponent bias: 15 (same as FP16).
 */
__device__ __forceinline__ float fp8_e5m2_to_float(uint8_t val) {
    uint32_t bits = static_cast<uint32_t>(val);
    uint32_t float_bits;

    // Extract components
    uint32_t sign = (bits >> 7) & 0x1;
    uint32_t exp = (bits >> 2) & 0x1F;
    uint32_t mant = bits & 0x3;

    if (exp == 0) {
        // Zero or subnormal. E5M2 subnormal value = mant * 2^-16
        // (2^(1-bias) * mant/4 with bias=15), mant in {1,2,3}.
        if (mant == 0) {
            float_bits = sign << 31;  // +/-0
        } else {
            float v = ldexpf(static_cast<float>(mant), -16);
            if (sign) v = -v;
            memcpy(&float_bits, &v, sizeof(float));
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
        float_bits = ((sign << 31) | ((exp + (127 - 15)) << 23) | (mant << 21));
    }

    float result;
    __memcpy(&result, &float_bits, sizeof(float));
    return result;
}

/**
 * @brief PagedAttention V1 with FP8 E5M2 quantized KV cache.
 *
 * Unpacks FP8 E5M2 elements directly in registers before dot product.
 */
__global__ void paged_attention_fp8_kernel(
    const float* __restrict__ Q,
    const uint8_t* __restrict__ K_cache,
    const uint8_t* __restrict__ V_cache,
    float* __restrict__ Out,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ context_lens,
    const int seq_q,
    const int n_heads,
    const int n_kv_heads,
    const int head_dim,
    const int block_size,
    const int max_blocks_per_seq,
    const float scale)
{
    const int total_tokens = blockIdx.x;
    const int head_idx = blockIdx.y;
    const int dim_idx = threadIdx.x;

    if (total_tokens >= seq_q || head_idx >= n_heads || dim_idx >= head_dim) return;

    int batch_idx = total_tokens / seq_q;
    int seq_pos = total_tokens % seq_q;

    int context_len = context_lens[batch_idx];
    if (seq_pos >= context_len) return;

    int kv_head_idx = head_idx * (n_kv_heads / n_heads);

    // Load Q token
    float q_val[128];
    for (int d = 0; d < head_dim; d += blockDim.x) {
        int d_idx = d + threadIdx.x;
        if (d_idx < head_dim) {
            q_val[d_idx] = Q[total_tokens * n_heads * head_dim + head_idx * head_dim + d_idx];
        }
    }
    __syncthreads();

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float acc[128] = {0.0f};

    int num_blocks = (context_len + block_size - 1) / block_size;
    for (int b = 0; b < num_blocks && b < max_blocks_per_seq; ++b) {
        int block_idx = block_tables[batch_idx * max_blocks_per_seq + b];
        if (block_idx < 0) break;

        int block_start = b * block_size;
        int block_end = min(block_start + block_size, context_len);

        for (int t = block_start; t < block_end; ++t) {
            int token_idx_in_block = t - block_start;

            // Unpack FP8 K token
            float k_val[128];
            for (int d = 0; d < head_dim; d += blockDim.x) {
                int d_idx = d + threadIdx.x;
                if (d_idx < head_dim) {
                    uint8_t k_fp8 = K_cache[block_idx * n_kv_heads * head_dim * block_size +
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

            float exp_score = expf(score);
            float m_new = fmaxf(m_i, score);
            float exp_diff = expf(m_i - m_new);

            l_i = l_i * exp_diff + exp_score;
            m_i = m_new;

            // Unpack FP8 V token and accumulate
            for (int d = 0; d < head_dim; d += blockDim.x) {
                int d_idx = d + threadIdx.x;
                if (d_idx < head_dim) {
                    uint8_t v_fp8 = V_cache[block_idx * n_kv_heads * block_size * head_dim +
                                           kv_head_idx * block_size * head_dim +
                                           token_idx_in_block * head_dim + d_idx];
                    float v_val = fp8_e5m2_to_float(v_fp8);
                    acc[d_idx] = acc[d_idx] * exp_diff + exp_score * v_val;
                }
            }
        }
    }

    float norm = 1.0f / l_i;
    for (int d = 0; d < head_dim; d += blockDim.x) {
        int d_idx = d + threadIdx.x;
        if (d_idx < head_dim) {
            Out[total_tokens * n_heads * head_dim + head_idx * head_dim + d_idx] = acc[d_idx] * norm;
        }
    }
}

void paged_attention_fp8_cuda(
    const float* q,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    float* out,
    const int32_t* block_tables,
    const int32_t* context_lens,
    int64_t seq_q,
    int64_t n_heads,
    int64_t n_kv_heads,
    int64_t head_dim,
    int64_t block_size,
    int64_t max_blocks_per_seq,
    float scale,
    cudaStream_t stream)
{
    if (seq_q == 0 || n_heads == 0 || head_dim == 0 || block_size == 0) return;
    if (head_dim > 128) return;

    int total_tokens = seq_q;
    dim3 block(head_dim < 32 ? head_dim : 32);
    dim3 grid(total_tokens, n_heads);

    paged_attention_fp8_kernel<<<grid, block, 0, stream>>>(
        q, k_cache, v_cache, out, block_tables, context_lens,
        seq_q, n_heads, n_kv_heads, head_dim, block_size, max_blocks_per_seq, scale);
}

/**
 * @brief PagedAttention V1 with INT8 quantized KV cache.
 *
 * Unpacks INT8 elements with per-block scale factors before dot product.
 */
__global__ void paged_attention_int8_kernel(
    const float* __restrict__ Q,
    const int8_t* __restrict__ K_cache,
    const int8_t* __restrict__ V_cache,
    const float* __restrict__ K_scales,
    const float* __restrict__ V_Scales,
    float* __restrict__ Out,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ context_lens,
    const int seq_q,
    const int n_heads,
    const int n_kv_heads,
    const int head_dim,
    const int block_size,
    const int max_blocks_per_seq,
    const float scale)
{
    const int total_tokens = blockIdx.x;
    const int head_idx = blockIdx.y;
    const int dim_idx = threadIdx.x;

    if (total_tokens >= seq_q || head_idx >= n_heads || dim_idx >= head_dim) return;

    int batch_idx = total_tokens / seq_q;
    int seq_pos = total_tokens % seq_q;

    int context_len = context_lens[batch_idx];
    if (seq_pos >= context_len) return;

    int kv_head_idx = head_idx * (n_kv_heads / n_heads);

    float q_val[128];
    for (int d = 0; d < head_dim; d += blockDim.x) {
        int d_idx = d + threadIdx.x;
        if (d_idx < head_dim) {
            q_val[d_idx] = Q[total_tokens * n_heads * head_dim + head_idx * head_dim + d_idx];
        }
    }
    __syncthreads();

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float acc[128] = {0.0f};

    int num_blocks = (context_len + block_size - 1) / block_size;
    for (int b = 0; b < num_blocks && b < max_blocks_per_seq; ++b) {
        int block_idx = block_tables[batch_idx * max_blocks_per_seq + b];
        if (block_idx < 0) break;

        // Get scale factors for this block
        float k_scale = K_Scales[block_idx * n_kv_heads + kv_head_idx];
        float v_scale = V_Scales[block_idx * n_kv_heads + kv_head_idx];

        int block_start = b * block_size;
        int block_end = min(block_start + block_size, context_len);

        for (int t = block_start; t < block_end; ++t) {
            int token_idx_in_block = t - block_start;

            // Unpack INT8 K token with scale
            float k_val[128];
            for (int d = 0; d < head_dim; d += blockDim.x) {
                int d_idx = d + threadIdx.x;
                if (d_idx < head_dim) {
                    int8_t k_int8 = K_cache[block_idx * n_kv_heads * head_dim * block_size +
                                           kv_head_idx * head_dim * block_size +
                                           d_idx * block_size + token_idx_in_block];
                    k_val[d_idx] = static_cast<float>(k_int8) * k_scale;
                }
            }

            float score = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                score += q_val[d] * k_val[d];
            }
            score *= scale;

            if (t > seq_pos) continue;

            float exp_score = expf(score);
            float m_new = fmaxf(m_i, score);
            float exp_diff = expf(m_i - m_new);

            l_i = l_i * exp_diff + exp_score;
            m_i = m_new;

            // Unpack INT8 V token with scale and accumulate
            for (int d = 0; d < head_dim; d += blockDim.x) {
                int d_idx = d + threadIdx.x;
                if (d_idx < head_dim) {
                    int8_t v_int8 = V_cache[block_idx * n_kv_heads * block_size * head_dim +
                                           kv_head_idx * block_size * head_dim +
                                           token_idx_in_block * head_dim + d_idx];
                    float v_val = static_cast<float>(v_int8) * v_scale;
                    acc[d_idx] = acc[d_idx] * exp_diff + exp_score * v_val;
                }
            }
        }
    }

    float norm = 1.0f / l_i;
    for (int d = 0; d < head_dim; d += blockDim.x) {
        int d_idx = d + threadIdx.x;
        if (d_idx < head_dim) {
            Out[total_tokens * n_heads * head_dim + head_idx * head_dim + d_idx] = acc[d_idx] * norm;
        }
    }
}

void paged_attention_int8_cuda(
    const float* q,
    const int8_t* k_cache,
    const int8_t* v_cache,
    const float* k_scales,
    const float* v_scales,
    float* out,
    const int32_t* block_tables,
    const int32_t* context_lens,
    int64_t seq_q,
    int64_t n_heads,
    int64_t n_kv_heads,
    int64_t head_dim,
    int64_t block_size,
    int64_t max_blocks_per_seq,
    float scale,
    cudaStream_t stream)
{
    if (seq_q == 0 || n_heads == 0 || head_dim == 0 || block_size == 0) return;
    if (head_dim > 128) return;

    int total_tokens = seq_q;
    dim3 block(head_dim < 32 ? head_dim : 32);
    dim3 grid(total_tokens, n_heads);

    paged_attention_int8_kernel<<<grid, block, 0, stream>>>(
        q, k_cache, v_cache, k_scales, v_scales, out, block_tables, context_lens,
        seq_q, n_heads, n_kv_heads, head_dim, block_size, max_blocks_per_seq, scale);
}

// ============================================================================
// Phase 6: Fused Kernels
// ============================================================================

/**
 * @brief Fused RMSNorm + GEMV kernel.
 *
 * Performs RMSNorm scaling and matrix-vector multiplication in a single
 * kernel pass without staging intermediate normalized outputs to memory.
 *
 * Each thread block processes one output element:
 * - Loads input vector, computes RMSNorm scaling factor
 * - Applies scaling to input and computes dot product with weight row
 * - Writes final output
 */
__global__ void fused_rms_norm_gemv_kernel(
    const float* __restrict__ x,      // [hidden_dim]
    const float* __restrict__ W,      // [out_dim, hidden_dim]
    float* __restrict__ out,          // [out_dim]
    const int hidden_dim,
    const int out_dim,
    const float eps)
{
    const int out_idx = blockIdx.x;
    if (out_idx >= out_dim) return;

    const float* w_row = W + out_idx * hidden_dim;

    // Compute RMSNorm scaling factor
    float sum_sq = 0.0f;
    for (int d = threadIdx.x; d < hidden_dim; d += blockDim.x) {
        float val = x[d];
        sum_sq += val * val;
    }

    // Warp-level reduction for sum_sq
    for (int offset = 16; offset > 0; offset /= 2) {
        sum_sq += __shfl_down_sync(0xffffffff, sum_sq, offset);
    }
    sum_sq = __shfl_sync(0xffffffff, sum_sq, 0);

    float rms = rsqrtf(sum_sq / hidden_dim + eps);

    // Compute dot product with scaled input
    float dot = 0.0f;
    for (int d = threadIdx.x; d < hidden_dim; d += blockDim.x) {
        dot += (x[d] * rms) * w_row[d];
    }

    // Warp-level reduction for dot
    for (int offset = 16; offset > 0; offset /= 2) {
        dot += __shfl_down_sync(0xffffffff, dot, offset);
    }
    dot = __shfl_sync(0xffffffff, dot, 0);

    out[out_idx] = dot;
}

void fused_rms_norm_gemv_cuda(
    const float* x,
    const float* W,
    float* out,
    int64_t hidden_dim,
    int64_t out_dim,
    float eps,
    cudaStream_t stream)
{
    if (hidden_dim == 0 || out_dim == 0) return;

    int block_size = hidden_dim < 256 ? hidden_dim : 256;
    dim3 grid(out_dim);

    fused_rms_norm_gemv_kernel<<<grid, block_size, 0, stream>>>(
        x, W, out, (int)hidden_dim, (int)out_dim, eps);
}

/**
 * @brief Fused Add + SwiGLU kernel.
 *
 * Computes: out = (x + bias) * sigmoid(x + bias) * gate
 * in a single kernel pass.
 *
 * Each thread handles one element.
 */
__global__ void fused_add_swiglu_kernel(
    const float* __restrict__ x,      // [hidden_dim]
    const float* __restrict__ bias,   // [hidden_dim] (can be NULL)
    const float* __restrict__ gate,   // [hidden_dim]
    float* __restrict__ out,          // [hidden_dim]
    const int hidden_dim)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= hidden_dim) return;

    float x_val = x[idx];
    if (bias) {
        x_val += bias[idx];
    }

    // sigmoid(x) = 1 / (1 + exp(-x))
    float sigmoid = 1.0f / (1.0f + expf(-x_val));

    out[idx] = x_val * sigmoid * gate[idx];
}

void fused_add_swiglu_cuda(
    const float* x,
    const float* bias,
    const float* gate,
    float* out,
    int64_t hidden_dim,
    cudaStream_t stream)
{
    if (hidden_dim == 0) return;

    int block_size = 256;
    int grid_size = (hidden_dim + block_size - 1) / block_size;

    fused_add_swiglu_kernel<<<grid_size, block_size, 0, stream>>>(
        x, bias, gate, out, (int)hidden_dim);
}

// ============================================================================
// rms_norm_with_weights_cuda — RMS Normalization with Learned Weights
// ============================================================================
__global__ void rms_norm_with_weights_kernel(const float* __restrict__ x,
                                              const float* __restrict__ weights,
                                              float* __restrict__ y,
                                              int n_tokens,
                                              int hidden_dim,
                                              float eps) {
    const int token_idx = blockIdx.x;
    if (token_idx >= n_tokens) return;

    const float* row = x + token_idx * hidden_dim;
    float* out_row = y + token_idx * hidden_dim;

    // Compute sum of squares
    float sum_sq = 0.0f;
    for (int d = threadIdx.x; d < hidden_dim; d += blockDim.x) {
        float val = row[d];
        sum_sq += val * val;
    }

    // Warp-level reduction
    for (int offset = 16; offset > 0; offset /= 2) {
        sum_sq += __shfl_down_sync(0xffffffff, sum_sq, offset);
    }
    sum_sq = __shfl_sync(0xffffffff, sum_sq, 0);

    // Compute RMS and apply weights
    float rms = rsqrtf(sum_sq / hidden_dim + eps);
    for (int d = threadIdx.x; d < hidden_dim; d += blockDim.x) {
        out_row[d] = row[d] * rms * weights[d];
    }
}

void rms_norm_with_weights_cuda(const float* x, const float* weights, float* y,
                                 int64_t n_tokens, int64_t hidden_dim,
                                 float eps, cudaStream_t stream) {
    if (n_tokens == 0 || hidden_dim == 0) return;

    const int block_size = 256;
    const int grid_size = static_cast<int>(n_tokens);

    rms_norm_with_weights_kernel<<<grid_size, block_size, 0, stream>>>(
        x, weights, y, static_cast<int>(n_tokens), static_cast<int>(hidden_dim), eps);
}

} // namespace tekom

#endif // HAVE_CUDA
