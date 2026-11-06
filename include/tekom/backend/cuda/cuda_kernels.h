#pragma once

#ifdef HAVE_CUDA

#include <cuda_runtime.h>
#include <cstdint>

namespace tekom {

// ============================================================================
// CUDA Kernel Declarations — Phase 2 Fused Elementwise & Quantized GEMV
// ============================================================================

/**
 * @brief RMS Normalization kernel using warp shuffle reduction.
 *
 * Computes: y[i] = x[i] / sqrt(mean(x*x) + eps)
 *
 * @param x Input tensor (hidden_dim elements)
 * @param y Output normalized tensor
 * @param hidden_dim Number of elements per row
 * @param eps Small constant for numerical stability
 * @param stream CUDA stream for async execution
 */
void rms_norm_cuda(const float* x, float* y, int64_t hidden_dim, float eps, cudaStream_t stream);

/**
 * @brief RMS Normalization with learned weights using warp shuffle reduction.
 *
 * Computes: y[t,i] = x[t,i] * weights[i] / sqrt(mean_j(x[t,j]^2) + eps)
 *
 * @param x Input tensor (n_tokens * hidden_dim elements)
 * @param weights Learned norm weights (hidden_dim elements)
 * @param y Output normalized tensor (n_tokens * hidden_dim elements)
 * @param n_tokens Number of tokens
 * @param hidden_dim Number of elements per token
 * @param eps Small constant for numerical stability
 * @param stream CUDA stream for async execution
 */
void rms_norm_with_weights_cuda(const float* x, const float* weights, float* y,
                                 int64_t n_tokens, int64_t hidden_dim,
                                 float eps, cudaStream_t stream);

/**
 * @brief Fused SwiGLU activation kernel.
 *
 * Computes: y[i] = x[i] * sigmoid(x[i]) * gate[i]
 *
 * @param x Input tensor (hidden_dim elements)
 * @param gate Gate tensor (hidden_dim elements)
 * @param y Output tensor
 * @param hidden_dim Number of elements
 * @param stream CUDA stream for async execution
 */
void swiglu_cuda(const float* x, const float* gate, float* y, int64_t hidden_dim, cudaStream_t stream);

/**
 * @brief YaRN Rotary Position Embeddings kernel.
 *
 * Applies rotary position embeddings to Q/K tensors with YaRN scaling.
 *
 * @param q Query tensor (batch * seq_len * heads * head_dim)
 * @param k Key tensor (batch * seq_len * heads * head_dim)
 * @param positions Token positions (seq_len elements)
 * @param seq_len Sequence length
 * @param head_dim Dimension per head
 * @param base Frequency base
 * @param scale Scaling factor
 * @param low_freq_factor Low frequency factor for YaRN
 * @param high_freq_factor High frequency factor for YaRN
 * @param stream CUDA stream for async execution
 */
void yarn_rope_cuda(float* q, float* k, const int32_t* positions,
                    int64_t seq_len, int64_t head_dim,
                    float base, float scale,
                    float low_freq_factor, float high_freq_factor,
                    cudaStream_t stream);

/**
 * @brief Quantized GEMV with Q4_0 format (4-bit nibbles).
 *
 * Matrix is packed as nibbles: [a0|a1] [a2|a3] ...
 * Each row has a scale factor.
 *
 * @param A Quantized matrix (n_rows * n_cols / 2 bytes)
 * @param scales Scale factors (n_rows floats)
 * @param x Input vector (n_cols elements)
 * @param y Output vector (n_rows elements)
 * @param n_rows Number of rows
 * @param n_cols Number of columns
 * @param stream CUDA stream for async execution
 */
void gemv_q4_0_cuda(const uint8_t* A, const float* scales,
                    const float* x, float* y,
                    int64_t n_rows, int64_t n_cols,
                    cudaStream_t stream);

/**
 * @brief Quantized GEMV with Q8_0 format (8-bit integers).
 *
 * @param A Quantized matrix (n_rows * n_cols bytes)
 * @param scales Scale factors (n_rows floats)
 * @param x Input vector (n_cols elements)
 * @param y Output vector (n_rows elements)
 * @param n_rows Number of rows
 * @param n_cols Number of columns
 * @param stream CUDA stream for async execution
 */
void gemv_q8_0_cuda(const int8_t* A, const float* scales,
                    const float* x, float* y,
                    int64_t n_rows, int64_t n_cols,
                    cudaStream_t stream);

/**
 * @brief GEMV with FP8 E5M2 format.
 *
 * @param A FP8 matrix (n_rows * n_cols bytes, E5M2 layout)
 * @param x Input vector (n_cols elements)
 * @param y Output vector (n_rows elements)
 * @param n_rows Number of rows
 * @param n_cols Number of columns
 * @param stream CUDA stream for async execution
 */
void gemv_fp8_e5m2_cuda(const uint8_t* A, const float* x, float* y,
                        int64_t n_rows, int64_t n_cols,
                        cudaStream_t stream);

// ============================================================================
// CUDA Kernel Declarations — Phase 3 FlashAttention
// ============================================================================

/**
 * @brief FlashAttention-2 kernel with online softmax reduction.
 *
 * Implements the FlashAttention algorithm with:
 * - Tiling: B_r=64, B_c=64, D=64/128
 * - Online softmax (running max m_i and sum l_i)
 * - Warp shuffle reductions
 * - Shared memory load tiling for Q, K, V blocks
 *
 * @param q Query tensor [batch*n_heads, seq_q, head_dim]
 * @param k Key tensor [batch*n_kv_heads, seq_k, head_dim]
 * @param v Value tensor [batch*n_kv_heads, seq_k, head_dim]
 * @param out Output tensor [batch*n_heads, seq_q, head_dim]
 * @param seq_q Query sequence length
 * @param seq_k Key/value sequence length
 * @param head_dim Dimension per head
 * @param scale Scaling factor (1/sqrt(head_dim))
 * @param is_causal Apply causal masking
 * @param positions Logical positions of the seq_k key rows (for the causal
 *        mask), or nullptr to mask by array index. The query rows are the
 *        last seq_q entries (the kernel reads positions[seq_k - seq_q + i]).
 * @param stream CUDA stream for async execution
 */
void flash_attn_v2_cuda(const float* q, const float* k, const float* v, float* out,
                        int64_t seq_q, int64_t seq_k, int64_t head_dim,
                        float scale, bool is_causal,
                        const int32_t* positions, cudaStream_t stream);

/**
 * @brief Split-K FlashAttention for long sequences.
 *
 * Splits the key/value sequence dimension across thread blocks for
 * better occupancy on long contexts (seq_k > 2048).
 *
 * @param q Query tensor [batch*n_heads, seq_q, head_dim]
 * @param k Key tensor [batch*n_kv_heads, seq_k, head_dim]
 * @param v Value tensor [batch*n_kv_heads, seq_k, head_dim]
 * @param out Output tensor [batch*n_heads, seq_q, head_dim]
 * @param workspace Temporary workspace for intermediate results
 * @param seq_q Query sequence length
 * @param seq_k Key/value sequence length
 * @param head_dim Dimension per head
 * @param scale Scaling factor
 * @param is_causal Apply causal masking
 * @param num_splits Number of K-split partitions
 * @param positions Logical positions of the seq_k key rows (for the causal
 *        mask), or nullptr to mask by array index.
 * @param stream CUDA stream for async execution
 */
void flash_attn_split_k_cuda(const float* q, const float* k, const float* v, float* out,
                             float* workspace,
                             int64_t seq_q, int64_t seq_k, int64_t head_dim,
                             float scale, bool is_causal,
                             int num_splits,
                             const int32_t* positions, cudaStream_t stream);

// ============================================================================
// CUDA Kernel Declarations — Phase 4 PagedAttention
// ============================================================================

/**
 * @brief PagedAttention V1 kernel with non-contiguous KV cache.
 *
 * Implements the PagedAttention algorithm with:
 * - Dynamic block_table indexing for non-contiguous KV cache
 * - GQA/MQA head broadcasting (kv_head_idx = head_idx / (n_heads / n_kv_heads))
 * - Online softmax reduction across sequence blocks
 * - Context length handling for variable-length sequences
 *
 * @param q Query tensor [batch_size * seq_q, n_heads, head_dim]
 * @param k_cache KV cache [max_num_blocks, n_kv_heads, head_dim, block_size]
 * @param v_cache Value cache [max_num_blocks, n_kv_heads, block_size, head_dim]
 * @param out Output tensor [batch_size * seq_q, n_heads, head_dim]
 * @param block_tables [batch_size, max_blocks_per_seq]
 * @param context_lens [batch_size]
 * @param seq_q Query sequence length (per token)
 * @param n_heads Number of query heads
 * @param n_kv_heads Number of KV heads
 * @param head_dim Dimension per head
 * @param block_size Size of each KV cache block
 * @param max_blocks_per_seq Maximum blocks per sequence
 * @param scale Scaling factor (1/sqrt(head_dim))
 * @param stream CUDA stream for async execution
 */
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
    cudaStream_t stream);

// ============================================================================
// CUDA Kernel Declarations — Phase 5 Quantized KV Cache
// ============================================================================

/**
 * @brief PagedAttention V1 with FP8 E5M2 quantized KV cache.
 *
 * Unpacks FP8 E5M2 elements directly in registers before dot product.
 * FP8 E5M2 layout: 1 sign bit, 5 exponent bits, 2 mantissa bits.
 *
 * @param q Query tensor [batch*seq_q, n_heads, head_dim] (FP32)
 * @param k_cache FP8 KV cache [max_num_blocks, n_kv_heads, head_dim, block_size]
 * @param v_cache FP8 Value cache [max_num_blocks, n_kv_heads, block_size, head_dim]
 * @param out Output tensor [batch*seq_q, n_heads, head_dim] (FP32)
 * @param block_tables [batch, max_blocks_per_seq]
 * @param context_lens [batch]
 * @param seq_q Query sequence length
 * @param n_heads Number of query heads
 * @param n_kv_heads Number of KV heads
 * @param head_dim Dimension per head
 * @param block_size Size of each KV cache block
 * @param max_blocks_per_seq Maximum blocks per sequence
 * @param scale Scaling factor (1/sqrt(head_dim))
 * @param stream CUDA stream for async execution
 */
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
    cudaStream_t stream);

/**
 * @brief PagedAttention V1 with INT8 quantized KV cache.
 *
 * Unpacks INT8 elements with per-block scale factors before dot product.
 *
 * @param q Query tensor [batch*seq_q, n_heads, head_dim] (FP32)
 * @param k_cache INT8 KV cache [max_num_blocks, n_kv_heads, head_dim, block_size]
 * @param v_cache INT8 Value cache [max_num_blocks, n_kv_heads, block_size, head_dim]
 * @param k_scales INT8 scales [max_num_blocks, n_kv_heads]
 * @param v_scales INT8 scales [max_num_blocks, n_kv_heads]
 * @param out Output tensor [batch*seq_q, n_heads, head_dim] (FP32)
 * @param block_tables [batch, max_blocks_per_seq]
 * @param context_lens [batch]
 * @param seq_q Query sequence length
 * @param n_heads Number of query heads
 * @param n_kv_heads Number of KV heads
 * @param head_dim Dimension per head
 * @param block_size Size of each KV cache block
 * @param max_blocks_per_seq Maximum blocks per sequence
 * @param scale Scaling factor (1/sqrt(head_dim))
 * @param stream CUDA stream for async execution
 */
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
    cudaStream_t stream);

// ============================================================================
// CUDA Kernel Declarations — Phase 6 Fused Kernels
// ============================================================================

/**
 * @brief Fused RMSNorm + GEMV kernel.
 *
 * Performs RMSNorm scaling and matrix-vector multiplication in a single
 * kernel pass without staging intermediate normalized outputs to memory.
 *
 * @param x Input tensor [hidden_dim]
 * @param W Weight matrix [out_dim, hidden_dim]
 * @param out Output tensor [out_dim]
 * @param hidden_dim Input dimension
 * @param out_dim Output dimension
 * @param eps Epsilon for RMSNorm numerical stability
 * @param stream CUDA stream for async execution
 */
void fused_rms_norm_gemv_cuda(
    const float* x,
    const float* W,
    float* out,
    int64_t hidden_dim,
    int64_t out_dim,
    float eps,
    cudaStream_t stream);

/**
 * @brief Fused Add + SwiGLU kernel.
 *
 * Computes: out = (x + bias) * sigmoid(x + bias) * gate
 * in a single kernel pass.
 *
 * @param x Input tensor [hidden_dim]
 * @param bias Bias tensor [hidden_dim] (can be nullptr for no bias)
 * @param gate Gate tensor [hidden_dim]
 * @param out Output tensor [hidden_dim]
 * @param hidden_dim Dimension
 * @param stream CUDA stream for async execution
 */
void fused_add_swiglu_cuda(
    const float* x,
    const float* bias,
    const float* gate,
    float* out,
    int64_t hidden_dim,
    cudaStream_t stream);

} // namespace tekom

#endif // HAVE_CUDA
