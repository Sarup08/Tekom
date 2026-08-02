#pragma once

#include <cstddef>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace mlx_engine {

// Forward declarations
class Tensor;
struct Shape;
enum class DType : uint8_t;

// ============================================================================
// Backend — Static CPU implementations (backward compatibility)
// ============================================================================
/**
 * @brief CPU backend with static dispatch methods.
 *
 * This struct provides inline CPU implementations for all operations.
 * It is used as the default backend when no GPU backend is available.
 */
struct Backend {
    static void dispatch_add(const float* a, const float* b, float* c, int64_t n) {
        for (int64_t i = 0; i < n; ++i) c[i] = a[i] + b[i];
    }

    static void dispatch_mul(const float* a, const float* b, float* c, int64_t n) {
        for (int64_t i = 0; i < n; ++i) c[i] = a[i] * b[i];
    }

    static void dispatch_fill(float value, float* data, int64_t n) {
        for (int64_t i = 0; i < n; ++i) data[i] = value;
    }

    static void dispatch_matmul(const float* A, const float* B, float* C,
                                 int64_t M, int64_t K, int64_t N) {
        std::memset(C, 0, M * N * sizeof(float));
        for (int64_t i = 0; i < M; ++i)
            for (int64_t k = 0; k < K; ++k)
                for (int64_t j = 0; j < N; ++j)
                    C[i * N + j] += A[i * K + k] * B[k * N + j];
    }

    static void dispatch_sum(const float* data, float* out, int64_t n) {
        float sum = 0.0f;
        for (int64_t i = 0; i < n; ++i) sum += data[i];
        *out = sum;
    }

    static void dispatch_relu(const float* data, float* out, int64_t n) {
        for (int64_t i = 0; i < n; ++i) out[i] = data[i] > 0.0f ? data[i] : 0.0f;
    }

    static void dispatch_transpose(const float* A, float* out, int64_t M, int64_t N) {
        for (int64_t i = 0; i < M; ++i)
            for (int64_t j = 0; j < N; ++j)
                out[j * M + i] = A[i * N + j];
    }

    static void dispatch_negate(const float* data, float* out, int64_t n) {
        for (int64_t i = 0; i < n; ++i) out[i] = -data[i];
    }

    static void dispatch_rms_norm(const float* x, float* y, int64_t hidden_dim, float eps = 1e-6f) {
        // Compute mean of squares
        float sum_sq = 0.0f;
        for (int64_t i = 0; i < hidden_dim; ++i) {
            sum_sq += x[i] * x[i];
        }
        float rms = 1.0f / std::sqrt(sum_sq / hidden_dim + eps);

        // Normalize
        for (int64_t i = 0; i < hidden_dim; ++i) {
            y[i] = x[i] * rms;
        }
    }

    static void dispatch_swiglu(const float* x, const float* gate, float* y, int64_t hidden_dim) {
        for (int64_t i = 0; i < hidden_dim; ++i) {
            float x_val = x[i];
            float gate_val = gate[i];
            // sigmoid(x) = 1 / (1 + exp(-x))
            float sigmoid = 1.0f / (1.0f + std::exp(-x_val));
            y[i] = x_val * sigmoid * gate_val;
        }
    }

    // ── Phase 6: Fused CPU Kernels ─────────────────────────────────────

    /**
     * @brief Fused RMSNorm + GEMV on CPU.
     *
     * Computes: y[j] = (x / RMS(x)) · W[j]
     * in a single pass without staging the normalized intermediate.
     *
     * @param x Input [hidden_dim]
     * @param W Weight matrix [out_dim, hidden_dim] (row-major)
     * @param out Output [out_dim]
     * @param hidden_dim Input dimension
     * @param out_dim Output dimension
     * @param eps Epsilon for RMSNorm
     */
    static void dispatch_fused_rms_norm_gemv(const float* x, const float* W, float* out,
                                              int64_t hidden_dim, int64_t out_dim,
                                              float eps = 1e-6f) {
        // Compute RMSNorm scaling factor
        float sum_sq = 0.0f;
        for (int64_t i = 0; i < hidden_dim; ++i) {
            sum_sq += x[i] * x[i];
        }
        float rms = 1.0f / std::sqrt(sum_sq / hidden_dim + eps);

        // Compute dot product of scaled input with each weight row
        for (int64_t j = 0; j < out_dim; ++j) {
            const float* w_row = W + j * hidden_dim;
            float dot = 0.0f;
            for (int64_t i = 0; i < hidden_dim; ++i) {
                dot += (x[i] * rms) * w_row[i];
            }
            out[j] = dot;
        }
    }

    /**
     * @brief Fused Add + SwiGLU on CPU.
     *
     * Computes: y[i] = (x[i] + bias[i]) * sigmoid(x[i] + bias[i]) * gate[i]
     * in a single pass.
     *
     * @param x Input [hidden_dim]
     * @param bias Bias [hidden_dim] (may be nullptr)
     * @param gate Gate [hidden_dim]
     * @param out Output [hidden_dim]
     * @param hidden_dim Dimension
     */
    static void dispatch_fused_add_swiglu(const float* x, const float* bias,
                                           const float* gate, float* out,
                                           int64_t hidden_dim) {
        for (int64_t i = 0; i < hidden_dim; ++i) {
            float x_val = x[i];
            if (bias) {
                x_val += bias[i];
            }
            float sigmoid = 1.0f / (1.0f + std::exp(-x_val));
            out[i] = x_val * sigmoid * gate[i];
        }
    }
};

// ============================================================================
// IBackend — Abstract interface for device-specific kernel execution
// ============================================================================
/**
 * @brief Abstract backend interface for device-specific kernel execution.
 *
 * All backends (CPU, CUDA, Metal) implement this interface so the engine
 * can dispatch operations without knowing the underlying hardware.
 *
 * GPU backends (CUDA, Metal) override these methods to launch hardware
 * kernels. The CPU backend falls back to the inline implementations in
 * the Backend struct.
 */
class IBackend {
public:
    virtual ~IBackend() = default;

    /** @brief Unique backend identifier (e.g., "cpu:simd", "cuda:0", "metal:gpu"). */
    virtual std::string backend_id() const = 0;

    // ── Elementwise Operations ─────────────────────────────────────────

    /**
     * @brief c = a + b (elementwise)
     */
    virtual void dispatch_add(const float* a, const float* b, float* c, int64_t n) = 0;

    /**
     * @brief c = a * b (elementwise)
     */
    virtual void dispatch_mul(const float* a, const float* b, float* c, int64_t n) = 0;

    /**
     * @brief Fill data with value
     */
    virtual void dispatch_fill(float value, float* data, int64_t n) = 0;

    // ── Matrix Operations ──────────────────────────────────────────────

    /**
     * @brief C = A * B (matrix multiplication)
     * @param M Rows of A and C
     * @param K Columns of A / Rows of B
     * @param N Columns of B and C
     */
    virtual void dispatch_matmul(const float* A, const float* B, float* C,
                                 int64_t M, int64_t K, int64_t N) = 0;

    // ── Phase 2: Fused Elementwise Kernels ─────────────────────────────

    /**
     * @brief RMS Normalization: y = x / sqrt(mean(x*x) + eps)
     * @param x Input tensor (hidden_dim elements)
     * @param y Output normalized tensor
     * @param hidden_dim Number of elements per row
     * @param eps Small constant for numerical stability
     */
    virtual void dispatch_rms_norm(const float* x, float* y, int64_t hidden_dim, float eps = 1e-6f) = 0;

    /**
     * @brief SwiGLU Activation: y = x * sigmoid(x) * gate
     * @param x Input tensor (hidden_dim elements)
     * @param gate Gate tensor (hidden_dim elements)
     * @param y Output tensor
     */
    virtual void dispatch_swiglu(const float* x, const float* gate, float* y, int64_t hidden_dim) = 0;

    /**
     * @brief YaRN Rotary Position Embeddings
     * @param q Query tensor (batch * seq_len * heads * head_dim)
     * @param k Key tensor (batch * seq_len * heads * head_dim)
     * @param positions Token positions (seq_len elements)
     * @param seq_len Sequence length
     * @param head_dim Dimension per head
     * @param base Frequency base for rotary embeddings
     * @param scale Scaling factor for frequencies
     * @param low_freq_factor Low frequency factor for YaRN
     * @param high_freq_factor High frequency factor for YaRN
     */
    virtual void dispatch_yarn_rope(float* q, float* k, const int32_t* positions,
                                    int64_t seq_len, int64_t head_dim,
                                    float base, float scale,
                                    float low_freq_factor, float high_freq_factor) = 0;

    // ── Phase 2: Quantized GEMV Kernels ────────────────────────────────

    /**
     * @brief Quantized GEMV with Q4_0 format (4-bit nibbles)
     * @param A Quantized matrix (n_rows * n_cols / 2 bytes, packed nibbles)
     * @param scales Scale factors (n_rows floats)
     * @param x Input vector (n_cols elements)
     * @param y Output vector (n_rows elements)
     */
    virtual void dispatch_gemv_q4_0(const uint8_t* A, const float* scales,
                                    const float* x, float* y,
                                    int64_t n_rows, int64_t n_cols) = 0;

    /**
     * @brief Quantized GEMV with Q8_0 format (8-bit integers)
     * @param A Quantized matrix (n_rows * n_cols bytes)
     * @param scales Scale factors (n_rows floats)
     * @param x Input vector (n_cols elements)
     * @param y Output vector (n_rows elements)
     */
    virtual void dispatch_gemv_q8_0(const int8_t* A, const float* scales,
                                    const float* x, float* y,
                                    int64_t n_rows, int64_t n_cols) = 0;

    /**
     * @brief GEMV with FP8 E5M2 format
     * @param A FP8 matrix (n_rows * n_cols bytes, E5M2 layout)
     * @param x Input vector (n_cols elements)
     * @param y Output vector (n_rows elements)
     */
    virtual void dispatch_gemv_fp8_e5m2(const uint8_t* A, const float* x, float* y,
                                        int64_t n_rows, int64_t n_cols) = 0;

    // ── Phase 3: FlashAttention Kernels ────────────────────────────────

    /**
     * @brief FlashAttention-2 with online softmax reduction.
     *
     * Computes: out = softmax(QK^T / scale) V
     *
     * @param q Query tensor [batch, n_heads, seq_q, head_dim]
     * @param k Key tensor [batch, n_kv_heads, seq_k, head_dim]
     * @param v Value tensor [batch, n_kv_heads, seq_k, head_dim]
     * @param out Output tensor [batch, n_heads, seq_q, head_dim]
     * @param batch_size Batch dimension
     * @param n_heads Number of query heads
     * @param n_kv_heads Number of KV heads (for GQA/MQA)
     * @param seq_q Query sequence length
     * @param seq_k Key/value sequence length
     * @param head_dim Dimension per head
     * @param scale Scaling factor (typically 1/sqrt(head_dim))
     * @param is_causal If true, apply causal masking (lower triangular)
     */
    virtual void dispatch_flash_attention(
        const float* q,
        const float* k,
        const float* v,
        float* out,
        int64_t batch_size,
        int64_t n_heads,
        int64_t n_kv_heads,
        int64_t seq_q,
        int64_t seq_k,
        int64_t head_dim,
        float scale,
        bool is_causal) = 0;

    // ── Phase 4: PagedAttention Kernels ────────────────────────────────

    /**
     * @brief PagedAttention with non-contiguous KV cache (vLLM-style).
     *
     * Uses block_tables to index into fixed-size blocks of KV cache memory.
     * Supports GQA/MQA via head broadcasting.
     *
     * @param q Query tensor [batch_size, seq_q, n_heads, head_dim]
     * @param k_cache KV cache [max_num_blocks, n_kv_heads, head_dim/x, block_size, x]
     * @param v_cache Value cache [max_num_blocks, n_kv_heads, block_size, head_dim]
     * @param out Output tensor [batch_size, seq_q, n_heads, head_dim]
     * @param block_tables [batch_size, max_blocks_per_seq]
     * @param context_lens [batch_size]
     * @param batch_size Batch dimension
     * @param n_heads Number of query heads
     * @param n_kv_heads Number of KV heads (for GQA/MQA)
     * @param head_dim Dimension per head
     * @param block_size Size of each KV cache block
     * @param max_blocks_per_seq Maximum blocks per sequence
     * @param scale Scaling factor (1/sqrt(head_dim))
     */
    virtual void dispatch_paged_attention(
        const float* q,
        const float* k_cache,
        const float* v_cache,
        float* out,
        const int32_t* block_tables,
        const int32_t* context_lens,
        int64_t batch_size,
        int64_t n_heads,
        int64_t n_kv_heads,
        int64_t head_dim,
        int64_t block_size,
        int64_t max_blocks_per_seq,
        float scale) = 0;

    // ── Phase 5: Quantized KV Cache Kernels ──────────────────────────

    /**
     * @brief KV cache data type enumeration.
     */
    enum class KVCacheType {
        FP32,    // Full precision float32
        FP16,    // Half precision float16
        FP8_E5M2, // FP8 with E5M2 layout (1 sign, 5 exponent, 2 mantissa)
        INT8     // Symmetric int8 with per-block scale
    };

    /**
     * @brief PagedAttention with FP8 E5M2 quantized KV cache.
     *
     * Unpacks FP8 E5M2 elements directly in registers before dot product.
     *
     * @param q Query tensor [batch_size, seq_q, n_heads, head_dim] (FP32)
     * @param k_cache FP8 KV cache [max_num_blocks, n_kv_heads, head_dim, block_size]
     * @param v_cache FP8 Value cache [max_num_blocks, n_kv_heads, block_size, head_dim]
     * @param out Output tensor [batch_size, seq_q, n_heads, head_dim] (FP32)
     * @param block_tables [batch_size, max_blocks_per_seq]
     * @param context_lens [batch_size]
     * @param batch_size Batch dimension
     * @param n_heads Number of query heads
     * @param n_kv_heads Number of KV heads
     * @param head_dim Dimension per head
     * @param block_size Size of each KV cache block
     * @param max_blocks_per_seq Maximum blocks per sequence
     * @param scale Scaling factor (1/sqrt(head_dim))
     */
    virtual void dispatch_paged_attention_fp8(
        const float* q,
        const uint8_t* k_cache,
        const uint8_t* v_cache,
        float* out,
        const int32_t* block_tables,
        const int32_t* context_lens,
        int64_t batch_size,
        int64_t n_heads,
        int64_t n_kv_heads,
        int64_t head_dim,
        int64_t block_size,
        int64_t max_blocks_per_seq,
        float scale) = 0;

    /**
     * @brief PagedAttention with INT8 quantized KV cache.
     *
     * Unpacks INT8 elements with per-block scale factors before dot product.
     *
     * @param q Query tensor [batch_size, seq_q, n_heads, head_dim] (FP32)
     * @param k_cache INT8 KV cache [max_num_blocks, n_kv_heads, head_dim, block_size]
     * @param v_cache INT8 Value cache [max_num_blocks, n_kv_heads, block_size, head_dim]
     * @param k_scales INT8 scales [max_num_blocks, n_kv_heads]
     * @param v_scales INT8 scales [max_num_blocks, n_kv_heads]
     * @param out Output tensor [batch_size, seq_q, n_heads, head_dim] (FP32)
     * @param block_tables [batch_size, max_blocks_per_seq]
     * @param context_lens [batch_size]
     * @param batch_size Batch dimension
     * @param n_heads Number of query heads
     * @param n_kv_heads Number of KV heads
     * @param head_dim Dimension per head
     * @param block_size Size of each KV cache block
     * @param max_blocks_per_seq Maximum blocks per sequence
     * @param scale Scaling factor (1/sqrt(head_dim))
     */
    virtual void dispatch_paged_attention_int8(
        const float* q,
        const int8_t* k_cache,
        const int8_t* v_cache,
        const float* k_scales,
        const float* v_scales,
        float* out,
        const int32_t* block_tables,
        const int32_t* context_lens,
        int64_t batch_size,
        int64_t n_heads,
        int64_t n_kv_heads,
        int64_t head_dim,
        int64_t block_size,
        int64_t max_blocks_per_seq,
        float scale) = 0;

    // ── Phase 6: Fused Kernels ───────────────────────────────────────

    /**
     * @brief Fused RMSNorm + GEMV (Matrix-Vector Multiply).
     *
     * Performs RMSNorm scaling and matrix-vector multiplication in a single
     * kernel pass without staging intermediate normalized outputs to memory.
     *
     * @param x Input tensor [hidden_dim] (will be RMSNorm normalized)
     * @param W Weight matrix [out_dim, hidden_dim]
     * @param out Output tensor [out_dim]
     */
    virtual void dispatch_fused_rms_norm_gemv(
        const float* x,
        const float* W,
        float* out,
        int64_t hidden_dim,
        int64_t out_dim,
        float eps = 1e-6f) = 0;

    /**
     * @brief Fused Add + SwiGLU.
     *
     * Computes: out = (x + bias) * sigmoid(x + bias) * gate
     * in a single kernel pass.
     *
     * @param x Input tensor [hidden_dim]
     * @param bias Bias tensor [hidden_dim] (can be nullptr for no bias)
     * @param gate Gate tensor [hidden_dim]
     * @param out Output tensor [hidden_dim]
     */
    virtual void dispatch_fused_add_swiglu(
        const float* x,
        const float* bias,
        const float* gate,
        float* out,
        int64_t hidden_dim) = 0;
};

} // namespace mlx_engine
