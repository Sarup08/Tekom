#pragma once

#include <memory>
#include <string>
#include <unordered_map>
#include <mutex>

#include "mlx_engine/core/memory.h"

namespace mlx_engine {

// Forward declarations — full definitions live in metal_backend.mm so the
// header stays pure C++ (no Objective-C syntax required at the include site).
class MetalCommandQueue;
class MetalMemoryAllocator;

/**
 * @brief Metal backend for Apple Silicon.
 *
 * Owns the MTLDevice, a MTLCommandQueue for serialising work, a
 * MetalMemoryAllocator that hands out MTLBuffer-backed allocations, and
 * a thread-safe cache of compiled pipeline states for runtime shader compilation.
 */
class MetalBackend {
public:
    MetalBackend();
    ~MetalBackend();

    std::string backend_id() const { return "metal:gpu"; }
    static bool is_available();

    /** @brief Thread-safe accessor to the device allocator. */
    MetalMemoryAllocator& allocator();

    /**
     * @brief Initialize Metal hardware and compile shaders.
     *
     * Loads embedded shader source strings and compiles them into
     * pipeline state objects at runtime.
     */
    void initialize_hardware();

    /**
     * @brief Dispatch FlashAttention-2 to Metal GPU.
     */
    void dispatch_flash_attention(
        const float* q, const float* k, const float* v, float* out,
        int64_t batch_size, int64_t n_heads, int64_t n_kv_heads,
        int64_t seq_q, int64_t seq_k, int64_t head_dim,
        float scale, bool is_causal);

    /**
     * @brief Dispatch PagedAttention to Metal GPU.
     */
    void dispatch_paged_attention(
        const float* q, const float* k_cache, const float* v_cache, float* out,
        const int32_t* block_tables, const int32_t* context_lens,
        int64_t batch_size, int64_t n_heads, int64_t n_kv_heads,
        int64_t head_dim, int64_t block_size, int64_t max_blocks_per_seq,
        float scale);

    /**
     * @brief Dispatch Fused RMSNorm + GEMV to Metal GPU.
     */
    void dispatch_fused_rms_norm_gemv(
        const float* x, const float* W, float* out,
        int64_t hidden_dim, int64_t out_dim, float eps = 1e-6f);

    /**
     * @brief Dispatch Fused Add + SwiGLU to Metal GPU.
     */
    void dispatch_fused_add_swiglu(
        const float* x, const float* bias, const float* gate, float* out,
        int64_t hidden_dim);

    // ── Basic Elementwise Operations ─────────────────────────────────
    void dispatch_add(const float* a, const float* b, float* c, int64_t n);
    void dispatch_mul(const float* a, const float* b, float* c, int64_t n);
    void dispatch_fill(float value, float* data, int64_t n);

    // ── Matrix Operations ────────────────────────────────────────────
    void dispatch_matmul(const float* A, const float* B, float* C,
                         int64_t M, int64_t K, int64_t N);

    // ── Phase 2: Fused Elementwise Kernels ───────────────────────────
    void dispatch_rms_norm(const float* x, float* y, int64_t hidden_dim, float eps = 1e-6f);
    void dispatch_swiglu(const float* x, const float* gate, float* y, int64_t hidden_dim);
    void dispatch_yarn_rope(float* q, float* k, const int32_t* positions,
                            int64_t seq_len, int64_t head_dim,
                            float base, float scale,
                            float low_freq_factor, float high_freq_factor);

    // ── Phase 2: Quantized GEMV Kernels ──────────────────────────────
    void dispatch_gemv_q4_0(const uint8_t* A, const float* scales,
                            const float* x, float* y,
                            int64_t n_rows, int64_t n_cols);
    void dispatch_gemv_q8_0(const int8_t* A, const float* scales,
                            const float* x, float* y,
                            int64_t n_rows, int64_t n_cols);
    void dispatch_gemv_fp8_e5m2(const uint8_t* A, const float* x, float* y,
                                int64_t n_rows, int64_t n_cols);

private:
    std::unique_ptr<MetalCommandQueue> command_queue_;
    std::shared_ptr<MetalMemoryAllocator> allocator_;

    // Pipeline cache for compiled shaders (opaque pointers)
    std::unordered_map<std::string, void*> pipeline_cache_;
    std::mutex pipeline_mutex_;

    // Helper to get or compile a pipeline state
    void* get_or_create_pipeline(const std::string& kernel_name);
};

} // namespace mlx_engine
