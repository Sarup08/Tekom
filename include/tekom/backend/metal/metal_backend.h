#pragma once

#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <mutex>

#include "tekom/core/memory.h"
#include "tekom/backend/backend.h"

namespace tekom {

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
class MetalBackend : public IBackend {
public:
    MetalBackend();
    ~MetalBackend();

    std::string backend_id() const { return "metal:gpu"; }
    static bool is_available();

    // ── Device Capability Queries ────────────────────────────────────────

    DeviceType device_type() const { return DeviceType::METAL; }

    /**
     * @brief Metal backend capabilities.
     *
     * Metal supports all operations that have MSL kernel implementations.
     * The CPU fallback covers the rest.
     */
    KernelCapability capabilities() const;

    // ── Device Transfer Methods ──────────────────────────────────────────

    /**
     * @brief Metal uses shared memory — data is already accessible from host.
     *
     * copy_to_device is a no-op: MTLBuffer with StorageModeShared is
     * directly readable/writable from CPU. We just return true to signal
     * success without any actual copy.
     */
    bool copy_to_device(void** /*device_ptr*/, const void* /*host_ptr*/, size_t /*nbytes*/) override {
        return true;  // shared memory, no copy needed
    }

    /**
     * @brief Metal uses shared memory — data is already accessible from host.
     *
     * copy_from_device is a no-op for the same reason.
     */
    bool copy_from_device(void* /*host_ptr*/, const void* /*device_ptr*/, size_t /*nbytes*/) override {
        return true;  // shared memory, no copy needed
    }

    /**
     * @brief Synchronize the Metal command queue.
     *
     * Wait for all pending compute commands to complete. This is
     * equivalent to [commandBuffer waitUntilCompleted] in Metal.
     */
    void synchronize() override;

    /**
     * @brief Begin a GPU scope: dispatches commit without waiting.
     *
     * While a scope is open, every dispatch still commits its command
     * buffer, but the blocking [waitUntilCompleted] is deferred to
     * end_gpu_scope(), which waits for all outstanding buffers in
     * submission order. A run of dispatches with no host read of a
     * dispatch's output in between ("GPU island") therefore costs ONE
     * device sync instead of one per dispatch. See end_gpu_scope for the
     * caller contract.
     */
    void begin_gpu_scope() override;

    /**
     * @brief End a GPU scope: wait for every outstanding command buffer.
     *
     * Caller contract: while a scope is open, the host must not read or
     * write any buffer produced by an in-scope dispatch (static
     * weight/bias data and host-resident caches are fine). Dispatches
     * whose output takes the misaligned copy-fallback wait on their own
     * buffer before copying, so they are safe inside a scope. GPU
     * kernels may freely read a prior in-scope dispatch's output: inside
     * a scope each host pointer is wrapped into a noCopy MTLBuffer once
     * and the mapping is reused, because a fresh noCopy mapping of an
     * address with an in-flight command buffer can observe stale contents
     * on this OS (see scope_wraps in the backend). Scopes are not
     * thread-safe and must not be nested; an unmatched end or a begin
     * while already scoped is a no-op.
     */
    void end_gpu_scope() override;

    /**
     * @brief True while a gpu scope is open.
     */
    bool gpu_scope_active() const override { return scope_active_; }

    /**
     * @brief The backend's device allocator (non-owning; nullptr if no
     *        Metal device was found at construction).
     */
    IMemoryAllocator* allocator() override;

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
        float scale, bool is_causal,
        const int32_t* positions = nullptr,
        int64_t window = 0, const float* sinks = nullptr,
        const float* mask = nullptr);

    /**
     * @brief D3: FlashAttention with KV in cache-type storage (quantized
     *        attention — the kernel dequants on the fly). See IBackend.
     */
    void dispatch_flash_attention_quant(
        const float* q, const uint8_t* k_raw, const uint8_t* v_raw, float* out,
        QuantType kv_quant,
        int64_t batch_size, int64_t n_heads, int64_t n_kv_heads,
        int64_t seq_q, int64_t seq_k, int64_t head_dim,
        float scale, bool is_causal,
        const int32_t* positions = nullptr) override;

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
     * @brief Decode paged attention over the KV view's contiguous FP32 pools.
     *        See IBackend::dispatch_paged_attention_cache for the contract.
     */
    void dispatch_paged_attention_cache(
        const float* q, const uint8_t* k_pool, const uint8_t* v_pool, float* out,
        const int32_t* block_tables, const int32_t* block_offsets,
        const int32_t* context_lens,
        int64_t n_slots, int64_t n_heads, int64_t n_kv_heads,
        int64_t head_dim, int64_t block_size, int64_t max_tokens,
        int64_t n_layers, int64_t layer, int64_t pool_blocks,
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

    // ── Elementwise Operations (CPU fallback) ──────────────────────────
    void dispatch_add(const float* a, const float* b, float* c, int64_t n) override;
    void dispatch_mul(const float* a, const float* b, float* c, int64_t n) override;
    void dispatch_fill(float value, float* data, int64_t n) override;

    // ── Matrix Operations (CPU fallback) ───────────────────────────────
    void dispatch_matmul(const float* A, const float* B, float* C,
                         int64_t M, int64_t K, int64_t N) override;

    /**
     * @brief Matrix multiply with B stored [N,K] (rows = outputs): C = A @ B^T.
     *
     * D1: the matmul kernel takes a b_is_nk flag and indexes B[n*K+k], so a
     * native FP32-resident weight needs no host K*N transpose.
     */
    void dispatch_matmul_nk(const float* A, const float* B_nk, float* C,
                            int64_t M, int64_t K, int64_t N) override;

    /**
     * @brief Matrix multiply with per-element input clamp + final output clamp
     *        (Gemma-4 ClippableLinear semantics). B is [K, N] row-major.
     */
    void dispatch_matmul_clamped(const float* A, const float* B, float* C,
                                 int64_t M, int64_t K, int64_t N,
                                 float inp_min, float inp_max,
                                 float out_min, float out_max);

    // ── D1: Quantized-Weight Dequant + Transpose (M>1 GEMM) ────────────

    /**
     * @brief Native dequant+transpose coverage: one MSL kernel per type with
     *        a raw-A GEMV kernel (22 types; the IQ family shares the
     *        lookup-tables buffer).
     */
    bool supports_dequant_transpose(QuantType quant) const override;

    /**
     * @brief Dequantize the raw [N,K] quant weight into out_kn [K,N] on the
     *        GPU (fused dequant + transpose; one thread per weight row).
     */
    void dispatch_dequant_transpose(const uint8_t* raw_nk, QuantType quant,
                                    float* out_kn, int64_t K, int64_t N) override;

    // ── Phase 2: Fused Elementwise (CPU fallback) ──────────────────────
    void dispatch_rms_norm(const float* x, float* y, int64_t hidden_dim, float eps = 1e-6f) override;
    void dispatch_rms_norm_with_weights(const float* x, const float* weights, float* y,
                                         int64_t n_tokens, int64_t hidden_dim,
                                         float eps = 1e-6f) override;
    void dispatch_swiglu(const float* x, const float* gate, float* y, int64_t hidden_dim) override;
    void dispatch_swiglu_oai(const float* gate, const float* up, float* y, int64_t hidden_dim) override;
    void dispatch_yarn_rope(float* q, float* k, const int32_t* positions,
                            int64_t n_tokens, int64_t n_heads_q,
                            int64_t n_heads_k, int64_t head_dim,
                            const float* freqs, float mscale) override;

    // ── Phase 2: Quantized GEMV (CPU fallback) ─────────────────────────
    void dispatch_gemv_fp8_e5m2(const uint8_t* A, const float* x, float* y,
                                int64_t n_rows, int64_t n_cols) override;
    void dispatch_gemv(QuantType quant, const uint8_t* A, const float* x,
                       float* y, int64_t n_rows, int64_t n_cols) override;

    // ── Phase 4/5: PagedAttention (stub) ───────────────────────────────
    void dispatch_paged_attention_fp8(
        const float* q, const uint8_t* k_cache, const uint8_t* v_cache, float* out,
        const int32_t* block_tables, const int32_t* context_lens,
        int64_t batch_size, int64_t n_heads, int64_t n_kv_heads,
        int64_t head_dim, int64_t block_size, int64_t max_blocks_per_seq,
        float scale) override;
    void dispatch_paged_attention_int8(
        const float* q, const int8_t* k_cache, const int8_t* v_cache,
        const float* k_scales, const float* v_scales, float* out,
        const int32_t* block_tables, const int32_t* context_lens,
        int64_t batch_size, int64_t n_heads, int64_t n_kv_heads,
        int64_t head_dim, int64_t block_size, int64_t max_blocks_per_seq,
        float scale) override;

private:
    std::unique_ptr<MetalCommandQueue> command_queue_;
    std::shared_ptr<MetalMemoryAllocator> allocator_;

    // GPU-scope state (see begin_gpu_scope/end_gpu_scope): while
    // scope_active_ is set, dispatches commit without waiting; the
    // committed buffers accumulate here (__bridge_retained) until
    // end_gpu_scope waits for and releases them.
    bool scope_active_ = false;
    std::vector<void*> pending_scope_buffers_;

    // Phase 1: raw-A GEMV kernels over the preserved raw block bytes (f16 scale
    // hoisted per 32-elem block). Internal — routed by dispatch_gemv, not part
    // of the IBackend surface.
    void dispatch_gemv_q4_0_raw(const uint8_t* A, const float* x, float* y,
                                int64_t n_rows, int64_t n_cols);
    void dispatch_gemv_q8_0_raw(const uint8_t* A, const float* x, float* y,
                                int64_t n_rows, int64_t n_cols);

    // Phases 2–3: raw-A GEMV over the 256-elem K super-blocks
    // ({f16 d[,dmin]; scales; qs} / {ql; qh; i8 scales; f16 d} / {f32 d; qs}).
    // Internal — routed by dispatch_gemv.
    void dispatch_gemv_q2_k_raw(const uint8_t* A, const float* x, float* y,
                                int64_t n_rows, int64_t n_cols);
    void dispatch_gemv_q3_k_raw(const uint8_t* A, const float* x, float* y,
                                int64_t n_rows, int64_t n_cols);
    void dispatch_gemv_q4_k_raw(const uint8_t* A, const float* x, float* y,
                                int64_t n_rows, int64_t n_cols);
    void dispatch_gemv_q5_k_raw(const uint8_t* A, const float* x, float* y,
                                int64_t n_rows, int64_t n_cols);
    void dispatch_gemv_q6_k_raw(const uint8_t* A, const float* x, float* y,
                                int64_t n_rows, int64_t n_cols);
    void dispatch_gemv_q8_k_raw(const uint8_t* A, const float* x, float* y,
                                int64_t n_rows, int64_t n_cols);

    // Phase 4: raw-A GEMV over the 32-elem Q1/Q2/Q3/Q5/Q8 simple blocks
    // ({f16 d[,m]; u32 qh; qs} / {f16 d; s; i8 qs}).
    // Internal — routed by dispatch_gemv.
    void dispatch_gemv_q4_1_raw(const uint8_t* A, const float* x, float* y,
                                int64_t n_rows, int64_t n_cols);
    void dispatch_gemv_q5_0_raw(const uint8_t* A, const float* x, float* y,
                                int64_t n_rows, int64_t n_cols);
    void dispatch_gemv_q5_1_raw(const uint8_t* A, const float* x, float* y,
                                int64_t n_rows, int64_t n_cols);
    void dispatch_gemv_q8_1_raw(const uint8_t* A, const float* x, float* y,
                                int64_t n_rows, int64_t n_cols);

    // Phase 5: all 9 IQ types share one raw-A dispatch helper (block geometry
    // comes from quant_layout; a single concatenated lookup-tables buffer is
    // built per call). Internal — routed by dispatch_gemv.
    void dispatch_gemv_iq_raw(const char* pipeline_name, QuantType quant,
                              const uint8_t* A, const float* x, float* y,
                              int64_t n_rows, int64_t n_cols);

    // Quant types already warned about by the dispatch_gemv dequant fallback
    // (one warning per type, not per call).
    std::unordered_set<int> gemv_fallback_warned_;
    std::mutex gemv_fallback_warned_mutex_;

    // D5: cached FP32 dequant of the fallback path's weight matrix. Weights
    // are static (buffer owned by the WeightDispatcher, outliving dispatches),
    // so (A, quant, n_rows, n_cols) identifies one matrix across all decode
    // steps — dequant once, reuse per call. Bounded by the number of distinct
    // fallback-type matrices in a model. Unlocked: dispatches are synchronous
    // (waitUntilCompleted), so access is serialized.
    struct GemvFallbackEntry {
        const uint8_t* a = nullptr;
        QuantType quant = QuantType::FP32;
        int64_t n_rows = 0;
        int64_t n_cols = 0;
        std::vector<float> data;
    };
    std::vector<GemvFallbackEntry> gemv_fallback_cache_;

    // Shared lookup tables for the 9 IQ kernels (built once, lazily). These must
    // outlive every dispatch's committed command buffer — in GPU-scope mode the
    // kernels run asynchronously past the dispatch's return, so a function-local
    // table vector would dangle. The tables are static constants, so a member
    // built once is correct and cheap.
    std::vector<uint8_t> iq_tables_;

    // Pipeline cache for compiled shaders (opaque pointers)
    std::unordered_map<std::string, void*> pipeline_cache_;
    std::mutex pipeline_mutex_;

    // Helper to get or compile a pipeline state
    void* get_or_create_pipeline(const std::string& kernel_name);

    // D1: shared matmul launch; b_is_nk=true indexes B as [N,K] (weight-native
    // layout) instead of [K,N]. Both public dispatch_matmul/_nk funnel here.
    void dispatch_matmul(const float* A, const float* B, float* C,
                         int64_t M, int64_t K, int64_t N, bool b_is_nk);

    // Compile a single-function kernel into pipeline_cache_; logs the MSL
    // compiler message to stderr on any failure (no throws).
    void compile_pipeline(const char* source, const char* function_name, const char* cache_key);

    // metal_shaders.mm owns the embedded MSL sources + the kernel table and
    // compiles them through this backend (task #9 split of metal_backend.mm).
    friend void register_all_pipelines(MetalBackend&);
};

} // namespace tekom
