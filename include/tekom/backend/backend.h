#pragma once
#include <string>
#include <stdexcept>
#include <vector>
#include <memory>
#include <cstring>
#include <iostream>
#include <algorithm>
#include "tekom/core/types.h"
#include "tekom/core/tensor.h"
#include "tekom/core/memory.h"

namespace tekom {

// ============================================================================
// KernelCapability — describes which operations a backend can execute natively.
//
// Each backend advertises its capabilities at construction time. The
// BackendFactory uses this information to select the best backend for an
// operation and to fall back to CPU when no GPU backend supports it.
// ============================================================================
struct KernelCapability {
    // Elementwise
    bool add = true;
    bool mul = true;
    bool fill = true;

    // Matrix
    bool matmul = true;

    // Phase 2: Fused elementwise
    bool rms_norm = true;
    bool swiglu = true;
    bool yarn_rope = true;

    // Phase 2: Quantized GEMV (individual quantization kernels)
    bool gemv_fp8_e5m2 = false;

    // Generic quantized-GEMV entry point (dispatch_gemv by QuantType). Advertised
    // once a backend implements the type-switched entry point; CPU in Phase 0,
    // GPU backends as their kernels land.
    bool gemv = false;

    // D1: native GPU dequant+transpose for raw quantized weights (the M>1
    // GEMM path). Advertised by backends that ship per-type dequant kernels;
    // per-type coverage is queried via supports_dequant_transpose().
    bool dequant_weight = false;

    // D1: dispatch_matmul with B stored [N,K] (no host K*N transpose). CPU
    // (host==device) and Metal advertise it; memory-separated backends
    // (CUDA) keep the host-transpose + dispatch_matmul path.
    bool matmul_nk = false;

    // Phase 3: FlashAttention
    bool flash_attention = false;

    // D3: flash attention with KV kept in cache-type storage (quantized
    // attention — the kernel dequants on the fly). K/V arrive as raw rows in
    // the KV cache type; the result is bit-exact with dispatch_flash_attention
    // on the dequantized K/V (same values, same op order).
    bool flash_attention_quant = false;

    // Phase 4: PagedAttention
    bool paged_attention = false;
    bool paged_attention_fp8 = false;
    bool paged_attention_int8 = false;

    // Q2: decode paged attention straight over the llama_kv_cache_view's
    // contiguous FP32 pools (no KV staging). Metal only; other backends keep
    // the stage-then-flash path.
    bool paged_attention_cache = false;

    // Phase 6: Fused kernels
    bool fused_rms_norm_gemv = false;
    bool fused_add_swiglu = false;

    /**
     * @brief Check if this capability set supports the named operation.
     */
    bool supports(const std::string& op_name) const {
        if (op_name == "add") return add;
        if (op_name == "mul") return mul;
        if (op_name == "fill") return fill;
        if (op_name == "matmul") return matmul;
        if (op_name == "rms_norm") return rms_norm;
        if (op_name == "swiglu") return swiglu;
        if (op_name == "yarn_rope") return yarn_rope;
        if (op_name == "gemv_fp8_e5m2") return gemv_fp8_e5m2;
        if (op_name == "gemv") return gemv;
        if (op_name == "dequant_weight") return dequant_weight;
        if (op_name == "matmul_nk") return matmul_nk;
        if (op_name == "flash_attention") return flash_attention;
        if (op_name == "flash_attention_quant") return flash_attention_quant;
        if (op_name == "paged_attention") return paged_attention;
        if (op_name == "paged_attention_cache") return paged_attention_cache;
        if (op_name == "paged_attention_fp8") return paged_attention_fp8;
        if (op_name == "paged_attention_int8") return paged_attention_int8;
        if (op_name == "fused_rms_norm_gemv") return fused_rms_norm_gemv;
        if (op_name == "fused_add_swiglu") return fused_add_swiglu;
        return false;
    }

    /**
     * @brief Merge another capability set into this one (logical OR).
     */
    KernelCapability& operator|=(const KernelCapability& other) {
        add = add || other.add;
        mul = mul || other.mul;
        fill = fill || other.fill;
        matmul = matmul || other.matmul;
        rms_norm = rms_norm || other.rms_norm;
        swiglu = swiglu || other.swiglu;
        yarn_rope = yarn_rope || other.yarn_rope;
        gemv_fp8_e5m2 = gemv_fp8_e5m2 || other.gemv_fp8_e5m2;
        gemv = gemv || other.gemv;
        dequant_weight = dequant_weight || other.dequant_weight;
        matmul_nk = matmul_nk || other.matmul_nk;
        flash_attention = flash_attention || other.flash_attention;
        flash_attention_quant = flash_attention_quant || other.flash_attention_quant;
        paged_attention = paged_attention || other.paged_attention;
        paged_attention_fp8 = paged_attention_fp8 || other.paged_attention_fp8;
        paged_attention_int8 = paged_attention_int8 || other.paged_attention_int8;
        fused_rms_norm_gemv = fused_rms_norm_gemv || other.fused_rms_norm_gemv;
        fused_add_swiglu = fused_add_swiglu || other.fused_add_swiglu;
        return *this;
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
 *
 * New in this phase:
 *   - Device transfer methods (copy between CPU and GPU, between GPUs)
 *   - Kernel capability queries (what operations each backend supports)
 *   - Transparent CPU fallback for unsupported operations
 */
class IBackend {
public:
    virtual ~IBackend() = default;

    /** @brief Unique backend identifier (e.g., "cpu:simd", "cuda:0", "metal:gpu"). */
    virtual std::string backend_id() const = 0;

    // ── Device Capability Queries ────────────────────────────────────────

    /**
     * @brief Physical device type this backend runs on.
     */
    virtual DeviceType device_type() const = 0;

    /**
     * @brief Whether this backend is available on the current system.
     */
    static bool is_available() { return false; }

    /**
     * @brief Kernel capabilities of this backend.
     *
     * Returns a KernelCapability struct describing which operations
     * this backend can execute natively. The CPU backend supports
     * everything (it is the universal fallback). GPU backends may
     * report fewer capabilities if certain kernels are not yet
     * implemented for that hardware.
     */
    virtual KernelCapability capabilities() const = 0;

    // ── Device Transfer Methods ──────────────────────────────────────────
    //
    // These methods move data between devices. They are called by the
    // BackendFactory when tensors on different devices need to interact.
    //
    // IMPORTANT: The caller is responsible for ensuring the destination
    // buffer has enough space. The backend does NOT allocate memory —
    // it only copies data.
    //
    // CPU → CPU: memcpy (fast, no synchronization needed)
    // CPU → GPU: device allocation + host-to-device copy + async sync
    // GPU → CPU: device-to-host copy + async sync
    // GPU → GPU: via host staging (H2D then D2H) or peer-to-peer if supported

    /**
     * @brief Copy data between two host pointers.
     *
     * Used for CPU↔CPU transfers. This is a simple memcpy.
     *
     * @param dst Destination pointer (host memory)
     * @param src Source pointer (host memory)
     * @param nbytes Number of bytes to copy
     */
    virtual void copy_cpu_to_cpu(void* dst, const void* src, size_t nbytes) {
        std::memcpy(dst, src, nbytes);
    }

    /**
     * @brief Copy host data to device memory.
     *
     * For CPU backends, this is a no-op (data is already on "device" = host).
     * For GPU backends, this performs a device memory allocation followed
     * by a host-to-device memcpy.
     *
     * @param device_ptr Output: pointer to device memory (allocated by backend)
     * @param host_ptr Source: host memory pointer
     * @param nbytes Number of bytes to copy
     * @return true if the copy succeeded
     */
    virtual bool copy_to_device(void** device_ptr, const void* host_ptr, size_t nbytes) {
        // Default: no-op for backends that don't support device memory
        (void)device_ptr;
        (void)host_ptr;
        (void)nbytes;
        return false;
    }

    /**
     * @brief Copy device data to host memory.
     *
     * For CPU backends, this is a no-op (data is already on host).
     * For GPU backends, this performs a device-to-host memcpy.
     *
     * @param host_ptr Destination: host memory pointer
     * @param device_ptr Source: device memory pointer
     * @param nbytes Number of bytes to copy
     * @return true if the copy succeeded
     */
    virtual bool copy_from_device(void* host_ptr, const void* device_ptr, size_t nbytes) {
        (void)host_ptr;
        (void)device_ptr;
        (void)nbytes;
        return false;
    }

    /**
     * @brief Copy data between two device pointers.
     *
     * For same-device transfers, this uses device-to-device copy.
     * For cross-device transfers, this falls back to host staging.
     *
     * @param dst Destination device pointer
     * @param src Source device pointer
     * @param nbytes Number of bytes to copy
     * @return true if the copy succeeded
     */
    virtual bool copy_device_to_device(void* dst, const void* src, size_t nbytes) {
        // Default: fall back to host staging
        std::vector<char> staging(nbytes);
        if (!copy_from_device(staging.data(), src, nbytes)) return false;
        return copy_to_device(&dst, staging.data(), nbytes);
    }

    /**
     * @brief Synchronize the device — wait for all pending operations to complete.
     *
     * For CUDA: cudaStreamSynchronize or cudaDeviceSynchronize.
     * For Metal: [commandBuffer waitUntilCompleted].
     * For CPU: no-op (all operations are synchronous).
     */
    virtual void synchronize() {}

    /**
     * @brief Begin a scope of consecutive dispatches sharing one device sync.
     *
     * Default: no-op (the dispatch already waits for itself). Metal
     * defers each dispatch's blocking wait to end_gpu_scope(), so a run
     * of dispatches with no host read of a dispatch's output in between
     * costs one sync instead of one per dispatch. Caller contract: while
     * a scope is open, do not read/write any buffer produced by an
     * in-scope dispatch from the host. Scopes must not nest and are not
     * thread-safe.
     */
    virtual void begin_gpu_scope() {}

    /**
     * @brief End a gpu scope — wait for every dispatch made since the
     *        matching begin_gpu_scope.
     *
     * After this returns, all in-scope outputs are valid for host reads.
     * Default: no-op. An unmatched end is a no-op.
     */
    virtual void end_gpu_scope() {}

    /**
     * @brief True while a gpu scope is open (dispatches deferring their
     *        waits). Used by callers that host-touch shared scratch a
     *        pending in-scope kernel may still read (they drain first).
     *        Default: false (scopes are no-ops).
     */
    virtual bool gpu_scope_active() const { return false; }

    // ── Operation Dispatch ───────────────────────────────────────────────
    //
    // Each dispatch method executes a specific operation. GPU backends
    // override these to launch hardware kernels. The CPU backend delegates
    // to the static Backend struct.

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
     * @brief RMS Normalization with learned weights: y = x * weights / sqrt(mean(x*x) + eps)
     * @param x Input tensor (n_tokens * hidden_dim elements)
     * @param weights Learned norm weights (hidden_dim elements)
     * @param y Output normalized tensor (n_tokens * hidden_dim elements)
     * @param n_tokens Number of tokens
     * @param hidden_dim Number of elements per token
     * @param eps Small constant for numerical stability
     */
    virtual void dispatch_rms_norm_with_weights(const float* x, const float* weights, float* y,
                                                 int64_t n_tokens, int64_t hidden_dim,
                                                 float eps = 1e-6f) = 0;

    /**
     * @brief SwiGLU Activation: y = x * sigmoid(x) * gate
     * @param x Input tensor (hidden_dim elements)
     * @param gate Gate tensor (hidden_dim elements)
     * @param y Output tensor
     */
    virtual void dispatch_swiglu(const float* x, const float* gate, float* y, int64_t hidden_dim) = 0;

    /**
     * @brief gpt-oss SwiGLU-OAI activation (per element), same arg order as
     * dispatch_swiglu (gate_exps output, up_exps output):
     *   x = min(gate, 7); u = clamp(up, -7, 7); out = x/(1+exp(-1.702*x)) * (u+1)
     */
    virtual void dispatch_swiglu_oai(const float* gate, const float* up, float* y, int64_t hidden_dim) = 0;

    /**
     * @brief RoPE (standard, NTK-scaled, and YaRN) on Q/K in attention layout.
     *
     * q is [n_tokens, n_heads_q, head_dim], k is [n_tokens, n_heads_k, head_dim]
     * (token-major; GQA: n_heads_k may be smaller, down to 1 for MQA). Consecutive
     * dimension pairs (2d, 2d+1) of every head are rotated in-place by
     * angle = positions[t] * freqs[d], with cos/sin scaled by mscale.
     *
     * `freqs` (head_dim/2 floats) and `mscale` are precomputed host-side from the
     * model's RopeSpec (standard: freqs[d] = base^(-2d/head_dim) * scale,
     * mscale = 1; YaRN: blended ext/interp frequency table + attn_factor
     * magnitude scale), so backends only need cos/sin and the rotation.
     */
    virtual void dispatch_yarn_rope(float* q, float* k, const int32_t* positions,
                                    int64_t n_tokens, int64_t n_heads_q,
                                    int64_t n_heads_k, int64_t head_dim,
                                    const float* freqs, float mscale) = 0;

    // ── Phase 2: Quantized GEMV Kernels ────────────────────────────────

    /**
     * @brief GEMV with FP8 E5M2 format
     */
    virtual void dispatch_gemv_fp8_e5m2(const uint8_t* A, const float* x, float* y,
                                        int64_t n_rows, int64_t n_cols) = 0;

    // ── Phase 6.20: Generic Quantized GEMV ──────────────────────────────

    /**
     * @brief Generic quantized GEMV entry point.
     *
     * Single dispatch surface that switches on the quantization type. This is the
     * extensible entry point — adding a new quantization requires one new switch
     * case rather than a new virtual method.
     *
     * A points to the raw quantized weight bytes in the layout of the given
     * QuantType (n_rows rows, n_cols elements each), as stored in the gguf file
     * and preserved verbatim by the loader. x has n_cols elements; y has n_rows.
     */
    virtual void dispatch_gemv(QuantType quant, const uint8_t* A,
                               const float* x, float* y,
                               int64_t n_rows, int64_t n_cols) = 0;

    // ── D1: Quantized-Weight Dequant + Transpose (M>1 GEMM) ────────────

    /**
     * @brief True iff this backend has a native kernel that dequantizes a raw
     *        [N,K] quantized weight into an FP32 [K,N] (transposed) buffer for
     *        the given QuantType. Default: no native coverage.
     */
    virtual bool supports_dequant_transpose(QuantType /*quant*/) const {
        return false;
    }

    /**
     * @brief Dequantize a raw quantized weight into its transposed FP32 view.
     *
     * raw_nk holds N rows of K elements in the layout of `quant` (the exact
     * bytes stored in the GGUF tensor, row-major [N,K]); out_kn receives K*N
     * floats laid out [K,N] — out[k*N + n] = dequant(row n, col k) — so the
     * result feeds dispatch_matmul directly. Only call for types where
     * supports_dequant_transpose() is true.
     */
    virtual void dispatch_dequant_transpose(const uint8_t* raw_nk, QuantType quant,
                                            float* out_kn, int64_t K, int64_t N) {
        throw std::runtime_error("dispatch_dequant_transpose not supported by " +
                                 backend_id());
    }

    /**
     * @brief Matrix multiply with B stored [N,K] (rows = outputs):
     *        C = A @ B^T, skipping the host K*N transpose.
     *
     * Advertised via capabilities().matmul_nk. The default throws so
     * memory-separated backends (CUDA) keep the old host-transpose +
     * dispatch_matmul path until they implement a native kernel.
     */
    virtual void dispatch_matmul_nk(const float* A, const float* B_nk, float* C,
                                    int64_t M, int64_t K, int64_t N) {
        throw std::runtime_error("dispatch_matmul_nk not supported by " +
                                 backend_id());
    }

    // ── Phase 3: FlashAttention Kernels ────────────────────────────────

    /**
     * @brief FlashAttention-2 with online softmax reduction.
     * @param positions Logical token positions for causal masking (optional, nullptr for array-index masking).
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
        bool is_causal,
        const int32_t* positions = nullptr,
        int64_t window = 0,
        const float* sinks = nullptr,
        // QSA selection mask: [seq_q, seq_k] row-major additive bias folded
        // into the scaled score before the softmax (0.0f keep / -INFINITY
        // drop), shared across the batch; nullptr = no mask. Callers keep at
        // least one cell per query row (a fully-masked row is degenerate).
        const float* mask = nullptr) = 0;

    /**
     * @brief FlashAttention with KV kept in cache-type storage (D3).
     *
     * K/V are token-major [seq_k, n_kv_heads, head_dim] rows in `kv_quant`
     * storage — the same block encoding the KV cache uses per row (see
     * llama_kv_cache_view::raw_key_row). The kernel dequants on the fly, so
     * the caller never materializes an FP32 K/V build. The result is
     * bit-exact with dispatch_flash_attention on dequantized K/V: the kernel
     * consumes exactly the dequant_element values, in the same op order.
     *
     * Advertised via capabilities().flash_attention_quant; the default
     * throws so backends without a quantized-kernel (CUDA) keep the
     * dequant-then-dispatch path.
     */
    virtual void dispatch_flash_attention_quant(
        const float* q,
        const uint8_t* k_raw,
        const uint8_t* v_raw,
        float* out,
        QuantType kv_quant,
        int64_t batch_size,
        int64_t n_heads,
        int64_t n_kv_heads,
        int64_t seq_q,
        int64_t seq_k,
        int64_t head_dim,
        float scale,
        bool is_causal,
        const int32_t* positions = nullptr) {
        throw std::runtime_error("dispatch_flash_attention_quant not supported by " +
                                 backend_id());
    }

    // ── Phase 4: PagedAttention Kernels ────────────────────────────────

    /**
     * @brief PagedAttention with non-contiguous KV cache (vLLM-style).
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

    /**
     * @brief Decode paged attention over the llama_kv_cache_view's contiguous
     *        pools (FP32 cache only).
     *
     * One query token per slot, at the tail of its context: the kernel attends
     * to every cached token (0..context_lens[slot]-1). For a decode step the
     * cache holds exactly the causal prefix, so no mask is applied. K/V are
     * read directly from the view's contiguous key/value pools — block b at
     * pool + b * n_layers * n_kv_heads * head_dim * block_size, (offset,
     * layer) at (offset * n_layers + layer) * n_kv_heads * head_dim —
     * following the per-token block tables, so it stays correct across
     * defragmentation and shared (refcounted) blocks.
     *
     * Advertised via capabilities().paged_attention_cache (Metal); the
     * default throws so other backends keep the stage-then-flash path.
     */
    virtual void dispatch_paged_attention_cache(
        const float* q,
        const uint8_t* k_pool,
        const uint8_t* v_pool,
        float* out,
        const int32_t* block_tables,
        const int32_t* block_offsets,
        const int32_t* context_lens,
        int64_t n_slots,
        int64_t n_heads,
        int64_t n_kv_heads,
        int64_t head_dim,
        int64_t block_size,
        int64_t max_tokens,
        int64_t n_layers,
        int64_t layer,
        int64_t pool_blocks,
        float scale) {
        throw std::runtime_error("dispatch_paged_attention_cache not supported by " +
                                 backend_id());
    }

    // ── Phase 5: Quantized KV Cache Kernels ──────────────────────────

    /**
     * @brief PagedAttention with FP8 E5M2 quantized KV cache.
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
     */
    virtual void dispatch_fused_add_swiglu(
        const float* x,
        const float* bias,
        const float* gate,
        float* out,
        int64_t hidden_dim) = 0;

    // ── Memory Allocation ────────────────────────────────────────────────

    /**
     * @brief The backend's own device memory allocator.
     *
     * Non-owning: the backend owns the allocator and outlives any consumer
     * (BackendFactory backends are process-lifetime singletons). Callers may
     * wrap the returned pointer in a shared_ptr with a no-op deleter so a
     * Buffer's shared_ptr<IMemoryAllocator> keeps working without ownership.
     *
     * @return The allocator, or nullptr if the backend has no device
     *         allocator (callers fall back to their own host allocator).
     */
    virtual IMemoryAllocator* allocator() { return nullptr; }
};

// ============================================================================
// Backend — Static CPU implementations (backward compatibility)
//
// This struct provides inline CPU implementations for all operations.
// It is preserved for backward compatibility. New code should use
// BackendFactory for device-aware dispatch.
// ============================================================================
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
        float sum_sq = 0.0f;
        for (int64_t i = 0; i < hidden_dim; ++i) {
            sum_sq += x[i] * x[i];
        }
        float rms = 1.0f / std::sqrt(sum_sq / hidden_dim + eps);
        for (int64_t i = 0; i < hidden_dim; ++i) {
            y[i] = x[i] * rms;
        }
    }

    static void dispatch_rms_norm_with_weights(const float* x, const float* weights, float* y,
                                                int64_t n_tokens, int64_t hidden_dim,
                                                float eps = 1e-6f) {
        for (int64_t t = 0; t < n_tokens; ++t) {
            const float* row = x + t * hidden_dim;
            float* out_row = y + t * hidden_dim;
            float sum_sq = 0.0f;
            for (int64_t i = 0; i < hidden_dim; ++i) {
                sum_sq += row[i] * row[i];
            }
            float rms = 1.0f / std::sqrt(sum_sq / hidden_dim + eps);
            for (int64_t i = 0; i < hidden_dim; ++i) {
                out_row[i] = row[i] * rms * weights[i];
            }
        }
    }

    static void dispatch_swiglu(const float* x, const float* gate, float* y, int64_t hidden_dim) {
        for (int64_t i = 0; i < hidden_dim; ++i) {
            float x_val = x[i];
            float gate_val = gate[i];
            float sigmoid = 1.0f / (1.0f + std::exp(-x_val));
            y[i] = x_val * sigmoid * gate_val;
        }
    }

    // gpt-oss SwiGLU-OAI reference (mirrors the reference ggml op): the gate
    // branch goes through x/(1+exp(-1.702x)) (capped at 7), the up branch is
    // clamped to [-7,7] then shifted by +1. Same arg order as dispatch_swiglu.
    static void dispatch_swiglu_oai(const float* gate, const float* up, float* y, int64_t hidden_dim) {
        const float alpha = 1.702f, limit = 7.0f;
        for (int64_t i = 0; i < hidden_dim; ++i) {
            const float x = std::min(gate[i], limit);
            const float u = std::clamp(up[i], -limit, limit);
            y[i] = (x / (1.0f + std::exp(-alpha * x))) * (u + 1.0f);
        }
    }

    static void dispatch_fused_rms_norm_gemv(const float* x, const float* W, float* out,
                                              int64_t hidden_dim, int64_t out_dim,
                                              float eps = 1e-6f) {
        float sum_sq = 0.0f;
        for (int64_t i = 0; i < hidden_dim; ++i) {
            sum_sq += x[i] * x[i];
        }
        float rms = 1.0f / std::sqrt(sum_sq / hidden_dim + eps);
        for (int64_t j = 0; j < out_dim; ++j) {
            const float* w_row = W + j * hidden_dim;
            float dot = 0.0f;
            for (int64_t i = 0; i < hidden_dim; ++i) {
                dot += (x[i] * rms) * w_row[i];
            }
            out[j] = dot;
        }
    }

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

} // namespace tekom
