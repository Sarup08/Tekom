#pragma once

#include <memory>
#include <string>
#include <stdexcept>

#include "tekom/core/memory.h"
#include "tekom/backend/backend.h"

#ifdef HAVE_CUDA
#include <cuda_runtime.h>
#endif

namespace tekom {

#ifdef HAVE_CUDA

// ---------------------------------------------------------------------------
// CUDA_CHECK — convert any non-success CUDA runtime call into a structured
// exception with file/line context.
// ---------------------------------------------------------------------------
#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t _err = (call);                                             \
        if (_err != cudaSuccess) {                                             \
            throw std::runtime_error(                                          \
                std::string("CUDA error at ") + __FILE__ + ":" +                \
                std::to_string(__LINE__) + " — " + cudaGetErrorString(_err));   \
        }                                                                      \
    } while (0)

// ---------------------------------------------------------------------------
// CudaStream — RAII wrapper around a cudaStream_t.
//
// Every non-default-stream allocation / kernel launch should be tagged with a
// stream so that work on different streams can overlap.  The default stream
// (nullptr) is used when no explicit stream is supplied.
// ---------------------------------------------------------------------------
class CudaStream {
public:
    CudaStream() {
        CUDA_CHECK(cudaStreamCreate(&stream_));
    }

    ~CudaStream() {
        if (stream_) {
            cudaStreamDestroy(stream_);
        }
    }

    // Non-copyable, movable
    CudaStream(const CudaStream&) = delete;
    CudaStream& operator=(const CudaStream&) = delete;
    CudaStream(CudaStream&& other) noexcept : stream_(other.stream_) {
        other.stream_ = nullptr;
    }
    CudaStream& operator=(CudaStream&& other) noexcept {
        if (this != &other) {
            if (stream_) cudaStreamDestroy(stream_);
            stream_ = other.stream_;
            other.stream_ = nullptr;
        }
        return *this;
    }

    cudaStream_t get() const noexcept { return stream_; }

private:
    cudaStream_t stream_ = nullptr;
};

// ---------------------------------------------------------------------------
// CUDA_PROFILE — profiling wrapper for CUDA kernel dispatch.
//
// Records CUDA events before and after a kernel launch, then reports
// timing to the GPUProfiler. Usage:
//
//   CUDA_PROFILE(stream_, "flash_attn_v2", bytes) {
//       flash_attn_v2_cuda(..., stream_->get());
//   }
//
// When profiling is disabled this is a no-op.
// ---------------------------------------------------------------------------
#define CUDA_PROFILE(stream, kernel_name, bytes) \
    do { \
        if (tekom::GPUProfiler::instance().is_enabled()) { \
            cudaEvent_t _prof_start, _prof_end; \
            cudaEventCreate(&_prof_start); \
            cudaEventCreate(&_prof_end); \
            cudaEventRecord(_prof_start, stream); \
            do {

#define CUDA_PROFILE_END(stream, kernel_name, bytes) \
        } while(0); \
            cudaEventRecord(_prof_end, stream); \
            cudaEventSynchronize(_prof_end); \
            float _prof_ms = 0.0f; \
            cudaEventElapsedTime(&_prof_ms, _prof_start, _prof_end); \
            cudaEventDestroy(_prof_start); \
            cudaEventDestroy(_prof_end); \
            tekom::GPUProfiler::instance().record_kernel( \
                kernel_name, "cuda:0", static_cast<double>(_prof_ms), 0.0, 0.0, bytes); \
        } \
    } while(0)

// ---------------------------------------------------------------------------
// CudaMemoryAllocator — device-memory allocator implementing IMemoryAllocator.
//
// Uses cudaMalloc / cudaFree by default.  When the runtime reports CUDA >= 11.2
// the async variants (cudaMallocAsync / cudaFreeAsync) are used automatically
// via allocate_async() / free_async().  The sync methods always fall back to
// the classic API so callers that don't need async behaviour get deterministic
// behaviour on any CUDA version.
// ---------------------------------------------------------------------------
class CudaMemoryAllocator : public IMemoryAllocator {
public:
    /**
     * @param device_id  CUDA device ordinal (0-based).
     * @param stream     Stream used by async variants.  nullptr ⇒ default stream.
     */
    CudaMemoryAllocator(int device_id = 0, cudaStream_t stream = nullptr);
    ~CudaMemoryAllocator() override;

    // IMemoryAllocator
    void* allocate(size_t size_bytes) override;
    void  free(void* ptr) override;
    std::string get_device_id() const override;

    // Async variants (CUDA 11.2+).  Fall back to sync API on older runtimes.
    void* allocate_async(size_t size_bytes);
    void  free_async(void* ptr);

private:
    int         device_id_;
    cudaStream_t stream_;
    bool        use_async_api_;   // true when runtime >= 11.2
};

#endif // HAVE_CUDA

// ---------------------------------------------------------------------------
// CudaBackend — always defined.  When HAVE_CUDA is set it owns a real
// CudaStream + CudaMemoryAllocator; otherwise it is a no-op stub so that
// demo code can call is_available() on every platform.
// ---------------------------------------------------------------------------
class CudaBackend : public IBackend {
public:
    explicit CudaBackend(int device_id = 0);
    ~CudaBackend();

    std::string backend_id() const;
    static bool is_available();

    // ── Device Capability Queries ────────────────────────────────────────

    DeviceType device_type() const { return DeviceType::CUDA; }

    /**
     * @brief CUDA backend capabilities.
     *
     * When HAVE_CUDA is defined, CUDA supports all operations that have
     * kernel implementations. The CPU fallback covers the rest.
     */
    KernelCapability capabilities() const;

    // ── Device Transfer Methods ──────────────────────────────────────────

    /**
     * @brief Copy host data to CUDA device memory.
     *
     * Allocates device memory via cudaMalloc, copies via cudaMemcpy,
     * and synchronizes the stream to ensure the data is ready.
     */
    bool copy_to_device(void** device_ptr, const void* host_ptr, size_t nbytes) override;

    /**
     * @brief Copy CUDA device data to host memory.
     *
     * Copies via cudaMemcpy (host-to-device direction), then synchronizes
     * the stream so the host can safely read the data.
     */
    bool copy_from_device(void* host_ptr, const void* device_ptr, size_t nbytes) override;

    /**
     * @brief Synchronize the CUDA stream.
     *
     * Waits for all pending async work on this backend's stream to complete.
     * Called after dispatch methods that launch async kernels.
     */
    void synchronize() override;

    // ── Dispatch Methods (always overridden) ─────────────────────────────
    void dispatch_add(const float* a, const float* b, float* c, int64_t n) override;
    void dispatch_mul(const float* a, const float* b, float* c, int64_t n) override;
    void dispatch_fill(float value, float* data, int64_t n) override;
    void dispatch_matmul(const float* A, const float* B, float* C,
                         int64_t M, int64_t K, int64_t N) override;
    void dispatch_rms_norm(const float* x, float* y, int64_t hidden_dim, float eps = 1e-6f) override;
    void dispatch_rms_norm_with_weights(const float* x, const float* weights, float* y,
                                         int64_t n_tokens, int64_t hidden_dim,
                                         float eps = 1e-6f) override;
    void dispatch_swiglu(const float* x, const float* gate, float* y, int64_t hidden_dim) override;
    void dispatch_yarn_rope(float* q, float* k, const int32_t* positions,
                            int64_t n_tokens, int64_t n_heads_q,
                            int64_t n_heads_k, int64_t head_dim,
                            const float* freqs, float mscale) override;
    void dispatch_gemv_q4_0(const uint8_t* A, const float* scales,
                            const float* x, float* y,
                            int64_t n_rows, int64_t n_cols) override;
    void dispatch_gemv_q8_0(const int8_t* A, const float* scales,
                            const float* x, float* y,
                            int64_t n_rows, int64_t n_cols) override;
    void dispatch_gemv_fp8_e5m2(const uint8_t* A, const float* x, float* y,
                                int64_t n_rows, int64_t n_cols) override;
    void dispatch_gemv(QuantType quant, const uint8_t* A, const float* x,
                       float* y, int64_t n_rows, int64_t n_cols) override;
    void dispatch_flash_attention(
        const float* q, const float* k, const float* v, float* out,
        int64_t batch_size, int64_t n_heads, int64_t n_kv_heads,
        int64_t seq_q, int64_t seq_k, int64_t head_dim,
        float scale, bool is_causal,
        const int32_t* positions = nullptr) override;
    void dispatch_paged_attention(
        const float* q, const float* k_cache, const float* v_cache, float* out,
        const int32_t* block_tables, const int32_t* context_lens,
        int64_t batch_size, int64_t n_heads, int64_t n_kv_heads,
        int64_t head_dim, int64_t block_size, int64_t max_blocks_per_seq,
        float scale) override;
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
    void dispatch_fused_rms_norm_gemv(
        const float* x, const float* W, float* out,
        int64_t hidden_dim, int64_t out_dim, float eps = 1e-6f) override;
    void dispatch_fused_add_swiglu(
        const float* x, const float* bias, const float* gate, float* out,
        int64_t hidden_dim) override;

#ifdef HAVE_CUDA
    /** @brief The backend's CUDA device allocator (non-owning). */
    IMemoryAllocator* allocator() override;
#endif

private:
    int device_id_;
#ifdef HAVE_CUDA
    std::unique_ptr<CudaStream> stream_;
    std::shared_ptr<CudaMemoryAllocator> allocator_;
#endif
};

} // namespace tekom
