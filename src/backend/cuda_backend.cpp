#include "mlx_engine/backend/cuda_backend.h"
#include "mlx_engine/backend/cuda_kernels.h"
#include "mlx_engine/backend/backend.h"

#include <iostream>

namespace mlx_engine {

#ifdef HAVE_CUDA

// ============================================================================
// CudaStream
// ============================================================================
// Implementation is header-only (RAII wrapper around cudaStream_t).

// ============================================================================
// CudaMemoryAllocator
// ============================================================================

CudaMemoryAllocator::CudaMemoryAllocator(int device_id, cudaStream_t stream)
    : device_id_(device_id)
    , stream_(stream)
{
    // Select the device so subsequent allocations land on the right GPU.
    CUDA_CHECK(cudaSetDevice(device_id_));

    // Probe the runtime version once at construction time.
    int runtime_version = 0;
    CUDA_CHECK(cudaRuntimeGetVersion(&runtime_version));
    use_async_api_ = (runtime_version >= 11020);  // 11.2 = 11020

    if (use_async_api_) {
        std::cout << "[CudaMemoryAllocator] Async API available (runtime "
                  << runtime_version / 1000 << "."
                  << (runtime_version % 1000) / 10 << ")" << std::endl;
    } else {
        std::cout << "[CudaMemoryAllocator] Async API unavailable (runtime "
                  << runtime_version / 1000 << "."
                  << (runtime_version % 1000) / 10
                  << "), using sync cudaMalloc/cudaFree." << std::endl;
    }
}

CudaMemoryAllocator::~CudaMemoryAllocator() = default;

void* CudaMemoryAllocator::allocate(size_t size_bytes) {
    if (size_bytes == 0) return nullptr;

    void* ptr = nullptr;
    CUDA_CHECK(cudaMalloc(&ptr, size_bytes));
    std::cout << "[CudaMemoryAllocator] cudaMalloc " << size_bytes
              << " bytes → " << ptr << " on device " << device_id_ << std::endl;
    return ptr;
}

void CudaMemoryAllocator::free(void* ptr) {
    if (!ptr) return;
    CUDA_CHECK(cudaFree(ptr));
    std::cout << "[CudaMemoryAllocator] cudaFree " << ptr
              << " on device " << device_id_ << std::endl;
}

std::string CudaMemoryAllocator::get_device_id() const {
    return "cuda:" + std::to_string(device_id_);
}

void* CudaMemoryAllocator::allocate_async(size_t size_bytes) {
    if (size_bytes == 0) return nullptr;

    if (use_async_api_) {
        void* ptr = nullptr;
        CUDA_CHECK(cudaMallocAsync(&ptr, size_bytes, stream_));
        std::cout << "[CudaMemoryAllocator] cudaMallocAsync " << size_bytes
                  << " bytes → " << ptr << " on stream " << stream_ << std::endl;
        return ptr;
    }
    // Fallback for older runtimes
    return allocate(size_bytes);
}

void CudaMemoryAllocator::free_async(void* ptr) {
    if (!ptr) return;

    if (use_async_api_) {
        CUDA_CHECK(cudaFreeAsync(ptr, stream_));
        std::cout << "[CudaMemoryAllocator] cudaFreeAsync " << ptr
                  << " on stream " << stream_ << std::endl;
    } else {
        free(ptr);
    }
}

// ============================================================================
// CudaBackend
// ============================================================================

CudaBackend::CudaBackend(int device_id)
    : device_id_(device_id)
{
    // Verify the device exists before doing any work.
    int device_count = 0;
    cudaError_t err = cudaGetDeviceCount(&device_count);
    if (err != cudaSuccess || device_count == 0) {
        std::cerr << "[CudaBackend] CUDA not available: "
                  << cudaGetErrorString(err) << std::endl;
        return;
    }

    if (device_id >= device_count) {
        std::cerr << "[CudaBackend] Device " << device_id
                  << " not found (only " << device_count << " device(s) available)."
                  << std::endl;
        return;
    }

    // Query device properties for logging.
    cudaDeviceProp props{};
    CUDA_CHECK(cudaGetDeviceProperties(&props, device_id_));
    std::cout << "[CudaBackend] CUDA device " << device_id_
              << " — " << props.name
              << " (" << (props.totalGlobalMem / (1024 * 1024)) << " MiB)"
              << std::endl;

    stream_ = std::make_unique<CudaStream>();
    allocator_ = std::make_shared<CudaMemoryAllocator>(device_id_, stream_->get());
}

CudaBackend::~CudaBackend() {
    if (stream_) {
        // Synchronize so any pending async work completes before we tear down.
        CUDA_CHECK(cudaStreamSynchronize(stream_->get()));
    }
}

std::string CudaBackend::backend_id() const {
    return "cuda:" + std::to_string(device_id_);
}

bool CudaBackend::is_available() {
    int device_count = 0;
    cudaError_t err = cudaGetDeviceCount(&device_count);
    return (err == cudaSuccess && device_count > 0);
}

CudaMemoryAllocator& CudaBackend::allocator() {
    return *allocator_;
}

// ============================================================================
// Kernel capabilities — CUDA supports all operations with kernel
// implementations. The CPU fallback covers the rest.
// ============================================================================
KernelCapability CudaBackend::capabilities() const {
    KernelCapability caps;
    caps.add = true;
    caps.mul = true;
    caps.fill = true;
    caps.matmul = true;
    caps.rms_norm = true;
    caps.swiglu = true;
    caps.yarn_rope = true;
    caps.gemv_q4_0 = true;
    caps.gemv_q8_0 = true;
    caps.gemv_fp8_e5m2 = true;
    caps.flash_attention = true;
    caps.paged_attention = true;
    caps.paged_attention_fp8 = true;
    caps.paged_attention_int8 = true;
    caps.fused_rms_norm_gemv = true;
    caps.fused_add_swiglu = true;
    return caps;
}

// ============================================================================
// Device transfer methods
//
// These move data between host and device memory. They are called by the
// BackendFactory when tensors on different devices need to interact.
// ============================================================================

/**
 * @brief Copy host data to CUDA device memory.
 *
 * Allocates device memory via cudaMalloc, copies via cudaMemcpy,
 * and synchronizes the stream to ensure the data is ready for use.
 *
 * The allocated device pointer is stored in *device_ptr so the caller
 * can free it later with CudaMemoryAllocator::free().
 */
bool CudaBackend::copy_to_device(void** device_ptr, const void* host_ptr, size_t nbytes) {
    if (!device_ptr || !host_ptr || nbytes == 0) return false;

    // Allocate device memory
    void* d_ptr = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ptr, nbytes));

    // Copy host → device asynchronously on our stream
    CUDA_CHECK(cudaMemcpyAsync(d_ptr, host_ptr, nbytes, cudaMemcpyHostToDevice, stream_->get()));

    // Synchronize the stream so the data is guaranteed to be on device
    // before we return. This is necessary because the caller may immediately
    // dispatch a kernel that reads from this buffer.
    CUDA_CHECK(cudaStreamSynchronize(stream_->get()));

    *device_ptr = d_ptr;
    return true;
}

/**
 * @brief Copy CUDA device data to host memory.
 *
 * Copies via cudaMemcpyAsync (device-to-host), then synchronizes the
 * stream so the host buffer is valid when we return.
 */
bool CudaBackend::copy_from_device(void* host_ptr, const void* device_ptr, size_t nbytes) {
    if (!host_ptr || !device_ptr || nbytes == 0) return false;

    // Copy device → host asynchronously
    CUDA_CHECK(cudaMemcpyAsync(host_ptr, device_ptr, nbytes, cudaMemcpyDeviceToHost, stream_->get()));

    // Synchronize so the host buffer is valid on return
    CUDA_CHECK(cudaStreamSynchronize(stream_->get()));

    return true;
}

/**
 * @brief Synchronize the CUDA stream.
 *
 * Waits for all pending async work on this backend's stream to complete.
 * Called after dispatch methods that launch async kernels to ensure
 * results are ready before the caller reads them.
 */
void CudaBackend::synchronize() {
    if (stream_) {
        CUDA_CHECK(cudaStreamSynchronize(stream_->get()));
    }
}

void CudaBackend::dispatch_flash_attention(
    const float* q, const float* k, const float* v, float* out,
    int64_t batch_size, int64_t n_heads, int64_t n_kv_heads,
    int64_t seq_q, int64_t seq_k, int64_t head_dim,
    float scale, bool is_causal)
{
    // Flatten batch and head dimensions for kernel launch
    int64_t M = batch_size * n_heads * seq_q;
    int64_t N = batch_size * n_kv_heads * seq_k;

    // For simplicity, process one head at a time (production would batch)
    for (int64_t b = 0; b < batch_size; ++b) {
        for (int64_t h = 0; h < n_heads; ++h) {
            const float* q_ptr = q + (b * n_heads + h) * seq_q * head_dim;
            const float* k_ptr = k + (b * n_kv_heads + (h * n_kv_heads / n_heads)) * seq_k * head_dim;
            const float* v_ptr = v + (b * n_kv_heads + (h * n_kv_heads / n_heads)) * seq_k * head_dim;
            float* out_ptr = out + (b * n_heads + h) * seq_q * head_dim;

            // Choose between V2 and Split-K based on sequence length
            if (seq_k > 2048) {
                // Split-K for long sequences
                int num_splits = (seq_k + 511) / 512;  // ~512 tokens per split
                size_t workspace_size = num_splits * M * head_dim * sizeof(float);
                float* workspace = nullptr;
                CUDA_CHECK(cudaMalloc(&workspace, workspace_size));

                flash_attn_split_k_cuda(q_ptr, k_ptr, v_ptr, out_ptr,
                                       workspace, seq_q, seq_k, head_dim,
                                       scale, is_causal, num_splits, stream_->get());

                CUDA_CHECK(cudaFree(workspace));
            } else {
                // FlashAttention-2 for shorter sequences
                flash_attn_v2_cuda(q_ptr, k_ptr, v_ptr, out_ptr,
                                  seq_q, seq_k, head_dim, scale, is_causal,
                                  stream_->get());
            }
        }
    }
}

void CudaBackend::dispatch_paged_attention(
    const float* q, const float* k_cache, const float* v_cache, float* out,
    const int32_t* block_tables, const int32_t* context_lens,
    int64_t batch_size, int64_t n_heads, int64_t n_kv_heads,
    int64_t head_dim, int64_t block_size, int64_t max_blocks_per_seq,
    float scale)
{
    // Flatten batch dimension for kernel launch
    // q: [batch_size * seq_q, n_heads, head_dim]
    // out: [batch_size * seq_q, n_heads, head_dim]
    int64_t total_tokens = batch_size;  // seq_q is per-batch

    paged_attention_v1_cuda(q, k_cache, v_cache, out, block_tables, context_lens,
                           total_tokens, n_heads, n_kv_heads, head_dim,
                           block_size, max_blocks_per_seq, scale, stream_->get());
}

void CudaBackend::dispatch_fused_rms_norm_gemv(
    const float* x, const float* W, float* out,
    int64_t hidden_dim, int64_t out_dim, float eps)
{
    fused_rms_norm_gemv_cuda(x, W, out, hidden_dim, out_dim, eps, stream_->get());
}

void CudaBackend::dispatch_fused_add_swiglu(
    const float* x, const float* bias, const float* gate, float* out,
    int64_t hidden_dim)
{
    fused_add_swiglu_cuda(x, bias, gate, out, hidden_dim, stream_->get());
}

#else // !HAVE_CUDA

// ── Stub implementations when CUDA is not compiled in ──────────────────────

CudaBackend::CudaBackend(int) {}
CudaBackend::~CudaBackend() = default;

std::string CudaBackend::backend_id() const { return "cuda:0"; }

bool CudaBackend::is_available() { return false; }

DeviceType CudaBackend::device_type() const { return DeviceType::CUDA; }

KernelCapability CudaBackend::capabilities() const {
    // Return empty capabilities when CUDA is not available — the
    // BackendFactory will skip this backend and fall back to CPU.
    return KernelCapability{};
}

bool CudaBackend::copy_to_device(void**, const void*, size_t) { return false; }
bool CudaBackend::copy_from_device(void*, const void*, size_t) { return false; }
void CudaBackend::synchronize() {}

#endif // HAVE_CUDA

} // namespace mlx_engine
