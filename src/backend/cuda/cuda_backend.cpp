#include "tekom/backend/cuda/cuda_backend.h"
#include "tekom/backend/cuda/cuda_kernels.h"
#include "tekom/backend/backend.h"

#include <iostream>
#include <stdexcept>

namespace tekom {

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
    , stream_(nullptr)
    , allocator_(nullptr)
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

IMemoryAllocator* CudaBackend::allocator() {
    return allocator_.get();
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
    // yarn_rope: not advertised — the old CUDA kernel was layout-wrong and
    // unverified; the executor's host RoPE path is used instead (D4).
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
    float scale, bool is_causal,
    const int32_t* positions)
{
    // The executor passes Q/K/V in the token-major layout (see
    // TransformerExecutor::embd_to_attention and the CPU kernel in
    // cpu_backend.h): Q/Out are [batch, seq_q, n_heads, head_dim], K/V are
    // [batch, seq_k, n_kv_heads, head_dim]. The flash-attn kernels consume
    // contiguous per-head [rows, head_dim] matrices, so per head we stage the
    // strided rows into temp device buffers, run the kernel, and scatter the
    // result back. (An earlier version sliced head-major —
    // (b*n_heads+h)*seq_q*head_dim — which read other tokens'/heads' rows
    // whenever seq > 1.)
    cudaStream_t stream = stream_->get();

    // One staging buffer holds Q, K, V, Out for a single head. Q and Out use
    // seq_q rows, K and V use seq_k rows.
    int64_t stage_rows = seq_q > seq_k ? seq_q : seq_k;
    size_t stage_elems = 4 * stage_rows * head_dim;
    float* stage = nullptr;
    CUDA_CHECK(cudaMalloc(&stage, stage_elems * sizeof(float)));
    float* q_tmp = stage;
    float* k_tmp = stage + stage_rows * head_dim;
    float* v_tmp = stage + 2 * stage_rows * head_dim;
    float* o_tmp = stage + 3 * stage_rows * head_dim;

    // The kernels mask on LOGICAL positions (device copy of the host array);
    // nullptr keeps the array-index mask.
    int32_t* pos_dev = nullptr;
    if (positions) {
        CUDA_CHECK(cudaMalloc(&pos_dev, (size_t)seq_k * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpyAsync(pos_dev, positions, (size_t)seq_k * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream));
    }

    // Gather/scatter rows: dst[r*row_len+c] = src[r*src_stride+c].
    auto stage_rows_kernel = [] __global__(
            const float* src, float* dst, int64_t n_rows, int64_t row_len, int64_t src_stride) {
        int64_t idx = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
        int64_t total = n_rows * row_len;
        if (idx >= total) return;
        int64_t r = idx / row_len;
        int64_t c = idx - r * row_len;
        dst[idx] = src[r * src_stride + c];
    };
    auto launch_stage = [&](const float* src, float* dst, int64_t n_rows, int64_t src_stride) {
        int64_t total = n_rows * head_dim;
        int blocks = (int)((total + 255) / 256);
        stage_rows_kernel<<<blocks, 256, 0, stream>>>(src, dst, n_rows, head_dim, src_stride);
    };

    // For simplicity, process one head at a time (production would batch)
    for (int64_t b = 0; b < batch_size; ++b) {
        for (int64_t h = 0; h < n_heads; ++h) {
            int64_t kvh = (h * n_kv_heads) / n_heads;
            const float* q_src = q + ((b * seq_q) * n_heads + h) * head_dim;
            const float* k_src = k + ((b * seq_k) * n_kv_heads + kvh) * head_dim;
            const float* v_src = v + ((b * seq_k) * n_kv_heads + kvh) * head_dim;
            float* o_dst = out + ((b * seq_q) * n_heads + h) * head_dim;

            launch_stage(q_src, q_tmp, seq_q, n_heads * head_dim);
            launch_stage(k_src, k_tmp, seq_k, n_kv_heads * head_dim);
            launch_stage(v_src, v_tmp, seq_k, n_kv_heads * head_dim);

            // Choose between V2 and Split-K based on sequence length
            if (seq_k > 2048) {
                // Split-K for long sequences
                int num_splits = (int)((seq_k + 511) / 512);  // ~512 tokens per split
                // The kernel indexes Workspace[split][row < seq_q][col < head_dim].
                size_t workspace_size = (size_t)num_splits * seq_q * head_dim * sizeof(float);
                float* workspace = nullptr;
                CUDA_CHECK(cudaMalloc(&workspace, workspace_size));

                CUDA_PROFILE(stream, "flash_attn_split_k", workspace_size);
                flash_attn_split_k_cuda(q_tmp, k_tmp, v_tmp, o_tmp,
                                       workspace, seq_q, seq_k, head_dim,
                                       scale, is_causal, num_splits, pos_dev, stream);
                CUDA_PROFILE_END(stream, "flash_attn_split_k", workspace_size);

                CUDA_CHECK(cudaFree(workspace));
            } else {
                // FlashAttention-2 for shorter sequences
                CUDA_PROFILE(stream, "flash_attn_v2", stage_elems * sizeof(float));
                flash_attn_v2_cuda(q_tmp, k_tmp, v_tmp, o_tmp,
                                  seq_q, seq_k, head_dim, scale, is_causal,
                                  pos_dev, stream);
                CUDA_PROFILE_END(stream, "flash_attn_v2", stage_elems * sizeof(float));
            }

            // Scatter the head's output back into the token-major Out.
            launch_stage(o_tmp, o_dst, seq_q, n_heads * head_dim);
        }
    }

    CUDA_CHECK(cudaFree(stage));
    if (pos_dev) CUDA_CHECK(cudaFree(pos_dev));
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
    size_t bytes = (total_tokens * n_heads * head_dim +
                   max_blocks_per_seq * n_kv_heads * head_dim * block_size +
                   max_blocks_per_seq * n_kv_heads * block_size * head_dim) * sizeof(float);

    CUDA_PROFILE(stream_->get(), "paged_attention_v1", bytes);
    paged_attention_v1_cuda(q, k_cache, v_cache, out, block_tables, context_lens,
                           total_tokens, n_heads, n_kv_heads, head_dim,
                           block_size, max_blocks_per_seq, scale, stream_->get());
    CUDA_PROFILE_END(stream_->get(), "paged_attention_v1", bytes);
}

void CudaBackend::dispatch_fused_rms_norm_gemv(
    const float* x, const float* W, float* out,
    int64_t hidden_dim, int64_t out_dim, float eps)
{
    size_t bytes = (hidden_dim + out_dim * hidden_dim + out_dim) * sizeof(float);

    CUDA_PROFILE(stream_->get(), "fused_rms_norm_gemv", bytes);
    fused_rms_norm_gemv_cuda(x, W, out, hidden_dim, out_dim, eps, stream_->get());
    CUDA_PROFILE_END(stream_->get(), "fused_rms_norm_gemv", bytes);
}

void CudaBackend::dispatch_fused_add_swiglu(
    const float* x, const float* bias, const float* gate, float* out,
    int64_t hidden_dim)
{
    size_t bytes = (x ? hidden_dim * sizeof(float) : 0) +
                   (bias ? hidden_dim * sizeof(float) : 0) +
                   (gate ? hidden_dim * sizeof(float) : 0) +
                   hidden_dim * sizeof(float);

    CUDA_PROFILE(stream_->get(), "fused_add_swiglu", bytes);
    fused_add_swiglu_cuda(x, bias, gate, out, hidden_dim, stream_->get());
    CUDA_PROFILE_END(stream_->get(), "fused_add_swiglu", bytes);
}

// ============================================================================
// Missing Dispatch Methods — Basic Elementwise & Matrix Operations
// ============================================================================
// Note: CUDA lambda kernels require CUDA 7.0+. For older versions, these would
// need to be regular __global__ functions defined in a separate .cu file.

void CudaBackend::dispatch_add(const float* a, const float* b, float* c, int64_t n) {
    if (n == 0) return;

    const int block_size = 256;
    const int grid_size = (n + block_size - 1) / block_size;

    // Lambda kernel for elementwise add (requires CUDA 7.0+)
    auto add_kernel = [] __global__ (const float* a, const float* b, float* c, int64_t n) {
        int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < n) {
            c[idx] = a[idx] + b[idx];
        }
    };
    add_kernel<<<grid_size, block_size, 0, stream_->get()>>>(a, b, c, n);
}

void CudaBackend::dispatch_mul(const float* a, const float* b, float* c, int64_t n) {
    if (n == 0) return;

    const int block_size = 256;
    const int grid_size = (n + block_size - 1) / block_size;

    // Lambda kernel for elementwise multiply (requires CUDA 7.0+)
    auto mul_kernel = [] __global__ (const float* a, const float* b, float* c, int64_t n) {
        int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < n) {
            c[idx] = a[idx] * b[idx];
        }
    };
    mul_kernel<<<grid_size, block_size, 0, stream_->get()>>>(a, b, c, n);
}

void CudaBackend::dispatch_fill(float value, float* data, int64_t n) {
    if (n == 0) return;

    const int block_size = 256;
    const int grid_size = (n + block_size - 1) / block_size;

    // Lambda kernel for fill (requires CUDA 7.0+)
    auto fill_kernel = [] __global__ (float value, float* data, int64_t n) {
        int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < n) {
            data[idx] = value;
        }
    };
    fill_kernel<<<grid_size, block_size, 0, stream_->get()>>>(value, data, n);
}

void CudaBackend::dispatch_matmul(const float* A, const float* B, float* C,
                                   int64_t M, int64_t K, int64_t N) {
    if (M == 0 || K == 0 || N == 0) return;

    // Simple naive matmul kernel (not optimized, but functional)
    // For production, would use cuBLAS or a tiled kernel
    const int block_size = 16;
    dim3 threads(block_size, block_size);
    dim3 grid((N + block_size - 1) / block_size, (M + block_size - 1) / block_size);

    // Lambda kernel for matmul (requires CUDA 7.0+)
    auto matmul_kernel = [] __global__ (const float* A, const float* B, float* C,
                                         int64_t M, int64_t K, int64_t N) {
        int row = blockIdx.y * blockDim.y + threadIdx.y;
        int col = blockIdx.x * blockDim.x + threadIdx.x;

        if (row >= M || col >= N) return;

        float sum = 0.0f;
        for (int64_t k = 0; k < K; ++k) {
            sum += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    };

    matmul_kernel<<<grid, threads, 0, stream_->get()>>>(A, B, C, M, K, N);
}

void CudaBackend::dispatch_rms_norm(const float* x, float* y, int64_t hidden_dim, float eps) {
    rms_norm_cuda(x, y, hidden_dim, eps, stream_->get());
}

void CudaBackend::dispatch_rms_norm_with_weights(const float* x, const float* weights, float* y,
                                                  int64_t n_tokens, int64_t hidden_dim,
                                                  float eps) {
    rms_norm_with_weights_cuda(x, weights, y, n_tokens, hidden_dim, eps, stream_->get());
}

void CudaBackend::dispatch_swiglu(const float* x, const float* gate, float* y, int64_t hidden_dim) {
    swiglu_cuda(x, gate, y, hidden_dim, stream_->get());
}

void CudaBackend::dispatch_yarn_rope(float*, float*, const int32_t*,
                                     int64_t, int64_t, int64_t, int64_t,
                                     const float*, float) {
    // D4: the CUDA RoPE kernel never matched the reference layout (flat
    // single-head indexing, q rotated against k) and is unverified — the
    // capability is not advertised, so the executor's host RoPE path runs
    // instead. Throw if a caller bypasses the capability check.
    throw std::runtime_error("[CudaBackend] dispatch_yarn_rope not implemented "
                             "(capability not advertised — host RoPE is used)");
}

void CudaBackend::dispatch_gemv_q4_0(const uint8_t* A, const float* scales,
                                      const float* x, float* y,
                                      int64_t n_rows, int64_t n_cols) {
    gemv_q4_0_cuda(A, scales, x, y, n_rows, n_cols, stream_->get());
}

void CudaBackend::dispatch_gemv_q8_0(const int8_t* A, const float* scales,
                                      const float* x, float* y,
                                      int64_t n_rows, int64_t n_cols) {
    gemv_q8_0_cuda(A, scales, x, y, n_rows, n_cols, stream_->get());
}

void CudaBackend::dispatch_gemv_fp8_e5m2(const uint8_t* A, const float* x, float* y,
                                           int64_t n_rows, int64_t n_cols) {
    gemv_fp8_e5m2_cuda(A, x, y, n_rows, n_cols, stream_->get());
}

void CudaBackend::dispatch_gemv(QuantType quant, const uint8_t* A, const float* x,
                                float* y, int64_t n_rows, int64_t n_cols) {
    // Phase 6.20: generic entry point. Per-quantization GPU kernels are added
    // here in Phase 1; real kernels run once capabilities().gemv is advertised.
    (void)quant; (void)A; (void)x; (void)y; (void)n_rows; (void)n_cols;
    throw std::runtime_error("[CudaBackend] dispatch_gemv not yet implemented");
}

void CudaBackend::dispatch_paged_attention_fp8(
    const float* q, const uint8_t* k_cache, const uint8_t* v_cache, float* out,
    const int32_t* block_tables, const int32_t* context_lens,
    int64_t batch_size, int64_t n_heads, int64_t n_kv_heads,
    int64_t head_dim, int64_t block_size, int64_t max_blocks_per_seq,
    float scale) {
    // TODO: Implement FP8 paged attention kernel
    std::cerr << "[CudaBackend] PagedAttention FP8 not yet implemented." << std::endl;
}

void CudaBackend::dispatch_paged_attention_int8(
    const float* q, const int8_t* k_cache, const int8_t* v_cache,
    const float* k_scales, const float* v_scales, float* out,
    const int32_t* block_tables, const int32_t* context_lens,
    int64_t batch_size, int64_t n_heads, int64_t n_kv_heads,
    int64_t head_dim, int64_t block_size, int64_t max_blocks_per_seq,
    float scale) {
    // TODO: Implement INT8 paged attention kernel
    std::cerr << "[CudaBackend] PagedAttention INT8 not yet implemented." << std::endl;
}

#else // !HAVE_CUDA

// ── Stub implementations when CUDA is not compiled in ──────────────────────

CudaBackend::CudaBackend(int) {}
CudaBackend::~CudaBackend() = default;

std::string CudaBackend::backend_id() const { return "cuda:0"; }

bool CudaBackend::is_available() { return false; }


KernelCapability CudaBackend::capabilities() const {
    // Return empty capabilities when CUDA is not available — the
    // BackendFactory will skip this backend and fall back to CPU.
    return KernelCapability{};
}

bool CudaBackend::copy_to_device(void**, const void*, size_t) { return false; }
bool CudaBackend::copy_from_device(void*, const void*, size_t) { return false; }
void CudaBackend::synchronize() {}

void CudaBackend::dispatch_add(const float*, const float*, float*, int64_t) {}
void CudaBackend::dispatch_mul(const float*, const float*, float*, int64_t) {}
void CudaBackend::dispatch_fill(float, float*, int64_t) {}
void CudaBackend::dispatch_matmul(const float*, const float*, float*, int64_t, int64_t, int64_t) {}
void CudaBackend::dispatch_rms_norm(const float*, float*, int64_t, float) {}
void CudaBackend::dispatch_swiglu(const float*, const float*, float*, int64_t) {}
void CudaBackend::dispatch_yarn_rope(float*, float*, const int32_t*, int64_t, int64_t, int64_t, int64_t, const float*, float) {}
void CudaBackend::dispatch_gemv_q4_0(const uint8_t*, const float*, const float*, float*, int64_t, int64_t) {}
void CudaBackend::dispatch_gemv_q8_0(const int8_t*, const float*, const float*, float*, int64_t, int64_t) {}
void CudaBackend::dispatch_gemv_fp8_e5m2(const uint8_t*, const float*, float*, int64_t, int64_t) {}
void CudaBackend::dispatch_gemv(QuantType, const uint8_t*, const float*, float*, int64_t, int64_t) {}
void CudaBackend::dispatch_flash_attention(const float*, const float*, const float*, float*, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, float, bool, const int32_t*) {}
void CudaBackend::dispatch_paged_attention(const float*, const float*, const float*, float*, const int32_t*, const int32_t*, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, float) {}
void CudaBackend::dispatch_paged_attention_fp8(const float*, const uint8_t*, const uint8_t*, float*, const int32_t*, const int32_t*, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, float) {}
void CudaBackend::dispatch_paged_attention_int8(const float*, const int8_t*, const int8_t*, const float*, const float*, float*, const int32_t*, const int32_t*, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, float) {}
void CudaBackend::dispatch_fused_rms_norm_gemv(const float*, const float*, float*, int64_t, int64_t, float) {}
void CudaBackend::dispatch_fused_add_swiglu(const float*, const float*, const float*, float*, int64_t) {}

#endif // HAVE_CUDA

} // namespace tekom
