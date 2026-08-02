#import <Metal/Metal.h>

#include "mlx_engine/backend/metal_backend.h"

#include <iostream>
#include <map>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

namespace mlx_engine {

// ============================================================================
// Embedded Shader Source Strings
// ============================================================================
// These are the MSL shader sources compiled at runtime using
// [device newLibraryWithSource:options:error:]

static const char* FLASH_ATTN_V2_SHADER_SOURCE = R"METAL(
#include <metal_stdlib>
using namespace metal;

#define RA 64
#define RB 64
#define D_TILE 64

kernel void flash_attention_v2(
    constant const float* Q [[buffer(0)]],
    constant const float* K [[buffer(1)]],
    constant const float* V [[buffer(2)]],
    device float* Out [[buffer(3)]],
    constant const int& M [[buffer(4)]],
    constant const int& N [[buffer(5)]],
    constant const int& K_dim [[buffer(6)]],
    constant const float& scale [[buffer(7)]],
    constant const bool& is_causal [[buffer(8)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 tpb [[threads_per_threadgroup]]
) {
    int row_idx = gid.y * tpb.y + tid.y;
    int col_idx = gid.x * tpb.x + tid.x;

    if (row_idx >= M || col_idx >= K_dim) return;

    threadgroup float smem_Q[RA][D_TILE];
    threadgroup float smem_K[RB][D_TILE];
    threadgroup float smem_V[RB][D_TILE];

    float m_i = -3.4028235e+38f;
    float l_i = 0.0f;
    float acc = 0.0f;

    for (int k = 0; k < K_dim; k += tpb.x) {
        int k_idx = k + tid.x;
        if (row_idx < M && k_idx < K_dim) {
            smem_Q[tid.y][k_idx] = Q[row_idx * K_dim + k_idx];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int t = 0; t < (N + RB - 1) / RB; ++t) {
        int n_start = t * RB;
        int n_end = min(n_start + RB, N);
        int tile_size = n_end - n_start;

        for (int k = 0; k < K_dim; k += tpb.x) {
            int k_idx = k + tid.x;
            int n_idx = n_start + tid.y;
            if (n_idx < N && k_idx < K_dim) {
                smem_K[tid.y][k_idx] = K[n_idx * K_dim + k_idx];
            }
        }

        for (int k = 0; k < K_dim; k += tpb.x) {
            int k_idx = k + tid.x;
            int n_idx = n_start + tid.y;
            if (n_idx < N && k_idx < K_dim) {
                smem_V[tid.y][k_idx] = V[n_idx * K_dim + k_idx];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int j = 0; j < tile_size; ++j) {
            int n_idx = n_start + j;

            if (is_causal && n_idx > row_idx) {
                continue;
            }

            float score = 0.0f;
            for (int k = 0; k < K_dim; k += tpb.x) {
                int k_idx = k + tid.x;
                if (k_idx < K_dim) {
                    score += smem_Q[tid.y][k_idx] * smem_K[j][k_idx];
                }
            }
            score *= scale;

            float m_ij = -3.4028235e+38f;
            for (int k = 0; k < K_dim; k += tpb.x) {
                int k_idx = k + tid.x;
                if (k_idx < K_dim) {
                    m_ij = max(m_ij, score);
                }
            }
            m_ij = simd_max(m_ij);

            float exp_diff = exp(m_i - m_ij);
            l_i = l_i * exp_diff + exp(score - m_ij);
            acc = acc * exp_diff + exp(score - m_ij) * smem_V[j][tid.x];

            m_i = max(m_i, m_ij);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row_idx < M && col_idx < K_dim) {
        float norm = 1.0f / l_i;
        Out[row_idx * K_dim + col_idx] = acc * norm;
    }
}
)METAL";

static const char* FUSED_RMS_NORM_GEMV_SHADER_SOURCE = R"METAL(
#include <metal_stdlib>
using namespace metal;

kernel void fused_rms_norm_gemv(
    constant const float* x [[buffer(0)]],
    constant const float* W [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant const int& hidden_dim [[buffer(3)]],
    constant const int& out_dim [[buffer(4)]],
    constant const float& eps [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= out_dim) return;

    constant const float* w_row = W + gid * hidden_dim;

    // Compute RMSNorm scaling factor
    float sum_sq = 0.0f;
    for (int d = 0; d < hidden_dim; d++) {
        float val = x[d];
        sum_sq += val * val;
    }

    float rms = rsqrt(sum_sq / float(hidden_dim) + eps);

    // Compute dot product with scaled input
    float dot = 0.0f;
    for (int d = 0; d < hidden_dim; d++) {
        dot += (x[d] * rms) * w_row[d];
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

    int kv_head_idx = head_idx * (n_kv_heads / n_heads);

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

// ============================================================================
// MetalCommandQueue — RAII wrapper around id<MTLCommandQueue>.
// ============================================================================
class MetalCommandQueue {
public:
    explicit MetalCommandQueue(id<MTLDevice> device)
        : device_(device)
    {
        queue_ = [device newCommandQueue];
        if (!queue_) {
            @throw [NSException exceptionWithName:NSInternalInconsistencyException
                                           reason:@"Failed to create MTLCommandQueue"
                                         userInfo:nil];
        }
    }

    ~MetalCommandQueue() = default;

    MetalCommandQueue(const MetalCommandQueue&) = delete;
    MetalCommandQueue& operator=(const MetalCommandQueue&) = delete;

    id<MTLCommandQueue> get() const noexcept { return queue_; }
    id<MTLDevice> device() const noexcept { return device_; }

private:
    id<MTLDevice> device_;
    id<MTLCommandQueue> queue_;
};

// ============================================================================
// MetalMemoryAllocator — IMemoryAllocator backed by MTLBuffer (shared memory).
// ============================================================================
class MetalMemoryAllocator : public IMemoryAllocator {
public:
    explicit MetalMemoryAllocator(id<MTLDevice> device)
        : device_(device)
    {
    }

    ~MetalMemoryAllocator() override = default;

    void* allocate(size_t size_bytes) override {
        if (size_bytes == 0) return nullptr;

        @autoreleasepool {
            id<MTLBuffer> buffer = [device_ newBufferWithLength:size_bytes
                                                        options:MTLResourceStorageModeShared];
            if (!buffer) {
                throw std::bad_alloc();
            }

            void* ptr = [buffer contents];
            buffers_[ptr] = buffer;

            std::cout << "[MetalMemoryAllocator] Allocated " << size_bytes
                      << " bytes → " << ptr
                      << " (device: " << [device_ name].UTF8String << ")"
                      << std::endl;
            return ptr;
        }
    }

    void free(void* ptr) override {
        if (!ptr) return;

        std::lock_guard<std::mutex> lock(mutex_);
        auto it = buffers_.find(ptr);
        if (it != buffers_.end()) {
            buffers_.erase(it);
            std::cout << "[MetalMemoryAllocator] Freed " << ptr
                      << " on device " << [device_ name].UTF8String
                      << std::endl;
        }
    }

    std::string get_device_id() const override {
        return "metal:gpu";
    }

private:
    id<MTLDevice> device_;
    std::mutex mutex_;
    std::map<void*, id<MTLBuffer>> buffers_;
};

// ============================================================================
// MetalBackend
// ============================================================================

MetalBackend::MetalBackend() {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device) {
        std::cerr << "[MetalBackend] No Metal device found. Falling back to CPU."
                  << std::endl;
        return;
    }

    command_queue_ = std::make_unique<MetalCommandQueue>(device);
    allocator_ = std::make_shared<MetalMemoryAllocator>(device);

    std::cout << "[MetalBackend] Metal backend ready (device: "
              << [device name].UTF8String << ")" << std::endl;
}

MetalBackend::~MetalBackend() {
    // Clean up pipeline cache
    std::lock_guard<std::mutex> lock(pipeline_mutex_);
    for (auto& pair : pipeline_cache_) {
        [pair.second release];
    }
    pipeline_cache_.clear();
}

MetalMemoryAllocator& MetalBackend::allocator() {
    return *allocator_;
}

void MetalBackend::initialize_hardware() {
    if (!command_queue_) {
        std::cerr << "[MetalBackend] initialize_hardware: Backend not initialized." << std::endl;
        return;
    }

    id<MTLDevice> device = command_queue_->device();
    NSError* error = nil;

    // Compile FlashAttention V2 shader
    id<MTLLibrary> flash_attn_library = [device newLibraryWithSource:[NSString stringWithUTF8String:FLASH_ATTN_V2_SHADER_SOURCE]
                                                             options:nil
                                                               error:&error];
    if (!flash_attn_library) {
        std::cerr << "[MetalBackend] Failed to compile FlashAttention V2 shader: "
                  << error.localizedDescription.UTF8String << std::endl;
        return;
    }

    id<MTLFunction> flash_attn_function = [flash_attn_library functionWithName:@"flash_attention_v2"];
    if (!flash_attn_function) {
        std::cerr << "[MetalBackend] Failed to get FlashAttention V2 function." << std::endl;
        return;
    }

    NSError* pipeline_error = nil;
    id<MTLComputePipelineState> flash_attn_pipeline = [device newComputePipelineStateWithFunction:flash_attn_function
                                                                                          error:&pipeline_error];
    if (!flash_attn_pipeline) {
        std::cerr << "[MetalBackend] Failed to create FlashAttention V2 pipeline: "
                  << pipeline_error.localizedDescription.UTF8String << std::endl;
        return;
    }

    {
        std::lock_guard<std::mutex> lock(pipeline_mutex_);
        pipeline_cache_["flash_attention_v2"] = (void*)flash_attn_pipeline;
    }
    std::cout << "[MetalBackend] Compiled FlashAttention V2 pipeline." << std::endl;

    // Compile PagedAttention V1 shader
    id<MTLLibrary> paged_attn_library = [device newLibraryWithSource:[NSString stringWithUTF8String:PAGED_ATTN_V1_SHADER_SOURCE]
                                                            options:nil
                                                              error:&error];
    if (!paged_attn_library) {
        std::cerr << "[MetalBackend] Failed to compile PagedAttention V1 shader: "
                  << error.localizedDescription.UTF8String << std::endl;
        return;
    }

    id<MTLFunction> paged_attn_function = [paged_attn_library functionWithName:@"paged_attention_v1"];
    if (!paged_attn_function) {
        std::cerr << "[MetalBackend] Failed to get PagedAttention V1 function." << std::endl;
        return;
    }

    pipeline_error = nil;
    id<MTLComputePipelineState> paged_attn_pipeline = [device newComputePipelineStateWithFunction:paged_attn_function
                                                                                         error:&pipeline_error];
    if (!paged_attn_pipeline) {
        std::cerr << "[MetalBackend] Failed to create PagedAttention V1 pipeline: "
                  << pipeline_error.localizedDescription.UTF8String << std::endl;
        return;
    }

    {
        std::lock_guard<std::mutex> lock(pipeline_mutex_);
        pipeline_cache_["paged_attention_v1"] = (void*)paged_attn_pipeline;
    }
    std::cout << "[MetalBackend] Compiled PagedAttention V1 pipeline." << std::endl;

    // Compile Fused RMSNorm + GEMV shader
    id<MTLLibrary> fused_rms_gemv_library = [device newLibraryWithSource:[NSString stringWithUTF8String:FUSED_RMS_NORM_GEMV_SHADER_SOURCE]
                                                                options:nil
                                                                  error:&error];
    if (fused_rms_gemv_library) {
        id<MTLFunction> fused_rms_gemv_function = [fused_rms_gemv_library functionWithName:@"fused_rms_norm_gemv"];
        if (fused_rms_gemv_function) {
            id<MTLComputePipelineState> fused_rms_gemv_pipeline = [device newComputePipelineStateWithFunction:fused_rms_gemv_function
                                                                                                    error:&pipeline_error];
            if (fused_rms_gemv_pipeline) {
                {
                    std::lock_guard<std::mutex> lock(pipeline_mutex_);
                    pipeline_cache_["fused_rms_norm_gemv"] = (void*)fused_rms_gemv_pipeline;
                }
                std::cout << "[MetalBackend] Compiled Fused RMSNorm+GEMV pipeline." << std::endl;
            }
        }
    }

    // Compile Fused Add + SwiGLU shader
    id<MTLLibrary> fused_swiglu_library = [device newLibraryWithSource:[NSString stringWithUTF8String:FUSED_ADD_SWIGLU_SHADER_SOURCE]
                                                             options:nil
                                                               error:&error];
    if (fused_swiglu_library) {
        id<MTLFunction> fused_swiglu_function = [fused_swiglu_library functionWithName:@"fused_add_swiglu"];
        if (fused_swiglu_function) {
            id<MTLComputePipelineState> fused_swiglu_pipeline = [device newComputePipelineStateWithFunction:fused_swiglu_function
                                                                                                 error:&pipeline_error];
            if (fused_swiglu_pipeline) {
                {
                    std::lock_guard<std::mutex> lock(pipeline_mutex_);
                    pipeline_cache_["fused_add_swiglu"] = (void*)fused_swiglu_pipeline;
                }
                std::cout << "[MetalBackend] Compiled Fused Add+SwiGLU pipeline." << std::endl;
            }
        }
    }
}

void* MetalBackend::get_or_create_pipeline(const std::string& kernel_name) {
    std::lock_guard<std::mutex> lock(pipeline_mutex_);

    auto it = pipeline_cache_.find(kernel_name);
    if (it != pipeline_cache_.end()) {
        return it->second;
    }

    // Pipeline not found — this should not happen if initialize_hardware was called
    std::cerr << "[MetalBackend] Pipeline not found: " << kernel_name << std::endl;
    return nullptr;
}

void MetalBackend::dispatch_flash_attention(
    const float* q, const float* k, const float* v, float* out,
    int64_t batch_size, int64_t n_heads, int64_t n_kv_heads,
    int64_t seq_q, int64_t seq_k, int64_t head_dim,
    float scale, bool is_causal)
{
    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] FlashAttention: Backend not initialized." << std::endl;
        return;
    }

    // Ensure pipelines are compiled
    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    id<MTLComputePipelineState> pipeline = (id<MTLComputePipelineState>)get_or_create_pipeline("flash_attention_v2");
    if (!pipeline) {
        std::cerr << "[MetalBackend] FlashAttention: Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] FlashAttention: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] FlashAttention: Failed to create compute encoder." << std::endl;
        return;
    }

    // Flatten dimensions for kernel
    int64_t M = seq_q;
    int64_t N = seq_k;

    // Create MTLBuffers
    size_t q_size = M * n_heads * head_dim * sizeof(float);
    size_t k_size = N * n_kv_heads * head_dim * sizeof(float);
    size_t v_size = N * n_kv_heads * head_dim * sizeof(float);
    size_t out_size = M * n_heads * head_dim * sizeof(float);

    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> q_buffer = [device newBufferWithBytes:q length:q_size options:MTLResourceStorageModeShared];
    id<MTLBuffer> k_buffer = [device newBufferWithBytes:k length:k_size options:MTLResourceStorageModeShared];
    id<MTLBuffer> v_buffer = [device newBufferWithBytes:v length:v_size options:MTLResourceStorageModeShared];
    id<MTLBuffer> out_buffer = [device newBufferWithBytes:out length:out_size options:MTLResourceStorageModeShared];

    // Set pipeline and encode
    [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
    [encoder setBuffer:q_buffer offset:0 atIndex:0];
    [encoder setBuffer:k_buffer offset:0 atIndex:1];
    [encoder setBuffer:v_buffer offset:0 atIndex:2];
    [encoder setBuffer:out_buffer offset:0 atIndex:3];

    // Set scalar parameters
    int m_int = (int)M;
    int n_int = (int)N;
    int head_dim_int = (int)head_dim;
    float scale_float = scale;
    bool causal_bool = is_causal;

    [encoder setBytes:&m_int length:sizeof(int) atIndex:4];
    [encoder setBytes:&n_int length:sizeof(int) atIndex:5];
    [encoder setBytes:&head_dim_int length:sizeof(int) atIndex:6];
    [encoder setBytes:&scale_float length:sizeof(float) atIndex:7];
    [encoder setBytes:&causal_bool length:sizeof(bool) atIndex:8];

    // Threadgroup size
    MTLSize threadgroup_size = MTLSizeMake(64, 1, 1);
    MTLSize grid_size = MTLSizeMake((N + 63) / 64, (M + 63) / 1, 1);

    [encoder dispatchThreads:grid_size threadsPerThreadgroup:threadgroup_size];

    [encoder endEncoding];
    [command_buffer commit];
    [command_buffer waitUntilCompleted];

    std::cout << "[MetalBackend] FlashAttention dispatched successfully." << std::endl;
}

void MetalBackend::dispatch_paged_attention(
    const float* q, const float* k_cache, const float* v_cache, float* out,
    const int32_t* block_tables, const int32_t* context_lens,
    int64_t batch_size, int64_t n_heads, int64_t n_kv_heads,
    int64_t head_dim, int64_t block_size, int64_t max_blocks_per_seq,
    float scale)
{
    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] PagedAttention: Backend not initialized." << std::endl;
        return;
    }

    // Ensure pipelines are compiled
    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    id<MTLComputePipelineState> pipeline = (id<MTLComputePipelineState>)get_or_create_pipeline("paged_attention_v1");
    if (!pipeline) {
        std::cerr << "[MetalBackend] PagedAttention: Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] PagedAttention: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] PagedAttention: Failed to create compute encoder." << std::endl;
        return;
    }

    // Create MTLBuffers
    size_t q_size = batch_size * n_heads * head_dim * sizeof(float);
    size_t k_cache_size = max_blocks_per_seq * n_kv_heads * head_dim * block_size * sizeof(float);
    size_t v_cache_size = max_blocks_per_seq * n_kv_heads * block_size * head_dim * sizeof(float);
    size_t out_size = batch_size * n_heads * head_dim * sizeof(float);
    size_t block_tables_size = batch_size * max_blocks_per_seq * sizeof(int32_t);
    size_t context_lens_size = batch_size * sizeof(int32_t);

    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> q_buffer = [device newBufferWithBytes:q length:q_size options:MTLResourceStorageModeShared];
    id<MTLBuffer> k_cache_buffer = [device newBufferWithBytes:k_cache length:k_cache_size options:MTLResourceStorageModeShared];
    id<MTLBuffer> v_cache_buffer = [device newBufferWithBytes:v_cache length:v_cache_size options:MTLResourceStorageModeShared];
    id<MTLBuffer> out_buffer = [device newBufferWithBytes:out length:out_size options:MTLResourceStorageModeShared];
    id<MTLBuffer> block_tables_buffer = [device newBufferWithBytes:block_tables length:block_tables_size options:MTLResourceStorageModeShared];
    id<MTLBuffer> context_lens_buffer = [device newBufferWithBytes:context_lens length:context_lens_size options:MTLResourceStorageModeShared];

    // Set pipeline and encode
    [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
    [encoder setBuffer:q_buffer offset:0 atIndex:0];
    [encoder setBuffer:k_cache_buffer offset:0 atIndex:1];
    [encoder setBuffer:v_cache_buffer offset:0 atIndex:2];
    [encoder setBuffer:out_buffer offset:0 atIndex:3];
    [encoder setBuffer:block_tables_buffer offset:0 atIndex:4];
    [encoder setBuffer:context_lens_buffer offset:0 atIndex:5];

    // Set scalar parameters
    int seq_q_int = (int)batch_size;  // Using batch_size as seq_q for simplicity
    int n_heads_int = (int)n_heads;
    int n_kv_heads_int = (int)n_kv_heads;
    int head_dim_int = (int)head_dim;
    int block_size_int = (int)block_size;
    int max_blocks_int = (int)max_blocks_per_seq;
    float scale_float = scale;

    [encoder setBytes:&seq_q_int length:sizeof(int) atIndex:6];
    [encoder setBytes:&n_heads_int length:sizeof(int) atIndex:7];
    [encoder setBytes:&n_kv_heads_int length:sizeof(int) atIndex:8];
    [encoder setBytes:&head_dim_int length:sizeof(int) atIndex:9];
    [encoder setBytes:&block_size_int length:sizeof(int) atIndex:10];
    [encoder setBytes:&max_blocks_int length:sizeof(int) atIndex:11];
    [encoder setBytes:&scale_float length:sizeof(float) atIndex:12];

    // Threadgroup size
    MTLSize threadgroup_size = MTLSizeMake(head_dim < 32 ? head_dim : 32, 1, 1);
    MTLSize grid_size = MTLSizeMake(batch_size, n_heads, 1);

    [encoder dispatchThreads:grid_size threadsPerThreadgroup:threadgroup_size];

    [encoder endEncoding];
    [command_buffer commit];
    [command_buffer waitUntilCompleted];

    std::cout << "[MetalBackend] PagedAttention dispatched successfully." << std::endl;
}

void MetalBackend::dispatch_fused_rms_norm_gemv(
    const float* x, const float* W, float* out,
    int64_t hidden_dim, int64_t out_dim, float eps)
{
    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] FusedRMSNormGEMV: Backend not initialized." << std::endl;
        return;
    }

    // Ensure pipelines are compiled
    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    id<MTLComputePipelineState> pipeline = (id<MTLComputePipelineState>)get_or_create_pipeline("fused_rms_norm_gemv");
    if (!pipeline) {
        std::cerr << "[MetalBackend] FusedRMSNormGEMV: Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] FusedRMSNormGEMV: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] FusedRMSNormGEMV: Failed to create compute encoder." << std::endl;
        return;
    }

    // Create MTLBuffers
    size_t x_size = hidden_dim * sizeof(float);
    size_t w_size = out_dim * hidden_dim * sizeof(float);
    size_t out_size = out_dim * sizeof(float);

    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> x_buffer = [device newBufferWithBytes:x length:x_size options:MTLResourceStorageModeShared];
    id<MTLBuffer> w_buffer = [device newBufferWithBytes:W length:w_size options:MTLResourceStorageModeShared];
    id<MTLBuffer> out_buffer = [device newBufferWithBytes:out length:out_size options:MTLResourceStorageModeShared];

    // Set pipeline and encode
    [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
    [encoder setBuffer:x_buffer offset:0 atIndex:0];
    [encoder setBuffer:w_buffer offset:0 atIndex:1];
    [encoder setBuffer:out_buffer offset:0 atIndex:2];

    // Set scalar parameters
    int hidden_dim_int = (int)hidden_dim;
    int out_dim_int = (int)out_dim;
    float eps_float = eps;

    [encoder setBytes:&hidden_dim_int length:sizeof(int) atIndex:3];
    [encoder setBytes:&out_dim_int length:sizeof(int) atIndex:4];
    [encoder setBytes:&eps_float length:sizeof(float) atIndex:5];

    // Threadgroup size
    MTLSize threadgroup_size = MTLSizeMake(64, 1, 1);
    MTLSize grid_size = MTLSizeMake((out_dim + 63) / 64, 1, 1);

    [encoder dispatchThreads:grid_size threadsPerThreadgroup:threadgroup_size];

    [encoder endEncoding];
    [command_buffer commit];
    [command_buffer waitUntilCompleted];

    std::cout << "[MetalBackend] Fused RMSNorm+GEMV dispatched successfully." << std::endl;
}

void MetalBackend::dispatch_fused_add_swiglu(
    const float* x, const float* bias, const float* gate, float* out,
    int64_t hidden_dim)
{
    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] FusedAddSwiGLU: Backend not initialized." << std::endl;
        return;
    }

    // Ensure pipelines are compiled
    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    id<MTLComputePipelineState> pipeline = (id<MTLComputePipelineState>)get_or_create_pipeline("fused_add_swiglu");
    if (!pipeline) {
        std::cerr << "[MetalBackend] FusedAddSwiGLU: Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] FusedAddSwiGLU: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] FusedAddSwiGLU: Failed to create compute encoder." << std::endl;
        return;
    }

    // Create MTLBuffers
    size_t x_size = hidden_dim * sizeof(float);
    size_t bias_size = hidden_dim * sizeof(float);
    size_t gate_size = hidden_dim * sizeof(float);
    size_t out_size = hidden_dim * sizeof(float);

    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> x_buffer = [device newBufferWithBytes:x length:x_size options:MTLResourceStorageModeShared];
    id<MTLBuffer> bias_buffer = bias ? [device newBufferWithBytes:bias length:bias_size options:MTLResourceStorageModeShared] : nil;
    id<MTLBuffer> gate_buffer = [device newBufferWithBytes:gate length:gate_size options:MTLResourceStorageModeShared];
    id<MTLBuffer> out_buffer = [device newBufferWithBytes:out length:out_size options:MTLResourceStorageModeShared];

    // Set pipeline and encode
    [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
    [encoder setBuffer:x_buffer offset:0 atIndex:0];
    [encoder setBuffer:bias_buffer offset:0 atIndex:1];
    [encoder setBuffer:gate_buffer offset:0 atIndex:2];
    [encoder setBuffer:out_buffer offset:0 atIndex:3];

    // Set scalar parameters
    int hidden_dim_int = (int)hidden_dim;
    [encoder setBytes:&hidden_dim_int length:sizeof(int) atIndex:4];

    // Threadgroup size
    MTLSize threadgroup_size = MTLSizeMake(64, 1, 1);
    MTLSize grid_size = MTLSizeMake((hidden_dim + 63) / 64, 1, 1);

    [encoder dispatchThreads:grid_size threadsPerThreadgroup:threadgroup_size];

    [encoder endEncoding];
    [command_buffer commit];
    [command_buffer waitUntilCompleted];

    std::cout << "[MetalBackend] Fused Add+SwiGLU dispatched successfully." << std::endl;
}

bool MetalBackend::is_available() {
    return MTLCreateSystemDefaultDevice() != nil;
}

} // namespace mlx_engine
