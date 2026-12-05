// Split from metal_backend.mm (QSA task #9, .plan.md 2026-12-05) — elementwise / matmul / norm / swiglu / rope
// dispatch concern. Mechanical move, no behavior change; kernels are fetched
// by cache key via get_or_create_pipeline (registered in metal_shaders.mm).
#import <Metal/Metal.h>
#include "tekom/backend/metal/metal_backend.h"
#include "tekom/backend/backend.h"
#include "tekom/core/quant_block.h"
#include "tekom/core/quant_tables.h"
#include "metal_internal.h"
#include <iostream>
#include <map>
#include <mutex>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <string>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace tekom {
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

    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline("fused_rms_norm_gemv");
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
    id<MTLBuffer> x_buffer = wrap_buffer(device, x, x_size, allocator_.get(), scope_active_);
    id<MTLBuffer> w_buffer = wrap_buffer(device, W, w_size, allocator_.get(), scope_active_);
    id<MTLBuffer> out_buffer = wrap_buffer(device, out, out_size, allocator_.get(), scope_active_);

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

    // Threadgroup size - total threads, not threadgroups
    MTLSize threadgroup_size = MTLSizeMake(64, 1, 1);
    MTLSize grid_size = MTLSizeMake(out_dim, 1, 1);  // Total threads

    [encoder dispatchThreads:grid_size threadsPerThreadgroup:threadgroup_size];

    [encoder endEncoding];
    [command_buffer commit];
    if (scope_active_) {
        pending_scope_buffers_.push_back((__bridge_retained void*)command_buffer);
    } else {
        [command_buffer waitUntilCompleted];
    }

    // Zero-copy (wrap_buffer): the kernel wrote the caller's buffer directly;
    // only the misaligned copy-fallback needs a memcpy back.
    if (out_buffer.contents != (const void*)out) {
        if (scope_active_) [command_buffer waitUntilCompleted];
        std::memcpy(out, (const float*)out_buffer.contents, out_size);
    }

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

    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline("fused_add_swiglu");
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
    id<MTLBuffer> x_buffer = wrap_buffer(device, x, x_size, allocator_.get(), scope_active_);
    id<MTLBuffer> bias_buffer = bias ? wrap_buffer(device, bias, bias_size, allocator_.get(), scope_active_) : nil;
    id<MTLBuffer> gate_buffer = wrap_buffer(device, gate, gate_size, allocator_.get(), scope_active_);
    id<MTLBuffer> out_buffer = wrap_buffer(device, out, out_size, allocator_.get(), scope_active_);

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
    MTLSize grid_size = MTLSizeMake(hidden_dim, 1, 1);  // Total threads

    [encoder dispatchThreads:grid_size threadsPerThreadgroup:threadgroup_size];

    [encoder endEncoding];
    [command_buffer commit];
    if (scope_active_) {
        pending_scope_buffers_.push_back((__bridge_retained void*)command_buffer);
    } else {
        [command_buffer waitUntilCompleted];
    }

}

// ============================================================================
// Missing Dispatch Methods — Basic Elementwise & Matrix Operations
// ============================================================================

void MetalBackend::dispatch_add(const float* a, const float* b, float* c, int64_t n) {
    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] Add: Backend not initialized." << std::endl;
        return;
    }

    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline("add");
    if (!pipeline) {
        std::cerr << "[MetalBackend] Add: Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] Add: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] Add: Failed to create compute encoder." << std::endl;
        return;
    }

    size_t a_size = n * sizeof(float);
    size_t b_size = n * sizeof(float);
    size_t c_size = n * sizeof(float);

    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> a_buffer = wrap_buffer(device, a, a_size, allocator_.get(), scope_active_);
    id<MTLBuffer> b_buffer = wrap_buffer(device, b, b_size, allocator_.get(), scope_active_);
    id<MTLBuffer> c_buffer = wrap_buffer(device, c, c_size, allocator_.get(), scope_active_);

    [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
    [encoder setBuffer:a_buffer offset:0 atIndex:0];
    [encoder setBuffer:b_buffer offset:0 atIndex:1];
    [encoder setBuffer:c_buffer offset:0 atIndex:2];

    int n_int = (int)n;
    [encoder setBytes:&n_int length:sizeof(int) atIndex:3];

    MTLSize threadgroup_size = MTLSizeMake(64, 1, 1);
    MTLSize grid_size = MTLSizeMake(n, 1, 1);

    [encoder dispatchThreads:grid_size threadsPerThreadgroup:threadgroup_size];

    [encoder endEncoding];
    [command_buffer commit];
    if (scope_active_) {
        pending_scope_buffers_.push_back((__bridge_retained void*)command_buffer);
    } else {
        [command_buffer waitUntilCompleted];
    }

    // Zero-copy (wrap_buffer): only the misaligned copy-fallback needs a memcpy.
    if (c_buffer.contents != (const void*)c) {
        if (scope_active_) [command_buffer waitUntilCompleted];
        memcpy(c, (const float*)c_buffer.contents, c_size);
    }

}

void MetalBackend::dispatch_mul(const float* a, const float* b, float* c, int64_t n) {
    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] Mul: Backend not initialized." << std::endl;
        return;
    }

    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline("mul");
    if (!pipeline) {
        std::cerr << "[MetalBackend] Mul: Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] Mul: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] Mul: Failed to create compute encoder." << std::endl;
        return;
    }

    size_t a_size = n * sizeof(float);
    size_t b_size = n * sizeof(float);
    size_t c_size = n * sizeof(float);

    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> a_buffer = wrap_buffer(device, a, a_size, allocator_.get(), scope_active_);
    id<MTLBuffer> b_buffer = wrap_buffer(device, b, b_size, allocator_.get(), scope_active_);
    id<MTLBuffer> c_buffer = wrap_buffer(device, c, c_size, allocator_.get(), scope_active_);

    [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
    [encoder setBuffer:a_buffer offset:0 atIndex:0];
    [encoder setBuffer:b_buffer offset:0 atIndex:1];
    [encoder setBuffer:c_buffer offset:0 atIndex:2];

    int n_int = (int)n;
    [encoder setBytes:&n_int length:sizeof(int) atIndex:3];

    MTLSize threadgroup_size = MTLSizeMake(64, 1, 1);
    MTLSize grid_size = MTLSizeMake(n, 1, 1);

    [encoder dispatchThreads:grid_size threadsPerThreadgroup:threadgroup_size];

    [encoder endEncoding];
    [command_buffer commit];
    if (scope_active_) {
        pending_scope_buffers_.push_back((__bridge_retained void*)command_buffer);
    } else {
        [command_buffer waitUntilCompleted];
    }

    // Zero-copy (wrap_buffer): only the misaligned copy-fallback needs a memcpy.
    if (c_buffer.contents != (const void*)c) {
        if (scope_active_) [command_buffer waitUntilCompleted];
        memcpy(c, (const float*)c_buffer.contents, c_size);
    }

}

void MetalBackend::dispatch_fill(float value, float* data, int64_t n) {
    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] Fill: Backend not initialized." << std::endl;
        return;
    }

    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline("fill");
    if (!pipeline) {
        std::cerr << "[MetalBackend] Fill: Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] Fill: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] Fill: Failed to create compute encoder." << std::endl;
        return;
    }

    size_t data_size = n * sizeof(float);

    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> data_buffer = wrap_buffer(device, data, data_size, allocator_.get(), scope_active_);

    [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
    [encoder setBuffer:data_buffer offset:0 atIndex:0];

    float value_float = value;
    int n_int = (int)n;
    [encoder setBytes:&value_float length:sizeof(float) atIndex:1];
    [encoder setBytes:&n_int length:sizeof(int) atIndex:2];

    MTLSize threadgroup_size = MTLSizeMake(64, 1, 1);
    MTLSize grid_size = MTLSizeMake(n, 1, 1);

    [encoder dispatchThreads:grid_size threadsPerThreadgroup:threadgroup_size];

    [encoder endEncoding];
    [command_buffer commit];
    if (scope_active_) {
        pending_scope_buffers_.push_back((__bridge_retained void*)command_buffer);
    } else {
        [command_buffer waitUntilCompleted];
    }

    // Zero-copy (wrap_buffer): only the misaligned copy-fallback needs a memcpy.
    if (data_buffer.contents != (const void*)data) {
        if (scope_active_) [command_buffer waitUntilCompleted];
        memcpy(data, (const float*)data_buffer.contents, data_size);
    }

}

void MetalBackend::dispatch_matmul(const float* A, const float* B, float* C,
                                    int64_t M, int64_t K, int64_t N) {
    dispatch_matmul(A, B, C, M, K, N, /*b_is_nk=*/false);
}

void MetalBackend::dispatch_matmul_nk(const float* A, const float* B_nk, float* C,
                                       int64_t M, int64_t K, int64_t N) {
    dispatch_matmul(A, B_nk, C, M, K, N, /*b_is_nk=*/true);
}

void MetalBackend::dispatch_matmul(const float* A, const float* B, float* C,
                                    int64_t M, int64_t K, int64_t N, bool b_is_nk) {
    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] MatMul: Backend not initialized." << std::endl;
        return;
    }

    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    // Q3: N == 1 is the decode GEMV shape — the one-output-element-per-thread
    // matmul kernel degenerates to one thread per row there, so route it to
    // the per-row split-K gemv_fp32 kernel instead. B's column 0 is B[k] in
    // both layouts, so b_is_nk is irrelevant at N == 1.
    id<MTLComputePipelineState> pipeline;
    if (N == 1) {
        pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline("gemv_fp32");
    } else {
        pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline("matmul");
    }
    if (!pipeline) {
        std::cerr << "[MetalBackend] MatMul: Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] MatMul: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] MatMul: Failed to create compute encoder." << std::endl;
        return;
    }

    size_t a_size = M * K * sizeof(float);
    size_t b_size = K * N * sizeof(float);
    size_t c_size = M * N * sizeof(float);

    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> a_buffer = wrap_buffer(device, A, a_size, allocator_.get(), scope_active_);
    id<MTLBuffer> b_buffer = wrap_buffer(device, B, b_size, allocator_.get(), scope_active_);
    id<MTLBuffer> c_buffer = wrap_buffer(device, C, c_size, allocator_.get(), scope_active_);

    [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
    [encoder setBuffer:a_buffer offset:0 atIndex:0];
    [encoder setBuffer:b_buffer offset:0 atIndex:1];
    [encoder setBuffer:c_buffer offset:0 atIndex:2];

    int m_int = (int)M;
    int k_int = (int)K;
    [encoder setBytes:&m_int length:sizeof(int) atIndex:3];
    [encoder setBytes:&k_int length:sizeof(int) atIndex:4];
    if (N > 1) {
        // matmul_kernel takes N and b_is_nk (buffers 5-6); gemv_fp32 does not.
        int n_int = (int)N;
        int nk_int = b_is_nk ? 1 : 0;
        [encoder setBytes:&n_int length:sizeof(int) atIndex:5];
        [encoder setBytes:&nk_int length:sizeof(int) atIndex:6];
    }

    if (N == 1) {
        MTLSize threadgroup_size = MTLSizeMake(32, 1, 1);
        MTLSize threadgroups = MTLSizeMake(static_cast<NSUInteger>(M), 1, 1);
        [encoder dispatchThreadgroups:threadgroups threadsPerThreadgroup:threadgroup_size];
    } else {
        MTLSize threadgroup_size = MTLSizeMake(1, 1, 1);
        MTLSize grid_size = MTLSizeMake(M * N, 1, 1);
        [encoder dispatchThreads:grid_size threadsPerThreadgroup:threadgroup_size];
    }

    [encoder endEncoding];
    [command_buffer commit];
    if (scope_active_) {
        pending_scope_buffers_.push_back((__bridge_retained void*)command_buffer);
    } else {
        [command_buffer waitUntilCompleted];
    }

    // Zero-copy (wrap_buffer): only the misaligned copy-fallback needs a memcpy.
    if (c_buffer.contents != (const void*)C) {
        if (scope_active_) [command_buffer waitUntilCompleted];
        std::memcpy(C, (const float*)c_buffer.contents, c_size);
    }

    // Debug: print first few values

}

void MetalBackend::dispatch_rms_norm(const float* x, float* y, int64_t hidden_dim, float eps) {
    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] RMSNorm: Backend not initialized." << std::endl;
        return;
    }

    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline("rms_norm");
    if (!pipeline) {
        std::cerr << "[MetalBackend] RMSNorm: Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] RMSNorm: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] RMSNorm: Failed to create compute encoder." << std::endl;
        return;
    }

    size_t x_size = hidden_dim * sizeof(float);
    size_t y_size = hidden_dim * sizeof(float);

    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> x_buffer = wrap_buffer(device, x, x_size, allocator_.get(), scope_active_);
    id<MTLBuffer> y_buffer = wrap_buffer(device, y, y_size, allocator_.get(), scope_active_);

    [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
    [encoder setBuffer:x_buffer offset:0 atIndex:0];
    [encoder setBuffer:y_buffer offset:0 atIndex:1];

    int hidden_dim_int = (int)hidden_dim;
    float eps_float = eps;
    [encoder setBytes:&hidden_dim_int length:sizeof(int) atIndex:2];
    [encoder setBytes:&eps_float length:sizeof(float) atIndex:3];

    MTLSize threadgroup_size = MTLSizeMake(64, 1, 1);
    MTLSize grid_size = MTLSizeMake(hidden_dim, 1, 1);  // Total threads

    [encoder dispatchThreads:grid_size threadsPerThreadgroup:threadgroup_size];

    [encoder endEncoding];
    [command_buffer commit];
    if (scope_active_) {
        pending_scope_buffers_.push_back((__bridge_retained void*)command_buffer);
    } else {
        [command_buffer waitUntilCompleted];
    }

    // Zero-copy (wrap_buffer): only the misaligned copy-fallback needs a memcpy.
    if (y_buffer.contents != (const void*)y) {
        if (scope_active_) [command_buffer waitUntilCompleted];
        std::memcpy(y, (const float*)y_buffer.contents, y_size);
    }

}

void MetalBackend::dispatch_matmul_clamped(const float* A, const float* B, float* C,
                                           int64_t M, int64_t K, int64_t N,
                                           float inp_min, float inp_max,
                                           float out_min, float out_max) {
    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] MatMulClamped: Backend not initialized." << std::endl;
        return;
    }

    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline("matmul_clamped");
    if (!pipeline) {
        std::cerr << "[MetalBackend] MatMulClamped: Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] MatMulClamped: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] MatMulClamped: Failed to create compute encoder." << std::endl;
        return;
    }

    size_t a_size = M * K * sizeof(float);
    size_t b_size = K * N * sizeof(float);
    size_t c_size = M * N * sizeof(float);

    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> a_buffer = wrap_buffer(device, A, a_size, allocator_.get(), scope_active_);
    id<MTLBuffer> b_buffer = wrap_buffer(device, B, b_size, allocator_.get(), scope_active_);
    id<MTLBuffer> c_buffer = wrap_buffer(device, C, c_size, allocator_.get(), scope_active_);

    [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
    [encoder setBuffer:a_buffer offset:0 atIndex:0];
    [encoder setBuffer:b_buffer offset:0 atIndex:1];
    [encoder setBuffer:c_buffer offset:0 atIndex:2];

    int m_int = (int)M;
    int k_int = (int)K;
    int n_int = (int)N;
    float inp_min_f = inp_min;
    float inp_max_f = inp_max;
    float out_min_f = out_min;
    float out_max_f = out_max;
    [encoder setBytes:&m_int length:sizeof(int) atIndex:3];
    [encoder setBytes:&k_int length:sizeof(int) atIndex:4];
    [encoder setBytes:&n_int length:sizeof(int) atIndex:5];
    [encoder setBytes:&inp_min_f length:sizeof(float) atIndex:6];
    [encoder setBytes:&inp_max_f length:sizeof(float) atIndex:7];
    [encoder setBytes:&out_min_f length:sizeof(float) atIndex:8];
    [encoder setBytes:&out_max_f length:sizeof(float) atIndex:9];

    MTLSize threadgroup_size = MTLSizeMake(1, 1, 1);
    MTLSize grid_size = MTLSizeMake(M * N, 1, 1);
    [encoder dispatchThreads:grid_size threadsPerThreadgroup:threadgroup_size];

    [encoder endEncoding];
    [command_buffer commit];
    if (scope_active_) {
        pending_scope_buffers_.push_back((__bridge_retained void*)command_buffer);
    } else {
        [command_buffer waitUntilCompleted];
    }

    // Zero-copy (wrap_buffer): only the misaligned copy-fallback needs a memcpy.
    if (c_buffer.contents != (const void*)C) {
        if (scope_active_) [command_buffer waitUntilCompleted];
        std::memcpy(C, (const float*)c_buffer.contents, c_size);
    }
}

void MetalBackend::dispatch_rms_norm_with_weights(const float* x, const float* weights, float* y,
                                                   int64_t n_tokens, int64_t hidden_dim,
                                                   float eps) {
    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] RMSNormWithWeights: Backend not initialized." << std::endl;
        return;
    }

    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline("rms_norm_with_weights");
    if (!pipeline) {
        std::cerr << "[MetalBackend] RMSNormWithWeights: Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] RMSNormWithWeights: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] RMSNormWithWeights: Failed to create compute encoder." << std::endl;
        return;
    }

    size_t x_size = n_tokens * hidden_dim * sizeof(float);
    size_t weights_size = hidden_dim * sizeof(float);
    size_t y_size = n_tokens * hidden_dim * sizeof(float);

    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> x_buffer = wrap_buffer(device, x, x_size, allocator_.get(), scope_active_);
    id<MTLBuffer> weights_buffer = wrap_buffer(device, weights, weights_size, allocator_.get(), scope_active_);
    id<MTLBuffer> y_buffer = wrap_buffer(device, y, y_size, allocator_.get(), scope_active_);

    [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
    [encoder setBuffer:x_buffer offset:0 atIndex:0];
    [encoder setBuffer:weights_buffer offset:0 atIndex:1];
    [encoder setBuffer:y_buffer offset:0 atIndex:2];

    int n_tokens_int = (int)n_tokens;
    int hidden_dim_int = (int)hidden_dim;
    float eps_float = eps;
    [encoder setBytes:&n_tokens_int length:sizeof(int) atIndex:3];
    [encoder setBytes:&hidden_dim_int length:sizeof(int) atIndex:4];
    [encoder setBytes:&eps_float length:sizeof(float) atIndex:5];

    MTLSize threadgroup_size = MTLSizeMake(1, 1, 1);
    MTLSize grid_size = MTLSizeMake(n_tokens, 1, 1);

    [encoder dispatchThreads:grid_size threadsPerThreadgroup:threadgroup_size];

    [encoder endEncoding];
    [command_buffer commit];
    if (scope_active_) {
        pending_scope_buffers_.push_back((__bridge_retained void*)command_buffer);
    } else {
        [command_buffer waitUntilCompleted];
    }

    // Copy output back to original buffer
    // Zero-copy (wrap_buffer): only the misaligned copy-fallback needs a memcpy.
    if (y_buffer.contents != (const void*)y) {
        if (scope_active_) [command_buffer waitUntilCompleted];
        std::memcpy(y, (const float*)y_buffer.contents, y_size);
    }

}

void MetalBackend::dispatch_swiglu(const float* x, const float* gate, float* y, int64_t hidden_dim) {
    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] SwiGLU: Backend not initialized." << std::endl;
        return;
    }

    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline("swiglu");
    if (!pipeline) {
        std::cerr << "[MetalBackend] SwiGLU: Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] SwiGLU: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] SwiGLU: Failed to create compute encoder." << std::endl;
        return;
    }

    size_t x_size = hidden_dim * sizeof(float);
    size_t gate_size = hidden_dim * sizeof(float);
    size_t y_size = hidden_dim * sizeof(float);

    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> x_buffer = wrap_buffer(device, x, x_size, allocator_.get(), scope_active_);
    id<MTLBuffer> gate_buffer = wrap_buffer(device, gate, gate_size, allocator_.get(), scope_active_);
    id<MTLBuffer> y_buffer = wrap_buffer(device, y, y_size, allocator_.get(), scope_active_);

    [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
    [encoder setBuffer:x_buffer offset:0 atIndex:0];
    [encoder setBuffer:gate_buffer offset:0 atIndex:1];
    [encoder setBuffer:y_buffer offset:0 atIndex:2];

    int hidden_dim_int = (int)hidden_dim;
    [encoder setBytes:&hidden_dim_int length:sizeof(int) atIndex:3];

    MTLSize threadgroup_size = MTLSizeMake(64, 1, 1);
    MTLSize grid_size = MTLSizeMake(hidden_dim, 1, 1);  // Total threads

    [encoder dispatchThreads:grid_size threadsPerThreadgroup:threadgroup_size];

    [encoder endEncoding];
    [command_buffer commit];
    if (scope_active_) {
        pending_scope_buffers_.push_back((__bridge_retained void*)command_buffer);
    } else {
        [command_buffer waitUntilCompleted];
    }

    // Copy output back to original buffer
    // Zero-copy (wrap_buffer): only the misaligned copy-fallback needs a memcpy.
    if (y_buffer.contents != (const void*)y) {
        if (scope_active_) [command_buffer waitUntilCompleted];
        std::memcpy(y, (const float*)y_buffer.contents, y_size);
    }

    // Debug: print first few values

}

void MetalBackend::dispatch_swiglu_oai(const float* gate, const float* up, float* y, int64_t hidden_dim) {
    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] SwiGLU_OAI: Backend not initialized." << std::endl;
        return;
    }

    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline("swiglu_oai");
    if (!pipeline) {
        std::cerr << "[MetalBackend] SwiGLU_OAI: Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] SwiGLU_OAI: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] SwiGLU_OAI: Failed to create compute encoder." << std::endl;
        return;
    }

    size_t x_size = hidden_dim * sizeof(float);
    size_t y_size = hidden_dim * sizeof(float);

    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> gate_buffer = wrap_buffer(device, gate, x_size, allocator_.get(), scope_active_);
    id<MTLBuffer> up_buffer = wrap_buffer(device, up, x_size, allocator_.get(), scope_active_);
    id<MTLBuffer> y_buffer = wrap_buffer(device, y, y_size, allocator_.get(), scope_active_);

    [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
    [encoder setBuffer:gate_buffer offset:0 atIndex:0];
    [encoder setBuffer:up_buffer offset:0 atIndex:1];
    [encoder setBuffer:y_buffer offset:0 atIndex:2];

    int hidden_dim_int = (int)hidden_dim;
    [encoder setBytes:&hidden_dim_int length:sizeof(int) atIndex:3];

    MTLSize threadgroup_size = MTLSizeMake(64, 1, 1);
    MTLSize grid_size = MTLSizeMake(hidden_dim, 1, 1);

    [encoder dispatchThreads:grid_size threadsPerThreadgroup:threadgroup_size];

    [encoder endEncoding];
    [command_buffer commit];
    if (scope_active_) {
        pending_scope_buffers_.push_back((__bridge_retained void*)command_buffer);
    } else {
        [command_buffer waitUntilCompleted];
    }

    // Zero-copy (wrap_buffer): only the misaligned copy-fallback needs a memcpy.
    if (y_buffer.contents != (const void*)y) {
        if (scope_active_) [command_buffer waitUntilCompleted];
        std::memcpy(y, (const float*)y_buffer.contents, y_size);
    }
}

void MetalBackend::dispatch_yarn_rope(float* q, float* k, const int32_t* positions,
                                       int64_t n_tokens, int64_t n_heads_q,
                                       int64_t n_heads_k, int64_t head_dim,
                                       const float* freqs, float mscale) {
    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] RoPE: Backend not initialized." << std::endl;
        return;
    }

    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline("yarn_rope");
    if (!pipeline) {
        std::cerr << "[MetalBackend] RoPE: Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] RoPE: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] RoPE: Failed to create compute encoder." << std::endl;
        return;
    }

    const size_t positions_size = static_cast<size_t>(n_tokens) * sizeof(int32_t);
    const size_t freqs_size = static_cast<size_t>(head_dim / 2) * sizeof(float);
    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> positions_buffer = wrap_buffer(device, positions, positions_size, allocator_.get(), scope_active_);
    id<MTLBuffer> freqs_buffer = wrap_buffer(device, freqs, freqs_size, allocator_.get(), scope_active_);

    // One launch per tensor: Q ([n_tokens, n_heads_q, head_dim]) and K
    // ([n_tokens, n_heads_k, head_dim]) have different head counts (GQA).
    struct Launch { float* data; int64_t n_heads; id<MTLBuffer> buffer; size_t size; };
    Launch launches[2] = {Launch{q, n_heads_q, nullptr, 0},
                          Launch{k, n_heads_k, nullptr, 0}};
    for (auto& L : launches) {
        L.size = static_cast<size_t>(n_tokens) * static_cast<size_t>(L.n_heads) *
                 static_cast<size_t>(head_dim) * sizeof(float);
        L.buffer = wrap_buffer(device, L.data, L.size, allocator_.get(), scope_active_);

        [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
        [encoder setBuffer:L.buffer offset:0 atIndex:0];
        [encoder setBuffer:positions_buffer offset:0 atIndex:1];
        [encoder setBuffer:freqs_buffer offset:0 atIndex:2];

        int n_tokens_int = (int)n_tokens;
        int n_heads_int = (int)L.n_heads;
        int head_dim_int = (int)head_dim;
        float mscale_float = mscale;
        [encoder setBytes:&n_tokens_int length:sizeof(int) atIndex:3];
        [encoder setBytes:&n_heads_int length:sizeof(int) atIndex:4];
        [encoder setBytes:&head_dim_int length:sizeof(int) atIndex:5];
        [encoder setBytes:&mscale_float length:sizeof(float) atIndex:6];

        MTLSize threadgroup_size = MTLSizeMake(64, 1, 1);
        MTLSize grid_size = MTLSizeMake(n_tokens * L.n_heads * (head_dim / 2), 1, 1);  // Total threads
        [encoder dispatchThreads:grid_size threadsPerThreadgroup:threadgroup_size];
    }

    [encoder endEncoding];
    [command_buffer commit];
    if (scope_active_) {
        pending_scope_buffers_.push_back((__bridge_retained void*)command_buffer);
    } else {
        [command_buffer waitUntilCompleted];
    }

    // Zero-copy (wrap_buffer): only the misaligned copy-fallback needs a memcpy,
    // and only after the GPU has written through the buffer.
    for (const auto& L : launches)
        if (L.buffer.contents != (const void*)L.data) {
            if (scope_active_) [command_buffer waitUntilCompleted];
            std::memcpy(L.data, (const float*)L.buffer.contents, L.size);
        }
}

} // namespace tekom
