// Split from metal_backend.mm (QSA task #9, .plan.md 2026-12-05) — quantized GEMV + dequant-transpose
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
void MetalBackend::dispatch_gemv_fp8_e5m2(const uint8_t* A, const float* x, float* y,
                                           int64_t n_rows, int64_t n_cols) {
    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] GEMV FP8 E5M2: Backend not initialized." << std::endl;
        return;
    }

    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline("gemv_fp8_e5m2");
    if (!pipeline) {
        std::cerr << "[MetalBackend] GEMV FP8 E5M2: Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] GEMV FP8 E5M2: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] GEMV FP8 E5M2: Failed to create compute encoder." << std::endl;
        return;
    }

    size_t a_size = n_rows * n_cols;
    size_t x_size = n_cols * sizeof(float);
    size_t y_size = n_rows * sizeof(float);

    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> a_buffer = wrap_buffer(device, A, a_size, allocator_.get(), scope_active_);
    id<MTLBuffer> x_buffer = wrap_buffer(device, x, x_size, allocator_.get(), scope_active_);
    id<MTLBuffer> y_buffer = wrap_buffer(device, y, y_size, allocator_.get(), scope_active_);

    [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
    [encoder setBuffer:a_buffer offset:0 atIndex:0];
    [encoder setBuffer:x_buffer offset:0 atIndex:1];
    [encoder setBuffer:y_buffer offset:0 atIndex:2];

    int n_rows_int = (int)n_rows;
    int n_cols_int = (int)n_cols;
    [encoder setBytes:&n_rows_int length:sizeof(int) atIndex:3];
    [encoder setBytes:&n_cols_int length:sizeof(int) atIndex:4];

    MTLSize threadgroup_size = MTLSizeMake(32, 1, 1);
    MTLSize grid_size = MTLSizeMake(static_cast<NSUInteger>(n_rows) * 32, 1, 1);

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

void MetalBackend::dispatch_gemv_q8_0_raw(const uint8_t* A, const float* x, float* y,
                                           int64_t n_rows, int64_t n_cols) {
    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] GEMV Q8_0 raw: Backend not initialized." << std::endl;
        return;
    }

    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline("gemv_q8_0_raw");
    if (!pipeline) {
        std::cerr << "[MetalBackend] GEMV Q8_0 raw: Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] GEMV Q8_0 raw: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] GEMV Q8_0 raw: Failed to create compute encoder." << std::endl;
        return;
    }

    size_t a_size = static_cast<size_t>(n_rows) * static_cast<size_t>((n_cols + 31) / 32) * 34;
    size_t x_size = static_cast<size_t>(n_cols) * sizeof(float);
    size_t y_size = static_cast<size_t>(n_rows) * sizeof(float);

    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> a_buffer = wrap_buffer(device, A, a_size, allocator_.get(), scope_active_);
    id<MTLBuffer> x_buffer = wrap_buffer(device, x, x_size, allocator_.get(), scope_active_);
    id<MTLBuffer> y_buffer = wrap_buffer(device, y, y_size, allocator_.get(), scope_active_);

    [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
    [encoder setBuffer:a_buffer offset:0 atIndex:0];
    [encoder setBuffer:x_buffer offset:0 atIndex:1];
    [encoder setBuffer:y_buffer offset:0 atIndex:2];

    int n_rows_int = (int)n_rows;
    int n_cols_int = (int)n_cols;
    [encoder setBytes:&n_rows_int length:sizeof(int) atIndex:3];
    [encoder setBytes:&n_cols_int length:sizeof(int) atIndex:4];

    MTLSize threadgroup_size = MTLSizeMake(32, 1, 1);
    MTLSize grid_size = MTLSizeMake(static_cast<NSUInteger>(n_rows) * 32, 1, 1);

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

void MetalBackend::dispatch_gemv_q4_0_raw(const uint8_t* A, const float* x, float* y,
                                           int64_t n_rows, int64_t n_cols) {
    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] GEMV Q4_0 raw: Backend not initialized." << std::endl;
        return;
    }

    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline("gemv_q4_0_raw");
    if (!pipeline) {
        std::cerr << "[MetalBackend] GEMV Q4_0 raw: Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] GEMV Q4_0 raw: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] GEMV Q4_0 raw: Failed to create compute encoder." << std::endl;
        return;
    }

    size_t a_size = static_cast<size_t>(n_rows) * static_cast<size_t>((n_cols + 31) / 32) * 18;
    size_t x_size = static_cast<size_t>(n_cols) * sizeof(float);
    size_t y_size = static_cast<size_t>(n_rows) * sizeof(float);

    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> a_buffer = wrap_buffer(device, A, a_size, allocator_.get(), scope_active_);
    id<MTLBuffer> x_buffer = wrap_buffer(device, x, x_size, allocator_.get(), scope_active_);
    id<MTLBuffer> y_buffer = wrap_buffer(device, y, y_size, allocator_.get(), scope_active_);

    [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
    [encoder setBuffer:a_buffer offset:0 atIndex:0];
    [encoder setBuffer:x_buffer offset:0 atIndex:1];
    [encoder setBuffer:y_buffer offset:0 atIndex:2];

    int n_rows_int = (int)n_rows;
    int n_cols_int = (int)n_cols;
    [encoder setBytes:&n_rows_int length:sizeof(int) atIndex:3];
    [encoder setBytes:&n_cols_int length:sizeof(int) atIndex:4];

    MTLSize threadgroup_size = MTLSizeMake(32, 1, 1);
    MTLSize grid_size = MTLSizeMake(static_cast<NSUInteger>(n_rows) * 32, 1, 1);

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

void MetalBackend::dispatch_gemv_q4_k_raw(const uint8_t* A, const float* x, float* y,
                                           int64_t n_rows, int64_t n_cols) {
    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] GEMV Q4_K raw: Backend not initialized." << std::endl;
        return;
    }

    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline("gemv_q4_k");
    if (!pipeline) {
        std::cerr << "[MetalBackend] GEMV Q4_K raw: Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] GEMV Q4_K raw: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] GEMV Q4_K raw: Failed to create compute encoder." << std::endl;
        return;
    }

    size_t a_size = static_cast<size_t>(n_rows) * static_cast<size_t>((n_cols + 255) / 256) * 144;
    size_t x_size = static_cast<size_t>(n_cols) * sizeof(float);
    size_t y_size = static_cast<size_t>(n_rows) * sizeof(float);

    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> a_buffer = wrap_buffer(device, A, a_size, allocator_.get(), scope_active_);
    id<MTLBuffer> x_buffer = wrap_buffer(device, x, x_size, allocator_.get(), scope_active_);
    id<MTLBuffer> y_buffer = wrap_buffer(device, y, y_size, allocator_.get(), scope_active_);

    [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
    [encoder setBuffer:a_buffer offset:0 atIndex:0];
    [encoder setBuffer:x_buffer offset:0 atIndex:1];
    [encoder setBuffer:y_buffer offset:0 atIndex:2];

    int n_rows_int = (int)n_rows;
    int n_cols_int = (int)n_cols;
    [encoder setBytes:&n_rows_int length:sizeof(int) atIndex:3];
    [encoder setBytes:&n_cols_int length:sizeof(int) atIndex:4];

    MTLSize threadgroup_size = MTLSizeMake(32, 1, 1);
    MTLSize grid_size = MTLSizeMake(static_cast<NSUInteger>(n_rows) * 32, 1, 1);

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

void MetalBackend::dispatch_gemv_q5_k_raw(const uint8_t* A, const float* x, float* y,
                                           int64_t n_rows, int64_t n_cols) {
    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] GEMV Q5_K raw: Backend not initialized." << std::endl;
        return;
    }

    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline("gemv_q5_k");
    if (!pipeline) {
        std::cerr << "[MetalBackend] GEMV Q5_K raw: Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] GEMV Q5_K raw: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] GEMV Q5_K raw: Failed to create compute encoder." << std::endl;
        return;
    }

    size_t a_size = static_cast<size_t>(n_rows) * static_cast<size_t>((n_cols + 255) / 256) * 176;
    size_t x_size = static_cast<size_t>(n_cols) * sizeof(float);
    size_t y_size = static_cast<size_t>(n_rows) * sizeof(float);

    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> a_buffer = wrap_buffer(device, A, a_size, allocator_.get(), scope_active_);
    id<MTLBuffer> x_buffer = wrap_buffer(device, x, x_size, allocator_.get(), scope_active_);
    id<MTLBuffer> y_buffer = wrap_buffer(device, y, y_size, allocator_.get(), scope_active_);

    [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
    [encoder setBuffer:a_buffer offset:0 atIndex:0];
    [encoder setBuffer:x_buffer offset:0 atIndex:1];
    [encoder setBuffer:y_buffer offset:0 atIndex:2];

    int n_rows_int = (int)n_rows;
    int n_cols_int = (int)n_cols;
    [encoder setBytes:&n_rows_int length:sizeof(int) atIndex:3];
    [encoder setBytes:&n_cols_int length:sizeof(int) atIndex:4];

    MTLSize threadgroup_size = MTLSizeMake(32, 1, 1);
    MTLSize grid_size = MTLSizeMake(static_cast<NSUInteger>(n_rows) * 32, 1, 1);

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

void MetalBackend::dispatch_gemv_q6_k_raw(const uint8_t* A, const float* x, float* y,
                                           int64_t n_rows, int64_t n_cols) {
    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] GEMV Q6_K raw: Backend not initialized." << std::endl;
        return;
    }

    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline("gemv_q6_k");
    if (!pipeline) {
        std::cerr << "[MetalBackend] GEMV Q6_K raw: Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] GEMV Q6_K raw: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] GEMV Q6_K raw: Failed to create compute encoder." << std::endl;
        return;
    }

    size_t a_size = static_cast<size_t>(n_rows) * static_cast<size_t>((n_cols + 255) / 256) * 210;
    size_t x_size = static_cast<size_t>(n_cols) * sizeof(float);
    size_t y_size = static_cast<size_t>(n_rows) * sizeof(float);

    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> a_buffer = wrap_buffer(device, A, a_size, allocator_.get(), scope_active_);
    id<MTLBuffer> x_buffer = wrap_buffer(device, x, x_size, allocator_.get(), scope_active_);
    id<MTLBuffer> y_buffer = wrap_buffer(device, y, y_size, allocator_.get(), scope_active_);

    [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
    [encoder setBuffer:a_buffer offset:0 atIndex:0];
    [encoder setBuffer:x_buffer offset:0 atIndex:1];
    [encoder setBuffer:y_buffer offset:0 atIndex:2];

    int n_rows_int = (int)n_rows;
    int n_cols_int = (int)n_cols;
    [encoder setBytes:&n_rows_int length:sizeof(int) atIndex:3];
    [encoder setBytes:&n_cols_int length:sizeof(int) atIndex:4];

    MTLSize threadgroup_size = MTLSizeMake(32, 1, 1);
    MTLSize grid_size = MTLSizeMake(static_cast<NSUInteger>(n_rows) * 32, 1, 1);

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

void MetalBackend::dispatch_gemv_q8_k_raw(const uint8_t* A, const float* x, float* y,
                                           int64_t n_rows, int64_t n_cols) {
    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] GEMV Q8_K raw: Backend not initialized." << std::endl;
        return;
    }

    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline("gemv_q8_k");
    if (!pipeline) {
        std::cerr << "[MetalBackend] GEMV Q8_K raw: Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] GEMV Q8_K raw: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] GEMV Q8_K raw: Failed to create compute encoder." << std::endl;
        return;
    }

    size_t a_size = static_cast<size_t>(n_rows) * static_cast<size_t>((n_cols + 255) / 256) * 292;
    size_t x_size = static_cast<size_t>(n_cols) * sizeof(float);
    size_t y_size = static_cast<size_t>(n_rows) * sizeof(float);

    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> a_buffer = wrap_buffer(device, A, a_size, allocator_.get(), scope_active_);
    id<MTLBuffer> x_buffer = wrap_buffer(device, x, x_size, allocator_.get(), scope_active_);
    id<MTLBuffer> y_buffer = wrap_buffer(device, y, y_size, allocator_.get(), scope_active_);

    [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
    [encoder setBuffer:a_buffer offset:0 atIndex:0];
    [encoder setBuffer:x_buffer offset:0 atIndex:1];
    [encoder setBuffer:y_buffer offset:0 atIndex:2];

    int n_rows_int = (int)n_rows;
    int n_cols_int = (int)n_cols;
    [encoder setBytes:&n_rows_int length:sizeof(int) atIndex:3];
    [encoder setBytes:&n_cols_int length:sizeof(int) atIndex:4];

    MTLSize threadgroup_size = MTLSizeMake(32, 1, 1);
    MTLSize grid_size = MTLSizeMake(static_cast<NSUInteger>(n_rows) * 32, 1, 1);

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

void MetalBackend::dispatch_gemv_q2_k_raw(const uint8_t* A, const float* x, float* y,
                                           int64_t n_rows, int64_t n_cols) {
    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] GEMV Q2_K raw: Backend not initialized." << std::endl;
        return;
    }

    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline("gemv_q2_k");
    if (!pipeline) {
        std::cerr << "[MetalBackend] GEMV Q2_K raw: Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] GEMV Q2_K raw: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] GEMV Q2_K raw: Failed to create compute encoder." << std::endl;
        return;
    }

    size_t a_size = static_cast<size_t>(n_rows) * static_cast<size_t>((n_cols + 255) / 256) * 84;
    size_t x_size = static_cast<size_t>(n_cols) * sizeof(float);
    size_t y_size = static_cast<size_t>(n_rows) * sizeof(float);

    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> a_buffer = wrap_buffer(device, A, a_size, allocator_.get(), scope_active_);
    id<MTLBuffer> x_buffer = wrap_buffer(device, x, x_size, allocator_.get(), scope_active_);
    id<MTLBuffer> y_buffer = wrap_buffer(device, y, y_size, allocator_.get(), scope_active_);

    [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
    [encoder setBuffer:a_buffer offset:0 atIndex:0];
    [encoder setBuffer:x_buffer offset:0 atIndex:1];
    [encoder setBuffer:y_buffer offset:0 atIndex:2];

    int n_rows_int = (int)n_rows;
    int n_cols_int = (int)n_cols;
    [encoder setBytes:&n_rows_int length:sizeof(int) atIndex:3];
    [encoder setBytes:&n_cols_int length:sizeof(int) atIndex:4];

    MTLSize threadgroup_size = MTLSizeMake(32, 1, 1);
    MTLSize grid_size = MTLSizeMake(static_cast<NSUInteger>(n_rows) * 32, 1, 1);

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

void MetalBackend::dispatch_gemv_q3_k_raw(const uint8_t* A, const float* x, float* y,
                                           int64_t n_rows, int64_t n_cols) {
    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] GEMV Q3_K raw: Backend not initialized." << std::endl;
        return;
    }

    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline("gemv_q3_k");
    if (!pipeline) {
        std::cerr << "[MetalBackend] GEMV Q3_K raw: Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] GEMV Q3_K raw: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] GEMV Q3_K raw: Failed to create compute encoder." << std::endl;
        return;
    }

    size_t a_size = static_cast<size_t>(n_rows) * static_cast<size_t>((n_cols + 255) / 256) * 110;
    size_t x_size = static_cast<size_t>(n_cols) * sizeof(float);
    size_t y_size = static_cast<size_t>(n_rows) * sizeof(float);

    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> a_buffer = wrap_buffer(device, A, a_size, allocator_.get(), scope_active_);
    id<MTLBuffer> x_buffer = wrap_buffer(device, x, x_size, allocator_.get(), scope_active_);
    id<MTLBuffer> y_buffer = wrap_buffer(device, y, y_size, allocator_.get(), scope_active_);

    [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
    [encoder setBuffer:a_buffer offset:0 atIndex:0];
    [encoder setBuffer:x_buffer offset:0 atIndex:1];
    [encoder setBuffer:y_buffer offset:0 atIndex:2];

    int n_rows_int = (int)n_rows;
    int n_cols_int = (int)n_cols;
    [encoder setBytes:&n_rows_int length:sizeof(int) atIndex:3];
    [encoder setBytes:&n_cols_int length:sizeof(int) atIndex:4];

    MTLSize threadgroup_size = MTLSizeMake(32, 1, 1);
    MTLSize grid_size = MTLSizeMake(static_cast<NSUInteger>(n_rows) * 32, 1, 1);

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

void MetalBackend::dispatch_gemv_q4_1_raw(const uint8_t* A, const float* x, float* y,
                                           int64_t n_rows, int64_t n_cols) {
    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] GEMV Q4_1 raw: Backend not initialized." << std::endl;
        return;
    }

    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline("gemv_q4_1");
    if (!pipeline) {
        std::cerr << "[MetalBackend] GEMV Q4_1 raw: Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] GEMV Q4_1 raw: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] GEMV Q4_1 raw: Failed to create compute encoder." << std::endl;
        return;
    }

    size_t a_size = static_cast<size_t>(n_rows) * static_cast<size_t>((n_cols + 31) / 32) * 20;
    size_t x_size = static_cast<size_t>(n_cols) * sizeof(float);
    size_t y_size = static_cast<size_t>(n_rows) * sizeof(float);

    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> a_buffer = wrap_buffer(device, A, a_size, allocator_.get(), scope_active_);
    id<MTLBuffer> x_buffer = wrap_buffer(device, x, x_size, allocator_.get(), scope_active_);
    id<MTLBuffer> y_buffer = wrap_buffer(device, y, y_size, allocator_.get(), scope_active_);

    [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
    [encoder setBuffer:a_buffer offset:0 atIndex:0];
    [encoder setBuffer:x_buffer offset:0 atIndex:1];
    [encoder setBuffer:y_buffer offset:0 atIndex:2];

    int n_rows_int = (int)n_rows;
    int n_cols_int = (int)n_cols;
    [encoder setBytes:&n_rows_int length:sizeof(int) atIndex:3];
    [encoder setBytes:&n_cols_int length:sizeof(int) atIndex:4];

    MTLSize threadgroup_size = MTLSizeMake(32, 1, 1);
    MTLSize grid_size = MTLSizeMake(static_cast<NSUInteger>(n_rows) * 32, 1, 1);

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

void MetalBackend::dispatch_gemv_q5_0_raw(const uint8_t* A, const float* x, float* y,
                                           int64_t n_rows, int64_t n_cols) {
    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] GEMV Q5_0 raw: Backend not initialized." << std::endl;
        return;
    }

    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline("gemv_q5_0");
    if (!pipeline) {
        std::cerr << "[MetalBackend] GEMV Q5_0 raw: Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] GEMV Q5_0 raw: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] GEMV Q5_0 raw: Failed to create compute encoder." << std::endl;
        return;
    }

    size_t a_size = static_cast<size_t>(n_rows) * static_cast<size_t>((n_cols + 31) / 32) * 22;
    size_t x_size = static_cast<size_t>(n_cols) * sizeof(float);
    size_t y_size = static_cast<size_t>(n_rows) * sizeof(float);

    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> a_buffer = wrap_buffer(device, A, a_size, allocator_.get(), scope_active_);
    id<MTLBuffer> x_buffer = wrap_buffer(device, x, x_size, allocator_.get(), scope_active_);
    id<MTLBuffer> y_buffer = wrap_buffer(device, y, y_size, allocator_.get(), scope_active_);

    [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
    [encoder setBuffer:a_buffer offset:0 atIndex:0];
    [encoder setBuffer:x_buffer offset:0 atIndex:1];
    [encoder setBuffer:y_buffer offset:0 atIndex:2];

    int n_rows_int = (int)n_rows;
    int n_cols_int = (int)n_cols;
    [encoder setBytes:&n_rows_int length:sizeof(int) atIndex:3];
    [encoder setBytes:&n_cols_int length:sizeof(int) atIndex:4];

    MTLSize threadgroup_size = MTLSizeMake(32, 1, 1);
    MTLSize grid_size = MTLSizeMake(static_cast<NSUInteger>(n_rows) * 32, 1, 1);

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

void MetalBackend::dispatch_gemv_q5_1_raw(const uint8_t* A, const float* x, float* y,
                                           int64_t n_rows, int64_t n_cols) {
    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] GEMV Q5_1 raw: Backend not initialized." << std::endl;
        return;
    }

    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline("gemv_q5_1");
    if (!pipeline) {
        std::cerr << "[MetalBackend] GEMV Q5_1 raw: Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] GEMV Q5_1 raw: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] GEMV Q5_1 raw: Failed to create compute encoder." << std::endl;
        return;
    }

    size_t a_size = static_cast<size_t>(n_rows) * static_cast<size_t>((n_cols + 31) / 32) * 24;
    size_t x_size = static_cast<size_t>(n_cols) * sizeof(float);
    size_t y_size = static_cast<size_t>(n_rows) * sizeof(float);

    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> a_buffer = wrap_buffer(device, A, a_size, allocator_.get(), scope_active_);
    id<MTLBuffer> x_buffer = wrap_buffer(device, x, x_size, allocator_.get(), scope_active_);
    id<MTLBuffer> y_buffer = wrap_buffer(device, y, y_size, allocator_.get(), scope_active_);

    [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
    [encoder setBuffer:a_buffer offset:0 atIndex:0];
    [encoder setBuffer:x_buffer offset:0 atIndex:1];
    [encoder setBuffer:y_buffer offset:0 atIndex:2];

    int n_rows_int = (int)n_rows;
    int n_cols_int = (int)n_cols;
    [encoder setBytes:&n_rows_int length:sizeof(int) atIndex:3];
    [encoder setBytes:&n_cols_int length:sizeof(int) atIndex:4];

    MTLSize threadgroup_size = MTLSizeMake(32, 1, 1);
    MTLSize grid_size = MTLSizeMake(static_cast<NSUInteger>(n_rows) * 32, 1, 1);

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

void MetalBackend::dispatch_gemv_q8_1_raw(const uint8_t* A, const float* x, float* y,
                                           int64_t n_rows, int64_t n_cols) {
    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] GEMV Q8_1 raw: Backend not initialized." << std::endl;
        return;
    }

    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline("gemv_q8_1");
    if (!pipeline) {
        std::cerr << "[MetalBackend] GEMV Q8_1 raw: Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] GEMV Q8_1 raw: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] GEMV Q8_1 raw: Failed to create compute encoder." << std::endl;
        return;
    }

    size_t a_size = static_cast<size_t>(n_rows) * static_cast<size_t>((n_cols + 31) / 32) * 36;
    size_t x_size = static_cast<size_t>(n_cols) * sizeof(float);
    size_t y_size = static_cast<size_t>(n_rows) * sizeof(float);

    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> a_buffer = wrap_buffer(device, A, a_size, allocator_.get(), scope_active_);
    id<MTLBuffer> x_buffer = wrap_buffer(device, x, x_size, allocator_.get(), scope_active_);
    id<MTLBuffer> y_buffer = wrap_buffer(device, y, y_size, allocator_.get(), scope_active_);

    [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
    [encoder setBuffer:a_buffer offset:0 atIndex:0];
    [encoder setBuffer:x_buffer offset:0 atIndex:1];
    [encoder setBuffer:y_buffer offset:0 atIndex:2];

    int n_rows_int = (int)n_rows;
    int n_cols_int = (int)n_cols;
    [encoder setBytes:&n_rows_int length:sizeof(int) atIndex:3];
    [encoder setBytes:&n_cols_int length:sizeof(int) atIndex:4];

    MTLSize threadgroup_size = MTLSizeMake(32, 1, 1);
    MTLSize grid_size = MTLSizeMake(static_cast<NSUInteger>(n_rows) * 32, 1, 1);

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

// One shared lookup-tables buffer for all 9 IQ kernels (GEMV and D1
// dequant+transpose): grids concatenated at the IQ_T_* offsets. Built once
// into a MetalBackend member (the dispatch may run asynchronously in scope
// mode, so the tables must outlive the dispatch call).
static std::vector<uint8_t> build_iq_tables() {
    std::vector<uint8_t> tables(IQ_TABLES_TOTAL);
    std::memcpy(tables.data() + IQ_T_KMASK,   kmask_iq2xs,   sizeof(kmask_iq2xs));
    std::memcpy(tables.data() + IQ_T_KSIGNS,  ksigns_iq2xs,  sizeof(ksigns_iq2xs));
    std::memcpy(tables.data() + IQ_T_IQ2XXS,  iq2xxs_grid,   sizeof(iq2xxs_grid));
    std::memcpy(tables.data() + IQ_T_IQ2XS,   iq2xs_grid,    sizeof(iq2xs_grid));
    std::memcpy(tables.data() + IQ_T_IQ2S,    iq2s_grid,     sizeof(iq2s_grid));
    std::memcpy(tables.data() + IQ_T_IQ3XXS,  iq3xxs_grid,   sizeof(iq3xxs_grid));
    std::memcpy(tables.data() + IQ_T_IQ3S,    iq3s_grid,     sizeof(iq3s_grid));
    std::memcpy(tables.data() + IQ_T_IQ4NL,   kvalues_iq4nl, sizeof(kvalues_iq4nl));
    std::memcpy(tables.data() + IQ_T_IQ1S,    iq1s_grid,     sizeof(iq1s_grid));
    return tables;
}

void MetalBackend::dispatch_gemv_iq_raw(const char* pipeline_name, QuantType quant,
                                        const uint8_t* A, const float* x, float* y,
                                        int64_t n_rows, int64_t n_cols) {
    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] GEMV IQ raw: Backend not initialized." << std::endl;
        return;
    }

    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline(pipeline_name);
    if (!pipeline) {
        std::cerr << "[MetalBackend] GEMV IQ raw (" << pipeline_name << "): Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] GEMV IQ raw: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] GEMV IQ raw: Failed to create compute encoder." << std::endl;
        return;
    }

    QuantLayout L = quant_layout(quant);
    size_t a_size = static_cast<size_t>(n_rows) * static_cast<size_t>((n_cols + L.qk - 1) / L.qk) * (size_t)L.block_bytes;
    size_t x_size = static_cast<size_t>(n_cols) * sizeof(float);
    size_t y_size = static_cast<size_t>(n_rows) * sizeof(float);

    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> a_buffer = wrap_buffer(device, A, a_size, allocator_.get(), scope_active_);
    id<MTLBuffer> x_buffer = wrap_buffer(device, x, x_size, allocator_.get(), scope_active_);
    id<MTLBuffer> y_buffer = wrap_buffer(device, y, y_size, allocator_.get(), scope_active_);

    // One shared lookup-tables buffer for all 9 IQ kernels (buffer(3)).
    // Member (lazy-built): the tables must outlive the committed command
    // buffer, which runs asynchronously in scope mode.
    if (iq_tables_.empty()) iq_tables_ = build_iq_tables();
    id<MTLBuffer> grids_buffer = wrap_buffer(device, iq_tables_.data(), iq_tables_.size(), allocator_.get(), scope_active_);

    [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
    [encoder setBuffer:a_buffer offset:0 atIndex:0];
    [encoder setBuffer:x_buffer offset:0 atIndex:1];
    [encoder setBuffer:y_buffer offset:0 atIndex:2];
    [encoder setBuffer:grids_buffer offset:0 atIndex:3];

    int n_rows_int = (int)n_rows;
    int n_cols_int = (int)n_cols;
    [encoder setBytes:&n_rows_int length:sizeof(int) atIndex:4];
    [encoder setBytes:&n_cols_int length:sizeof(int) atIndex:5];

    MTLSize threadgroup_size = MTLSizeMake(32, 1, 1);
    MTLSize grid_size = MTLSizeMake(static_cast<NSUInteger>(n_rows) * 32, 1, 1);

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

void MetalBackend::dispatch_gemv(QuantType quant, const uint8_t* A, const float* x,
                                 float* y, int64_t n_rows, int64_t n_cols) {
    // Phase 1: real dispatcher (mirrors CPU dispatch_gemv, cpu_backend.h).
    // Implemented types run their dedicated Metal kernel on the raw bytes;
    // everything else that can decode uses the CPU dequant + GPU matmul
    // fallback, so no type is unreachable once capabilities().gemv is on.
    switch (quant) {
        case QuantType::FP32:
            // y = W * x with row-major W [n_rows, n_cols], N=1 column of x.
            dispatch_matmul(reinterpret_cast<const float*>(A), x, y,
                            n_rows, n_cols, 1);
            break;

        case QuantType::FP8_E5M2:
            dispatch_gemv_fp8_e5m2(A, x, y, n_rows, n_cols);
            break;

        case QuantType::Q4_0:
            dispatch_gemv_q4_0_raw(A, x, y, n_rows, n_cols);
            break;

        case QuantType::Q8_0:
            dispatch_gemv_q8_0_raw(A, x, y, n_rows, n_cols);
            break;

        case QuantType::Q2_K:
            dispatch_gemv_q2_k_raw(A, x, y, n_rows, n_cols);
            break;

        case QuantType::Q3_K:
            dispatch_gemv_q3_k_raw(A, x, y, n_rows, n_cols);
            break;

        case QuantType::Q4_K:
            dispatch_gemv_q4_k_raw(A, x, y, n_rows, n_cols);
            break;

        case QuantType::Q5_K:
            dispatch_gemv_q5_k_raw(A, x, y, n_rows, n_cols);
            break;

        case QuantType::Q6_K:
            dispatch_gemv_q6_k_raw(A, x, y, n_rows, n_cols);
            break;

        case QuantType::Q8_K:
            dispatch_gemv_q8_k_raw(A, x, y, n_rows, n_cols);
            break;

        case QuantType::Q4_1:
            dispatch_gemv_q4_1_raw(A, x, y, n_rows, n_cols);
            break;

        case QuantType::Q5_0:
            dispatch_gemv_q5_0_raw(A, x, y, n_rows, n_cols);
            break;

        case QuantType::Q5_1:
            dispatch_gemv_q5_1_raw(A, x, y, n_rows, n_cols);
            break;

        case QuantType::Q8_1:
            dispatch_gemv_q8_1_raw(A, x, y, n_rows, n_cols);
            break;

        // Phase 5: all 9 IQ types on raw bytes, sharing one lookup-tables buffer.
        case QuantType::IQ2_XXS:
            dispatch_gemv_iq_raw("gemv_iq2xxs", quant, A, x, y, n_rows, n_cols);
            break;
        case QuantType::IQ2_XS:
            dispatch_gemv_iq_raw("gemv_iq2xs", quant, A, x, y, n_rows, n_cols);
            break;
        case QuantType::IQ2_S:
            dispatch_gemv_iq_raw("gemv_iq2s", quant, A, x, y, n_rows, n_cols);
            break;
        case QuantType::IQ3_XXS:
            dispatch_gemv_iq_raw("gemv_iq3xxs", quant, A, x, y, n_rows, n_cols);
            break;
        case QuantType::IQ3_S:
            dispatch_gemv_iq_raw("gemv_iq3s", quant, A, x, y, n_rows, n_cols);
            break;
        case QuantType::IQ1_S:
            dispatch_gemv_iq_raw("gemv_iq1s", quant, A, x, y, n_rows, n_cols);
            break;
        case QuantType::IQ1_M:
            dispatch_gemv_iq_raw("gemv_iq1m", quant, A, x, y, n_rows, n_cols);
            break;
        case QuantType::IQ4_NL:
            dispatch_gemv_iq_raw("gemv_iq4nl", quant, A, x, y, n_rows, n_cols);
            break;
        case QuantType::IQ4_XS:
            dispatch_gemv_iq_raw("gemv_iq4xs", quant, A, x, y, n_rows, n_cols);
            break;

        default: {
            if (!can_dequant(quant)) {
                throw std::runtime_error(
                    "[MetalBackend] dispatch_gemv: no kernel and no dequant for "
                    "quantization type " + std::to_string(static_cast<int>(quant)));
            }

            {
                std::lock_guard<std::mutex> lock(gemv_fallback_warned_mutex_);
                if (gemv_fallback_warned_.insert(static_cast<int>(quant)).second) {
                    std::cerr << "[MetalBackend] dispatch_gemv: no dedicated Metal kernel for "
                              << "quantization type " << static_cast<int>(quant)
                              << "; using CPU dequant + GPU matmul fallback" << std::endl;
                }
            }

            // D5: weights are static — cache the dequant per (A, quant, shape)
            // instead of re-dequantizing the full matrix on every decode step.
            QuantLayout L = quant_layout(quant);
            float* tmp = nullptr;
            for (auto& entry : gemv_fallback_cache_) {
                if (entry.a == A && entry.quant == quant &&
                    entry.n_rows == n_rows && entry.n_cols == n_cols) {
                    tmp = entry.data.data();
                    break;
                }
            }
            if (!tmp) {
                GemvFallbackEntry entry;
                entry.a = A;
                entry.quant = quant;
                entry.n_rows = n_rows;
                entry.n_cols = n_cols;
                entry.data.resize(static_cast<size_t>(n_rows) * static_cast<size_t>(n_cols));
                for (int64_t r = 0; r < n_rows; ++r) {
                    int64_t blocks = (n_cols + L.qk - 1) / L.qk;
                    const uint8_t* row = A + r * blocks * L.block_bytes;
                    for (int64_t b = 0; b < blocks; ++b) {
                        const uint8_t* blk = row + b * L.block_bytes;
                        for (int64_t i = 0; i < L.qk && b * L.qk + i < n_cols; ++i) {
                            entry.data[static_cast<size_t>(r * n_cols + b * L.qk + i)] =
                                dequant_element(quant, blk, static_cast<int>(i));
                        }
                    }
                }
                gemv_fallback_cache_.push_back(std::move(entry));
                tmp = gemv_fallback_cache_.back().data.data();
            }
            dispatch_matmul(tmp, x, y, n_rows, n_cols, 1);
            break;
        }
    }
}

bool MetalBackend::supports_dequant_transpose(QuantType quant) const {
    // Exactly the types with a raw-A GEMV kernel (the D1 fused dequant+
    // transpose kernels share their dequant bodies). Everything else —
    // including decodable-but-not-yet-ported types — stays on the
    // dispatcher's CPU dequant + host-transpose path.
    switch (quant) {
        case QuantType::Q4_0:
        case QuantType::Q8_0:
        case QuantType::FP8_E5M2:
        case QuantType::Q2_K:
        case QuantType::Q3_K:
        case QuantType::Q4_K:
        case QuantType::Q5_K:
        case QuantType::Q6_K:
        case QuantType::Q8_K:
        case QuantType::Q4_1:
        case QuantType::Q5_0:
        case QuantType::Q5_1:
        case QuantType::Q8_1:
        case QuantType::NVFP4:
        case QuantType::Q2_0:
        case QuantType::IQ2_XXS:
        case QuantType::IQ2_XS:
        case QuantType::IQ2_S:
        case QuantType::IQ3_XXS:
        case QuantType::IQ3_S:
        case QuantType::IQ1_S:
        case QuantType::IQ1_M:
        case QuantType::IQ4_NL:
        case QuantType::IQ4_XS:
            return true;
        default:
            return false;
    }
}

void MetalBackend::dispatch_dequant_transpose(const uint8_t* raw_nk, QuantType quant,
                                              float* out_kn, int64_t K, int64_t N) {
    // Pipeline name per type; nullptr = not covered (callers gate on
    // supports_dequant_transpose, so this is a defensive stop, not a fallback).
    const char* pipeline_name = nullptr;
    bool is_iq = false;
    switch (quant) {
        case QuantType::Q4_0:    pipeline_name = "dequant_q4_0"; break;
        case QuantType::Q8_0:    pipeline_name = "dequant_q8_0"; break;
        case QuantType::FP8_E5M2: pipeline_name = "dequant_fp8_e5m2"; break;
        case QuantType::Q2_K:    pipeline_name = "dequant_q2_k"; break;
        case QuantType::Q3_K:    pipeline_name = "dequant_q3_k"; break;
        case QuantType::Q4_K:    pipeline_name = "dequant_q4_k"; break;
        case QuantType::Q5_K:    pipeline_name = "dequant_q5_k"; break;
        case QuantType::Q6_K:    pipeline_name = "dequant_q6_k"; break;
        case QuantType::Q8_K:    pipeline_name = "dequant_q8_k"; break;
        case QuantType::Q4_1:    pipeline_name = "dequant_q4_1"; break;
        case QuantType::Q5_0:    pipeline_name = "dequant_q5_0"; break;
        case QuantType::Q5_1:    pipeline_name = "dequant_q5_1"; break;
        case QuantType::Q8_1:    pipeline_name = "dequant_q8_1"; break;
        case QuantType::NVFP4:   pipeline_name = "dequant_nvfp4"; break;
        case QuantType::Q2_0:    pipeline_name = "dequant_q2_0"; break;
        case QuantType::IQ2_XXS: pipeline_name = "dequant_iq2xxs"; is_iq = true; break;
        case QuantType::IQ2_XS:  pipeline_name = "dequant_iq2xs";  is_iq = true; break;
        case QuantType::IQ2_S:   pipeline_name = "dequant_iq2s";   is_iq = true; break;
        case QuantType::IQ3_XXS: pipeline_name = "dequant_iq3xxs"; is_iq = true; break;
        case QuantType::IQ3_S:   pipeline_name = "dequant_iq3s";   is_iq = true; break;
        case QuantType::IQ1_S:   pipeline_name = "dequant_iq1s";   is_iq = true; break;
        case QuantType::IQ1_M:   pipeline_name = "dequant_iq1m";   is_iq = true; break;
        case QuantType::IQ4_NL:  pipeline_name = "dequant_iq4nl";  is_iq = true; break;
        case QuantType::IQ4_XS:  pipeline_name = "dequant_iq4xs";  is_iq = true; break;
        default:
            std::cerr << "[MetalBackend] dispatch_dequant_transpose: unsupported quant type "
                      << static_cast<int>(quant) << std::endl;
            return;
    }

    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] dequant+transpose: Backend not initialized." << std::endl;
        return;
    }

    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline(pipeline_name);
    if (!pipeline) {
        std::cerr << "[MetalBackend] dequant+transpose (" << pipeline_name << "): Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] dequant+transpose: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] dequant+transpose: Failed to create compute encoder." << std::endl;
        return;
    }

    QuantLayout L = quant_layout(quant);
    size_t a_size = static_cast<size_t>(N) * static_cast<size_t>((K + L.qk - 1) / L.qk) * (size_t)L.block_bytes;
    size_t out_size = static_cast<size_t>(K) * static_cast<size_t>(N) * sizeof(float);

    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> a_buffer = wrap_buffer(device, raw_nk, a_size, allocator_.get(), scope_active_);
    id<MTLBuffer> out_buffer = wrap_buffer(device, out_kn, out_size, allocator_.get(), scope_active_);

    // IQ family: the shared lookup-tables buffer sits at [[1]], shifting
    // Out/N/K to buffers (2)/(3)/(4). `iq_tables_` is a member that outlives the
    // committed command buffer — in scope mode the kernel runs asynchronously
    // past this function's return, so a function-local `tables` would dangle.
    id<MTLBuffer> tables_buffer = nil;
    if (is_iq) {
        if (iq_tables_.empty()) iq_tables_ = build_iq_tables();
        tables_buffer = wrap_buffer(device, iq_tables_.data(), iq_tables_.size(), allocator_.get(), scope_active_);
    }

    [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
    [encoder setBuffer:a_buffer offset:0 atIndex:0];
    if (is_iq) {
        [encoder setBuffer:tables_buffer offset:0 atIndex:1];
    }
    [encoder setBuffer:out_buffer offset:0 atIndex:(is_iq ? 2 : 1)];

    int n_int = (int)N;
    int k_int = (int)K;
    [encoder setBytes:&n_int length:sizeof(int) atIndex:(is_iq ? 3 : 2)];
    [encoder setBytes:&k_int length:sizeof(int) atIndex:(is_iq ? 4 : 3)];

    MTLSize threadgroup_size = MTLSizeMake(256, 1, 1);
    MTLSize grid_size = MTLSizeMake(static_cast<NSUInteger>(N), 1, 1);

    [encoder dispatchThreads:grid_size threadsPerThreadgroup:threadgroup_size];

    [encoder endEncoding];
    [command_buffer commit];
    if (scope_active_) {
        pending_scope_buffers_.push_back((__bridge_retained void*)command_buffer);
    } else {
        [command_buffer waitUntilCompleted];
    }

    // Zero-copy (wrap_buffer): only the misaligned copy-fallback needs a memcpy.
    if (out_buffer.contents != (const void*)out_kn) {
        if (scope_active_) [command_buffer waitUntilCompleted];
        std::memcpy(out_kn, (const float*)out_buffer.contents, out_size);
    }
}

} // namespace tekom
