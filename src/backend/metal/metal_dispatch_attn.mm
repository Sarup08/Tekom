// Split from metal_backend.mm (QSA task #9, .plan.md 2026-12-05) — attention (flash + paged + quant-KV)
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
void MetalBackend::dispatch_paged_attention_fp8(
    const float* q, const uint8_t* k_cache, const uint8_t* v_cache, float* out,
    const int32_t* block_tables, const int32_t* context_lens,
    int64_t batch_size, int64_t n_heads, int64_t n_kv_heads,
    int64_t head_dim, int64_t block_size, int64_t max_blocks_per_seq,
    float scale) {
    // TODO: Implement FP8 paged attention kernel
    std::cerr << "[MetalBackend] PagedAttention FP8 not yet implemented." << std::endl;
}

void MetalBackend::dispatch_paged_attention_int8(
    const float* q, const int8_t* k_cache, const int8_t* v_cache,
    const float* k_scales, const float* v_scales, float* out,
    const int32_t* block_tables, const int32_t* context_lens,
    int64_t batch_size, int64_t n_heads, int64_t n_kv_heads,
    int64_t head_dim, int64_t block_size, int64_t max_blocks_per_seq,
    float scale) {
    // TODO: Implement INT8 paged attention kernel
    std::cerr << "[MetalBackend] PagedAttention INT8 not yet implemented." << std::endl;
}

void MetalBackend::dispatch_flash_attention(
    const float* q, const float* k, const float* v, float* out,
    int64_t batch_size, int64_t n_heads, int64_t n_kv_heads,
    int64_t seq_q, int64_t seq_k, int64_t head_dim,
    float scale, bool is_causal,
     const int32_t* positions, int64_t window, const float* sinks, const float* mask)
{
     if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] FlashAttention: Backend not initialized." << std::endl;
        return;
    }

    // Ensure pipelines are compiled
    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    // QSA: the masked variant is a separate kernel — the base source stays
    // byte-identical so its FP codegen (and the quant-kernel bit-exactness
    // pin) is untouched. See FLASH_ATTN_V2_MASKED_SHADER_SOURCE.
    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)
        get_or_create_pipeline(mask ? "flash_attention_v2_masked" : "flash_attention_v2");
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
      id<MTLBuffer> q_buffer = wrap_buffer(device, q, q_size, allocator_.get(), scope_active_);
      id<MTLBuffer> k_buffer = wrap_buffer(device, k, k_size, allocator_.get(), scope_active_);
      id<MTLBuffer> v_buffer = wrap_buffer(device, v, v_size, allocator_.get(), scope_active_);
      id<MTLBuffer> out_buffer = wrap_buffer(device, out, out_size, allocator_.get(), scope_active_);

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
    int batch_int = (int)batch_size;
    int heads_int = (int)n_heads;
    int kv_heads_int = (int)n_kv_heads;
    bool has_positions = (positions != nullptr);

    [encoder setBytes:&m_int length:sizeof(int) atIndex:4];
    [encoder setBytes:&n_int length:sizeof(int) atIndex:5];
    [encoder setBytes:&head_dim_int length:sizeof(int) atIndex:6];
    [encoder setBytes:&scale_float length:sizeof(float) atIndex:7];
    [encoder setBytes:&causal_bool length:sizeof(bool) atIndex:8];
    [encoder setBytes:&heads_int length:sizeof(int) atIndex:9];
    [encoder setBytes:&kv_heads_int length:sizeof(int) atIndex:10];
    [encoder setBytes:&batch_int length:sizeof(int) atIndex:11];
    [encoder setBytes:&has_positions length:sizeof(bool) atIndex:12];

    // Optional per-position causal mask (null -> logical positions j > i)
    id<MTLBuffer> pos_buffer = nullptr;
    if (positions) {
        size_t pos_size = (size_t)N * sizeof(int32_t);
        pos_buffer = wrap_buffer(device, positions, pos_size, allocator_.get(), scope_active_);
        [encoder setBuffer:pos_buffer offset:0 atIndex:13];
    } else {
        [encoder setBuffer:nullptr offset:0 atIndex:13];
    }

    // Sliding window + attention sinks (gpt-oss). window 0 / sinks null -> the
    // standard causal path (unused by every other arch).
    int window_int = (int)window;
    bool sinks_bool = (sinks != nullptr);
    [encoder setBytes:&window_int length:sizeof(int) atIndex:14];
    [encoder setBytes:&sinks_bool length:sizeof(bool) atIndex:15];
    if (sinks) {
        size_t sinks_size = (size_t)n_heads * sizeof(float);
        id<MTLBuffer> sinks_buffer = wrap_buffer(device, sinks, sinks_size, allocator_.get(), scope_active_);
        [encoder setBuffer:sinks_buffer offset:0 atIndex:16];
    } else {
        [encoder setBuffer:nullptr offset:0 atIndex:16];
    }

    // QSA selection mask: [seq_q, seq_k] row-major additive bias (0 keep /
    // -inf drop), shared across the batch. Only the masked kernel variant
    // declares the extra bindings; the base kernel gets none (null -> no mask,
    // every other arch).
    if (mask) {
        bool has_mask = true;
        [encoder setBytes:&has_mask length:sizeof(bool) atIndex:17];
        size_t mask_size = (size_t)M * N * sizeof(float);
        id<MTLBuffer> mask_buffer = wrap_buffer(device, mask, mask_size, allocator_.get(), scope_active_);
        [encoder setBuffer:mask_buffer offset:0 atIndex:18];
    }

    // Threadgroup size; 1D grid with one thread per (batch, head) query row
     MTLSize threadgroup_size = MTLSizeMake(64, 1, 1);
     int64_t total_rows = (int64_t)batch_size * n_heads * M;
     MTLSize grid_size = MTLSizeMake((int)total_rows, 1, 1);

     [encoder dispatchThreads:grid_size threadsPerThreadgroup:threadgroup_size];

    [encoder endEncoding];
    [command_buffer commit];
    if (scope_active_) {
        pending_scope_buffers_.push_back((__bridge_retained void*)command_buffer);
    } else {
        [command_buffer waitUntilCompleted];
    }

    // Zero-copy (wrap_buffer): the kernel wrote the caller's buffer directly;
    // only the misaligned copy-fallback (contents() != out) needs a memcpy.
     if (out_buffer.contents != (const void*)out) {
         if (scope_active_) [command_buffer waitUntilCompleted];
         memcpy(out, (const float*)out_buffer.contents, out_size);
     }
}

// Map a KV cache type to the flash_attention_quant kernel's kv_code;
// throws on types the cache can never hold (the kernel covers the 8
// set_cache_type types only).
static int metal_kv_code(QuantType q) {
    switch (q) {
        case QuantType::FP32:  return 0;
        case QuantType::F16:   return 1;
        case QuantType::BF16:  return 2;
        case QuantType::Q8_0:  return 3;
        case QuantType::Q4_0:  return 4;
        case QuantType::Q5_0:  return 5;
        case QuantType::Q4_1:  return 6;
        case QuantType::Q5_1:  return 7;
        default: break;
    }
    throw std::runtime_error("dispatch_flash_attention_quant: unsupported KV type");
}

void MetalBackend::dispatch_flash_attention_quant(
    const float* q, const uint8_t* k_raw, const uint8_t* v_raw, float* out,
    QuantType kv_quant,
    int64_t batch_size, int64_t n_heads, int64_t n_kv_heads,
    int64_t seq_q, int64_t seq_k, int64_t head_dim,
    float scale, bool is_causal,
    const int32_t* positions)
{
    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] FlashAttentionQuant: Backend not initialized." << std::endl;
        return;
    }

    const int kv_code = metal_kv_code(kv_quant);  // throws if not a KV cache type
    const QuantLayout L = quant_layout(kv_quant);
    if (L.qk != 1 && head_dim % L.qk != 0) {
        throw std::runtime_error("dispatch_flash_attention_quant: head_dim " +
            std::to_string(head_dim) + " not divisible by qk " + std::to_string(L.qk));
    }

    // Ensure pipelines are compiled
    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline("flash_attention_quant");
    if (!pipeline) {
        std::cerr << "[MetalBackend] FlashAttentionQuant: Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] FlashAttentionQuant: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] FlashAttentionQuant: Failed to create compute encoder." << std::endl;
        return;
    }

    int64_t M = seq_q;
    int64_t N = seq_k;
    const int64_t kv_row_bytes = (L.qk == 1) ? head_dim * L.block_bytes
                                             : (head_dim / L.qk) * L.block_bytes;
    const int64_t row_stride = n_kv_heads * kv_row_bytes;

    size_t q_size = static_cast<size_t>(M) * static_cast<size_t>(n_heads) * static_cast<size_t>(head_dim) * sizeof(float);
    size_t k_size = static_cast<size_t>(N) * static_cast<size_t>(row_stride);
    size_t v_size = k_size;
    size_t out_size = q_size;

    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> q_buffer = wrap_buffer(device, q, q_size, allocator_.get(), scope_active_);
    id<MTLBuffer> k_buffer = wrap_buffer(device, k_raw, k_size, allocator_.get(), scope_active_);
    id<MTLBuffer> v_buffer = wrap_buffer(device, v_raw, v_size, allocator_.get(), scope_active_);
    id<MTLBuffer> out_buffer = wrap_buffer(device, out, out_size, allocator_.get(), scope_active_);

    [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
    [encoder setBuffer:q_buffer offset:0 atIndex:0];
    [encoder setBuffer:k_buffer offset:0 atIndex:1];
    [encoder setBuffer:v_buffer offset:0 atIndex:2];
    [encoder setBuffer:out_buffer offset:0 atIndex:3];

    int m_int = (int)M;
    int n_int = (int)N;
    int head_dim_int = (int)head_dim;
    float scale_float = scale;
    bool causal_bool = is_causal;
    int batch_int = (int)batch_size;
    int heads_int = (int)n_heads;
    int kv_heads_int = (int)n_kv_heads;
    bool has_positions = (positions != nullptr);
    int stride_int = (int)row_stride;
    int kv_row_int = (int)kv_row_bytes;
    int qk_int = L.qk;
    int block_bytes_int = L.block_bytes;

    [encoder setBytes:&m_int length:sizeof(int) atIndex:4];
    [encoder setBytes:&n_int length:sizeof(int) atIndex:5];
    [encoder setBytes:&head_dim_int length:sizeof(int) atIndex:6];
    [encoder setBytes:&scale_float length:sizeof(float) atIndex:7];
    [encoder setBytes:&causal_bool length:sizeof(bool) atIndex:8];
    [encoder setBytes:&heads_int length:sizeof(int) atIndex:9];
    [encoder setBytes:&kv_heads_int length:sizeof(int) atIndex:10];
    [encoder setBytes:&batch_int length:sizeof(int) atIndex:11];
    [encoder setBytes:&has_positions length:sizeof(bool) atIndex:12];

    // Optional per-position causal mask (null -> logical positions j > i)
    id<MTLBuffer> pos_buffer = nullptr;
    if (positions) {
        size_t pos_size = static_cast<size_t>(N) * sizeof(int32_t);
        pos_buffer = wrap_buffer(device, positions, pos_size, allocator_.get(), scope_active_);
        [encoder setBuffer:pos_buffer offset:0 atIndex:13];
    } else {
        [encoder setBuffer:nullptr offset:0 atIndex:13];
    }

    [encoder setBytes:&kv_code length:sizeof(int) atIndex:14];
    [encoder setBytes:&stride_int length:sizeof(int) atIndex:15];
    [encoder setBytes:&kv_row_int length:sizeof(int) atIndex:16];
    [encoder setBytes:&qk_int length:sizeof(int) atIndex:17];
    [encoder setBytes:&block_bytes_int length:sizeof(int) atIndex:18];

    // Threadgroup size; 1D grid with one thread per (batch, head) query row
    MTLSize threadgroup_size = MTLSizeMake(64, 1, 1);
    int64_t total_rows = (int64_t)batch_size * n_heads * M;
    MTLSize grid_size = MTLSizeMake((NSUInteger)total_rows, 1, 1);

    [encoder dispatchThreads:grid_size threadsPerThreadgroup:threadgroup_size];

    [encoder endEncoding];
    [command_buffer commit];
    if (scope_active_) {
        pending_scope_buffers_.push_back((__bridge_retained void*)command_buffer);
    } else {
        [command_buffer waitUntilCompleted];
    }

    // Zero-copy (wrap_buffer): the kernel wrote the caller's buffer directly;
    // only the misaligned copy-fallback (contents() != out) needs a memcpy.
    if (out_buffer.contents != (const void*)out) {
        if (scope_active_) [command_buffer waitUntilCompleted];
        memcpy(out, (const float*)out_buffer.contents, out_size);
    }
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

    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline("paged_attention_v1");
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
    id<MTLBuffer> q_buffer = wrap_buffer(device, q, q_size, allocator_.get(), scope_active_);
    id<MTLBuffer> k_cache_buffer = wrap_buffer(device, k_cache, k_cache_size, allocator_.get(), scope_active_);
    id<MTLBuffer> v_cache_buffer = wrap_buffer(device, v_cache, v_cache_size, allocator_.get(), scope_active_);
    id<MTLBuffer> out_buffer = wrap_buffer(device, out, out_size, allocator_.get(), scope_active_);
    id<MTLBuffer> block_tables_buffer = wrap_buffer(device, block_tables, block_tables_size, allocator_.get(), scope_active_);
    id<MTLBuffer> context_lens_buffer = wrap_buffer(device, context_lens, context_lens_size, allocator_.get(), scope_active_);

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
    if (scope_active_) {
        pending_scope_buffers_.push_back((__bridge_retained void*)command_buffer);
    } else {
        [command_buffer waitUntilCompleted];
    }

}

void MetalBackend::dispatch_paged_attention_cache(
    const float* q, const uint8_t* k_pool, const uint8_t* v_pool, float* out,
    const int32_t* block_tables, const int32_t* block_offsets,
    const int32_t* context_lens,
    int64_t n_slots, int64_t n_heads, int64_t n_kv_heads,
    int64_t head_dim, int64_t block_size, int64_t max_tokens,
    int64_t n_layers, int64_t layer, int64_t pool_blocks,
    float scale)
{
    if (!command_queue_ || !allocator_) {
        std::cerr << "[MetalBackend] PagedAttentionCache: Backend not initialized." << std::endl;
        return;
    }

    if (pipeline_cache_.empty()) {
        initialize_hardware();
    }

    id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)get_or_create_pipeline("paged_attention_v2");
    if (!pipeline) {
        std::cerr << "[MetalBackend] PagedAttentionCache: Pipeline creation failed." << std::endl;
        return;
    }

    id<MTLCommandBuffer> command_buffer = [command_queue_->get() commandBuffer];
    if (!command_buffer) {
        std::cerr << "[MetalBackend] PagedAttentionCache: Failed to create command buffer." << std::endl;
        return;
    }

    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    if (!encoder) {
        std::cerr << "[MetalBackend] PagedAttentionCache: Failed to create compute encoder." << std::endl;
        return;
    }

    // FP32 pool: pool_blocks * n_layers * n_kv_heads * head_dim * block_size
    // elements per pool (the view's kv_bytes_per_block() / sizeof(float)).
    const size_t q_size = static_cast<size_t>(n_slots) * static_cast<size_t>(n_heads) *
                          static_cast<size_t>(head_dim) * sizeof(float);
    const size_t pool_size = static_cast<size_t>(pool_blocks) * static_cast<size_t>(n_layers) *
                             static_cast<size_t>(n_kv_heads) * static_cast<size_t>(head_dim) *
                             static_cast<size_t>(block_size) * sizeof(float);
    const size_t table_size = static_cast<size_t>(n_slots) * static_cast<size_t>(max_tokens) *
                              sizeof(int32_t);
    const size_t lens_size = static_cast<size_t>(n_slots) * sizeof(int32_t);

    id<MTLDevice> device = command_queue_->device();
    id<MTLBuffer> q_buffer = wrap_buffer(device, q, q_size, allocator_.get(), scope_active_);
    id<MTLBuffer> k_buffer = wrap_buffer(device, k_pool, pool_size, allocator_.get(), scope_active_);
    id<MTLBuffer> v_buffer = wrap_buffer(device, v_pool, pool_size, allocator_.get(), scope_active_);
    id<MTLBuffer> out_buffer = wrap_buffer(device, out, q_size, allocator_.get(), scope_active_);
    id<MTLBuffer> tables_buffer = wrap_buffer(device, block_tables, table_size, allocator_.get(), scope_active_);
    id<MTLBuffer> offsets_buffer = wrap_buffer(device, block_offsets, table_size, allocator_.get(), scope_active_);
    id<MTLBuffer> lens_buffer = wrap_buffer(device, context_lens, lens_size, allocator_.get(), scope_active_);

    [encoder setComputePipelineState:(id<MTLComputePipelineState>)pipeline];
    [encoder setBuffer:q_buffer offset:0 atIndex:0];
    [encoder setBuffer:k_buffer offset:0 atIndex:1];
    [encoder setBuffer:v_buffer offset:0 atIndex:2];
    [encoder setBuffer:out_buffer offset:0 atIndex:3];
    [encoder setBuffer:tables_buffer offset:0 atIndex:4];
    [encoder setBuffer:offsets_buffer offset:0 atIndex:5];
    [encoder setBuffer:lens_buffer offset:0 atIndex:6];

    const int n_slots_i = (int)n_slots;
    const int n_heads_i = (int)n_heads;
    const int n_kv_heads_i = (int)n_kv_heads;
    const int head_dim_i = (int)head_dim;
    const int block_size_i = (int)block_size;
    const int max_tokens_i = (int)max_tokens;
    const int n_layers_i = (int)n_layers;
    const int layer_i = (int)layer;
    const float scale_f = scale;

    [encoder setBytes:&n_slots_i length:sizeof(int) atIndex:7];
    [encoder setBytes:&n_heads_i length:sizeof(int) atIndex:8];
    [encoder setBytes:&n_kv_heads_i length:sizeof(int) atIndex:9];
    [encoder setBytes:&head_dim_i length:sizeof(int) atIndex:10];
    [encoder setBytes:&block_size_i length:sizeof(int) atIndex:11];
    [encoder setBytes:&max_tokens_i length:sizeof(int) atIndex:12];
    [encoder setBytes:&n_layers_i length:sizeof(int) atIndex:13];
    [encoder setBytes:&layer_i length:sizeof(int) atIndex:14];
    [encoder setBytes:&scale_f length:sizeof(float) atIndex:15];

    // One 32-lane threadgroup per (slot, head) — the lanes cover head_dim,
    // so the threadgroup count IS (n_slots, n_heads). Use
    // dispatchThreadgroups (not dispatchThreads, which takes a thread count
    // that must be a multiple of the threadgroup: with n_slots = 1 nothing
    // would dispatch).
    MTLSize threadgroup_size = MTLSizeMake(32, 1, 1);
    MTLSize threadgroups = MTLSizeMake(n_slots, n_heads, 1);

    [encoder dispatchThreadgroups:threadgroups threadsPerThreadgroup:threadgroup_size];

    [encoder endEncoding];
    [command_buffer commit];
    if (scope_active_) {
        pending_scope_buffers_.push_back((__bridge_retained void*)command_buffer);
    } else {
        [command_buffer waitUntilCompleted];
    }
}

} // namespace tekom
