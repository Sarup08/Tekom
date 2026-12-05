#import <Metal/Metal.h>

#include "tekom/backend/metal/metal_backend.h"
#include "tekom/backend/backend.h"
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

}

MetalBackend::~MetalBackend() {
    // Clean up pipeline cache
    std::lock_guard<std::mutex> lock(pipeline_mutex_);
    // ARC: each cache entry holds the +1 taken via __bridge_retained in
    // compile_pipeline; transfer ownership to ARC and let it release once
    // (pre-ARC this was an explicit [release], which ARC forbids).
    for (auto& pair : pipeline_cache_) {
        id<MTLComputePipelineState> p =
            (__bridge_transfer id<MTLComputePipelineState>)pair.second;
        (void)p;  // released at end of iteration
    }
    pipeline_cache_.clear();

    // Defensive: a scope left open at destruction would leak its command
    // buffers' retained refs. The executor always closes scopes before the
    // backend goes away, so this only ever waits for an unmatched begin.
    end_gpu_scope();
}

IMemoryAllocator* MetalBackend::allocator() {
    // nullptr when no Metal device was found — callers fall back to a host
    // allocator in that case.
    return allocator_.get();
}

// In-scope noCopy wrap cache, keyed by (host ptr, length), per thread.
// While a gpu scope is open, creating a fresh noCopy mapping of an address
// whose in-scope command buffer is still in flight detaches from the live
// memory on this OS — the driver snapshots the region at wrap time instead
// of mapping it live, and the mapping is only reconciled with the live
// memory again once the in-flight work completes. Two observed failure
// modes: (1) a kernel reading through the fresh mapping sees the pre-write
// bytes (repro: two deferred buffers on one in-order queue, the second
// wrapping the first's output reads the pre-write value ~500/500); (2) a
// kernel writing through it lands in the snapshot, so a later in-scope read
// of the SAME memory through the original (owned) buffer sees a mix of
// stale and fresh bytes until the scope drains — measured as a 64-byte
// (16-float) head of an expert-MoE swiglu output row being replaced by the
// previous expert's value. Reusing the existing MTLBuffer object (owned-base
// fast path) or creating the wrap while the queue is idle (out-of-scope, or
// right after a drain) is always correct — so in-scope callers must not pass
// row sub-ranges of a buffer that in-scope dispatches are still writing,
// and the executor keeps such row loops out of scopes. Inside a scope every
// (ptr, len) is wrapped exactly once and the mapping is reused; begin_gpu_
// scope clears the cache, end_gpu_scope waits for all committed buffers and
// then releases it. GPU submission is single-threaded per process in
// practice; thread_local keeps a hypothetical second backend on another
// thread from sharing the cache.
// ponytail: linear scan over the vector — a scope wraps at most a few dozen
// distinct buffers, so this is a few comparisons per dispatch.
struct ScopeWrap { const void* ptr; size_t len; void* buffer; };
static std::vector<ScopeWrap>& scope_wraps() {
    static thread_local std::vector<ScopeWrap> wraps;
    return wraps;
}

// Wrap a CPU pointer as an MTLBuffer for a dispatch. Fast path: ptr is the
// base of a buffer `allocator` owns (it keeps the objects) — reuse the object,
// zero copy. Slow path: foreign CPU memory (std::vector scratch, test
// buffers) — newBufferWithBytesNoCopy over it (unified memory: the GPU
// reads/writes the caller's bytes directly). A plain copy buffer is the
// fallback when ptr is not 16-byte aligned (the alignment noCopy requires);
// that buffer's contents() differs from ptr, so dispatches memcpy the output
// back only in that case. All dispatches wait until completion before
// returning, so the transient buffers this hands out never outlive their
// caller's memory — except inside a gpu scope (in_scope), where the noCopy
// buffer is additionally cached until end_gpu_scope (see scope_wraps);
// the scope caller contract already requires the memory to outlive the scope.
// The copy fallback is never cached: it snapshots host memory at wrap time,
// which for an in-scope input is only correct after the producing dispatch
// has drained; all in-practice scratch is malloc-aligned, so this path is
// effectively out-of-scope.
// ponytail: exact-base lookup only — a sub-range pointer into an allocator-
// owned buffer would take the noCopy path and alias the parent buffer. No
// dispatch passes sub-ranges today; add offset-aware lookup if one does.
id<MTLBuffer> wrap_buffer(id<MTLDevice> device, const void* ptr, size_t len,
                                 MetalMemoryAllocator* allocator, bool in_scope) {
    if (allocator) {
        id<MTLBuffer> owned = allocator->find_buffer(ptr);
        if (owned) return owned;
    }
    if (ptr && (reinterpret_cast<uintptr_t>(ptr) % 16) == 0) {
        if (in_scope) {
            for (const ScopeWrap& w : scope_wraps()) {
                if (w.ptr == ptr && w.len == len) return (__bridge id<MTLBuffer>)w.buffer;
            }
        }
        // No-op deallocator: the buffer is transient (the dispatch waits for
        // completion before returning, or the gpu scope releases it) and the
        // memory is owned by the caller.
        void (^no_op_deallocator)(void*, NSUInteger) = ^(void* p, NSUInteger l) {
            (void)p; (void)l;
        };
        // Non-const: the GPU may write through the buffer (outputs land in
        // the caller's memory — that is the point of the zero-copy path).
        id<MTLBuffer> buffer = [device newBufferWithBytesNoCopy:const_cast<void*>(ptr)
                                                       length:len
                                                     options:MTLResourceStorageModeShared
                                                   deallocator:no_op_deallocator];
        if (in_scope) scope_wraps().push_back({ptr, len, (__bridge_retained void*)buffer});
        return buffer;
    }
    // Misaligned foreign pointer: a noCopy buffer is not allowed, so copy.
    // Callers detect this via contents() != ptr and memcpy outputs back.
    return [device newBufferWithBytes:ptr length:len options:MTLResourceStorageModeShared];
}

void MetalBackend::initialize_hardware() {
    if (!command_queue_) {
        std::cerr << "[MetalBackend] initialize_hardware: Backend not initialized." << std::endl;
        return;
    }

    // Compile all kernels — the embedded sources and the registry table live
    // in metal_shaders.mm (task #9 split). Each compiles independently: a
    // failure logs the MSL compiler message to stderr and leaves the key out
    // of pipeline_cache_, so the affected dispatch warns per call and the
    // rest of the kernels still work.
    register_all_pipelines(*this);
}

void MetalBackend::compile_pipeline(const char* source, const char* function_name,
                                    const char* cache_key) {
    if (!command_queue_) {
        return;
    }
    id<MTLDevice> device = command_queue_->device();

    NSError* error = nil;
    id<MTLLibrary> library = [device newLibraryWithSource:[NSString stringWithUTF8String:source]
                                                    options:nil
                                                      error:&error];
    if (!library) {
        std::cerr << "[MetalBackend] Failed to compile '" << cache_key << "' shader: "
                  << error.localizedDescription.UTF8String << std::endl;
        return;
    }

    id<MTLFunction> function = [library newFunctionWithName:[NSString stringWithUTF8String:function_name]];
    if (!function) {
        std::cerr << "[MetalBackend] Failed to get '" << function_name
                  << "' function for '" << cache_key << "' shader." << std::endl;
        return;
    }

    NSError* pipeline_error = nil;
    id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:function
                                                                                  error:&pipeline_error];
    if (!pipeline) {
        std::cerr << "[MetalBackend] Failed to create '" << cache_key << "' pipeline: "
                  << pipeline_error.localizedDescription.UTF8String << std::endl;
        return;
    }

    {
        std::lock_guard<std::mutex> lock(pipeline_mutex_);
        // The header keeps the cache as void* (pure C++), so the cache takes
        // an explicit +1 via __bridge_retained; ~MetalBackend releases each
        // entry once. A plain (void*) cast would leave the cache entry
        // dangling once the ARC-owned local `pipeline` is released at return.
        pipeline_cache_[cache_key] = (__bridge_retained void*)pipeline;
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



bool MetalBackend::is_available() {
    return MTLCreateSystemDefaultDevice() != nil;
}

// ============================================================================
// Kernel capabilities — Metal supports all operations with MSL kernel
// implementations. The CPU fallback covers the rest.
// ============================================================================
KernelCapability MetalBackend::capabilities() const {
    KernelCapability caps;
    caps.add = true;
    caps.mul = true;
    caps.fill = true;
    caps.matmul = true;
    caps.rms_norm = true;
    caps.swiglu = true;
    caps.yarn_rope = true;
    caps.gemv_fp8_e5m2 = true;
    // Phase 1: dispatch_gemv is a real type switch (dedicated kernels for
    // Q8_0/Q4_0/FP8_E5M2, dequant+matmul fallback for everything decodable),
    // so the dispatcher can route single-token GEMV here.
    caps.gemv = true;
    // D1: fused dequant+transpose kernels for the 24 fused types (22
    // GEMV-covered + Q2_0 and NVFP4, which have no raw-A GEMV kernel),
    // and the b_is_nk matmul path (native [N,K] weights need no host transpose).
    caps.dequant_weight = true;
    caps.matmul_nk = true;
    caps.flash_attention = true;
    // D3: quantized-KV flash attention (KV stays in cache-type storage).
    caps.flash_attention_quant = true;
    caps.paged_attention = true;
    caps.paged_attention_cache = true;
    // FP8 and INT8 paged attention are stubs — not yet implemented
    caps.paged_attention_fp8 = false;
    caps.paged_attention_int8 = false;
    caps.fused_rms_norm_gemv = true;
    caps.fused_add_swiglu = true;
    return caps;
}

// ============================================================================
// Synchronize the Metal command queue.
//
// Waits for all pending compute commands to complete. This is equivalent
// to [commandBuffer waitUntilCompleted] in Metal, ensuring that any
// kernel dispatches have finished before the caller reads results.
// ============================================================================
void MetalBackend::synchronize() {
    if (command_queue_) {
        // Create a one-shot command buffer and wait for it to complete.
        // This synchronizes the entire command queue without issuing new work.
        id<MTLCommandBuffer> sync_buffer = [command_queue_->get() commandBuffer];
        if (sync_buffer) {
            [sync_buffer commit];
            [sync_buffer waitUntilCompleted];
        }
    }
}

// ============================================================================
// GPU scopes (D6-P5).
//
// Each dispatch already commits its own command buffer; in a scope the
// blocking wait is deferred here. Waiting in submission order on a single
// serialized queue is equivalent to today's per-dispatch waits — it only
// removes the CPU-GPU round trips between dispatches of a GPU island.
// ============================================================================
void MetalBackend::begin_gpu_scope() {
    if (scope_active_ || !command_queue_) return;
    scope_active_ = true;
    scope_wraps().clear();
}

void MetalBackend::end_gpu_scope() {
    if (!scope_active_) return;
    scope_active_ = false;
    for (void* raw : pending_scope_buffers_) {
        id<MTLCommandBuffer> buffer = (__bridge id<MTLCommandBuffer>)raw;
        [buffer waitUntilCompleted];
        CFRelease(raw);
    }
    pending_scope_buffers_.clear();
    // Only safe once every in-scope command buffer has completed: the cached
    // noCopy mappings are the only extra refs keeping those buffers alive.
    for (ScopeWrap& w : scope_wraps()) CFRelease(w.buffer);
    scope_wraps().clear();
}

} // namespace tekom
