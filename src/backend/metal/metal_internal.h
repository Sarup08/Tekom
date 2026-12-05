#pragma once

// Internal header for the Metal backend translation units (metal_backend.mm,
// metal_shaders.mm, metal_dispatch_*.mm) — the file-local queue/allocator
// classes and the shared buffer-wrap helper, split out of metal_backend.mm
// (QSA task #9, .plan.md 2026-12-05). Not part of the public API; only the
// backend's own .mm files include this.

#import <Metal/Metal.h>

#include <cstdlib>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "tekom/core/memory.h"  // IMemoryAllocator
#include "tekom/core/quant_tables.h"  // IQ grid/mask tables (IQ_T_* offsets below)

namespace tekom {

class MetalBackend;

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
        // Optional lifetime cap on allocated bytes (env override, bytes) — the
        // watcher kills the process on system pressure, but this gives the
        // allocator itself a clean failure mode. Never set: unlimited.
        const char* env = std::getenv("TEKOM_METAL_MAX_ALLOC");
        if (env && *env) {
            try {
                max_alloc_bytes_ = std::stoull(env);
            } catch (...) {
                std::cerr << "[MetalMemoryAllocator] ignoring malformed TEKOM_METAL_MAX_ALLOC: "
                          << env << std::endl;
            }
        }
    }

    ~MetalMemoryAllocator() override = default;

    void* allocate(size_t size_bytes) override {
        if (size_bytes == 0) return nullptr;

        @autoreleasepool {
            id<MTLBuffer> buffer = nil;
            void* ptr = nullptr;
            // First choice: a pooled buffer of exactly this size. Reusing the
            // same MTLBuffer keeps the driver's per-buffer graphics backing
            // store to one region instead of minting a fresh unreclaimable one
            // every allocate (the source of the per-token GPU memory growth).
            {
                std::lock_guard<std::mutex> lock(mutex_);
                auto fl = free_list_.find(size_bytes);
                if (fl != free_list_.end() && !fl->second.empty()) {
                    buffer = fl->second.back();
                    fl->second.pop_back();
                    ptr = [buffer contents];
                }
            }
            if (!buffer) {
                if (max_alloc_bytes_ != 0 && live_bytes_ + size_bytes > max_alloc_bytes_) {
                    std::cerr << "[MetalMemoryAllocator] max allocation reached: "
                              << live_bytes_ << " + " << size_bytes
                              << " > " << max_alloc_bytes_ << " bytes" << std::endl;
                    throw std::bad_alloc();
                }
                buffer = [device_ newBufferWithLength:size_bytes
                                             options:MTLResourceStorageModeShared];
                if (!buffer) {
                    throw std::bad_alloc();
                }
                live_bytes_ += size_bytes;
                ptr = [buffer contents];
            }
            // A pooled buffer holds its previous user's bytes, but a fresh
            // newBufferWithLength is zero-filled; zero either way so callers
            // can rely on allocate_scratch returning zeroed memory (the flash
            // kernel +=-accumulates into its output, transformer_executor.cpp).
            memset(ptr, 0, size_bytes);
            // Lock like free() does: buffers_ is shared state and load can
            // run concurrently with teardown.
            {
                std::lock_guard<std::mutex> lock(mutex_);
                buffers_[ptr] = buffer;
            }

            return ptr;
        }
    }

    void free(void* ptr) override {
        if (!ptr) return;

        std::lock_guard<std::mutex> lock(mutex_);
        auto it = buffers_.find(ptr);
        if (it != buffers_.end()) {
            // Pool the buffer (don't release it) so the next same-size
            // allocate reuses the same MTLBuffer and its single driver
            // graphics region. `buffer` holds the strong ref in the pool.
            id<MTLBuffer> buffer = it->second;
            buffers_.erase(it);
            free_list_[[buffer length]].push_back(buffer);
        }
    }

    // The MTLBuffer whose contents are `ptr`, or nil. Lets MetalBackend
    // dispatch straight against allocator-owned memory with no copy.
    id<MTLBuffer> find_buffer(const void* ptr) {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = buffers_.find(const_cast<void*>(ptr));
        return it != buffers_.end() ? it->second : nil;
    }

    std::string get_device_id() const override {
        return "metal:gpu";
    }

private:
    id<MTLDevice> device_;
    std::mutex mutex_;
    std::map<void*, id<MTLBuffer>> buffers_;
    size_t max_alloc_bytes_ = 0;  // 0 = unlimited
    size_t live_bytes_ = 0;       // total bytes ever allocated (pool retained)
    // Free-list pool keyed by byte length: a released buffer is kept here (not
    // released) so the next same-size allocate reuses the same MTLBuffer. Each
    // GPU-touched MTLBuffer otherwise leaves an unreclaimable driver graphics
    // region, so recycling keeps that count bounded by the distinct scratch
    // sizes instead of growing every token.
    std::unordered_map<size_t, std::vector<id<MTLBuffer>>> free_list_;
};

// ============================================================================
// Phase 5: IQ GEMV — raw-A kernels for all 9 IQ types. Each is a 1:1 MSL port
// of the CPU dequant_element case, sharing one concatenated lookup-tables buffer
// (grids, buffer(3)). The offsets below are the single source of truth for both
// the host-side memcpy (byte offsets) and the generated MSL #defines (unit
// offsets); every table size is a multiple of 8, so the u64/u32 grid views stay
// naturally aligned and need no padding.
// ============================================================================
constexpr size_t IQ_T_KMASK   = 0;
constexpr size_t IQ_T_KSIGNS  = IQ_T_KMASK   + sizeof(kmask_iq2xs);    //    8
constexpr size_t IQ_T_IQ2XXS  = IQ_T_KSIGNS  + sizeof(ksigns_iq2xs);   //  136
constexpr size_t IQ_T_IQ2XS   = IQ_T_IQ2XXS  + sizeof(iq2xxs_grid);    // 2184
constexpr size_t IQ_T_IQ2S    = IQ_T_IQ2XS   + sizeof(iq2xs_grid);     // 6280
constexpr size_t IQ_T_IQ3XXS  = IQ_T_IQ2S    + sizeof(iq2s_grid);      // 14472
constexpr size_t IQ_T_IQ3S    = IQ_T_IQ3XXS  + sizeof(iq3xxs_grid);    // 15496
constexpr size_t IQ_T_IQ4NL   = IQ_T_IQ3S    + sizeof(iq3s_grid);      // 17544
constexpr size_t IQ_T_IQ1S    = IQ_T_IQ4NL   + sizeof(kvalues_iq4nl);  // 17560
constexpr size_t IQ_TABLES_TOTAL = IQ_T_IQ1S + sizeof(iq1s_grid);      // 33944

// Wrap a CPU pointer as an MTLBuffer for a dispatch. Defined in
// metal_backend.mm — see the comment above the definition for the
// owned/noCopy/copy-fallback contract.
id<MTLBuffer> wrap_buffer(id<MTLDevice> device, const void* ptr, size_t len,
                         MetalMemoryAllocator* allocator, bool in_scope);

// Compile + register every embedded MSL kernel. Defined in metal_shaders.mm
// (friend of MetalBackend — it compiles through the private compile_pipeline).
void register_all_pipelines(MetalBackend& backend);

} // namespace tekom
