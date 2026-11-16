#include "tekom/core/memory_planner.h"
#include <algorithm>
#include <iostream>
#include <limits>

namespace tekom {

// ============================================================================
// MemoryPlanner Implementation
// ============================================================================

MemoryPlanner::MemoryPlanner(std::shared_ptr<IMemoryAllocator> allocator,
                             DeviceType device)
    : allocator_(std::move(allocator)), device_(device)
{
    // Pre-allocate default scratch buffers based on device capabilities.
    // These sizes are conservative defaults; production would tune per-model.
    const size_t default_scratch = 4 * 1024 * 1024; // 4 MiB

    if (device_ == DeviceType::CUDA || device_ == DeviceType::METAL) {
        // GPU devices get larger scratch buffers for compute-intensive ops
        const size_t gpu_scratch = 16 * 1024 * 1024; // 16 MiB

        auto alloc_scratch = [this](ScratchType type, size_t size) {
            void* ptr = allocator_->allocate(size);
            if (ptr) {
                size_t nbytes = size;
                auto buf = std::make_shared<Buffer>(
                    ptr, nbytes, allocator_->get_device_id(), allocator_,
                    device_, ResidencyState::ON_DEVICE,
                    false, false, true);
                scratch_pool_[type] = ScratchBuffer(std::move(buf), type, nbytes);
                scratch_ptr_to_type_[ptr] = type;
                total_allocated_.fetch_add(nbytes, std::memory_order_relaxed);
                update_peak(total_allocated_.load(std::memory_order_relaxed));
            }
        };

        alloc_scratch(ScratchType::GEMV, gpu_scratch);
        alloc_scratch(ScratchType::FLASH_ATTENTION, gpu_scratch * 4);
        alloc_scratch(ScratchType::ROPE, gpu_scratch);
    } else {
        // CPU gets smaller scratch buffers
        auto alloc_scratch = [this](ScratchType type, size_t size) {
            void* ptr = allocator_->allocate(size);
            if (ptr) {
                size_t nbytes = size;
                auto buf = std::make_shared<Buffer>(
                    ptr, nbytes, allocator_->get_device_id(), allocator_,
                    device_, ResidencyState::HOST_ONLY,
                    false, false, true);
                scratch_pool_[type] = ScratchBuffer(std::move(buf), type, nbytes);
                scratch_ptr_to_type_[ptr] = type;
                total_allocated_.fetch_add(nbytes, std::memory_order_relaxed);
                update_peak(total_allocated_.load(std::memory_order_relaxed));
            }
        };

        alloc_scratch(ScratchType::GEMV, default_scratch);
        alloc_scratch(ScratchType::FLASH_ATTENTION, default_scratch * 4);
        alloc_scratch(ScratchType::ROPE, default_scratch);
    }

    std::cout << "[MemoryPlanner] Initialized for device "
              << device_type_to_string(device_) << std::endl;
}

// ── Scratch Buffer Management ──────────────────────────────────────────────

void* MemoryPlanner::allocate_scratch(ScratchType type, size_t size_bytes) {
    std::lock_guard<std::mutex> lock(mutex_);

    // Reuse the pool buffer only when it is free AND large enough — the
    // constructor's pre-allocation is a size hint, not a guarantee. (The old
    // check ignored size_bytes and would hand back an undersized buffer.)
    auto it = scratch_pool_.find(type);
    if (it != scratch_pool_.end() && !it->second.in_use &&
        it->second.size_bytes >= size_bytes) {
        it->second.in_use = true;
        return it->second.buffer->data;
    }

    // Otherwise allocate the requested size; replacing the pool entry frees
    // the previous (smaller or in-use) buffer via its Buffer deleter.
    void* ptr = allocator_->allocate(size_bytes);
    if (!ptr) return nullptr;

    size_t nbytes = size_bytes;
    auto buf = std::make_shared<Buffer>(
        ptr, nbytes, allocator_->get_device_id(), allocator_,
        device_, ResidencyState::ON_DEVICE,
        false, false, true);

    scratch_pool_[type] = ScratchBuffer(std::move(buf), type, nbytes);
    scratch_ptr_to_type_[ptr] = type;
    total_allocated_.fetch_add(nbytes, std::memory_order_relaxed);
    update_peak(total_allocated_.load(std::memory_order_relaxed));

    return ptr;
}

void* MemoryPlanner::get_scratch(ScratchType type) {
    std::lock_guard<std::mutex> lock(mutex_);

    auto it = scratch_pool_.find(type);
    if (it != scratch_pool_.end()) {
        return it->second.buffer->data;
    }
    return nullptr;
}

void MemoryPlanner::free_scratch(void* ptr) {
    std::lock_guard<std::mutex> lock(mutex_);

    auto it = scratch_ptr_to_type_.find(ptr);
    if (it != scratch_ptr_to_type_.end()) {
        auto pool_it = scratch_pool_.find(it->second);
        if (pool_it != scratch_pool_.end()) {
            pool_it->second.in_use = false;
        }
        scratch_ptr_to_type_.erase(it);
    }
}

size_t MemoryPlanner::scratch_size(ScratchType type) const {
    std::lock_guard<std::mutex> lock(mutex_);

    auto it = scratch_pool_.find(type);
    if (it != scratch_pool_.end()) {
        return it->second.size_bytes;
    }
    return 0;
}

// ── Lifetime-Based Buffer Reuse ────────────────────────────────────────────

void MemoryPlanner::register_lifetime(const TensorLifetime& lifetime) {
    std::lock_guard<std::mutex> lock(mutex_);
    lifetimes_.push_back(lifetime);
}

std::unordered_map<std::string, void*> MemoryPlanner::compute_schedule() {
    std::lock_guard<std::mutex> lock(mutex_);

    if (lifetimes_.empty()) return {};

    // Sort lifetimes by creation step
    std::vector<TensorLifetime> sorted = lifetimes_;
    std::sort(sorted.begin(), sorted.end(),
              [](const TensorLifetime& a, const TensorLifetime& b) {
                  return a.creation_step < b.creation_step;
              });

    std::unordered_map<std::string, void*> schedule;
    std::vector<BufferSlot> active_slots;

    for (auto& lt : sorted) {
        // Find a reusable buffer: one whose lifetime doesn't overlap
        void* reused = nullptr;
        for (auto sit = active_slots.begin(); sit != active_slots.end(); ++sit) {
            if (sit->last_use_step < lt.creation_step && sit->nbytes >= lt.nbytes) {
                reused = sit->ptr;
                // Update the slot
                sit->owner = lt.tensor_name;
                sit->last_use_step = lt.last_use_step;
                break;
            }
        }

        if (reused) {
            schedule[lt.tensor_name] = reused;
        } else {
            // Allocate a new buffer
            void* ptr = allocator_->allocate(lt.nbytes);
            if (ptr) {
                schedule[lt.tensor_name] = ptr;
                BufferSlot slot;
                slot.ptr = ptr;
                slot.owner = lt.tensor_name;
                slot.last_use_step = lt.last_use_step;
                slot.nbytes = lt.nbytes;
                active_slots.push_back(slot);
                total_allocated_.fetch_add(lt.nbytes, std::memory_order_relaxed);
                update_peak(total_allocated_.load(std::memory_order_relaxed));
            }
        }
    }

    return schedule;
}

void* MemoryPlanner::try_reuse_buffer(const std::string& tensor_name, size_t nbytes) {
    std::lock_guard<std::mutex> lock(mutex_);

    // Find a buffer slot that's free and large enough
    for (auto& slot : buffer_slots_) {
        if (slot.nbytes >= nbytes) {
            return slot.ptr;
        }
    }
    return nullptr;
}

// ── Staging Buffer Management ──────────────────────────────────────────────

void* MemoryPlanner::allocate_staging_buffer(size_t size_bytes) {
    std::lock_guard<std::mutex> lock(mutex_);

    // Check if we have a free staging buffer of sufficient size
    for (auto& sb : staging_buffers_) {
        if (sb.second >= size_bytes) {
            return sb.first;
        }
    }

    // Allocate a new pinned staging buffer
    // Note: Pinned memory requires device-specific allocation.
    // For CUDA, this would use cudaMallocHost. For Metal, MTLResourceStorageModeShared.
    // For now, we use the regular allocator as a fallback.
    void* ptr = allocator_->allocate(size_bytes);
    if (!ptr) return nullptr;

    staging_buffers_.push_back({ptr, size_bytes});
    total_allocated_.fetch_add(size_bytes, std::memory_order_relaxed);
    update_peak(total_allocated_.load(std::memory_order_relaxed));

    return ptr;
}

void MemoryPlanner::free_staging_buffer(void* ptr) {
    std::lock_guard<std::mutex> lock(mutex_);

    for (auto it = staging_buffers_.begin(); it != staging_buffers_.end(); ++it) {
        if (it->first == ptr) {
            staging_buffers_.erase(it);
            return;
        }
    }
}

// ── Statistics ─────────────────────────────────────────────────────────────

size_t MemoryPlanner::total_allocated() const {
    return total_allocated_.load(std::memory_order_relaxed);
}

size_t MemoryPlanner::peak_allocated() const {
    return peak_allocated_.load(std::memory_order_relaxed);
}

size_t MemoryPlanner::active_scratch_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    size_t count = 0;
    for (auto& pair : scratch_pool_) {
        if (pair.second.in_use) ++count;
    }
    return count;
}

// ── Helpers ────────────────────────────────────────────────────────────────

void MemoryPlanner::update_peak(size_t current) {
    size_t current_peak = peak_allocated_.load(std::memory_order_relaxed);
    while (current > current_peak) {
        if (peak_allocated_.compare_exchange_weak(current_peak, current,
                                                   std::memory_order_relaxed)) {
            break;
        }
    }
}

} // namespace tekom
