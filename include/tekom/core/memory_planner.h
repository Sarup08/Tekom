#pragma once
#include <memory>
#include <string>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <deque>
#include <functional>
#include <mutex>
#include <atomic>
#include "tekom/core/memory.h"
#include "tekom/core/types.h"

namespace tekom {

// Forward declarations
class IMemoryAllocator;

/**
 * @brief Scratch buffer type enumeration.
 *
 * Pre-allocated scratch buffers for common compute patterns.
 */
enum class ScratchType : uint8_t {
    GEMV,           // Matrix-Vector multiply workspace
    FLASH_ATTENTION, // FlashAttention intermediate tiles
    ROPE,            // Rotary position embedding workspace
    CUSTOM           // User-defined scratch buffer
};

/**
 * @brief Represents a scratch buffer allocation.
 */
struct ScratchBuffer {
    BufferPtr buffer;
    ScratchType type;
    size_t size_bytes;
    bool in_use;

    ScratchBuffer()
        : buffer(), type(ScratchType::CUSTOM), size_bytes(0), in_use(false) {}

    ScratchBuffer(BufferPtr buf, ScratchType t, size_t size)
        : buffer(std::move(buf)), type(t), size_bytes(size), in_use(false) {}
};

/**
 * @brief Tensor lifetime annotation for planning.
 */
struct TensorLifetime {
    std::string tensor_name;
    size_t creation_step;   // When the tensor is created
    size_t last_use_step;   // Last step where the tensor is needed
    size_t nbytes;          // Size in bytes
    DeviceType device;      // Target device

    TensorLifetime(std::string name, size_t create_step, size_t last_use,
                   size_t bytes, DeviceType dev)
        : tensor_name(std::move(name)), creation_step(create_step),
          last_use_step(last_use), nbytes(bytes), device(dev) {}
};

/**
 * @brief MemoryPlanner — analyzes tensor lifetimes and manages buffer reuse.
 *
 * The planner operates in two modes:
 *
 * 1. **Offline planning**: Given a list of TensorLifetime annotations,
 *    the planner computes an optimal allocation schedule that minimizes
 *    peak memory usage by reusing buffers whose lifetimes don't overlap.
 *
 * 2. **Online scratch management**: Pre-allocates scratch buffers for
 *    common compute patterns (GEMV, FlashAttention, RoPE) and tracks
 *    their availability for reuse.
 *
 * Integration points:
 *   - CUDA allocator: uses pinned host memory for staging buffers
 *   - Metal allocator: uses MTLResourceStorageModeShared for shared memory
 *   - CPU allocator: uses standard malloc (no optimization needed)
 */
class MemoryPlanner {
public:
    /**
     * @brief Construct a MemoryPlanner for a specific device.
     * @param allocator The memory allocator to use for scratch allocations.
     * @param device The target device type.
     */
    explicit MemoryPlanner(std::shared_ptr<IMemoryAllocator> allocator,
                           DeviceType device = DeviceType::CPU);
    ~MemoryPlanner() = default;

    // ── Scratch Buffer Management ──────────────────────────────────────

    /**
     * @brief Pre-allocate a scratch buffer for a specific compute pattern.
     * @param type The type of scratch buffer to allocate.
     * @param size_bytes Size in bytes.
     * @return Pointer to the scratch buffer, or nullptr on failure.
     */
    void* allocate_scratch(ScratchType type, size_t size_bytes);

    /**
     * @brief Get an existing scratch buffer of the given type.
     * @param type The scratch buffer type to retrieve.
     * @return Pointer to the buffer, or nullptr if not allocated.
     */
    void* get_scratch(ScratchType type);

    /**
     * @brief Release a scratch buffer back to the free pool.
     * @param ptr Pointer previously returned by allocate_scratch().
     */
    void free_scratch(void* ptr);

    /**
     * @brief Get the size of a specific scratch buffer.
     */
    size_t scratch_size(ScratchType type) const;

    // ── Lifetime-Based Buffer Reuse ────────────────────────────────────

    /**
     * @brief Register a tensor's lifetime for planning.
     * @param lifetime The tensor lifetime annotation.
     */
    void register_lifetime(const TensorLifetime& lifetime);

    /**
     * @brief Compute an optimal allocation schedule.
     *
     * Returns a map from tensor name to the buffer pointer that should
     * be used. Tensors with non-overlapping lifetimes share the same
     * buffer pointer.
     *
     * @return Map of tensor_name → buffer_ptr
     */
    std::unordered_map<std::string, void*> compute_schedule();

    /**
     * @brief Reuse a buffer for a new tensor whose lifetime doesn't
     *        overlap with the current owner.
     *
     * Note: scans `buffer_slots_`, which no method populates, so this
     * always returns nullptr. Lifetime-based reuse is available through
     * `compute_schedule()` instead. Pinned (as dead) by
     * `runtime_test_memory_planner`.
     * @param tensor_name Name of the new tensor.
     * @param nbytes Size in bytes.
     * @return Pointer to a reusable buffer, or nullptr if none available.
     */
    void* try_reuse_buffer(const std::string& tensor_name, size_t nbytes);

    // ── Staging Buffer Management ──────────────────────────────────────

    /**
     * @brief Allocate a host-pinned staging buffer for async transfers.
     * @param size_bytes Size in bytes.
     * @return Pointer to pinned host memory, or nullptr on failure.
     */
    void* allocate_staging_buffer(size_t size_bytes);

    /**
     * @brief Free a staging buffer.
     */
    void free_staging_buffer(void* ptr);

    // ── Statistics ─────────────────────────────────────────────────────

    /**
     * @brief Get total allocated memory (scratch + staging).
     */
    size_t total_allocated() const;

    /**
     * @brief Get peak memory usage.
     */
    size_t peak_allocated() const;

    /**
     * @brief Get number of active scratch buffers.
     */
    size_t active_scratch_count() const;

private:
    std::shared_ptr<IMemoryAllocator> allocator_;
    DeviceType device_;
    mutable std::mutex mutex_;

    // Scratch buffer pool
    std::unordered_map<ScratchType, ScratchBuffer> scratch_pool_;
    std::unordered_map<void*, ScratchType> scratch_ptr_to_type_;

    // Staging buffer pool
    std::vector<std::pair<void*, size_t>> staging_buffers_;

    // Lifetime annotations
    std::vector<TensorLifetime> lifetimes_;

    // Buffer reuse tracking: maps buffer_ptr → (tensor_name, last_use_step)
    struct BufferSlot {
        void* ptr;
        std::string owner;
        size_t last_use_step;
        size_t nbytes;
    };
    std::vector<BufferSlot> buffer_slots_;

    // Statistics
    std::atomic<size_t> total_allocated_{0};
    std::atomic<size_t> peak_allocated_{0};

    void update_peak(size_t current);
};

} // namespace tekom
