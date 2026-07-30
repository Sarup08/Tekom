#pragma once
#include <memory>
#include <string>
#include "mlx_engine/core/types.h"

namespace mlx_engine {

/**
 * @brief Abstract interface for device-specific memory allocation.
 *
 * Strategy pattern — the engine never calls malloc/cudaMalloc/MTLNewBuffer
 * directly. It delegates to whichever allocator implementation is plugged in.
 *
 * Swap in CpuMemoryAllocator, CudaMemoryAllocator, MetalMemoryAllocator,
 * etc. without touching any other part of the engine.
 */
class IMemoryAllocator {
public:
    virtual ~IMemoryAllocator() = default;

    /**
     * @brief Allocates raw bytes on the target device.
     * @param size_bytes Number of bytes to allocate.
     * @return Pointer to allocated memory (device or host).
     */
    virtual void* allocate(size_t size_bytes) = 0;

    /**
     * @brief Frees previously allocated memory.
     * @param ptr Pointer returned by allocate().
     */
    virtual void free(void* ptr) = 0;

    /**
     * @brief Unique device identifier (e.g., "cpu:0", "cuda:0", "metal:main").
     */
    virtual std::string get_device_id() const = 0;
};

/**
 * @brief Smart handle for device memory.
 *
 * Wraps raw memory with metadata and a reference to the allocator that owns it.
 * The destructor automatically frees memory via the allocator when no references remain.
 */
struct Buffer {
    void* data;             // Raw pointer to device/host memory
    size_t nbytes;          // Total allocated bytes
    std::string device_id;  // Which device owns this?

    // Allocator lives as long as the buffer
    std::shared_ptr<IMemoryAllocator> allocator;

    Buffer(void* ptr, size_t n, const std::string& dev,
           std::shared_ptr<IMemoryAllocator> alloc)
        : data(ptr), nbytes(n), device_id(dev), allocator(std::move(alloc)) {}

    // Destructor frees memory automatically
    ~Buffer() {
        if (data && allocator) {
            allocator->free(data);
        }
    }
};

// Smart pointer alias — shared ownership across tensors
using BufferPtr = std::shared_ptr<Buffer>;

} // namespace mlx_engine
