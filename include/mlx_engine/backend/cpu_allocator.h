#pragma once
#include "mlx_engine/core/memory.h"

namespace mlx_engine {

/**
 * @brief CPU memory allocator using std::malloc / std::free.
 *
 * This is the default allocator. Swap in CUDA/Metal/OpenCL allocators
 * by implementing IMemoryAllocator — zero changes needed elsewhere.
 */
class CpuMemoryAllocator : public IMemoryAllocator {
public:
    void* allocate(size_t size_bytes) override;
    void free(void* ptr) override;
    std::string get_device_id() const override;
};

} // namespace mlx_engine
