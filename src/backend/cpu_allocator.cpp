#include "mlx_engine/backend/cpu_allocator.h"
#include <cstdlib>
#include <stdexcept>

namespace mlx_engine {

void* CpuMemoryAllocator::allocate(size_t size_bytes) {
    if (size_bytes == 0) return nullptr;
    void* ptr = std::malloc(size_bytes);
    if (!ptr) {
        throw std::bad_alloc();
    }
    return ptr;
}

void CpuMemoryAllocator::free(void* ptr) {
    std::free(ptr);
}

std::string CpuMemoryAllocator::get_device_id() const {
    return "cpu:0";
}

} // namespace mlx_engine
