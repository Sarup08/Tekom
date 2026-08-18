#include <iostream>
#include <vector>
#include <memory>
#include <cstring>
#include "tekom/core/types.h"
#include "tekom/core/tensor.h"
#include "tekom/core/memory.h"
#include "tekom/backend/cpu/cpu_allocator.h"

using namespace tekom;

int main() {
    std::cout << "=== Hello Tensor ===" << std::endl;
    std::cout << std::endl;

    // Create a CPU allocator
    auto allocator = std::make_shared<CpuMemoryAllocator>();

    // Create a 2x3 float tensor
    Shape shape = {2, 3};
    size_t nbytes = 2 * 3 * sizeof(float);
    auto buffer = std::make_shared<Buffer>(
        allocator->allocate(nbytes), nbytes,
        allocator->get_device_id(), allocator);
    Tensor a(shape, DType::FLOAT32, buffer);

    // Fill with data
    float* data = static_cast<float*>(a.data_ptr());
    for (int i = 0; i < 6; ++i) {
        data[i] = static_cast<float>(i + 1);
    }

    std::cout << "Tensor A:" << std::endl;
    std::cout << "  Shape: [" << shape.dims[0] << ", " << shape.dims[1] << "]" << std::endl;
    std::cout << "  Values: ";
    for (int i = 0; i < 6; ++i) {
        std::cout << data[i] << " ";
    }
    std::cout << std::endl;

    // Create another tensor
    auto buffer2 = std::make_shared<Buffer>(
        allocator->allocate(nbytes), nbytes,
        allocator->get_device_id(), allocator);
    Tensor b(shape, DType::FLOAT32, buffer2);
    data = static_cast<float*>(b.data_ptr());
    for (int i = 0; i < 6; ++i) {
        data[i] = static_cast<float>(i + 10);
    }

    std::cout << "Tensor B:" << std::endl;
    std::cout << "  Values: ";
    for (int i = 0; i < 6; ++i) {
        std::cout << data[i] << " ";
    }
    std::cout << std::endl;

    // Element-wise addition (manual)
    std::cout << "A + B:" << std::endl;
    std::cout << "  Shape: [" << a.shape().dims[0] << ", " << a.shape().dims[1] << "]" << std::endl;
    float* a_data = static_cast<float*>(a.data_ptr());
    float* b_data = static_cast<float*>(b.data_ptr());
    std::cout << "  Values: ";
    for (int i = 0; i < 6; ++i) {
        std::cout << (a_data[i] + b_data[i]) << " ";
    }
    std::cout << std::endl;

    std::cout << std::endl;
    std::cout << "Hello Tensor complete!" << std::endl;

    return 0;
}
