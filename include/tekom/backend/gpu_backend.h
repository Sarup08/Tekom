#pragma once
#include <cstdint>

namespace tekom {

class GpuBackend {
public:
    void dispatch_add(const float* a, const float* b, float* c, int64_t n);
    void dispatch_mul(const float* a, const float* b, float* c, int64_t n);
    void dispatch_fill(float value, float* data, int64_t n);
    void dispatch_matmul(const float* A, const float* B, float* C,
                         int64_t M, int64_t K, int64_t N);
};

} // namespace tekom
