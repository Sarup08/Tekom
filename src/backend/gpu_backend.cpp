#include "mlx_engine/backend/gpu_backend.h"
#include <cstring>
#include <iostream>

namespace mlx_engine {

// Stub implementation — placeholder for CUDA/Metal kernels
// Same interface, different dispatch target

void GpuBackend::dispatch_add(const float* a, const float* b, float* c, int64_t n) {
    // TODO: launch CUDA/Metal kernel
    for (int64_t i = 0; i < n; ++i) c[i] = a[i] + b[i];
}

void GpuBackend::dispatch_mul(const float* a, const float* b, float* c, int64_t n) {
    for (int64_t i = 0; i < n; ++i) c[i] = a[i] * b[i];
}

void GpuBackend::dispatch_fill(float value, float* data, int64_t n) {
    for (int64_t i = 0; i < n; ++i) data[i] = value;
}

void GpuBackend::dispatch_matmul(const float* A, const float* B, float* C,
                                  int64_t M, int64_t K, int64_t N) {
    std::memset(C, 0, M * N * sizeof(float));
    for (int64_t i = 0; i < M; ++i)
        for (int64_t k = 0; k < K; ++k)
            for (int64_t j = 0; j < N; ++j)
                C[i * N + j] += A[i * K + k] * B[k * N + j];
}

} // namespace mlx_engine
