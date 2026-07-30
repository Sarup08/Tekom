#include "mlx_engine/backend/metal_backend.h"
#include <cstring>
#include <iostream>

#ifdef __APPLE__
#include <Metal/Metal.h>
#endif

namespace mlx_engine {

MetalBackend::MetalBackend() : initialized_(false) {
#ifdef __APPLE__
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device) {
        std::cerr << "[MetalBackend] No Metal device found. Falling back to CPU." << std::endl;
        return;
    }
    id<MTLCommandQueue> queue = [device newCommandQueue];
    if (!queue) {
        std::cerr << "[MetalBackend] Failed to create command queue." << std::endl;
        return;
    }
    initialized_ = true;
    std::cout << "[MetalBackend] Metal backend ready (device: "
              << [device name].UTF8String << ")" << std::endl;
#else
    std::cerr << "[MetalBackend] Metal not available on this platform." << std::endl;
#endif
}

MetalBackend::~MetalBackend() = default;

void MetalBackend::dispatch_add(const float* a, const float* b, float* c, int64_t n) {
    if (!initialized_) {
        for (int64_t i = 0; i < n; ++i) c[i] = a[i] + b[i];
        return;
    }
    // TODO: dispatch to Metal compute shader
    for (int64_t i = 0; i < n; ++i) c[i] = a[i] + b[i];
}

void MetalBackend::dispatch_mul(const float* a, const float* b, float* c, int64_t n) {
    if (!initialized_) {
        for (int64_t i = 0; i < n; ++i) c[i] = a[i] * b[i];
        return;
    }
    for (int64_t i = 0; i < n; ++i) c[i] = a[i] * b[i];
}

void MetalBackend::dispatch_fill(float value, float* data, int64_t n) {
    if (!initialized_) {
        for (int64_t i = 0; i < n; ++i) data[i] = value;
        return;
    }
    for (int64_t i = 0; i < n; ++i) data[i] = value;
}

void MetalBackend::dispatch_matmul(const float* A, const float* B, float* C,
                                    int64_t M, int64_t K, int64_t N) {
    if (!initialized_) {
        std::memset(C, 0, M * N * sizeof(float));
        for (int64_t i = 0; i < M; ++i)
            for (int64_t k = 0; k < K; ++k)
                for (int64_t j = 0; j < N; ++j)
                    C[i * N + j] += A[i * K + k] * B[k * N + j];
        return;
    }
    std::memset(C, 0, M * N * sizeof(float));
    for (int64_t i = 0; i < M; ++i)
        for (int64_t k = 0; k < K; ++k)
            for (int64_t j = 0; j < N; ++j)
                C[i * N + j] += A[i * K + k] * B[k * N + j];
}

void MetalBackend::dispatch_sum(const float* data, float* out, int64_t n) {
    if (!initialized_) {
        float sum = 0.0f;
        for (int64_t i = 0; i < n; ++i) sum += data[i];
        *out = sum;
        return;
    }
    float sum = 0.0f;
    for (int64_t i = 0; i < n; ++i) sum += data[i];
    *out = sum;
}

void MetalBackend::dispatch_relu(const float* data, float* out, int64_t n) {
    if (!initialized_) {
        for (int64_t i = 0; i < n; ++i) out[i] = data[i] > 0.0f ? data[i] : 0.0f;
        return;
    }
    for (int64_t i = 0; i < n; ++i) out[i] = data[i] > 0.0f ? data[i] : 0.0f;
}

void MetalBackend::dispatch_transpose(const float* A, float* out, int64_t M, int64_t N) {
    if (!initialized_) {
        for (int64_t i = 0; i < M; ++i)
            for (int64_t j = 0; j < N; ++j)
                out[j * M + i] = A[i * N + j];
        return;
    }
    for (int64_t i = 0; i < M; ++i)
        for (int64_t j = 0; j < N; ++j)
            out[j * M + i] = A[i * N + j];
}

void MetalBackend::dispatch_negate(const float* data, float* out, int64_t n) {
    if (!initialized_) {
        for (int64_t i = 0; i < n; ++i) out[i] = -data[i];
        return;
    }
    for (int64_t i = 0; i < n; ++i) out[i] = -data[i];
}

bool MetalBackend::is_available() {
#ifdef __APPLE__
    return MTLCreateSystemDefaultDevice() != nil;
#else
    return false;
#endif
}

} // namespace mlx_engine
