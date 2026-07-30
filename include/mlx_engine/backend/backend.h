#pragma once
#include "mlx_engine/core/memory.h"
#include <cstring>

namespace mlx_engine {

/**
 * @brief Backend dispatch — inline CPU implementations.
 *
 * All backends fall back to identical CPU loops; no virtual dispatch needed.
 */
struct Backend {
    static void dispatch_add(const float* a, const float* b, float* c, int64_t n) {
        for (int64_t i = 0; i < n; ++i) c[i] = a[i] + b[i];
    }

    static void dispatch_mul(const float* a, const float* b, float* c, int64_t n) {
        for (int64_t i = 0; i < n; ++i) c[i] = a[i] * b[i];
    }

    static void dispatch_fill(float value, float* data, int64_t n) {
        for (int64_t i = 0; i < n; ++i) data[i] = value;
    }

    static void dispatch_matmul(const float* A, const float* B, float* C,
                                 int64_t M, int64_t K, int64_t N) {
        std::memset(C, 0, M * N * sizeof(float));
        for (int64_t i = 0; i < M; ++i)
            for (int64_t k = 0; k < K; ++k)
                for (int64_t j = 0; j < N; ++j)
                    C[i * N + j] += A[i * K + k] * B[k * N + j];
    }

    static void dispatch_sum(const float* data, float* out, int64_t n) {
        float sum = 0.0f;
        for (int64_t i = 0; i < n; ++i) sum += data[i];
        *out = sum;
    }

    static void dispatch_relu(const float* data, float* out, int64_t n) {
        for (int64_t i = 0; i < n; ++i) out[i] = data[i] > 0.0f ? data[i] : 0.0f;
    }

    static void dispatch_transpose(const float* A, float* out, int64_t M, int64_t N) {
        for (int64_t i = 0; i < M; ++i)
            for (int64_t j = 0; j < N; ++j)
                out[j * M + i] = A[i * N + j];
    }

    static void dispatch_negate(const float* data, float* out, int64_t n) {
        for (int64_t i = 0; i < n; ++i) out[i] = -data[i];
    }
};

} // namespace mlx_engine
