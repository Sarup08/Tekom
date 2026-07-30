#include "mlx_engine/backend/cpu_backend.h"
#include <cstring>

namespace mlx_engine {

// ── Elementwise kernels with auto-vectorization ────────────────────

void CpuBackend::dispatch_add(const float* a, const float* b, float* c, int64_t n) {
    #pragma omp simd
    for (int64_t i = 0; i < n; ++i) {
        c[i] = a[i] + b[i];
    }
}

void CpuBackend::dispatch_mul(const float* a, const float* b, float* c, int64_t n) {
    #pragma omp simd
    for (int64_t i = 0; i < n; ++i) {
        c[i] = a[i] * b[i];
    }
}

void CpuBackend::dispatch_fill(float value, float* data, int64_t n) {
    #pragma omp simd
    for (int64_t i = 0; i < n; ++i) {
        data[i] = value;
    }
}

// ── Tiled matmul with loop blocking ───────────────────────────────
// Uses 3D tiling (block size 32) for better cache utilization

void CpuBackend::dispatch_matmul(const float* A, const float* B, float* C,
                                  int64_t M, int64_t K, int64_t N) {
    // Zero out output
    std::memset(C, 0, M * N * sizeof(float));

    const int64_t BLOCK = 32;

    // Tiled matmul: iterate in blocks for cache efficiency
    for (int64_t ii = 0; ii < M; ii += BLOCK) {
        for (int64_t jj = 0; jj < N; jj += BLOCK) {
            for (int64_t kk = 0; kk < K; kk += BLOCK) {
                // Block boundaries
                int64_t imax = std::min(ii + BLOCK, M);
                int64_t jmax = std::min(jj + BLOCK, N);
                int64_t kmax = std::min(kk + BLOCK, K);

                for (int64_t i = ii; i < imax; ++i) {
                    for (int64_t j = jj; j < jmax; ++j) {
                        float sum = C[i * N + j];
                        for (int64_t k = kk; k < kmax; ++k) {
                            sum += A[i * K + k] * B[k * N + j];
                        }
                        C[i * N + j] = sum;
                    }
                }
            }
        }
    }
}

// ── Sum: scalar output ───────────────────────────────────────────

void CpuBackend::dispatch_sum(const float* data, float* out, int64_t n) {
    float sum = 0.0f;
    #pragma omp simd reduction(+:sum)
    for (int64_t i = 0; i < n; ++i) {
        sum += data[i];
    }
    *out = sum;
}

// ── ReLU: max(0, x) elementwise ──────────────────────────────────

void CpuBackend::dispatch_relu(const float* data, float* out, int64_t n) {
    #pragma omp simd
    for (int64_t i = 0; i < n; ++i) {
        out[i] = data[i] > 0.0f ? data[i] : 0.0f;
    }
}

// ── Transpose: swap last two dimensions ──────────────────────────

void CpuBackend::dispatch_transpose(const float* A, float* out, int64_t M, int64_t N) {
    for (int64_t i = 0; i < M; ++i) {
        for (int64_t j = 0; j < N; ++j) {
            out[j * M + i] = A[i * N + j];
        }
    }
}

// ── Negate: -x elementwise ───────────────────────────────────────

void CpuBackend::dispatch_negate(const float* data, float* out, int64_t n) {
    #pragma omp simd
    for (int64_t i = 0; i < n; ++i) {
        out[i] = -data[i];
    }
}

} // namespace mlx_engine
