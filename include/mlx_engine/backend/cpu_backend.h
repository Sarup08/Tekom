#pragma once
#include "mlx_engine/backend/backend.h"

namespace mlx_engine {

/**
 * @brief CPU backend with auto-detected SIMD acceleration.
 *
 * Uses compiler auto-vectorization (#pragma omp simd) as a portable baseline.
 * On Intel/AMD with AVX2/AVX-512, the compiler emits wide vector instructions.
 * On Apple Silicon/ARM, it emits NEON/SVE.
 *
 * This is the default backend. Swap in CUDA/Metal backends by implementing
 * IBackend — zero changes to the rest of the engine.
 */
class CpuBackend : public IBackend {
public:
    void dispatch_add(const float* a, const float* b, float* c, int64_t n) override;
    void dispatch_mul(const float* a, const float* b, float* c, int64_t n) override;
    void dispatch_fill(float value, float* data, int64_t n) override;
    void dispatch_matmul(const float* A, const float* B, float* C,
                         int64_t M, int64_t K, int64_t N) override;
    void dispatch_sum(const float* data, float* out, int64_t n) override;
    void dispatch_relu(const float* data, float* out, int64_t n) override;
    void dispatch_transpose(const float* A, float* out, int64_t M, int64_t N) override;
    void dispatch_negate(const float* data, float* out, int64_t n) override;
    std::string backend_id() const override { return "cpu:simd"; }
};

} // namespace mlx_engine
