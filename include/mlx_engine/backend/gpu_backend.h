#pragma once
#include "mlx_engine/backend/backend.h"

namespace mlx_engine {

/**
 * @brief Stub GPU backend interface.
 *
 * Placeholder for CUDA/Metal/Vulkan implementations.
 * Demonstrates the swappable backend pattern — same interface,
 * different dispatch targets.
 */
class GpuBackend : public IBackend {
public:
    void dispatch_add(const float* a, const float* b, float* c, int64_t n) override;
    void dispatch_mul(const float* a, const float* b, float* c, int64_t n) override;
    void dispatch_fill(float value, float* data, int64_t n) override;
    void dispatch_matmul(const float* A, const float* B, float* C,
                         int64_t M, int64_t K, int64_t N) override;
    std::string backend_id() const override { return "gpu:stub"; }
};

} // namespace mlx_engine
