#pragma once
#include "mlx_engine/backend/backend.h"

namespace mlx_engine {

/**
 * @brief Metal backend for Apple Silicon GPUs.
 *
 * Uses Metal framework for hardware-accelerated computation on Apple Silicon.
 * Provides CPU fallback when Metal is not available.
 *
 * Requirements:
 * - macOS 10.15+ or iOS 13+
 * - Apple Silicon (M1, M2, M3, M4) or discrete GPU
 */
class MetalBackend : public IBackend {
public:
    MetalBackend();
    ~MetalBackend();

    void dispatch_add(const float* a, const float* b, float* c, int64_t n) override;
    void dispatch_mul(const float* a, const float* b, float* c, int64_t n) override;
    void dispatch_fill(float value, float* data, int64_t n) override;
    void dispatch_matmul(const float* A, const float* B, float* C,
                         int64_t M, int64_t K, int64_t N) override;
    void dispatch_sum(const float* data, float* out, int64_t n) override;
    void dispatch_relu(const float* data, float* out, int64_t n) override;
    void dispatch_transpose(const float* A, float* out, int64_t M, int64_t N) override;
    void dispatch_negate(const float* data, float* out, int64_t n) override;

    std::string backend_id() const override { return "metal:gpu"; }

    /**
     * @brief Check if Metal is available on this system.
     */
    static bool is_available();

private:
    bool initialized_;
};

} // namespace mlx_engine
