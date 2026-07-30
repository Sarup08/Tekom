#pragma once
#include "mlx_engine/core/memory.h"

namespace mlx_engine {

/**
 * @brief Abstract backend interface for kernel dispatch.
 *
 * Every hardware backend (CPU, CUDA, Metal, Vulkan) implements this.
 * The engine calls dispatch methods; the backend routes to its native kernels.
 *
 * This is the swapable building block for hardware support.
 */
class IBackend {
public:
    virtual ~IBackend() = default;

    /**
     * @brief Elementwise add: C = A + B
     */
    virtual void dispatch_add(const float* a, const float* b, float* c, int64_t n) = 0;

    /**
     * @brief Elementwise mul: C = A * B
     */
    virtual void dispatch_mul(const float* a, const float* b, float* c, int64_t n) = 0;

    /**
     * @brief Fill: set all elements to scalar
     */
    virtual void dispatch_fill(float value, float* data, int64_t n) = 0;

    /**
     * @brief Matrix multiply: C = A @ B
     * @param A M×K matrix
     * @param B K×N matrix
     * @param C M×N output
     */
    virtual void dispatch_matmul(const float* A, const float* B, float* C,
                                  int64_t M, int64_t K, int64_t N) = 0;

    /**
     * @brief Sum all elements: scalar output
     */
    virtual void dispatch_sum(const float* data, float* out, int64_t n) = 0;

    /**
     * @brief ReLU: max(0, x) elementwise
     */
    virtual void dispatch_relu(const float* data, float* out, int64_t n) = 0;

    /**
     * @brief Transpose: swap last two dimensions
     * @param A M×N matrix
     * @param out N×M output
     */
    virtual void dispatch_transpose(const float* A, float* out, int64_t M, int64_t N) = 0;

    /**
     * @brief Negate: -x elementwise
     */
    virtual void dispatch_negate(const float* data, float* out, int64_t n) = 0;

    /**
     * @brief Backend identifier (e.g., "cpu:avx2", "cuda:0", "metal:main")
     */
    virtual std::string backend_id() const = 0;
};

} // namespace mlx_engine
