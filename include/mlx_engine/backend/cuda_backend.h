#pragma once
#include "mlx_engine/backend/backend.h"
#include <memory>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <cublas_v2.h>
#endif

namespace mlx_engine {

/**
 * @brief CUDA backend for NVIDIA GPUs.
 *
 * Uses cuBLAS for matrix operations and custom CUDA kernels
 * for elementwise ops. Provides hardware-accelerated computation
 * on NVIDIA GPUs with CUDA support.
 *
 * Requirements:
 * - NVIDIA GPU with CUDA support
 * - CUDA Toolkit installed
 * - CUDA-compatible compiler (nvcc)
 */
class CudaBackend : public IBackend {
public:
    explicit CudaBackend(int device_id = 0);
    ~CudaBackend();

    void dispatch_add(const float* a, const float* b, float* c, int64_t n) override;
    void dispatch_mul(const float* a, const float* b, float* c, int64_t n) override;
    void dispatch_fill(float value, float* data, int64_t n) override;
    void dispatch_matmul(const float* A, const float* B, float* C,
                         int64_t M, int64_t K, int64_t N) override;
    void dispatch_sum(const float* data, float* out, int64_t n) override;
    void dispatch_relu(const float* data, float* out, int64_t n) override;
    void dispatch_transpose(const float* A, float* out, int64_t M, int64_t N) override;
    void dispatch_negate(const float* data, float* out, int64_t n) override;

    std::string backend_id() const override { return "cuda:0"; }

    /**
     * @brief Check if CUDA is available on this system.
     */
    static bool is_available();

private:
    int device_id_;
    void* stream_;
    void* cublasHandle_;
    bool initialized_;

    void initialize();
    void cleanup();
};

} // namespace mlx_engine
