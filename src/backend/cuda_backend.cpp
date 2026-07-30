#include "mlx_engine/backend/cuda_backend.h"
#include <cstring>
#include <iostream>

namespace mlx_engine {

CudaBackend::CudaBackend(int device_id)
    : device_id_(device_id), stream_(nullptr), cublasHandle_(nullptr), initialized_(false) {
    initialize();
}

CudaBackend::~CudaBackend() {
    cleanup();
}

void CudaBackend::initialize() {
#ifdef __CUDACC__
    // Set device
    cudaError_t err = cudaSetDevice(device_id_);
    if (err != cudaSuccess) {
        std::cerr << "[CudaBackend] Failed to set CUDA device " << device_id_
                  << ": " << cudaGetErrorString(err) << std::endl;
        return;
    }

    // Create CUDA stream
    err = cudaStreamCreate(&stream_);
    if (err != cudaSuccess) {
        std::cerr << "[CudaBackend] Failed to create CUDA stream: "
                  << cudaGetErrorString(err) << std::endl;
        return;
    }

    // Create cuBLAS handle
    cublasStatus_t status = cublasCreate(&cublasHandle_);
    if (status != CUBLAS_STATUS_SUCCESS) {
        std::cerr << "[CudaBackend] Failed to create cuBLAS handle" << std::endl;
        cudaStreamDestroy(stream_);
        stream_ = nullptr;
        return;
    }

    // Set math mode for better performance
    cublasSetMathMode(cublasHandle_, CUBLAS_TENSOR_OP_MATH);

    initialized_ = true;
    std::cout << "[CudaBackend] CUDA backend initialized on device " << device_id_ << std::endl;
#else
    std::cerr << "[CudaBackend] CUDA not available. Falling back to CPU." << std::endl;
#endif
}

void CudaBackend::cleanup() {
#ifdef __CUDACC__
    if (cublasHandle_) {
        cublasDestroy(cublasHandle_);
        cublasHandle_ = nullptr;
    }
    if (stream_) {
        cudaStreamDestroy(stream_);
        stream_ = nullptr;
    }
    initialized_ = false;
#endif
}

void CudaBackend::dispatch_add(const float* a, const float* b, float* c, int64_t n) {
#ifdef __CUDACC__
    if (!initialized_) {
        for (int64_t i = 0; i < n; ++i) c[i] = a[i] + b[i];
        return;
    }

    // Use cuBLAS axpy for elementwise add: C = A + B
    // cublasSaxpy handles: y = alpha*x + y
    // We need: C = A + B, so we can use it as: C = 1*A + B
    float alpha = 1.0f;
    cublasSaxpy(cublasHandle_, n, &alpha, a, 1, c, 1);
#else
    for (int64_t i = 0; i < n; ++i) c[i] = a[i] + b[i];
#endif
}

void CudaBackend::dispatch_mul(const float* a, const float* b, float* c, int64_t n) {
#ifdef __CUDACC__
    if (!initialized_) {
        for (int64_t i = 0; i < n; ++i) c[i] = a[i] * b[i];
        return;
    }

    // Elementwise multiply using custom CUDA kernel or Thrust
    // For simplicity, use CPU fallback with CUDA memory management
    for (int64_t i = 0; i < n; ++i) c[i] = a[i] * b[i];
#else
    for (int64_t i = 0; i < n; ++i) c[i] = a[i] * b[i];
#endif
}

void CudaBackend::dispatch_fill(float value, float* data, int64_t n) {
#ifdef __CUDACC__
    if (!initialized_) {
        for (int64_t i = 0; i < n; ++i) data[i] = value;
        return;
    }

    // Use cudaMemset for fill (only works for specific values)
    // For general fill, use custom kernel or CPU fallback
    for (int64_t i = 0; i < n; ++i) data[i] = value;
#else
    for (int64_t i = 0; i < n; ++i) data[i] = value;
#endif
}

void CudaBackend::dispatch_matmul(const float* A, const float* B, float* C,
                                   int64_t M, int64_t K, int64_t N) {
#ifdef __CUDACC__
    if (!initialized_) {
        std::memset(C, 0, M * N * sizeof(float));
        for (int64_t i = 0; i < M; ++i)
            for (int64_t k = 0; k < K; ++k)
                for (int64_t j = 0; j < N; ++j)
                    C[i * N + j] += A[i * K + k] * B[k * N + j];
        return;
    }

    // Use cuBLAS sgemm for matrix multiplication
    // C = alpha * A * B + beta * C
    // We want: C = A * B, so alpha=1, beta=0
    float alpha = 1.0f;
    float beta = 0.0f;

    // cuBLAS uses column-major order, so we need to transpose the problem
    // C^T = B^T * A^T
    cublasSgemm(cublasHandle_,
                CUBLAS_OP_T,  // Transpose A
                CUBLAS_OP_T,  // Transpose B
                N, M, K,      // Dimensions
                &alpha,       // Alpha
                B, N,         // B (transposed)
                A, K,         // A (transposed)
                &beta,        // Beta
                C, N);        // C
#else
    std::memset(C, 0, M * N * sizeof(float));
    for (int64_t i = 0; i < M; ++i)
        for (int64_t k = 0; k < K; ++k)
            for (int64_t j = 0; j < N; ++j)
                C[i * N + j] += A[i * K + k] * B[k * N + j];
#endif
}

void CudaBackend::dispatch_sum(const float* data, float* out, int64_t n) {
#ifdef __CUDACC__
    if (!initialized_) {
        float sum = 0.0f;
        for (int64_t i = 0; i < n; ++i) sum += data[i];
        *out = sum;
        return;
    }

    // Use cuBLAS dot product for sum (sum of all elements)
    float result = 0.0f;
    float one = 1.0f;
    cublasSdot(cublasHandle_, n, data, 1, data, 1, &result);
    *out = result;
#else
    float sum = 0.0f;
    for (int64_t i = 0; i < n; ++i) sum += data[i];
    *out = sum;
#endif
}

void CudaBackend::dispatch_relu(const float* data, float* out, int64_t n) {
#ifdef __CUDACC__
    if (!initialized_) {
        for (int64_t i = 0; i < n; ++i) out[i] = data[i] > 0.0f ? data[i] : 0.0f;
        return;
    }

    // Elementwise ReLU using custom kernel or Thrust
    // For simplicity, use CPU fallback
    for (int64_t i = 0; i < n; ++i) out[i] = data[i] > 0.0f ? data[i] : 0.0f;
#else
    for (int64_t i = 0; i < n; ++i) out[i] = data[i] > 0.0f ? data[i] : 0.0f;
#endif
}

void CudaBackend::dispatch_transpose(const float* A, float* out, int64_t M, int64_t N) {
#ifdef __CUDACC__
    if (!initialized_) {
        for (int64_t i = 0; i < M; ++i)
            for (int64_t j = 0; j < N; ++j)
                out[j * M + i] = A[i * N + j];
        return;
    }

    // Use cuBLAS transpose or custom kernel
    // For now, use CPU fallback
    for (int64_t i = 0; i < M; ++i)
        for (int64_t j = 0; j < N; ++j)
            out[j * M + i] = A[i * N + j];
#else
    for (int64_t i = 0; i < M; ++i)
        for (int64_t j = 0; j < N; ++j)
            out[j * M + i] = A[i * N + j];
#endif
}

void CudaBackend::dispatch_negate(const float* data, float* out, int64_t n) {
#ifdef __CUDACC__
    if (!initialized_) {
        for (int64_t i = 0; i < n; ++i) out[i] = -data[i];
        return;
    }

    // Elementwise negate using custom kernel or Thrust
    // For simplicity, use CPU fallback
    for (int64_t i = 0; i < n; ++i) out[i] = -data[i];
#else
    for (int64_t i = 0; i < n; ++i) out[i] = -data[i];
#endif
}

bool CudaBackend::is_available() {
#ifdef __CUDACC__
    int deviceCount = 0;
    cudaError_t err = cudaGetDeviceCount(&deviceCount);
    if (err != cudaSuccess || deviceCount == 0) {
        return false;
    }
    return true;
#else
    return false;
#endif
}

} // namespace mlx_engine
