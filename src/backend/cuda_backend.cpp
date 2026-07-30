#include "mlx_engine/backend/cuda_backend.h"
#include <iostream>

namespace mlx_engine {

CudaBackend::CudaBackend(int) {}
CudaBackend::~CudaBackend() = default;

bool CudaBackend::is_available() {
#ifdef __CUDACC__
    int deviceCount = 0;
    // ponytail: cudaGetDeviceCount requires linking against libcudart
    return false;
#else
    return false;
#endif
}

} // namespace mlx_engine
