#pragma once
#include <string>

namespace mlx_engine {

/**
 * @brief CUDA backend stub — real kernels not yet implemented.
 */
class CudaBackend {
public:
    explicit CudaBackend(int device_id = 0);
    ~CudaBackend();

    std::string backend_id() const { return "cuda:0"; }
    static bool is_available();
};

} // namespace mlx_engine
