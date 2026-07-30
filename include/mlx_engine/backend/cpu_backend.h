#pragma once
#include <string>

namespace mlx_engine {

/**
 * @brief CPU backend — inline dispatch via Backend struct.
 */
class CpuBackend {
public:
    std::string backend_id() const { return "cpu:simd"; }
};

} // namespace mlx_engine
