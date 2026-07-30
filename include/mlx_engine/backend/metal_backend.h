#pragma once
#include <string>

namespace mlx_engine {

/**
 * @brief Metal backend for Apple Silicon — falls back to CPU.
 */
class MetalBackend {
public:
    MetalBackend();
    ~MetalBackend();

    std::string backend_id() const { return "metal:gpu"; }
    static bool is_available();
};

} // namespace mlx_engine
