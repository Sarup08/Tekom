#pragma once
#include <string>
#include <vector>
#include <memory>
#include "mlx_engine/ir/ir.h"

namespace mlx_engine {

class IMemoryAllocator;

/**
 * @brief Safetensors format parser.
 */
class SafetensorsParser {
public:
    static IRGraph parse(const std::string& filepath);
    static IRGraph parse_bytes(const void* data, size_t size);
    static std::vector<std::string> list_tensors(const std::string& filepath);
};

} // namespace mlx_engine
