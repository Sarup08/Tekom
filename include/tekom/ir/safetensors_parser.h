#pragma once
#include <string>
#include <vector>
#include <memory>
#include "tekom/ir/ir.h"

namespace tekom {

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

} // namespace tekom
