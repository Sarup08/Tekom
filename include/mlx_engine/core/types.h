#pragma once
#include <vector>
#include <cstdint>
#include <string>
#include <stdexcept>

namespace mlx_engine {

/**
 * @brief Represents the shape of a tensor (e.g., [3, 224, 224]).
 *
 * Uses std::vector<int64_t> for dynamic shape support during graph building.
 * High-performance paths can flatten this later without changing the API.
 */
struct Shape {
    std::vector<int64_t> dims;

    Shape() = default;
    Shape(std::initializer_list<int64_t> init) : dims(init) {}
    Shape(const std::vector<int64_t>& d) : dims(d) {}

    // Total number of elements (with overflow protection)
    int64_t size() const {
        int64_t s = 1;
        for (int64_t d : dims) {
            if (d == 0) return 0;
            // Check for overflow before multiplication
            if (s > INT64_MAX / d) {
                std::string shape_str = "[";
                for (size_t i = 0; i < dims.size(); ++i) {
                    shape_str += std::to_string(dims[i]);
                    if (i < dims.size() - 1) shape_str += ", ";
                }
                shape_str += "]";
                throw std::runtime_error("Tensor dimension product overflow: " + shape_str);
            }
            s *= d;
        }
        return s;
    }

    bool operator==(const Shape& other) const {
        return dims == other.dims;
    }
};

/**
 * @brief Supported data types for tensor elements.
 */
enum class DType : uint8_t {
    FLOAT32,
    FLOAT16,
    BFLOAT16,
    INT32,
    UINT8,
    INT8,
    INT4,
};

inline size_t dtype_byte_size(DType type) {
    switch (type) {
        case DType::FLOAT32: return 4;
        case DType::FLOAT16:
        case DType::BFLOAT16: return 2;
        case DType::INT32: return 4;
        case DType::UINT8:
        case DType::INT8: return 1;
        case DType::INT4: return 1; // Packed 2 elements per byte
        default: throw std::runtime_error("Unknown DType");
    }
}

inline std::string dtype_to_string(DType type) {
    switch (type) {
        case DType::FLOAT32: return "float32";
        case DType::FLOAT16: return "float16";
        case DType::BFLOAT16: return "bfloat16";
        case DType::INT32: return "int32";
        case DType::UINT8: return "uint8";
        case DType::INT8: return "int8";
        case DType::INT4: return "int4";
        default: return "unknown";
    }
}

} // namespace mlx_engine
