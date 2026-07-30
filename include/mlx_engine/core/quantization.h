#pragma once
#include <vector>
#include <memory>
#include "mlx_engine/core/types.h"
#include "mlx_engine/core/tensor.h"
#include "mlx_engine/core/memory.h"
#include "mlx_engine/backend/backend.h"

namespace mlx_engine {

/**
 * @brief Quantization types supported by the engine.
 */
enum class QuantType : uint8_t {
    NONE,     // FP32
    BF16,     // Brain Float 16
    INT8,     // 8-bit integer
    INT4,     // 4-bit integer (block quantization)
};

/**
 * @brief Quantization parameters for a tensor.
 */
struct QuantParams {
    QuantType type;
    float scale;       // Per-tensor scale factor
    float zero_point;  // Zero-point offset
    int32_t block_size; // For block quantization (e.g., 32 for INT4)
};

/**
 * @brief Store quantization parameters alongside a tensor.
 * 
 * Since Tensor is immutable, we use a wrapper to carry metadata.
 */
struct QuantizedTensor {
    Tensor tensor;
    QuantParams params;
};

/**
 * @brief Quantize a float32 tensor to the specified type.
 *
 * Supports:
 *   - BF16: cast to brain float 16
 *   - INT8: per-tensor quantization with scale/zero-point
 *   - INT4: block-wise quantization (block_size=32)
 *
 * Returns a new tensor with quantized data.
 */
QuantizedTensor quantize_tensor(const Tensor& input, QuantType type,
                                std::shared_ptr<IMemoryAllocator> allocator);

/**
 * @brief Dequantize a quantized tensor back to float32.
 */
Tensor dequantize_tensor(const QuantizedTensor& input, QuantType type,
                         std::shared_ptr<IMemoryAllocator> allocator);

/**
 * @brief Get quantization parameters for a tensor.
 */
QuantParams get_quant_params(const Tensor& tensor);

} // namespace mlx_engine
