#pragma once
#include <string>
#include <vector>
#include <map>
#include <memory>
#include "tekom/core/types.h"
#include "tekom/ir/raw_bytes.h"

namespace tekom {

/**
 * @brief Internal representation of a computational graph.
 *
 * Decouples model format (ONNX, GGUF, PyTorch) from execution.
 * Each layer holds inputs, outputs, op type, and attributes.
 * Dynamic shapes are expressed as symbolic names resolved at runtime.
 */
struct IRLayer {
    enum class OpType : uint8_t {
        ADD, MUL, MATMUL, RELU, LINEAR, CONV2D,
        RESHAPE, TRANSPOSE, CONCAT, IDENTITY,
        WEIGHT,  // Pre-computed weight tensor (loaded from model file)
        // Phase 2+ operations
        RMS_NORM, SWIGLU, ROPE, PAGED_ATTENTION,
        // Fused operations (result of optimization)
        FUSED_RMSNORM_GEMV, FUSED_SWIGLU
    };

    std::string name;
    OpType op_type;
    std::vector<std::string> input_names;
    std::vector<std::string> output_names;

    // Attributes (e.g., bias flag, stride, padding)
    std::map<std::string, std::string> attrs;

    // Shape info: fixed dims or symbolic names
    std::vector<std::string> output_shape_hints; // e.g., {"batch", "hidden"}

    // Materialized weight data (populated by parsers, consumed by executor)
    std::vector<float> weight_data;
    std::vector<int64_t> weight_shape;

    // Raw quantized bytes as stored in the gguf file, preserved verbatim so the
    // backend can run a matching GEMV kernel instead of dequantizing to FP32.
    // Owned (eager) or borrowed (zero-copy); empty for non-quantized weights.
    RawBytes raw_data;
    QuantType quant = QuantType::FP32;
};

/**
 * @brief Complete computational graph in internal IR.
 */
struct IRGraph {
    std::string name;
    std::vector<IRLayer> layers;
    std::vector<std::string> inputs;  // Input tensor names
    std::vector<std::string> outputs; // Output tensor names

    // Symbolic shape resolution: name → runtime value
    std::map<std::string, int64_t> shape_bindings;
};

} // namespace tekom
