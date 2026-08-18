#pragma once
#include <string>
#include <memory>
#include "tekom/ir/ir.h"

namespace tekom {

/**
 * @brief ONNX model parser — loads .onnx files into internal IR.
 *
 * Uses protobuf-lite parsing for the ONNX schema.
 * Supports:
 *   - Constant, Add, Mul, MatMul, Relu, Conv, Reshape, Transpose, Concat
 *   - Dynamic shapes via ONNX's shape inference
 *   - Weight extraction (float32 tensors)
 *
 * This is the format-agnostic entry point. Swap in GGUF/PyTorch parsers
 * with the same IRGraph output.
 */
class OnnxParser {
public:
    /**
     * @brief Parse an ONNX model file into internal IR.
     * @param filepath Path to .onnx file
     * @return IRGraph ready for execution
     */
    static IRGraph parse(const std::string& filepath);

    /**
     * @brief Parse from raw protobuf bytes (for in-memory models).
     */
    static IRGraph parse_bytes(const void* data, size_t size);

private:
    // Internal helpers for protobuf parsing
    static IRGraph parse_model_proto(const void* data, size_t size);
};

} // namespace tekom
