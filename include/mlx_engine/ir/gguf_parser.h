#pragma once
#include <string>
#include <vector>
#include <memory>
#include <map>
#include "mlx_engine/ir/ir.h"
#include "mlx_engine/core/tensor.h"

namespace mlx_engine {

/**
 * @brief GGUF model format parser.
 *
 * GGUF (GGML Unified Format) is the standard format for quantized LLMs.
 * Supports:
 *   - GGUF v2/v3 magic and version detection
 *   - Key-value metadata extraction
 *   - Tensor data loading (weights, biases, embeddings)
 *   - Quantization type detection and dequantization
 *
 * This is the model-format entry point for LLM inference.
 */
class GgufParser {
public:
    /**
     * @brief Parse a GGUF model file.
     * @param filepath Path to .gguf file
     * @return IRGraph ready for execution with weight tensors pre-loaded
     */
    static IRGraph parse(const std::string& filepath);

    /**
     * @brief Get model metadata after parsing.
     */
    static std::map<std::string, std::string> get_metadata(const std::string& filepath);

    /**
     * @brief List all tensor names in the model.
     */
    static std::vector<std::string> list_tensors(const std::string& filepath);

private:
    // GGUF magic bytes and version constants
    static constexpr uint32_t GGUF_MAGIC = 0x46554747; // "gguf"
    static constexpr uint32_t GGUF_VERSION_2 = 2;
    static constexpr uint32_t GGUF_VERSION_3 = 3;

    // Quantization types (subset)
    enum class GgufQuant : uint8_t {
        F32 = 0,
        F16 = 1,
        Q4_0 = 2,
        Q4_1 = 3,
        Q8_0 = 7,
        Q5_0 = 8,
        Q5_1 = 9,
        BF16 = 12,
    };

    // Parse GGUF header and metadata
    struct ParsedGguf {
        uint32_t version;
        std::map<std::string, std::string> metadata;
        struct TensorInfo {
            std::string name;
            std::vector<int64_t> shape;
            GgufQuant quant;
            size_t offset;
            size_t size;
        };
        std::vector<TensorInfo> tensors;
    };

    static ParsedGguf parse_header(const void* data, size_t size);

    // Dequantize a tensor from GGUF format to float32
    static std::vector<float> dequantize(const uint8_t* data, size_t size,
                                          GgufQuant quant, int64_t nelem);
};

} // namespace mlx_engine
