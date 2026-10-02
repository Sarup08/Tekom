#pragma once
#include <string>
#include <vector>
#include <memory>
#include <map>
#include "tekom/ir/ir.h"
#include "tekom/core/tensor.h"

namespace tekom {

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

    // Quantization types (subset). Real ggml types MUST match ggml.h GGML_TYPE_*
    // exactly (verified against ggml-org/llama.cpp master): the raw uint32 read
    // from a tensor's "type" field is cast directly to this enum, then to
    // QuantType. (Phase 6.16 audit found the previous values were misaligned:
    // Q8_0 was 7, Q5_0 was 8, Q5_1 was 9, BF16 was 12 — so a real Q4_K tensor
    // (byte 12) was silently decoded as BF16.) tekom-specific legacy types are
    // isolated in 100+ to mirror QuantType and never collide with real ggml.
    enum class GgufQuant : uint8_t {
        F32 = 0,
        F16 = 1,
        Q4_0 = 2,
        Q4_1 = 3,
        Q5_0 = 6,
        Q5_1 = 7,
        Q8_0 = 8,
        Q8_1 = 9,
        Q4_K = 12,
        BF16 = 30,
        // tekom-specific legacy types (not real ggml types); values mirror
        // QuantType so a cast from GgufQuant to QuantType stays value-correct.
        Q1_0 = 100,
        Q2_0 = 101,
        Q2_1 = 102,
        Q3_0 = 103,
        Q3_1 = 104,
        Q6_0 = 105,   // 4-bit-proprietary; NOT the classic 6-bit Q6_0 (ggml byte 42 = Q2_0)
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
            // Raw bytes as stored in the gguf file, preserved verbatim so the
            // backend can run a matching GEMV kernel instead of dequantizing.
            std::vector<uint8_t> raw_data;
        };
        std::vector<TensorInfo> tensors;
    };

    static ParsedGguf parse_header(const void* data, size_t size);

    // Dequantize a tensor from GGUF format to float32
    static std::vector<float> dequantize(const uint8_t* data, size_t size,
                                          GgufQuant quant, int64_t nelem);
};

} // namespace tekom
