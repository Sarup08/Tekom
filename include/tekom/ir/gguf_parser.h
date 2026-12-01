#pragma once
#include <string>
#include <vector>
#include <memory>
#include <map>
#include "tekom/ir/ir.h"
#include "tekom/ir/raw_bytes.h"
#include "tekom/core/tensor.h"

namespace tekom {

/**
 * @brief GGUF model format parser.
 *
 * GGUF is the standard format for quantized LLMs.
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
    static IRGraph parse(const std::string& filepath, bool zero_copy = false);

    /**
     * @brief Resolve a (possibly sharded) GGUF path to its full shard set.
     *
     * A split model ships as sibling files `<prefix>-<NNNNN>-of-<NNNNN>.gguf`
     * (zero-padded index/total): shard 1 carries the metadata (often as a
     * metadata-only file with 0 tensors) and each later shard lists only its
     * own tensors — every shard parses standalone. Returns all shards in index
     * order; a path that does not match the split naming (or whose index is
     * outside 1..total) resolves to the single file itself.
     *
     * @throws std::runtime_error if a sibling shard is missing
     */
    static std::vector<std::string> resolve_shards(const std::string& filepath);

    /**
     * @brief Parse a (possibly sharded) GGUF model into one merged IRGraph.
     *
     * Merges the shards from resolve_shards: shape bindings from the first
     * shard (later shards fill missing keys only), tensors concatenated in
     * shard order (file order within a shard). A tensor name present in more
     * than one shard is an error. `outputs` is the last tensor in the merged
     * order (the logits convention).
     */
    static IRGraph parse_shards(const std::string& filepath, bool zero_copy = false);

    /**
     * @brief Get model metadata after parsing.
     */
    static std::map<std::string, std::string> get_metadata(const std::string& filepath);

    /**
     * @brief Read a string-array metadata value (e.g. tokenizer.ggml.tokens,
     *        tokenizer.ggml.merges).
     *
     * The metadata reader flattens arrays to CSV strings (["a","b"] with
     * only " and \ escaped); this reverses that, preserving any other byte
     * (commas, newlines, non-ASCII) verbatim.
     *
     * @throws std::runtime_error if the key is absent or not a string array
     */
    static std::vector<std::string> get_string_array(const std::string& filepath,
                                                     const std::string& key);

    /**
     * @brief Read a float-array metadata value (e.g. tokenizer.ggml.scores).
     *
     * @throws std::runtime_error if the key is absent or not a float array
     */
    static std::vector<float> get_float_array(const std::string& filepath,
                                              const std::string& key);

    /**
     * @brief List all tensor names in the model.
     */
    static std::vector<std::string> list_tensors(const std::string& filepath);

    /**
     * @brief Dequantize raw GGUF tensor bytes to FP32 (on demand).
     *
     * Public because parse() no longer dequantizes quantized tensors eagerly —
     * it keeps raw bytes only, and the WeightDispatcher dequantizes per call.
     * Tests use this to verify dequant math directly.
     *
     * @param data Raw tensor data (row-major quant blocks)
     * @param size Size of data in bytes (unused; layout comes from quant)
     * @param quant Quantization type (core QuantType; GGUF codes match by value)
     * @param nelem Number of elements
     * @return FP32 vector of dequantized values
     */
    static std::vector<float> dequantize(const uint8_t* data, size_t size,
                                         QuantType quant, int64_t nelem);

private:
    // GGUF magic bytes and version constants
    static constexpr uint32_t GGUF_MAGIC = 0x46554747; // "gguf"
    static constexpr uint32_t GGUF_VERSION_2 = 2;
    static constexpr uint32_t GGUF_VERSION_3 = 3;

    // Quantization types (subset). Real types MUST match the GGUF tensor-type
    // codes exactly (verified against the reference implementation): the raw uint32 read
    // from a tensor's "type" field is cast directly to this enum, then to
    // QuantType. (Phase 6.16 audit found the previous values were misaligned:
    // Q8_0 was 7, Q5_0 was 8, Q5_1 was 9, BF16 was 12 — so a real Q4_K tensor
    // (byte 12) was silently decoded as BF16.) tekom-specific legacy types are
    // isolated in 100+ to mirror QuantType and never collide with real types.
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
        // tekom-specific legacy types (not real types); values mirror
        // QuantType so a cast from GgufQuant to QuantType stays value-correct.
        Q1_0_LEGACY = 100,
        Q2_0_LEGACY = 101,
        Q2_1 = 102,
        Q3_0 = 103,
        Q3_1 = 104,
        Q6_0 = 105,   // 4-bit-proprietary; NOT the classic 6-bit Q6_0 (byte 42 = Q2_0)
    };

    // Parse GGUF header and metadata
    struct ParsedGguf {
        uint32_t version;
        std::map<std::string, std::string> metadata;
        // Byte offset of the start of the tensor data section, i.e. the end of
        // the header + tensor-info table padded up to general.alignment. Per the
        // GGUF spec, each tensor's `offset` field is RELATIVE to this point, not
        // to the start of the file. A reader locates tensor i at
        //   file_bytes + tensor_data_start + tensors[i].offset.
        size_t tensor_data_start = 0;
        struct TensorInfo {
            std::string name;
            std::vector<int64_t> shape;
            GgufQuant quant;
            size_t offset;
            size_t size;
            // Raw bytes as stored in the gguf file, preserved verbatim so the
            // backend can run a matching GEMV kernel instead of dequantizing.
            // Owned (eager) or borrowed (zero-copy).
            RawBytes raw_data;
        };
        std::vector<TensorInfo> tensors;
    };

    static ParsedGguf parse_header(const void* data, size_t size);
};

} // namespace tekom
