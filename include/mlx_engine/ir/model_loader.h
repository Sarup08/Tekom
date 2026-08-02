#pragma once
#include <string>
#include <memory>
#include "mlx_engine/ir/ir.h"

namespace mlx_engine {

class IMemoryAllocator;

/**
 * @brief Unified model loader.
 *
 * Supports:
 *   - Local file paths: "models/llama.gguf"
 *   - Hugging Face repo IDs: "unsloth/Llama-3-8B-Instruct-GGUF"
 *   - HF repo with specific file: "unsloth/Llama-3-8B-Instruct-GGUF:llama-3-8b-Q4_K_M.gguf"
 *   - hf:// scheme: "hf://unsloth/Llama-3-8B-Instruct-GGUF"
 */
class ModelLoader {
public:
    /**
     * @brief Load a model from file path or HF repo spec.
     * @param filepath File path or HF repo ID.
     * @param allocator Optional memory allocator.
     * @return IRGraph with loaded weights.
     */
    static std::unique_ptr<IRGraph> load(const std::string& filepath,
                                          std::shared_ptr<IMemoryAllocator> allocator = nullptr);

    /**
     * @brief Resolve a model spec to a local file path.
     * @param spec File path or HF repo ID.
     * @return Absolute path to the model file.
     */
    static std::string resolve_path(const std::string& spec);

    static std::vector<std::string> supported_extensions();

    /**
     * @brief Find a tokenizer file in the same directory as the model.
     *
     * Searches for standard tokenizer filenames in the model's directory:
     * tokenizer.json, vocab.json, tokenizer.model
     *
     * @param model_path Path to the model file
     * @return Path to the tokenizer file, or empty string if not found
     */
    static std::string find_tokenizer_file(const std::string& model_path);

private:
    static std::string detect_format(const std::string& filepath);
};

} // namespace mlx_engine
