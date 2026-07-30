#pragma once
#include <string>
#include <vector>
#include <filesystem>

namespace mlx_engine {

/**
 * @brief Hugging Face cache resolver for model discovery and loading.
 *
 * Supports:
 *   - Cross-platform cache path resolution (HF_HOME, HUGGINGFACE_HUB_CACHE, ~/.cache/huggingface/hub)
 *   - Parsing models--<org>--<repo> directory layout
 *   - Resolving symlinks in snapshots/ to blobs/
 *   - Auto-discovery of GGUF/Safetensors files in cached models
 */
class HfCacheResolver {
public:
    /**
     * @brief Get the Hugging Face cache directory.
     * @return Path to the hub cache directory, or empty string if not found.
     */
    static std::string get_cache_dir();

    /**
     * @brief Convert HF repo ID to cache directory name.
     * @param repo_id Repository ID (e.g., "unsloth/Llama-3-8B-Instruct-GGUF")
     * @return Cache directory name (e.g., "models--unsloth--Llama-3-8B-Instruct-GGUF")
     */
    static std::string repo_to_cache_dir(const std::string& repo_id);

    /**
     * @brief Find a model file in the local HF cache.
     * @param spec Repository ID or file path (e.g., "unsloth/gemma-4-E4B-it-qat-GGUF" or "unsloth/gemma-4-E4B-it-qat-GGUF:gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf")
     * @return Absolute path to the model file, or empty string if not found.
     */
    static std::string find_in_cache(const std::string& spec);

    /**
     * @brief List all cached models.
     * @return Vector of repo IDs available in the cache.
     */
    static std::vector<std::string> list_cached_models();

    /**
     * @brief Check if a file is a valid GGUF/Safetensors file.
     * @param filepath Path to the file.
     * @return true if the file exists and has a supported extension.
     */
    static bool is_valid_model_file(const std::string& filepath);

    /**
     * @brief Resolve an HF spec to a local file path.
     * @param spec Repository ID or file path.
     * @return Absolute path to the model file.
     * @throws std::runtime_error if the model cannot be found or downloaded.
     */
    static std::string resolve(const std::string& spec);

private:
    /**
     * @brief Resolve a symlink to its actual file path.
     * @param symlink_path Path to the symlink.
     * @return Absolute path to the target file, or empty string if resolution fails.
     */
    static std::string resolve_symlink(const std::string& symlink_path);

    /**
     * @brief Find the best GGUF file in a snapshot directory.
     * @param snapshot_dir Path to the snapshots/<sha>/ directory.
     * @return Path to the best GGUF file, or empty string if none found.
     */
    static std::string find_best_gguf(const std::string& snapshot_dir);
};

} // namespace mlx_engine
