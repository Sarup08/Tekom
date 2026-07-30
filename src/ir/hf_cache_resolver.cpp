#include "mlx_engine/ir/hf_cache_resolver.h"
#include <fstream>
#include <iostream>
#include <sstream>
#include <algorithm>
#include <cstring>
#include <sys/stat.h>

#ifdef __APPLE__
#include <unistd.h>
#endif

namespace mlx_engine {

std::string HfCacheResolver::get_cache_dir() {
    // Check environment variables first
    if (const char* env = std::getenv("HF_HOME")) {
        std::string path(env);
        if (!path.empty() && path.back() != '/') path += '/';
        return path + "hub";
    }
    if (const char* env = std::getenv("HUGGINGFACE_HUB_CACHE")) {
        return std::string(env);
    }

    // Default cache locations
#ifdef _WIN32
    if (const char* profile = std::getenv("USERPROFILE")) {
        return std::string(profile) + "\\\\.cache\\huggingface\\hub";
    }
#else
    if (const char* home = std::getenv("HOME")) {
        return std::string(home) + "/.cache/huggingface/hub";
    }
#endif

    return "";
}

std::string HfCacheResolver::repo_to_cache_dir(const std::string& repo_id) {
    // Convert "org/repo" to "models--org--repo"
    auto slash_pos = repo_id.find('/');
    if (slash_pos == std::string::npos) {
        throw std::runtime_error("Invalid HF repo ID: " + repo_id + " (expected format: org/repo)");
    }

    std::string org = repo_id.substr(0, slash_pos);
    std::string repo = repo_id.substr(slash_pos + 1);

    return "models--" + org + "--" + repo;
}

std::string HfCacheResolver::resolve_symlink(const std::string& symlink_path) {
    struct stat statbuf;
    if (lstat(symlink_path.c_str(), &statbuf) != 0) {
        return "";
    }

    if (S_ISLNK(statbuf.st_mode)) {
        // Read symlink target
        char target[4096];
        ssize_t len = readlink(symlink_path.c_str(), target, sizeof(target) - 1);
        if (len == -1) {
            return "";
        }
        target[len] = '\0';

        // Resolve relative symlink
        std::string base_dir = symlink_path;
        auto last_slash = base_dir.rfind('/');
        if (last_slash != std::string::npos) {
            base_dir = base_dir.substr(0, last_slash + 1);
        }

        std::string resolved = base_dir + target;

        // Normalize path (resolve .. and .)
        std::vector<std::string> parts;
        std::istringstream iss(resolved);
        std::string part;
        while (std::getline(iss, part, '/')) {
            if (part.empty() || part == ".") {
                continue;
            } else if (part == "..") {
                if (!parts.empty()) {
                    parts.pop_back();
                }
            } else {
                parts.push_back(part);
            }
        }

        std::string normalized;
        for (const auto& p : parts) {
            normalized += "/" + p;
        }
        if (normalized.empty()) normalized = "/";

        return normalized;
    }

    return symlink_path;
}

std::string HfCacheResolver::find_best_gguf(const std::string& snapshot_dir) {
    if (!std::filesystem::exists(snapshot_dir)) {
        return "";
    }

    std::string best_gguf;
    size_t best_size = 0;

    for (const auto& entry : std::filesystem::directory_iterator(snapshot_dir)) {
        if (entry.path().extension() == ".gguf") {
            std::string resolved = resolve_symlink(entry.path().string());
            if (!resolved.empty() && std::filesystem::exists(resolved)) {
                size_t size = std::filesystem::file_size(entry.path());
                if (size > best_size) {
                    best_size = size;
                    best_gguf = resolved;
                }
            }
        }
    }

    return best_gguf;
}

std::string HfCacheResolver::find_in_cache(const std::string& spec) {
    std::string cache_dir = get_cache_dir();
    if (cache_dir.empty()) {
        return "";
    }

    // Check if spec is already a file path
    if (std::filesystem::exists(spec)) {
        return spec;
    }

    // Parse spec: "org/repo" or "org/repo:filename.gguf"
    std::string repo_id;
    std::string filename;

    auto colon_pos = spec.find(':');
    if (colon_pos != std::string::npos) {
        repo_id = spec.substr(0, colon_pos);
        filename = spec.substr(colon_pos + 1);
    } else {
        repo_id = spec;
    }

    // Convert repo ID to cache directory
    std::string cache_repo_dir = repo_to_cache_dir(repo_id);
    std::string full_cache_dir = cache_dir + "/" + cache_repo_dir;

    if (!std::filesystem::exists(full_cache_dir)) {
        return "";
    }

    // Look in snapshots directory
    std::string snapshots_dir = full_cache_dir + "/snapshots";
    if (!std::filesystem::exists(snapshots_dir)) {
        return "";
    }

    for (const auto& entry : std::filesystem::directory_iterator(snapshots_dir)) {
        if (entry.is_directory()) {
            std::string snapshot_path = entry.path().string();

            if (!filename.empty()) {
                // Look for specific file
                std::string target_file = snapshot_path + "/" + filename;
                std::string resolved = resolve_symlink(target_file);
                if (!resolved.empty() && std::filesystem::exists(resolved)) {
                    return resolved;
                }
            } else {
                // Find best GGUF file
                std::string gguf = find_best_gguf(snapshot_path);
                if (!gguf.empty()) {
                    return gguf;
                }
            }
        }
    }

    return "";
}

std::vector<std::string> HfCacheResolver::list_cached_models() {
    std::vector<std::string> models;
    std::string cache_dir = get_cache_dir();
    if (cache_dir.empty()) {
        return models;
    }

    std::string hub_dir = cache_dir;
    if (!std::filesystem::exists(hub_dir)) {
        return models;
    }

    for (const auto& entry : std::filesystem::directory_iterator(hub_dir)) {
        if (entry.is_directory() && entry.path().filename().string().substr(0, 8) == "models--") {
            std::string dir_name = entry.path().filename().string();
            // Convert "models--org--repo" back to "org/repo"
            std::string repo_id = dir_name.substr(8); // Remove "models--"
            auto second_dash = repo_id.find("--");
            if (second_dash != std::string::npos) {
                repo_id = repo_id.substr(0, second_dash) + "/" + repo_id.substr(second_dash + 2);
            }
            models.push_back(repo_id);
        }
    }

    return models;
}

bool HfCacheResolver::is_valid_model_file(const std::string& filepath) {
    if (!std::filesystem::exists(filepath)) {
        return false;
    }

    std::string ext = filepath.substr(filepath.rfind('.'));
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return std::tolower(c); });

    return ext == ".gguf" || ext == ".safetensors" || ext == ".onnx" || ext == ".pt";
}

std::string HfCacheResolver::resolve(const std::string& spec) {
    // 1. Check if it's a direct file path
    if (std::filesystem::exists(spec) && is_valid_model_file(spec)) {
        return spec;
    }

    // 2. Check local HF cache
    std::string cached = find_in_cache(spec);
    if (!cached.empty()) {
        return cached;
    }

    // 3. Model not found
    throw std::runtime_error("Model not found: " + spec +
        ". Ensure the model is downloaded or check the repository ID format (org/repo).");
}

} // namespace mlx_engine
