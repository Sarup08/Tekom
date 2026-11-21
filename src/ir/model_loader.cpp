#include "tekom/ir/model_loader.h"
#include "tekom/ir/hf_cache_resolver.h"
#include "tekom/ir/onnx_parser.h"
#include "tekom/ir/gguf_parser.h"
#include "tekom/ir/safetensors_parser.h"
#include <algorithm>
#include <cctype>
#include <fstream>
#include <stdexcept>

namespace tekom {

std::string ModelLoader::detect_format(const std::string& filepath) {
    // Get just the filename part (after last /)
    auto last_slash = filepath.rfind('/');
    std::string filename = (last_slash != std::string::npos) ? filepath.substr(last_slash + 1) : filepath;

    auto pos = filename.rfind('.');
    if (pos != std::string::npos && pos < filename.size() - 1) {
        // Check if this looks like a real extension (not part of a path like .cache)
        std::string ext = filename.substr(pos);
        std::transform(ext.begin(), ext.end(), ext.begin(),
                       [](unsigned char c) { return std::tolower(c); });

        // Valid model extensions
        if (ext == ".gguf" || ext == ".safetensors" || ext == ".onnx" || ext == ".pt") {
            return ext;
        }
    }

    // No valid extension — detect by magic bytes
    std::ifstream file(filepath, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open model file: " + filepath);
    }

    char magic[4];
    file.read(magic, 4);
    if (file.gcount() != 4) {
        throw std::runtime_error("Cannot read magic bytes from: " + filepath);
    }

    if (magic[0] == 'G' && magic[1] == 'G' && magic[2] == 'U' && magic[3] == 'F') {
        return ".gguf";
    }

    throw std::runtime_error("Cannot detect model format for: " + filepath +
        " (no valid extension and unsupported magic bytes)");
}

std::string ModelLoader::resolve_path(const std::string& spec) {
    // Strip hf:// prefix if present
    std::string spec_to_resolve = spec;
    if (spec_to_resolve.substr(0, 5) == "hf://") {
        spec_to_resolve = spec_to_resolve.substr(5);
    }

    // Try to resolve via HF cache resolver
    try {
        return HfCacheResolver::resolve(spec_to_resolve);
    } catch (...) {
        // If HF resolution fails, check if it's a direct file path
        if (std::filesystem::exists(spec_to_resolve)) {
            return spec_to_resolve;
        }
        throw;
    }
}

std::unique_ptr<IRGraph> ModelLoader::load(const std::string& filepath,
                                             std::shared_ptr<IMemoryAllocator> /*allocator*/) {
    // Resolve the path first (handles HF repo specs)
    std::string resolved_path = resolve_path(filepath);

    std::string format = detect_format(resolved_path);

    if (format == ".onnx") {
        auto graph = OnnxParser::parse(resolved_path);
        return std::make_unique<IRGraph>(std::move(graph));
    } else if (format == ".gguf") {
        // Split models: merge the shard set into one graph (a single file
        // resolves to itself — GgufParser::resolve_shards).
        auto graph = GgufParser::parse_shards(resolved_path);
        return std::make_unique<IRGraph>(std::move(graph));
    } else if (format == ".safetensors" || format == ".pt") {
        auto graph = SafetensorsParser::parse(resolved_path);
        return std::make_unique<IRGraph>(std::move(graph));
    } else {
        throw std::runtime_error("Unsupported model format: " + format +
                                  ". Supported: .onnx, .gguf, .safetensors, .pt");
    }
}

std::vector<std::string> ModelLoader::supported_extensions() {
    return {".onnx", ".gguf", ".safetensors", ".pt"};
}

std::string ModelLoader::find_tokenizer_file(const std::string& model_path) {
    // Get the directory of the model file
    auto last_slash = model_path.rfind('/');
    std::string dir = (last_slash != std::string::npos) ? model_path.substr(0, last_slash + 1) : "./";

    // Standard tokenizer filenames to search for
    const char* tokenizer_filenames[] = {
        "tokenizer.json",
        "vocab.json",
        "tokenizer.model"
    };

    for (const char* filename : tokenizer_filenames) {
        std::string candidate = dir + filename;
        std::ifstream test(candidate);
        if (test.good()) {
            return candidate;
        }
    }

    return "";
}

} // namespace tekom
