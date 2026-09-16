#include "tekom/model/llama_model.h"
#include "tekom/ir/gguf_parser.h"
#include "tekom/ir/safetensors_parser.h"
#include "tekom/ir/model_loader.h"
#include "tekom/tokenizer/tokenizer.h"
#include <fstream>
#include <iostream>
#include <algorithm>
#include <cstring>

namespace tekom {

llama_model::llama_model(const llama_model_config& config)
    : config_(config) {
}

llama_model::~llama_model() {
    free();
}

void llama_model::load() {
    std::string ext;
    if (config_.model_path.size() >= 5) {
        ext = config_.model_path.substr(config_.model_path.size() - 5);
    }

    if (ext == ".gguf") {
        parse_gguf();
    } else if (ext == ".st" || ext == ".saf" || config_.model_path.find("safetensors") != std::string::npos) {
        parse_safetensors();
    } else {
        // Try model_loader for format detection
        auto graph = ModelLoader::load(config_.model_path);
        extract_metadata(graph->shape_bindings);
        for (auto& layer : graph->layers) {
            llama_tensor_info info;
            info.name = layer.name;
            info.shape = layer.weight_shape;
            info.quant = llama_quant_type::F32;
            info.dequantized_dtype = DType::FLOAT32;
            tensor_infos_[layer.name] = info;
            tensor_names_.push_back(layer.name);
            weight_data_[layer.name] = std::move(layer.weight_data);
        }
    }
}

void llama_model::parse_gguf() {
    auto gguf_meta = GgufParser::get_metadata(config_.model_path);
    // Convert string metadata to int64_t map for extract_metadata
    std::map<std::string, int64_t> int_meta;
    for (auto& [k, v] : gguf_meta) {
        try {
            int_meta[k] = std::stoll(v);
        } catch (...) {
            int_meta[k] = 0;
        }
    }
    extract_metadata(int_meta);

    auto tensor_names = GgufParser::list_tensors(config_.model_path);
    tensor_names_ = tensor_names;

    // Parse full GGUF for tensor data
    auto ir_graph = GgufParser::parse(config_.model_path);
    for (auto& layer : ir_graph.layers) {
        llama_tensor_info info;
        info.name = layer.name;
        info.shape = layer.weight_shape;
        // Preserve quantization type from GGUF parser
        // Note: Currently all weights are dequantized to FP32 by GgufParser,
        // so we default to F32. Future phases will preserve raw quantized data.
        info.quant = llama_quant_type::F32;
        info.dequantized_dtype = DType::FLOAT32;
        tensor_infos_[layer.name] = info;
        weight_data_[layer.name] = std::move(layer.weight_data);
    }
}

void llama_model::parse_safetensors() {
    auto ir_graph = ModelLoader::load(config_.model_path);
    extract_metadata(ir_graph->shape_bindings);

    for (auto& layer : ir_graph->layers) {
        llama_tensor_info info;
        info.name = layer.name;
        info.shape = layer.weight_shape;
        info.quant = llama_quant_type::F32;
        info.dequantized_dtype = DType::FLOAT32;
        tensor_infos_[layer.name] = info;
        tensor_names_.push_back(layer.name);
        weight_data_[layer.name] = std::move(layer.weight_data);
    }
}

void llama_model::extract_metadata(const std::map<std::string, int64_t>& meta_map) {
    // Convert int64_t map to string map for compatibility
    std::map<std::string, std::string> str_meta;
    for (auto& [k, v] : meta_map) {
        str_meta[k] = std::to_string(v);
    }

    auto get_str = [&](const std::string& key, const std::string& def = "") -> std::string {
        auto it = str_meta.find(key);
        return (it != str_meta.end()) ? it->second : def;
    };

    auto get_int = [&](const std::string& key, int32_t def = 0) -> int32_t {
        auto it = str_meta.find(key);
        if (it != str_meta.end()) {
            try { return std::stoi(it->second); } catch (...) {}
        }
        return def;
    };

    auto get_float = [&](const std::string& key, float def = 0.0f) -> float {
        auto it = str_meta.find(key);
        if (it != str_meta.end()) {
            try { return std::stof(it->second); } catch (...) {}
        }
        return def;
    };

    meta_.name = get_str("general.name", "unknown");
    meta_.architecture = get_str("general.architecture", "unknown");
    meta_.arch_id = detect_architecture(meta_.architecture);
    meta_.n_vocab = get_int("vocab.size", 0);
    meta_.n_ctx_train = get_int("context_length", config_.ctx_size);
    meta_.n_embd = get_int("embedding_length", 0);
    meta_.n_layer = get_int("block_count", 0);
    meta_.n_head = get_int("attention.head_count", 0);
    meta_.n_head_kv = get_int("attention.head_count_kv", meta_.n_head);
    meta_.n_ff = get_int("feed_forward_length", 0);
    meta_.freq_base = get_float("rope.freq_base", config_.rope_freq_base);
    meta_.freq_scale = get_float("rope.freq_scale", config_.rope_freq_scale);

    // RoPE scaling
    std::string rope_scaling = get_str("rope.scaling.type", "");
    if (rope_scaling == "yarn") {
        meta_.rope_scaling_type = true;
        meta_.rope_scaling_yarn_ext_factor = get_float("rope.scaling.yarn_ext_factor", config_.yarn_ext_factor);
        meta_.rope_scaling_yarn_attn_factor = get_float("rope.scaling.yarn_attn_factor", config_.yarn_attn_factor);
        meta_.rope_scaling_yarn_beta_fast = get_float("rope.scaling.yarn_beta_fast", config_.yarn_beta_fast);
        meta_.rope_scaling_yarn_beta_slow = get_float("rope.scaling.yarn_beta_slow", config_.yarn_beta_slow);
        meta_.rope_scaling_orig_ctx = get_int("rope.scaling.original_context_length", 0);
    } else if (rope_scaling == "linear") {
        meta_.rope_scaling_type = false;
    }

    meta_.tokenizer_model = get_str("tokenizer.ggml.model", "");
    meta_.tokenizer_pre = {};
    std::string pre = get_str("tokenizer.ggml.pre", "");
    if (!pre.empty()) {
        meta_.tokenizer_pre.push_back(pre);
    }
}

llama_arch llama_model::detect_architecture(const std::string& arch) const {
    if (arch == "llama") return llama_arch::LLAMA;
    if (arch == "falcon") return llama_arch::FALCON;
    if (arch == "baichuan") return llama_arch::BAICHUAN;
    if (arch == "grok") return llama_arch::GROK;
    if (arch == "gpt2") return llama_arch::GPT2;
    if (arch == "gptj") return llama_arch::GPTJ;
    if (arch == "gpt_bigcode") return llama_arch::GPT_BIGCODE;
    if (arch == "mpt") return llama_arch::MPT;
    if (arch == "bloom") return llama_arch::BLOOM;
    if (arch == "stablelm") return llama_arch::STABLELM;
    if (arch == "phi-2") return llama_arch::PHI2;
    if (arch == "phi-3") return llama_arch::PHI3;
    if (arch == "qwen2") return llama_arch::QWEN2;
    if (arch == "qwen2_mos") return llama_arch::QWEN2MOS;
    if (arch == "ernie4_5") return llama_arch::ERNIE4_5;
    if (arch == "platero") return llama_arch::PLATERO;
    if (arch == "mistral") return llama_arch::MISTRAL;
    if (arch == "cosmo") return llama_arch::COSMO;
    if (arch == "cohere") return llama_arch::COHERE;
    if (arch == "deepseek2") return llama_arch::DEEPSEEK2;
    return llama_arch::OTHER;
}

const llama_tensor_info* llama_model::get_tensor_info(const std::string& name) const {
    auto it = tensor_infos_.find(name);
    if (it != tensor_infos_.end()) {
        return &it->second;
    }
    return nullptr;
}

const std::vector<float>* llama_model::get_weight(const std::string& name) const {
    auto it = weight_data_.find(name);
    if (it != weight_data_.end()) {
        return &it->second;
    }
    return nullptr;
}

std::vector<std::string> llama_model::tensor_names() const {
    return tensor_names_;
}

const std::vector<float>* llama_model::get_weight_data(const std::string& name) const {
    auto it = weight_data_.find(name);
    if (it != weight_data_.end()) {
        return &it->second;
    }
    return nullptr;
}

void llama_model::free() {
    weight_data_.clear();
    tensor_infos_.clear();
    tensor_names_.clear();
}

void llama_model::inject_weights(
    const std::map<std::string, std::pair<std::vector<int64_t>, std::vector<float>>>& weights)
{
    for (auto& [name, val] : weights) {
        auto& [shape, data] = val;

        llama_tensor_info info;
        info.name = name;
        info.shape = shape;
        info.quant = llama_quant_type::F32;
        info.dequantized_dtype = DType::FLOAT32;
        tensor_infos_[name] = info;
        tensor_names_.push_back(name);
        weight_data_[name] = std::move(data);
    }
}

void llama_model::set_weight_data(const std::string& name, const std::vector<int64_t>& shape,
                                  const std::vector<float>& data) {
    auto it = tensor_infos_.find(name);
    if (it == tensor_infos_.end()) {
        llama_tensor_info info;
        info.name = name;
        info.shape = shape;
        info.quant = llama_quant_type::F32;
        info.dequantized_dtype = DType::FLOAT32;
        tensor_infos_[name] = info;
        tensor_names_.push_back(name);
    } else {
        it->second.shape = shape;
    }
    weight_data_[name] = data;
}

bool llama_model::set_tensor_quant(const std::string& name, llama_quant_type quant) {
    auto it = tensor_infos_.find(name);
    if (it == tensor_infos_.end()) {
        return false;
    }
    it->second.quant = quant;
    return true;
}

bool llama_model::load_tokenizer(const std::string& model_path) {
    // Find tokenizer file in the same directory as the model
    std::string tokenizer_path = ModelLoader::find_tokenizer_file(model_path);

    if (tokenizer_path.empty()) {
        std::cerr << "[llama_model] No tokenizer file found for model: " << model_path << std::endl;
        return false;
    }

    std::cout << "[llama_model] Loading tokenizer from: " << tokenizer_path << std::endl;

    try {
        tokenizer_ = Tokenizer::from_file(tokenizer_path);
        tokenizer_vocab_size_ = static_cast<int32_t>(tokenizer_->vocab_size());
        std::cout << "[llama_model] Tokenizer loaded successfully. Vocab size: " << tokenizer_vocab_size_ << std::endl;
        return true;
    } catch (const std::exception& e) {
        std::cerr << "[llama_model] Failed to load tokenizer: " << e.what() << std::endl;
        return false;
    }
}

} // namespace tekom
