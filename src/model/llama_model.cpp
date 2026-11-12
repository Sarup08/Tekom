#include "tekom/model/llama_model.h"
#include "tekom/ir/gguf_parser.h"
#include "tekom/ir/safetensors_parser.h"
#include "tekom/ir/model_loader.h"
#include "tekom/tokenizer/tokenizer.h"
#include <fstream>
#include <iostream>
#include <algorithm>
#include <cstring>
#include <cstdint>
#include <stdexcept>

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
        std::map<std::string, std::string> str_meta;
        for (auto& [k, v] : graph->shape_bindings) str_meta[k] = std::to_string(v);
        extract_metadata(str_meta);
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
    // The GGUF parser stores every metadata value (scalars as formatted
    // strings, strings verbatim, arrays as JSON-like lists) so both the arch
    // name and numeric hyperparameters survive (F8a).
    auto gguf_meta = GgufParser::get_metadata(config_.model_path);
    extract_metadata(gguf_meta);

    auto tensor_names = GgufParser::list_tensors(config_.model_path);
    tensor_names_ = tensor_names;

    // Parse full GGUF for tensor data
    auto ir_graph = GgufParser::parse(config_.model_path);
    for (auto& layer : ir_graph.layers) {
        llama_tensor_info info;
        info.name = layer.name;
        info.shape = layer.weight_shape;
        info.quant = static_cast<llama_quant_type>(
            static_cast<uint8_t>(layer.quant));
        info.raw_data = layer.raw_data;
        info.dequantized_dtype = DType::FLOAT32;
        tensor_infos_[layer.name] = info;
        weight_data_[layer.name] = std::move(layer.weight_data);
    }

    // Derive n_vocab / n_embd from the embedding tensor when metadata omits
    // them (e.g. the "qwen35" Ornith file has no vocab key). GGUF shapes are
    // innermost-first: token_embd is [n_embd, n_vocab], so dims[1] is the
    // vocabulary and dims[0] the embedding dimension.
    const llama_tensor_info* emb = get_tensor_info("token_embd.weight");
    if (emb && emb->shape.size() == 2) {
        // Dims are untrusted i64s from the file; out-of-range values would
        // wrap in the int32 casts below.
        if (emb->shape[0] <= 0 || emb->shape[1] <= 0 ||
            emb->shape[0] > INT32_MAX || emb->shape[1] > INT32_MAX) {
            throw std::runtime_error("GGUF: token_embd dimensions out of range: " +
                std::to_string(emb->shape[0]) + "x" + std::to_string(emb->shape[1]));
        }
        if (meta_.n_vocab <= 0) meta_.n_vocab = static_cast<int32_t>(emb->shape[1]);
        if (meta_.n_embd <= 0)  meta_.n_embd  = static_cast<int32_t>(emb->shape[0]);
    }

    // Validate the declared vocabulary against the actual LM-head geometry.
    // The sampler indexes logits[0..n_vocab) on the first request and the
    // logits row is as wide as the output projection (output.weight, or the
    // tied token_embd), so a file whose vocab.size metadata overshoots the
    // tensor dims would read out of bounds, or resize to multi-GB and
    // terminate, on the first request. Fail at load instead (audit B2).
    const llama_tensor_info* lm_head = get_tensor_info("output.weight");
    if (!lm_head || lm_head->shape.size() != 2) lm_head = emb;
    if (lm_head && lm_head->shape.size() == 2 && meta_.n_vocab > 0) {
        if (lm_head->shape[1] <= 0 || lm_head->shape[1] > INT32_MAX) {
            throw std::runtime_error("GGUF: LM head vocabulary dimension out of range");
        }
        if (meta_.n_vocab > static_cast<int32_t>(lm_head->shape[1])) {
            throw std::runtime_error("GGUF: vocab.size (" +
                std::to_string(meta_.n_vocab) + ") exceeds LM head row count (" +
                std::to_string(lm_head->shape[1]) + ")");
        }
    }
}

void llama_model::parse_safetensors() {
    auto ir_graph = ModelLoader::load(config_.model_path);
    std::map<std::string, std::string> str_meta;
    for (auto& [k, v] : ir_graph->shape_bindings) str_meta[k] = std::to_string(v);
    extract_metadata(str_meta);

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

void llama_model::extract_metadata(const std::map<std::string, std::string>& meta) {
    // Arch-prefixed alias lookup: real GGUF files store every hyperparameter
    // under the architecture-prefixed key only (e.g. "lfm2.block_count",
    // "qwen35.embedding_length").  For each field we try the prefixed form
    // first, then the bare key, then a small set of llama.cpp / HuggingFace
    // aliases.  This is the F8b fix.
    const std::string arch =
        (meta.count("general.architecture") ? meta.at("general.architecture") : "");

    // lookup(key_aliases...) -> first match among {arch}.{alias}, {alias}
    auto lookup = [&](std::initializer_list<const char*> aliases)
        -> const std::string* {
        for (const char* a : aliases) {
            if (!arch.empty()) {
                std::string pk = arch + "." + a;
                auto it = meta.find(pk);
                if (it != meta.end()) return &it->second;
            }
            auto it = meta.find(a);
            if (it != meta.end()) return &it->second;
        }
        return nullptr;
    };

    // Scalar extraction helpers (operate on a resolved string value).
    auto to_int = [](const std::string& s, int32_t def = 0) -> int32_t {
        // Handle "[8,8,8,...]" array form: return the first element (all
        // blocks of a uniform model have the same value; a mixed array like
        // LFM2.5's [0,0,8,...] is scalarized to the max, with a warning).
        if (s[0] == '[') {
            int32_t mx = 0, last = 0;
            bool any = false;
            int start = 1;
            for (size_t i = 1; i <= s.size(); ++i) {
                if (i == s.size() || s[i] == ',') {
                    try { last = std::stoi(s.substr(start, i - start)); any = true; }
                    catch (...) { last = 0; }
                    mx = std::max(mx, last);
                    start = i + 1;
                }
            }
            if (any && mx > 0 && mx != last) {
                // Mixed values: not all blocks are identical.  We take the
                // max so the KV cache is sized for the largest block; blocks
                // with fewer KV heads (or zero, i.e. SSM-only) will produce
                // degraded output.
                std::cerr << "[llama_model] WARNING: per-block array " << s
                          << " scalarized to max=" << mx
                          << " (per-block GQA / SSM not fully supported)\n";
            }
            return any ? mx : def;
        }
        try { return std::stoi(s); } catch (...) { return def; }
    };

    auto to_float = [](const std::string& s, float def = 0.0f) -> float {
        if (s[0] == '[') {
            // Array of floats: take the first element.
            size_t end = s.find_first_of(",]");
            if (end != std::string::npos) {
                try { return std::stof(s.substr(1, end - 1)); } catch (...) {}
            }
            return def;
        }
        try { return std::stof(s); } catch (...) { return def; }
    };

    auto get_str  = [&](std::initializer_list<const char*> aliases,
                        const std::string& def = "") -> std::string {
        auto v = lookup(aliases);
        return v ? *v : def;
    };
    auto get_int  = [&](std::initializer_list<const char*> aliases,
                        int32_t def = 0) -> int32_t {
        auto v = lookup(aliases);
        return v ? to_int(*v, def) : def;
    };
    auto get_float = [&](std::initializer_list<const char*> aliases,
                         float def = 0.0f) -> float {
        auto v = lookup(aliases);
        return v ? to_float(*v, def) : def;
    };

    // ── Identity ──────────────────────────────────────────────────────
    meta_.name = get_str({"general.name"}, "unknown");
    meta_.architecture = get_str({"general.architecture"}, "unknown");
    meta_.arch_id = detect_architecture(meta_.architecture);

    // ── Dimensions (arch-prefixed first, then bare, then HF aliases) ─
    meta_.n_vocab = get_int({"vocab.size", "vocab_size"}, 0);
    meta_.n_ctx_train = get_int({"context_length", "max_position_embeddings"},
                                config_.ctx_size);
    meta_.n_embd = get_int({"embedding_length", "hidden_size"}, 0);
    meta_.n_layer = get_int({"block_count", "n_layer", "num_hidden_layers"}, 0);
    meta_.n_head = get_int({"attention.head_count", "n_head", "num_attention_heads"}, 0);
    meta_.n_head_kv = get_int({"attention.head_count_kv", "n_head_kv",
                               "num_key_value_heads"},
                              meta_.n_head);
    meta_.n_ff = get_int({"feed_forward_length", "intermediate_size"}, 0);
    // LayerNorm epsilon (GPT-2 stores attention.layer_norm_epsilon = 1e-5).
    // RMS-only archs omit the key; the default keeps them unchanged.
    meta_.norm_eps = get_float({"attention.layer_norm_eps",
                                "attention.layer_norm_epsilon", "layer_norm_eps"},
                               1e-6f);

    // ── RoPE ──────────────────────────────────────────────────────────
    meta_.freq_base = get_float({"rope.freq_base", "rope_theta", "rope_base"},
                                config_.rope_freq_base);
    meta_.freq_scale = get_float({"rope.freq_scale"}, config_.rope_freq_scale);

    // ── RoPE scaling (YaRN / linear) ─────────────────────────────────
    std::string rope_scaling = get_str({"rope_scaling.type", "rope.scaling.type"}, "");
    if (rope_scaling == "yarn") {
        meta_.rope_scaling_type = true;
        meta_.rope_scaling_yarn_ext_factor =
            get_float({"rope_scaling.yarn_ext_factor", "rope.scaling.yarn_ext_factor"},
                      config_.yarn_ext_factor);
        meta_.rope_scaling_yarn_attn_factor =
            get_float({"rope_scaling.yarn_attn_factor", "rope.scaling.yarn_attn_factor"},
                      config_.yarn_attn_factor);
        meta_.rope_scaling_yarn_beta_fast =
            get_float({"rope_scaling.yarn_beta_fast", "rope.scaling.yarn_beta_fast"},
                      config_.yarn_beta_fast);
        meta_.rope_scaling_yarn_beta_slow =
            get_float({"rope_scaling.yarn_beta_slow", "rope.scaling.yarn_beta_slow"},
                      config_.yarn_beta_slow);
        meta_.rope_scaling_orig_ctx =
            get_int({"rope_scaling.original_ctx", "rope.scaling.original_context_length"}, 0);
    } else if (rope_scaling == "linear") {
        meta_.rope_scaling_type = false;
    }

    // ── Tokenizer ─────────────────────────────────────────────────────
    meta_.tokenizer_model = get_str({"tokenizer.ggml.model", "tokenizer.model"}, "");
    meta_.tokenizer_pre = {};
    std::string pre = get_str({"tokenizer.ggml.pre", "tokenizer.pre"}, "");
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
    if (arch == "lfm2") return llama_arch::LFM2;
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

void llama_model::release_tensor(const std::string& name) {
    auto it = weight_data_.find(name);
    if (it != weight_data_.end()) {
        std::vector<float>().swap(it->second);
    }
    auto info = tensor_infos_.find(name);
    if (info != tensor_infos_.end()) {
        std::vector<uint8_t>().swap(info->second.raw_data);
    }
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
        // No sidecar: fall back to the tokenizer embedded in the GGUF
        // (tokenizer.ggml.* metadata).
        const bool is_gguf = model_path.size() > 5 &&
            model_path.compare(model_path.size() - 5, 5, ".gguf") == 0;
        if (is_gguf) {
            try {
                tokenizer_ = Tokenizer::from_gguf_file(model_path);
                tokenizer_vocab_size_ =
                    static_cast<int32_t>(tokenizer_->vocab_size());
                std::cout << "[llama_model] No tokenizer sidecar; using "
                             "GGUF-embedded tokenizer. Vocab size: "
                          << tokenizer_vocab_size_ << std::endl;
                return true;
            } catch (const std::exception& e) {
                std::cerr << "[llama_model] Failed to build embedded "
                             "tokenizer: "
                          << e.what() << std::endl;
                return false;
            }
        }
        std::cerr << "[llama_model] No tokenizer file found for model: "
                  << model_path << std::endl;
        return false;
    }

    std::cout << "[llama_model] Loading tokenizer from: " << tokenizer_path << std::endl;

    try {
        // GGUF hints (tokenizer.ggml.pre / .model): informational for the
        // sidecar path (schema auto-detection decides); tiktoken files load
        // as plain byte-level BPE with byte_fallback=false.
        tokenizer_ = Tokenizer::from_file(tokenizer_path, meta_.tokenizer_pre,
                                          meta_.tokenizer_model);
        tokenizer_vocab_size_ = static_cast<int32_t>(tokenizer_->vocab_size());
        std::cout << "[llama_model] Tokenizer loaded successfully. Vocab size: " << tokenizer_vocab_size_ << std::endl;
        return true;
    } catch (const std::exception& e) {
        std::cerr << "[llama_model] Failed to load tokenizer: " << e.what() << std::endl;
        return false;
    }
}

void llama_model::set_tokenizer(std::unique_ptr<ITokenizer> tokenizer) {
    tokenizer_ = std::move(tokenizer);
    tokenizer_vocab_size_ =
        tokenizer_ ? static_cast<int32_t>(tokenizer_->vocab_size()) : 0;
}

} // namespace tekom
