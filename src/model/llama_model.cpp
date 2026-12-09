#include "tekom/model/llama_model.h"
#include "tekom/ir/gguf_parser.h"
#include "tekom/ir/safetensors_parser.h"
#include "tekom/ir/model_loader.h"
#include "tekom/tokenizer/tokenizer.h"
#include "tekom/tokenizer/json_parser.h"
#include "tekom/core/quant_block.h"
#include <fstream>
#include <iostream>
#include <algorithm>
#include <cstring>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <stdexcept>

namespace tekom {


static bool is_zero_copy_enabled() {
    const char* env = std::getenv("TEKOM_ZERO_COPY_WEIGHTS");
    return env != nullptr && (std::strcmp(env, "1") == 0 || std::strcmp(env, "true") == 0);
}

llama_model::llama_model(const llama_model_config& config)
    : config_(config) {
}

llama_model::~llama_model() {
    free();
}

namespace {

// Sibling tokenizer_config.json (HF convention): the no-sidecar path uses the
// GGUF metadata's embedded chat template; a file-based tokenizer fallback reads
// the sibling config. Returns "" when the sibling is missing or holds no
// template — never throws (this is a best-effort metadata read).
std::string sidecar_chat_template(const std::string& model_path) {
    const size_t slash = model_path.rfind('/');
    const std::string dir = (slash == std::string::npos) ? "./" : model_path.substr(0, slash + 1);
    const std::string path = dir + "tokenizer_config.json";
    std::ifstream in(path);
    if (!in.is_open()) return "";
    std::ostringstream ss;
    ss << in.rdbuf();
    try {
        const auto json = JsonParser::parse(ss.str());
        if (json["chat_template"].is_string()) {
            return json["chat_template"].as_string();
        }
    } catch (const std::exception&) {
        // A malformed sibling is not fatal — the embedded template (or the
        // server fallback) still works.
    }
    return "";
}

}  // namespace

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

    // Chat template fallback: a sibling tokenizer_config.json (HF convention)
    // when the embedded metadata carries none. GGUF's embedded template wins.
    if (meta_.chat_template.empty()) {
        meta_.chat_template = sidecar_chat_template(config_.model_path);
    }

    // B5: apply the configured LoRA adapter (if any) to the loaded weights.
    if (!config_.lora_path.empty()) apply_lora();
}

void llama_model::parse_gguf() {
    // The GGUF parser stores every metadata value (scalars as formatted
    // strings, strings verbatim, arrays as JSON-like lists) so both the arch
    // name and numeric hyperparameters survive (F8a).
    //
    // Split models ship as a shard set: shard 1 carries the metadata (often
    // metadata-only, 0 tensors), each later shard lists only its own tensors
    // (see GgufParser::resolve_shards). Single files resolve to themselves,
    // so this is one code path for both. Any shard of the set is a valid
    // entry point.
    const std::vector<std::string> shards = GgufParser::resolve_shards(config_.model_path);
    std::map<std::string, std::string> gguf_meta = GgufParser::get_metadata(shards.front());
    for (size_t s = 1; s < shards.size(); ++s) {
        for (auto& [key, value] : GgufParser::get_metadata(shards[s])) {
            gguf_meta.emplace(key, value);  // shard 1 wins on conflicts
        }
    }
    extract_metadata(gguf_meta);

    // Parse full GGUF for tensor data (all shards merged, file order kept).
    // Opt-in zero-copy path: keep the mmap alive and borrow the raw bytes
    // instead of copying them into host RAM (memory-constrained machines).
    // Default (unset) is the eager path, byte-identical.
    const bool zero_copy = config_.zero_copy || is_zero_copy_enabled();
    auto ir_graph = GgufParser::parse_shards(config_.model_path, zero_copy);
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
        tensor_names_.push_back(layer.name);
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

// Types quantize_block can re-encode (its documented support list, minus FP32
// which needs no re-encoding). Anything else (Q4_K, IQ*, TQ*, MX/NVFP4, ...)
// is rejected below rather than silently left stale.
static bool lora_requantizable(QuantType q) {
    return q == QuantType::F16 || q == QuantType::BF16 || q == QuantType::Q4_0 ||
           q == QuantType::Q4_1 || q == QuantType::Q5_0 || q == QuantType::Q5_1 ||
           q == QuantType::Q8_0;
}

void llama_model::apply_lora() {
    const std::string& path = config_.lora_path;

    auto meta = GgufParser::get_metadata(path);
    if (meta.count("adapter.type") && meta.at("adapter.type") != "lora") {
        throw std::runtime_error("LoRA: " + path +
            " is not a LoRA adapter (adapter.type != \"lora\")");
    }
    // adapter.lora.alpha is an optional f32 (metadata arrives as a string);
    // 0 = absent.
    float alpha = 0.0f;
    if (meta.count("adapter.lora.alpha")) {
        try {
            alpha = std::stof(meta.at("adapter.lora.alpha"));
        } catch (...) {
            throw std::runtime_error("LoRA: malformed adapter.lora.alpha in " + path);
        }
    }

    auto graph = GgufParser::parse(path);

    // Pair <base>.lora_a / <base>.lora_b tensors (llama.cpp adapter
    // convention; the base name is the adapter tensor name minus the suffix).
    struct LoRAPair { std::optional<size_t> a, b; };
    std::map<std::string, LoRAPair> pairs;
    for (size_t i = 0; i < graph.layers.size(); ++i) {
        const std::string& name = graph.layers[i].name;
        bool is_a = name.size() > 7 && name.compare(name.size() - 7, 7, ".lora_a") == 0;
        bool is_b = name.size() > 7 && name.compare(name.size() - 7, 7, ".lora_b") == 0;
        if (!is_a && !is_b) continue;
        LoRAPair& p = pairs[name.substr(0, name.size() - 7)];
        std::optional<size_t>* slot = is_a ? &p.a : &p.b;
        if (slot->has_value()) {
            throw std::runtime_error("LoRA: duplicate " +
                std::string(is_a ? ".lora_a" : ".lora_b") + " tensor for " +
                name.substr(0, name.size() - 7));
        }
        *slot = i;
    }
    if (pairs.empty()) {
        throw std::runtime_error("LoRA: " + path + " contains no .lora_a/.lora_b tensors");
    }

    const float adapter_scale =
        config_.lora_scales.count(path) ? config_.lora_scales.at(path) : 1.0f;
    size_t applied = 0;
    for (auto& [base, p] : pairs) {
        if (!p.a || !p.b) {
            throw std::runtime_error("LoRA: adapter tensor pair for " + base + " is incomplete (" +
                (p.a ? "missing .lora_b" : "missing .lora_a") + ")");
        }
        const auto& a = graph.layers[*p.a];
        const auto& b = graph.layers[*p.b];
        if (a.weight_data.empty() || b.weight_data.empty()) {
            throw std::runtime_error("LoRA: adapter tensor for " + base +
                " uses a quantization type this parser cannot dequantize");
        }
        auto wit = weight_data_.find(base);
        if (wit == weight_data_.end()) {
            throw std::runtime_error("LoRA: adapter targets unknown base tensor " + base);
        }
        auto iit = tensor_infos_.find(base);
        if (iit == tensor_infos_.end()) {
            throw std::runtime_error("LoRA: base tensor " + base + " has no recorded shape");
        }
        const std::vector<int64_t>& wshape = iit->second.shape;
        if (wshape.size() != 2 || a.weight_shape.size() != 2 || b.weight_shape.size() != 2) {
            throw std::runtime_error("LoRA: " + base + " and its adapter tensors must be 2-D");
        }
        // GGUF shapes are innermost-first: the base weight [inner, outer] is
        // row-major [outer, inner] = [R, C].
        const int64_t R = wshape[1];
        const int64_t C = wshape[0];
        if (R <= 0 || C <= 0) {
            throw std::runtime_error("LoRA: " + base + " has invalid dimensions");
        }
        const size_t nelem = static_cast<size_t>(R) * static_cast<size_t>(C);

        // Quantized tensors are stored raw-only (no FP32 copy — the
        // 4x-FP32-memory fix), so dequantize on demand before folding.
        const QuantType qt0 =
            static_cast<QuantType>(static_cast<uint8_t>(iit->second.quant));
        if (wit->second.empty() && !iit->second.raw_data.empty()) {
            if (!can_dequant(qt0)) {
                throw std::runtime_error("LoRA: cannot dequantize " + base + " (quant type " +
                    std::to_string(static_cast<int>(qt0)) + ")");
            }
            const QuantLayout L0 = quant_layout(qt0);
            if (L0.qk <= 0 || nelem % static_cast<size_t>(L0.qk) != 0) {
                throw std::runtime_error("LoRA: " + base +
                    " element count is not a multiple of its quant block size");
            }
            wit->second.resize(nelem);
            for (size_t blk = 0; blk < nelem / static_cast<size_t>(L0.qk); ++blk) {
                for (int i = 0; i < L0.qk; ++i) {
                    wit->second[blk * static_cast<size_t>(L0.qk) + static_cast<size_t>(i)] =
                        dequant_element(qt0,
                                        iit->second.raw_data.data() +
                                            blk * static_cast<size_t>(L0.block_bytes),
                                        i);
                }
            }
        }
        if (wit->second.size() != nelem) {
            throw std::runtime_error("LoRA: " + base + " weight size does not match its shape");
        }
        // Rank = the innermost dim of A (A's GGUF shape is [r, ...] in both
        // orientations); it is the OTHER dim of B, so the rank check is part
        // of the orientation match below.
        const int64_t r = a.weight_shape[0];
        if (r <= 0) {
            throw std::runtime_error("LoRA: invalid rank in the " + base + " adapter pair");
        }

        // s = per-adapter scale, times alpha/rank when the adapter carries an
        // alpha (llama.cpp llama_adapter_lora::get_scale).
        float s = adapter_scale;
        if (alpha != 0.0f) s *= alpha / static_cast<float>(r);

        // A/B are row-major [shape[1], shape[0]]:
        //   linear target: A [in, r] (GGUF [r, C]), B [out, r] (GGUF [R, r])
        //   embedding:     A [n_vocab, r] (GGUF [r, R]), B [n_embd, r] (GGUF [r, C])
        const float* A = a.weight_data.data();
        const float* B = b.weight_data.data();
        float* W = wit->second.data();
        const bool linear = a.weight_shape[1] == C && b.weight_shape[0] == R &&
                            b.weight_shape[1] == r;
        const bool emb = a.weight_shape[1] == R && b.weight_shape[0] == r &&
                         b.weight_shape[1] == C;
        if (linear) {
            // W'[o][i] += s * sum_j B[j][o] * A[i][j]  (= s * (B^T A^T) in
            // row-major, matching llama.cpp's W@x + s * B@(A@x)).
            for (int64_t o = 0; o < R; ++o)
                for (int64_t i = 0; i < C; ++i) {
                    float acc = 0.0f;
                    for (int64_t j = 0; j < r; ++j) acc += B[j * R + o] * A[i * r + j];
                    W[o * C + i] += s * acc;
                }
        } else if (emb) {
            // E'[t][e] += s * sum_j A[t][j] * B[e][j]
            for (int64_t t = 0; t < R; ++t)
                for (int64_t e = 0; e < C; ++e) {
                    float acc = 0.0f;
                    for (int64_t j = 0; j < r; ++j) acc += A[t * r + j] * B[e * r + j];
                    W[t * C + e] += s * acc;
                }
        } else {
            throw std::runtime_error("LoRA: adapter shapes for " + base +
                " do not match the base tensor dimensions");
        }

        // The device keeps non-F32 tensors as raw quantized bytes only (the
        // 4x-FP32-memory fix), so the folded FP32 must be re-quantized or the
        // update never reaches the kernels.
        if (qt0 != QuantType::FP32) {
            if (!lora_requantizable(qt0)) {
                throw std::runtime_error("LoRA: cannot re-quantize " + base + " (quant type " +
                    std::to_string(static_cast<int>(qt0)) +
                    " has no re-encoder; supported: F16/BF16/Q4_0/Q4_1/Q5_0/Q5_1/Q8_0)");
            }
            const QuantLayout L = quant_layout(qt0);
            if (L.qk <= 0 || nelem % static_cast<size_t>(L.qk) != 0) {
                throw std::runtime_error("LoRA: " + base +
                    " element count is not a multiple of its quant block size");
            }
            std::vector<uint8_t> raw(nelem / static_cast<size_t>(L.qk) *
                                     static_cast<size_t>(L.block_bytes));
            for (size_t blk = 0; blk < nelem / static_cast<size_t>(L.qk); ++blk) {
                quantize_block(qt0, W + blk * static_cast<size_t>(L.qk),
                               raw.data() + blk * static_cast<size_t>(L.block_bytes));
            }
            iit->second.raw_data = std::move(raw);
        }
        ++applied;
    }
    std::cout << "[llama_model] LoRA: applied " << applied << " target(s) from " << path
              << " (scale=" << adapter_scale << ", alpha=" << alpha << ")\n";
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
            size_t start = 1;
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
                // max so the KV cache is sized for the largest attention
                // block; blocks with fewer KV heads (or zero — no attention
                // at all, e.g. LFM2 shortconv blocks) allocate fewer/no KV
                // rows, so the scalarization is a ceiling, not a floor.
                std::cerr << "[llama_model] WARNING: per-block array " << s
                          << " scalarized to max=" << mx
                          << " (per-block GQA not fully supported)\n";
            }
            return any ? mx : def;
        }
        try { return std::stoi(s); } catch (...) { return def; }
    };

    auto to_int_array = [](const std::string& s) -> std::vector<int32_t> {
        // "[1,2,3,...]" → per-element vector; a bare scalar → single-element
        // vector; anything else → empty.
        if (s.empty()) return {};
        if (s[0] != '[') {
            try { return {std::stoi(s)}; } catch (...) { return {}; }
        }
        std::vector<int32_t> out;
        size_t start = 1;
        for (size_t i = 1; i <= s.size(); ++i) {
            if (i == s.size() || s[i] == ',' || s[i] == ']') {
                try { out.push_back(std::stoi(s.substr(start, i - start))); }
                catch (...) {}
                start = i + 1;
            }
        }
        return out;
    };

    auto get_int_array = [&](std::initializer_list<const char*> aliases) -> std::vector<int32_t> {
        auto v = lookup(aliases);
        return v ? to_int_array(*v) : std::vector<int32_t>{};
    };

    // int64 array (qwen4exp.ple.layer_multipliers exceed int32; std::stoi would
    // overflow). Same "[a,b,c]" / bare-scalar shape as to_int_array.
    auto to_int64_array = [](const std::string& s) -> std::vector<int64_t> {
        if (s.empty()) return {};
        if (s[0] != '[') {
            try { return {std::stoll(s)}; } catch (...) { return {}; }
        }
        std::vector<int64_t> out;
        size_t start = 1;
        for (size_t i = 1; i <= s.size(); ++i) {
            if (i == s.size() || s[i] == ',' || s[i] == ']') {
                try { out.push_back(std::stoll(s.substr(start, i - start))); }
                catch (...) {}
                start = i + 1;
            }
        }
        return out;
    };
    auto get_int64_array = [&](std::initializer_list<const char*> aliases) -> std::vector<int64_t> {
        auto v = lookup(aliases);
        return v ? to_int64_array(*v) : std::vector<int64_t>{};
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
    // MoE (arch-prefixed in real files: granitehybrid.*, deepseek2.*).
    meta_.expert_count = get_int({"expert_count", "n_routed_experts"}, 0);
    meta_.expert_used_count = get_int({"expert_used_count", "num_experts_per_tok"}, 0);
    meta_.expert_ff = get_int({"expert_feed_forward_length", "moe_intermediate_size"}, 0);
    meta_.expert_shared_count = get_int({"expert_shared_count", "n_shared_experts"}, 0);
    meta_.leading_dense_block_count = get_int({"leading_dense_block_count"}, 0);
    // Kimi-Linear routed_scaling_factor (2.446): multiplies the routed-expert
    // weighted sum (shared experts unscaled). 1.0 default = DeepSeek-V2.
    meta_.expert_weights_scale = get_float({"expert_weights_scale",
                                            "routed_scaling_factor"}, 1.0f);
    meta_.ssm_group_count = get_int({"ssm.group_count"}, 1);
    // Arch-wide scale knobs (granitehybrid: embedding 12, residual 0.22,
    // logit divisor 6, softmax scale 1/128). Defaults keep other archs
    // bit-identical.
    meta_.embedding_scale = get_float({"embedding_scale"}, 1.0f);
    meta_.residual_scale = get_float({"residual_scale"}, 1.0f);
    meta_.logit_scale = get_float({"logit_scale"}, 1.0f);
    meta_.attention_scale = get_float({"attention.scale"}, 0.0f);
    // Sliding-window width (gpt-oss attention.sliding_window = 128); the builder
    // applies it to even layers, odd layers stay global. 0 = no window.
    meta_.sliding_window = get_int({"attention.sliding_window"}, 0);

    // gemma4 (Track 3). The pattern/FFN are per-layer arrays — read them
    // element-wise (the scalar to_int() would scalarize by max, which is wrong
    // for SWA/recurrent models). Defaults leave other archs bit-identical.
    if (meta_.arch_id == llama_arch::GEMMA4) {
        meta_.shared_kv_layers = get_int({"attention.shared_kv_layers"}, 0);
        meta_.sliding_window_pattern.clear();
        meta_.sliding_window_pattern.reserve(static_cast<size_t>(meta_.n_layer));
        auto pat_raw = get_int_array({"attention.sliding_window_pattern"});
        for (int32_t v : pat_raw) meta_.sliding_window_pattern.push_back(v != 0);
        meta_.key_length_swa = get_int({"attention.key_length_swa"}, 0);
        meta_.value_length_swa = get_int({"attention.value_length_swa"}, 0);
        meta_.rope_dimension_count = get_int({"rope.dimension_count"}, 0);
        meta_.rope_dimension_count_swa = get_int({"rope.dimension_count_swa"}, 0);
        meta_.rope_freq_base_swa = get_float({"rope.freq_base_swa"}, 0.0f);
        meta_.embedding_length_per_layer_input = get_int({"embedding_length_per_layer_input"}, 0);
        meta_.layer_ff = get_int_array({"feed_forward_length"});
        meta_.final_logit_softcapping = get_float({"final_logit_softcapping"}, 0.0f);
        if (meta_.layer_ff.empty() && meta_.n_ff > 0) {
            meta_.layer_ff.assign(static_cast<size_t>(meta_.n_layer), meta_.n_ff);
        }
    }
    // Qwen3.5 (Track 3). The trunk block count is block_count -
    // nextn_predict_layers (the MTP block is detected but not run); like
    // gemma4, every field reads the qwen35.* keys (with the arch-prefixed
    // lookup already in place).
    if (meta_.arch_id == llama_arch::QWEN35) {
        meta_.nextn_predict_layers = get_int({"nextn_predict_layers"}, 0);
        meta_.n_layer = std::max(0, meta_.n_layer - meta_.nextn_predict_layers);
        meta_.rope_dimension_count_qwen35 = get_int({"rope.dimension_count"}, 0);
        auto sections_raw = get_int_array({"rope.dimension_sections"});
        // The reference reads 4 sections (temporal/height/width/extra), e.g.
        // [11,11,10,0]; a short/absent array falls back to all-zeros.
        meta_.rope_sections.assign(4, 0);
        for (int32_t i = 0; i < 4 && i < static_cast<int32_t>(sections_raw.size()); ++i) {
            meta_.rope_sections[static_cast<size_t>(i)] = sections_raw[static_cast<size_t>(i)];
        }
        meta_.full_attention_interval = get_int({"full_attention_interval"}, 4);
        meta_.key_length = get_int({"attention.key_length"}, 0);
        meta_.value_length = get_int({"attention.value_length"}, 0);
        meta_.ssm_conv_k = get_int({"ssm.conv_kernel"}, 0);
        meta_.ssm_state = get_int({"ssm.state_size"}, 0);
        meta_.ssm_time_step_rank = get_int({"ssm.time_step_rank"}, 0);
    }
    // Qwen4 (qwen4exp). Trunk = block_count - nextn_predict_layers (the MTP block
    // is detected but not run, like qwen35). qwen4 shares qwen3.5's MRoPE fields
    // + the ssm/full-attention/MoE keys; the new knobs are HyperConnections
    // (hc_count/hc_low_rank widen the residual), the QSA indexer + compress
    // ratios, and the PLE n-gram hash embeddings (engram). recurrent_layers marks
    // each layer 1 = gated delta-net SSM, 0 = full attention. layer_multipliers
    // exceed int32, so they read through the int64 array helper.
    if (meta_.arch_id == llama_arch::QWEN4) {
        meta_.nextn_predict_layers = get_int({"nextn_predict_layers"}, 0);
        meta_.n_layer = std::max(0, meta_.n_layer - meta_.nextn_predict_layers);
        // MRoPE: qwen4 shares qwen3.5's section layout (n_rot + 4 sections).
        meta_.rope_dimension_count_qwen35 = get_int({"rope.dimension_count"}, 0);
        auto sections_raw = get_int_array({"rope.dimension_sections"});
        meta_.rope_sections.assign(4, 0);
        for (int32_t i = 0; i < 4 && i < static_cast<int32_t>(sections_raw.size()); ++i) {
            meta_.rope_sections[static_cast<size_t>(i)] = sections_raw[static_cast<size_t>(i)];
        }
        meta_.full_attention_interval = get_int({"full_attention_interval"}, 4);
        meta_.key_length = get_int({"attention.key_length"}, 0);
        meta_.value_length = get_int({"attention.value_length"}, 0);
        meta_.ssm_conv_k = get_int({"ssm.conv_kernel"}, 0);
        meta_.ssm_state = get_int({"ssm.state_size"}, 0);
        meta_.ssm_time_step_rank = get_int({"ssm.time_step_rank"}, 0);
        meta_.ssm_inner_size = get_int({"ssm.inner_size"}, 0);
        meta_.hc_count = get_int({"hyper_connection.count"}, 1);
        meta_.hc_low_rank = get_int({"hyper_connection.low_rank"}, 0);
        meta_.indexer_head_count = get_int({"attention.indexer.head_count"}, 0);
        meta_.indexer_key_length = get_int({"attention.indexer.key_length"}, 0);
        meta_.indexer_top_k = get_int({"attention.indexer.top_k"}, 0);
        meta_.compress_ratios = get_int_array({"attention.compress_ratios"});
        meta_.recurrent_layers = get_int_array({"attention.recurrent_layers"});
        meta_.expert_shared_ff = get_int({"expert_shared_feed_forward_length"}, 0);
        meta_.embedding_length_per_layer_input = get_int({"embedding_length_per_layer_input"}, 0);
        meta_.ple_ngram_size = get_int({"ple.ngram_size"}, 0);
        meta_.ple_heads_per_ngram = get_int({"ple.heads_per_ngram"}, 0);
        meta_.ple_conv_kernel = get_int({"ple.conv_kernel"}, 0);
        meta_.ple_eos_token_id = get_int({"ple.eos_token_id"}, 0);
        meta_.ple_image_token_id = get_int({"ple.image_token_id"}, 0);
        meta_.ple_layers = get_int_array({"ple.layers"});
        meta_.ple_head_offsets = get_int_array({"ple.head_offsets"});
        meta_.ple_head_vocab_sizes = get_int_array({"ple.head_vocab_sizes"});
        meta_.ple_layer_multipliers = get_int64_array({"ple.layer_multipliers"});
    }
    // Inkling-2 (inkling2_loop.*). Guarded by arch so other archs skip the
    // lookups; the defaults are the no-loop / no-knob values. loop.varying is a
    // GGUF bool serialized to "0"/"1", so it reads as an int.
    if (meta_.arch_id == llama_arch::INKLING2) {
        meta_.loop_start = get_int({"loop.start"}, 0);
        meta_.loop_end = get_int({"loop.end"}, 0);
        meta_.loop_count = get_int({"loop.count"}, 1);
        meta_.loop_gate_rank = get_int({"loop.gate_rank"}, 0);
        meta_.loop_varying = get_int({"loop.varying"}, 0) != 0;
        meta_.attn_res_block_size = get_int({"attn_res.block_size"}, 0);
        meta_.attn_conv_k = get_int({"shortconv.l_cache"}, 0);
        meta_.relative_length = get_int({"attention.relative_length"}, 0);
        meta_.relative_extent = get_int({"attention.relative_extent"}, 0);
        meta_.relative_clip = get_float({"attention.relative_clip"}, 0.0f);
        meta_.qk_clip = get_float({"attention.qk_clip"}, 0.0f);
        meta_.log_scale_floor = get_int({"attention.log_scale_floor"}, 0);
        meta_.log_scale_alpha = get_float({"attention.log_scale_alpha"}, 0.0f);
        meta_.situ_beta = get_float({"activation.situ_beta"}, 0.0f);
        meta_.situ_linear_beta = get_float({"activation.situ_linear_beta"}, 0.0f);
        meta_.final_logit_softcapping = get_float({"final_logit_softcapping"}, 0.0f);
        // The embedding/output matrices are padded past the tokenizer vocab;
        // the LM-head logits drop to the unpadded size (the tokenizer size).
        meta_.n_vocab_unpadded = get_int({"vocab_size_unpadded"}, 0);
    }
    // DFlash2 (dflash.*). The draft carries block-diffusion knobs; the head
    // variant is decided by tensor presence in the builder, not metadata.
    // attention.causal and selector_softcap_after_correction are GGUF bools the
    // parser stringifies ("true"/"false"). key/value_length reuse the qwen3.5
    // fields — the draft's head width (128) differs from n_embd/n_head (72).
    if (meta_.arch_id == llama_arch::DFLASH2) {
        meta_.dflash_block_size = get_int({"block_size"}, 0);
        meta_.dflash_conv_kernel = get_int({"conv_kernel_size"}, 0);
        meta_.dflash_conv_group = get_int({"conv_group_size"}, 0);
        meta_.dflash_selector_rank = get_int({"selector_rank"}, 0);
        meta_.dflash_selector_top_k = get_int({"selector_top_k"}, 0);
        meta_.dflash_selector_softcap_post =
            get_str({"selector_softcap_after_correction"}, "false") == "true";
        meta_.dflash_causal = get_str({"attention.causal"}, "true") == "true";
        meta_.dflash_swa_pattern = get_int_array({"attention.sliding_window_pattern"});
        meta_.dflash_target_layers = get_int_array({"target_layers"});
        meta_.dflash_mask_token_id = get_int({"tokenizer.ggml.mask_token_id"}, 0);
        meta_.final_logit_softcapping = get_float({"final_logit_softcapping"}, 0.0f);
        meta_.key_length = get_int({"attention.key_length"}, 0);
        meta_.value_length = get_int({"attention.value_length"}, 0);
    }
    // LayerNorm epsilon (GPT-2 stores attention.layer_norm_epsilon = 1e-5;
    // llama stores attention.layer_norm_rms_epsilon, and granitehybrid the
    // same under its arch prefix). RMS-only archs omit the key; the default
    // keeps them unchanged.
    meta_.norm_eps = get_float({"attention.layer_norm_eps",
                                "attention.layer_norm_epsilon",
                                "attention.layer_norm_rms_epsilon",
                                "layer_norm_rms_epsilon", "layer_norm_eps"},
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
    // Chat template: llama.cpp convention is "tokenizer.chat_template" in the
    // GGUF metadata (bare or arch-prefixed); a sibling tokenizer_config.json
    // (HF convention) is a fallback handled in load().
    meta_.chat_template = get_str({"tokenizer.chat_template"}, "");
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
    if (arch == "bert") return llama_arch::BERT;
    if (arch == "nomic-bert") return llama_arch::NOMIC_BERT;
    if (arch == "granitehybrid") return llama_arch::GRANITE_HYBRID;
    if (arch == "gpt-oss") return llama_arch::GPT_OSS;
    // MiniMax-01: converters spell the arch "minimax-01" (llama.cpp) or
    // "minimax-text01" (some HF exports) — accept both.
    if (arch == "minimax-01" || arch == "minimax-text01") return llama_arch::MINIMAX_01;
    // Kimi-Linear: the converter spells the arch "kimi_linear"; some exports
    // carry the HF class name — accept both.
    if (arch == "kimi_linear" || arch == "KimiLinearForCausalLM")
        return llama_arch::KIMI_LINEAR;
    // Inkling-2: the looped decoder stores arch "inkling2_loop"; the non-looped
    // base ("inkling2") shares the same executor path (loop driven by loop.*).
    if (arch == "inkling2" || arch == "inkling2_loop") return llama_arch::INKLING2;
    // Gemma-4: the arch is stored as "gemma4" in GGUF (llama.cpp stores the arch
    // under general.architecture as "gemma4").
    if (arch == "gemma4") return llama_arch::GEMMA4;
    // Qwen3.5: the arch is stored as "qwen35" (and sometimes "qwen3_5"/"qwen3.5").
    if (arch == "qwen35" || arch == "qwen3_5" || arch == "qwen3.5") return llama_arch::QWEN35;
    // Qwen4: the experimental Qwen4 arch is stored as "qwen4exp" (llama.cpp
    // LLM_ARCH_QWEN4EXP); "qwen4" is accepted as an alias.
    if (arch == "qwen4exp" || arch == "qwen4") return llama_arch::QWEN4;
    // DFlash2: every dflash head (DFlash/DSpark/LiliCorr) stores arch "dflash";
    // the builder tells the variants apart by tensor presence (selector_hidden
    // -> DFLASH2) and rejects the ones tekom does not implement.
    if (arch == "dflash") return llama_arch::DFLASH2;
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
        info->second.raw_data.clear();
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
                // A split model's embedded tokenizer lives in shard 1 (the
                // metadata shard); resolve_shards is a no-op for single files.
                const auto shards = GgufParser::resolve_shards(model_path);
                tokenizer_ = Tokenizer::from_gguf_file(shards.front());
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
