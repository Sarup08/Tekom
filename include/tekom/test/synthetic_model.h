#pragma once

#include "tekom/model/llama_model.h"
#include <vector>
#include <random>
#include <cmath>
#include <stdexcept>
#include <map>

namespace tekom {
namespace test {

/**
 * @brief Synthetic model fixture for deterministic end-to-end testing.
 *
 * Creates a small transformer model with known random weights, allowing
 * verification of the full inference pipeline without external model files.
 *
 * Model architecture:
 *   - n_layer: configurable (default 2)
 *   - n_embd: configurable (default 64)
 *   - n_head: configurable (default 4)
 *   - n_head_kv: configurable (default 4, can be < n_head for GQA)
 *   - n_ff: configurable (default 128)
 *   - n_vocab: configurable (default 1000)
 *
 * Weight initialization:
 *   - All weights are initialized with fixed random seeds for reproducibility
 *   - Weights follow a normal distribution with configurable std dev
 */
class SyntheticModel {
public:
    struct Config {
        int32_t n_layer;
        int32_t n_embd;
        int32_t n_head;
        int32_t n_head_kv;
        int32_t n_ff;
        int32_t n_vocab;
        int32_t ctx_size;
        int32_t block_size;
        float weight_std;
        uint64_t seed;

        Config()
            : n_layer(2), n_embd(64), n_head(4), n_head_kv(4),
              n_ff(128), n_vocab(1000), ctx_size(256), block_size(8),
              weight_std(0.02f), seed(42) {}
    };

    explicit SyntheticModel(const Config& config = Config())
        : config_(config)
    {
        if (config.n_embd % config.n_head != 0) {
            throw std::runtime_error("n_embd must be divisible by n_head");
        }
        if (config.n_head_kv == 0) {
            throw std::runtime_error("n_head_kv must be > 0");
        }
        if (config.n_ff == 0) {
            throw std::runtime_error("n_ff must be > 0");
        }
        if (config.n_vocab == 0) {
            throw std::runtime_error("n_vocab must be > 0");
        }
    }

    const Config& config() const { return config_; }
    int32_t head_dim() const { return config_.n_embd / config_.n_head; }

    /**
     * @brief Create a llama_model with synthetic weights injected directly.
     */
    std::shared_ptr<llama_model> create_model() const {
        auto model = std::make_shared<llama_model>(llama_model_config{});

        // Set metadata
        llama_model_meta meta;
        meta.n_vocab = config_.n_vocab;
        meta.n_embd = config_.n_embd;
        meta.n_layer = config_.n_layer;
        meta.n_head = config_.n_head;
        meta.n_head_kv = config_.n_head_kv;
        meta.n_ff = config_.n_ff;
        meta.n_ctx_train = config_.ctx_size;
        meta.freq_base = 10000.0f;
        meta.freq_scale = 1.0f;
        meta.architecture = "llama";
        model->set_meta(meta);

        // Generate and inject weights
        auto weights = generate_weights();
        model->inject_weights(weights);

        return model;
    }

    /**
     * @brief Get all weight tensors as a map from name to flat float vector.
     */
    std::map<std::string, std::vector<float>> get_all_weights() const {
        auto weights = generate_weights();
        std::map<std::string, std::vector<float>> result;
        for (auto& [name, val] : weights) {
            result[name] = std::move(val.second);
        }
        return result;
    }

    /**
     * @brief Get a specific weight tensor by name.
     */
    std::vector<float> get_weight(const std::string& name) const {
        auto all = get_all_weights();
        auto it = all.find(name);
        if (it == all.end()) {
            throw std::runtime_error("Weight not found: " + name);
        }
        return it->second;
    }

private:
    Config config_;

    std::map<std::string, std::pair<std::vector<int64_t>, std::vector<float>>> generate_weights() const {
        std::map<std::string, std::pair<std::vector<int64_t>, std::vector<float>>> weights;
        std::mt19937_64 rng(config_.seed);
        std::normal_distribution<float> dist(0.0f, config_.weight_std);

        auto fill = [&](const std::string& name, std::vector<int64_t> shape) {
            int64_t n = 1;
            for (auto d : shape) n *= d;
            std::vector<float> data(n);
            for (auto& v : data) v = dist(rng);
            weights[name] = {std::move(shape), std::move(data)};
        };

        // Token embeddings: GGUF innermost-first = [n_embd, n_vocab]
        // (n_embd is the fastest-varying dim; flat data is row-major [n_vocab, n_embd])
        fill("tok_embeddings.weight", {config_.n_embd, config_.n_vocab});

        // Output/LM head: GGUF innermost-first = [n_embd, n_vocab]
        fill("output.weight", {config_.n_embd, config_.n_vocab});

        // Final norm: [n_embd]
        fill("norm.weight", {config_.n_embd});

        // Per-layer weights
        for (int32_t i = 0; i < config_.n_layer; ++i) {
            std::string p = "blk." + std::to_string(i) + ".";

            fill(p + "attn_norm.weight", {config_.n_embd});
            fill(p + "attn_q.weight", {config_.n_embd, config_.n_embd});
            // K/V are GQA-narrow: [n_embd, n_head_kv*head_dim] — exactly what
            // the executor's projections consume. Storing full width made a
            // GQA/MQA graph read a silent prefix of an oversized buffer (the
            // shape check in dispatch_gemm now rejects that).
            fill(p + "attn_k.weight",
                 {config_.n_embd, config_.n_head_kv * head_dim()});
            fill(p + "attn_v.weight",
                 {config_.n_embd, config_.n_head_kv * head_dim()});
            fill(p + "attn_output.weight", {config_.n_embd, config_.n_embd});

            fill(p + "ffn_norm.weight", {config_.n_embd});
            fill(p + "ffn_gate.weight", {config_.n_ff, config_.n_embd});
            fill(p + "ffn_up.weight", {config_.n_ff, config_.n_embd});
            fill(p + "ffn_down.weight", {config_.n_embd, config_.n_ff});
        }

        return weights;
    }
};

} // namespace test
} // namespace tekom
