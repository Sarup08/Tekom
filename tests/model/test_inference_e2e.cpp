// Coverage:
//   tokenizer.h | Tokenizer::from_json/encode/decode | unigram + BPE round-trip
//   llama_context.h | llama_context::complete | generation loop, EOS/max-token stop, determinism,
//                    model reuse across sequential contexts
// Run: ctest --output-on-failure
#include <iostream>
#include <vector>
#include <string>

#include "tekom/tokenizer/tokenizer.h"
#include "tekom/model/llama_context.h"
#include "tekom/model/llama_model.h"
#include "tekom/test/synthetic_model.h"
#include "tekom/test/test_common.h"

using namespace tekom;
using namespace tekom::test;

static llama_sampling_params greedy_params() {
    llama_sampling_params p;
    p.temperature = 0.0f;
    p.top_k = 40;
    p.top_p = 0.95f;
    p.min_p = 0.05f;
    return p;
}

// --- Group: real tokenizer round-trip ---

TEST(unigram_tokenizer_roundtrip) {
    std::string json = R"({
        "type": "unigram",
        "pieces": [
            {"text": "h", "id": 0}, {"text": "he", "id": 1}, {"text": "hel", "id": 2}, {"text": "hello", "id": 3},
            {"text": " ", "id": 4},
            {"text": "w", "id": 5}, {"text": "wo", "id": 6}, {"text": "wor", "id": 7}, {"text": "world", "id": 8}
        ],
        "unk_token_id": 99
    })";

    auto tok = Tokenizer::from_json(json);
    CHECK(tok != nullptr);

    auto tokens = tok->encode("hello world");
    bool all_nonneg = true;
    for (auto t : tokens) if (t < 0) all_nonneg = false;
    CHECK(all_nonneg);
    CHECK(tokens.size() == 3);

    auto decoded = tok->decode(tokens);
    CHECK(decoded == "hello world");
}

TEST(bpe_tokenizer_roundtrip) {
    std::string bpe_json = R"({
        "type": "bpe",
        "vocab": {
            "h": 0, "e": 1, "l": 2, "o": 3, "Ġ": 4,
            "he": 5, "el": 6, "ll": 7, "lo": 8, "hel": 9, "ell": 10, "llo": 11, "hello": 12,
            "w": 13, "wo": 14, "wor": 15, "Ġworld": 16
        },
        "merges": [["l", "l"], ["he", "l"], ["hel", "lo"]]
    })";
    auto bpe = Tokenizer::from_json(bpe_json);
    CHECK(bpe != nullptr);
    auto bpe_tokens = bpe->encode("hello world");
    CHECK(!bpe_tokens.empty());
    auto bpe_decoded = bpe->decode(bpe_tokens);
    CHECK(bpe_decoded == "hello world");
}

// --- Group: full generation loop via llama_context::complete() ---

TEST(full_generation_loop) {
    SyntheticModel::Config config;
    config.n_layer = 2;
    config.n_embd = 32;
    config.n_head = 4;
    config.n_head_kv = 4;
    config.n_ff = 64;
    config.n_vocab = 1000;
    config.ctx_size = 256;
    config.block_size = 8;
    config.weight_std = 0.02f;
    config.seed = 42;

    auto model = SyntheticModel(config).create_model();
    llama_context ctx(model, config.ctx_size);

    std::string json = R"({"type":"unigram","pieces":[
        {"text": "hello", "id": 0},
        {"text": " ", "id": 1},
        {"text": "world", "id": 2}
    )";
    for (int i = 3; i < config.n_vocab; ++i) {
        json += ",{\"text\":\"w" + std::to_string(i) + "\",\"id\":" + std::to_string(i) + "}";
    }
    json += "]}";
    auto tok = Tokenizer::from_json(json);
    auto prompt = tok->encode("hello world");

    bool in_range = true;
    for (auto t : prompt) if (t >= static_cast<uint32_t>(config.n_vocab)) in_range = false;
    CHECK(in_range);
    CHECK(!prompt.empty());

    const int32_t n_predict = 8;
    auto gen = ctx.complete(prompt, n_predict, greedy_params());

    CHECK(gen.size() <= static_cast<size_t>(n_predict));
    CHECK(!gen.empty());

    bool all_in_range = true;
    for (auto t : gen) if (t >= static_cast<uint32_t>(config.n_vocab)) all_in_range = false;
    CHECK(all_in_range);

    auto text = tok->decode(gen);
    CHECK(!text.empty());

    auto model2 = SyntheticModel(config).create_model();
    llama_context ctx2(model2, config.ctx_size);
    auto gen2 = ctx2.complete(prompt, n_predict, greedy_params());
    CHECK(gen == gen2);
}

// --- Group: model/context lifecycle ---

TEST(two_contexts_on_one_model_both_infer) {
    // The llama_context ctor used to free() the model's tensor data after
    // upload (A5), silently making a shared model single-use: a second
    // context on the same model loaded 0 tensors and its first embedding
    // lookup threw "Token embedding weights not loaded" (real-model repro:
    // two contexts, zero-copy inkling). full_generation_loop above works
    // around this by re-creating the model; here both contexts must share
    // one model and infer identically.
    SyntheticModel::Config config;
    config.n_layer = 2;
    config.n_embd = 32;
    config.n_head = 4;
    config.n_head_kv = 4;
    config.n_ff = 64;
    config.n_vocab = 1000;
    config.ctx_size = 256;
    config.block_size = 8;

    auto model = SyntheticModel(config).create_model();
    std::vector<uint32_t> prompt = {0, 1, 2};

    std::vector<uint32_t> gen1, gen2;
    {
        llama_context ctx1(model, config.ctx_size);
        gen1 = ctx1.complete(prompt, 8, greedy_params());
        CHECK(!gen1.empty());
    }  // ctx1 torn down — the shared model must survive for the next context
    {
        llama_context ctx2(model, config.ctx_size);
        gen2 = ctx2.complete(prompt, 8, greedy_params());
        CHECK(!gen2.empty());
    }
    CHECK(gen1 == gen2);  // same weights, same prompt -> same greedy output
}

// --- Group: EOS stopping ---

TEST(eos_stopping) {
    SyntheticModel::Config config;
    config.n_layer = 1;
    config.n_embd = 8;
    config.n_head = 1;
    config.n_head_kv = 1;
    config.n_ff = 8;
    config.n_vocab = 1;
    config.ctx_size = 64;
    config.block_size = 8;

    auto model = SyntheticModel(config).create_model();
    llama_context ctx(model, config.ctx_size);

    std::vector<uint32_t> prompt = {0};
    const int32_t n_predict = 10;
    auto gen = ctx.complete(prompt, n_predict, greedy_params());

    CHECK(gen.size() == 1);
    CHECK(!gen.empty() && gen[0] == 0);
}

// --- Group: max-token stopping ---

TEST(maxtoken_stopping) {
    SyntheticModel::Config config;
    config.n_layer = 1;
    config.n_embd = 16;
    config.n_head = 2;
    config.n_head_kv = 2;
    config.n_ff = 32;
    config.n_vocab = 1000;
    config.ctx_size = 128;
    config.block_size = 8;

    auto model = SyntheticModel(config).create_model();
    llama_context ctx(model, config.ctx_size);

    std::vector<uint32_t> prompt = {0, 1, 2};
    const int32_t n_predict = 5;
    auto gen = ctx.complete(prompt, n_predict, greedy_params());

    CHECK(gen.size() <= static_cast<size_t>(n_predict));
}

// --- Group: A2 — a failed executor init is fatal, not silent zeros ---

TEST(executor_init_failure_is_fatal) {
    // A loaded model (n_layer > 0) whose weight load throws mid-init. Before
    // A2 the llama_context ctor swallowed the failure and left executor_ null,
    // so decode()/forward_pass() returned all-zero placeholder logits and
    // complete() sampled uniform pseudo-text with no error reaching the caller.
    // After A2 the ctor must propagate the failure instead.
    llama_model_config config;
    config.model_path = "/tmp/test_a2_init_fatal.gguf";
    auto model = std::make_shared<llama_model>(config);
    llama_model_meta meta;
    meta.arch_id = llama_arch::LLAMA;
    meta.n_layer = 1;
    meta.n_embd = 8;
    meta.n_head = 1;
    meta.n_head_kv = 1;
    meta.n_ff = 8;
    meta.n_vocab = 100;
    model->set_meta(meta);

    // token_embd with no dequantizable payload: empty float data + a quant
    // type the dequantizer refuses (byte 31, reference-removed) makes
    // WeightDispatcher::load_weights throw during executor init.
    model->set_weight_data("tok_embeddings.weight", {8, 100}, {});
    model->set_tensor_quant("tok_embeddings.weight", static_cast<llama_quant_type>(31));

    bool threw = false;
    try {
        llama_context ctx(model, 64);
    } catch (const std::exception&) {
        threw = true;
    }
    CHECK(threw);
}

// --- Group: A4 — complete() stops on the model tokenizer's real EOS id ---

TEST(eos_token_id_stops_generation) {
    // A4: complete() must stop on the model tokenizer's real EOS id, not just on
    // token 0. The synthetic model's first generated token is deterministic
    // (fixed seed + temp-0 sampler), so probe it with no tokenizer attached
    // (EOS falls back to 0), then install a tokenizer whose EOS is exactly that
    // token and confirm the loop halts on the very first generated token.
    SyntheticModel::Config config;
    config.n_layer = 1;
    config.n_embd = 16;
    config.n_head = 2;
    config.n_head_kv = 2;
    config.n_ff = 32;
    config.n_vocab = 1000;
    config.ctx_size = 128;
    config.block_size = 8;
    config.seed = 7;

    std::vector<uint32_t> prompt = {1, 2, 3};

    // Probe: no tokenizer -> eos falls back to 0. First token is the
    // deterministic prefill-logit sample under temp-0.
    auto probe_model = SyntheticModel(config).create_model();
    llama_context probe_ctx(probe_model, config.ctx_size);
    auto first = probe_ctx.complete(prompt, 1, greedy_params());
    CHECK(!first.empty());
    CHECK(first[0] != 0);  // precondition: a non-zero target for the EOS check

    // Install a tokenizer whose real EOS is exactly that first token.
    auto model = SyntheticModel(config).create_model();
    std::string json = std::string(
        R"({"type":"unigram","pieces":[{"text":"a","id":0}],"eos_token_id":)") +
        std::to_string(first[0]) + "}";
    auto tok = Tokenizer::from_json(json);
    CHECK(tok != nullptr);
    CHECK(tok->eos_token_id() == static_cast<int32_t>(first[0]));
    model->set_tokenizer(std::move(tok));

    llama_context ctx(model, config.ctx_size);
    auto gen = ctx.complete(prompt, 16, greedy_params());

    // Halts on the first token (it IS the EOS). Without the A4 eos check this
    // would run on for the full 16 tokens (or until a token-0 fallback hit).
    CHECK(gen.size() == 1);
    CHECK(gen[0] == first[0]);
}

TEST_MAIN();
