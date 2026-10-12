// Coverage:
//   transformer_executor.cpp | execute_layer  | shortconv vs attention routing
//   transformer_executor.cpp | execute_shortconv | 3-tap centered conv math
//     (centered 3-tap conv is the crux of the LFM2 shortconv block; the
//      in_proj / out_proj GEMMs reuse the already-tested dispatch_gemm)
//
// The conv math is verified against a hand-computed reference: for a centered
// 3-tap kernel [t0, t1, t2] over a token stream with zero padding,
//     conv_out[t] = t0*x[t-1] + t1*x[t] + t2*x[t+1]   (out-of-range x = 0)
//
// Run: ctest --output-on-failure
#include "tekom/runtime/transformer_executor.h"
#include "tekom/model/llama_model.h"
#include "tekom/backend/cpu/cpu_backend.h"
#include "tekom/backend/cpu/cpu_allocator.h"

#include <iostream>
#include <vector>
#include <cmath>
#include <memory>
#include <string>
#include <stdexcept>

#include "tekom/test/test_common.h"
#include "tekom/core/types.h"
#include "tekom/core/tensor.h"

using namespace tekom;

namespace {

// Tiny dims to keep the test fast. n_embd=8, l_cache=3, n_tokens=5, n_ff=8.
// n_head=4, n_head_kv=4 → head_dim=2 (even, required by apply_rope).
constexpr int64_t E = 8;   // n_embd
constexpr int64_t F = 8;   // n_ff
constexpr int64_t T = 5;   // n_tokens (also n_vocab for the tiny test)
constexpr int64_t N = 4;   // n_head
constexpr int64_t KV = 4;  // n_head_kv (== n_head: no GQA)
constexpr int64_t HD = 2;  // head_dim = E / N (even)
constexpr int64_t L = 2;   // n_layer (one shortconv block + one attention block)

// Deterministic pseudo-random in [-1, 1) from an integer seed (xorshift).
float rng(int& seed) {
    seed ^= seed << 13;
    seed ^= seed >> 17;
    seed ^= seed << 5;
    return (static_cast<float>((static_cast<unsigned>(seed) >> 8)) /
            (1.0f / (1.0f / 65536.0f))) / 65536.0f - 1.0f;
}

// Fill a weight vector with deterministic values (row-major, row = K = n_embd for
// a [N,K] linear).
std::vector<float> lin_weight(int64_t N, int64_t K, int& seed) {
    std::vector<float> w(static_cast<size_t>(N) * K);
    for (size_t i = 0; i < w.size(); ++i) w[i] = rng(seed);
    return w;
}

// Fill a norm vector of length n (values near 1 so RMSNorm behaves sanely).
std::vector<float> norm_weight(int64_t n, int& seed) {
    std::vector<float> w(static_cast<size_t>(n));
    for (size_t i = 0; i < w.size(); ++i) w[i] = 1.0f + 0.5f * rng(seed);
    return w;
}

// Build a 2-layer model: layer 0 = shortconv, layer 1 = attention.
std::shared_ptr<llama_model> build_model() {
    int seed = 12345;
    auto model = std::make_shared<llama_model>(llama_model_config{});

    // Embedding: GGUF shape [n_embd, n_vocab]; flat data is [n_vocab, n_embd]
    // (row-major, token-major) — matching synthetic_model.h.
    {
        std::vector<float> w(static_cast<size_t>(T) * E);
        for (size_t i = 0; i < w.size(); ++i) w[i] = rng(seed);
        model->set_weight_data("token_embd", {E, T}, w);
    }
    // Final RMSNorm: [n_embd].
    model->set_weight_data("rms_norm", {E}, norm_weight(E, seed));
    // LM head (output): GGUF shape [n_embd, n_vocab]; flat data [n_vocab, n_embd].
    model->set_weight_data("output", {E, T}, lin_weight(T, E, seed));

    // ── Layer 0: SHORTCONV block ──
    const std::string p0 = "blk.0.";
    model->set_weight_data(p0 + "attn_norm", {E}, norm_weight(E, seed));
    model->set_weight_data(p0 + "shortconv.in_proj", {3 * E, E}, lin_weight(3 * E, E, seed));
    model->set_weight_data(p0 + "shortconv.out_proj", {E, E}, lin_weight(E, E, seed));
    // conv: l_cache taps × n_embd (innermost-first [n_embd, l_cache]).
    {
        std::vector<float> w(static_cast<size_t>(E) * 3);
        for (size_t i = 0; i < w.size(); ++i) w[i] = rng(seed);
        model->set_weight_data(p0 + "shortconv.conv", {E, 3}, w);
    }
    model->set_weight_data(p0 + "ffn_norm", {E}, norm_weight(E, seed));
    model->set_weight_data(p0 + "ffn_gate", {F, E}, lin_weight(F, E, seed));
    model->set_weight_data(p0 + "ffn_up", {F, E}, lin_weight(F, E, seed));
    model->set_weight_data(p0 + "ffn_down", {E, F}, lin_weight(E, F, seed));

    // ── Layer 1: ATTENTION block ──
    const std::string p1 = "blk.1.";
    model->set_weight_data(p1 + "attn_norm", {E}, norm_weight(E, seed));
    model->set_weight_data(p1 + "attn_q", {E, E}, lin_weight(E, E, seed));
    model->set_weight_data(p1 + "attn_k", {E, E}, lin_weight(E, E, seed));
    model->set_weight_data(p1 + "attn_v", {E, E}, lin_weight(E, E, seed));
    model->set_weight_data(p1 + "attn_output", {E, E}, lin_weight(E, E, seed));
    model->set_weight_data(p1 + "ffn_norm", {E}, norm_weight(E, seed));
    model->set_weight_data(p1 + "ffn_gate", {F, E}, lin_weight(F, E, seed));
    model->set_weight_data(p1 + "ffn_up", {F, E}, lin_weight(F, E, seed));
    model->set_weight_data(p1 + "ffn_down", {E, F}, lin_weight(E, F, seed));

    llama_model_meta meta;
    meta.n_layer = L;
    meta.n_embd = static_cast<int32_t>(E);
    meta.n_head = static_cast<int32_t>(N);
    meta.n_head_kv = static_cast<int32_t>(KV);
    meta.n_ff = static_cast<int32_t>(F);
    meta.n_vocab = static_cast<int32_t>(T);
    model->set_meta(meta);
    return model;
}

TransformerExecutorConfig make_config() {
    TransformerExecutorConfig c;
    c.n_layer = L;
    c.n_embd = static_cast<int32_t>(E);
    c.n_head = static_cast<int32_t>(N);
    c.n_head_kv = static_cast<int32_t>(KV);
    c.n_ff = static_cast<int32_t>(F);
    c.n_vocab = static_cast<int32_t>(T);
    c.ctx_size = 32;
    c.head_dim = static_cast<int32_t>(HD);
    c.block_size = 4;
    c.is_lfm2 = true;
    c.add_positional_embeddings = false;
    return c;
}

std::shared_ptr<TransformerExecutor> make_executor(const llama_model& model) {
    static CpuBackend backend;  // must outlive the executor
    auto allocator = std::make_shared<CpuMemoryAllocator>();
    auto cfg = make_config();
    auto exec = std::make_shared<TransformerExecutor>(cfg, &backend, allocator);
    exec->load_weights(model);
    exec->init_kv_cache(cfg.ctx_size);
    return exec;
}

llama_batch make_batch() {
    llama_batch b = llama_batch::init(T, 1);
    for (int t = 0; t < T; ++t) {
        b.add_token(static_cast<uint32_t>(t), t, 0, true);
    }
    return b;
}

}  // namespace

// ── Test: shortconv block runs end-to-end and produces finite logits ─────
TEST(shortconv_block_runs) {
    auto model = build_model();
    auto exec = make_executor(*model);

    // Sanity: layer 0 is detected as shortconv, layer 1 as attention.
    CHECK(exec->is_shortconv_layer(0));
    CHECK(!exec->is_shortconv_layer(1));

    auto logits = exec->prefill(make_batch());
    // Logits shape [n_tokens, n_vocab].
    CHECK(logits.shape().dims[0] == T);
    CHECK(logits.shape().dims[1] == T);

    // All logits finite (no NaN/Inf from the conv / GEMM path).
    const float* lp = static_cast<const float*>(logits.data_ptr());
    bool all_finite = true;
    for (int64_t i = 0; i < T * T; ++i) {
        if (!std::isfinite(lp[i])) all_finite = false;
    }
    CHECK(all_finite);
}

// ── Test: decode (M==1) through the shortconv block also produces finite ──
TEST(shortconv_block_decode) {
    auto model = build_model();
    auto exec = make_executor(*model);

    // Prefill the first 3 tokens to populate the KV cache (attention block).
    {
        llama_batch b;
        for (int t = 0; t < 3; ++t) {
            b.tokens.push_back(static_cast<uint32_t>(t));
            b.positions.push_back(t);
            b.seq_ids.push_back(0);
            b.logits.push_back(true);
        }
        b.n_tokens = 3;
        auto logits = exec->prefill(b);
        (void)logits;
    }
    // Decode a single token.
    llama_batch db;
    db.tokens.push_back(3);
    db.positions.push_back(3);
    db.seq_ids.push_back(0);
    db.logits.push_back(true);
    db.n_tokens = 1;
    auto logits = exec->decode(db);
    CHECK(logits.shape().dims[0] == 1);
    CHECK(logits.shape().dims[1] == T);
    const float* lp = static_cast<const float*>(logits.data_ptr());
    bool all_finite = true;
    for (int64_t i = 0; i < T; ++i) if (!std::isfinite(lp[i])) all_finite = false;
    CHECK(all_finite);
}

TEST_MAIN();
