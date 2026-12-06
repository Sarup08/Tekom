// Coverage:
//   transformer_executor.cpp | execute_attention | step 6.5 gated attention
//
// Gate formula (llama.cpp gated-attention archs — muse-spark / qwen35 dense
// blocks):
//     attn_out = attn_out * sigmoid(W_gate @ x_normed)
// where x_normed is the attention input (post-attn_norm) and W_gate projects
// n_embd -> q_dim. Applied elementwise to the attention output before the O
// projection. Models without an attn_gate weight are unaffected.
//
// Key check: a zero gate gives sigmoid(0) = 0.5 on every element, which is
// exactly the same as halving the O-proj weights (the O-proj is linear and
// 0.5 is exact in binary). So the logits of a zero-gate model must match the
// logits of the identical model with attn_output x 0.5 near-bit-for-bit.
// That pins the application point (pre-O-proj, not the residual), the gate
// magnitude, and the attn_gate weight lookup.
//
// Run: ctest --output-on-failure
#include "tekom/runtime/transformer_executor.h"
#include "tekom/model/llama_model.h"
#include "tekom/model/model_graph_builder.h"
#include "tekom/backend/cpu/cpu_backend.h"
#include "tekom/backend/cpu/cpu_allocator.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "tekom/test/test_common.h"
#include "tekom/core/types.h"
#include "tekom/core/tensor.h"

using namespace tekom;

namespace {

// Tiny dims to keep the test fast (same shape as test_lfm2_shortconv.cpp).
constexpr int64_t E = 8;   // n_embd
constexpr int64_t F = 8;   // n_ff
constexpr int64_t T = 5;   // n_tokens (also n_vocab)
constexpr int64_t N = 4;   // n_head
constexpr int64_t KV = 4;  // n_head_kv (== n_head: no GQA)
constexpr int64_t L = 1;   // one attention layer (gate is per-layer)

// Deterministic pseudo-random in [-1, 1) from an integer seed (xorshift).
// (The lfm2 test's copy of this generator divides by 65536 twice, so it only
// yields [-1, -0.996) — near-constant weights that make RMS-normalized outputs
// collapse across model variants; top-24-bits scaling avoids that.)
float rng(int& seed) {
    // Unsigned shifts: signed left-shift of a negative seed is UB (UBSan).
    // The reinterpretation keeps the exact bit pattern, so the RNG sequence
    // (and every pinned test value) is unchanged.
    seed ^= static_cast<int>(static_cast<unsigned>(seed) << 13);
    seed ^= seed >> 17;
    seed ^= static_cast<int>(static_cast<unsigned>(seed) << 5);
    return static_cast<float>(static_cast<unsigned>(seed) >> 8) / 16777216.0f * 2.0f - 1.0f;
}

std::vector<float> lin_weight(int64_t n, int64_t k, int& seed) {
    std::vector<float> w(static_cast<size_t>(n) * static_cast<size_t>(k));
    for (size_t i = 0; i < w.size(); ++i) w[i] = rng(seed);
    return w;
}

std::vector<float> norm_weight(int64_t n, int& seed) {
    std::vector<float> w(static_cast<size_t>(n));
    for (size_t i = 0; i < w.size(); ++i) w[i] = 1.0f + 0.5f * rng(seed);
    return w;
}

// All variants share one base seed, so every core weight is identical across
// models; the only differences are the attn_gate tensor and (optionally) the
// halved O-proj. gate_mode: 0 = no attn_gate tensor, 1 = all-zero attn_gate,
// 2 = random attn_gate.
std::shared_ptr<llama_model> build_model(int gate_mode, bool half_o) {
    int seed = 12345;
    auto model = std::make_shared<llama_model>(llama_model_config{});

    // Embedding: GGUF shape [n_embd, n_vocab]; flat data [n_vocab, n_embd].
    {
        std::vector<float> w(static_cast<size_t>(T) * E);
        for (size_t i = 0; i < w.size(); ++i) w[i] = rng(seed);
        model->set_weight_data("token_embd", {E, T}, w);
    }
    model->set_weight_data("rms_norm", {E}, norm_weight(E, seed));
    model->set_weight_data("output", {E, T}, lin_weight(T, E, seed));

    const std::string p0 = "blk.0.";
    model->set_weight_data(p0 + "attn_norm", {E}, norm_weight(E, seed));
    model->set_weight_data(p0 + "attn_q", {E, E}, lin_weight(E, E, seed));
    model->set_weight_data(p0 + "attn_k", {E, E}, lin_weight(E, E, seed));
    model->set_weight_data(p0 + "attn_v", {E, E}, lin_weight(E, E, seed));
    {
        auto o = lin_weight(E, E, seed);
        if (half_o) for (auto& v : o) v *= 0.5f;
        model->set_weight_data(p0 + "attn_output", {E, E}, o);
    }
    model->set_weight_data(p0 + "ffn_norm", {E}, norm_weight(E, seed));
    model->set_weight_data(p0 + "ffn_gate", {F, E}, lin_weight(F, E, seed));
    model->set_weight_data(p0 + "ffn_up", {F, E}, lin_weight(F, E, seed));
    model->set_weight_data(p0 + "ffn_down", {E, F}, lin_weight(E, F, seed));

    if (gate_mode != 0) {
        // W_gate shape [n_embd, q_dim] = [E, N*head_dim] = [8, 8].
        std::vector<float> g(static_cast<size_t>(E) * E, 0.0f);
        if (gate_mode == 2) for (auto& v : g) v = rng(seed);
        model->set_weight_data(p0 + "attn_gate", {E, E}, g);
    }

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

std::shared_ptr<TransformerExecutor> make_executor(llama_model& model) {
    static CpuBackend backend;  // must outlive every executor
    auto allocator = std::make_shared<CpuMemoryAllocator>();
    ModelGraph graph = build_model_graph(model);
    auto exec = std::make_shared<TransformerExecutor>(graph, 32, 4, &backend, allocator);
    exec->load_weights(model);
    exec->init_kv_cache(32);
    return exec;
}

llama_batch make_batch() {
    llama_batch b = llama_batch::init(T, 1);
    for (int t = 0; t < T; ++t) {
        b.add_token(static_cast<uint32_t>(t), t, 0, true);
    }
    return b;
}

float max_abs_diff(const Tensor& a, const Tensor& b) {
    int64_t n = a.shape().size();
    if (n != b.shape().size()) return std::numeric_limits<float>::infinity();
    const float* pa = static_cast<const float*>(a.data_ptr());
    const float* pb = static_cast<const float*>(b.data_ptr());
    float d = 0.0f;
    for (int64_t i = 0; i < n; ++i) {
        d = std::max(d, std::fabs(pa[i] - pb[i]));
    }
    return d;
}

bool all_finite(const Tensor& t) {
    int64_t n = t.shape().size();
    const float* p = static_cast<const float*>(t.data_ptr());
    for (int64_t i = 0; i < n; ++i) {
        if (!std::isfinite(p[i])) return false;
    }
    return true;
}

}  // namespace

// Zero gate => sigmoid(0) = 0.5 on every element => the attention output is
// scaled by exactly 0.5 before the O-proj, which equals halving the O-proj
// weights. Must match the half-O model near-bit-for-bit and differ from the
// ungated model (the gate is not a no-op).
TEST(gated_attention_zero_gate_equals_halved_o_proj) {
    auto model_gate = build_model(1, false);
    auto model_none = build_model(0, false);
    auto model_ho   = build_model(0, true);
    auto exec_gate  = make_executor(*model_gate);
    auto exec_none  = make_executor(*model_none);
    auto exec_ho    = make_executor(*model_ho);

    auto l_gate = exec_gate->prefill(make_batch());
    auto l_none = exec_none->prefill(make_batch());
    auto l_ho   = exec_ho->prefill(make_batch());

    CHECK(l_gate.shape().dims[0] == T);
    CHECK(l_gate.shape().dims[1] == T);
    CHECK(all_finite(l_gate));
    CHECK(all_finite(l_none));
    CHECK(all_finite(l_ho));

    const float d_ident = max_abs_diff(l_gate, l_ho);
    const float d_nooop = max_abs_diff(l_gate, l_none);
    std::cout << "  zero-gate vs half-O-proj  max diff: " << d_ident << std::endl;
    std::cout << "  zero-gate vs no-gate      max diff: " << d_nooop << std::endl;
    CHECK(d_ident < 1e-5f);
    CHECK(d_nooop > 1e-3f);
}

// A non-zero (random) gate must run cleanly and change the logits.
TEST(gated_attention_random_gate_changes_logits) {
    auto model_gate = build_model(2, false);
    auto model_none = build_model(0, false);
    auto exec_gate  = make_executor(*model_gate);
    auto exec_none  = make_executor(*model_none);

    auto l_gate = exec_gate->prefill(make_batch());
    auto l_none = exec_none->prefill(make_batch());

    CHECK(all_finite(l_gate));
    CHECK(max_abs_diff(l_gate, l_none) > 1e-3f);
}

TEST_MAIN();
