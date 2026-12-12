// Coverage:
//   transformer_executor.cpp | execute_layer  | shortconv vs attention routing
//   transformer_executor.cpp | execute_shortconv | causal 3-tap conv math +
//     persistent conv state across prefill/decode (the crux of the LFM2
//     shortconv block; the in_proj / out_proj GEMMs reuse the tested
//     dispatch_gemm)
//
// The block math is verified against a hand-computed reference: a causal
// 3-tap kernel [t0, t1, t2] (t0 oldest, t2 the current token — the
// causal_conv1d convention) over a token stream with zero padding,
//     conv_out[t] = t0*bx[t-2] + t1*bx[t-1] + t2*bx[t]   (t < 0 = 0)
// where bx = b*x (the gated in_proj output). The conv state persists across
// batches (HF LFM2 keeps it in the cache) and is per-slot: a group of rows
// whose minimum position is 0 resets only that slot (ADR 0018).
//   Also: 2-stream concurrency — an interleaved prefill/decode timeline on
//   two KV slots keeps each stream's conv state independent (mirrors
//   ssm_concurrent_streams_keep_independent_state in test_ssm.cpp).
//
// Run: ctest --output-on-failure
#include "tekom/runtime/transformer_executor.h"
#include "tekom/model/llama_model.h"
#include "tekom/model/model_graph_builder.h"
#include "tekom/backend/cpu/cpu_backend.h"
#include "tekom/backend/cpu/cpu_allocator.h"

#include <algorithm>
#include <iostream>
#include <tuple>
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
constexpr int64_t L = 2;   // n_layer (one shortconv block + one attention block)

// Deterministic pseudo-random in [-1, 1) from an integer seed (xorshift).
float rng(int& seed) {
    // Unsigned shifts: signed left-shift of a negative seed is UB (UBSan).
    // The reinterpretation keeps the exact bit pattern, so the RNG sequence
    // (and every pinned test value) is unchanged.
    seed ^= static_cast<int>(static_cast<unsigned>(seed) << 13);
    seed ^= seed >> 17;
    seed ^= static_cast<int>(static_cast<unsigned>(seed) << 5);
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
    // conv: [l_cache, n_embd] tap-major (the real LFM2 GGUF layout): tap t is
    // the contiguous row w[t*E .. (t+1)*E].
    {
        std::vector<float> w(static_cast<size_t>(E) * 3);
        for (size_t i = 0; i < w.size(); ++i) w[i] = rng(seed);
        model->set_weight_data(p0 + "shortconv.conv", {3, E}, w);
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

std::shared_ptr<TransformerExecutor> make_executor(llama_model& model,
                                                   int32_t n_slots = 1) {
    static CpuBackend backend;  // must outlive the executor
    auto allocator = std::make_shared<CpuMemoryAllocator>();
    // Build the graph from the model itself: the builder detects the
    // shortconv block by weight presence (shortconv.in_proj) and the rest of
    // the dims from meta — the same path llama_context takes.
    ModelGraph graph = build_model_graph(model);
    auto exec = std::make_shared<TransformerExecutor>(graph, 32, 4, &backend, allocator);
    exec->load_weights(model);
    exec->init_kv_cache(32, "f32", n_slots);
    return exec;
}

llama_batch make_batch() {
    llama_batch b = llama_batch::init(T, 1);
    for (int t = 0; t < T; ++t) {
        b.add_token(static_cast<uint32_t>(t), t, 0, true);
    }
    return b;
}

// Multi-slot batch drivers for the concurrency test (mirror test_ssm.cpp's
// helpers): prefill all tokens at one slot, or decode a multi-row batch of
// (token, position, slot) rows. Returns the flattened [n_rows, T] logits.
std::vector<float> prefill_rows(const std::shared_ptr<TransformerExecutor>& exec,
                                const std::vector<uint32_t>& toks, int32_t slot) {
    llama_batch b = llama_batch::init(static_cast<int32_t>(toks.size()), 2);
    for (size_t i = 0; i < toks.size(); ++i) {
        b.add_token(toks[i], static_cast<int32_t>(i), slot, true);
    }
    Tensor out = exec->prefill(b);
    const float* p = static_cast<const float*>(out.data_ptr());
    return {p, p + out.shape().dims[0] * out.shape().dims[1]};
}

std::vector<float> decode_rows(
    const std::shared_ptr<TransformerExecutor>& exec,
    const std::vector<std::tuple<uint32_t, int32_t, int32_t>>& rows) {
    llama_batch b = llama_batch::init(static_cast<int32_t>(rows.size()), 2);
    for (const auto& r : rows) {
        const auto& [tok, pos, slot] = r;
        b.add_token(tok, pos, slot, true);
    }
    Tensor out = exec->decode(b);
    const float* p = static_cast<const float*>(out.data_ptr());
    return {p, p + out.shape().dims[0] * out.shape().dims[1]};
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

// ── Conv-math reference: a 1-layer shortconv-only model + an explicit-
//    loop re-derivation of the whole block (the 2-layer model above is only
//    checked for finiteness; this one pins the math). ──────────────────────

// One shortconv layer + dense FFN, no attention at all.
std::shared_ptr<llama_model> build_shortconv_model() {
    int seed = 777;
    auto model = std::make_shared<llama_model>(llama_model_config{});
    model->set_weight_data("token_embd", {E, T},
                           [&] { std::vector<float> w(static_cast<size_t>(T) * E);
                                 for (auto& x : w) x = rng(seed); return w; }());
    model->set_weight_data("rms_norm", {E}, norm_weight(E, seed));
    model->set_weight_data("output", {E, T}, lin_weight(T, E, seed));
    const std::string p = "blk.0.";
    model->set_weight_data(p + "attn_norm", {E}, norm_weight(E, seed));
    model->set_weight_data(p + "shortconv.in_proj", {3 * E, E}, lin_weight(3 * E, E, seed));
    model->set_weight_data(p + "shortconv.out_proj", {E, E}, lin_weight(E, E, seed));
    // [l_cache, n_embd] tap-major (the real LFM2 GGUF layout).
    {
        std::vector<float> w(static_cast<size_t>(E) * 3);
        for (auto& x : w) x = rng(seed);
        model->set_weight_data(p + "shortconv.conv", {3, E}, w);
    }
    model->set_weight_data(p + "ffn_norm", {E}, norm_weight(E, seed));
    model->set_weight_data(p + "ffn_gate", {F, E}, lin_weight(F, E, seed));
    model->set_weight_data(p + "ffn_up", {F, E}, lin_weight(F, E, seed));
    model->set_weight_data(p + "ffn_down", {E, F}, lin_weight(E, F, seed));

    llama_model_meta meta;
    meta.n_layer = 1;
    meta.n_embd = static_cast<int32_t>(E);
    meta.n_head = 4;
    meta.n_head_kv = 4;
    meta.n_ff = static_cast<int32_t>(F);
    meta.n_vocab = static_cast<int32_t>(T);
    model->set_meta(meta);
    return model;
}

// Full-model reference: embed -> shortconv block (causal 3-tap conv with a
// persistent (l_cache-1)-row state, zero at the start) -> SwiGLU FFN ->
// final RMSNorm -> head. Same weight conventions as the executor: a [N,K]
// linear is row-major, out[n] = sum_k W[n*K+k] * x[k].
std::vector<float> shortconv_reference(const llama_model& m,
                                       const std::vector<uint32_t>& toks) {
    const auto* emb = m.get_weight_data("token_embd");
    const auto* head = m.get_weight_data("output");
    const auto* f_norm = m.get_weight_data("rms_norm");
    const auto* attn_norm = m.get_weight_data("blk.0.attn_norm");
    const auto* in_proj = m.get_weight_data("blk.0.shortconv.in_proj");
    const auto* conv_w = m.get_weight_data("blk.0.shortconv.conv");
    const auto* out_proj = m.get_weight_data("blk.0.shortconv.out_proj");
    const auto* ffn_norm = m.get_weight_data("blk.0.ffn_norm");
    const auto* gate = m.get_weight_data("blk.0.ffn_gate");
    const auto* up = m.get_weight_data("blk.0.ffn_up");
    const auto* down = m.get_weight_data("blk.0.ffn_down");
    if (!emb || !head || !f_norm || !attn_norm || !in_proj || !conv_w ||
        !out_proj || !ffn_norm || !gate || !up || !down) {
        throw std::runtime_error("reference: missing weight data");
    }
    const float kEps = 1e-6f;  // llama_model_meta default

    std::vector<float> state(static_cast<size_t>(2 * E), 0.0f);  // oldest first
    std::vector<float> logits(static_cast<size_t>(toks.size()) *
                              static_cast<size_t>(T));
    for (size_t t = 0; t < toks.size(); ++t) {
        float x[E];
        for (int d = 0; d < E; ++d)
            x[d] = emb->data()[static_cast<size_t>(toks[t]) *
                               static_cast<size_t>(E) + static_cast<size_t>(d)];

        // Shortconv sublayer: h = x + out_proj(c * conv(b * in_proj(rms(x))))
        float h[E];
        {
            double ss = 0.0;
            for (int d = 0; d < E; ++d)
                ss += static_cast<double>(x[d]) * static_cast<double>(x[d]);
            const float inv = 1.0f / std::sqrt(static_cast<float>(ss / E) + kEps);
            for (int d = 0; d < E; ++d)
                h[d] = x[d] * inv * attn_norm->data()[d];
        }
        float p[3 * E];
        for (int n = 0; n < 3 * E; ++n) {
            float acc = 0.0f;
            for (int d = 0; d < E; ++d)
                acc += in_proj->data()[static_cast<size_t>(n * E + d)] * h[d];
            p[n] = acc;
        }
        const float* b = p;
        const float* c = p + E;
        const float* xr = p + 2 * E;
        float bx[E];
        for (int d = 0; d < E; ++d) bx[d] = b[d] * xr[d];
        // Causal 3-tap: taps[0] oldest ... taps[2] current; state holds the
        // two previous rows (zero before the batch), pushed AFTER the conv.
        float conv[E];
        for (int d = 0; d < E; ++d) {
            float acc = conv_w->data()[d] * state[static_cast<size_t>(d)] +
                        conv_w->data()[E + d] * state[static_cast<size_t>(E + d)];
            acc += conv_w->data()[2 * E + d] * bx[d];
            conv[d] = acc;
        }
        std::memcpy(state.data() + 0, state.data() + E,
                    static_cast<size_t>(E) * sizeof(float));
        std::memcpy(state.data() + E, bx, static_cast<size_t>(E) * sizeof(float));
        for (int d = 0; d < E; ++d) {
            float acc = 0.0f;
            for (int e = 0; e < E; ++e)
                acc += out_proj->data()[static_cast<size_t>(d * E + e)] *
                       c[e] * conv[e];
            x[d] += acc;
        }

        // Dense SwiGLU FFN sublayer.
        float h2[E];
        {
            double ss = 0.0;
            for (int d = 0; d < E; ++d)
                ss += static_cast<double>(x[d]) * static_cast<double>(x[d]);
            const float inv = 1.0f / std::sqrt(static_cast<float>(ss / E) + kEps);
            for (int d = 0; d < E; ++d)
                h2[d] = x[d] * inv * ffn_norm->data()[d];
        }
        float mm[F];
        for (int i = 0; i < F; ++i) {
            float ag = 0.0f, au = 0.0f;
            for (int d = 0; d < E; ++d) {
                ag += gate->data()[static_cast<size_t>(i * E + d)] * h2[d];
                au += up->data()[static_cast<size_t>(i * E + d)] * h2[d];
            }
            const float s = ag / (1.0f + std::exp(-ag));
            mm[i] = s * au;
        }
        for (int d = 0; d < E; ++d) {
            float acc = 0.0f;
            for (int i = 0; i < F; ++i)
                acc += down->data()[static_cast<size_t>(d * F + i)] * mm[i];
            x[d] += acc;
        }

        // Final RMSNorm + head (all scale knobs at their 1.0/1e-6 defaults).
        float fin[E];
        {
            double ss = 0.0;
            for (int d = 0; d < E; ++d)
                ss += static_cast<double>(x[d]) * static_cast<double>(x[d]);
            const float inv = 1.0f / std::sqrt(static_cast<float>(ss / E) + kEps);
            for (int d = 0; d < E; ++d)
                fin[d] = x[d] * inv * f_norm->data()[d];
        }
        for (int v = 0; v < T; ++v) {
            float acc = 0.0f;
            for (int d = 0; d < E; ++d)
                acc += fin[d] * head->data()[static_cast<size_t>(v * E + d)];
            logits[static_cast<size_t>(t) * static_cast<size_t>(T) +
                   static_cast<size_t>(v)] = acc;
        }
    }
    return logits;
}

// ── Test: the block matches the hand-computed reference ──────────────────
TEST(shortconv_matches_reference) {
    auto model = build_shortconv_model();
    const std::vector<uint32_t> toks = {0, 1, 2, 4, 3};
    auto exec = make_executor(*model);
    CHECK(exec->is_shortconv_layer(0));

    llama_batch b = llama_batch::init(static_cast<int32_t>(toks.size()), 1);
    for (size_t i = 0; i < toks.size(); ++i)
        b.add_token(toks[i], static_cast<int32_t>(i), 0, true);
    auto logits = exec->prefill(b);
    CHECK(logits.shape().dims[0] == static_cast<int64_t>(toks.size()));
    CHECK(logits.shape().dims[1] == T);

    auto want = shortconv_reference(*model, toks);
    const float* lp = static_cast<const float*>(logits.data_ptr());
    double max_err = 0.0;
    for (size_t i = 0; i < want.size(); ++i)
        max_err = std::max(max_err, std::abs(static_cast<double>(lp[i]) -
                                             static_cast<double>(want[i])));
    std::cout << "  shortconv vs reference max err: " << max_err << std::endl;
    CHECK(max_err < 1e-4);
}

// ── Decode-after-prefill: the persistent conv state round trip ───────────
TEST(shortconv_decode_continues_prefill) {
    auto model = build_shortconv_model();

    // Leg A: prefill all three at once; take the LAST row (position 2).
    {
        auto execA = make_executor(*model);
        llama_batch b = llama_batch::init(3, 1);
        for (int t = 0; t < 3; ++t) b.add_token(static_cast<uint32_t>(t + 1), t, 0, true);
        auto full = execA->prefill(b);
        const float* rowA =
            static_cast<const float*>(full.data_ptr()) +
            2 * T;  // last of the 3 rows

        // Leg B: prefill two, decode the third (conv state must carry over).
        auto execB = make_executor(*model);
        llama_batch p2 = llama_batch::init(2, 1);
        p2.add_token(1, 0, 0, true);
        p2.add_token(2, 1, 0, true);
        execB->prefill(p2);
        llama_batch db = llama_batch::init(1, 1);
        db.add_token(3, 2, 0, true);
        auto rowBt = execB->decode(db);
        const float* rowB = static_cast<const float*>(rowBt.data_ptr());

        double max_err = 0.0;
        for (int v = 0; v < T; ++v)
            max_err = std::max(max_err,
                               std::abs(static_cast<double>(rowB[v]) -
                                        static_cast<double>(rowA[v])));
        std::cout << "  decode-after-prefill max err: " << max_err << std::endl;
        // M==1 GEMV vs M>1 matmul accumulate differently — tight, not exact.
        CHECK(max_err < 1e-5);
    }

    // A fresh prefill at position 0 starts from ZERO conv state: token 3
    // alone matches the single-token reference.
    {
        auto execC = make_executor(*model);
        llama_batch b = llama_batch::init(1, 1);
        b.add_token(3, 0, 0, true);
        auto solo = execC->prefill(b);
        auto want = shortconv_reference(*model, {3});
        const float* sp = static_cast<const float*>(solo.data_ptr());
        double max_err = 0.0;
        for (int v = 0; v < T; ++v)
            max_err = std::max(max_err, std::abs(static_cast<double>(sp[v]) -
                                                 static_cast<double>(
                                                     want[static_cast<size_t>(v)])));
        CHECK(max_err < 1e-4);
    }
}

// ── Concurrency: two interleaved streams keep independent conv state ─────
// The per-slot-state pattern (ADR 0018) on the shortconv family, mirroring
// ssm_concurrent_streams_keep_independent_state: B's pos-0 prefill on slot 1
// must not wipe A's tail, a mixed decode batch's rows must match the solo
// runs, and an out-of-range seq_id must be rejected loudly with state intact.
// Token ids are in [0, T=5). Tolerances: 1e-5 single-row, 1e-4 mixed batch
// (M==1 GEMV vs M>1 matmul accumulate differently).
TEST(shortconv_two_streams_keep_independent_state) {
    auto model = build_shortconv_model();
    const std::vector<uint32_t> a = {1, 2, 3, 4};   // slot 0 timeline
    const std::vector<uint32_t> b = {2, 3, 4};      // slot 1 timeline
    const std::vector<uint32_t> a_dec = {0, 1, 2};  // positions 4, 5, 6
    const std::vector<uint32_t> b_dec = {1, 0};     // positions 3, 4

    auto max_diff = [](const std::vector<float>& x, const std::vector<float>& y) {
        double m = 0.0;
        for (size_t i = 0; i < std::min(x.size(), y.size()); ++i) {
            m = std::max(m, std::abs(static_cast<double>(x[i]) -
                                     static_cast<double>(y[i])));
        }
        return m;
    };
    auto argmax = [](const std::vector<float>& x) {
        return static_cast<int64_t>(
            std::max_element(x.begin(), x.end()) - x.begin());
    };
    auto row = [&](const std::vector<float>& flat, int64_t j) {
        return std::vector<float>(flat.begin() + j * T, flat.begin() + (j + 1) * T);
    };

    // Solo references: each timeline alone, fresh 1-slot executors.
    auto solo_a = make_executor(*model);
    prefill_rows(solo_a, a, 0);
    const std::vector<float> ref_a4 = decode_rows(solo_a, {{a_dec[0], 4, 0}});
    const std::vector<float> ref_a5 = decode_rows(solo_a, {{a_dec[1], 5, 0}});
    const std::vector<float> ref_a6 = decode_rows(solo_a, {{a_dec[2], 6, 0}});
    auto solo_b = make_executor(*model);
    prefill_rows(solo_b, b, 0);
    const std::vector<float> ref_b3 = decode_rows(solo_b, {{b_dec[0], 3, 0}});
    const std::vector<float> ref_b4 = decode_rows(solo_b, {{b_dec[1], 4, 0}});

    // Dual executor (2 slots), interleaved timeline.
    auto dual = make_executor(*model, 2);
    prefill_rows(dual, a, 0);

    // Sanity: A's first decode (before B exists) matches solo — holds today.
    const std::vector<float> got_a4 = decode_rows(dual, {{a_dec[0], 4, 0}});
    double err = max_diff(got_a4, ref_a4);
    std::cout << "  A@4 vs solo: " << err << std::endl;
    CHECK(err < 1e-5);

    // B's pos-0 prefill on slot 1 must NOT touch A's state.
    prefill_rows(dual, b, 1);
    const std::vector<float> got_a5 = decode_rows(dual, {{a_dec[1], 5, 0}});
    err = max_diff(got_a5, ref_a5);
    std::cout << "  A@5 after B prefill vs solo: " << err << std::endl;
    CHECK(err < 1e-5);

    // One mixed decode batch: A@6 (slot 0) + B@3 (slot 1).
    const std::vector<float> mixed =
        decode_rows(dual, {{a_dec[2], 6, 0}, {b_dec[0], 3, 1}});
    const std::vector<float> row_a = row(mixed, 0);
    const std::vector<float> row_b = row(mixed, 1);
    err = max_diff(row_a, ref_a6);
    std::cout << "  mixed A@6 vs solo: " << err << std::endl;
    CHECK(err < 1e-4);
    CHECK(argmax(row_a) == argmax(ref_a6));
    err = max_diff(row_b, ref_b3);
    std::cout << "  mixed B@3 vs solo: " << err << std::endl;
    CHECK(err < 1e-4);
    CHECK(argmax(row_b) == argmax(ref_b3));

    // Out-of-range seq_id: rejected loudly, before any state mutation.
    bool threw = false;
    try {
        decode_rows(dual, {{4, 7, 2}});
    } catch (const std::runtime_error& e) {
        threw = true;
        std::string msg = e.what();
        CHECK(msg.find("out of range") != std::string::npos);
    }
    CHECK(threw);
    // State intact after the rejected batch: B continues correctly.
    const std::vector<float> got_b4 = decode_rows(dual, {{b_dec[1], 4, 1}});
    err = max_diff(got_b4, ref_b4);
    std::cout << "  B@4 after rejected OOB batch vs solo: " << err << std::endl;
    CHECK(err < 1e-5);
}

TEST_MAIN();
