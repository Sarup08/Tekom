// Coverage:
//   Kimi-Linear (Q7.2): hybrid Kimi Delta Attention (KDA, a gated
//   delta-net recurrent kernel — the new execute_kda) + no-RoPE MLA, a
//   leading dense FFN then MoE, PLAIN residual (the standard in+sublayer,
//   NOT the MiniMax norm-residual). Synthetic 2-layer model through the real
//   builder + CPU/Metal executor:
//     layer 0 = no-RoPE MLA (fused attn_kv_b latent path) + dense FFN
//     layer 1 = KDA (fused QKV, causal depthwise conv + siLU, L2-normed
//               q/k, per-head d×d gated delta-rule recurrence, o_norm·sigmoid
//               gate) + MoE (sigmoid top-k routing × routed_scaling_factor,
//               shared experts unscaled)
//   Checked against an in-test reference that re-derives every step from the
//   llama.cpp kimi-linear.cpp math, plus a prefill-then-decode state
//   round-trip (the persistent delta-rule state + conv tails).
//   Also: 2-stream concurrency — an interleaved prefill/decode timeline on
//   two KV slots keeps each stream's KDA state independent (mirrors
//   ssm_concurrent_streams_keep_independent_state in test_ssm.cpp).
//   NOTE: synthetic bar (no local Kimi-Linear model — 48B). The reference is
//   an independent transcription of the reference math; the test pins tekom's
//   internal consistency + cross-backend parity, not real-model output.
//   Real-model smoke is a deferred follow-up.
// Run: ctest --output-on-failure
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "tekom/core/tensor.h"
#include "tekom/model/llama_context.h"
#include "tekom/model/llama_model.h"
#include "tekom/model/model_graph_builder.h"
#include "tekom/runtime/transformer_executor.h"
#include "tekom/backend/cpu/cpu_backend.h"
#include "tekom/backend/cpu/cpu_allocator.h"
#ifdef HAVE_METAL
#include "tekom/backend/metal/metal_backend.h"
#endif
#include "tekom/test/test_common.h"

using namespace tekom;

namespace {

// ── Dims ─────────────────────────────────────────────────────────────────
const int32_t kE = 16;      // n_embd
const int32_t kV = 24;      // n_vocab
const int32_t kNL = 2;      // layers: 0 = MLA + dense FFN, 1 = KDA + MoE
const int32_t kH = 2;       // n_head (both layers)
const float kEps = 1e-5f;   // norm epsilon

// Layer 0 (MLA) dims — all shape-derived by the builder (innermost-first):
const int32_t kNope = 3;    // qk_nope_dim (per head)
const int32_t kRope = 2;    // qk_rope_dim (shared k-rope)
const int32_t kMlaHD = kNope + kRope;  // 5 = q/k width = KV cache + flash dim
const int32_t kVDim = 3;    // v_dim per head (O-proj input = kH*kVDim)
const int32_t kKvLora = 4;  // kv_lora_rank (latent width)
const int32_t kFD = 8;      // layer-0 dense FFN width

// Layer 1 (KDA) dims:
const int32_t kD = 4;       // kda_head_dim (per-head dim d)
const int32_t kDInner = kH * kD;  // 8 = Q/K/V width
const int32_t kConvK = 3;   // kda_conv_k (causal conv kernel width)

// Layer 1 (MoE) dims:
const int32_t kF = 6;       // per-expert FFN width
const int32_t kNE = 4;      // routed experts
const int32_t kTK = 2;      // top_k
const int32_t kSH = 4;      // shared-expert width
const float kScale = 2.446f;  // routed_scaling_factor (Kimi-Linear)

float silu_f(float x) { return x / (1.0f + std::exp(-x)); }

// y[b] = sum_a W[b*K + a] * x[a]  for b in [0, N)  (W is [K, N] innermost-
// first, the GGUF layout). Centralizes the gemm so the reference stays small.
void gemm_rows(const float* W, int K, int N, const float* x, float* y) {
    for (int b = 0; b < N; ++b) {
        float acc = 0.0f;
        for (int a = 0; a < K; ++a)
            acc += W[b * K + a] * x[a];
        y[b] = acc;
    }
}

std::shared_ptr<llama_model> make_kimi_model() {
    auto model = std::make_shared<llama_model>(llama_model_config{});
    std::mt19937 rng(9201);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    auto rnd = [&](size_t n) {
        std::vector<float> v(n);
        for (auto& x : v) x = dist(rng);
        return v;
    };

    model->set_weight_data("token_embd", {kE, kV},
                           rnd(static_cast<size_t>(kE) * kV));
    model->set_weight_data("output", {kE, kV},
                           rnd(static_cast<size_t>(kE) * kV));
    model->set_weight_data("output_norm", {kE}, rnd(static_cast<size_t>(kE)));

    // Layer 0: no-RoPE MLA (fused attn_kv_b latent path) + dense FFN.
    {
        const std::string p = "blk.0.";
        model->set_weight_data(p + "attn_norm", {kE}, rnd(static_cast<size_t>(kE)));
        model->set_weight_data(p + "attn_q", {kE, kH * kMlaHD},
                               rnd(static_cast<size_t>(kE) * kH * kMlaHD));
        model->set_weight_data(p + "attn_kv_a_mqa", {kE, kKvLora + kRope},
                               rnd(static_cast<size_t>(kE) * (kKvLora + kRope)));
        model->set_weight_data(p + "attn_kv_a_norm", {kKvLora},
                               rnd(static_cast<size_t>(kKvLora)));
        model->set_weight_data(p + "attn_kv_b",
                               {kKvLora, kH * (kNope + kVDim)},
                               rnd(static_cast<size_t>(kKvLora) *
                                   kH * (kNope + kVDim)));
        model->set_weight_data(p + "attn_output", {kH * kVDim, kE},
                               rnd(static_cast<size_t>(kH * kVDim) * kE));
        // Dense FFN (first_k_dense_replace = 1).
        model->set_weight_data(p + "ffn_norm", {kE}, rnd(static_cast<size_t>(kE)));
        model->set_weight_data(p + "ffn_gate", {kE, kFD},
                               rnd(static_cast<size_t>(kE) * kFD));
        model->set_weight_data(p + "ffn_up", {kE, kFD},
                               rnd(static_cast<size_t>(kE) * kFD));
        model->set_weight_data(p + "ffn_down", {kFD, kE},
                               rnd(static_cast<size_t>(kFD) * kE));
    }

    // Layer 1: KDA (fused QKV + SSM/conv/gate tensors) + MoE (routed + shared).
    {
        const std::string p = "blk.1.";
        model->set_weight_data(p + "attn_norm", {kE}, rnd(static_cast<size_t>(kE)));
        model->set_weight_data(p + "attn_qkv", {kE, 3 * kDInner},
                               rnd(static_cast<size_t>(kE) * 3 * kDInner));
        model->set_weight_data(p + "ssm_f_a", {kE, kD},
                               rnd(static_cast<size_t>(kE) * kD));
        model->set_weight_data(p + "ssm_f_b", {kD, kDInner},
                               rnd(static_cast<size_t>(kD) * kDInner));
        model->set_weight_data(p + "ssm_g_a", {kE, kD},
                               rnd(static_cast<size_t>(kE) * kD));
        model->set_weight_data(p + "ssm_g_b", {kD, kDInner},
                               rnd(static_cast<size_t>(kD) * kDInner));
        model->set_weight_data(p + "ssm_beta", {kE, kH},
                               rnd(static_cast<size_t>(kE) * kH));
        model->set_weight_data(p + "ssm_a", {kH}, rnd(static_cast<size_t>(kH)));
        model->set_weight_data(p + "ssm_dt", {kDInner},
                               rnd(static_cast<size_t>(kDInner)));
        model->set_weight_data(p + "ssm_norm", {kD}, rnd(static_cast<size_t>(kD)));
        model->set_weight_data(p + "ssm_conv1d_q", {kConvK, kDInner},
                               rnd(static_cast<size_t>(kConvK) * kDInner));
        model->set_weight_data(p + "ssm_conv1d_k", {kConvK, kDInner},
                               rnd(static_cast<size_t>(kConvK) * kDInner));
        model->set_weight_data(p + "ssm_conv1d_v", {kConvK, kDInner},
                               rnd(static_cast<size_t>(kConvK) * kDInner));
        model->set_weight_data(p + "attn_output", {kDInner, kE},
                               rnd(static_cast<size_t>(kDInner) * kE));
        // MoE: router, expert-major 3D tensors (each expert a contiguous
        // [N, K] slice), and a fused shared expert (unscaled).
        model->set_weight_data(p + "ffn_norm", {kE}, rnd(static_cast<size_t>(kE)));
        model->set_weight_data(p + "ffn_gate_inp", {kE, kNE},
                               rnd(static_cast<size_t>(kE) * kNE));
        model->set_weight_data(p + "ffn_gate_exps", {kE, kF, kNE},
                               rnd(static_cast<size_t>(kE) * kF * kNE));
        model->set_weight_data(p + "ffn_up_exps", {kE, kF, kNE},
                               rnd(static_cast<size_t>(kE) * kF * kNE));
        model->set_weight_data(p + "ffn_down_exps", {kF, kE, kNE},
                               rnd(static_cast<size_t>(kF) * kE * kNE));
        model->set_weight_data(p + "ffn_gate_shexp", {kE, kSH},
                               rnd(static_cast<size_t>(kE) * kSH));
        model->set_weight_data(p + "ffn_up_shexp", {kE, kSH},
                               rnd(static_cast<size_t>(kE) * kSH));
        model->set_weight_data(p + "ffn_down_shexp", {kSH, kE},
                               rnd(static_cast<size_t>(kSH) * kE));
    }

    llama_model_meta meta;
    meta.arch_id = llama_arch::KIMI_LINEAR;
    meta.n_vocab = kV;
    meta.n_embd = kE;
    meta.n_layer = kNL;
    meta.n_head = kH;
    meta.n_head_kv = kH;
    meta.n_ff = kFD;
    meta.expert_used_count = kTK;
    meta.expert_weights_scale = kScale;
    meta.norm_eps = kEps;
    model->set_meta(meta);
    return model;
}

// ── Executor plumbing (backend-agnostic: CPU or Metal) ──────────────────
std::vector<float> run_kimi(IBackend* backend, IMemoryAllocator* backend_alloc,
                            const std::shared_ptr<llama_model>& model,
                            const std::vector<uint32_t>& toks) {
    ModelGraph graph = build_model_graph(*model);
    if (graph.layers.empty()) throw std::runtime_error("empty graph");
    auto kv = std::make_unique<llama_kv_cache_view>(
        static_cast<int32_t>(graph.layers.size()) * graph.loop_factor,
        graph.layers[0].attn.n_head_kv, graph.layers[0].attn.head_dim, 64, 16, 1);
    std::shared_ptr<IMemoryAllocator> allocator;
    if (backend_alloc) {
        allocator = std::shared_ptr<IMemoryAllocator>(backend_alloc,
                                                      [](IMemoryAllocator*) {});
    } else {
        allocator = std::make_shared<CpuMemoryAllocator>();
    }
    TransformerExecutor executor(graph, 64, kv->block_size(), backend, allocator);
    executor.load_weights(*model);
    executor.attach_kv_cache(kv.get());

    llama_batch b = llama_batch::init(static_cast<int32_t>(toks.size()), 1);
    for (size_t i = 0; i < toks.size(); ++i)
        b.add_token(toks[i], static_cast<int32_t>(i), 0, true);
    Tensor out = executor.prefill(b);
    const int64_t d0 = out.shape().dims[0];
    const int64_t d1 = out.shape().dims[1];
    const float* p = static_cast<const float*>(out.data_ptr());
    return {p, p + d0 * d1};
}

// Prefill `pre`, then decode ONE token at position pre.size(); returns the
// single decode row (exercises the persistent KDA delta-rule state + conv
// tails).
std::vector<float> prefill_then_decode_kimi(const std::shared_ptr<llama_model>& model,
                                            const std::vector<uint32_t>& pre,
                                            uint32_t dec_tok) {
    ModelGraph graph = build_model_graph(*model);
    auto kv = std::make_unique<llama_kv_cache_view>(
        static_cast<int32_t>(graph.layers.size()) * graph.loop_factor,
        graph.layers[0].attn.n_head_kv, graph.layers[0].attn.head_dim, 64, 16, 1);
    CpuBackend backend;
    std::shared_ptr<IMemoryAllocator> allocator = std::make_shared<CpuMemoryAllocator>();
    TransformerExecutor executor(graph, 64, kv->block_size(), &backend, allocator);
    executor.load_weights(*model);
    executor.attach_kv_cache(kv.get());

    llama_batch pb = llama_batch::init(static_cast<int32_t>(pre.size()), 1);
    for (size_t i = 0; i < pre.size(); ++i)
        pb.add_token(pre[i], static_cast<int32_t>(i), 0, true);
    (void)executor.prefill(pb);

    llama_batch db = llama_batch::init(1, 1);
    db.add_token(dec_tok, static_cast<int32_t>(pre.size()), 0, true);
    Tensor out = executor.decode(db);
    const int64_t d1 = out.shape().dims[1];
    const float* p = static_cast<const float*>(out.data_ptr());
    return {p, p + d1};
}

// ── Concurrency harness (ADR 0018): multi-slot executor + row drivers ────
struct KimiEnv {
    std::unique_ptr<llama_kv_cache_view> kv;  // declared first: outlives exec
    std::unique_ptr<TransformerExecutor> exec;
};

KimiEnv make_kimi_env(const std::shared_ptr<llama_model>& model, int32_t n_slots) {
    static CpuBackend backend;  // must outlive every executor
    ModelGraph graph = build_model_graph(*model);
    KimiEnv env;
    env.kv = std::make_unique<llama_kv_cache_view>(
        static_cast<int32_t>(graph.layers.size()) * graph.loop_factor,
        graph.layers[0].attn.n_head_kv, graph.layers[0].attn.head_dim, 64, 16,
        n_slots);
    env.exec = std::make_unique<TransformerExecutor>(
        graph, 64, env.kv->block_size(), &backend,
        std::make_shared<CpuMemoryAllocator>());
    env.exec->load_weights(*model);
    env.exec->attach_kv_cache(env.kv.get());
    return env;
}

// Multi-slot batch drivers (mirror test_ssm.cpp's helpers): prefill all
// tokens at one slot, or decode a multi-row batch of (token, position, slot)
// rows. Returns the flattened [n_rows, kV] logits.
std::vector<float> prefill_rows(KimiEnv& env, const std::vector<uint32_t>& toks,
                                int32_t slot) {
    llama_batch b = llama_batch::init(static_cast<int32_t>(toks.size()), 2);
    for (size_t i = 0; i < toks.size(); ++i)
        b.add_token(toks[i], static_cast<int32_t>(i), slot, true);
    Tensor out = env.exec->prefill(b);
    const float* p = static_cast<const float*>(out.data_ptr());
    return {p, p + out.shape().dims[0] * out.shape().dims[1]};
}

std::vector<float> decode_rows(
    KimiEnv& env, const std::vector<std::tuple<uint32_t, int32_t, int32_t>>& rows) {
    llama_batch b = llama_batch::init(static_cast<int32_t>(rows.size()), 2);
    for (const auto& r : rows) {
        const auto& [tok, pos, slot] = r;
        b.add_token(tok, pos, slot, true);
    }
    Tensor out = env.exec->decode(b);
    const float* p = static_cast<const float*>(out.data_ptr());
    return {p, p + out.shape().dims[0] * out.shape().dims[1]};
}

// ── Reference (independent re-derivation of the kimi-linear.cpp math) ───
// GGUF tensors are innermost-first: {A,B} element (a,b) at b*A+a; the 3D MoE
// tensors are expert-major, each expert a contiguous [N, K] slice. y = x @ W^T
// over {K,N}: y[n] = sum_k W[n*K + k]*x[k] (via gemm_rows).
//
// Plain residual throughout (out = sublayer + in); the Kimi arch does not use
// the MiniMax norm-residual.
std::vector<float> kimi_reference(const llama_model& m,
                                  const std::vector<uint32_t>& toks) {
    const size_t KE = static_cast<size_t>(kE);
    const float eps = kEps;

    const auto* emb = m.get_weight_data("token_embd");
    const auto* head = m.get_weight_data("output");
    const auto* out_norm = m.get_weight_data("output_norm");
    // Layer 0 (MLA + dense FFN).
    const auto* l0_norm = m.get_weight_data("blk.0.attn_norm");
    const auto* l0_q = m.get_weight_data("blk.0.attn_q");
    const auto* l0_kva = m.get_weight_data("blk.0.attn_kv_a_mqa");
    const auto* l0_kvan = m.get_weight_data("blk.0.attn_kv_a_norm");
    const auto* l0_kvb = m.get_weight_data("blk.0.attn_kv_b");
    const auto* l0_o = m.get_weight_data("blk.0.attn_output");
    const auto* l0_ffn_norm = m.get_weight_data("blk.0.ffn_norm");
    const auto* l0_gate = m.get_weight_data("blk.0.ffn_gate");
    const auto* l0_up = m.get_weight_data("blk.0.ffn_up");
    const auto* l0_down = m.get_weight_data("blk.0.ffn_down");
    // Layer 1 (KDA + MoE).
    const auto* l1_norm = m.get_weight_data("blk.1.attn_norm");
    const auto* l1_qkv = m.get_weight_data("blk.1.attn_qkv");
    const auto* l1_cwq = m.get_weight_data("blk.1.ssm_conv1d_q");
    const auto* l1_cwk = m.get_weight_data("blk.1.ssm_conv1d_k");
    const auto* l1_cwv = m.get_weight_data("blk.1.ssm_conv1d_v");
    const auto* l1_fa = m.get_weight_data("blk.1.ssm_f_a");
    const auto* l1_fb = m.get_weight_data("blk.1.ssm_f_b");
    const auto* l1_ga = m.get_weight_data("blk.1.ssm_g_a");
    const auto* l1_gb = m.get_weight_data("blk.1.ssm_g_b");
    const auto* l1_beta = m.get_weight_data("blk.1.ssm_beta");
    const auto* l1_a = m.get_weight_data("blk.1.ssm_a");
    const auto* l1_dt = m.get_weight_data("blk.1.ssm_dt");
    const auto* l1_onrm = m.get_weight_data("blk.1.ssm_norm");
    const auto* l1_o = m.get_weight_data("blk.1.attn_output");
    const auto* l1_ffn_norm = m.get_weight_data("blk.1.ffn_norm");
    const auto* l1_router = m.get_weight_data("blk.1.ffn_gate_inp");
    const auto* l1_gate_e = m.get_weight_data("blk.1.ffn_gate_exps");
    const auto* l1_up_e = m.get_weight_data("blk.1.ffn_up_exps");
    const auto* l1_down_e = m.get_weight_data("blk.1.ffn_down_exps");
    const auto* l1_gate_sh = m.get_weight_data("blk.1.ffn_gate_shexp");
    const auto* l1_up_sh = m.get_weight_data("blk.1.ffn_up_shexp");
    const auto* l1_down_sh = m.get_weight_data("blk.1.ffn_down_shexp");
    if (!emb || !head || !out_norm || !l0_norm || !l0_q || !l0_kva || !l0_kvan ||
        !l0_kvb || !l0_o || !l0_ffn_norm || !l0_gate || !l0_up || !l0_down ||
        !l1_norm || !l1_qkv || !l1_cwq || !l1_cwk || !l1_cwv || !l1_fa || !l1_fb ||
        !l1_ga || !l1_gb || !l1_beta || !l1_a || !l1_dt || !l1_onrm || !l1_o ||
        !l1_ffn_norm || !l1_router || !l1_gate_e || !l1_up_e || !l1_down_e ||
        !l1_gate_sh || !l1_up_sh || !l1_down_sh) {
        throw std::runtime_error("reference: missing weights");
    }

    const size_t T = toks.size();
    std::vector<float> resid(T * KE);
    for (size_t t = 0; t < T; ++t)
        for (int d = 0; d < kE; ++d)
            resid[t * KE + static_cast<size_t>(d)] =
                emb->data()[static_cast<size_t>(toks[t]) * KE + static_cast<size_t>(d)];

    // RMS over the full n_embd row (gamma applied), matching apply_stage_norm.
    auto rms_row = [&eps](const float* x, const float* gamma, float* out) {
        double ss = 0.0;
        for (int d = 0; d < kE; ++d)
            ss += static_cast<double>(x[d]) * static_cast<double>(x[d]);
        const float inv =
            1.0f / std::sqrt(static_cast<float>(ss / kE) + eps);
        for (int d = 0; d < kE; ++d) out[d] = x[d] * inv * gamma[d];
    };

    // Persistent KDA state (the delta-rule S_h + conv tails), reset once for
    // the sequence (the executor resets on min_pos == 0).
    std::vector<float> la(static_cast<size_t>(kH) * kD * kD, 0.0f);
    std::vector<float> qtail(static_cast<size_t>(kConvK - 1) * kDInner, 0.0f);
    std::vector<float> ktail(static_cast<size_t>(kConvK - 1) * kDInner, 0.0f);
    std::vector<float> vtail(static_cast<size_t>(kConvK - 1) * kDInner, 0.0f);

    // ── Layer 0: no-RoPE MLA (batched) + dense FFN ───────────────────────
    {
        std::vector<float> h(T * KE);
        for (size_t t = 0; t < T; ++t)
            rms_row(&resid[t * KE], l0_norm->data(), &h[t * KE]);
        // q = Wq@h [kH*kMlaHD]; kva = Wkva@h [kKvLora + kRope].
        std::vector<float> qf(T * static_cast<size_t>(kH * kMlaHD));
        std::vector<float> kva(T * static_cast<size_t>(kKvLora + kRope));
        for (size_t t = 0; t < T; ++t) {
            const float* ht = &h[t * KE];
            gemm_rows(l0_q->data(), kE, kH * kMlaHD, ht, &qf[t * kH * kMlaHD]);
            gemm_rows(l0_kva->data(), kE, kKvLora + kRope, ht,
                      &kva[t * (kKvLora + kRope)]);
        }
        // latent RMSNorm (attn_kv_a_norm) over the leading kKvLora block; the
        // trailing kRope is the shared k-rope.
        std::vector<float> latent(T * static_cast<size_t>(kKvLora));
        std::vector<float> k_rope(T * static_cast<size_t>(kRope));
        for (size_t t = 0; t < T; ++t) {
            const float* src = &kva[t * (kKvLora + kRope)];
            double ss = 0.0;
            for (int i = 0; i < kKvLora; ++i)
                ss += static_cast<double>(src[i]) * static_cast<double>(src[i]);
            const float inv =
                1.0f / std::sqrt(static_cast<float>(ss / kKvLora) + eps);
            for (int i = 0; i < kKvLora; ++i)
                latent[t * kKvLora + static_cast<size_t>(i)] =
                    src[i] * inv * l0_kvan->data()[i];
            for (int i = 0; i < kRope; ++i)
                k_rope[t * kRope + static_cast<size_t>(i)] = src[kKvLora + i];
        }
        // kvb = Wkvb@latent [kH*(kNope+kVDim)]: per head k_nope then v.
        std::vector<float> kvb(T * static_cast<size_t>(kH * (kNope + kVDim)));
        for (size_t t = 0; t < T; ++t)
            gemm_rows(l0_kvb->data(), kKvLora, kH * (kNope + kVDim),
                      &latent[t * kKvLora], &kvb[t * (kH * (kNope + kVDim))]);
        // Causal attention per (t, h) over j<=t, scale 1/sqrt(head_dim). K_j[h]
        // = [k_nope_j[h] | k_rope_j]; V_j[h] = v_j[h] (the head_dim padding is
        // 0 and scores zero, so only the kVDim value dims contribute).
        const float scale = 1.0f / std::sqrt(static_cast<float>(kMlaHD));
        std::vector<float> attn_out(T * static_cast<size_t>(kH * kVDim));
        for (size_t t = 0; t < T; ++t) {
            for (int hH = 0; hH < kH; ++hH) {
                const float* qr = &qf[(t * kH + static_cast<size_t>(hH)) * kMlaHD];
                std::vector<float> sc(t + 1);
                float mx = -1e30f;
                for (size_t j = 0; j <= t; ++j) {
                    const float* kn =
                        &kvb[j * static_cast<size_t>(kH * (kNope + kVDim)) +
                             static_cast<size_t>(hH) * kNope];
                    const float* kr = &k_rope[j * kRope];
                    float dot = 0.0f;
                    for (int i = 0; i < kNope; ++i) dot += qr[i] * kn[i];
                    for (int i = 0; i < kRope; ++i) dot += qr[kNope + i] * kr[i];
                    sc[j] = scale * dot;
                    mx = std::max(mx, sc[j]);
                }
                float sum = 0.0f;
                for (size_t j = 0; j <= t; ++j) { sc[j] = std::exp(sc[j] - mx); sum += sc[j]; }
                for (int v = 0; v < kVDim; ++v) {
                    float acc = 0.0f;
                    for (size_t j = 0; j <= t; ++j) {
                        const float* vv =
                            &kvb[j * static_cast<size_t>(kH * (kNope + kVDim)) +
                                 static_cast<size_t>(kH * kNope) +
                                 static_cast<size_t>(hH) * kVDim + static_cast<size_t>(v)];
                        acc += sc[j] * (*vv);
                    }
                    attn_out[(t * kH + static_cast<size_t>(hH)) * kVDim +
                             static_cast<size_t>(v)] = acc / sum;
                }
            }
        }
        // O projection + PLAIN residual, then dense SwiGLU FFN + PLAIN residual.
        for (size_t t = 0; t < T; ++t) {
            float attn_p[kE];
            gemm_rows(l0_o->data(), kH * kVDim, kE,
                      &attn_out[t * kH * kVDim], attn_p);
            for (int d = 0; d < kE; ++d)
                resid[t * KE + static_cast<size_t>(d)] =
                    attn_p[d] + resid[t * KE + static_cast<size_t>(d)];
            float h2[kE], ffn_out[kE];
            rms_row(&resid[t * KE], l0_ffn_norm->data(), h2);
            float gate[kFD], up[kFD];
            gemm_rows(l0_gate->data(), kE, kFD, h2, gate);
            gemm_rows(l0_up->data(), kE, kFD, h2, up);
            for (int i = 0; i < kFD; ++i) gate[i] = silu_f(gate[i]) * up[i];
            gemm_rows(l0_down->data(), kFD, kE, gate, ffn_out);
            for (int d = 0; d < kE; ++d)
                resid[t * KE + static_cast<size_t>(d)] =
                    ffn_out[d] + resid[t * KE + static_cast<size_t>(d)];
        }
    }

    // ── Layer 1: KDA (sequential recurrence) + MoE ───────────────────────
    for (size_t t = 0; t < T; ++t) {
        float h[kE];
        rms_row(&resid[t * KE], l1_norm->data(), h);
        // QKV = Wqkv@h (raw — the conv applies siLU after, not here).
        float qpre[kDInner], kpre[kDInner], vpre[kDInner];
        float qkv[3 * kDInner];
        gemm_rows(l1_qkv->data(), kE, 3 * kDInner, h, qkv);
        for (int i = 0; i < kDInner; ++i) {
            qpre[i] = qkv[i];
            kpre[i] = qkv[kDInner + i];
            vpre[i] = qkv[2 * kDInner + i];
        }
        // g1 = A[c/d] * softplus(f_b(f_a(h)) + dtb); g2 = g_b(g_a(h)).
        float fa[kD], ga[kD], g1[kDInner], g2[kDInner];
        gemm_rows(l1_fa->data(), kE, kD, h, fa);
        gemm_rows(l1_fb->data(), kD, kDInner, fa, g1);
        gemm_rows(l1_ga->data(), kE, kD, h, ga);
        gemm_rows(l1_gb->data(), kD, kDInner, ga, g2);
        for (int c = 0; c < kDInner; ++c) {
            const float a = g1[c] + l1_dt->data()[c];
            const float sp = (a > 20.0f) ? a : std::log1pf(std::expf(a));
            g1[c] = l1_a->data()[c / kD] * sp;
        }
        float beta[kH];
        gemm_rows(l1_beta->data(), kE, kH, h, beta);
        // Causal depthwise conv1d + siLU over the per-(kConvK-1) pre-conv tail
        // (tap j, channel c at conv_w[j + c*kConvK]), then push the pre-conv row.
        auto conv1d = [](float* tail, const float* cw, const float* pre,
                         float* out) {
            for (int c = 0; c < kDInner; ++c) {
                float acc = 0.0f;
                for (int j = 0; j < kConvK; ++j) {
                    const float rowj = (j < kConvK - 1)
                        ? tail[j * kDInner + c] : pre[c];
                    acc += cw[j + c * kConvK] * rowj;
                }
                out[c] = silu_f(acc);
            }
            for (int r = 0; r < kConvK - 2; ++r)
                for (int c = 0; c < kDInner; ++c)
                    tail[r * kDInner + c] = tail[(r + 1) * kDInner + c];
            for (int c = 0; c < kDInner; ++c)
                tail[(kConvK - 2) * kDInner + c] = pre[c];
        };
        float qc[kDInner], kc[kDInner], vc[kDInner];
        conv1d(qtail.data(), l1_cwq->data(), qpre, qc);
        conv1d(ktail.data(), l1_cwk->data(), kpre, kc);
        conv1d(vtail.data(), l1_cwv->data(), vpre, vc);
        // Per-head gated delta-rule recurrence (matches execute_kda exactly).
        float orow[kDInner];
        for (int hH = 0; hH < kH; ++hH) {
            float qh[kD], kh[kD], vh[kD], stk[kD], delta[kD];
            double qs = 0.0, ks = 0.0;
            for (int i = 0; i < kD; ++i) {
                qh[i] = qc[hH * kD + i];
                kh[i] = kc[hH * kD + i];
                vh[i] = vc[hH * kD + i];
                qs += static_cast<double>(qh[i]) * static_cast<double>(qh[i]);
                ks += static_cast<double>(kh[i]) * static_cast<double>(kh[i]);
            }
            // q: L2-norm then fold in 1/sqrt(d); k: L2-norm only.
            const float qnorm = std::sqrt(static_cast<float>(qs +
                                static_cast<double>(eps))) *
                                std::sqrt(static_cast<float>(kD));
            const float knorm = std::sqrt(static_cast<float>(ks +
                                static_cast<double>(eps)));
            for (int i = 0; i < kD; ++i) { qh[i] /= qnorm; kh[i] /= knorm; }
            float* S = la.data() + (hH * kD) * kD;  // S_hH [kD, kD]
            for (int i = 0; i < kD; ++i)
                for (int j = 0; j < kD; ++j)
                    S[i * kD + j] *= std::exp(g1[hH * kD + j]);  // decay columns
            for (int j = 0; j < kD; ++j) {
                float acc = 0.0f;
                for (int i = 0; i < kD; ++i) acc += S[i * kD + j] * kh[i];
                stk[j] = acc;
            }
            const float beta_h = 1.0f / (1.0f + std::exp(-beta[hH]));
            for (int j = 0; j < kD; ++j) delta[j] = (vh[j] - stk[j]) * beta_h;
            for (int i = 0; i < kD; ++i)
                for (int j = 0; j < kD; ++j) S[i * kD + j] += kh[i] * delta[j];
            for (int j = 0; j < kD; ++j) {
                float acc = 0.0f;
                for (int i = 0; i < kD; ++i) acc += S[i * kD + j] * qh[i];
                orow[hH * kD + j] = acc;
            }
        }
        // o_norm (RMS over d per head, ssm_norm) * sigmoid(gate g2).
        for (int hH = 0; hH < kH; ++hH) {
            double ss = 0.0;
            for (int i = 0; i < kD; ++i)
                ss += static_cast<double>(orow[hH * kD + i]) *
                      static_cast<double>(orow[hH * kD + i]);
            const float rms =
                1.0f / std::sqrt(static_cast<float>(ss / kD) + eps);
            for (int i = 0; i < kD; ++i)
                orow[hH * kD + i] =
                    (orow[hH * kD + i] * rms * l1_onrm->data()[i]) /
                    (1.0f + std::exp(-g2[hH * kD + i]));
        }
        // O projection + PLAIN residual.
        float attn_p[kE];
        gemm_rows(l1_o->data(), kDInner, kE, orow, attn_p);
        for (int d = 0; d < kE; ++d)
            resid[t * KE + static_cast<size_t>(d)] =
                attn_p[d] + resid[t * KE + static_cast<size_t>(d)];

        // MoE FFN + PLAIN residual.
        float h2[kE];
        rms_row(&resid[t * KE], l1_ffn_norm->data(), h2);
        float moe_out[kE];
        // Shared expert(s) — one plain SwiGLU of width kSH, UNSCALED.
        float sgate[kSH], sup[kSH], shh[kSH];
        gemm_rows(l1_gate_sh->data(), kE, kSH, h2, sgate);
        gemm_rows(l1_up_sh->data(), kE, kSH, h2, sup);
        for (int i = 0; i < kSH; ++i) shh[i] = silu_f(sgate[i]) * sup[i];
        gemm_rows(l1_down_sh->data(), kSH, kE, shh, moe_out);
        // Routed experts: sigmoid on ALL logits -> top-k -> normalize, times
        // routed_scaling_factor (kScale). Each expert's slice is contiguous.
        float logits[kNE];
        gemm_rows(l1_router->data(), kE, kNE, h2, logits);
        for (int e = 0; e < kNE; ++e)
            logits[e] = 1.0f / (1.0f + std::exp(-logits[e]));
        int order[kNE];
        for (int e = 0; e < kNE; ++e) order[e] = e;
        std::sort(order, order + kNE, [&](int a, int b) {
            if (logits[a] != logits[b]) return logits[a] > logits[b];
            return a < b;
        });
        float ssum = 0.0f;
        for (int i = 0; i < kTK; ++i) ssum += logits[order[i]];
        for (int i = 0; i < kTK; ++i) {
            const int e = order[i];
            const float w = (logits[e] / ssum) * kScale;
            const size_t gbase = static_cast<size_t>(e) * kF * kE;
            const size_t dbase = static_cast<size_t>(e) * kE * kF;
            float eg[kF], eu[kF], eh[kF], ed[kE];
            gemm_rows(l1_gate_e->data() + gbase, kE, kF, h2, eg);
            gemm_rows(l1_up_e->data() + gbase, kE, kF, h2, eu);
            for (int f = 0; f < kF; ++f) eh[f] = silu_f(eg[f]) * eu[f];
            gemm_rows(l1_down_e->data() + dbase, kF, kE, eh, ed);
            for (int d = 0; d < kE; ++d) moe_out[d] += w * ed[d];
        }
        for (int d = 0; d < kE; ++d)
            resid[t * KE + static_cast<size_t>(d)] =
                moe_out[d] + resid[t * KE + static_cast<size_t>(d)];
    }

    // Final RMSNorm * output_norm, then the head (no logit scale).
    std::vector<float> logits(T * static_cast<size_t>(kV));
    for (size_t t = 0; t < T; ++t) {
        float y[kE];
        rms_row(&resid[t * KE], out_norm->data(), y);
        gemm_rows(head->data(), kE, kV, y, &logits[t * kV]);
    }
    return logits;
}

}  // namespace

// ── Builder: spec derived from tensor presence + arch ────────────────────
TEST(kimi_builder_spec) {
    auto model = make_kimi_model();
    ModelGraph graph = build_model_graph(*model);
    const auto& l0 = graph.layers[0].attn;
    const auto& l1 = graph.layers[1].attn;
    // Layer 0 = no-RoPE MLA, dims derived from the tensor shapes.
    CHECK(l0.kind == AttentionSpec::Kind::Mla);
    CHECK(l0.head_dim == kMlaHD);
    CHECK(l0.qk_nope_dim == kNope && l0.qk_rope_dim == kRope);
    CHECK(l0.v_dim == kVDim && l0.kv_lora_rank == kKvLora);
    CHECK(l0.n_head == kH && l0.n_head_kv == kH);
    CHECK(graph.layers[0].rope.kind == RopeSpec::Kind::None);
    CHECK(graph.layers[0].ffn.kind == FFNSpec::Kind::Dense);  // leading dense
    // Layer 1 = KDA, dims derived from the fused QKV + conv tensor.
    CHECK(l1.kind == AttentionSpec::Kind::Kda);
    CHECK(l1.kda_head_dim == kD && l1.kda_conv_k == kConvK);
    CHECK(l1.n_head == kH);
    CHECK(graph.layers[1].rope.kind == RopeSpec::Kind::None);
    // MoE with sigmoid top-k routing (route_softmax=false) and the
    // routed_scaling_factor; shared experts present but unscaled.
    CHECK(graph.layers[1].ffn.kind == FFNSpec::Kind::MoE);
    CHECK(graph.layers[1].ffn.n_experts == kNE &&
          graph.layers[1].ffn.top_k == kTK);
    CHECK(graph.layers[1].ffn.shared_width == kSH);
    CHECK(!graph.layers[1].ffn.route_softmax);
    CHECK(std::abs(graph.layers[1].ffn.expert_weights_scale - kScale) < 1e-6f);
    // Plain residual (NOT the MiniMax norm-residual).
    CHECK(!graph.residual_is_normed);
}

// ── Executor vs reference: full 2-layer forward (CPU) ────────────────────
TEST(kimi_hybrid_matches_reference) {
    auto model = make_kimi_model();

    // 4-token prefill (M > 1): exercises batched no-RoPE MLA + the sequential
    // KDA recurrence across the batch + dense FFN + scaled MoE.
    const std::vector<uint32_t> toks4 = {1, 2, 3, 4};
    CpuBackend cpu;
    std::vector<float> got = run_kimi(&cpu, cpu.allocator(), model, toks4);
    std::vector<float> want = kimi_reference(*model, toks4);
    CHECK(got.size() == want.size());
    if (got.size() == want.size()) {
        double max_err = 0.0;
        for (size_t i = 0; i < got.size(); ++i)
            max_err = std::max(max_err, std::abs(static_cast<double>(got[i]) -
                                                 static_cast<double>(want[i])));
        std::cout << "  kimi 4-token CPU max err vs reference: " << max_err << std::endl;
        CHECK(max_err < 1e-4);
    }

    // Single token (M == 1 path, fresh state at position 0).
    const std::vector<uint32_t> toks1 = {7};
    got = run_kimi(&cpu, cpu.allocator(), model, toks1);
    want = kimi_reference(*model, toks1);
    CHECK(got.size() == want.size());
    if (got.size() == want.size()) {
        double max_err = 0.0;
        for (size_t i = 0; i < got.size(); ++i)
            max_err = std::max(max_err, std::abs(static_cast<double>(got[i]) -
                                                 static_cast<double>(want[i])));
        std::cout << "  kimi 1-token CPU max err vs reference: " << max_err << std::endl;
        CHECK(max_err < 1e-4);
    }
}

// ── Decode-after-prefill: the persistent KDA state round trip ────────────
TEST(kimi_decode_continues_prefill) {
    auto model = make_kimi_model();
    const std::vector<uint32_t> pre = {1, 2};
    const uint32_t dec = 3;

    // Leg A: prefill all three at once; take the LAST row (position 2).
    CpuBackend cpu;
    std::vector<float> full = run_kimi(&cpu, cpu.allocator(), model, {1, 2, 3});
    const int64_t vocab = kV;
    std::vector<float> rowA(full.begin() + 2 * static_cast<long>(vocab),
                            full.begin() + 3 * static_cast<long>(vocab));

    // Leg B: prefill two, decode the third (the KDA state must carry over).
    std::vector<float> rowB = prefill_then_decode_kimi(model, pre, dec);
    CHECK(rowB.size() == rowA.size());
    if (rowB.size() == rowA.size()) {
        double max_err = 0.0;
        for (size_t i = 0; i < rowB.size(); ++i)
            max_err = std::max(max_err, std::abs(static_cast<double>(rowB[i]) -
                                                 static_cast<double>(rowA[i])));
        std::cout << "  kimi decode-after-prefill max err: " << max_err << std::endl;
        // M==1 GEMV vs M>1 matmul accumulate differently — tight, not exact.
        CHECK(max_err < 1e-5);
    }
}

// ── Concurrency: two interleaved streams keep independent KDA state ───────
// The per-slot-state pattern (ADR 0018) on the KDA family, mirroring
// ssm_concurrent_streams_keep_independent_state: B's pos-0 prefill on slot 1
// must not wipe A's delta-rule state + conv tails, a mixed decode batch's
// rows must match the solo runs, and an out-of-range seq_id must be
// rejected loudly with state intact. Tolerances: 1e-5 single-row, 1e-4
// mixed batch (M==1 GEMV vs M>1 matmul accumulate differently).
TEST(kimi_two_streams_keep_independent_state) {
    auto model = make_kimi_model();
    const std::vector<uint32_t> a = {1, 2, 3, 4};   // slot 0 timeline
    const std::vector<uint32_t> b = {8, 9, 10};     // slot 1 timeline
    const std::vector<uint32_t> a_dec = {5, 6, 7};  // positions 4, 5, 6
    const std::vector<uint32_t> b_dec = {11, 12};   // positions 3, 4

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
        return std::vector<float>(flat.begin() + j * kV,
                                  flat.begin() + (j + 1) * kV);
    };

    // Solo references: each timeline alone, fresh 1-slot executors.
    KimiEnv solo_a = make_kimi_env(model, 1);
    prefill_rows(solo_a, a, 0);
    const std::vector<float> ref_a4 = decode_rows(solo_a, {{5, 4, 0}});
    const std::vector<float> ref_a5 = decode_rows(solo_a, {{6, 5, 0}});
    const std::vector<float> ref_a6 = decode_rows(solo_a, {{7, 6, 0}});
    KimiEnv solo_b = make_kimi_env(model, 1);
    prefill_rows(solo_b, b, 0);
    const std::vector<float> ref_b3 = decode_rows(solo_b, {{11, 3, 0}});
    const std::vector<float> ref_b4 = decode_rows(solo_b, {{12, 4, 0}});

    // Dual executor (2 slots), interleaved timeline.
    KimiEnv dual = make_kimi_env(model, 2);
    prefill_rows(dual, a, 0);

    // Sanity: A's first decode (before B exists) matches solo — holds today.
    const std::vector<float> got_a4 = decode_rows(dual, {{5, 4, 0}});
    double err = max_diff(got_a4, ref_a4);
    std::cout << "  A@4 vs solo: " << err << std::endl;
    CHECK(err < 1e-5);

    // B's pos-0 prefill on slot 1 must NOT touch A's state.
    prefill_rows(dual, b, 1);
    const std::vector<float> got_a5 = decode_rows(dual, {{6, 5, 0}});
    err = max_diff(got_a5, ref_a5);
    std::cout << "  A@5 after B prefill vs solo: " << err << std::endl;
    CHECK(err < 1e-5);

    // One mixed decode batch: A@6 (slot 0) + B@3 (slot 1).
    const std::vector<float> mixed =
        decode_rows(dual, {{7, 6, 0}, {11, 3, 1}});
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
        decode_rows(dual, {{13, 7, 2}});
    } catch (const std::runtime_error& e) {
        threw = true;
        std::string msg = e.what();
        CHECK(msg.find("out of range") != std::string::npos);
    }
    CHECK(threw);
    // State intact after the rejected batch: B continues correctly.
    const std::vector<float> got_b4 = decode_rows(dual, {{12, 4, 1}});
    err = max_diff(got_b4, ref_b4);
    std::cout << "  B@4 after rejected OOB batch vs solo: " << err << std::endl;
    CHECK(err < 1e-5);
}

#ifdef HAVE_METAL
// ── CPU<->Metal parity over the full hybrid forward ───────────────────────
TEST(kimi_hybrid_metal_parity) {
    if (!MetalBackend::is_available()) {
        std::cout << "  kimi metal SKIP (not available)" << std::endl;
        return;
    }
    auto model = make_kimi_model();
    const std::vector<uint32_t> toks4 = {1, 2, 3, 4};
    std::vector<float> want = kimi_reference(*model, toks4);
    CpuBackend cpu;
    std::vector<float> got_cpu = run_kimi(&cpu, cpu.allocator(), model, toks4);
    MetalBackend metal;
    std::vector<float> got_metal = run_kimi(&metal, metal.allocator(), model, toks4);
    CHECK(got_cpu.size() == want.size() && got_metal.size() == want.size());
    if (got_cpu.size() == want.size() && got_metal.size() == want.size()) {
        double merr = 0.0, par = 0.0;
        for (size_t i = 0; i < want.size(); ++i) {
            merr = std::max(merr, std::abs(static_cast<double>(got_metal[i]) -
                                           static_cast<double>(want[i])));
            par = std::max(par, std::abs(static_cast<double>(got_metal[i]) -
                                         static_cast<double>(got_cpu[i])));
        }
        std::cout << "  kimi 4-token Metal max_err=" << merr
                  << " cpu<->metal=" << par << std::endl;
        CHECK(merr < 1e-4);
        CHECK(par < 1e-4);
    }
}
#endif

TEST_MAIN();
