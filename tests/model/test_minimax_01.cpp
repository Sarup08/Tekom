// Coverage:
//   MiniMax-01 (Q7): hybrid Lightning (linear) attention + full softmax GQA,
//   all-MoE, and the non-standard NORM-RESIDUAL: each sublayer's residual
//   stream carries the SCALED STAGE-NORMED input, not the raw input
//   (out = sublayer(RMS(x)) + s*RMS(x); the raw x is dropped).
//   Synthetic 2-layer model through the real builder + CPU/Metal executor:
//     layer 0 = full softmax GQA attention (MHA) + RoPE, causal, 1/sqrt(d)
//     layer 1 = Lightning (linear) attention (fused QKV, per-head d×d
//               recurrent state, per-head decay, RMS over [n_head*d] +
//               sigmoid gate) — the new execute_linear_la kernel
//   both layers MoE (top-1, softmax-over-top-k gating) + norm-residual on
//   BOTH the attention and MoE sublayers. Checked against an in-test
//   reference that re-derives every step from the llama.cpp minimax-01.cpp
//   math, plus a prefill-then-decode state round-trip.
//   Also: 2-stream concurrency — an interleaved prefill/decode timeline on
//   two KV slots keeps each stream's linear-attention state independent
//   (mirrors ssm_concurrent_streams_keep_independent_state in test_ssm.cpp).
//   NOTE: synthetic bar (no local MiniMax-01 model — 456B). The reference is
//   an independent transcription of the reference math; the test pins
//   tekom's internal consistency + cross-backend parity, not real-model
//   output. Real-model smoke is a deferred follow-up.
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
const int32_t kE = 8;        // n_embd
const int32_t kV = 16;       // n_vocab
const int32_t kNL = 2;       // layers: 0 = full attention, 1 = linear
const int32_t kH = 2;        // n_head (both layers)
const int32_t kHKV = 2;      // n_head_kv (MHA on layer 0)
const int32_t kHD = 4;       // head_dim (layer 0) = kE / kH
const int32_t kD = 4;        // la_head_dim (layer 1); fused QKV width = 3*kH*kD
const int32_t kQKV = 3 * kH * kD;  // 24
const int32_t kF = 8;        // per-expert FFN width
const int32_t kNE = 4;       // routed experts
const int32_t kTK = 1;       // top_k (weight 1.0 under softmax-over-top-k)
const float kEps = 1e-5f;    // norm epsilon
const float kRes = 0.5f;     // residual_scale

float silu_f(float x) { return x / (1.0f + std::exp(-x)); }

std::shared_ptr<llama_model> make_minimax_model() {
    auto model = std::make_shared<llama_model>(llama_model_config{});
    std::mt19937 rng(9151);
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

    // Layer 0: full softmax GQA attention (split attn_q/k/v -> Softmax).
    {
        const std::string p = "blk.0.";
        model->set_weight_data(p + "attn_norm", {kE}, rnd(static_cast<size_t>(kE)));
        model->set_weight_data(p + "attn_q", {kE, kH * kHD},
                               rnd(static_cast<size_t>(kE) * kH * kHD));
        model->set_weight_data(p + "attn_k", {kE, kHKV * kHD},
                               rnd(static_cast<size_t>(kE) * kHKV * kHD));
        model->set_weight_data(p + "attn_v", {kE, kHKV * kHD},
                               rnd(static_cast<size_t>(kE) * kHKV * kHD));
        model->set_weight_data(p + "attn_output", {kH * kHD, kE},
                               rnd(static_cast<size_t>(kH * kHD * kE)));
    }
    // Layer 1: Lightning (linear) attention (fused attn_qkv -> LinearLa).
    {
        const std::string p = "blk.1.";
        model->set_weight_data(p + "attn_norm", {kE}, rnd(static_cast<size_t>(kE)));
        model->set_weight_data(p + "attn_qkv", {kE, kQKV},
                               rnd(static_cast<size_t>(kE) * kQKV));
        model->set_weight_data(p + "attn_gate", {kE, kH * kD},
                               rnd(static_cast<size_t>(kE) * kH * kD));
        model->set_weight_data(p + "attn_norm_2", {kH * kD},
                               rnd(static_cast<size_t>(kH * kD)));
        model->set_weight_data(p + "attn_output", {kH * kD, kE},
                               rnd(static_cast<size_t>(kH * kD * kE)));
    }
    // MoE on both layers (route_softmax, top-1).
    for (int i = 0; i < kNL; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        model->set_weight_data(p + "ffn_norm", {kE},
                               rnd(static_cast<size_t>(kE)));
        model->set_weight_data(p + "ffn_gate_inp", {kE, kNE},
                               rnd(static_cast<size_t>(kE) * kNE));
        model->set_weight_data(p + "ffn_gate_exps", {kE, kF, kNE},
                               rnd(static_cast<size_t>(kE) * kF * kNE));
        model->set_weight_data(p + "ffn_up_exps", {kE, kF, kNE},
                               rnd(static_cast<size_t>(kE) * kF * kNE));
        model->set_weight_data(p + "ffn_down_exps", {kF, kE, kNE},
                               rnd(static_cast<size_t>(kF) * kE * kNE));
    }

    llama_model_meta meta;
    meta.arch_id = llama_arch::MINIMAX_01;
    meta.n_vocab = kV;
    meta.n_embd = kE;
    meta.n_layer = kNL;
    meta.n_head = kH;
    meta.n_head_kv = kHKV;
    meta.n_ff = kF;
    meta.expert_used_count = kTK;
    meta.norm_eps = kEps;
    meta.residual_scale = kRes;
    model->set_meta(meta);
    return model;
}

// ── Executor plumbing (backend-agnostic: CPU or Metal) ──────────────────
std::vector<float> run_minimax(IBackend* backend, IMemoryAllocator* backend_alloc,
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
// single decode row (exercises the persistent linear-attention state).
std::vector<float> prefill_then_decode(const std::shared_ptr<llama_model>& model,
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
struct LaEnv {
    std::unique_ptr<llama_kv_cache_view> kv;  // declared first: outlives exec
    std::unique_ptr<TransformerExecutor> exec;
};

LaEnv make_la_env(const std::shared_ptr<llama_model>& model, int32_t n_slots) {
    static CpuBackend backend;  // must outlive every executor
    ModelGraph graph = build_model_graph(*model);
    LaEnv env;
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
std::vector<float> prefill_rows(LaEnv& env, const std::vector<uint32_t>& toks,
                                int32_t slot) {
    llama_batch b = llama_batch::init(static_cast<int32_t>(toks.size()), 2);
    for (size_t i = 0; i < toks.size(); ++i)
        b.add_token(toks[i], static_cast<int32_t>(i), slot, true);
    Tensor out = env.exec->prefill(b);
    const float* p = static_cast<const float*>(out.data_ptr());
    return {p, p + out.shape().dims[0] * out.shape().dims[1]};
}

std::vector<float> decode_rows(
    LaEnv& env, const std::vector<std::tuple<uint32_t, int32_t, int32_t>>& rows) {
    llama_batch b = llama_batch::init(static_cast<int32_t>(rows.size()), 2);
    for (const auto& r : rows) {
        const auto& [tok, pos, slot] = r;
        b.add_token(tok, pos, slot, true);
    }
    Tensor out = env.exec->decode(b);
    const float* p = static_cast<const float*>(out.data_ptr());
    return {p, p + out.shape().dims[0] * out.shape().dims[1]};
}

// ── Reference (independent re-derivation of the minimax-01.cpp math) ────
// GGUF tensors are innermost-first: {A,B} element (a,b) at b*A+a;
// {A,B,C} (a,b,c) at (b*A+a)*C+c. y = x @ W^T over {K,N}:
// y[n] = sum_k W[n*K + k]*x[k].

void rms_row(const float* x, const float* gamma, float* out) {
    double ss = 0.0;
    for (int d = 0; d < kE; ++d)
        ss += static_cast<double>(x[d]) * static_cast<double>(x[d]);
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / kE) + kEps);
    for (int d = 0; d < kE; ++d) out[d] = x[d] * inv * gamma[d];
}

// Consecutive-pair RoPE over one kHD-wide head (matches apply_rope: dim 2d
// pairs with 2d+1, angle = pos * base^(-2d/kHD)).
void rope_head(float* h, float pos) {
    for (int d = 0; d < kHD / 2; ++d) {
        const float freq = std::pow(10000.0f,
                                    -2.0f * static_cast<float>(d) /
                                        static_cast<float>(kHD));
        const float angle = pos * freq;
        const float c = std::cos(angle), s = std::sin(angle);
        const float h0 = h[2 * d], h1 = h[2 * d + 1];
        h[2 * d] = h0 * c - h1 * s;
        h[2 * d + 1] = h1 * c + h0 * s;
    }
}

// Causal MHA attention (layer 0): q/k/v are [seq][heads][kHD]; returns
// [seq][kH][kHD] head-major. scale = 1/sqrt(kHD).
std::vector<float> ref_attention(const std::vector<float>& q,
                                 const std::vector<float>& k,
                                 const std::vector<float>& v, int seq) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(kHD));
    std::vector<float> out(static_cast<size_t>(seq) * kH * kHD, 0.0f);
    for (int i = 0; i < seq; ++i) {
        for (int h = 0; h < kH; ++h) {
            const int kv = h;  // MHA: n_head_kv == n_head
            const float* qr = &q[static_cast<size_t>(i * kH + h) * kHD];
            float m = -1e30f;
            for (int j = 0; j < seq; ++j) {
                if (j > i) continue;
                const float* kr = &k[static_cast<size_t>(j * kHKV + kv) * kHD];
                float s = 0.0f;
                for (int d = 0; d < kHD; ++d) s += qr[d] * kr[d];
                s *= scale;
                if (s > m) m = s;
            }
            float sum = 0.0f;
            for (int j = 0; j < seq; ++j) {
                if (j > i) continue;
                const float* kr = &k[static_cast<size_t>(j * kHKV + kv) * kHD];
                float s = 0.0f;
                for (int d = 0; d < kHD; ++d) s += qr[d] * kr[d];
                sum += std::exp(s * scale - m);
            }
            float* orow = &out[static_cast<size_t>(i * kH + h) * kHD];
            for (int j = 0; j < seq; ++j) {
                if (j > i) continue;
                const float* kr = &k[static_cast<size_t>(j * kHKV + kv) * kHD];
                const float* vr = &v[static_cast<size_t>(j * kHKV + kv) * kHD];
                float s = 0.0f;
                for (int d = 0; d < kHD; ++d) s += qr[d] * kr[d];
                const float w = std::exp(s * scale - m) / sum;
                for (int d = 0; d < kHD; ++d) orow[d] += w * vr[d];
            }
        }
    }
    return out;
}

// Top-1 softmax-gated MoE (route_softmax): raw-logit argmax (tie -> lower
// index); the softmax of a single logit is exactly 1.0, so the selected
// expert's output is used unscaled. h is the ffn_norm'd input [kE].
void moe_top1(const float* h, const float* router, const float* gate_e,
              const float* up_e, const float* down_e, float* moe_out) {
    int32_t best = 0;
    float best_l = -1e30f;
    for (int e = 0; e < kNE; ++e) {
        float acc = 0.0f;
        for (int d = 0; d < kE; ++d)
            acc += router[static_cast<size_t>(e) * kE + static_cast<size_t>(d)] * h[d];
        if (acc > best_l) { best = e; best_l = acc; }  // tie -> lower index
    }
    const size_t base = static_cast<size_t>(best) * kE * kF;
    float m[kF];
    for (int i = 0; i < kF; ++i) {
        float ag = 0.0f, au = 0.0f;
        for (int d = 0; d < kE; ++d) {
            const size_t idx = base + static_cast<size_t>(i) * kE + static_cast<size_t>(d);
            ag += gate_e[idx] * h[d];
            au += up_e[idx] * h[d];
        }
        m[i] = silu_f(ag) * au;
    }
    for (int d = 0; d < kE; ++d) {
        float acc = 0.0f;
        for (int i = 0; i < kF; ++i)
            acc += down_e[base + static_cast<size_t>(d) * kF + static_cast<size_t>(i)] * m[i];
        moe_out[d] = acc;
    }
}

// Full-stack reference: embed -> (layer0 full-attn + RoPE) -> (layer1
// lightning recurrence) -> MoE -> final norm -> head. The norm-residual
// (out = sublayer(n) + kRes*n, n = RMS(x)*gamma, raw x dropped) applies to
// BOTH the attention and MoE sublayers of each layer.
std::vector<float> minimax_reference(const llama_model& m,
                                     const std::vector<uint32_t>& toks) {
    const auto* emb = m.get_weight_data("token_embd");
    const auto* head = m.get_weight_data("output");
    const auto* out_norm = m.get_weight_data("output_norm");
    if (!emb || !head || !out_norm)
        throw std::runtime_error("reference: missing top-level");

    // Layer 0 (full attention) weights — fetched once.
    const auto* l0_norm = m.get_weight_data("blk.0.attn_norm");
    const auto* l0_q = m.get_weight_data("blk.0.attn_q");
    const auto* l0_k = m.get_weight_data("blk.0.attn_k");
    const auto* l0_v = m.get_weight_data("blk.0.attn_v");
    const auto* l0_o = m.get_weight_data("blk.0.attn_output");
    const auto* l1_norm = m.get_weight_data("blk.1.attn_norm");
    const auto* l1_qkv = m.get_weight_data("blk.1.attn_qkv");
    const auto* l1_gate = m.get_weight_data("blk.1.attn_gate");
    const auto* l1_norm2 = m.get_weight_data("blk.1.attn_norm_2");
    const auto* l1_o = m.get_weight_data("blk.1.attn_output");
    const auto* ffn_norm = m.get_weight_data("blk.0.ffn_norm");
    const auto* ffn_norm1 = m.get_weight_data("blk.1.ffn_norm");
    const auto* l0_router = m.get_weight_data("blk.0.ffn_gate_inp");
    const auto* l0_gate_e = m.get_weight_data("blk.0.ffn_gate_exps");
    const auto* l0_up_e = m.get_weight_data("blk.0.ffn_up_exps");
    const auto* l0_down_e = m.get_weight_data("blk.0.ffn_down_exps");
    const auto* l1_router = m.get_weight_data("blk.1.ffn_gate_inp");
    const auto* l1_gate_e = m.get_weight_data("blk.1.ffn_gate_exps");
    const auto* l1_up_e = m.get_weight_data("blk.1.ffn_up_exps");
    const auto* l1_down_e = m.get_weight_data("blk.1.ffn_down_exps");
    if (!l0_norm || !l0_q || !l0_k || !l0_v || !l0_o || !l1_norm || !l1_qkv ||
        !l1_gate || !l1_norm2 || !l1_o || !ffn_norm || !ffn_norm1 || !l0_router || !l0_gate_e ||
        !l0_up_e || !l0_down_e || !l1_router || !l1_gate_e || !l1_up_e ||
        !l1_down_e) {
        throw std::runtime_error("reference: missing layer weights");
    }

    // Per-head decay for the linear layer (layer index 1):
    //   slopes[h] = start^(h+1), start = 2^(-2^(-(log2(n_head)-3)))
    //   slope_scale = 1 - il/(n_layer-1) + 1e-5; decay[h] = exp(-slopes[h]*slope_scale)
    const int il = 1;
    const float slope_scale =
        1.0f - static_cast<float>(il) / static_cast<float>(kNL - 1) + 1e-5f;
    const float start =
        std::exp2f(-std::exp2f(-(std::log2f(static_cast<float>(kH)) - 3.0f)));
    std::vector<float> decay(static_cast<size_t>(kH));
    for (int h = 0; h < kH; ++h)
        decay[static_cast<size_t>(h)] =
            std::expf(-std::powf(start, static_cast<float>(h + 1)) * slope_scale);
    // Persistent linear-attention state: per-head S_h [kD, kD], head-major.
    std::vector<float> la(static_cast<size_t>(kH) * kD * kD, 0.0f);

    const size_t T = toks.size();
    std::vector<float> resid(T * static_cast<size_t>(kE));
    for (size_t t = 0; t < T; ++t)
        for (int d = 0; d < kE; ++d)
            resid[t * static_cast<size_t>(kE) + static_cast<size_t>(d)] =
                emb->data()[static_cast<size_t>(toks[t]) * kE + static_cast<size_t>(d)];

    // ── Layer 0: full softmax GQA attention (batched over the sequence) ──
    {
        std::vector<float> h(T * static_cast<size_t>(kE));
        for (size_t t = 0; t < T; ++t)
            rms_row(&resid[t * kE], l0_norm->data(), &h[t * kE]);
        std::vector<float> qf(T * static_cast<size_t>(kH * kHD));
        std::vector<float> kf(T * static_cast<size_t>(kHKV * kHD));
        std::vector<float> vf(T * static_cast<size_t>(kHKV * kHD));
        for (size_t t = 0; t < T; ++t) {
            const float* ht = &h[t * kE];
            for (int o = 0; o < kH * kHD; ++o) {
                float acc = 0.0f;
                for (int d = 0; d < kE; ++d)
                    acc += l0_q->data()[static_cast<size_t>(o) * kE + static_cast<size_t>(d)] * ht[d];
                qf[t * static_cast<size_t>(kH * kHD) + static_cast<size_t>(o)] = acc;
            }
            for (int o = 0; o < kHKV * kHD; ++o) {
                float ak = 0.0f, av = 0.0f;
                for (int d = 0; d < kE; ++d) {
                    ak += l0_k->data()[static_cast<size_t>(o) * kE + static_cast<size_t>(d)] * ht[d];
                    av += l0_v->data()[static_cast<size_t>(o) * kE + static_cast<size_t>(d)] * ht[d];
                }
                kf[t * static_cast<size_t>(kHKV * kHD) + static_cast<size_t>(o)] = ak;
                vf[t * static_cast<size_t>(kHKV * kHD) + static_cast<size_t>(o)] = av;
            }
        }
        // RoPE on q and k by position.
        for (size_t t = 0; t < T; ++t) {
            const float pos = static_cast<float>(t);
            for (int hh = 0; hh < kH; ++hh)
                rope_head(&qf[(t * static_cast<size_t>(kH) + static_cast<size_t>(hh)) * kHD], pos);
            for (int kh = 0; kh < kHKV; ++kh)
                rope_head(&kf[(t * static_cast<size_t>(kHKV) + static_cast<size_t>(kh)) * kHD], pos);
        }
        const std::vector<float> aflat = ref_attention(qf, kf, vf, static_cast<int>(T));
        for (size_t t = 0; t < T; ++t) {
            // O projection + norm-residual (out = wo@a + kRes*h).
            float attn_out[kE];
            for (int o = 0; o < kE; ++o) {
                float acc = 0.0f;
                for (int row = 0; row < kH * kHD; ++row)
                    acc += l0_o->data()[static_cast<size_t>(o) * kH * kHD + static_cast<size_t>(row)] *
                           aflat[t * static_cast<size_t>(kH * kHD) + static_cast<size_t>(row)];
                attn_out[o] = acc;
            }
            for (int d = 0; d < kE; ++d)
                resid[t * kE + static_cast<size_t>(d)] =
                    attn_out[d] + kRes * h[t * kE + static_cast<size_t>(d)];
            // MoE sublayer (norm-residual).
            float h2[kE], moe_out[kE];
            rms_row(&resid[t * kE], ffn_norm->data(), h2);
            moe_top1(h2, l0_router->data(), l0_gate_e->data(), l0_up_e->data(),
                     l0_down_e->data(), moe_out);
            for (int d = 0; d < kE; ++d)
                resid[t * kE + static_cast<size_t>(d)] =
                    moe_out[d] + kRes * h2[d];
        }
    }

    // ── Layer 1: Lightning (linear) attention (sequential recurrence) ────
    for (size_t t = 0; t < T; ++t) {
        float h[kE];
        rms_row(&resid[t * kE], l1_norm->data(), h);
        // QKV = silu(W_qkv @ h)  [kQKV]; g = W_gate @ h  [kH*kD].
        float qkv[kQKV], g[kH * kD];
        for (int o = 0; o < kQKV; ++o) {
            float acc = 0.0f;
            for (int d = 0; d < kE; ++d)
                acc += l1_qkv->data()[static_cast<size_t>(o) * kE + static_cast<size_t>(d)] * h[d];
            qkv[o] = silu_f(acc);
        }
        for (int o = 0; o < kH * kD; ++o) {
            float acc = 0.0f;
            for (int d = 0; d < kE; ++d)
                acc += l1_gate->data()[static_cast<size_t>(o) * kE + static_cast<size_t>(d)] * h[d];
            g[o] = acc;
        }
        // Per-head recurrence: read S_h, out_h = S_h@(Q_h*dec) + V_h*(K_h.Q_h),
        // update S_h = S_h*dec + K_h⊗V_h.
        float out_all[kH * kD];
        double rms_sum = 0.0;
        for (int hh = 0; hh < kH; ++hh) {
            const float* qrow = &qkv[hh * (3 * kD)];
            const float* krow = qrow + kD;
            const float* vrow = qrow + 2 * kD;
            float* S = la.data() + (hh * kD) * kD;  // S_hh [kD,kD] row-major
            const float dec = decay[static_cast<size_t>(hh)];
            float* orow = &out_all[hh * kD];
            float kq = 0.0f;
            for (int i = 0; i < kD; ++i) kq += krow[i] * qrow[i];
            for (int i = 0; i < kD; ++i) {
                float acc = 0.0f;
                for (int j = 0; j < kD; ++j)
                    acc += S[i * kD + j] * (qrow[j] * dec);
                orow[i] = acc + vrow[i] * kq;
                rms_sum += static_cast<double>(orow[i]) * static_cast<double>(orow[i]);
            }
            for (int i = 0; i < kD; ++i)
                for (int j = 0; j < kD; ++j)
                    S[i * kD + j] = S[i * kD + j] * dec + krow[i] * vrow[j];
        }
        // RMS over the full [kH*kD] + attn_norm_2 + sigmoid gate.
        const float rms =
            1.0f / std::sqrt(static_cast<float>(rms_sum / (kH * kD)) + kEps);
        for (int i = 0; i < kH * kD; ++i)
            out_all[i] = (1.0f / (1.0f + std::exp(-g[i]))) *
                         (out_all[i] * rms * l1_norm2->data()[i]);
        // O projection + norm-residual.
        float attn_out[kE];
        for (int o = 0; o < kE; ++o) {
            float acc = 0.0f;
            for (int row = 0; row < kH * kD; ++row)
                acc += l1_o->data()[static_cast<size_t>(o) * kH * kD + static_cast<size_t>(row)] * out_all[row];
            attn_out[o] = acc;
        }
        for (int d = 0; d < kE; ++d)
            resid[t * kE + static_cast<size_t>(d)] =
                attn_out[d] + kRes * h[d];
        // MoE sublayer (norm-residual).
        float h2[kE], moe_out[kE];
        rms_row(&resid[t * kE], ffn_norm1->data(), h2);
        moe_top1(h2, l1_router->data(), l1_gate_e->data(), l1_up_e->data(),
                 l1_down_e->data(), moe_out);
        for (int d = 0; d < kE; ++d)
            resid[t * kE + static_cast<size_t>(d)] = moe_out[d] + kRes * h2[d];
    }

    // Final RMSNorm * output_norm, then the head (no logit scale).
    std::vector<float> logits(T * static_cast<size_t>(kV));
    for (size_t t = 0; t < T; ++t) {
        float y[kE];
        rms_row(&resid[t * kE], out_norm->data(), y);
        for (int v = 0; v < kV; ++v) {
            float acc = 0.0f;
            for (int d = 0; d < kE; ++d)
                acc += y[d] * head->data()[static_cast<size_t>(v) * kE + static_cast<size_t>(d)];
            logits[t * static_cast<size_t>(kV) + static_cast<size_t>(v)] = acc;
        }
    }
    return logits;
}

}  // namespace

// ── Builder: spec derived from tensor presence + arch ────────────────────
TEST(minimax_builder_spec) {
    auto model = make_minimax_model();
    ModelGraph graph = build_model_graph(*model);
    const auto& l0 = graph.layers[0].attn;
    const auto& l1 = graph.layers[1].attn;
    // Layer 0 = full attention (Softmax) with RoPE; layer 1 = Lightning.
    CHECK(l0.kind == AttentionSpec::Kind::Softmax);
    CHECK(l0.head_dim == kHD);
    CHECK(l0.n_head == kH && l0.n_head_kv == kHKV);
    CHECK(graph.layers[0].rope.kind == RopeSpec::Kind::RoPE);
    CHECK(l1.kind == AttentionSpec::Kind::LinearLa);
    CHECK(l1.la_head_dim == kD);
    CHECK(graph.layers[1].rope.kind == RopeSpec::Kind::None);
    // Both layers MoE with softmax-over-top-k gating.
    CHECK(graph.layers[0].ffn.kind == FFNSpec::Kind::MoE);
    CHECK(graph.layers[1].ffn.kind == FFNSpec::Kind::MoE);
    CHECK(graph.layers[0].ffn.n_experts == kNE && graph.layers[1].ffn.n_experts == kNE);
    CHECK(graph.layers[0].ffn.top_k == kTK && graph.layers[1].ffn.top_k == kTK);
    CHECK(graph.layers[0].ffn.route_softmax && graph.layers[1].ffn.route_softmax);
    // Norm-residual on the scaled stage-normed input.
    CHECK(graph.residual_is_normed);
    CHECK(graph.residual_scale == kRes);
}

// ── Executor vs reference: full 2-layer forward (CPU) ────────────────────
TEST(minimax_hybrid_matches_reference) {
    auto model = make_minimax_model();

    // 4-token prefill (M > 1): exercises batched full-attention + the
    // sequential linear recurrence across the batch + MoE.
    const std::vector<uint32_t> toks4 = {1, 2, 3, 4};
    CpuBackend cpu;
    std::vector<float> got = run_minimax(&cpu, cpu.allocator(), model, toks4);
    std::vector<float> want = minimax_reference(*model, toks4);
    CHECK(got.size() == want.size());
    if (got.size() == want.size()) {
        double max_err = 0.0;
        for (size_t i = 0; i < got.size(); ++i)
            max_err = std::max(max_err, std::abs(static_cast<double>(got[i]) -
                                                 static_cast<double>(want[i])));
        std::cout << "  minimax 4-token CPU max err vs reference: " << max_err << std::endl;
        CHECK(max_err < 1e-4);
    }

    // Single token (M == 1 path, fresh state at position 0).
    const std::vector<uint32_t> toks1 = {7};
    got = run_minimax(&cpu, cpu.allocator(), model, toks1);
    want = minimax_reference(*model, toks1);
    CHECK(got.size() == want.size());
    if (got.size() == want.size()) {
        double max_err = 0.0;
        for (size_t i = 0; i < got.size(); ++i)
            max_err = std::max(max_err, std::abs(static_cast<double>(got[i]) -
                                                 static_cast<double>(want[i])));
        std::cout << "  minimax 1-token CPU max err vs reference: " << max_err << std::endl;
        CHECK(max_err < 1e-4);
    }
}

// ── Decode-after-prefill: the persistent linear state round trip ─────────
TEST(minimax_decode_continues_prefill) {
    auto model = make_minimax_model();
    const std::vector<uint32_t> pre = {1, 2};
    const uint32_t dec = 3;

    // Leg A: prefill all three at once; take the LAST row (position 2).
    CpuBackend cpu;
    std::vector<float> full = run_minimax(&cpu, cpu.allocator(), model, {1, 2, 3});
    const int64_t vocab = kV;
    std::vector<float> rowA(full.begin() + 2 * static_cast<long>(vocab),
                            full.begin() + 3 * static_cast<long>(vocab));

    // Leg B: prefill two, decode the third (the linear state must carry over).
    std::vector<float> rowB = prefill_then_decode(model, pre, dec);
    CHECK(rowB.size() == rowA.size());
    if (rowB.size() == rowA.size()) {
        double max_err = 0.0;
        for (size_t i = 0; i < rowB.size(); ++i)
            max_err = std::max(max_err, std::abs(static_cast<double>(rowB[i]) -
                                                 static_cast<double>(rowA[i])));
        std::cout << "  minimax decode-after-prefill max err: " << max_err << std::endl;
        // M==1 GEMV vs M>1 matmul accumulate differently — tight, not exact.
        CHECK(max_err < 1e-5);
    }
}

// ── Concurrency: two interleaved streams keep independent La state ────────
// The per-slot-state pattern (ADR 0018) on the linear-attention family,
// mirroring ssm_concurrent_streams_keep_independent_state: B's pos-0 prefill
// on slot 1 must not wipe A's S_h, a mixed decode batch's rows must match
// the solo runs, and an out-of-range seq_id must be rejected loudly with
// state intact. Tolerances: 1e-5 single-row, 1e-4 mixed batch (M==1 GEMV
// vs M>1 matmul accumulate differently).
TEST(minimax_two_streams_keep_independent_state) {
    auto model = make_minimax_model();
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
    LaEnv solo_a = make_la_env(model, 1);
    prefill_rows(solo_a, a, 0);
    const std::vector<float> ref_a4 = decode_rows(solo_a, {{5, 4, 0}});
    const std::vector<float> ref_a5 = decode_rows(solo_a, {{6, 5, 0}});
    const std::vector<float> ref_a6 = decode_rows(solo_a, {{7, 6, 0}});
    const std::vector<float> ref_a7 = decode_rows(solo_a, {{8, 7, 0}});
    LaEnv solo_b = make_la_env(model, 1);
    prefill_rows(solo_b, b, 0);
    const std::vector<float> ref_b3 = decode_rows(solo_b, {{11, 3, 0}});
    const std::vector<float> ref_b4 = decode_rows(solo_b, {{12, 4, 0}});

    // Dual executor (2 slots), interleaved timeline.
    LaEnv dual = make_la_env(model, 2);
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
TEST(minimax_hybrid_metal_parity) {
    if (!MetalBackend::is_available()) {
        std::cout << "  minimax metal SKIP (not available)" << std::endl;
        return;
    }
    auto model = make_minimax_model();
    const std::vector<uint32_t> toks4 = {1, 2, 3, 4};
    std::vector<float> want = minimax_reference(*model, toks4);
    CpuBackend cpu;
    std::vector<float> got_cpu = run_minimax(&cpu, cpu.allocator(), model, toks4);
    MetalBackend metal;
    std::vector<float> got_metal = run_minimax(&metal, metal.allocator(), model, toks4);
    CHECK(got_cpu.size() == want.size() && got_metal.size() == want.size());
    if (got_cpu.size() == want.size() && got_metal.size() == want.size()) {
        double merr = 0.0, par = 0.0;
        for (size_t i = 0; i < want.size(); ++i) {
            merr = std::max(merr, std::abs(static_cast<double>(got_metal[i]) -
                                           static_cast<double>(want[i])));
            par = std::max(par, std::abs(static_cast<double>(got_metal[i]) -
                                         static_cast<double>(got_cpu[i])));
        }
        std::cout << "  minimax 4-token Metal max_err=" << merr
                  << " cpu<->metal=" << par << std::endl;
        CHECK(merr < 1e-4);
        CHECK(par < 1e-4);
    }
}
#endif

TEST_MAIN();
