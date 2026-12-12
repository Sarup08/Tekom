// Coverage:
//   Mamba2 SSM block (M5 granitehybrid): in_proj split (gate | B_C | dt)
//   -> depthwise causal conv1d + silu -> per-head selective scan with
//   PERSISTENT state + conv tail -> gated RMSNorm -> out_proj, with the
//   granitehybrid scale knobs (embedding x2, residual x0.5, logits /3).
//   Synthetic 1-layer model (SSM block + dense FFN) through the real builder
//   + CPU executor, checked against an in-test reference that re-derives
//   every step from the same weight tensors. The dense FFN isolates the SSM
//   sublayer (the MoE path is covered by test_moe_ffn and the granite smoke
//   test).
//   Also: Granite router flavor (top-k by RAW logits, softmax over the k
//   selected) on a 2-expert top-1 no-op-attention model — top-1 makes the
//   selected weight exactly 1.0, so the sigmoid flavor (weight sigmoid(l)
//   != 1) is caught.
//   Also: 2-stream concurrency — an interleaved prefill/decode timeline on
//   two KV slots keeps each stream's state independent (a mid-stream pos-0
//   prefill on slot 1 must not wipe slot 0; a mixed decode batch's rows must
//   match the solo runs), and an out-of-range seq_id is rejected loudly
//   before any state mutation.
//   Also (scheduler level): two concurrent requests through llama_scheduler
//   on a 2-slot context match two serial complete() runs token-for-token
//   (the ADR 0018 gold test).
// Run: ctest --output-on-failure
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <future>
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
#include "tekom/model/llama_scheduler.h"
#include "tekom/model/model_graph_builder.h"
#include "tekom/runtime/transformer_executor.h"
#include "tekom/backend/cpu/cpu_backend.h"
#include "tekom/backend/cpu/cpu_allocator.h"
#include "tekom/test/test_common.h"

using namespace tekom;

namespace {

// ── Dims (both models share n_embd / vocab / scale knobs) ───────────────
const int32_t kE = 8;    // n_embd
const int32_t kV = 16;   // n_vocab
const int32_t kInner = 8;  // SSM d_inner (gate/x width)
const int32_t kDt = 2;     // SSM dt_rank = mamba_n_heads
const int32_t kDHead = 4;  // d_head = kInner / kDt
const int32_t kState = 4;  // SSM d_state
const int32_t kConvK = 3;  // SSM conv kernel width
const int32_t kConvDim = kInner + 2 * kState;  // 16
const int32_t kInW = kInner + kConvDim + kDt;  // 26 (gate | B_C | dt)
const int32_t kF = 8;      // FFN width (dense in model 1, per-expert in 2)
const int32_t kNE = 2;     // routed experts (model 2)
const float kEmbScale = 2.0f;   // embedding_scale (x2 after lookup)
const float kResScale = 0.5f;   // residual_scale (sublayer output)
const float kLogitScale = 3.0f; // logit_scale (divisor)
const float kEps = 1e-5f;       // norm epsilon (granitehybrid value)

float silu_f(float x) { return x / (1.0f + std::exp(-x)); }
float softplus_f(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }

std::shared_ptr<llama_model> make_ssm_model() {
    auto model = std::make_shared<llama_model>(llama_model_config{});
    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    auto rnd = [&](size_t n) {
        std::vector<float> v(n);
        for (auto& x : v) x = dist(rng);
        return v;
    };

    model->set_weight_data("token_embd", {kE, kV}, rnd(static_cast<size_t>(kE) * kV));
    model->set_weight_data("output", {kE, kV}, rnd(static_cast<size_t>(kE) * kV));
    model->set_weight_data("output_norm", {kE}, rnd(static_cast<size_t>(kE)));

    const std::string p = "blk.0.";
    // SSM block (GGUF names, no attn_* tensors -> the builder must route to
    // Kind::Ssm by ssm_in presence).
    model->set_weight_data(p + "attn_norm", {kE}, rnd(static_cast<size_t>(kE)));
    model->set_weight_data(p + "ssm_in", {kE, kInW},
                           rnd(static_cast<size_t>(kE) * kInW));
    model->set_weight_data(p + "ssm_conv1d", {kConvK, kConvDim},
                           rnd(static_cast<size_t>(kConvK) * kConvDim));
    model->set_weight_data(p + "ssm_conv1d.bias", {kConvDim},
                           rnd(static_cast<size_t>(kConvDim)));
    model->set_weight_data(p + "ssm_dt.bias", {kDt}, rnd(static_cast<size_t>(kDt)));
    // ssm_a / D: the stored negative decay (the GGUF holds A = -exp(A_log)
    // already transformed) and the D skip term. Negative A keeps the scan
    // stable (delta > 0, so dA = exp(delta*A) < 1).
    std::vector<float> ssm_a(kDt), d_vec(kDt);
    for (auto& x : ssm_a) x = -(dist(rng) + 0.5f);  // uniform(-1, 0)
    for (auto& x : d_vec) x = dist(rng);
    model->set_weight_data(p + "ssm_a", {kDt}, ssm_a);
    model->set_weight_data(p + "ssm_d", {kDt}, d_vec);
    model->set_weight_data(p + "ssm_norm", {kE}, rnd(static_cast<size_t>(kE)));
    model->set_weight_data(p + "ssm_out", {kInner, kE},
                           rnd(static_cast<size_t>(kInner) * kE));

    // Dense SwiGLU FFN (isolates the SSM sublayer).
    model->set_weight_data(p + "ffn_norm", {kE}, rnd(static_cast<size_t>(kE)));
    model->set_weight_data(p + "ffn_gate", {kE, kF}, rnd(static_cast<size_t>(kE) * kF));
    model->set_weight_data(p + "ffn_up", {kE, kF}, rnd(static_cast<size_t>(kE) * kF));
    model->set_weight_data(p + "ffn_down", {kF, kE}, rnd(static_cast<size_t>(kF) * kE));

    llama_model_meta meta;
    meta.arch_id = llama_arch::GRANITE_HYBRID;
    meta.n_vocab = kV;
    meta.n_embd = kE;
    meta.n_layer = 1;
    meta.n_head = 2;
    meta.n_head_kv = 2;
    meta.n_ff = kF;
    meta.norm_eps = kEps;
    meta.embedding_scale = kEmbScale;
    meta.residual_scale = kResScale;
    meta.logit_scale = kLogitScale;
    model->set_meta(meta);
    return model;
}

// Model 2: no-op Softmax attention (attn_v = 0) + 2-expert top-1 MoE with
// the Granite router flavor (raw-logits top-k + softmax over the k).
std::shared_ptr<llama_model> make_route_model() {
    auto model = std::make_shared<llama_model>(llama_model_config{});
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    auto rnd = [&](size_t n) {
        std::vector<float> v(n);
        for (auto& x : v) x = dist(rng);
        return v;
    };

    model->set_weight_data("token_embd", {kE, kV}, rnd(static_cast<size_t>(kE) * kV));
    model->set_weight_data("output", {kE, kV}, rnd(static_cast<size_t>(kE) * kV));
    model->set_weight_data("output_norm", {kE}, rnd(static_cast<size_t>(kE)));

    const std::string p = "blk.0.";
    model->set_weight_data(p + "attn_norm", {kE}, rnd(static_cast<size_t>(kE)));
    model->set_weight_data(p + "attn_q", {kE, kE}, rnd(static_cast<size_t>(kE) * kE));
    model->set_weight_data(p + "attn_k", {kE, kE}, rnd(static_cast<size_t>(kE) * kE));
    model->set_weight_data(p + "attn_v", {kE, kE},
                           std::vector<float>(static_cast<size_t>(kE) * kE, 0.0f));
    model->set_weight_data(p + "attn_output", {kE, kE}, rnd(static_cast<size_t>(kE) * kE));
    model->set_weight_data(p + "ffn_norm", {kE}, rnd(static_cast<size_t>(kE)));
    model->set_weight_data(p + "ffn_gate_inp", {kE, kNE},
                           rnd(static_cast<size_t>(kE) * kNE));
    model->set_weight_data(p + "ffn_gate_exps", {kE, kF, kNE},
                           rnd(static_cast<size_t>(kE) * kF * kNE));
    model->set_weight_data(p + "ffn_up_exps", {kE, kF, kNE},
                           rnd(static_cast<size_t>(kE) * kF * kNE));
    model->set_weight_data(p + "ffn_down_exps", {kF, kE, kNE},
                           rnd(static_cast<size_t>(kF) * kE * kNE));

    llama_model_meta meta;
    meta.arch_id = llama_arch::GRANITE_HYBRID;
    meta.n_vocab = kV;
    meta.n_embd = kE;
    meta.n_layer = 1;
    meta.n_head = 2;
    meta.n_head_kv = 2;
    meta.n_ff = kF;
    meta.expert_used_count = 1;  // top-1: the softmax weight is exactly 1.0
    meta.norm_eps = kEps;
    meta.embedding_scale = kEmbScale;
    meta.residual_scale = kResScale;
    meta.logit_scale = kLogitScale;
    model->set_meta(meta);
    return model;
}

// ── Executor plumbing (mirrors run_moe in test_moe_ffn) ─────────────────
// One object owns the KV view, backend, allocator and executor; members
// destroy in reverse declaration order, so the executor dies before its
// non-owning (backend, kv) pointers.
struct ExecutorEnv {
    std::unique_ptr<llama_kv_cache_view> kv;
    CpuBackend backend;
    std::shared_ptr<IMemoryAllocator> allocator;
    std::unique_ptr<TransformerExecutor> ex;
    explicit ExecutorEnv(llama_model& model, int32_t n_slots = 1) {
        ModelGraph graph = build_model_graph(model);
        if (graph.layers.empty()) throw std::runtime_error("empty graph");
        kv = std::make_unique<llama_kv_cache_view>(
            static_cast<int32_t>(graph.layers.size()) * graph.loop_factor,
            graph.layers[0].attn.n_head_kv, graph.layers[0].attn.head_dim, 64,
            16, n_slots);
        allocator = std::make_shared<CpuMemoryAllocator>();
        ex = std::make_unique<TransformerExecutor>(
            graph, 64, kv->block_size(), &backend, allocator);
        ex->load_weights(model);
        ex->attach_kv_cache(kv.get());
    }
};

std::vector<float> prefill(const std::unique_ptr<ExecutorEnv>& env,
                           const std::vector<uint32_t>& toks,
                           int32_t slot = 0) {
    llama_batch b = llama_batch::init(static_cast<int32_t>(toks.size()), 1);
    for (size_t i = 0; i < toks.size(); ++i) {
        b.add_token(toks[i], static_cast<int32_t>(i), slot, true);
    }
    Tensor out = env->ex->prefill(b);
    const int64_t d0 = out.shape().dims[0];
    const int64_t d1 = out.shape().dims[1];
    const float* p = static_cast<const float*>(out.data_ptr());
    return {p, p + d0 * d1};
}

// Prefill `pre`, then decode ONE token at position pre.size(); returns the
// single decode row (exercises the persistent SSM state / conv tail).
std::vector<float> prefill_then_decode(
    const std::shared_ptr<llama_model>& model,
    const std::vector<uint32_t>& pre, uint32_t dec_tok) {
    auto env = std::make_unique<ExecutorEnv>(*model);
    (void)prefill(env, pre);
    llama_batch b = llama_batch::init(1, 1);
    b.add_token(dec_tok, static_cast<int32_t>(pre.size()), 0, true);
    Tensor out = env->ex->decode(b);
    const int64_t d1 = out.shape().dims[1];
    const float* p = static_cast<const float*>(out.data_ptr());
    return {p, p + d1};
}

// Decode a multi-row batch on an EXISTING env; rows are (token, position,
// slot). Returns the flattened [n_rows, kV] logits. The multi-slot driver
// for the concurrency test.
std::vector<float> decode_rows(
    ExecutorEnv& env,
    const std::vector<std::tuple<uint32_t, int32_t, int32_t>>& rows) {
    llama_batch b = llama_batch::init(static_cast<int32_t>(rows.size()), 2);
    for (const auto& r : rows) {
        const auto& [tok, pos, slot] = r;
        b.add_token(tok, pos, slot, true);
    }
    Tensor out = env.ex->decode(b);
    const int64_t n = out.shape().dims[0];
    const int64_t d1 = out.shape().dims[1];
    const float* p = static_cast<const float*>(out.data_ptr());
    return {p, p + n * d1};
}

// ── Reference (independent re-derivation of the same math) ──────────────
// GGUF tensors are innermost-first: shape {A,B} element (a,b) at b*A+a.
// y = x @ W^T over a {K,N} weight: y[n] = sum_k W[n*K + k] * x[k].

void rms_row(const float* x, const float* gamma, float* out, float eps) {
    double ss = 0.0;
    for (int d = 0; d < kE; ++d)
        ss += static_cast<double>(x[d]) * static_cast<double>(x[d]);
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / kE) + eps);
    for (int d = 0; d < kE; ++d) out[d] = x[d] * inv * gamma[d];
}

// Full-stack reference for model 1 (SSM + dense FFN + scale knobs),
// sequential over tokens with persistent SSM state + conv tail.
std::vector<float> ssm_reference(const llama_model& m,
                                 const std::vector<uint32_t>& toks) {
    const auto* emb = m.get_weight_data("token_embd");
    const auto* head = m.get_weight_data("output");
    const auto* out_norm = m.get_weight_data("output_norm");
    const auto* attn_norm = m.get_weight_data("blk.0.attn_norm");
    const auto* ssm_in = m.get_weight_data("blk.0.ssm_in");
    const auto* conv_w = m.get_weight_data("blk.0.ssm_conv1d");
    const auto* conv_b = m.get_weight_data("blk.0.ssm_conv1d.bias");
    const auto* dt_b = m.get_weight_data("blk.0.ssm_dt.bias");
    const auto* ssm_a = m.get_weight_data("blk.0.ssm_a");
    const auto* ssm_d = m.get_weight_data("blk.0.ssm_d");
    const auto* ssm_norm = m.get_weight_data("blk.0.ssm_norm");
    const auto* ssm_out = m.get_weight_data("blk.0.ssm_out");
    const auto* ffn_norm = m.get_weight_data("blk.0.ffn_norm");
    const auto* gate = m.get_weight_data("blk.0.ffn_gate");
    const auto* up = m.get_weight_data("blk.0.ffn_up");
    const auto* down = m.get_weight_data("blk.0.ffn_down");
    if (!emb || !head || !out_norm || !attn_norm || !ssm_in || !conv_w ||
        !conv_b || !dt_b || !ssm_a || !ssm_d || !ssm_norm || !ssm_out ||
        !ffn_norm || !gate || !up || !down) {
        throw std::runtime_error("reference: missing weight data");
    }

    std::vector<float> st(static_cast<size_t>(kDt) * kState * kDHead, 0.0f);
    std::vector<float> tail(static_cast<size_t>(kConvK - 1) * kConvDim, 0.0f);

    std::vector<float> logits(static_cast<size_t>(toks.size()) * kV);
    for (size_t t = 0; t < toks.size(); ++t) {
        float x[kE];
        for (int d = 0; d < kE; ++d)
            x[d] = kEmbScale * emb->data()[toks[t] * static_cast<size_t>(kE) + static_cast<size_t>(d)];

        // SSM sublayer: h = x + s * ssm(rms(x)).
        float h[kE];
        rms_row(x, attn_norm->data(), h, kEps);
        float p[kInW];
        for (int n = 0; n < kInW; ++n) {
            float acc = 0.0f;
            for (int d = 0; d < kE; ++d)
                acc += ssm_in->data()[static_cast<size_t>(n * kE + d)] * h[d];
            p[n] = acc;
        }
        const float* gate_r = p;
        const float* dt_r = p + kInner + kConvDim;
        float bc[kConvDim];
        std::memcpy(bc, p + kInner, sizeof(bc));
        // Depthwise causal conv + bias + silu (persistent tail). `tail`
        // holds the (k-1) PREVIOUS pre-activation rows, tail[0] = oldest; the
        // conv reads it BEFORE the current row is pushed in, so this token
        // sees strictly the past (zero padding at position 0).
        float crow[kConvDim];
        std::memcpy(crow, bc, sizeof(crow));
        for (int c = 0; c < kConvDim; ++c) {
            float acc = conv_b->data()[c];
            for (int j = 0; j < kConvK; ++j) {
                const float v = (j == kConvK - 1)
                    ? crow[c]
                    : tail[static_cast<size_t>(j * kConvDim + c)];
                acc += conv_w->data()[static_cast<size_t>(c * kConvK + j)] * v;
            }
            bc[c] = silu_f(acc);
        }
        std::memmove(tail.data(), tail.data() + kConvDim,
                     static_cast<size_t>((kConvK - 2) * kConvDim) * sizeof(float));
        std::memcpy(tail.data() + (kConvK - 2) * kConvDim, crow, sizeof(crow));
        const float* xh = bc;  // x | B | C split
        const float* B = bc + kInner;
        const float* C = bc + kInner + kState;
        float y[kInner];
        for (int hh = 0; hh < kDt; ++hh) {
            const float delta = softplus_f(dt_r[hh] + dt_b->data()[hh]);
            const float dA = std::exp(delta * ssm_a->data()[hh]);
            const float* xhh = xh + hh * kDHead;
            for (int s = 0; s < kState; ++s) {
                const float db = delta * B[s];
                float* sd = st.data() + (hh * kState + s) * kDHead;
                for (int d = 0; d < kDHead; ++d)
                    sd[d] = dA * sd[d] + db * xhh[d];
            }
            for (int d = 0; d < kDHead; ++d) {
                float acc = ssm_d->data()[hh] * xhh[d];
                for (int s = 0; s < kState; ++s)
                    acc += C[s] * st[static_cast<size_t>((hh * kState + s) * kDHead + d)];
                y[hh * kDHead + d] = acc;
            }
        }
        // Gated RMSNorm: (y * silu(gate)) first, then global RMS, then scale.
        float z[kInner];
        double ss = 0.0;
        for (int i = 0; i < kInner; ++i) {
            z[i] = y[i] * silu_f(gate_r[i]);
            ss += static_cast<double>(z[i]) * static_cast<double>(z[i]);
        }
        const float rms =
            1.0f / std::sqrt(static_cast<float>(ss / kInner) + kEps);
        for (int i = 0; i < kInner; ++i) z[i] *= rms * ssm_norm->data()[i];
        float o[kE];
        for (int d = 0; d < kE; ++d) {
            float acc = 0.0f;
            for (int i = 0; i < kInner; ++i)
                acc += ssm_out->data()[static_cast<size_t>(d * kInner + i)] * z[i];
            o[d] = acc;
        }
        for (int d = 0; d < kE; ++d) x[d] += kResScale * o[d];

        // Dense SwiGLU FFN sublayer.
        float h2[kE];
        rms_row(x, ffn_norm->data(), h2, kEps);
        float m[kF];
        for (int i = 0; i < kF; ++i) {
            float ag = 0.0f, au = 0.0f;
            for (int d = 0; d < kE; ++d) {
                ag += gate->data()[static_cast<size_t>(i * kE + d)] * h2[d];
                au += up->data()[static_cast<size_t>(i * kE + d)] * h2[d];
            }
            m[i] = silu_f(ag) * au;
        }
        for (int d = 0; d < kE; ++d) {
            float acc = 0.0f;
            for (int i = 0; i < kF; ++i)
                acc += down->data()[static_cast<size_t>(d * kF + i)] * m[i];
            x[d] += kResScale * acc;
        }

        // Final RMSNorm * output_norm, head, /logit_scale.
        float fin[kE];
        rms_row(x, out_norm->data(), fin, kEps);
        for (int v = 0; v < kV; ++v) {
            float acc = 0.0f;
            for (int d = 0; d < kE; ++d)
                acc += fin[d] * head->data()[static_cast<size_t>(v * kE + d)];
            logits[t * static_cast<size_t>(kV) + static_cast<size_t>(v)] = acc / kLogitScale;
        }
    }
    return logits;
}

// Reference for model 2 (no-op attention + top-1 Granite-routed MoE).
std::vector<float> route_reference(const llama_model& m,
                                   const std::vector<uint32_t>& toks,
                                   std::vector<int32_t>* selected = nullptr) {
    const auto* emb = m.get_weight_data("token_embd");
    const auto* head = m.get_weight_data("output");
    const auto* out_norm = m.get_weight_data("output_norm");
    const auto* ffn_norm = m.get_weight_data("blk.0.ffn_norm");
    const auto* router = m.get_weight_data("blk.0.ffn_gate_inp");
    const auto* gate_e = m.get_weight_data("blk.0.ffn_gate_exps");
    const auto* up_e = m.get_weight_data("blk.0.ffn_up_exps");
    const auto* down_e = m.get_weight_data("blk.0.ffn_down_exps");
    if (!emb || !head || !out_norm || !ffn_norm || !router || !gate_e || !up_e ||
        !down_e) {
        throw std::runtime_error("reference: missing weight data");
    }

    std::vector<int32_t> sel;
    std::vector<float> logits(static_cast<size_t>(toks.size()) * kV);
    for (size_t t = 0; t < toks.size(); ++t) {
        float x[kE];
        for (int d = 0; d < kE; ++d)
            x[d] = kEmbScale * emb->data()[toks[t] * static_cast<size_t>(kE) + static_cast<size_t>(d)];

        // Attention is a no-op (V = 0). FFN sublayer: h = x + s * moe(rms(x)).
        float h[kE];
        rms_row(x, ffn_norm->data(), h, kEps);
        // Router: top-1 by RAW logits (tie -> lower index); the softmax of a
        // single logit is exactly 1.0.
        int32_t best = 0;
        float best_l = 0.0f;
        for (int e = 0; e < kNE; ++e) {
            float acc = 0.0f;
            for (int d = 0; d < kE; ++d)
                acc += router->data()[static_cast<size_t>(e * kE + d)] * h[d];
            if (acc > best_l) { best = e; best_l = acc; }  // tie -> lower index
        }
        sel.push_back(best);
        const size_t base = static_cast<size_t>(best) * static_cast<size_t>(kE) * static_cast<size_t>(kF);
        float m[kF];
        for (int i = 0; i < kF; ++i) {
            float ag = 0.0f, au = 0.0f;
            for (int d = 0; d < kE; ++d) {
                const size_t idx = base + static_cast<size_t>(i * kE + d);
                ag += gate_e->data()[idx] * h[d];
                au += up_e->data()[idx] * h[d];
            }
            m[i] = silu_f(ag) * au;
        }
        for (int d = 0; d < kE; ++d) {
            float acc = 0.0f;
            for (int i = 0; i < kF; ++i)
                acc += down_e->data()[base + static_cast<size_t>(d * kF + i)] * m[i];
            x[d] += kResScale * acc;  // weight 1.0 (top-1 softmax)
        }

        float fin[kE];
        rms_row(x, out_norm->data(), fin, kEps);
        for (int v = 0; v < kV; ++v) {
            float acc = 0.0f;
            for (int d = 0; d < kE; ++d)
                acc += fin[d] * head->data()[static_cast<size_t>(v * kE + d)];
            logits[t * static_cast<size_t>(kV) + static_cast<size_t>(v)] = acc / kLogitScale;
        }
    }
    if (selected) *selected = std::move(sel);
    return logits;
}

}  // namespace

// ── Builder: SSM spec derived from tensor shapes ────────────────────────
TEST(ssm_builder_spec) {
    auto model = make_ssm_model();
    ModelGraph graph = build_model_graph(*model);
    const auto& attn = graph.layers[0].attn;
    CHECK(attn.kind == AttentionSpec::Kind::Ssm);
    CHECK(attn.ssm_inner == kInner);
    CHECK(attn.ssm_state == kState);
    CHECK(attn.ssm_conv_k == kConvK);
    CHECK(attn.ssm_dt_rank == kDt);
    CHECK(attn.ssm_groups == 1);
    CHECK(graph.layers[0].rope.kind == RopeSpec::Kind::None);  // "nope"
    CHECK(graph.layers[0].ffn.kind == FFNSpec::Kind::Dense);
    CHECK(graph.embed.scale == kEmbScale);
    CHECK(graph.residual_scale == kResScale);
    CHECK(graph.head.logit_scale == kLogitScale);
}

// ── Executor vs reference: conv tail, persistent scan, gated norm ───────
TEST(ssm_matches_reference) {
    auto model = make_ssm_model();

    // 3-token prefill (M > 1 matmul path + sequential scan over the batch).
    const std::vector<uint32_t> toks3 = {1, 2, 3};
    auto env = std::make_unique<ExecutorEnv>(*model);
    std::vector<float> got = prefill(env, toks3);
    std::vector<float> want = ssm_reference(*model, toks3);
    CHECK(got.size() == want.size());
    if (got.size() == want.size()) {
        double max_err = 0.0;
        for (size_t i = 0; i < got.size(); ++i) {
            max_err = std::max(max_err, std::abs(static_cast<double>(got[i]) -
                                                 static_cast<double>(want[i])));
        }
        std::cout << "  3-token max err vs reference: " << max_err << std::endl;
        CHECK(max_err < 1e-4);
    }

    // Single token (M == 1 path, fresh state at position 0).
    const std::vector<uint32_t> toks1 = {7};
    auto env1 = std::make_unique<ExecutorEnv>(*model);
    got = prefill(env1, toks1);
    want = ssm_reference(*model, toks1);
    CHECK(got.size() == want.size());
    if (got.size() == want.size()) {
        double max_err = 0.0;
        for (size_t i = 0; i < got.size(); ++i) {
            max_err = std::max(max_err, std::abs(static_cast<double>(got[i]) -
                                                 static_cast<double>(want[i])));
        }
        std::cout << "  1-token max err vs reference: " << max_err << std::endl;
        CHECK(max_err < 1e-4);
    }
}

// ── Decode-after-prefill: the persistent state / conv tail round trip ───
TEST(ssm_decode_continues_prefill) {
    auto model = make_ssm_model();
    const std::vector<uint32_t> pre = {1, 2};
    const uint32_t dec = 3;

    // Leg A: prefill all three at once; take the LAST row (position 2).
    auto envA = std::make_unique<ExecutorEnv>(*model);
    std::vector<float> full = prefill(envA, {1, 2, 3});
    const int64_t vocab = static_cast<int64_t>(kV);
    std::vector<float> rowA(full.begin() + 2 * static_cast<long>(vocab),
                            full.begin() + 3 * static_cast<long>(vocab));

    // Leg B: prefill two, decode the third (state + tail must carry over).
    std::vector<float> rowB = prefill_then_decode(model, pre, dec);
    CHECK(rowB.size() == rowA.size());
    if (rowB.size() == rowA.size()) {
        double max_err = 0.0;
        for (size_t i = 0; i < rowB.size(); ++i) {
            max_err = std::max(max_err, std::abs(static_cast<double>(rowB[i]) -
                                                 static_cast<double>(rowA[i])));
        }
        std::cout << "  decode-after-prefill max err: " << max_err << std::endl;
        // M==1 GEMV vs M>1 matmul accumulate differently — tight, not exact.
        CHECK(max_err < 1e-5);
    }

    // A fresh prefill at position 0 must RESET the state (token 3 alone
    // matches the single-token reference, not the length-3 continuation).
    auto envC = std::make_unique<ExecutorEnv>(*model);
    std::vector<float> solo = prefill(envC, {3});
    std::vector<float> want = ssm_reference(*model, {3});
    double max_err = 0.0;
    for (size_t i = 0; i < solo.size() && i < want.size(); ++i) {
        max_err = std::max(max_err, std::abs(static_cast<double>(solo[i]) -
                                             static_cast<double>(want[i])));
    }
    CHECK(max_err < 1e-4);
}

// ── Determinism: identical rerun, bit-identical logits ──────────────────
TEST(ssm_deterministic) {
    auto model = make_ssm_model();
    const std::vector<uint32_t> toks = {1, 2, 3, 5};
    auto a = std::make_unique<ExecutorEnv>(*model);
    std::vector<float> la = prefill(a, toks);
    auto b = std::make_unique<ExecutorEnv>(*model);
    std::vector<float> lb = prefill(b, toks);
    CHECK(la.size() == lb.size());
    bool identical = la.size() == lb.size();
    for (size_t i = 0; identical && i < la.size(); ++i) {
        identical = (la[i] == lb[i]);
    }
    CHECK(identical);
}

// ── Concurrency: two interleaved streams keep independent state ─────────
// The 2-slot dual env interleaves stream A (slot 0) and stream B (slot 1):
// B's position-0 prefill lands mid-stream of A, then both decode in ONE
// mixed batch. Every comparison is against the same timeline run alone in a
// fresh single-slot env. Before per-slot state this fails three ways: B's
// prefill wipes A's shared state (the batch-global min_pos==0 reset), the
// mixed batch folds B's token into A's scan, and an out-of-range seq_id is
// never rejected. Tolerances: 1e-5 single-row (M==1 GEMV both sides), 1e-4
// for the mixed batch (M>1 matmul accumulates differently).
TEST(ssm_concurrent_streams_keep_independent_state) {
    auto model = make_ssm_model();
    const std::vector<uint32_t> a = {1, 2, 3, 4};  // slot 0 timeline
    const std::vector<uint32_t> b = {5, 6, 7};     // slot 1 timeline
    // Fixed decode tokens per timeline (identical on both sides of every
    // comparison — a decoded token feeds the next position's state).
    const std::vector<uint32_t> a_dec = {9, 10, 11};  // positions 4, 5, 6
    const std::vector<uint32_t> b_dec = {12, 13};     // positions 3, 4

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

    // Solo references: each timeline alone, in fresh 1-slot envs.
    auto solo_a = std::make_unique<ExecutorEnv>(*model);
    prefill(solo_a, a);
    const std::vector<float> ref_a4 = decode_rows(*solo_a, {{a_dec[0], 4, 0}});
    const std::vector<float> ref_a5 = decode_rows(*solo_a, {{a_dec[1], 5, 0}});
    const std::vector<float> ref_a6 = decode_rows(*solo_a, {{a_dec[2], 6, 0}});
    auto solo_b = std::make_unique<ExecutorEnv>(*model);
    prefill(solo_b, b);
    const std::vector<float> ref_b3 = decode_rows(*solo_b, {{b_dec[0], 3, 0}});
    const std::vector<float> ref_b4 = decode_rows(*solo_b, {{b_dec[1], 4, 0}});

    // Dual env (2 slots), interleaved timeline.
    auto dual = std::make_unique<ExecutorEnv>(*model, 2);
    prefill(dual, a, /*slot=*/0);

    // Sanity: A's first decode (before B exists) matches solo — holds today.
    const std::vector<float> got_a4 = decode_rows(*dual, {{a_dec[0], 4, 0}});
    double err = max_diff(got_a4, ref_a4);
    std::cout << "  A@4 vs solo: " << err << std::endl;
    CHECK(err < 1e-5);

    // B's pos-0 prefill on slot 1 must NOT touch A's state.
    prefill(dual, b, /*slot=*/1);
    const std::vector<float> got_a5 = decode_rows(*dual, {{a_dec[1], 5, 0}});
    err = max_diff(got_a5, ref_a5);
    std::cout << "  A@5 after B prefill vs solo: " << err << std::endl;
    CHECK(err < 1e-5);

    // One mixed decode batch: A@6 (slot 0) + B@3 (slot 1).
    const std::vector<float> mixed = decode_rows(*dual, {{a_dec[2], 6, 0},
                                                         {b_dec[0], 3, 1}});
    const int64_t vocab = static_cast<int64_t>(kV);
    const std::vector<float> row_a(mixed.begin(), mixed.begin() + vocab);
    const std::vector<float> row_b(mixed.begin() + vocab, mixed.end());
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
        decode_rows(*dual, {{14, 7, 2}});
    } catch (const std::runtime_error& e) {
        threw = true;
        std::string msg = e.what();
        CHECK(msg.find("out of range") != std::string::npos);
    }
    CHECK(threw);
    // State intact after the rejected batch: B continues correctly.
    const std::vector<float> got_b4 = decode_rows(*dual, {{b_dec[1], 4, 1}});
    err = max_diff(got_b4, ref_b4);
    std::cout << "  B@4 after rejected OOB batch vs solo: " << err << std::endl;
    CHECK(err < 1e-5);
}

// ── Scheduler level: two concurrent SSM requests match two serial runs ───
// The gold test for per-slot state (ADR 0018): the full path — scheduler
// admission, ONE batched decode across both requests, the grouped scan —
// must produce exactly the tokens each request produces run alone (the
// deterministic seeded weights + temp-0 oracle from test_continuous_batching
// — which this mirrors on an SSM model). The executor-level test above
// recorded the pre-change failure this eliminates (B's pos-0 prefill wiped
// A's shared state; the mixed batch interleaved the two scans).
TEST(concurrent_ssm_requests_match_serial_generation) {
    auto model = make_ssm_model();
    auto ctx = std::make_shared<llama_context>(model, 64, 2);

    const std::vector<uint32_t> prompt_a = {1, 2, 3, 4};
    const std::vector<uint32_t> prompt_b = {5, 6, 7};
    const int32_t n_predict = 6;

    llama_sampling_params greedy;
    greedy.temperature = 0.0f;
    greedy.top_k = 40;
    greedy.top_p = 0.95f;
    greedy.min_p = 0.05f;

    // Serial reference: the historical single-stream path, fresh 1-slot
    // context. make_ssm_model is seeded (rng 4242) → identical weights.
    auto ref_model = make_ssm_model();
    llama_context ref(ref_model, 64);
    auto ref_a = ref.complete(prompt_a, n_predict, greedy);
    auto ref_b = ref.complete(prompt_b, n_predict, greedy);
    REQUIRE(!ref_a.empty() && !ref_b.empty());

    auto fut_a = std::make_shared<std::promise<std::vector<uint32_t>>>();
    auto fut_b = std::make_shared<std::promise<std::vector<uint32_t>>>();
    auto fa = fut_a->get_future();
    auto fb = fut_b->get_future();

    llama_scheduler sched(ctx, 2);
    llama_request ra;
    ra.type = request_type::COMPLETE;
    ra.prompt_tokens = prompt_a;
    ra.sampling = greedy;
    ra.n_predict = n_predict;
    ra.callback = [fut_a](const std::vector<uint32_t>& t) {
        try { fut_a->set_value(t); } catch (const std::future_error&) {}
    };
    ra.error_callback = [fut_a](const std::string& e) {
        try { fut_a->set_exception(std::make_exception_ptr(std::runtime_error(e))); }
        catch (const std::future_error&) {}
    };
    llama_request rb = ra;
    rb.prompt_tokens = prompt_b;
    rb.callback = [fut_b](const std::vector<uint32_t>& t) {
        try { fut_b->set_value(t); } catch (const std::future_error&) {}
    };
    rb.error_callback = [fut_b](const std::string& e) {
        try { fut_b->set_exception(std::make_exception_ptr(std::runtime_error(e))); }
        catch (const std::future_error&) {}
    };

    sched.start();
    REQUIRE(sched.submit(ra));
    REQUIRE(sched.submit(rb));
    REQUIRE(fa.wait_for(std::chrono::seconds(60)) == std::future_status::ready);
    REQUIRE(fb.wait_for(std::chrono::seconds(60)) == std::future_status::ready);
    auto got_a = fa.get();
    auto got_b = fb.get();
    CHECK(got_a == ref_a);
    CHECK(got_b == ref_b);
    sched.stop();
}

// ── Granite router flavor: raw-logits top-k, softmax over the k ─────────
TEST(route_softmax_top1_weight_is_one) {
    auto model = make_route_model();
    // Builder: the MoE branch runs on the 3D tensors; the Granite arch
    // switches the router flavor.
    ModelGraph graph = build_model_graph(*model);
    CHECK(graph.layers[0].ffn.kind == FFNSpec::Kind::MoE);
    CHECK(graph.layers[0].ffn.top_k == 1);
    CHECK(graph.layers[0].ffn.route_softmax == true);
    CHECK(graph.layers[0].attn.kind == AttentionSpec::Kind::Softmax);

    auto env = std::make_unique<ExecutorEnv>(*model);
    const std::vector<uint32_t> toks = {1, 2, 3, 5, 9};
    std::vector<float> got = prefill(env, toks);
    std::vector<int32_t> sel;
    std::vector<float> want = route_reference(*model, toks, &sel);
    CHECK(got.size() == want.size());
    if (got.size() == want.size()) {
        double max_err = 0.0;
        for (size_t i = 0; i < got.size(); ++i) {
            max_err = std::max(max_err, std::abs(static_cast<double>(got[i]) -
                                                 static_cast<double>(want[i])));
        }
        std::cout << "  top-1 route max err vs reference: " << max_err << std::endl;
        // With the sigmoid flavor the selected weight would be sigmoid(l)
        // != 1 — the mismatch lands around O(1), far past this gate.
        CHECK(max_err < 1e-4);
    }
}

TEST_MAIN();
