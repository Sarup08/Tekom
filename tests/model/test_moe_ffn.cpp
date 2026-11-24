// Coverage:
//   MoE FFN (Phase A, shared by M5 Granite / M6 DeepSeek): sigmoid router
//   -> top-k selection -> per-expert SwiGLU on the expert-major 3D slices
//   -> fused shared expert -> residual. Synthetic 1-layer model (4 experts,
//   top-2, 1 shared expert) through the real builder + CPU executor, checked
//   against an in-test reference implementation that re-derives every step
//   from the same weight tensors.
//   The attention block is a no-op (attn_v = 0 => attention output is
//   exactly zero, so the layer input passes through unchanged) — this
//   isolates the MoE stage; the dense attention path is covered elsewhere.
// Run: ctest --output-on-failure
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <memory>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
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

// ── Synthetic MoE model (GGUF tensor names) ─────────────────────────────
// n_embd 8, n_vocab 16, 1 layer, n_head 2, n_head_kv 2. MoE FFN: 4 routed
// experts, top-2, per-expert width 16, one shared expert of width 16 (the
// fused single-SwiGLU case, not the per-shared-expert case — DeepSeek's two
// shared experts are stored as one 2x-wide tensor, which is what this
// models). attn_v is zero so the attention sublayer contributes exactly 0.
const int32_t kE = 8;    // n_embd
const int32_t kV = 16;   // n_vocab
const int32_t kF = 16;   // per-expert FFN width
const int32_t kSW = 16;  // shared-expert width
const int32_t kNE = 4;   // routed experts
const int32_t kTK = 2;   // top-k
const float kEps = 1e-6f;  // matches IBackend::dispatch_rms_norm{,_with_weights}

std::shared_ptr<llama_model> make_moe_model() {
    auto model = std::make_shared<llama_model>(llama_model_config{});
    std::mt19937 rng(9876);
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
    // Attention: present so the builder keeps the Softmax kind, but V = 0
    // makes the whole sublayer an exact no-op (residual only).
    model->set_weight_data(p + "attn_norm", {kE}, rnd(static_cast<size_t>(kE)));
    model->set_weight_data(p + "attn_q", {kE, kE}, rnd(static_cast<size_t>(kE) * kE));
    model->set_weight_data(p + "attn_k", {kE, kE}, rnd(static_cast<size_t>(kE) * kE));
    model->set_weight_data(p + "attn_v", {kE, kE},
                           std::vector<float>(static_cast<size_t>(kE) * kE, 0.0f));
    model->set_weight_data(p + "attn_output", {kE, kE}, rnd(static_cast<size_t>(kE) * kE));

    // MoE FFN: expert tensors are 3D [K, N, E] innermost-first (expert-major,
    // matching the real GGUFs), router [K, E], shared experts 2D.
    model->set_weight_data(p + "ffn_norm", {kE}, rnd(static_cast<size_t>(kE)));
    model->set_weight_data(p + "ffn_gate_inp", {kE, kNE},
                           rnd(static_cast<size_t>(kE) * kNE));
    model->set_weight_data(p + "ffn_gate_exps", {kE, kF, kNE},
                           rnd(static_cast<size_t>(kE) * kF * kNE));
    model->set_weight_data(p + "ffn_up_exps", {kE, kF, kNE},
                           rnd(static_cast<size_t>(kE) * kF * kNE));
    model->set_weight_data(p + "ffn_down_exps", {kF, kE, kNE},
                           rnd(static_cast<size_t>(kF) * kE * kNE));
    model->set_weight_data(p + "ffn_gate_shexp", {kE, kSW},
                           rnd(static_cast<size_t>(kE) * kSW));
    model->set_weight_data(p + "ffn_up_shexp", {kE, kSW},
                           rnd(static_cast<size_t>(kE) * kSW));
    model->set_weight_data(p + "ffn_down_shexp", {kSW, kE},
                           rnd(static_cast<size_t>(kSW) * kE));

    llama_model_meta meta;
    meta.n_vocab = kV;
    meta.n_embd = kE;
    meta.n_layer = 1;
    meta.n_head = 2;
    meta.n_head_kv = 2;
    meta.n_ff = kF;
    meta.expert_used_count = kTK;
    model->set_meta(meta);
    return model;
}

// Prefills the tokens and returns the full [n_tokens, n_vocab] logits.
std::vector<float> run_moe(const std::shared_ptr<llama_model>& model,
                           const std::vector<uint32_t>& toks) {
    ModelGraph graph = build_model_graph(*model);
    if (graph.layers.empty()) throw std::runtime_error("empty graph");
    auto kv = std::make_unique<llama_kv_cache_view>(
        static_cast<int32_t>(graph.layers.size()) * graph.loop_factor,
        graph.layers[0].attn.n_head_kv, graph.layers[0].attn.head_dim, 64, 16, 1);
    CpuBackend backend;
    auto allocator = std::make_shared<CpuMemoryAllocator>();
    TransformerExecutor executor(graph, 64, kv->block_size(), &backend, allocator);
    executor.load_weights(*model);
    executor.attach_kv_cache(kv.get());

    llama_batch b = llama_batch::init(static_cast<int32_t>(toks.size()), 1);
    for (size_t i = 0; i < toks.size(); ++i) {
        b.add_token(toks[i], static_cast<int32_t>(i), 0, true);
    }
    Tensor out = executor.prefill(b);
    const int64_t d0 = out.shape().dims[0];
    const int64_t d1 = out.shape().dims[1];
    const float* p = static_cast<const float*>(out.data_ptr());
    return {p, p + d0 * d1};
}

// ── Reference (independent re-derivation of the same math) ──────────────
// GGUF tensors are innermost-first: shape {A,B} element (a,b) at b*A+a;
// shape {A,B,C} element (a,b,c) at (b*A+a)*C+c.

float sigmoid_f(float x) { return 1.0f / (1.0f + std::exp(-x)); }

std::vector<float> moe_reference(const llama_model& m,
                                 const std::vector<uint32_t>& toks,
                                 std::vector<std::vector<int32_t>>* selected = nullptr) {
    const auto* emb = m.get_weight_data("token_embd");
    const auto* head = m.get_weight_data("output");
    const auto* out_norm = m.get_weight_data("output_norm");
    const auto* ffn_norm = m.get_weight_data("blk.0.ffn_norm");
    const auto* router = m.get_weight_data("blk.0.ffn_gate_inp");
    const auto* gate_e = m.get_weight_data("blk.0.ffn_gate_exps");
    const auto* up_e = m.get_weight_data("blk.0.ffn_up_exps");
    const auto* down_e = m.get_weight_data("blk.0.ffn_down_exps");
    const auto* gate_s = m.get_weight_data("blk.0.ffn_gate_shexp");
    const auto* up_s = m.get_weight_data("blk.0.ffn_up_shexp");
    const auto* down_s = m.get_weight_data("blk.0.ffn_down_shexp");
    if (!emb || !head || !out_norm || !ffn_norm || !router || !gate_e || !up_e ||
        !down_e || !gate_s || !up_s || !down_s) {
        throw std::runtime_error("reference: missing weight data");
    }

    // rmsnorm row (the backend kernel's math): x / sqrt(mean(x^2) + eps) * gamma
    auto rms = [](const float* x, const float* gamma, float* out) {
        double ss = 0.0;
        for (int d = 0; d < kE; ++d) {
            ss += static_cast<double>(x[d]) * static_cast<double>(x[d]);
        }
        const float inv = 1.0f / std::sqrt(static_cast<float>(ss / kE) + kEps);
        for (int d = 0; d < kE; ++d) out[d] = x[d] * inv * gamma[d];
    };

    std::vector<std::vector<int32_t>> sel;
    std::vector<float> logits(static_cast<size_t>(toks.size()) * kV);
    for (size_t t = 0; t < toks.size(); ++t) {
        // Embedding (attention sublayer is a no-op: x1 == x0).
        const float* x1 = emb->data() + static_cast<size_t>(toks[t]) * kE;

        // Stage norm.
        float h[kE];
        rms(x1, ffn_norm->data(), h);

        // Router: sigmoid -> top-k (score desc, tie -> lower index).
        std::vector<std::pair<float, int32_t>> s(kNE);
        for (int e = 0; e < kNE; ++e) {
            float acc = 0.0f;
            for (int d = 0; d < kE; ++d) {
                acc += router->data()[static_cast<size_t>(e) * kE + static_cast<size_t>(d)] * h[d];
            }
            s[static_cast<size_t>(e)] = {sigmoid_f(acc), e};
        }
        std::sort(s.begin(), s.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });
        float sum = 0.0f;
        for (int i = 0; i < kTK; ++i) sum += s[static_cast<size_t>(i)].first;
        sel.push_back({s[0].second, s[1].second});

        // Routed expert SwiGLU, per selected expert. Expert tensors are
        // innermost-first {K, N, E}: element (k, n, e) at k + n*K + e*K*N,
        // so expert e is a contiguous [N, K] block at offset e*K*N.
        auto expert_out = [&](int32_t e, float* o) {
            const size_t base = static_cast<size_t>(e) * kE * kF;
            float hh[kF];
            for (int i = 0; i < kF; ++i) {
                float ag = 0.0f, au = 0.0f;
                for (int d = 0; d < kE; ++d) {
                    const size_t idx = base + static_cast<size_t>(i) * kE +
                                       static_cast<size_t>(d);
                    ag += gate_e->data()[idx] * h[d];
                    au += up_e->data()[idx] * h[d];
                }
                hh[i] = ag * sigmoid_f(ag) * au;
            }
            for (int d = 0; d < kE; ++d) {
                float acc = 0.0f;
                for (int i = 0; i < kF; ++i) {
                    const size_t idx = base + static_cast<size_t>(d) * kF +
                                       static_cast<size_t>(i);
                    acc += down_e->data()[idx] * hh[i];
                }
                o[d] = acc;
            }
        };
        float o0[kE], o1[kE];
        expert_out(s[0].second, o0);
        expert_out(s[1].second, o1);

        // Shared expert: one dense SwiGLU of width kSW.
        float gs[kSW], us[kSW], hs[kSW], os[kE];
        for (int i = 0; i < kSW; ++i) {
            float ag = 0.0f, au = 0.0f;
            for (int d = 0; d < kE; ++d) {
                ag += gate_s->data()[static_cast<size_t>(i) * kE + static_cast<size_t>(d)] * h[d];
                au += up_s->data()[static_cast<size_t>(i) * kE + static_cast<size_t>(d)] * h[d];
            }
            gs[i] = ag;
            us[i] = au;
            hs[i] = ag * sigmoid_f(ag) * au;
        }
        for (int d = 0; d < kE; ++d) {
            float acc = 0.0f;
            for (int i = 0; i < kSW; ++i) {
                acc += down_s->data()[static_cast<size_t>(d) * kSW + static_cast<size_t>(i)] * hs[i];
            }
            os[d] = acc;
        }

        // x2 = x1 + shared + sum_k w_k * expert_k
        float x2[kE];
        for (int d = 0; d < kE; ++d) {
            x2[d] = x1[d] + os[d] + (s[0].first / sum) * o0[d] +
                    (s[1].first / sum) * o1[d];
        }

        // Final RMSNorm (no weights) * output_norm, then the head.
        float y[kE];
        double ss = 0.0;
        for (int d = 0; d < kE; ++d) {
            ss += static_cast<double>(x2[d]) * static_cast<double>(x2[d]);
        }
        const float inv = 1.0f / std::sqrt(static_cast<float>(ss / kE) + kEps);
        for (int d = 0; d < kE; ++d) y[d] = x2[d] * inv * out_norm->data()[d];
        for (int v = 0; v < kV; ++v) {
            float acc = 0.0f;
            for (int d = 0; d < kE; ++d) {
                acc += y[d] * head->data()[static_cast<size_t>(v) * kE + static_cast<size_t>(d)];
            }
            logits[t * static_cast<size_t>(kV) + static_cast<size_t>(v)] = acc;
        }
    }
    if (selected) *selected = std::move(sel);
    return logits;
}

// ── gpt-oss MoE: SwiGLU-OAI + biases + raw-logit softmax routing ─────────
// The reference ggml op (GATED_SWIGLU-OAI, alpha 1.702, limit 7): the gate
// branch goes through x/(1+exp(-1.702x)) capped at 7; the up branch is
// clamped to [-7,7] then shifted by +1. gpt-oss routes by softmax over the
// top-k RAW logits (not sigmoid) and has NO shared expert — this variant
// isolates exactly that, with biases on the router, every expert gate/up, and
// every down.
static float swiglu_oai_f(float gate, float up) {
    const float alpha = 1.702f, limit = 7.0f;
    const float x = std::min(gate, limit);
    const float u = std::clamp(up, -limit, limit);
    return (x / (1.0f + std::exp(-alpha * x))) * (u + 1.0f);
}

// Same base as make_moe_model but gpt-oss-shaped: no shared expert, and the
// router + all three expert tensors carry biases.
std::shared_ptr<llama_model> make_gptoss_model() {
    auto model = std::make_shared<llama_model>(llama_model_config{});
    std::mt19937 rng(4321);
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
    // Attention: present so the builder keeps the Softmax kind, V = 0 makes it
    // an exact no-op (residual only) — isolates the MoE stage.
    model->set_weight_data(p + "attn_norm", {kE}, rnd(static_cast<size_t>(kE)));
    model->set_weight_data(p + "attn_q", {kE, kE}, rnd(static_cast<size_t>(kE) * kE));
    model->set_weight_data(p + "attn_k", {kE, kE}, rnd(static_cast<size_t>(kE) * kE));
    model->set_weight_data(p + "attn_v", {kE, kE},
                           std::vector<float>(static_cast<size_t>(kE) * kE, 0.0f));
    model->set_weight_data(p + "attn_output", {kE, kE}, rnd(static_cast<size_t>(kE) * kE));

    // MoE FFN + biases (gpt-oss): router [E], expert gate/up [N, E],
    // expert down [embd, E]. No ffn_*_shexp (shared_width stays 0).
    model->set_weight_data(p + "ffn_norm", {kE}, rnd(static_cast<size_t>(kE)));
    model->set_weight_data(p + "ffn_gate_inp", {kE, kNE},
                           rnd(static_cast<size_t>(kE) * kNE));
    model->set_weight_data(p + "ffn_gate_inp_b", {kNE}, rnd(static_cast<size_t>(kNE)));
    model->set_weight_data(p + "ffn_gate_exps", {kE, kF, kNE},
                           rnd(static_cast<size_t>(kE) * kF * kNE));
    model->set_weight_data(p + "ffn_gate_exps_b", {kF, kNE},
                           rnd(static_cast<size_t>(kF) * kNE));
    model->set_weight_data(p + "ffn_up_exps", {kE, kF, kNE},
                           rnd(static_cast<size_t>(kE) * kF * kNE));
    model->set_weight_data(p + "ffn_up_exps_b", {kF, kNE},
                           rnd(static_cast<size_t>(kF) * kNE));
    model->set_weight_data(p + "ffn_down_exps", {kF, kE, kNE},
                           rnd(static_cast<size_t>(kF) * kE * kNE));
    model->set_weight_data(p + "ffn_down_exps_b", {kE, kNE},
                           rnd(static_cast<size_t>(kE) * kNE));

    llama_model_meta meta;
    meta.n_vocab = kV;
    meta.n_embd = kE;
    meta.n_layer = 1;
    meta.n_head = 2;
    meta.n_head_kv = 2;
    meta.n_ff = kF;
    meta.expert_used_count = kTK;
    model->set_meta(meta);
    return model;
}

// Run the gpt-oss MoE flavor through the real builder + CPU executor. The
// synthetic model carries no arch, so the builder leaves act/route_softmax at
// their defaults — override them here to force the gpt-oss path (the builder's
// arch-gated selection of these is Phase C, tested separately).
std::vector<float> run_moe_gptoss(const std::shared_ptr<llama_model>& model,
                                  const std::vector<uint32_t>& toks) {
    ModelGraph graph = build_model_graph(*model);
    if (graph.layers.empty()) throw std::runtime_error("empty graph");
    graph.layers[0].ffn.act = FFNSpec::Act::SwiGLU_OAI;
    graph.layers[0].ffn.route_softmax = true;
    auto kv = std::make_unique<llama_kv_cache_view>(
        static_cast<int32_t>(graph.layers.size()) * graph.loop_factor,
        graph.layers[0].attn.n_head_kv, graph.layers[0].attn.head_dim, 64, 16, 1);
    CpuBackend backend;
    auto allocator = std::make_shared<CpuMemoryAllocator>();
    TransformerExecutor executor(graph, 64, kv->block_size(), &backend, allocator);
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

// Independent re-derivation of the gpt-oss MoE: rmsnorm -> raw-logit softmax
// router (bias, top-k, softmax over selected) -> per-expert SwiGLU-OAI (gate/
// up bias) -> down (down bias) -> weighted sum -> residual -> final norm ->
// head. No shared expert. GGUF tensors are innermost-first.
std::vector<float> gptoss_reference(const llama_model& m,
                                    const std::vector<uint32_t>& toks,
                                    std::vector<std::vector<int32_t>>* selected = nullptr) {
    const auto* emb = m.get_weight_data("token_embd");
    const auto* head = m.get_weight_data("output");
    const auto* out_norm = m.get_weight_data("output_norm");
    const auto* ffn_norm = m.get_weight_data("blk.0.ffn_norm");
    const auto* router = m.get_weight_data("blk.0.ffn_gate_inp");
    const auto* router_b = m.get_weight_data("blk.0.ffn_gate_inp_b");
    const auto* gate_e = m.get_weight_data("blk.0.ffn_gate_exps");
    const auto* gate_b = m.get_weight_data("blk.0.ffn_gate_exps_b");
    const auto* up_e = m.get_weight_data("blk.0.ffn_up_exps");
    const auto* up_b = m.get_weight_data("blk.0.ffn_up_exps_b");
    const auto* down_e = m.get_weight_data("blk.0.ffn_down_exps");
    const auto* down_b = m.get_weight_data("blk.0.ffn_down_exps_b");
    if (!emb || !head || !out_norm || !ffn_norm || !router || !router_b ||
        !gate_e || !gate_b || !up_e || !up_b || !down_e || !down_b) {
        throw std::runtime_error("gptoss reference: missing weight data");
    }

    auto rms = [](const float* x, const float* gamma, float* out) {
        double ss = 0.0;
        for (int d = 0; d < kE; ++d)
            ss += static_cast<double>(x[d]) * static_cast<double>(x[d]);
        const float inv = 1.0f / std::sqrt(static_cast<float>(ss / kE) + kEps);
        for (int d = 0; d < kE; ++d) out[d] = x[d] * inv * gamma[d];
    };

    std::vector<std::vector<int32_t>> sel;
    std::vector<float> logits(static_cast<size_t>(toks.size()) * kV);
    for (size_t t = 0; t < toks.size(); ++t) {
        const float* x1 = emb->data() + static_cast<size_t>(toks[t]) * kE;
        float h[kE];
        rms(x1, ffn_norm->data(), h);

        // Router: raw logit + bias, top-k (score desc, tie -> lower index),
        // softmax over the selected logits.
        std::vector<std::pair<float, int32_t>> s(kNE);
        for (int e = 0; e < kNE; ++e) {
            float acc = 0.0f;
            for (int d = 0; d < kE; ++d)
                acc += router->data()[static_cast<size_t>(e) * kE + static_cast<size_t>(d)] * h[d];
            s[static_cast<size_t>(e)] = {acc + router_b->data()[e], e};
        }
        std::sort(s.begin(), s.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });
        const float max_l = s[0].first;
        float sum = 0.0f;
        for (int i = 0; i < kTK; ++i) sum += std::exp(s[static_cast<size_t>(i)].first - max_l);
        for (int i = 0; i < kTK; ++i)
            s[static_cast<size_t>(i)].first =
                std::exp(s[static_cast<size_t>(i)].first - max_l) / sum;
        sel.push_back({s[0].second, s[1].second});

        // Routed experts, SwiGLU-OAI with per-expert gate/up/down biases.
        auto expert_out = [&](int32_t e, float* o) {
            const size_t base = static_cast<size_t>(e) * kE * kF;
            float hh[kF];
            for (int i = 0; i < kF; ++i) {
                float ag = 0.0f, au = 0.0f;
                for (int d = 0; d < kE; ++d) {
                    const size_t idx = base + static_cast<size_t>(i) * kE +
                                       static_cast<size_t>(d);
                    ag += gate_e->data()[idx] * h[d];
                    au += up_e->data()[idx] * h[d];
                }
                // gate/up bias is [N, E]: expert e at offset e*kF.
                hh[i] = swiglu_oai_f(
                    ag + gate_b->data()[static_cast<size_t>(e) * kF + static_cast<size_t>(i)],
                    au + up_b->data()[static_cast<size_t>(e) * kF + static_cast<size_t>(i)]);
            }
            for (int d = 0; d < kE; ++d) {
                float acc = 0.0f;
                for (int i = 0; i < kF; ++i) {
                    const size_t idx = base + static_cast<size_t>(d) * kF +
                                       static_cast<size_t>(i);
                    acc += down_e->data()[idx] * hh[i];
                }
                // down bias is [embd, E]: expert e at offset e*kE.
                o[d] = acc + down_b->data()[static_cast<size_t>(e) * kE + static_cast<size_t>(d)];
            }
        };
        float o0[kE], o1[kE];
        expert_out(s[0].second, o0);
        expert_out(s[1].second, o1);

        // x2 = x1 + sum_k w_k * expert_k (no shared expert).
        float x2[kE];
        for (int d = 0; d < kE; ++d)
            x2[d] = x1[d] + s[0].first * o0[d] + s[1].first * o1[d];

        // Final RMSNorm (no weights) * output_norm, then the head.
        float y[kE];
        double ss = 0.0;
        for (int d = 0; d < kE; ++d)
            ss += static_cast<double>(x2[d]) * static_cast<double>(x2[d]);
        const float inv = 1.0f / std::sqrt(static_cast<float>(ss / kE) + kEps);
        for (int d = 0; d < kE; ++d) y[d] = x2[d] * inv * out_norm->data()[d];
        for (int v = 0; v < kV; ++v) {
            float acc = 0.0f;
            for (int d = 0; d < kE; ++d)
                acc += y[d] * head->data()[static_cast<size_t>(v) * kE + static_cast<size_t>(d)];
            logits[t * static_cast<size_t>(kV) + static_cast<size_t>(v)] = acc;
        }
    }
    if (selected) *selected = std::move(sel);
    return logits;
}

}  // namespace

// ── Builder: MoE spec detected from the 3D expert tensors ───────────────
TEST(moe_ffn_builder_spec) {
    auto model = make_moe_model();
    ModelGraph graph = build_model_graph(*model);
    const auto& ffn = graph.layers[0].ffn;
    CHECK(ffn.kind == FFNSpec::Kind::MoE);
    CHECK(ffn.n_experts == kNE);
    CHECK(ffn.top_k == kTK);
    CHECK(ffn.n_ff == kF);  // per-expert width (from the tensor shape)
    CHECK(ffn.shared_width == kSW);
    // Attention stays a plain (no-op) Softmax block — SSM/MLA kinds are M5/M6.
    CHECK(graph.layers[0].attn.kind == AttentionSpec::Kind::Softmax);
}

// ── Executor vs reference: routing, weighted sum, shared, residual ──────
TEST(moe_ffn_matches_reference) {
    auto model = make_moe_model();

    // 3-token prefill (M > 1 matmul path, per-expert batching).
    const std::vector<uint32_t> toks3 = {1, 2, 3};
    std::vector<float> got = run_moe(model, toks3);
    std::vector<std::vector<int32_t>> sel;
    std::vector<float> want = moe_reference(*model, toks3, &sel);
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
    // The random router must have exercised more than one expert — otherwise
    // the routing/selection path is under-tested. (Fails => pick a new seed.)
    std::set<int32_t> used;
    for (const auto& row : sel) for (int e : row) used.insert(e);
    std::cout << "  distinct experts used across 3 tokens: " << used.size()
              << std::endl;
    CHECK(used.size() >= 3);

    // Single token (M == 1 path).
    const std::vector<uint32_t> toks1 = {7};
    got = run_moe(model, toks1);
    want = moe_reference(*model, toks1);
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

// ── Determinism: identical rerun, bit-identical logits ──────────────────
TEST(moe_ffn_deterministic) {
    auto model = make_moe_model();
    const std::vector<uint32_t> toks = {1, 2, 3, 5};
    std::vector<float> a = run_moe(model, toks);
    std::vector<float> b = run_moe(model, toks);
    CHECK(a.size() == b.size());
    bool identical = a.size() == b.size();
    for (size_t i = 0; identical && i < a.size(); ++i) {
        identical = (a[i] == b[i]);
    }
    CHECK(identical);
}

// ── dispatch_swiglu_oai: formula + CPU/Metal parity ──────────────────────
// The gate branch caps at 7 before the sigmoid-like term; the up branch is
// clamped to [-7,7] then shifted +1. Inputs span past +/-7 so both the cap and
// the clamp are exercised. CPU is the reference; Metal must match it.
TEST(swiglu_oai_kernel) {
    const size_t n = 512;
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-9.0f, 9.0f);
    std::vector<float> gate(n), up(n);
    for (auto& x : gate) x = dist(rng);
    for (auto& x : up) x = dist(rng);

    std::vector<float> ref(n);
    for (size_t i = 0; i < n; ++i) ref[i] = swiglu_oai_f(gate[i], up[i]);

    CpuBackend cpu;
    std::vector<float> out(n);
    cpu.dispatch_swiglu_oai(gate.data(), up.data(), out.data(), static_cast<int64_t>(n));
    double max_err = 0.0;
    for (size_t i = 0; i < n; ++i)
        max_err = std::max(max_err, std::abs(static_cast<double>(out[i] - ref[i])));
    std::cout << "  swiglu_oai CPU max_err=" << max_err << std::endl;
    CHECK(max_err < 1e-5);

#ifdef HAVE_METAL
    if (MetalBackend::is_available()) {
        MetalBackend metal;
        std::vector<float> gout(n);
        metal.dispatch_swiglu_oai(gate.data(), up.data(), gout.data(),
                                  static_cast<int64_t>(n));
        double merr = 0.0, par = 0.0;
        for (size_t i = 0; i < n; ++i) {
            merr = std::max(merr, std::abs(static_cast<double>(gout[i] - ref[i])));
            par = std::max(par, std::abs(static_cast<double>(gout[i] - out[i])));
        }
        std::cout << "  swiglu_oai Metal max_err=" << merr
                  << " cpu<->metal=" << par << std::endl;
        CHECK(merr < 1e-4);
        CHECK(par < 1e-4);
    } else {
        std::cout << "  swiglu_oai SKIP Metal (not available)" << std::endl;
    }
#endif
}

// ── Executor vs reference: OAI + biases + raw-logit softmax routing ──────
TEST(moe_gptoss_oai_biases) {
    auto model = make_gptoss_model();

    // 3-token prefill (M > 1 matmul path, per-expert batching).
    const std::vector<uint32_t> toks3 = {1, 2, 3};
    std::vector<float> got = run_moe_gptoss(model, toks3);
    std::vector<std::vector<int32_t>> sel;
    std::vector<float> want = gptoss_reference(*model, toks3, &sel);
    CHECK(got.size() == want.size());
    if (got.size() == want.size()) {
        double max_err = 0.0;
        for (size_t i = 0; i < got.size(); ++i)
            max_err = std::max(max_err, std::abs(static_cast<double>(got[i]) -
                                                 static_cast<double>(want[i])));
        std::cout << "  gpt-oss 3-token max err vs reference: " << max_err << std::endl;
        CHECK(max_err < 1e-4);
    }
    // The random router must have exercised more than one expert.
    std::set<int32_t> used;
    for (const auto& row : sel) for (int e : row) used.insert(e);
    std::cout << "  gpt-oss distinct experts used across 3 tokens: " << used.size()
              << std::endl;
    CHECK(used.size() >= 3);

    // Single token (M == 1 path).
    const std::vector<uint32_t> toks1 = {7};
    got = run_moe_gptoss(model, toks1);
    want = gptoss_reference(*model, toks1);
    CHECK(got.size() == want.size());
    if (got.size() == want.size()) {
        double max_err = 0.0;
        for (size_t i = 0; i < got.size(); ++i)
            max_err = std::max(max_err, std::abs(static_cast<double>(got[i]) -
                                                 static_cast<double>(want[i])));
        std::cout << "  gpt-oss 1-token max err vs reference: " << max_err << std::endl;
        CHECK(max_err < 1e-4);
    }
}

TEST_MAIN();
