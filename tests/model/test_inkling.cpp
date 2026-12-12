// Coverage:
//   Inkling-2 (arch "inkling2_loop"): a looped hybrid decoder. Every layer is a
//   conv-augmented no-RoPE GQA attention block (sliding-window "SWA" or
//   full-context) + a situ-beta MoE; the core band [loop_start, loop_end) is
//   run loop_count passes with cross-pass depth control.
//   This file is the SUBTASK-A gate: the builder (build_model_graph) must turn
//   the arch + tensor presence + inkling2_loop.* metadata into the right graph:
//     - arch-wide InklingSpec (loop params, conv, relative, situ knobs) +
//       embed RMS norm + LM-head logit soft-cap;
//     - per layer: AttentionSpec::Kind::Inkling (no-RoPE, gated, conv_k),
//       full_attn routed by the presence of attn_k_conv_proj, window =
//       sliding_window for SWA / 0 for full;
//     - per layer: MoE FFN with the Situ activation + FUSED gate_up + raw-logits
//       top-k routing + the expert_weights_scale, per-expert width from the
//       down tensor's input dim.
//   The executor path (execute_inkling, the loop, the control/mix) and its
//   reference are the follow-up subtasks; a real-model smoke is subtask E.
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
#include <utility>
#include <vector>

#include "tekom/core/tensor.h"
#include "tekom/model/llama_context.h"
#include "tekom/model/llama_model.h"
#include "tekom/model/model_graph_builder.h"
#include "tekom/runtime/transformer_executor.h"
#include "tekom/backend/cpu/cpu_backend.h"
#include "tekom/backend/cpu/cpu_allocator.h"
#include "tekom/test/test_common.h"
#include "tekom/model/llama_scheduler.h"

#include <chrono>
#include <future>

using namespace tekom;

namespace {

// ── Extended synthetic model (all weights the full forward reads) ──────────
// Dims (small, but a valid loop shape): kE = n_embd, kHD = head_dim,
// kH = n_head, kHkv = n_head_kv, kF = per-expert width, kNE = n_experts,
// kConv = shortconv.l_cache, kLoopStart/End = core band, kLoopCount passes,
// kGateRank = loop gate rank, kBlock = attn_res.block_size.
// n_embd_k_gqa = kHkv * kHD = 8;  n_sconv = 2*n_embd_k_gqa + 2*kE = 48.
// Layers 3 and 7 are full-context (carry attn_k_conv_proj + attn_v_conv_proj).
// Layers 0 and 1 (prelude) are SWA; core 2-5 and postlude 6-7 mix SWA/full.
const int32_t kE = 16;        // n_embd
const int32_t kV = 24;        // n_vocab
const int32_t kNL = 8;        // layers (n_phys)
const int32_t kH = 2;         // n_head
const int32_t kHkv = 1;       // n_head_kv (GQA)
const int32_t kHD = 8;        // head_dim (n_embd / n_head)
const int32_t kF = 8;         // per-expert FFN width
const int32_t kNE = 4;        // routed experts
const int32_t kTK = 2;        // top_k
const float kScale = 8.0f;    // expert_weights_scale (Inkling-2)
const int32_t kWin = 16;      // sliding_window (SWA width)
const int32_t kConv = 4;      // shortconv.l_cache (conv kernel)
const int32_t kLoopStart = 2; // loop core start
const int32_t kLoopEnd = 6;   // loop core end
const int32_t kLoopCount = 3; // loop passes
const int32_t kGateRank = 4;  // loop.gate_rank
const int32_t kBlock = 2;     // attn_res.block_size
const float kSoftcap = 30.0f; // final_logit_softcapping
const int32_t kNRel = 16;     // relative_length (R vector width)
const int32_t kNExtent = 16;  // relative_extent (bias table size, SWA==full here)
const int64_t kNakGqa = kHkv * kHD;  // = 8
const float kEps = 1e-6f;

// Layers that are full-context attention (carry attn_k_conv_proj). Mirrors the
// real model's every-block_size-th layer being full; here layers 3 and 7.
bool is_full_layer(int32_t i) { return i == 3 || i == 7; }

std::shared_ptr<llama_model> make_inkling_model() {
    auto model = std::make_shared<llama_model>(llama_model_config{});
    std::mt19937 rng(1201);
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
    model->set_weight_data("token_embd_norm", {kE}, rnd(static_cast<size_t>(kE)));
    model->set_weight_data("output_res_query", {kE}, rnd(static_cast<size_t>(kE)));

    for (int32_t i = 0; i < kNL; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        const bool full = is_full_layer(i);
        // Q/K/V/rel/sink/gate projections [n_embd, out].
        model->set_weight_data(p + "attn_q", {kE, kH * kHD},
                               rnd(static_cast<size_t>(kE) * kH * kHD));
        model->set_weight_data(p + "attn_k", {kE, kHkv * kHD},
                               rnd(static_cast<size_t>(kE) * kHkv * kHD));
        model->set_weight_data(p + "attn_v", {kE, kHkv * kHD},
                               rnd(static_cast<size_t>(kE) * kHkv * kHD));
        model->set_weight_data(p + "attn_rel", {kE, kNRel * kH},
                               rnd(static_cast<size_t>(kE) * kNRel * kH));
        model->set_weight_data(p + "attn_sink_proj", {kE, kH},
                               rnd(static_cast<size_t>(kE) * kH));
        model->set_weight_data(p + "attn_gate", {kE, kH * kHD},
                               rnd(static_cast<size_t>(kE) * kH * kHD));
        // Clips/bias/convs.
        model->set_weight_data(p + "attn_q_clip", {kHD, kH},
                               rnd(static_cast<size_t>(kHD) * kH));
        model->set_weight_data(p + "attn_rel_clip", {kNRel, kH},
                               rnd(static_cast<size_t>(kNRel) * kH));
        model->set_weight_data(p + "attn_rel_bias", {kNRel, kNExtent},
                               rnd(static_cast<size_t>(kNRel) * kNExtent));
        model->set_weight_data(p + "attn_k_conv", {kConv, kHkv * kHD},
                               rnd(static_cast<size_t>(kConv) * kHkv * kHD));
        model->set_weight_data(p + "attn_v_conv", {kConv, kHkv * kHD},
                               rnd(static_cast<size_t>(kConv) * kHkv * kHD));
        model->set_weight_data(p + "attn_post_conv", {kConv, kE},
                               rnd(static_cast<size_t>(kConv) * kE));
        model->set_weight_data(p + "ffn_post_conv", {kConv, kE},
                               rnd(static_cast<size_t>(kConv) * kE));
        model->set_weight_data(p + "ffn_gate_inp", {kE, kNE},
                               rnd(static_cast<size_t>(kE) * kNE));
        model->set_weight_data(p + "ffn_exp_probs_b", {kNE},
                               rnd(static_cast<size_t>(kNE)));
        model->set_weight_data(p + "ffn_res_query", {kE},
                               rnd(static_cast<size_t>(kE)));
        model->set_weight_data(p + "ffn_norm", {kE}, rnd(static_cast<size_t>(kE)));
        // O projection: [n_head*head_dim, n_embd] (innermost-first).
        model->set_weight_data(p + "attn_output", {kH * kHD, kE},
                               rnd(static_cast<size_t>(kH) * kHD * kE));
        // MoE: FUSED gate_up experts [n_embd, 2*n_ff, E] + down [n_ff, n_embd, E].
        model->set_weight_data(p + "ffn_gate_up_exps", {kE, 2 * kF, kNE},
                               rnd(static_cast<size_t>(kE) * 2 * kF * kNE));
        model->set_weight_data(p + "ffn_down_exps", {kF, kE, kNE},
                               rnd(static_cast<size_t>(kF) * kE * kNE));
        if (full) {
            // Full-attn carry the dynamic conv projections + per-input norms;
            // the builder's full/SWA discriminator is attn_k_conv_proj.
            model->set_weight_data(p + "attn_k_conv_proj", {kE, kConv * kHkv},
                                   rnd(static_cast<size_t>(kE) * kConv * kHkv));
            model->set_weight_data(p + "attn_v_conv_proj", {kE, kConv * kHkv},
                                   rnd(static_cast<size_t>(kE) * kConv * kHkv));
            model->set_weight_data(p + "attn_q_inp_norm", {kE},
                                   rnd(static_cast<size_t>(kE)));
            model->set_weight_data(p + "attn_k_inp_norm", {kE},
                                   rnd(static_cast<size_t>(kE)));
            model->set_weight_data(p + "attn_v_inp_norm", {kE},
                                   rnd(static_cast<size_t>(kE)));
        } else {
            model->set_weight_data(p + "attn_norm", {kE},
                                   rnd(static_cast<size_t>(kE)));
        }
        // attn_res_query: layer 0 has none (reference: only i>0 do); SWA has 1
        // query, full has 3.
        if (i > 0) {
            const int32_t nq = full ? 3 : 1;
            model->set_weight_data(p + "attn_res_query", {kE, nq},
                                   rnd(static_cast<size_t>(kE) * nq));
        }
        // Loop weights (core layers 2..5): msg_query + ctrl down/gain/forget.
        if (i >= kLoopStart && i < kLoopEnd) {
            model->set_weight_data(p + "loop_msg_query", {kE, 4},
                                   rnd(static_cast<size_t>(kE) * 4));
            for (int c = 0; c < 4; ++c) {
                const char* cn[4] = {"q", "k", "v", "ffn"};
                model->set_weight_data(p + std::string("loop_") + cn[c] + "_ctrl_down",
                                       {2 * kE, kGateRank},
                                       rnd(static_cast<size_t>(2 * kE) * kGateRank));
                model->set_weight_data(p + std::string("loop_") + cn[c] + "_ctrl_gain",
                                       {kGateRank, kE},
                                       rnd(static_cast<size_t>(kGateRank) * kE));
                model->set_weight_data(p + std::string("loop_") + cn[c] + "_ctrl_forget",
                                       {kGateRank, kE},
                                       rnd(static_cast<size_t>(kGateRank) * kE));
            }
        }
    }

    llama_model_meta meta;
    meta.arch_id = llama_arch::INKLING2;
    meta.n_vocab = kV;
    meta.n_embd = kE;
    meta.n_layer = kNL;
    meta.n_head = kH;
    meta.n_head_kv = kHkv;
    meta.n_ff = kF;
    meta.expert_used_count = kTK;
    meta.expert_weights_scale = kScale;
    meta.sliding_window = kWin;
    meta.attn_conv_k = kConv;
    meta.loop_start = kLoopStart;
    meta.loop_end = kLoopEnd;
    meta.loop_count = kLoopCount;
    meta.loop_gate_rank = kGateRank;
    meta.attn_res_block_size = kBlock;
    meta.relative_length = kNRel;
    meta.relative_extent = kNExtent;
    meta.relative_clip = 8.0f;
    meta.qk_clip = 22.627f;
    meta.log_scale_floor = 8192;
    meta.log_scale_alpha = 0.1f;
    meta.situ_beta = 4.0f;
    meta.situ_linear_beta = 25.0f;
    meta.final_logit_softcapping = kSoftcap;
    model->set_meta(meta);
    return model;
}

}  // namespace

// ── Independent in-test reference ─────────────────────────────────────────
// Re-derives the Inkling-2 forward in plain host loops — an independent
// transcription of the reference math (llama.cpp inkling2.cpp + loop wiring),
// independent of the executor. Per layer: depth-mix (attn_res_query) -> loop
// control (passes 2+) -> RMS norm -> Q/K/V/R/sink/gate proj -> K/V conv (+
// dynamic taps for full) -> clip + tau (full) -> rel-bias table -> causal zero-
// sink attention (SWA window / full) -> sigmoid gate -> O proj -> post conv ->
// block residual -> MoE (situ) -> post conv -> residual. Weights read from the
// model's FP32 data (same [innermost-first] layout tekom uses).
namespace {

inline float sigmoid_f(float x) { return 1.0f / (1.0f + std::exp(-x)); }

inline void rms_row(const float* x, const float* gamma, float* y, size_t n, float eps) {
    double ss = 0.0;
    for (size_t i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(n)) + eps);
    for (size_t i = 0; i < n; ++i) y[i] = x[i] * inv * gamma[i];
}

inline void clip_vec(const float* v, const float* scale, float* out, size_t L, float thr) {
    double ss = 0.0;
    for (size_t i = 0; i < L; ++i) {
        out[i] = scale ? v[i] * scale[i] : v[i];
        ss += static_cast<double>(out[i]) * static_cast<double>(out[i]);
    }
    const float f = thr / std::max(std::sqrt(static_cast<float>(ss)), thr);
    for (size_t i = 0; i < L; ++i) out[i] *= f;
}

// Depth-mix: states = [RMS-norm(blocks.back()), ..., RMS-norm(blocks.front()),
// RMS-norm(cur)]; out[q,t] = sum_s softmax_s(states·query/sqrt(n_embd)) * state.
inline void depth_mix(const std::vector<std::vector<float>>& blocks,
                      const std::vector<float>& cur, const float* query,
                      size_t n_queries, size_t n_tokens, size_t n_embd,
                      std::vector<float>& out) {
    const size_t nb = static_cast<size_t>(blocks.size());
    const size_t n_states = nb + 1;
    const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(n_embd));
    const float eps = 1e-6f;
    out.assign(n_queries * n_tokens * n_embd, 0.0f);
    for (size_t t = 0; t < n_tokens; ++t) {
        std::vector<float> normed(n_states * static_cast<size_t>(n_embd), 0.0f);
        for (size_t s = 0; s < n_states; ++s) {
            const float* sp = (s < nb) ? blocks[static_cast<size_t>(nb - 1 - s)].data() + t * n_embd
                                       : cur.data() + t * n_embd;
            double ss = 0.0;
            for (size_t i = 0; i < n_embd; ++i) ss += static_cast<double>(sp[i]) * static_cast<double>(sp[i]);
            const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(n_embd)) + eps);
            float* dst = normed.data() + s * n_embd;
            for (size_t i = 0; i < n_embd; ++i) dst[i] = sp[i] * inv;
        }
        for (size_t q = 0; q < n_queries; ++q) {
            const float* qv = query + q * n_embd;
            std::vector<float> w(n_states, 0.0f);
            float max_s = -1e30f;
            for (size_t s = 0; s < n_states; ++s) {
                const float* nr = normed.data() + s * n_embd;
                float dot = 0.0f;
                for (size_t i = 0; i < n_embd; ++i) dot += nr[i] * qv[i];
                w[static_cast<size_t>(s)] = dot * inv_sqrt;
                if (w[static_cast<size_t>(s)] > max_s) max_s = w[static_cast<size_t>(s)];
            }
            double sum = 0.0;
            for (size_t s = 0; s < n_states; ++s) {
                w[static_cast<size_t>(s)] = std::exp(w[static_cast<size_t>(s)] - max_s);
                sum += static_cast<double>(w[static_cast<size_t>(s)]);
            }
            float* orow = out.data() + (q * n_tokens + t) * n_embd;
            std::fill(orow, orow + n_embd, 0.0f);
            for (size_t s = 0; s < n_states; ++s) {
                const float ws = w[static_cast<size_t>(s)] / static_cast<float>(sum);
                const float* nr = normed.data() + s * n_embd;
                for (size_t i = 0; i < n_embd; ++i) orow[i] += ws * nr[i];
            }
        }
    }
}

// Cross-pass control (passes 2+): gate = rms_norm([cur; message]) (2*n_embd);
// g = down @ gate (rank); gain = tanh(gain_w @ g); forget = tanh(forget_w @ g);
// cur = (1 - forget) * cur + gain * message. cur is [n_tokens, n_embd].
inline void control_message(std::vector<float>& cur, const float* message,
                           const float* ctrl_down, const float* ctrl_gain,
                           const float* ctrl_forget, size_t n_tokens,
                           size_t n_embd, size_t rank) {
    const float eps = 1e-6f;
    for (size_t t = 0; t < n_tokens; ++t) {
        float* cp = cur.data() + t * n_embd;
        const float* mp = message + t * n_embd;
        double ss = 0.0;
        for (size_t i = 0; i < n_embd; ++i)
            ss += static_cast<double>(cp[i]) * static_cast<double>(cp[i]) + static_cast<double>(mp[i]) * static_cast<double>(mp[i]);
        const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(2 * n_embd)) + eps);
        std::vector<float> gate(2 * n_embd);
        for (size_t i = 0; i < n_embd; ++i) {
            gate[i] = cp[i] * inv;
            gate[n_embd + i] = mp[i] * inv;
        }
        std::vector<float> g(rank, 0.0f);
        for (size_t r = 0; r < rank; ++r) {
            float acc = 0.0f;
            for (size_t i = 0; i < 2 * n_embd; ++i)
                acc += ctrl_down[i + r * (2 * n_embd)] * gate[i];
            g[static_cast<size_t>(r)] = acc;
        }
        std::vector<float> gain(n_embd, 0.0f), forget(n_embd, 0.0f);
        for (size_t o = 0; o < n_embd; ++o) {
            float ga = 0.0f, fe = 0.0f;
            for (size_t r = 0; r < rank; ++r) {
                ga += ctrl_gain[r + o * rank] * g[static_cast<size_t>(r)];
                fe += ctrl_forget[r + o * rank] * g[static_cast<size_t>(r)];
            }
            gain[static_cast<size_t>(o)] = std::tanh(ga);
            forget[static_cast<size_t>(o)] = std::tanh(fe);
        }
        for (size_t i = 0; i < n_embd; ++i)
            cur[t * n_embd + i] = (1.0f - forget[static_cast<size_t>(i)]) * cp[i] +
                                  gain[static_cast<size_t>(i)] * mp[i];
    }
}

// Causal short conv (base taps + optional dynamic taps). state layout:
// [n_sconv * ntail] floats, channel offset `off_ch`. Pushes cur into state.
inline void convolve(const float* cur, const float* cw, const float* dyn,
                     size_t n_ch, size_t off_ch, std::vector<float>& conv_state,
                     size_t n_conv, size_t ntail, size_t head, float* out) {
    const size_t nc = n_conv;
    const float scale = 1.0f / std::sqrt(static_cast<float>((dyn ? 2 : 1) * nc + 1));
    for (size_t c = 0; c < n_ch; ++c) {
        float acc = cw[static_cast<size_t>(nc - 1) + static_cast<size_t>(c) * nc] * cur[c];
        for (size_t j = 0; j < ntail; ++j)
            acc += cw[static_cast<size_t>(j) + static_cast<size_t>(c) * nc] *
                   conv_state[static_cast<size_t>((off_ch + c) * ntail + j)];
        if (dyn) {
            const size_t h = c / head;
            acc += dyn[static_cast<size_t>(h) * nc] * cur[c];
            for (size_t lag = 1; lag < nc; ++lag)
                acc += dyn[static_cast<size_t>(lag + h * nc)] *
                       conv_state[static_cast<size_t>((off_ch + c) * ntail + (ntail - lag))];
        }
        out[c] = (cur[c] + acc) * scale;
    }
    for (size_t c = 0; c < n_ch; ++c) {
        float* st = conv_state.data() + static_cast<size_t>((off_ch + c) * ntail);
        for (size_t k = 0; k + 1 < ntail; ++k) st[k] = st[k + 1];
        st[ntail - 1] = cur[c];
    }
}

// situ(gate, up) = [β·tanh(gate/β)·σ(gate)] · [lb·tanh(up/lb)]
inline float situ(float g, float u, float beta, float lb) {
    const float a = beta * std::tanh(g / beta) * sigmoid_f(g);
    const float b = (lb > 0.0f) ? lb * std::tanh(u / lb) : u;
    return a * b;
}

// W layout [N, K] (rows = outputs, innermost = K). y = x @ W^T.
inline void gemm(const float* W, const float* x, float* y, size_t M, size_t K, size_t N) {
    for (size_t m = 0; m < M; ++m)
        for (size_t o = 0; o < N; ++o) {
            float acc = 0.0f;
            for (size_t k = 0; k < K; ++k)
                acc += W[static_cast<size_t>(o) * K + k] * x[m * K + k];
            y[m * N + o] = acc;
        }
}

struct LayerWeights {
    const float* q = nullptr; const float* k = nullptr; const float* v = nullptr;
    const float* rel = nullptr; const float* sink_proj = nullptr; const float* gate = nullptr;
    const float* q_clip = nullptr; const float* rel_clip = nullptr; const float* rel_bias = nullptr;
    const float* k_conv = nullptr; const float* v_conv = nullptr; const float* post_conv = nullptr;
    const float* q_inp_norm = nullptr; const float* norm_swa = nullptr;
    const float* k_inp_norm = nullptr; const float* v_inp_norm = nullptr;
    const float* k_conv_proj = nullptr; const float* v_conv_proj = nullptr;
    const float* res_q = nullptr; const float* o_proj = nullptr;
    const float* ffn_norm = nullptr; const float* res_query = nullptr;
    const float* gate_inp = nullptr; const float* exp_probs_b = nullptr;
    const float* gu_exps = nullptr; const float* down_exps = nullptr;
    const float* post_conv_ffn = nullptr;
    const float* msg_query = nullptr;
    const float* q_ctrl_down = nullptr; const float* q_ctrl_gain = nullptr; const float* q_ctrl_forget = nullptr;
    const float* k_ctrl_down = nullptr; const float* k_ctrl_gain = nullptr; const float* k_ctrl_forget = nullptr;
    const float* v_ctrl_down = nullptr; const float* v_ctrl_gain = nullptr; const float* v_ctrl_forget = nullptr;
    const float* ffn_ctrl_down = nullptr; const float* ffn_ctrl_gain = nullptr; const float* ffn_ctrl_forget = nullptr;
};

static LayerWeights load_layer_weights(const llama_model& m, const std::string& p, bool full) {
    LayerWeights w;
    auto get = [&](const std::string& name) -> const float* {
        const auto* t = m.get_weight_data(p + name);
        return t ? t->data() : nullptr;
    };
    w.q = get("attn_q"); w.k = get("attn_k"); w.v = get("attn_v");
    w.rel = get("attn_rel"); w.sink_proj = get("attn_sink_proj");
    w.gate = get("attn_gate"); w.q_clip = get("attn_q_clip");
    w.rel_clip = get("attn_rel_clip"); w.rel_bias = get("attn_rel_bias");
    w.k_conv = get("attn_k_conv"); w.v_conv = get("attn_v_conv"); w.post_conv = get("attn_post_conv");
    w.q_inp_norm = full ? get("attn_q_inp_norm") : nullptr;
    w.norm_swa = full ? nullptr : get("attn_norm");
    w.k_inp_norm = full ? get("attn_k_inp_norm") : nullptr;
    w.v_inp_norm = full ? get("attn_v_inp_norm") : nullptr;
    w.k_conv_proj = full ? get("attn_k_conv_proj") : nullptr;
    w.v_conv_proj = full ? get("attn_v_conv_proj") : nullptr;
    w.res_q = get("attn_res_query");
    w.o_proj = get("attn_output");
    w.ffn_norm = get("ffn_norm"); w.res_query = get("ffn_res_query");
    w.gate_inp = get("ffn_gate_inp"); w.exp_probs_b = get("ffn_exp_probs_b");
    w.gu_exps = get("ffn_gate_up_exps"); w.down_exps = get("ffn_down_exps");
    w.post_conv_ffn = get("ffn_post_conv");
    w.msg_query = get("loop_msg_query");
    if (w.msg_query) {
        w.q_ctrl_down = get("loop_q_ctrl_down"); w.q_ctrl_gain = get("loop_q_ctrl_gain"); w.q_ctrl_forget = get("loop_q_ctrl_forget");
        w.k_ctrl_down = get("loop_k_ctrl_down"); w.k_ctrl_gain = get("loop_k_ctrl_gain"); w.k_ctrl_forget = get("loop_k_ctrl_forget");
        w.v_ctrl_down = get("loop_v_ctrl_down"); w.v_ctrl_gain = get("loop_v_ctrl_gain"); w.v_ctrl_forget = get("loop_v_ctrl_forget");
        w.ffn_ctrl_down = get("loop_ffn_ctrl_down"); w.ffn_ctrl_gain = get("loop_ffn_ctrl_gain"); w.ffn_ctrl_forget = get("loop_ffn_ctrl_forget");
    }
    return w;
}

// situ-MoE (stage norm applied by the caller — `normed` is the normed input).
inline void situ_moe(const LayerWeights& w, size_t n_tokens, size_t n_embd,
                     size_t n_ff, size_t n_experts, size_t top_k,
                     float expert_weights_scale, float beta, float lb,
                     const std::vector<float>& normed, std::vector<float>& out) {
    std::vector<float> logits(n_tokens * n_experts, 0.0f);
    for (size_t t = 0; t < n_tokens; ++t)
        for (size_t e = 0; e < n_experts; ++e) {
            float acc = 0.0f;
            for (size_t i = 0; i < n_embd; ++i)
                acc += w.gate_inp[static_cast<size_t>(i) + static_cast<size_t>(e) * n_embd] * normed[t * n_embd + i];
            logits[t * n_experts + e] = acc;
        }
    std::vector<std::vector<std::pair<size_t, float>>> per_exp(n_experts);
    for (size_t t = 0; t < n_tokens; ++t) {
        std::vector<std::pair<float, size_t>> scores(n_experts);
        std::vector<float> sig(n_experts);
        for (size_t e = 0; e < n_experts; ++e) {
            const float s = sigmoid_f(logits[t * n_experts + e]);
            sig[static_cast<size_t>(e)] = s;
            scores[static_cast<size_t>(e)] = {s + (w.exp_probs_b ? w.exp_probs_b[static_cast<size_t>(e)] : 0.0f), e};
        }
        std::sort(scores.begin(), scores.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });
        float sum = 0.0f;
        for (size_t i = 0; i < top_k; ++i)
            sum += static_cast<double>(sig[static_cast<size_t>(scores[static_cast<size_t>(i)].second)]);
        for (size_t i = 0; i < top_k; ++i) {
            const size_t e = scores[static_cast<size_t>(i)].second;
            const float wgt = sig[static_cast<size_t>(e)] / (sum + 1e-20f) * expert_weights_scale;
            per_exp[static_cast<size_t>(e)].push_back({t, wgt});
        }
    }
    out.assign(n_tokens * n_embd, 0.0f);
    for (size_t e = 0; e < n_experts; ++e) {
        for (const auto& kv : per_exp[static_cast<size_t>(e)]) {
            const size_t t = kv.first;
            const float expert_w_scale = kv.second;
            std::vector<float> h(n_ff, 0.0f);
            for (size_t j = 0; j < n_ff; ++j) {
                float ga = 0.0f, ua = 0.0f;
                for (size_t i = 0; i < n_embd; ++i) {
                    ga += w.gu_exps[static_cast<size_t>(i) + static_cast<size_t>(j) * n_embd +
                                     static_cast<size_t>(e) * 2 * n_ff * n_embd] * normed[t * n_embd + i];
                    ua += w.gu_exps[static_cast<size_t>(i) + static_cast<size_t>(n_ff + j) * n_embd +
                                     static_cast<size_t>(e) * 2 * n_ff * n_embd] * normed[t * n_embd + i];
                }
                h[static_cast<size_t>(j)] = situ(ga, ua, beta, lb);
            }
            for (size_t o = 0; o < n_embd; ++o) {
                float acc = 0.0f;
                for (size_t j = 0; j < n_ff; ++j)
                    acc += w.down_exps[static_cast<size_t>(j) + static_cast<size_t>(o) * n_ff +
                                      static_cast<size_t>(e) * n_embd * n_ff] * h[static_cast<size_t>(j)];
                out[t * n_embd + o] += expert_w_scale * acc;
            }
        }
    }
}

// Full-stack reference forward. Returns [n_tokens * n_vocab] flat logits.
static std::vector<float> inkling_reference(const llama_model& m,
                                            const std::vector<uint32_t>& toks) {
    const llama_model_meta& meta = m.meta();
    const size_t T = static_cast<size_t>(toks.size());
    const size_t n_embd = static_cast<size_t>(meta.n_embd);
    const size_t n_vocab = static_cast<size_t>(meta.n_vocab);
    const size_t n_phys = static_cast<size_t>(meta.n_layer);
    const size_t n_head = static_cast<size_t>(meta.n_head), n_kv = static_cast<size_t>(meta.n_head_kv);
    const size_t head = kHD;  // head_dim = n_embd / n_head
    const size_t n_embd_k_gqa = n_kv * head;
    const size_t n_conv = static_cast<size_t>(meta.attn_conv_k);
    const size_t ntail = n_conv - 1;
    const size_t n_rel = static_cast<size_t>(meta.relative_length);
    const size_t n_swa = static_cast<size_t>(meta.sliding_window);
    const size_t n_passes = static_cast<size_t>(meta.loop_count);
    const size_t loop_start = static_cast<size_t>(meta.loop_start), loop_end = static_cast<size_t>(meta.loop_end);
    const size_t loop_rank = static_cast<size_t>(meta.loop_gate_rank);
    const size_t blk = static_cast<size_t>(meta.attn_res_block_size);
    const size_t n_sconv = 2 * n_embd_k_gqa + 2 * n_embd;
    const float eps = 1e-6f;
    const float inv_sqrt_head = 1.0f / std::sqrt(static_cast<float>(head));

    const auto* emb = m.get_weight_data("token_embd");
    const auto* emb_norm = m.get_weight_data("token_embd_norm");
    const auto* out_w = m.get_weight_data("output");
    const auto* out_norm = m.get_weight_data("output_norm");
    const auto* out_res_q = m.get_weight_data("output_res_query");
    if (!emb || !emb_norm || !out_w || !out_norm || !out_res_q)
        throw std::runtime_error("reference: missing top-level");

    // Embed + token_embd_norm (RMS).
    std::vector<float> cur(T * n_embd);
    for (size_t t = 0; t < T; ++t) {
        float* row = cur.data() + t * n_embd;
        for (size_t i = 0; i < n_embd; ++i)
            row[i] = (*emb)[static_cast<size_t>(toks[t]) * n_embd + i];
        rms_row(row, emb_norm->data(), row, n_embd, eps);
    }

    // Per-slot persistent state (reset at position 0).
    const size_t n_slot = n_phys + (n_passes - 1) * (loop_end - loop_start);
    std::vector<std::vector<float>> conv_state(n_slot, std::vector<float>(n_sconv * ntail, 0.0f));
    std::vector<std::vector<float>> kv_k(n_slot), kv_v(n_slot);
    std::vector<size_t> nkv(n_slot, 0);

    std::vector<std::vector<float>> blocks;
    std::vector<std::vector<float>> prelude_blocks;
    std::vector<float> prelude;

    auto is_full = [&](size_t ip) { return is_full_layer(static_cast<int32_t>(ip)); };

    // Single-layer forward for one (slot, ip). Appends KV/conv evolution in
    // place; returns the layer output in `out`.
    auto run_layer = [&](size_t slot, size_t ip, size_t start_pos,
                         std::vector<float> cur_in,
                         const float* message_p, std::vector<float>& out,
                         std::vector<std::vector<float>>& blocks_out) {
        const bool full = is_full(ip);
        const std::string p = "blk." + std::to_string(ip) + ".";
        const auto w = load_layer_weights(m, p, full);
        const size_t n_extent = static_cast<size_t>(meta.relative_extent);
        const size_t nkv_slot = nkv[static_cast<size_t>(slot)];
        (void)nkv_slot;
        // Blocks are pushed at the block-residual step (after attention),
        // exactly like the reference/executor — never before the attention mix.
        const bool new_block = (ip % blk) == 0;

        // Phase A: attention inputs
        const size_t n_attn_q = full ? 3 : 1;
        std::vector<float> mixed(n_attn_q * T * n_embd, 0.0f);
        const float* mixed_p = nullptr;
        if (w.res_q) {
            depth_mix(blocks_out, cur_in, w.res_q, n_attn_q, T, n_embd, mixed);
            mixed_p = mixed.data();
        }
        std::vector<float> i0(T * n_embd, 0.0f), i1(T * n_embd, 0.0f), i2(T * n_embd, 0.0f);
        for (size_t j = 0; j < 3; ++j) {
            const float* src = mixed_p ? mixed_p + (full ? j : 0) * T * n_embd : cur_in.data();
            float* dst = (j == 0) ? i0.data() : (j == 1) ? i1.data() : i2.data();
            std::memcpy(dst, src, static_cast<size_t>(T * n_embd) * sizeof(float));
        }
        // Loop control (passes 2+; message built by the caller)
        if (message_p) {
            control_message(i0, message_p, w.q_ctrl_down, w.q_ctrl_gain, w.q_ctrl_forget, T, n_embd, loop_rank);
            control_message(i1, message_p + T * n_embd, w.k_ctrl_down, w.k_ctrl_gain, w.k_ctrl_forget, T, n_embd, loop_rank);
            control_message(i2, message_p + 2 * T * n_embd, w.v_ctrl_down, w.v_ctrl_gain, w.v_ctrl_forget, T, n_embd, loop_rank);
        }
        // RMS norm
        const float* norm_q = full ? w.q_inp_norm : w.norm_swa;
        const float* norm_k = full ? w.k_inp_norm : w.norm_swa;
        const float* norm_v = full ? w.v_inp_norm : w.norm_swa;
        for (size_t t = 0; t < T; ++t) {
            rms_row(i0.data() + t * n_embd, norm_q, i0.data() + t * n_embd, n_embd, eps);
            rms_row(i1.data() + t * n_embd, norm_k, i1.data() + t * n_embd, n_embd, eps);
            rms_row(i2.data() + t * n_embd, norm_v, i2.data() + t * n_embd, n_embd, eps);
        }

        // Phase B: projections
        std::vector<float> qraw(T * n_head * head, 0.0f);
        std::vector<float> kraw(T * n_embd_k_gqa, 0.0f);
        std::vector<float> vraw(T * n_embd_k_gqa, 0.0f);
        std::vector<float> rraw(T * n_rel * n_head, 0.0f);
        std::vector<float> sinkst(T * n_head, 0.0f);
        std::vector<float> gatet(T * n_head * head, 0.0f);
        std::vector<float> dynk(T * n_conv * n_kv, 0.0f), dynv(T * n_conv * n_kv, 0.0f);
        gemm(w.q, i0.data(), qraw.data(), T, n_embd, n_head * head);
        gemm(w.k, i1.data(), kraw.data(), T, n_embd, n_embd_k_gqa);
        gemm(w.v, i2.data(), vraw.data(), T, n_embd, n_embd_k_gqa);
        gemm(w.rel, i0.data(), rraw.data(), T, n_embd, n_rel * n_head);
        gemm(w.sink_proj, i0.data(), sinkst.data(), T, n_embd, n_head);
        gemm(w.gate, i0.data(), gatet.data(), T, n_embd, n_head * head);
        if (full) {
            gemm(w.k_conv_proj, i1.data(), dynk.data(), T, n_embd, n_conv * n_kv);
            gemm(w.v_conv_proj, i2.data(), dynv.data(), T, n_embd, n_conv * n_kv);
        }
        for (size_t i = 0; i < gatet.size(); ++i) gatet[i] = sigmoid_f(gatet[i]);

        // Phase C: clip Q/R (+ tau for full), bias table
        std::vector<float> Q(T * n_head * head, 0.0f);
        std::vector<float> R(T * n_rel * n_head, 0.0f);
        for (size_t t = 0; t < T; ++t) {
            const size_t P = start_pos + t;
            const float tau = full
                ? 1.0f + meta.log_scale_alpha * std::log(std::max(1.0f, static_cast<float>(P + 1) / static_cast<float>(meta.log_scale_floor)))
                : 1.0f;
            for (size_t h = 0; h < n_head; ++h) {
                clip_vec(qraw.data() + (t * n_head + h) * head,
                         w.q_clip ? w.q_clip + h * head : nullptr,
                         Q.data() + (t * n_head + h) * head, head, meta.qk_clip);
                clip_vec(rraw.data() + (t * n_head + h) * n_rel,
                         w.rel_clip ? w.rel_clip + h * n_rel : nullptr,
                         R.data() + (t * n_head + h) * n_rel, n_rel, meta.relative_clip);
                if (full) {
                    float* q = Q.data() + (t * n_head + h) * head;
                    float* r = R.data() + (t * n_head + h) * n_rel;
                    for (size_t d = 0; d < head; ++d) q[d] *= tau;
                    for (size_t d = 0; d < n_rel; ++d) r[d] *= tau;
                }
            }
        }
        std::vector<float> BT(T * n_head * (n_extent + 1), 0.0f);
        for (size_t t = 0; t < T; ++t) {
            for (size_t h = 0; h < n_head; ++h) {
                float* bt = BT.data() + (t * n_head + h) * (n_extent + 1);
                const float* r = R.data() + (t * n_head + h) * n_rel;
                const float s = sinkst[t * n_head + h];
                for (size_t idx = 0; idx < n_extent; ++idx) {
                    float acc = 0.0f;
                    for (size_t i = 0; i < n_rel; ++i)
                        acc += w.rel_bias[static_cast<size_t>(i) + static_cast<size_t>(idx) * n_rel] * r[i];
                    bt[static_cast<size_t>(idx)] = acc - s;
                }
                bt[static_cast<size_t>(n_extent)] = -s;
            }
        }

        // Phase D: per-token scan
        std::vector<float> Out(T * n_head * head, 0.0f);
        std::vector<float> kv_k_new(n_embd_k_gqa, 0.0f), kv_v_new(n_embd_k_gqa, 0.0f);
        for (size_t t = 0; t < T; ++t) {
            const size_t P = start_pos + t;
            const float* dynk_p = full ? (dynk.data() + t * n_conv * n_kv) : nullptr;
            convolve(kraw.data() + t * n_embd_k_gqa, w.k_conv, dynk_p,
                     n_embd_k_gqa, 0, conv_state[static_cast<size_t>(slot)], n_conv, ntail, head,
                     kv_k_new.data());
            size_t hkv = n_kv;
            std::vector<float> kclip(n_embd_k_gqa, 0.0f);
            for (size_t kv = 0; kv < hkv; ++kv)
                clip_vec(kv_k_new.data() + kv * head, nullptr, kclip.data() + kv * head, head, meta.qk_clip);
            std::memcpy(kv_k_new.data(), kclip.data(), kv_k_new.size() * sizeof(float));
            kv_k[static_cast<size_t>(slot)].insert(kv_k[static_cast<size_t>(slot)].end(),
                                                   kv_k_new.begin(), kv_k_new.end());
            const float* dynv_p = full ? (dynv.data() + t * n_conv * n_kv) : nullptr;
            convolve(vraw.data() + t * n_embd_k_gqa, w.v_conv, dynv_p,
                     n_embd_k_gqa, n_embd_k_gqa, conv_state[static_cast<size_t>(slot)], n_conv, ntail, head,
                     kv_v_new.data());
            std::vector<float> vr(n_embd_k_gqa, 0.0f);
            for (size_t kv = 0; kv < hkv; ++kv) {
                float* vb = kv_v_new.data() + kv * head;
                double ss = 0.0;
                for (size_t d = 0; d < head; ++d) ss += static_cast<double>(vb[d]) * static_cast<double>(vb[d]);
                const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(head)) + eps);
                for (size_t d = 0; d < head; ++d) vr[kv * head + d] = vb[d] * inv;
            }
            kv_v[static_cast<size_t>(slot)].insert(kv_v[static_cast<size_t>(slot)].end(),
                                                   vr.begin(), vr.end());
            for (size_t h = 0; h < n_head; ++h) {
                const size_t h_kv = h * n_kv / n_head;
                const float* q = Q.data() + (t * n_head + h) * head;
                const float* bt = BT.data() + (t * n_head + h) * (n_extent + 1);
                const size_t lo = full ? 0 : (P >= (n_swa - 1) ? P - (n_swa - 1) : 0);
                const size_t n_keys = P - lo + 1;
                std::vector<float> logits(n_keys);
                float maxv = 0.0f;
                for (size_t Qrow = lo, j = 0; Qrow <= P; ++Qrow, ++j) {
                    const size_t idx = std::min(P - Qrow, n_extent);
                    const float* kk = kv_k[static_cast<size_t>(slot)].data() +
                                       static_cast<size_t>(Qrow) * n_embd_k_gqa + h_kv * head;
                    float dot = 0.0f;
                    for (size_t d = 0; d < head; ++d) dot += q[d] * kk[d];
                    const float lt = dot * inv_sqrt_head + bt[static_cast<size_t>(idx)];
                    logits[static_cast<size_t>(j)] = lt;
                    if (lt > maxv) maxv = lt;
                }
                double denom = std::exp(-static_cast<double>(maxv));
                std::vector<float> numv(head, 0.0f);
                for (size_t Qrow = lo, j = 0; Qrow <= P; ++Qrow, ++j) {
                    const float el = std::exp(logits[static_cast<size_t>(j)] - maxv);
                    denom += static_cast<double>(el);
                    const float* v = kv_v[static_cast<size_t>(slot)].data() +
                                     static_cast<size_t>(Qrow) * n_embd_k_gqa + h_kv * head;
                    for (size_t d = 0; d < head; ++d) numv[static_cast<size_t>(d)] += el * v[d];
                }
                float* orow = Out.data() + (t * n_head + h) * head;
                const float scale = 1.0f / static_cast<float>(denom);
                for (size_t d = 0; d < head; ++d) orow[d] = numv[static_cast<size_t>(d)] * scale;
            }
            const float* g = gatet.data() + t * n_head * head;
            float* o = Out.data() + t * n_head * head;
            for (size_t i = 0; i < n_head * head; ++i) o[i] *= g[i];
        }

        // Phase E: O proj + post conv + block residual
        if (new_block) blocks_out.push_back(cur_in);
        std::vector<float> aoraw(T * n_embd, 0.0f);
        gemm(w.o_proj, Out.data(), aoraw.data(), T, n_head * head, n_embd);
        std::vector<float> cur_after(T * n_embd, 0.0f);
        for (size_t t = 0; t < T; ++t) {
            std::vector<float> aobuf(n_embd, 0.0f);
            convolve(aoraw.data() + t * n_embd, w.post_conv, nullptr,
                     n_embd, 2 * n_embd_k_gqa, conv_state[static_cast<size_t>(slot)], n_conv, ntail, head,
                     aobuf.data());
            if (new_block) {
                std::memcpy(cur_after.data() + t * n_embd, aobuf.data(), n_embd * sizeof(float));
            } else {
                for (size_t i = 0; i < n_embd; ++i)
                    cur_after[t * n_embd + i] = cur_in[t * n_embd + i] + aobuf[i];
            }
        }

        // Phase F: MoE FFN
        std::vector<float> ffn_mixed(T * n_embd, 0.0f);
        depth_mix(blocks_out, cur_after, w.res_query, 1, T, n_embd, ffn_mixed);
        if (message_p) {
            control_message(ffn_mixed, message_p + 3 * T * n_embd,
                            w.ffn_ctrl_down, w.ffn_ctrl_gain, w.ffn_ctrl_forget, T, n_embd, loop_rank);
        }
        std::vector<float> normed(T * n_embd, 0.0f);
        for (size_t t = 0; t < T; ++t)
            rms_row(ffn_mixed.data() + t * n_embd, w.ffn_norm, normed.data() + t * n_embd, n_embd, eps);
        std::vector<float> moe_out(T * n_embd, 0.0f);
        situ_moe(w, T, n_embd, static_cast<size_t>(meta.n_ff), static_cast<size_t>(kNE),
                 static_cast<size_t>(meta.expert_used_count),
                 meta.expert_weights_scale, meta.situ_beta, meta.situ_linear_beta,
                 normed, moe_out);
        std::vector<float> cur_out(T * n_embd, 0.0f);
        for (size_t t = 0; t < T; ++t) {
            std::vector<float> fobuf(n_embd, 0.0f);
            convolve(moe_out.data() + t * n_embd, w.post_conv_ffn, nullptr,
                     n_embd, 2 * n_embd_k_gqa + n_embd, conv_state[static_cast<size_t>(slot)],
                     n_conv, ntail, head, fobuf.data());
            for (size_t i = 0; i < n_embd; ++i)
                cur_out[t * n_embd + i] = cur_after[t * n_embd + i] + fobuf[i];
        }
        out = cur_out;
    };

    // prelude
    for (size_t il = 0; il < loop_start; ++il) {
        std::vector<float> out(T * n_embd, 0.0f);
        run_layer(il, il, 0, cur, nullptr, out, blocks);
        cur = out;
    }
    prelude = cur;
    prelude_blocks = blocks;

    for (size_t pass = 0; pass < n_passes; ++pass) {
        std::vector<std::vector<float>> bank;
        std::vector<float> bank_out;
        if (pass > 0) {
            bank.assign(blocks.begin() + static_cast<std::ptrdiff_t>(prelude_blocks.size() + 1), blocks.end());
            bank_out = cur;
            cur = prelude;
            blocks = prelude_blocks;
        }
        for (size_t ip = loop_start; ip < loop_end; ++ip) {
            const size_t slot = (pass == 0) ? ip
                                             : n_phys + (pass - 1) * (loop_end - loop_start) + (ip - loop_start);
            const size_t start_pos = (pass == 0) ? 0 : 0;  // fresh per-pass forward (min_pos==0 each pass)
            std::vector<float> msg;
            const float* message_p = nullptr;
            if (pass > 0) {
                const std::string p = "blk." + std::to_string(ip) + ".";
                const auto* msg_q_w = m.get_weight_data(p + "loop_msg_query");
                const float* msg_q = msg_q_w->data();
                depth_mix(bank, bank_out, msg_q, 4, T, n_embd, msg);
                message_p = msg.data();
            }
            nkv[static_cast<size_t>(slot)] = 0;  // fresh forward (min_pos==0)
            std::vector<float> out(T * n_embd, 0.0f);
            run_layer(slot, ip, start_pos, cur, message_p, out, blocks);
            cur = out;
        }
    }


    // postlude
    for (size_t il = loop_end; il < n_phys; ++il) {
        std::vector<float> out(T * n_embd, 0.0f);
        run_layer(il, il, 0, cur, nullptr, out, blocks);
        cur = out;
    }

    // output stage
    std::vector<float> omixed(T * n_embd, 0.0f);
    depth_mix(blocks, cur, out_res_q->data(), 1, T, n_embd, omixed);
    std::vector<float> onormed(T * n_embd, 0.0f);
    for (size_t t = 0; t < T; ++t)
        rms_row(omixed.data() + t * n_embd, out_norm->data(), onormed.data() + t * n_embd, n_embd, eps);
    std::vector<float> logits(T * n_vocab, 0.0f);
    gemm(out_w->data(), onormed.data(), logits.data(), T, n_embd, n_vocab);
    const float cap = 30.0f;
    for (size_t i = 0; i < logits.size(); ++i) logits[i] = cap * std::tanh(logits[i] / cap);
    return logits;
}

}  // namespace

// Full-stack CPU test: tekom executor vs the independent in-test reference.
TEST(inkling_matches_reference) {
    auto model = make_inkling_model();
    const std::vector<uint32_t> toks = {1, 2, 3, 4};

    CpuBackend cpu;
    std::vector<float> got;
    {
        ModelGraph graph = build_model_graph(*model);
        if (graph.layers.empty()) throw std::runtime_error("empty graph");
        auto kv = std::make_unique<llama_kv_cache_view>(
            static_cast<int32_t>(graph.layers.size()) * graph.loop_factor,
            graph.layers[0].attn.n_head_kv, graph.layers[0].attn.head_dim, 64, 16, 1);
        TransformerExecutor executor(graph, 64, kv->block_size(), &cpu,
                                     std::shared_ptr<IMemoryAllocator>(cpu.allocator(),
                                                                        [](IMemoryAllocator*) {}));
        executor.load_weights(*model);
        executor.attach_kv_cache(kv.get());

        llama_batch b = llama_batch::init(static_cast<int32_t>(toks.size()), 1);
        for (size_t i = 0; i < toks.size(); ++i)
            b.add_token(toks[i], static_cast<int32_t>(i), 0, true);
        Tensor logits = executor.prefill(b);
        got.assign(static_cast<const float*>(logits.data_ptr()),
                   static_cast<const float*>(logits.data_ptr()) + logits.shape().size());
    }

    std::vector<float> want = inkling_reference(*model, toks);
    CHECK(got.size() == want.size());
    if (got.size() == want.size()) {
        double max_err = 0.0;
        for (size_t i = 0; i < got.size(); ++i)
            max_err = std::max(max_err, std::abs(static_cast<double>(got[i]) - static_cast<double>(want[i])));
        std::cout << "  inkling CPU max err vs reference: " << max_err << std::endl;
        CHECK(max_err < 1e-3);
    }
}

// Flagged-row compaction (ADR 0017 follow-up): prefill projects only the
// batch's FLAGGED rows through the LM head (the ADR-0011 contract). A batch
// flagging just the last token must return exactly one row, equal to the
// all-rows reference's final row. (Pre-fix: every row was projected.)
TEST(inkling_prefill_compacts_to_flagged_rows) {
    auto model = make_inkling_model();
    const std::vector<uint32_t> toks = {1, 2, 3, 4};

    CpuBackend cpu;
    std::vector<float> got;
    int64_t rows = -1;
    {
        ModelGraph graph = build_model_graph(*model);
        auto kv = std::make_unique<llama_kv_cache_view>(
            static_cast<int32_t>(graph.layers.size()) * graph.loop_factor,
            graph.layers[0].attn.n_head_kv, graph.layers[0].attn.head_dim, 64, 16, 1);
        TransformerExecutor executor(graph, 64, kv->block_size(), &cpu,
                                     std::shared_ptr<IMemoryAllocator>(cpu.allocator(),
                                                                       [](IMemoryAllocator*) {}));
        executor.load_weights(*model);
        executor.attach_kv_cache(kv.get());

        llama_batch b = llama_batch::init(static_cast<int32_t>(toks.size()), 1);
        for (size_t i = 0; i < toks.size(); ++i)
            b.add_token(toks[i], static_cast<int32_t>(i), 0, i + 1 == toks.size());
        Tensor logits = executor.prefill(b);
        rows = static_cast<int64_t>(logits.shape().dims[0]);
        got.assign(static_cast<const float*>(logits.data_ptr()),
                   static_cast<const float*>(logits.data_ptr()) + logits.shape().size());
    }

    std::vector<float> want = inkling_reference(*model, toks);  // [T * n_vocab]
    CHECK(rows == 1);
    const int64_t n_vocab =
        static_cast<int64_t>(want.size()) / static_cast<int64_t>(toks.size());
    CHECK(static_cast<int64_t>(got.size()) == n_vocab);
    if (static_cast<int64_t>(got.size()) == n_vocab) {
        double max_err = 0.0;
        for (int64_t i = 0; i < n_vocab; ++i) {
            max_err = std::max(max_err, std::abs(static_cast<double>(got[i]) -
                                                 static_cast<double>(
                                                     want[(toks.size() - 1) * n_vocab + i])));
        }
        std::cout << "  compacted-row max err vs reference last row: " << max_err << std::endl;
        CHECK(max_err < 1e-3);
    }
}


// Decode-path test: tekom executor vs the reference forward for a 5-token
// sequence — prefill 4 tokens, then decode the greedy argmax as the 5th token.
TEST(inkling_decode_matches_reference) {
    auto model = make_inkling_model();
    const std::vector<uint32_t> toks = {1, 2, 3, 4};

    CpuBackend cpu;
    Tensor p_logits;
    {
        ModelGraph graph = build_model_graph(*model);
        auto kv = std::make_unique<llama_kv_cache_view>(
            static_cast<int32_t>(graph.layers.size()) * graph.loop_factor,
            graph.layers[0].attn.n_head_kv, graph.layers[0].attn.head_dim, 64, 16, 1);
        TransformerExecutor executor(graph, 64, kv->block_size(), &cpu,
                                     std::shared_ptr<IMemoryAllocator>(cpu.allocator(),
                                                                        [](IMemoryAllocator*) {}));
        executor.load_weights(*model);
        executor.attach_kv_cache(kv.get());

        llama_batch b = llama_batch::init(static_cast<int32_t>(toks.size()), 1);
        for (size_t i = 0; i < toks.size(); ++i)
            b.add_token(toks[i], static_cast<int32_t>(i), 0, true);
        p_logits = executor.prefill(b);
        const int64_t nv = p_logits.shape().size() / static_cast<int64_t>(toks.size());
        const float* last = static_cast<const float*>(p_logits.data_ptr()) + (4 - 1) * nv;
        uint32_t next = 0;
        float best = -1e30f;
        for (int64_t i = 0; i < nv; ++i)
            if (last[i] > best) { best = last[i]; next = static_cast<uint32_t>(i); }

        llama_batch d = llama_batch::init(1, 1);
        d.add_token(next, 4, 0, true);
        Tensor logits = executor.decode(d);
        std::vector<float> got(static_cast<const float*>(logits.data_ptr()),
                               static_cast<const float*>(logits.data_ptr()) + logits.shape().size());
        std::vector<uint32_t> toks5 = {1, 2, 3, 4, next};
        std::vector<float> want = inkling_reference(*model, toks5);
        const int64_t nv_r = want.size() / 5;
        const float* wlast = want.data() + 4 * nv_r;
        double max_err = 0.0;
        for (int64_t i = 0; i < nv; ++i)
            max_err = std::max(max_err, std::abs(static_cast<double>(got[i]) - static_cast<double>(wlast[i])));
        std::cout << "  inkling decode max err vs reference: " << max_err << std::endl;
        CHECK(max_err < 1e-3);
    }
}

TEST(inkling_builder_spec) {
    auto model = make_inkling_model();
    ModelGraph graph = build_model_graph(*model);

    // Arch-wide InklingSpec + embed norm + logit soft-cap.
    CHECK(graph.inkling.active);
    CHECK(graph.inkling.loop_start == kLoopStart &&
          graph.inkling.loop_end == kLoopEnd &&
          graph.inkling.n_passes == kLoopCount &&
          graph.inkling.gate_rank == kGateRank);
    CHECK(graph.inkling.attn_conv_k == kConv);
    CHECK(graph.inkling.attn_res_block_size == kBlock);
    CHECK(std::abs(graph.inkling.situ_beta - 4.0f) < 1e-6f);
    CHECK(graph.embed.embed_norm == NormKind::RMS);
    CHECK(std::abs(graph.head.logit_softcap - kSoftcap) < 1e-6f);

    // Per-layer attention + MoE specs, for every physical layer.
    for (int32_t i = 0; i < kNL; ++i) {
        const auto& a = graph.layers[static_cast<size_t>(i)].attn;
        const auto& f = graph.layers[static_cast<size_t>(i)].ffn;
        CHECK(a.kind == AttentionSpec::Kind::Inkling);
        CHECK(graph.layers[static_cast<size_t>(i)].rope.kind == RopeSpec::Kind::None);
        CHECK(a.n_head == kH && a.n_head_kv == kHkv && a.head_dim == kHD);
        CHECK(a.gate);
        CHECK(a.conv_k == kConv);
        CHECK(a.full_attn == is_full_layer(i));
        CHECK(a.window == (is_full_layer(i) ? 0 : kWin));
        // Situ-beta MoE: fused gate_up, raw-logits top-k, scaled routed sum.
        CHECK(f.kind == FFNSpec::Kind::MoE);
        CHECK(f.n_experts == kNE && f.top_k == kTK);
        CHECK(f.act == FFNSpec::Act::Situ);
        CHECK(f.gate_up_fused);
        CHECK(f.route_softmax);
        CHECK(f.n_ff == kF);
        CHECK(std::abs(f.expert_weights_scale - kScale) < 1e-6f);
    }
}

// Per-seq batches (ADR 0018): rows of different sequences keep independent
// per-(visit, seq) KV/conv state. A mixed decode batch's rows must match
// each sequence's solo run, and an out-of-range seq_id is rejected loudly
// before any state mutation. (Replaces the ADR 0016 multi-seq THROW test —
// the guard it pinned is gone; mixed batches are now correct, not rejected.)
TEST(inkling_multi_seq_batch_produces_per_seq_correct_tokens) {
    auto model = make_inkling_model();
    CpuBackend cpu;
    ModelGraph graph = build_model_graph(*model);
    const int32_t kv_layers =
        static_cast<int32_t>(graph.layers.size()) * graph.loop_factor;

    // Solo references: each timeline alone, fresh 1-slot executors.
    auto solo = [&](const std::vector<uint32_t>& pre,
                    const std::vector<std::pair<uint32_t, int32_t>>& decs) {
        auto kv = std::make_unique<llama_kv_cache_view>(
            kv_layers, graph.layers[0].attn.n_head_kv, graph.layers[0].attn.head_dim,
            64, 16, 1);
        TransformerExecutor ex(graph, 64, kv->block_size(), &cpu,
                               std::shared_ptr<IMemoryAllocator>(cpu.allocator(),
                                                                 [](IMemoryAllocator*) {}));
        ex.load_weights(*model);
        ex.attach_kv_cache(kv.get());
        llama_batch pb = llama_batch::init(static_cast<int32_t>(pre.size()), 1);
        for (size_t i = 0; i < pre.size(); ++i)
            pb.add_token(pre[i], static_cast<int32_t>(i), 0, true);
        ex.prefill(pb);
        std::vector<std::vector<float>> outs;
        for (const auto& [tok, pos] : decs) {
            llama_batch db = llama_batch::init(1, 1);
            db.add_token(tok, pos, 0, true);
            Tensor lg = ex.decode(db);
            const float* p = static_cast<const float*>(lg.data_ptr());
            outs.emplace_back(p, p + lg.shape().size());
        }
        return outs;
    };
    const std::vector<float> ref_a = solo({1, 2, 3, 4}, {{5, 4}})[0];
    const std::vector<std::vector<float>> refs_b = solo({5, 6, 7}, {{8, 3}, {9, 4}});

    // Dual executor (2 slots), interleaved timeline: B's pos-0 prefill on
    // slot 1 must NOT touch A's state.
    auto kv2 = std::make_unique<llama_kv_cache_view>(
        kv_layers, graph.layers[0].attn.n_head_kv, graph.layers[0].attn.head_dim,
        64, 16, 2);
    TransformerExecutor ex(graph, 64, kv2->block_size(), &cpu,
                           std::shared_ptr<IMemoryAllocator>(cpu.allocator(),
                                                             [](IMemoryAllocator*) {}));
    ex.load_weights(*model);
    ex.attach_kv_cache(kv2.get());

    llama_batch pre_a = llama_batch::init(4, 2);
    for (int32_t i = 0; i < 4; ++i)
        pre_a.add_token(static_cast<uint32_t>(i + 1), i, 0, true);
    ex.prefill(pre_a);
    llama_batch pre_b = llama_batch::init(3, 2);
    for (int32_t i = 0; i < 3; ++i)
        pre_b.add_token(static_cast<uint32_t>(i + 5), i, 1, true);
    ex.prefill(pre_b);

    // One mixed decode batch: A@4 (slot 0) + B@3 (slot 1).
    llama_batch mixed = llama_batch::init(2, 2);
    mixed.add_token(5, 4, 0, true);
    mixed.add_token(8, 3, 1, true);
    Tensor lg = ex.decode(mixed);
    const int64_t nv = lg.shape().dims[1];
    const float* p = static_cast<const float*>(lg.data_ptr());
    std::vector<float> row_a(p, p + nv);
    std::vector<float> row_b(p + nv, p + 2 * nv);
    CHECK(row_a.size() == ref_a.size() && row_b.size() == refs_b[0].size());
    double err_a = 0.0, err_b = 0.0;
    for (size_t i = 0; i < std::min(row_a.size(), ref_a.size()); ++i)
        err_a = std::max(err_a, std::abs(static_cast<double>(row_a[i]) -
                                         static_cast<double>(ref_a[i])));
    for (size_t i = 0; i < std::min(row_b.size(), refs_b[0].size()); ++i)
        err_b = std::max(err_b, std::abs(static_cast<double>(row_b[i]) -
                                         static_cast<double>(refs_b[0][i])));
    std::cout << "  mixed A@4 vs solo: " << err_a
              << ", B@3 vs solo: " << err_b << std::endl;
    // M==1 GEMV vs M>1 matmul accumulate differently — tight, not exact.
    CHECK(err_a < 1e-4);
    CHECK(err_b < 1e-4);

    // Out-of-range seq_id: rejected loudly, before any state mutation.
    llama_batch oob = llama_batch::init(1, 2);
    oob.add_token(9, 4, 2, true);
    bool threw = false;
    try {
        ex.decode(oob);
    } catch (const std::runtime_error& e) {
        threw = std::string(e.what()).find("out of range") != std::string::npos;
    }
    CHECK(threw);
    // State intact after the rejected batch: B continues correctly.
    llama_batch dec_b2 = llama_batch::init(1, 2);
    dec_b2.add_token(9, 4, 1, true);
    Tensor lg2 = ex.decode(dec_b2);
    const float* p2 = static_cast<const float*>(lg2.data_ptr());
    std::vector<float> row_b2(p2, p2 + lg2.shape().size());
    double err_b2 = 0.0;
    for (size_t i = 0; i < std::min(row_b2.size(), refs_b[1].size()); ++i)
        err_b2 = std::max(err_b2, std::abs(static_cast<double>(row_b2[i]) -
                                           static_cast<double>(refs_b[1][i])));
    std::cout << "  B@4 after rejected OOB batch vs solo: " << err_b2 << std::endl;
    CHECK(err_b2 < 1e-4);
}

// Scheduler-level concurrency (ADR 0018; supersedes the ADR 0016
// serialization gate): two inkling requests run CONCURRENTLY — the scheduler
// admits both, the batched decode interleaves them — and each completes
// token-for-token identical to its own solo run. (Replaces
// inkling_scheduler_serializes_concurrent_requests, which passed by having
// the clamp make B wait for A.)
TEST(inkling_concurrent_requests_match_serial_generation) {
    auto model = make_inkling_model();
    auto ctx = std::make_shared<llama_context>(model, 64, 2);

    llama_sampling_params gp;
    gp.temperature = 0.0f;
    gp.top_k = 1;
    gp.top_p = 1.0f;
    gp.min_p = 0.0f;

    const std::vector<uint32_t> prompt_a = {1, 2, 3, 4};
    const std::vector<uint32_t> prompt_b = {5, 6, 7};

    auto make_req = [&](const std::vector<uint32_t>& prompt,
                        std::shared_ptr<std::promise<std::vector<uint32_t>>> fut) {
        llama_request r;
        r.type = request_type::COMPLETE;
        r.prompt_tokens = prompt;
        r.sampling = gp;
        r.n_predict = 4;
        r.callback = [fut](const std::vector<uint32_t>& t) {
            try { fut->set_value(t); } catch (const std::future_error&) {}
        };
        r.error_callback = [fut](const std::string& e) {
            try { fut->set_exception(std::make_exception_ptr(std::runtime_error(e))); }
            catch (const std::future_error&) {}
        };
        return r;
    };
    auto run_to = [&](std::future<std::vector<uint32_t>>& f) {
        std::vector<uint32_t> out;
        if (f.wait_for(std::chrono::seconds(60)) == std::future_status::ready) {
            try { out = f.get(); } catch (const std::exception&) { out.clear(); }
        }
        return out;
    };

    // Solo references (fresh scheduler each; the per-seq pos-0 reset + slot
    // release make the shared ctx clean between runs — same pattern as the
    // continuous-batching serial references).
    std::vector<uint32_t> solo_a, solo_b;
    {
        auto fut = std::make_shared<std::promise<std::vector<uint32_t>>>();
        auto f = fut->get_future();
        llama_scheduler sched(ctx, 2);
        sched.start();
        CHECK(sched.submit(make_req(prompt_a, fut)));
        solo_a = run_to(f);
        sched.stop();
    }
    {
        auto fut = std::make_shared<std::promise<std::vector<uint32_t>>>();
        auto f = fut->get_future();
        llama_scheduler sched(ctx, 2);
        sched.start();
        CHECK(sched.submit(make_req(prompt_b, fut)));
        solo_b = run_to(f);
        sched.stop();
    }
    std::cout << "  solo_a: " << solo_a.size() << " tok, solo_b: " << solo_b.size() << " tok" << std::endl;

    // Concurrent phase: one scheduler, both submitted up front. Both are
    // admitted at once (2 slots) — the batched decode interleaves them.
    auto fut_a = std::make_shared<std::promise<std::vector<uint32_t>>>();
    auto fut_b = std::make_shared<std::promise<std::vector<uint32_t>>>();
    auto fa = fut_a->get_future();
    auto fb = fut_b->get_future();
    {
        llama_scheduler sched(ctx, 2);
        sched.start();
        CHECK(sched.submit(make_req(prompt_a, fut_a)));
        CHECK(sched.submit(make_req(prompt_b, fut_b)));
        const std::vector<uint32_t> out_a = run_to(fa);
        const std::vector<uint32_t> out_b = run_to(fb);
        sched.stop();
        std::cout << "  concurrent_a: " << out_a.size() << " tok, concurrent_b: " << out_b.size() << " tok" << std::endl;
        CHECK(out_a == solo_a);
        CHECK(out_b == solo_b);
    }
}

// Regression (ADR 0017): the scheduler's admission must sample from the LAST
// row of the prefill logits, not row 0. The generic executor path compacts
// prefill logits to flagged rows (one row), but inkling returns ALL rows (its
// output stage runs before compaction — the dflash2 capture needs every
// position), so reading row 0 samples the FIRST prompt position and corrupts
// the whole continuation. complete() always reads the last row. This test
// pins scheduler == complete on the same context + prompt.
TEST(inkling_scheduler_matches_complete_reference) {
    auto model = make_inkling_model();
    auto ctx = std::make_shared<llama_context>(model, 64, 1);

    llama_sampling_params gp;
    gp.temperature = 0.0f;
    gp.top_k = 1;
    gp.top_p = 1.0f;
    gp.min_p = 0.0f;

    const std::vector<uint32_t> prompt = {1, 2, 3, 4, 5, 6, 7, 8};

    // Reference: direct complete() (last-row sampling).
    const std::vector<uint32_t> ref = ctx->complete(prompt, 4, gp);
    CHECK(!ref.empty());

    // Scheduler path (what the server runs).
    auto fut = std::make_shared<std::promise<std::vector<uint32_t>>>();
    std::future<std::vector<uint32_t>> f = fut->get_future();
    llama_request r;
    r.type = request_type::COMPLETE;
    r.prompt_tokens = prompt;
    r.sampling = gp;
    r.n_predict = 4;
    r.callback = [fut](const std::vector<uint32_t>& t) {
        try { fut->set_value(t); } catch (const std::future_error&) {}
    };
    r.error_callback = [fut](const std::string& e) {
        try { fut->set_exception(std::make_exception_ptr(std::runtime_error(e))); }
        catch (const std::future_error&) {}
    };
    llama_scheduler sched(ctx, 1);
    sched.start();
    CHECK(sched.submit(r));
    std::vector<uint32_t> got;
    if (f.wait_for(std::chrono::seconds(60)) == std::future_status::ready) {
        try { got = f.get(); } catch (const std::exception&) { /* leave empty */ }
    }
    sched.stop();

    std::cout << "  complete ref: " << ref.size() << " tok, scheduler: " << got.size()
              << " tok" << std::endl;
    CHECK(got == ref);
}

TEST_MAIN();
