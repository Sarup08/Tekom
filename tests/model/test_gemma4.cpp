// Coverage:
//   gemma4 (arch "gemma4", Track 3): SWA/full hybrid attention + PLE
//   (per-layer embeddings) + shared-KV layers + proportional rope + V RMS-norm
//   + attn/ffn post-norms + layer-out scale + final logit softcap.
//   This file is the gate: the builder (build_model_graph) must turn the arch
//   + tensor presence + gemma4 metadata into the right graph, and the executor
//   must run it bit-comparably against the independent in-test reference.
//   Reference math = llama.cpp gemma4.cpp (attention/FFN/PLE blocks).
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
#include <vector>

#include "tekom/core/tensor.h"
#include "tekom/model/llama_context.h"
#include "tekom/model/llama_model.h"
#include "tekom/model/model_graph_builder.h"
#include "tekom/runtime/transformer_executor.h"
#include "tekom/backend/cpu/cpu_backend.h"
#include "tekom/backend/cpu/cpu_allocator.h"
#include "tekom/test/test_common.h"

using namespace tekom;

namespace {

// ── Synthetic gemma4 model (mirrors the E2B topology, small) ───────────────
// n_embd=16, n_head=2, n_head_kv=1, n_vocab=8, PLE dim 4, 5 layers.
// Owning KV layers 0..2 (layers 0,1 SWA head_dim=8; layer 2 full head_dim=16);
// shared-KV layers 3 (SWA, reuses slot 1) and 4 (full, reuses slot 2).
const int32_t kE = 16;       // n_embd
const int32_t kV = 8;        // n_vocab
const int32_t kNL = 5;       // n_layer
const int32_t kH = 2;        // n_head
const int32_t kHkv = 1;      // n_head_kv
const int32_t kWin = 8;      // sliding_window (SWA width)
const int32_t kPle = 4;      // embedding_length_per_layer_input (PLE width)
const int32_t kFullDim = 16; // rope.dimension_count (full layers)
const int32_t kSwaDim = 8;   // key_length_swa (SWA layers)
const int32_t kShared = 2;   // shared_kv_layers (layers 3,4 shared)
const int32_t kNkvFromStart = kNL - kShared;  // = 3
const float kSoftcap = 30.0f;
const float kEps = 1e-6f;
const float kBaseFull = 1.0e6f;
const float kBaseSwa = 1.0e4f;
const int32_t kPattern[kNL] = {1, 1, 0, 1, 0};  // SWA pattern (1 = SWA)
const int32_t kFF[kNL] = {8, 8, 8, 16, 16};     // per-layer FFN width

bool is_swa(int32_t i) { return kPattern[i] != 0; }

std::shared_ptr<llama_model> make_gemma4_model() {
    auto model = std::make_shared<llama_model>(llama_model_config{});
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    auto rnd = [&](size_t n) {
        std::vector<float> v(n);
        for (auto& x : v) x = dist(rng);
        return v;
    };

    const int32_t ple_width = kPle * kNL;
    model->set_weight_data("token_embd", {kE, kV}, rnd(static_cast<size_t>(kE) * kV));
    model->set_weight_data("output_norm", {kE}, rnd(static_cast<size_t>(kE)));
    // PLE: per_layer_token_embd [ple_dim*n_layer, n_vocab] + model_proj [n_embd, ple_width]
    model->set_weight_data("per_layer_token_embd", {ple_width, kV},
                           rnd(static_cast<size_t>(ple_width) * kV));
    model->set_weight_data("per_layer_model_proj", {kE, ple_width},
                           rnd(static_cast<size_t>(kE) * ple_width));
    model->set_weight_data("per_layer_proj_norm", {kPle}, rnd(static_cast<size_t>(kPle)));
    // Shared rope_freqs tensor (full layers): [full_dim/2] = [8]
    model->set_weight_data("rope_freqs", {kFullDim / 2}, rnd(static_cast<size_t>(kFullDim / 2)));

    for (int32_t i = 0; i < kNL; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        const bool swa = is_swa(i);
        const int32_t head_dim = swa ? kSwaDim : kFullDim;
        // Q/K/V projections (separate; gemma4 uses split Q/K/V in E2B).
        model->set_weight_data(p + "attn_q", {kE, kH * head_dim},
                               rnd(static_cast<size_t>(kE) * kH * head_dim));
        model->set_weight_data(p + "attn_k", {kE, kHkv * head_dim},
                               rnd(static_cast<size_t>(kE) * kHkv * head_dim));
        model->set_weight_data(p + "attn_v", {kE, kHkv * head_dim},
                               rnd(static_cast<size_t>(kE) * kHkv * head_dim));
        model->set_weight_data(p + "attn_norm", {kE}, rnd(static_cast<size_t>(kE)));
        model->set_weight_data(p + "attn_q_norm", {head_dim}, rnd(static_cast<size_t>(head_dim)));
        model->set_weight_data(p + "attn_k_norm", {head_dim}, rnd(static_cast<size_t>(head_dim)));
        // O projection: [n_head*head_dim, n_embd]
        model->set_weight_data(p + "attn_output", {kH * head_dim, kE},
                               rnd(static_cast<size_t>(kH) * head_dim * kE));
        // post-norms (RMS + weight)
        model->set_weight_data(p + "post_attention_norm", {kE}, rnd(static_cast<size_t>(kE)));
        model->set_weight_data(p + "post_ffw_norm", {kE}, rnd(static_cast<size_t>(kE)));
        model->set_weight_data(p + "layer_output_scale", {1},
                               rnd(static_cast<size_t>(1)));
        // FFN (GEGLU: gate + up + gelu(gate)*up + down)
        const int32_t n_ff = kFF[i];
        model->set_weight_data(p + "ffn_norm", {kE}, rnd(static_cast<size_t>(kE)));
        model->set_weight_data(p + "ffn_gate", {kE, n_ff}, rnd(static_cast<size_t>(kE) * n_ff));
        model->set_weight_data(p + "ffn_up", {kE, n_ff}, rnd(static_cast<size_t>(kE) * n_ff));
        model->set_weight_data(p + "ffn_down", {n_ff, kE}, rnd(static_cast<size_t>(n_ff) * kE));
        // per-layer PLE gates
        model->set_weight_data(p + "inp_gate", {kE, kPle}, rnd(static_cast<size_t>(kE) * kPle));
        model->set_weight_data(p + "proj", {kPle, kE}, rnd(static_cast<size_t>(kPle) * kE));
        model->set_weight_data(p + "post_norm", {kE}, rnd(static_cast<size_t>(kE)));
    }

    llama_model_meta meta;
    meta.arch_id = llama_arch::GEMMA4;
    meta.n_vocab = kV;
    meta.n_embd = kE;
    meta.n_layer = kNL;
    meta.n_head = kH;
    meta.n_head_kv = kHkv;
    meta.freq_base = kBaseFull;
    meta.rope_freq_base_swa = kBaseSwa;
    meta.norm_eps = kEps;
    meta.sliding_window = kWin;
    meta.shared_kv_layers = kShared;
    for (int32_t i = 0; i < kNL; ++i) meta.sliding_window_pattern.push_back(kPattern[i] != 0);
    meta.key_length_swa = kSwaDim;
    meta.value_length_swa = kSwaDim;
    meta.rope_dimension_count = kFullDim;
    meta.rope_dimension_count_swa = kSwaDim;
    meta.embedding_length_per_layer_input = kPle;
    meta.final_logit_softcapping = kSoftcap;
    for (int32_t i = 0; i < kNL; ++i) meta.layer_ff.push_back(kFF[i]);
    model->set_meta(meta);
    return model;
}

// ── Independent in-test reference ──────────────────────────────────────────
// Re-derives the gemma4 prefill in plain host loops: PLE → sqrt(embd) embed →
// per-layer (norm → Q/K/V → qk_norm → rope → V-norm → flash(window/causal) →
// O-proj → attn_post_norm → residual → FFN(GEGLU) → ffn_post_norm → residual →
// PLE per-layer → layer_out_scale) → final RMS-norm → LM head → softcap.

inline float sigmoid_f(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float gelu_f(float x) {
    return 0.5f * x * (1.0f + std::tanh(std::sqrt(2.0f / M_PI) * x *
                                       (1.0f + 0.044715f * x * x)));
}

// RMS weightless row  (eps only)
inline void rms_row_plain(const float* x, float* y, size_t n, float eps) {
    double ss = 0.0;
    for (size_t i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(n)) + eps);
    for (size_t i = 0; i < n; ++i) y[i] = x[i] * inv;
}

// RMS with learned weight
inline void rms_row(const float* x, const float* gamma, float* y, size_t n, float eps) {
    double ss = 0.0;
    for (size_t i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(n)) + eps);
    for (size_t i = 0; i < n; ++i) y[i] = x[i] * inv * gamma[i];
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

inline void get_model_weights(const llama_model& m, const std::string& p,
                              const llama_tensor_info*& q_w, const llama_tensor_info*& k_w,
                              const llama_tensor_info*& v_w, const llama_tensor_info*& out_w,
                              const llama_tensor_info*& nor_w, const llama_tensor_info*& qn_w,
                              const llama_tensor_info*& kn_w, const llama_tensor_info*& apor_w,
                              const llama_tensor_info*& ffn_w, const llama_tensor_info*& post_ffn_w,
                              const llama_tensor_info*& gate_w, const llama_tensor_info*& up_w,
                              const llama_tensor_info*& down_w, const llama_tensor_info*& scale_w,
                              const llama_tensor_info*& inp_gate_w, const llama_tensor_info*& proj_w,
                              const llama_tensor_info*& per_post_w) {
    q_w = m.get_tensor_info(p + "attn_q");
    k_w = m.get_tensor_info(p + "attn_k");
    v_w = m.get_tensor_info(p + "attn_v");
    out_w = m.get_tensor_info(p + "attn_output");
    nor_w = m.get_tensor_info(p + "attn_norm");
    qn_w = m.get_tensor_info(p + "attn_q_norm");
    kn_w = m.get_tensor_info(p + "attn_k_norm");
    apor_w = m.get_tensor_info(p + "post_attention_norm");
    ffn_w = m.get_tensor_info(p + "ffn_norm");
    post_ffn_w = m.get_tensor_info(p + "post_ffw_norm");
    gate_w = m.get_tensor_info(p + "ffn_gate");
    up_w = m.get_tensor_info(p + "ffn_up");
    down_w = m.get_tensor_info(p + "ffn_down");
    scale_w = m.get_tensor_info(p + "layer_output_scale");
    inp_gate_w = m.get_tensor_info(p + "inp_gate");
    proj_w = m.get_tensor_info(p + "proj");
    per_post_w = m.get_tensor_info(p + "post_norm");
}

inline std::vector<float> gemma4_reference(const llama_model& m, const std::vector<uint32_t>& toks) {
    const int T = static_cast<int>(toks.size());
    const int n_embd = m.n_embd();
    const int n_head = m.n_head();
    const int n_head_kv = m.n_head_kv();
    const int n_vocab = m.n_vocab();
    const int n_layer = m.n_layer();
    const int ple_dim = m.meta().embedding_length_per_layer_input;
    const int n_kv_from_start = n_layer - m.meta().shared_kv_layers;
    const float sliding_window = static_cast<float>(m.meta().sliding_window);
    const auto& pattern = m.meta().sliding_window_pattern;
    const int full_dim = m.meta().rope_dimension_count;
    const int swa_dim = m.meta().key_length_swa > 0 ? m.meta().key_length_swa
                                                    : m.meta().rope_dimension_count_swa;
    const float base_full = m.meta().freq_base;
    const float base_swa = m.meta().rope_freq_base_swa;
    const float eps = m.meta().norm_eps;
    const float ple_width_f = static_cast<float>(ple_dim * n_layer);

    auto g = [&](const std::string& name) -> const float* {
        const auto* w = m.get_weight_data(name);
        return w ? w->data() : nullptr;
    };

    // ── embeddings: sqrt(n_embd) scale ──
    const auto* embd = m.get_weight_data("token_embd");
    std::vector<float> hidden(T * n_embd, 0.0f);
    const float embed_scale = std::sqrt(static_cast<float>(n_embd));
    for (int t = 0; t < T; ++t)
        for (int d = 0; d < n_embd; ++d)
            hidden[t * n_embd + d] = embd->data()[static_cast<size_t>(toks[t]) * n_embd + d] * embed_scale;

    // ── PLE: gather + scale, project, norm, add, scale ──
    const auto* ple_table = m.get_weight_data("per_layer_token_embd");
    const int ple_width = ple_dim * n_layer;
    std::vector<float> ple(T * ple_width, 0.0f);
    const float ple_scale = std::sqrt(static_cast<float>(ple_dim));
    for (int t = 0; t < T; ++t)
        for (int j = 0; j < ple_width; ++j)
            ple[t * ple_width + j] = ple_table->data()[static_cast<size_t>(toks[t]) * ple_width + j] * ple_scale;

    const auto* plm = m.get_weight_data("per_layer_model_proj");
    std::vector<float> per_proj(T * ple_width, 0.0f);
    gemm(plm->data(), hidden.data(), per_proj.data(), T, n_embd, ple_width);
    const float proj_scale = 1.0f / std::sqrt(static_cast<float>(n_embd));
    for (auto& x : per_proj) x *= proj_scale;
    const auto* proj_norm_w = m.get_weight_data("per_layer_proj_norm");
    for (int t = 0; t < T; ++t)
        for (int l = 0; l < n_layer; ++l) {
            float* row = per_proj.data() + (t * ple_width + l * ple_dim);
            std::vector<float> tmp(row, row + ple_dim);
            rms_row(tmp.data(), proj_norm_w->data(), row, ple_dim, eps);
        }
    const float input_scale = 1.0f / std::sqrt(2.0f);
    for (int t = 0; t < T; ++t)
        for (int j = 0; j < ple_width; ++j)
            ple[t * ple_width + j] = (ple[t * ple_width + j] + per_proj[t * ple_width + j]) * input_scale;

    // ── layers ──
    const auto* rope_freqs_w = m.get_weight_data("rope_freqs");
    std::vector<float> cur(T * n_embd, 0.0f);
    std::memcpy(cur.data(), hidden.data(), hidden.size() * sizeof(float));

    // Shared-KV layers reuse the owning layer's cached K/V (real gemma4
    // semantics): owning layers are 0..n_layer_kv_from_start-1, and shared
    // layers attend to the K/V cached by the owning SWA layer (-2) or full
    // layer (-1). Only owning layers compute K/V.
    std::vector<std::pair<std::vector<float>, std::vector<float>>> kv_owner(n_layer);

    for (int64_t l = 0; l < n_layer; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const bool swa = pattern.empty() ? false : pattern[static_cast<size_t>(l)];
        const int head_dim = swa ? swa_dim : full_dim;
        const int q_dim = n_head * head_dim;
        const int kv_dim = n_head_kv * head_dim;
        const float base = swa ? base_swa : base_full;
        const int window = swa ? static_cast<int>(sliding_window) : 0;

        // stage norm
        const auto* attn_norm = m.get_weight_data(p + "attn_norm");
        std::vector<float> normed(T * n_embd, 0.0f);
        for (int t = 0; t < T; ++t)
            rms_row(cur.data() + t * n_embd, attn_norm->data(), normed.data() + t * n_embd, n_embd, eps);

        // Q/K/V projections (shared-KV layers compute only their own Q;
        // their K/V come from the owning layer's cached values).
        const bool owns_kv = l < n_kv_from_start;
        const int owning = owns_kv ? static_cast<int>(l)
                                   : (swa ? n_kv_from_start - 2 : n_kv_from_start - 1);
        const auto* q_w = m.get_weight_data(p + "attn_q");
        std::vector<float> q(T * q_dim, 0.0f), k_own(T * kv_dim, 0.0f), v_own(T * kv_dim, 0.0f);
        gemm(q_w->data(), normed.data(), q.data(), T, n_embd, q_dim);
        if (owns_kv) {
            const auto* k_w = m.get_weight_data(p + "attn_k");
            const auto* v_w = m.get_weight_data(p + "attn_v");
            gemm(k_w->data(), normed.data(), k_own.data(), T, n_embd, kv_dim);
            gemm(v_w->data(), normed.data(), v_own.data(), T, n_embd, kv_dim);
        }

        // reshape to [T, heads, head_dim]
        auto reshape_qkv = [&](std::vector<float>& out_q, std::vector<float>& out_k,
                               std::vector<float>& out_v, const std::string& name) {
            (void)name;
        };
        (void)reshape_qkv;

        // per-head QK norms (RMS with weight over head_dim)
        const auto* qn_w = m.get_weight_data(p + "attn_q_norm");
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < n_head; ++h) {
                float* row = q.data() + (t * n_head + h) * head_dim;
                std::vector<float> tmp(row, row + head_dim);
                rms_row(tmp.data(), qn_w->data(), row, head_dim, eps);
            }
        }
        if (owns_kv) {
            const auto* kn_w = m.get_weight_data(p + "attn_k_norm");
            for (int t = 0; t < T; ++t) {
                for (int g = 0; g < n_head_kv; ++g) {
                    float* row = k_own.data() + (t * n_head_kv + g) * head_dim;
                    std::vector<float> tmp(row, row + head_dim);
                    rms_row(tmp.data(), kn_w->data(), row, head_dim, eps);
                }
            }
        }

        // RoPE (consecutive pairs). Full layers: proportional (freqs[d] =
        // theta^d / rope_freqs[d]); SWA layers: standard theta^d.
        const double theta_scale = std::pow(static_cast<double>(base), -2.0 / static_cast<double>(head_dim));
        for (int t = 0; t < T; ++t) {
            const float pos = static_cast<float>(t);
            for (int h = 0; h < n_head; ++h) {
                float* row = q.data() + (t * n_head + h) * head_dim;
                for (int d = 0; d < head_dim / 2; ++d) {
                    float freq = std::pow(theta_scale, static_cast<double>(d));
                    if (!swa) {
                        freq /= rope_freqs_w->data()[d];
                    }
                    const float angle = pos * freq;
                    const float c = std::cos(angle), s = std::sin(angle);
                    const float x0 = row[2 * d], x1 = row[2 * d + 1];
                    row[2 * d] = x0 * c - x1 * s;
                    row[2 * d + 1] = x0 * s + x1 * c;
                }
            }
            if (owns_kv) {
                for (int g = 0; g < n_head_kv; ++g) {
                    float* row = k_own.data() + (t * n_head_kv + g) * head_dim;
                    for (int d = 0; d < head_dim / 2; ++d) {
                        float freq = std::pow(theta_scale, static_cast<double>(d));
                        if (!swa) {
                            freq /= rope_freqs_w->data()[d];
                        }
                        const float angle = pos * freq;
                        const float c = std::cos(angle), s = std::sin(angle);
                        const float x0 = row[2 * d], x1 = row[2 * d + 1];
                        row[2 * d] = x0 * c - x1 * s;
                        row[2 * d + 1] = x0 * s + x1 * c;
                    }
                }
            }
        }

        if (owns_kv) {
            // V RMS-norm (weightless) over each (token, head) row
            for (int t = 0; t < T; ++t) {
                for (int g = 0; g < n_head_kv; ++g) {
                    float* row = v_own.data() + (t * n_head_kv + g) * head_dim;
                    std::vector<float> tmp(row, row + head_dim);
                    rms_row_plain(tmp.data(), row, head_dim, eps);
                }
            }
            kv_owner[l] = {k_own, v_own};
        }
        // Shared-KV layers attend to the owning layer's cached K/V.
        const float* k = owns_kv ? kv_owner[l].first.data() : kv_owner[owning].first.data();
        const float* v = owns_kv ? kv_owner[l].second.data() : kv_owner[owning].second.data();

        // GQA flash attention (single-stream, window, causal)
        std::vector<float> attn_out(T * n_head * head_dim, 0.0f);
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < n_head; ++h) {
                const int g = h * n_head_kv / n_head;
                const float* q_row = q.data() + (t * n_head + h) * head_dim;
                // causal + window
                int j_lo = 0;
                if (window > 0) j_lo = std::max(0, t - window + 1);
                const int j_hi = t + 1;
                std::vector<float> scores(T, 0.0f);
                float max_score = -1e30f;
                for (int j = j_lo; j < j_hi; ++j) {
                    const float* k_row = k + (j * n_head_kv + g) * head_dim;
                    float dot = 0.0f;
                    for (int d = 0; d < head_dim; ++d) dot += q_row[d] * k_row[d];
                    dot *= 1.0f;  // attention scale = 1.0 (gemma4)
                    scores[j] = dot;
                    if (dot > max_score) max_score = dot;
                }
                double denom = 0.0;
                std::vector<float> weights(T, 0.0f);
                for (int j = j_lo; j < j_hi; ++j) {
                    weights[j] = std::exp(scores[j] - max_score);
                    denom += static_cast<double>(weights[j]);
                }
                float* out_row = attn_out.data() + (t * n_head + h) * head_dim;
                for (int d = 0; d < head_dim; ++d) {
                    double acc = 0.0;
                    for (int j = j_lo; j < j_hi; ++j) {
                        const float* v_row = v + (j * n_head_kv + g) * head_dim;
                        acc += static_cast<double>(weights[j]) * v_row[d];
                    }
                    out_row[d] = static_cast<float>(acc / denom);
                }
            }
        }

        // O projection
        const auto* o_w = m.get_weight_data(p + "attn_output");
        std::vector<float> proj(T * n_embd, 0.0f);
        gemm(o_w->data(), attn_out.data(), proj.data(), T, q_dim, n_embd);

        // attn_post_norm (RMS with weight)
        const auto* apor_w = m.get_weight_data(p + "post_attention_norm");
        for (int t = 0; t < T; ++t) {
            float* row = proj.data() + t * n_embd;
            std::vector<float> tmp(row, row + n_embd);
            rms_row(tmp.data(), apor_w->data(), row, n_embd, eps);
        }

        // residual add
        std::vector<float> after_attn(T * n_embd, 0.0f);
        for (int t = 0; t < T; ++t)
            for (int d = 0; d < n_embd; ++d)
                after_attn[t * n_embd + d] = cur[t * n_embd + d] + proj[t * n_embd + d];

        // ── FFN (GEGLU): norm → gate,up → gelu(gate)*up → down → post-norm ──
        const auto* ffn_norm_w = m.get_weight_data(p + "ffn_norm");
        std::vector<float> ffn_normed(T * n_embd, 0.0f);
        for (int t = 0; t < T; ++t)
            rms_row(after_attn.data() + t * n_embd, ffn_norm_w->data(),
                    ffn_normed.data() + t * n_embd, n_embd, eps);
        const auto* gate_w = m.get_weight_data(p + "ffn_gate");
        const auto* up_w = m.get_weight_data(p + "ffn_up");
        const auto* down_w = m.get_weight_data(p + "ffn_down");
        const int n_ff = kFF[l];
        std::vector<float> gate(T * n_ff, 0.0f), up(T * n_ff, 0.0f);
        gemm(gate_w->data(), ffn_normed.data(), gate.data(), T, n_embd, n_ff);
        gemm(up_w->data(), ffn_normed.data(), up.data(), T, n_embd, n_ff);
        std::vector<float> hidden_ff(T * n_ff, 0.0f);
        for (int i = 0; i < T * n_ff; ++i) hidden_ff[i] = gelu_f(gate[i]) * up[i];
        std::vector<float> ffn_out(T * n_embd, 0.0f);
        gemm(down_w->data(), hidden_ff.data(), ffn_out.data(), T, n_ff, n_embd);
        // ffn_post_norm
        const auto* post_ffn_w = m.get_weight_data(p + "post_ffw_norm");
        for (int t = 0; t < T; ++t) {
            float* row = ffn_out.data() + t * n_embd;
            std::vector<float> tmp(row, row + n_embd);
            rms_row(tmp.data(), post_ffn_w->data(), row, n_embd, eps);
        }
        // residual add
        for (int t = 0; t < T; ++t)
            for (int d = 0; d < n_embd; ++d)
                after_attn[t * n_embd + d] += ffn_out[t * n_embd + d];

        // ── PLE per-layer ──
        const auto* inp_gate_w = m.get_weight_data(p + "inp_gate");
        const auto* per_proj_w = m.get_weight_data(p + "proj");
        const auto* per_post_w = m.get_weight_data(p + "post_norm");
        std::vector<float> ple_cur(T * ple_dim, 0.0f);
        gemm(inp_gate_w->data(), after_attn.data(), ple_cur.data(), T, n_embd, ple_dim);
        for (int i = 0; i < T * ple_dim; ++i) ple_cur[i] = gelu_f(ple_cur[i]);
        for (int t = 0; t < T; ++t) {
            const float* slice = ple.data() + t * ple_width + static_cast<size_t>(l) * ple_dim;
            for (int j = 0; j < ple_dim; ++j) ple_cur[t * ple_dim + j] *= slice[j];
        }
        std::vector<float> ple_out(T * n_embd, 0.0f);
        gemm(per_proj_w->data(), ple_cur.data(), ple_out.data(), T, ple_dim, n_embd);
        for (int t = 0; t < T; ++t) {
            float* row = ple_out.data() + t * n_embd;
            std::vector<float> tmp(row, row + n_embd);
            rms_row(tmp.data(), per_post_w->data(), row, n_embd, eps);
        }
        for (int t = 0; t < T; ++t)
            for (int d = 0; d < n_embd; ++d)
                after_attn[t * n_embd + d] += ple_out[t * n_embd + d];

        // layer_output_scale
        const auto* scale_w = m.get_weight_data(p + "layer_output_scale");
        const float s = scale_w->data()[0];
        for (int t = 0; t < T; ++t)
            for (int d = 0; d < n_embd; ++d)
                after_attn[t * n_embd + d] *= s;

        cur = after_attn;
    }

    // ── output norm + LM head + softcap ──
    const auto* out_norm_w = m.get_weight_data("output_norm");
    std::vector<float> normed(T * n_embd, 0.0f);
    for (int t = 0; t < T; ++t)
        rms_row(cur.data() + t * n_embd, out_norm_w->data(), normed.data() + t * n_embd, n_embd, eps);

    // Weight-tied LM head (no separate output tensor).
    std::vector<float> logits(T * n_vocab, 0.0f);
    gemm(embd->data(), normed.data(), logits.data(), T, n_embd, n_vocab);
    const float cap = m.meta().final_logit_softcapping;
    for (auto& x : logits) x = cap * std::tanh(x / cap);
    return logits;
}

}  // namespace

TEST(gemma4_builder_spec) {
    auto model = make_gemma4_model();
    ModelGraph graph = build_model_graph(*model);

    // Arch-wide spec
    CHECK(graph.gemma4.active);
    CHECK(graph.gemma4.ple_dim == kPle);
    CHECK(graph.gemma4.n_layer_kv_from_start == kNkvFromStart);
    CHECK(std::abs(graph.embed.scale - std::sqrt(static_cast<float>(kE))) < 1e-4f);
    CHECK(std::abs(graph.head.logit_softcap - kSoftcap) < 1e-6f);

    // Per-layer specs
    for (int i = 0; i < kNL; ++i) {
        const LayerSpec& l = graph.layers[i];
        const bool swa = is_swa(i);
        const int32_t head_dim = swa ? kSwaDim : kFullDim;
        CHECK(l.attn.head_dim == head_dim);
        CHECK(l.attn.window == (swa ? kWin : 0));
        CHECK(l.attn.full_attn == !swa);
        CHECK(l.attn.n_head == kH && l.attn.n_head_kv == kHkv);
        CHECK(std::abs(l.attn.scale - 1.0f) < 1e-6f);
        CHECK(l.proportional_rope == !swa);
        CHECK(l.v_norm);
        CHECK(l.attn_post_norm.kind == NormKind::RMS);
        CHECK(l.ffn_post_norm.kind == NormKind::RMS);
        CHECK(l.ffn.n_ff == kFF[i]);
        CHECK(l.ffn.act == FFNSpec::Act::GeGlu);
        CHECK(std::abs(l.rope.base - (swa ? kBaseSwa : kBaseFull)) < 1e-4f);
        CHECK(l.qk_norm.kind == NormKind::RMS);
        CHECK(l.rope.kind == RopeSpec::Kind::RoPE);
    }

    // Naming axis
    CHECK(graph.name_map["post_attention_norm"] == "attn_post_norm");
    CHECK(graph.name_map["post_ffw_norm"] == "ffn_post_norm");
    CHECK(graph.name_map["layer_output_scale"] == "out_scale");
    CHECK(graph.name_map["inp_gate"] == "per_layer_inp_gate");
    CHECK(graph.name_map["proj"] == "per_layer_proj");
    CHECK(graph.name_map["post_norm"] == "per_layer_post_norm");
}

TEST(gemma4_forward_matches_reference) {
    auto model = make_gemma4_model();
    const std::vector<uint32_t> toks = {1, 3, 5};

    CpuBackend cpu;
    Tensor got;
    {
        ModelGraph graph = build_model_graph(*model);
        if (graph.layers.empty()) throw std::runtime_error("empty graph");
        // KV cache: owning layers only (3), typed by the MAX head_dim (16).
        int32_t max_head_dim = 0;
        for (const LayerSpec& l : graph.layers) max_head_dim = std::max(max_head_dim, l.attn.head_dim);
        auto kv = std::make_unique<llama_kv_cache_view>(
            graph.gemma4.n_layer_kv_from_start,
            graph.layers[0].attn.n_head_kv, max_head_dim, 64, 16, 1);
        TransformerExecutor executor(graph, 64, kv->block_size(), &cpu,
                                     std::shared_ptr<IMemoryAllocator>(cpu.allocator(),
                                                                       [](IMemoryAllocator*) {}));
        executor.load_weights(*model);
        executor.attach_kv_cache(kv.get());

        llama_batch b = llama_batch::init(static_cast<int32_t>(toks.size()), 1);
        for (int i = 0; i < static_cast<int>(toks.size()); ++i)
            b.add_token(toks[static_cast<size_t>(i)], i, 0, true);
        got = executor.prefill(b);
    }

    std::vector<float> want = gemma4_reference(*model, toks);
    CHECK(got.shape().dims.size() == 2);
    const int64_t T = got.shape().dims[0];
    const int64_t n_vocab = got.shape().dims[1];
    CHECK(T == static_cast<int64_t>(toks.size()));
    CHECK(n_vocab == kV);
    CHECK(want.size() == static_cast<size_t>(T * n_vocab));

    double max_err = 0.0;
    for (int64_t i = 0; i < T * n_vocab; ++i) {
        const float g = static_cast<const float*>(got.data_ptr())[i];
        const float w = want[static_cast<size_t>(i)];
        CHECK(std::isfinite(g));
        max_err = std::max(max_err, std::abs(static_cast<double>(g) - static_cast<double>(w)));
    }
    std::cout << "  gemma4 prefill max err vs in-test reference: " << max_err << std::endl;
    CHECK(max_err < 1e-3);
}

TEST(gemma4_decode_matches_reference) {
    auto model = make_gemma4_model();
    const std::vector<uint32_t> toks = {1, 3, 2};

    CpuBackend cpu;
    Tensor pre_logits;
    float decode_err = 0.0f;
    {
        ModelGraph graph = build_model_graph(*model);
        int32_t max_head_dim = 0;
        for (const LayerSpec& l : graph.layers) max_head_dim = std::max(max_head_dim, l.attn.head_dim);
        auto kv = std::make_unique<llama_kv_cache_view>(
            graph.gemma4.n_layer_kv_from_start,
            graph.layers[0].attn.n_head_kv, max_head_dim, 64, 16, 1);
        TransformerExecutor executor(graph, 64, kv->block_size(), &cpu,
                                     std::shared_ptr<IMemoryAllocator>(cpu.allocator(),
                                                                       [](IMemoryAllocator*) {}));
        executor.load_weights(*model);
        executor.attach_kv_cache(kv.get());

        llama_batch b = llama_batch::init(static_cast<int32_t>(toks.size()), 1);
        for (int i = 0; i < static_cast<int>(toks.size()); ++i)
            b.add_token(toks[static_cast<size_t>(i)], i, 0, true);
        pre_logits = executor.prefill(b);
        // greedy argmax of the last prefill row
        const int64_t nv = pre_logits.shape().dims[1];
        const int64_t T = pre_logits.shape().dims[0];
        const float* last = static_cast<const float*>(pre_logits.data_ptr()) + (T - 1) * nv;
        uint32_t next = 0;
        float best = -1e30f;
        for (int64_t j = 0; j < nv; ++j)
            if (last[j] > best) { best = last[j]; next = static_cast<uint32_t>(j); }

        llama_batch d = llama_batch::init(1, 1);
        d.add_token(next, 3, 0, true);
        Tensor logits = executor.decode(d);

        std::vector<uint32_t> toks4 = {toks[0], toks[1], toks[2], next};
        std::vector<float> want = gemma4_reference(*model, toks4);
        const int64_t nv4 = want.size() / 4;
        const float* wlast = want.data() + 3 * nv4;
        const float* got_row = static_cast<const float*>(logits.data_ptr()) + 0 * nv;
        double max_err = 0.0;
        for (int64_t j = 0; j < nv4; ++j)
            max_err = std::max(max_err, std::abs(static_cast<double>(got_row[j]) - static_cast<double>(wlast[j])));
        std::cout << "  gemma4 decode max err vs in-test reference: " << max_err << std::endl;
        decode_err = static_cast<float>(max_err);
        CHECK(max_err < 1e-3);
    }
    (void)decode_err;
}

TEST_MAIN()
