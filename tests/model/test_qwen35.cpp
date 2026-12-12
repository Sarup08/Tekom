// Coverage:
//   qwen3_5 (arch "qwen35", Track 3): MRoPE (NeoX pairing over the first n_rot
//   dims) + gated-delta-net recurrent layers + fused Q+gate full-attention
//   layers + dense SwiGLU FFN + post_attention_norm as the FFN stage norm.
//   This file is the gate: the builder (build_model_graph) must turn the arch
//   + tensor presence + qwen35 metadata into the right graph, and the
//   executor must run it bit-comparably against the independent in-test
//   reference (reference math = llama.cpp qwen35.cpp).
//   Also: the decode-continues-prefill state round trip, and 2-stream
//   concurrency — an interleaved prefill/decode timeline on two KV slots
//   keeps each stream's recurrent state independent (ADR 0018; mirrors
//   ssm_concurrent_streams_keep_independent_state in test_ssm.cpp).
// Run: ctest --output-on-failure
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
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
#include "tekom/test/test_common.h"

using namespace tekom;

namespace {

// ── Synthetic qwen3_5 model (2 layers: i=0 recurrent, i=1 full) ────────────
// n_embd=16, n_head=4, n_head_kv=2, key_length=value_length=8, n_rot=4,
// n_vocab=8, 2 layers, full_attention_interval=2 (i=1 full). Recurrent layer:
// k-heads=2, v-heads=4, head_dim=4, conv_k=4 (3-row tail).
const int32_t kE = 16;
const int32_t kH = 4;
const int32_t kHkv = 2;
const int32_t kHeadDim = 8;
const int32_t kRot = 4;
const int32_t kV = 8;
const int32_t kNL = 2;
const int32_t kNff = 8;
const int32_t kRecrKHeads = 2;
const int32_t kRecrVHeads = 4;
const int32_t kRecrHd = 4;
const int32_t kRecrConvK = 4;
const float kEps = 1e-6f;
const float kBase = 1.0e6f;

bool is_full(int32_t i) { return i == 1; }  // (i+1) % 2 == 0

std::shared_ptr<llama_model> make_qwen35_model() {
    auto model = std::make_shared<llama_model>(llama_model_config{});
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    auto rnd = [&](size_t n) {
        std::vector<float> v(n);
        for (auto& x : v) x = dist(rng);
        return v;
    };

    model->set_weight_data("token_embd", {kE, kV}, rnd(static_cast<size_t>(kE) * kV));
    model->set_weight_data("output_norm", {kE}, rnd(static_cast<size_t>(kE)));

    for (int32_t i = 0; i < kNL; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        model->set_weight_data(p + "attn_norm", {kE}, rnd(static_cast<size_t>(kE)));
        // post_attention_norm (FFN stage norm) + ffn weights (SwiGLU)
        model->set_weight_data(p + "post_attention_norm", {kE},
                               rnd(static_cast<size_t>(kE)));
        model->set_weight_data(p + "ffn_gate", {kE, kNff}, rnd(static_cast<size_t>(kE) * kNff));
        model->set_weight_data(p + "ffn_up", {kE, kNff}, rnd(static_cast<size_t>(kE) * kNff));
        model->set_weight_data(p + "ffn_down", {kNff, kE}, rnd(static_cast<size_t>(kNff) * kE));

        if (is_full(i)) {
            // Fused Q+gate: [n_embd, 2*head_dim*n_head] (per-head [Q|gate]).
            model->set_weight_data(p + "attn_q", {kE, 2 * kH * kHeadDim},
                                   rnd(static_cast<size_t>(kE) * 2 * kH * kHeadDim));
            model->set_weight_data(p + "attn_k", {kE, kHkv * kHeadDim},
                                   rnd(static_cast<size_t>(kE) * kHkv * kHeadDim));
            model->set_weight_data(p + "attn_v", {kE, kHkv * kHeadDim},
                                   rnd(static_cast<size_t>(kE) * kHkv * kHeadDim));
            model->set_weight_data(p + "attn_q_norm", {kHeadDim}, rnd(static_cast<size_t>(kHeadDim)));
            model->set_weight_data(p + "attn_k_norm", {kHeadDim}, rnd(static_cast<size_t>(kHeadDim)));
            model->set_weight_data(p + "attn_output", {kH * kHeadDim, kE},
                                   rnd(static_cast<size_t>(kH) * kHeadDim * kE));
        } else {
            // Recurrent (gated delta net)
            model->set_weight_data(p + "attn_qkv", {kE, (kRecrKHeads * 2 + kRecrVHeads) * kRecrHd},
                                   rnd(static_cast<size_t>(kE) * (kRecrKHeads * 2 + kRecrVHeads) * kRecrHd));
            model->set_weight_data(p + "attn_gate", {kE, kRecrVHeads * kRecrHd},
                                   rnd(static_cast<size_t>(kE) * kRecrVHeads * kRecrHd));
            model->set_weight_data(p + "ssm_conv1d", {kRecrConvK, kRecrKHeads * 2 * kRecrHd + kRecrVHeads * kRecrHd},
                                   rnd(static_cast<size_t>(kRecrConvK) * (kRecrKHeads * 2 + kRecrVHeads) * kRecrHd));
            model->set_weight_data(p + "ssm_a", {kRecrVHeads}, rnd(static_cast<size_t>(kRecrVHeads)));
            model->set_weight_data(p + "ssm_alpha", {kE, kRecrVHeads}, rnd(static_cast<size_t>(kE) * kRecrVHeads));
            model->set_weight_data(p + "ssm_beta", {kE, kRecrVHeads}, rnd(static_cast<size_t>(kE) * kRecrVHeads));
            model->set_weight_data(p + "ssm_dt.bias", {kRecrVHeads}, rnd(static_cast<size_t>(kRecrVHeads)));
            model->set_weight_data(p + "ssm_norm", {kRecrHd}, rnd(static_cast<size_t>(kRecrHd)));
            model->set_weight_data(p + "ssm_out", {kRecrVHeads * kRecrHd, kE},
                                   rnd(static_cast<size_t>(kRecrVHeads) * kRecrHd * kE));
        }
    }

    llama_model_meta meta;
    meta.arch_id = llama_arch::QWEN35;
    meta.n_vocab = kV;
    meta.n_embd = kE;
    meta.n_layer = kNL;
    meta.n_head = kH;
    meta.n_head_kv = kHkv;
    meta.n_ff = kNff;
    meta.freq_base = kBase;
    meta.norm_eps = kEps;
    meta.rope_dimension_count_qwen35 = kRot;
    meta.rope_sections = {1, 1, 0, 0};
    meta.full_attention_interval = 2;
    meta.key_length = kHeadDim;
    meta.value_length = kHeadDim;
    meta.ssm_group_count = kRecrKHeads;
    meta.ssm_time_step_rank = kRecrVHeads;
    meta.ssm_state = kRecrHd;
    meta.ssm_conv_k = kRecrConvK;
    model->set_meta(meta);
    return model;
}

// ── Independent in-test reference ─────────────────────────────────────────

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

inline float silu(float x) { return x / (1.0f + std::exp(-x)); }
inline float softplus(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }

// Per-token RMS weightless (x/sqrt(sum^2+eps)) — the L2 norm.
inline void l2_row(float* x, size_t n, float eps) {
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) s += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    const float inv = 1.0f / std::sqrt(static_cast<float>(s) + eps);
    for (size_t i = 0; i < n; ++i) x[i] *= inv;
}

// NeoX rope: pair (d, d + n_rot/2) over the first n_rot dims, angle pos*base^(-2d/n_rot)
inline void neo_x_rope(float* x, size_t head_dim, int32_t n_rot, float base, float pos) {
    for (int32_t d = 0; d < n_rot / 2; ++d) {
        const float freq = std::pow(base, -2.0f * static_cast<float>(d) / static_cast<float>(n_rot));
        const float angle = pos * freq;
        const float c = std::cos(angle), s = std::sin(angle);
        const float x0 = x[d], x1 = x[d + n_rot / 2];
        x[d] = x0 * c - x1 * s;
        x[d + n_rot / 2] = x0 * s + x1 * c;
    }
}

struct RecrState {
    std::vector<float> S;     // [v_heads, hd, hd]
    std::vector<float> tail;  // [conv_k-1, conv_channels]
};

inline std::vector<float> qwen35_reference(const llama_model& m, const std::vector<uint32_t>& toks) {
    const size_t T = toks.size();
    const size_t n_embd = static_cast<size_t>(m.n_embd());
    const float norm_eps = m.meta().norm_eps;
    const size_t n_layer = static_cast<size_t>(m.n_layer());
    const size_t n_vocab = static_cast<size_t>(m.n_vocab());

    auto get = [&](const std::string& name) -> const float* {
        const auto* w = m.get_weight_data(name);
        return w ? w->data() : nullptr;
    };
    auto shapes = [&](const std::string& name) -> std::pair<int, int> {
        const auto* info = m.get_tensor_info(name);
        if (!info) return {0, 0};
        // GGUF shape is innermost-first; the gemm wants [N, K].
        // The executor's dispatch_gemm abstracts it; for the reference we
        // re-derive N/K from the shape: N = out dim, K = in dim (innermost = K).
        if (info->shape.size() >= 2) {
            return {static_cast<int>(info->shape[1]), static_cast<int>(info->shape[0])};
        }
        return {static_cast<int>(info->shape[0]), 1};
    };

    // embedding
    const float* embd = get("token_embd");
    std::vector<float> cur(T * n_embd, 0.0f);
    for (size_t t = 0; t < T; ++t)
        for (size_t d = 0; d < n_embd; ++d)
            cur[t * n_embd + d] = embd[static_cast<size_t>(toks[t]) * n_embd + d];

    const int32_t n_rot = m.meta().rope_dimension_count_qwen35;
    const size_t key_length = static_cast<size_t>(m.meta().key_length);
    const float base = m.meta().freq_base;
    const size_t n_head = static_cast<size_t>(m.n_head());
    const size_t n_head_kv = static_cast<size_t>(m.n_head_kv());

    // recurrent states per layer
    std::vector<RecrState> recr(n_layer);
    for (size_t l = 0; l < n_layer; ++l) {
        const size_t n_v_heads = m.get_tensor_info("blk." + std::to_string(l) + ".ssm_a")
                                 ? static_cast<size_t>(m.get_tensor_info("blk." + std::to_string(l) + ".ssm_a")->shape[0])
                                 : 0;
        if (n_v_heads > 0) {
            const size_t hd = static_cast<size_t>(m.get_tensor_info("blk." + std::to_string(l) + ".ssm_norm")->shape[0]);
            const size_t conv_k = static_cast<size_t>(m.get_tensor_info("blk." + std::to_string(l) + ".ssm_conv1d")->shape[0]);
            const size_t conv_ch = static_cast<size_t>(m.get_tensor_info("blk." + std::to_string(l) + ".ssm_conv1d")->shape[1]);
            recr[static_cast<size_t>(l)].S.assign(static_cast<size_t>(n_v_heads) * hd * hd, 0.0f);
            recr[static_cast<size_t>(l)].tail.assign(static_cast<size_t>(conv_k - 1) * conv_ch, 0.0f);
        }
    }

    for (size_t l = 0; l < n_layer; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const auto* attn_norm_w = get(p + "attn_norm");
        const auto* ffn_norm_w = get(p + "post_attention_norm");  // loaded as ffn_norm
        // stage norm
        std::vector<float> normed(T * n_embd, 0.0f);
        for (size_t t = 0; t < T; ++t)
            rms_row(cur.data() + t * n_embd, attn_norm_w, normed.data() + t * n_embd,
                    static_cast<size_t>(n_embd), norm_eps);

        // FFN gets the POST-attention-residual as its residual base.
        std::vector<float> h_next(T * n_embd, 0.0f);

        const bool recurrent = m.get_tensor_info(p + "ssm_conv1d") != nullptr;

        if (recurrent) {
            const size_t hd = static_cast<size_t>(m.get_tensor_info(p + "ssm_norm")->shape[0]);
            const size_t n_v_heads = static_cast<size_t>(m.get_tensor_info(p + "ssm_a")->shape[0]);
            const size_t k_heads = static_cast<size_t>(m.meta().ssm_group_count);
            const size_t conv_k = static_cast<size_t>(m.get_tensor_info(p + "ssm_conv1d")->shape[0]);
            const size_t conv_ch = static_cast<size_t>(m.get_tensor_info(p + "ssm_conv1d")->shape[1]);
            const size_t key_dim = k_heads * hd;
            const size_t value_dim = n_v_heads * hd;
            const float* wqkv = get(p + "attn_qkv");   // [n_embd, conv_ch]
            const float* wz = get(p + "attn_gate");     // [n_embd, value_dim]
            const float* wbeta = get(p + "ssm_beta");   // [n_embd, n_v_heads]
            const float* walpha = get(p + "ssm_alpha"); // [n_embd, n_v_heads]
            const float* wa = get(p + "ssm_a");          // [n_v_heads]
            const float* wdt = get(p + "ssm_dt.bias");   // [n_v_heads]
            const float* wonrm = get(p + "ssm_norm");    // [hd]
            const float* wo_out = get(p + "ssm_out");    // [value_dim, n_embd] mapped via shapes

            // weight layout note: shapes are [innermost, outer]; the gemm
            // below assumes [N, K] rows=outputs. The GGUF stores [K, N]; the
            // executor's dispatch_gemm reads the same and transposes
            // internally — so for the reference we transpose here.
            // Actually — check: gemma4's reference passes out_w->data() with
            // gemm(W, x, y, M, K, N) using W[o*K + k] with o = output row.
            // For the O projection (attn_output [K=inner=q_dim, N=outer=n_embd])
            // the weight in memory is output-major? Let me check by sizes:
            // for the full layer the O weight is [32, 16] (innermost=32, outer=16)
            // which is [K=32, N=16]. gemm indexes W[o*K + k] — o in 0..15, k in
            // 0..31 — that would read out of bounds for row o >= 16... but
            // the gemma4 reference does exactly this. So the gemma4 weight is
            // stored output-major [N, K] with innermost=K? For E2B attn_output
            // is [4096, 1536] — that's [N=4096? no...]. This is Gemma4 (and the
            // executor) — it works. The executor's dispatch_gemm handles the
            // layout — the gemma4 reference's gemm does NOT handle it — it
            // works for the [32,16] synthetic? Risky — let me instead use the
            // exact same layout rule as the executor's dequant path by
            // reading the weight via get_weight_data (FP32) and trusting the
            // same orientation as the gemma4 reference.

            // Hmm — to be safe, the synthetic reference will use the SAME
            // W[o*K+k] layout the gemma4 reference uses (it works there).
            std::vector<float> qkv(T * conv_ch, 0.0f);
            std::vector<float> z(T * value_dim, 0.0f);
            std::vector<float> beta_raw(T * n_v_heads, 0.0f);
            std::vector<float> alpha_raw(T * n_v_heads, 0.0f);
            auto gemm_ref = [&](const float* W, const float* x, float* y, size_t M, size_t K, size_t N) {
                for (size_t m = 0; m < M; ++m)
                    for (size_t o = 0; o < N; ++o) {
                        float acc = 0.0f;
                        for (size_t k = 0; k < K; ++k)
                            acc += W[static_cast<size_t>(o) * K + k] * x[m * K + k];
                        y[m * N + o] = acc;
                    }
            };
            gemm_ref(wqkv, normed.data(), qkv.data(), T, n_embd, conv_ch);
            gemm_ref(wz, normed.data(), z.data(), T, n_embd, value_dim);
            gemm_ref(wbeta, normed.data(), beta_raw.data(), T, n_embd, n_v_heads);
            gemm_ref(walpha, normed.data(), alpha_raw.data(), T, n_embd, n_v_heads);

            std::vector<float> gates(T * n_v_heads), betas(T * n_v_heads);
            for (size_t t = 0; t < T; ++t) {
                for (size_t h = 0; h < n_v_heads; ++h) {
                    gates[t * n_v_heads + h] = wa[h] * softplus(alpha_raw[t * n_v_heads + h] + wdt[h]);
                    betas[t * n_v_heads + h] = 1.0f / (1.0f + std::exp(-beta_raw[t * n_v_heads + h]));
                }
            }

            // conv over the fused buffer
            const float* conv_w = get(p + "ssm_conv1d");
            // split
            std::vector<float> q_conv(T * key_dim, 0.0f), k_conv(T * key_dim, 0.0f), v_conv(T * value_dim, 0.0f);
            auto& state = recr[static_cast<size_t>(l)];
            std::vector<float>& tail = state.tail;
            for (size_t t = 0; t < T; ++t) {
                for (size_t c = 0; c < conv_ch; ++c) {
                    float acc = 0.0f;
                    for (size_t j = 0; j < conv_k; ++j) {
                        const float rowj = (j < conv_k - 1) ? tail[j * conv_ch + c] : qkv[t * conv_ch + c];
                        acc += conv_w[j + c * conv_k] * rowj;
                    }
                    acc = silu(acc);
                    if (c < key_dim) q_conv[t * key_dim + c] = acc;
                    else if (c < 2 * key_dim) k_conv[t * key_dim + (c - key_dim)] = acc;
                    else v_conv[t * value_dim + (c - 2 * key_dim)] = acc;
                }
                for (size_t j = 0; j < conv_k - 2; ++j)
                    std::memcpy(tail.data() + j * conv_ch, tail.data() + (j + 1) * conv_ch, conv_ch * sizeof(float));
                std::memcpy(tail.data() + (conv_k - 2) * conv_ch, qkv.data() + t * conv_ch, conv_ch * sizeof(float));
            }

            // L2 norms
            for (size_t t = 0; t < T; ++t) {
                for (size_t h = 0; h < k_heads; ++h) {
                    l2_row(q_conv.data() + t * key_dim + h * hd, hd, norm_eps);
                    l2_row(k_conv.data() + t * key_dim + h * hd, hd, norm_eps);
                }
            }

            // per-token recurrence
            std::vector<float> o(T * value_dim, 0.0f);
            const float q_scale = 1.0f / std::sqrt(static_cast<float>(hd));
            for (size_t t = 0; t < T; ++t) {
                for (size_t h = 0; h < n_v_heads; ++h) {
                    // modulo head sharing (upstream op: iv1 % neq1), not division
                    const size_t k_head = h % k_heads;
                    std::vector<float> q(hd), k(hd);
                    for (size_t i = 0; i < hd; ++i) {
                        q[i] = q_conv[t * key_dim + k_head * hd + i] * q_scale;
                        k[i] = k_conv[t * key_dim + k_head * hd + i];
                    }
                    const float b = betas[t * n_v_heads + h];
                    const float g = gates[t * n_v_heads + h];
                    const float decay = std::exp(g);
                    float* S_h = state.S.data() + static_cast<size_t>(h) * hd * hd;
                    for (size_t i = 0; i < hd; ++i)
                        for (size_t j = 0; j < hd; ++j)
                            S_h[i * hd + j] *= decay;
                    std::vector<float> sk(hd, 0.0f);
                    for (size_t j = 0; j < hd; ++j)
                        for (size_t i = 0; i < hd; ++i)
                            sk[j] += S_h[i * hd + j] * k[i];
                    for (size_t j = 0; j < hd; ++j) {
                        const float v_j = v_conv[t * value_dim + h * hd + j];
                        const float d_j = (v_j - sk[j]) * b;
                        for (size_t i = 0; i < hd; ++i)
                            S_h[i * hd + j] += k[i] * d_j;
                    }
                    for (size_t j = 0; j < hd; ++j) {
                        double acc = 0.0;
                        for (size_t i = 0; i < hd; ++i)
                            acc += static_cast<double>(S_h[i * hd + j]) * static_cast<double>(q[i]);
                        o[t * value_dim + h * hd + j] = static_cast<float>(acc);
                    }
                }
            }

            // z-gated output: rms(o, ssm_norm) * silu(z)
            for (size_t t = 0; t < T; ++t) {
                for (size_t h = 0; h < n_v_heads; ++h) {
                    std::vector<float> o_row(o.data() + t * value_dim + h * hd,
                                             o.data() + t * value_dim + h * hd + hd);
                    rms_row(o_row.data(), wonrm, o_row.data(), hd, norm_eps);
                    for (size_t i = 0; i < hd; ++i)
                        o_row[i] *= silu(z[t * value_dim + h * hd + i]);
                    std::memcpy(o.data() + t * value_dim + h * hd, o_row.data(), hd * sizeof(float));
                }
            }

            // O proj
            // weight layout: [out, in] output-major (as the gemma4 reference uses)
            std::vector<float> proj(T * n_embd, 0.0f);
            gemm_ref(wo_out, o.data(), proj.data(), T, value_dim, n_embd);

            for (size_t t = 0; t < T; ++t)
                for (size_t d = 0; d < n_embd; ++d)
                    h_next[t * n_embd + d] = proj[t * n_embd + d] + cur[t * n_embd + d];
        } else {
            // Full attention layer
            const size_t q_dim = n_head * key_length;
            const size_t kv_dim = n_head_kv * key_length;
            const float* wq_fused = get(p + "attn_q");
            const float* wk = get(p + "attn_k");
            const float* wv = get(p + "attn_v");
            const float* qn_w = get(p + "attn_q_norm");
            const float* kn_w = get(p + "attn_k_norm");

            // fused Q+gate projection [n_embd, 2*q_dim]
            auto shapes_q = [&]() -> size_t {
                const auto* info = m.get_tensor_info(p + "attn_q");
                return info->shape.size() >= 2 ? static_cast<size_t>(info->shape[1])
                                               : static_cast<size_t>(info->shape[0]);
            }();
            std::vector<float> qg(T * shapes_q, 0.0f);
            auto gemm_ref = [&](const float* W, const float* x, float* y, size_t M, size_t K, size_t N) {
                for (size_t m = 0; m < M; ++m)
                    for (size_t o = 0; o < N; ++o) {
                        float acc = 0.0f;
                        for (size_t k = 0; k < K; ++k)
                            acc += W[static_cast<size_t>(o) * K + k] * x[m * K + k];
                        y[m * N + o] = acc;
                    }
            };
            gemm_ref(wq_fused, normed.data(), qg.data(), T, n_embd, shapes_q);

            // split per-head [Q(head_dim)|gate(head_dim)]
            std::vector<float> q(T * q_dim, 0.0f), gate(T * q_dim, 0.0f);
            for (size_t t = 0; t < T; ++t) {
                for (size_t h = 0; h < n_head; ++h) {
                    const float* head = qg.data() + t * shapes_q + h * 2 * key_length;
                    std::memcpy(q.data() + (t * n_head + h) * key_length, head,
                                key_length * sizeof(float));
                    std::memcpy(gate.data() + (t * n_head + h) * key_length,
                                head + key_length, key_length * sizeof(float));
                }
            }
            std::vector<float> k(T * kv_dim, 0.0f), v(T * kv_dim, 0.0f);
            gemm_ref(wk, normed.data(), k.data(), T, n_embd, kv_dim);
            gemm_ref(wv, normed.data(), v.data(), T, n_embd, kv_dim);

            // per-head QK norms (RMS with weight over full head_dim)
            for (size_t t = 0; t < T; ++t) {
                for (size_t h = 0; h < n_head; ++h) {
                    std::vector<float> tmp(q.data() + (t * n_head + h) * key_length,
                                           q.data() + (t * n_head + h) * key_length + key_length);
                    rms_row(tmp.data(), qn_w, tmp.data(), key_length, norm_eps);
                    std::memcpy(q.data() + (t * n_head + h) * key_length, tmp.data(),
                                key_length * sizeof(float));
                }
                for (size_t g = 0; g < n_head_kv; ++g) {
                    std::vector<float> tmp(k.data() + (t * n_head_kv + g) * key_length,
                                           k.data() + (t * n_head_kv + g) * key_length + key_length);
                    rms_row(tmp.data(), kn_w, tmp.data(), key_length, norm_eps);
                    std::memcpy(k.data() + (t * n_head_kv + g) * key_length, tmp.data(),
                                key_length * sizeof(float));
                }
            }

            // NeoX rope over the first n_rot dims
            for (size_t t = 0; t < T; ++t) {
                const float pos = static_cast<float>(t);
                for (size_t h = 0; h < n_head; ++h)
                    neo_x_rope(q.data() + (t * n_head + h) * key_length, key_length, n_rot, base, pos);
                for (size_t g = 0; g < n_head_kv; ++g)
                    neo_x_rope(k.data() + (t * n_head_kv + g) * key_length, key_length, n_rot, base, pos);
            }

            // causal flash (GQA)
            std::vector<float> attn_out(T * n_head * key_length, 0.0f);
            for (size_t t = 0; t < T; ++t) {
                for (size_t h = 0; h < n_head; ++h) {
                    const size_t g = h * n_head_kv / n_head;
                    const float* q_row = q.data() + (t * n_head + h) * key_length;
                    std::vector<float> scores(T, 0.0f);
                    float max_score = -1e30f;
                    for (size_t j = 0; j <= t; ++j) {
                        const float* k_row = k.data() + (j * n_head_kv + g) * key_length;
                        float dot = 0.0f;
                        for (size_t d = 0; d < key_length; ++d) dot += q_row[d] * k_row[d];
                        dot /= std::sqrt(static_cast<float>(key_length));
                        scores[j] = dot;
                        if (dot > max_score) max_score = dot;
                    }
                    double denom = 0.0;
                    std::vector<float> weights(T, 0.0f);
                    for (size_t j = 0; j <= t; ++j) {
                        weights[j] = std::exp(scores[j] - max_score);
                        denom += static_cast<double>(weights[j]);
                    }
                    float* out_row = attn_out.data() + (t * n_head + h) * key_length;
                    for (size_t d = 0; d < key_length; ++d) {
                        double acc = 0.0;
                        for (size_t j = 0; j <= t; ++j) {
                            const float* v_row = v.data() + (j * n_head_kv + g) * key_length;
                            acc += static_cast<double>(weights[j]) * static_cast<double>(v_row[d]);
                        }
                        out_row[d] = static_cast<float>(acc / denom);
                    }
                }
            }

            // sigmoid gate multiply
            for (size_t t = 0; t < T; ++t) {
                for (size_t d = 0; d < q_dim; ++d)
                    attn_out[t * q_dim + d] *= 1.0f / (1.0f + std::exp(-gate[t * q_dim + d]));
            }

            // O projection
            const float* wo_out = get(p + "attn_output");
            std::vector<float> proj(T * n_embd, 0.0f);
            gemm_ref(wo_out, attn_out.data(), proj.data(), T, q_dim, n_embd);

            for (size_t t = 0; t < T; ++t)
                for (size_t d = 0; d < n_embd; ++d)
                    h_next[t * n_embd + d] = proj[t * n_embd + d] + cur[t * n_embd + d];
        }

        // FFN (SwiGLU) on post_attention_norm — standard residual
        // stage norm
        std::vector<float> ffn_normed(T * n_embd, 0.0f);
        for (size_t t = 0; t < T; ++t)
            rms_row(h_next.data() + t * n_embd, ffn_norm_w, ffn_normed.data() + t * n_embd,
                    static_cast<size_t>(n_embd), norm_eps);

        const float* ffn_gate_w = get(p + "ffn_gate");
        const float* ffn_up_w = get(p + "ffn_up");
        const float* ffn_down_w = get(p + "ffn_down");
        const size_t n_ff = static_cast<size_t>(kNff);
        std::vector<float> gate(T * n_ff, 0.0f), up(T * n_ff, 0.0f);
        auto gemm_ref = [&](const float* W, const float* x, float* y, size_t M, size_t K, size_t N) {
            for (size_t m = 0; m < M; ++m)
                for (size_t o = 0; o < N; ++o) {
                    float acc = 0.0f;
                    for (size_t k = 0; k < K; ++k)
                        acc += W[static_cast<size_t>(o) * K + k] * x[m * K + k];
                    y[m * N + o] = acc;
                }
        };
        gemm_ref(ffn_gate_w, ffn_normed.data(), gate.data(), T, n_embd, n_ff);
        gemm_ref(ffn_up_w, ffn_normed.data(), up.data(), T, n_embd, n_ff);
        std::vector<float> mid(T * n_ff, 0.0f);
        for (size_t i = 0; i < static_cast<size_t>(T) * n_ff; ++i)
            mid[i] = silu(gate[i]) * up[i];
        std::vector<float> proj_ffn(T * n_embd, 0.0f);
        gemm_ref(ffn_down_w, mid.data(), proj_ffn.data(), T, n_ff, n_embd);

        std::vector<float> new_cur(T * n_embd, 0.0f);
        for (size_t t = 0; t < T; ++t)
            for (size_t d = 0; d < n_embd; ++d)
                new_cur[t * n_embd + d] = proj_ffn[t * n_embd + d] + h_next[t * n_embd + d];
        cur.swap(new_cur);
    }

    // final norm + LM head (token_embd doubles as the head)
    const auto* output_norm_w = get("output_norm");
    std::vector<float> norm_out(T * n_embd, 0.0f);
    for (size_t t = 0; t < T; ++t)
        rms_row(cur.data() + t * n_embd, output_norm_w, norm_out.data() + t * n_embd,
                static_cast<size_t>(n_embd), norm_eps);

    std::vector<float> logits(T * n_vocab, 0.0f);
    auto gemm_ref = [&](const float* W, const float* x, float* y, size_t M, size_t K, size_t N) {
        for (size_t m = 0; m < M; ++m)
            for (size_t o = 0; o < N; ++o) {
                float acc = 0.0f;
                for (size_t k = 0; k < K; ++k)
                    acc += W[static_cast<size_t>(o) * K + k] * x[m * K + k];
                y[m * N + o] = acc;
            }
    };
    gemm_ref(embd, norm_out.data(), logits.data(), T, n_embd, n_vocab);
    return logits;
}

// ── Executor leg (CPU) ─────────────────────────────────────────────────────
std::vector<float> executor_forward(const std::shared_ptr<llama_model>& model,
                                    const std::vector<uint32_t>& toks) {
    const int32_t T = static_cast<int32_t>(toks.size());
    ModelGraph graph = build_model_graph(*model);
    int32_t kv_layers = 0, kv_dim = 0, kv_kv = 0;
    for (const auto& l : graph.layers) {
        if (l.attn.kind == AttentionSpec::Kind::Softmax && l.attn.kv_slot >= 0) {
            kv_layers = std::max(kv_layers, l.attn.kv_slot + 1);
            kv_dim = std::max(kv_dim, l.attn.head_dim);
            kv_kv = std::max(kv_kv, l.attn.n_head_kv);
        }
    }
    auto kv = std::make_unique<llama_kv_cache_view>(kv_layers, kv_kv, kv_dim, 16, 16, 1);
    kv->set_cache_type(model->kv_cache_type());

    CpuBackend backend;
    auto allocator = std::make_shared<CpuMemoryAllocator>();
    TransformerExecutor executor(graph, 16, kv->block_size(), &backend, allocator);
    executor.load_weights(*model);
    executor.attach_kv_cache(kv.get());

    llama_batch b = llama_batch::init(T, 1);
    for (int32_t i = 0; i < T; ++i)
        // All tokens flagged: the in-test reference compares all T position
        // rows, and prefill logits are compacted to flagged rows.
        b.add_token(toks[static_cast<size_t>(i)], i, 0, true);
    Tensor logits = executor.prefill(b);
    const int32_t n_vocab = model->n_vocab();
    const int64_t nv = static_cast<int64_t>(n_vocab);
    const int64_t n_rows = logits.shape().size() / nv;
    const float* data = static_cast<const float*>(logits.data_ptr());
    std::vector<float> out(static_cast<size_t>(T) * static_cast<size_t>(nv), 0.0f);
    std::memcpy(out.data(), data, static_cast<size_t>(T) * static_cast<size_t>(nv) * sizeof(float));
    (void)n_rows;
    return out;
}

// ── Concurrency harness (ADR 0018): multi-slot executor + row drivers ────
struct Qwen35Env {
    std::unique_ptr<llama_kv_cache_view> kv;  // declared first: outlives exec
    std::unique_ptr<TransformerExecutor> exec;
};

Qwen35Env make_qwen35_env(const std::shared_ptr<llama_model>& model, int32_t n_slots) {
    static CpuBackend backend;  // must outlive every executor
    ModelGraph graph = build_model_graph(*model);
    // KV geometry mirrors executor_forward: only the full-attention layers
    // (kv_slot >= 0) own cache rows.
    int32_t kv_layers = 0, kv_dim = 0, kv_kv = 0;
    for (const auto& l : graph.layers) {
        if (l.attn.kind == AttentionSpec::Kind::Softmax && l.attn.kv_slot >= 0) {
            kv_layers = std::max(kv_layers, l.attn.kv_slot + 1);
            kv_dim = std::max(kv_dim, l.attn.head_dim);
            kv_kv = std::max(kv_kv, l.attn.n_head_kv);
        }
    }
    Qwen35Env env;
    env.kv = std::make_unique<llama_kv_cache_view>(kv_layers, kv_kv, kv_dim, 16, 16,
                                                   n_slots);
    env.kv->set_cache_type(model->kv_cache_type());
    env.exec = std::make_unique<TransformerExecutor>(
        graph, 16, env.kv->block_size(), &backend,
        std::make_shared<CpuMemoryAllocator>());
    env.exec->load_weights(*model);
    env.exec->attach_kv_cache(env.kv.get());
    return env;
}

// Multi-slot batch drivers (mirror test_ssm.cpp's helpers): prefill all
// tokens at one slot, or decode a multi-row batch of (token, position, slot)
// rows. Returns the flattened [n_rows, kV] logits.
std::vector<float> prefill_rows(Qwen35Env& env, const std::vector<uint32_t>& toks,
                                int32_t slot) {
    llama_batch b = llama_batch::init(static_cast<int32_t>(toks.size()), 2);
    for (size_t i = 0; i < toks.size(); ++i)
        b.add_token(toks[i], static_cast<int32_t>(i), slot, true);
    Tensor out = env.exec->prefill(b);
    const float* p = static_cast<const float*>(out.data_ptr());
    return {p, p + out.shape().dims[0] * out.shape().dims[1]};
}

std::vector<float> decode_rows(
    Qwen35Env& env, const std::vector<std::tuple<uint32_t, int32_t, int32_t>>& rows) {
    llama_batch b = llama_batch::init(static_cast<int32_t>(rows.size()), 2);
    for (const auto& r : rows) {
        const auto& [tok, pos, slot] = r;
        b.add_token(tok, pos, slot, true);
    }
    Tensor out = env.exec->decode(b);
    const float* p = static_cast<const float*>(out.data_ptr());
    return {p, p + out.shape().dims[0] * out.shape().dims[1]};
}

}  // namespace

TEST(qwen35_builder_sanity) {
    auto model = make_qwen35_model();
    ModelGraph g = build_model_graph(*model);
    CHECK(g.qwen35.active);
    CHECK(g.qwen35.rope_dimension_count == kRot);
    CHECK(g.qwen35.full_attention_interval == 2);
    CHECK(g.qwen35.key_length == kHeadDim);
    CHECK(g.layers.size() == 2);

    const auto& L0 = g.layers[0];
    const auto& L1 = g.layers[1];
    CHECK(L0.attn.kind == AttentionSpec::Kind::Qwen35Recr);
    CHECK(L0.attn.recr_k_heads == kRecrKHeads);
    CHECK(L0.attn.recr_v_heads == kRecrVHeads);
    CHECK(L0.attn.recr_head_dim == kRecrHd);
    CHECK(L0.attn.recr_conv_k == kRecrConvK);
    CHECK(L0.attn.kv_slot == -1);
    CHECK(L0.rope.kind == RopeSpec::Kind::None);
    CHECK(L0.ffn.act == FFNSpec::Act::SwiGLU);

    CHECK(L1.attn.kind == AttentionSpec::Kind::Softmax);
    CHECK(L1.attn.fused_q_gate);
    CHECK(L1.attn.head_dim == kHeadDim);
    CHECK(L1.attn.kv_slot == 0);
    CHECK(L1.qk_norm.kind == NormKind::RMS);
    CHECK(L1.rope.n_rot == kRot);
    CHECK(L1.rope.neox_pairs);
    CHECK(L1.ffn.act == FFNSpec::Act::SwiGLU);
    std::cout << "  builder: recurrent=" << (L0.attn.kind == AttentionSpec::Kind::Qwen35Recr)
              << " full=" << (L1.attn.kind == AttentionSpec::Kind::Softmax) << std::endl;
}

TEST(qwen35_forward) {
    auto model = make_qwen35_model();
    const std::vector<uint32_t> toks = {1, 2, 3, 4};
    std::vector<float> ref = qwen35_reference(*model, toks);
    std::vector<float> exe = executor_forward(model, toks);

    CHECK(ref.size() == exe.size());
    double max_err = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        max_err = std::max(max_err, std::abs((double)exe[i] - (double)ref[i]));
    }
    std::cout << "  executor vs reference: max abs err " << max_err
              << " (logits rows " << ref.size() / static_cast<size_t>(model->n_vocab()) << ")" << std::endl;
    CHECK(max_err < 5e-3);
}

// ── Decode-after-prefill: the persistent recurrent state round trip ──────
TEST(qwen35_decode_continues_prefill) {
    auto model = make_qwen35_model();
    // Leg A: prefill all three at once; take the LAST row (position 2).
    std::vector<float> full = executor_forward(model, {1, 2, 3});
    const int64_t vocab = kV;
    std::vector<float> rowA(full.begin() + 2 * vocab, full.begin() + 3 * vocab);
    // Leg B: prefill two, decode the third (the SSM state must carry over).
    Qwen35Env env = make_qwen35_env(model, 1);
    prefill_rows(env, {1, 2}, 0);
    std::vector<float> rowB = decode_rows(env, {{3, 2, 0}});
    CHECK(rowB.size() == rowA.size());
    if (rowB.size() == rowA.size()) {
        double max_err = 0.0;
        for (size_t i = 0; i < rowB.size(); ++i)
            max_err = std::max(max_err,
                               std::abs(static_cast<double>(rowB[i]) -
                                        static_cast<double>(rowA[i])));
        std::cout << "  qwen35 decode-after-prefill max err: " << max_err << std::endl;
        // M==1 GEMV vs M>1 matmul accumulate differently — tight, not exact.
        CHECK(max_err < 1e-5);
    }
}

// ── Concurrency: two interleaved streams keep independent SSM state ───────
// The per-slot-state pattern (ADR 0018): B's pos-0 prefill on slot 1 must
// not wipe A's delta-rule state + conv tail, a mixed decode batch's rows
// must match the solo runs, and an out-of-range seq_id must be rejected
// loudly with state intact. Tolerances: 1e-5 single-row, 1e-4 mixed batch.
TEST(qwen35_two_streams_keep_independent_state) {
    auto model = make_qwen35_model();
    const std::vector<uint32_t> a = {1, 2, 3, 4};   // slot 0 timeline
    const std::vector<uint32_t> b = {0, 1, 2};      // slot 1 timeline
    const std::vector<uint32_t> a_dec = {5, 6, 7};  // positions 4, 5, 6
    const std::vector<uint32_t> b_dec = {3, 4};     // positions 3, 4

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
    Qwen35Env solo_a = make_qwen35_env(model, 1);
    prefill_rows(solo_a, a, 0);
    const std::vector<float> ref_a4 = decode_rows(solo_a, {{5, 4, 0}});
    const std::vector<float> ref_a5 = decode_rows(solo_a, {{6, 5, 0}});
    const std::vector<float> ref_a6 = decode_rows(solo_a, {{7, 6, 0}});
    Qwen35Env solo_b = make_qwen35_env(model, 1);
    prefill_rows(solo_b, b, 0);
    const std::vector<float> ref_b3 = decode_rows(solo_b, {{3, 3, 0}});
    const std::vector<float> ref_b4 = decode_rows(solo_b, {{4, 4, 0}});

    // Dual executor (2 slots), interleaved timeline.
    Qwen35Env dual = make_qwen35_env(model, 2);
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
        decode_rows(dual, {{7, 6, 0}, {3, 3, 1}});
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
        decode_rows(dual, {{5, 7, 2}});
    } catch (const std::runtime_error& e) {
        threw = true;
        std::string msg = e.what();
        CHECK(msg.find("out of range") != std::string::npos);
    }
    CHECK(threw);
    // State intact after the rejected batch: B continues correctly.
    const std::vector<float> got_b4 = decode_rows(dual, {{4, 4, 1}});
    err = max_diff(got_b4, ref_b4);
    std::cout << "  B@4 after rejected OOB batch vs solo: " << err << std::endl;
    CHECK(err < 1e-5);
}

TEST_MAIN()
