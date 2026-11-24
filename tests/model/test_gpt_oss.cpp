// Coverage:
//   gpt-oss (openai-moe) arch end-to-end: GQA + MoE (swiglu_oai, raw-logit
//   softmax gating), per-head attention sinks, period-2 sliding window (even
//   layers window / odd layers global), and RoPE — the full 2-layer forward
//   pass through the real builder + executor, checked against an in-test
//   reference that re-derives every step (embedding -> per-layer [attn_norm,
//   QKV+RoPE, windowed/sinked GQA attention, O-proj, residual, post_norm, MoE,
//   residual] -> final norm -> head) from the same weight tensors.
//   The builder selects the gpt-oss spec from the arch (no manual override).
//   CPU is the reference; Metal must match it.
// Run: ctest --output-on-failure -R gpt_oss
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

// ── Synthetic gpt-oss model ──────────────────────────────────────────────
// n_embd 8, n_vocab 16, 2 layers, GQA 4 heads : 2 kv heads, head_dim 4
// (q_dim 16 != n_embd, kv_dim 8 — the real gpt-oss topology), MoE 4 experts
// top-2 per-expert width 8, sliding window 4 (even layers). Standard RoPE.
const int32_t kE = 8;     // n_embd
const int32_t kV = 16;    // n_vocab
const int32_t kF = 8;     // per-expert FFN width
const int32_t kNE = 4;    // routed experts
const int32_t kTK = 2;    // top-k
const int32_t kH = 4;     // n_head
const int32_t kHKV = 2;   // n_head_kv
const int32_t kHD = 4;    // head_dim
const int32_t kQD = kH * kHD;    // q_dim 16
const int32_t kKVD = kHKV * kHD; // kv_dim 8
const int32_t kNL = 2;     // n_layer
const int32_t kSW = 4;     // sliding window (even layers)
const float kEps = 1e-6f;  // norm epsilon (matches the reference rms)

std::shared_ptr<llama_model> make_gptoss_full_model() {
    auto model = std::make_shared<llama_model>(llama_model_config{});
    std::mt19937 rng(20250807);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    auto rnd = [&](size_t n) {
        std::vector<float> v(n);
        for (auto& x : v) x = dist(rng);
        return v;
    };

    model->set_weight_data("token_embd", {kE, kV}, rnd(static_cast<size_t>(kE) * kV));
    model->set_weight_data("output", {kE, kV}, rnd(static_cast<size_t>(kE) * kV));
    model->set_weight_data("output_norm", {kE}, rnd(static_cast<size_t>(kE)));

    for (int i = 0; i < kNL; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        model->set_weight_data(p + "attn_norm", {kE}, rnd(static_cast<size_t>(kE)));
        model->set_weight_data(p + "attn_q", {kE, kQD},
                               rnd(static_cast<size_t>(kE) * kQD));
        model->set_weight_data(p + "attn_q.bias", {kQD},
                               rnd(static_cast<size_t>(kQD)));
        model->set_weight_data(p + "attn_k", {kE, kKVD},
                               rnd(static_cast<size_t>(kE) * kKVD));
        model->set_weight_data(p + "attn_k.bias", {kKVD},
                               rnd(static_cast<size_t>(kKVD)));
        model->set_weight_data(p + "attn_v", {kE, kKVD},
                               rnd(static_cast<size_t>(kE) * kKVD));
        model->set_weight_data(p + "attn_v.bias", {kKVD},
                               rnd(static_cast<size_t>(kKVD)));
        model->set_weight_data(p + "attn_sinks", {kH},
                               rnd(static_cast<size_t>(kH)));
        model->set_weight_data(p + "attn_output", {kQD, kE},
                               rnd(static_cast<size_t>(kQD) * kE));
        model->set_weight_data(p + "attn_output.bias", {kE},
                               rnd(static_cast<size_t>(kE)));
        // Pre-FFN norm is stored post_attention_norm (the builder maps it to
        // ffn_norm); the router + expert tensors carry biases (gpt-oss).
        model->set_weight_data(p + "post_attention_norm", {kE},
                               rnd(static_cast<size_t>(kE)));
        model->set_weight_data(p + "ffn_gate_inp", {kE, kNE},
                               rnd(static_cast<size_t>(kE) * kNE));
        model->set_weight_data(p + "ffn_gate_inp_b", {kNE},
                               rnd(static_cast<size_t>(kNE)));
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
    }

    llama_model_meta meta;
    meta.arch_id = llama_arch::GPT_OSS;
    meta.n_vocab = kV;
    meta.n_embd = kE;
    meta.n_layer = kNL;
    meta.n_head = kH;
    meta.n_head_kv = kHKV;
    meta.n_ff = kF;
    meta.expert_used_count = kTK;
    meta.sliding_window = kSW;
    meta.norm_eps = kEps;
    meta.freq_base = 10000.0f;  // Standard RoPE (no scaling)
    model->set_meta(meta);
    return model;
}

// Run the gpt-oss model through the real builder (no manual override — the
// arch drives the spec) + executor. Returns the full [n_tokens, n_vocab]
// logits. backend/allocator let the same path run on CPU and Metal.
std::vector<float> run_gptoss(IBackend* backend, IMemoryAllocator* backend_alloc,
                              const std::shared_ptr<llama_model>& model,
                              const std::vector<uint32_t>& toks) {
    ModelGraph graph = build_model_graph(*model);
    if (graph.layers.empty()) throw std::runtime_error("empty graph");
    auto kv = std::make_unique<llama_kv_cache_view>(
        static_cast<int32_t>(graph.layers.size()) * graph.loop_factor,
        graph.layers[0].attn.n_head_kv, graph.layers[0].attn.head_dim, 64, 16, 1);
    std::shared_ptr<IMemoryAllocator> allocator;
    if (backend_alloc) {
        allocator = std::shared_ptr<IMemoryAllocator>(backend_alloc, [](IMemoryAllocator*) {});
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

// ── Reference (independent re-derivation of the whole stack) ────────────
// GGUF tensors are innermost-first: shape {A,B} element (a,b) at b*A+a;
// shape {A,B,C} element (a,b,c) at (b*A+a)*C+c.

static float swiglu_oai_f(float gate, float up) {
    const float alpha = 1.702f, limit = 7.0f;
    const float x = std::min(gate, limit);
    const float u = std::clamp(up, -limit, limit);
    return (x / (1.0f + std::exp(-alpha * x))) * (u + 1.0f);
}

// RMSNorm row (the backend kernel's math): x / sqrt(mean(x^2) + eps) * gamma.
static void rms_row(const float* x, const float* gamma, float* out) {
    double ss = 0.0;
    for (int d = 0; d < kE; ++d) ss += static_cast<double>(x[d]) * static_cast<double>(x[d]);
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / kE) + kEps);
    for (int d = 0; d < kE; ++d) out[d] = x[d] * inv * gamma[d];
}

// Consecutive-pair RoPE over one kHD-wide head (matches the executor's
// apply_rope: dim 2d pairs with 2d+1, angle = pos * base^(-2d/kHD)).
static void rope_head(float* h, float pos) {
    for (int d = 0; d < kHD / 2; ++d) {
        const float freq = std::pow(10000.0f,
                                    -2.0f * static_cast<float>(d) / static_cast<float>(kHD));
        const float angle = pos * freq;
        const float c = std::cos(angle), s = std::sin(angle);
        const float h0 = h[2 * d], h1 = h[2 * d + 1];
        h[2 * d] = h0 * c - h1 * s;
        h[2 * d + 1] = h1 * c + h0 * s;
    }
}

// Causal GQA attention with sliding window + per-head sinks — the exact
// max -> sum -> weighted-V order and sink seeding from the flash kernel
// (tests/backend/test_flash_window_sinks.cpp). q is [seq][kH][kHD];
// k/v are [seq][kHKV][kHD].
static std::vector<float> ref_attention(const std::vector<float>& q, const std::vector<float>& k,
                                        const std::vector<float>& v, int seq, int64_t window,
                                        const float* sinks) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(kHD));
    std::vector<float> out(static_cast<size_t>(seq) * kQD, 0.0f);
    for (int i = 0; i < seq; ++i) {
        const int q_pos = i;
        for (int h = 0; h < kH; ++h) {
            const int kv = (h * kHKV) / kH;
            const float* qr = &q[static_cast<size_t>(i * kQD + h * kHD)];
            float m = sinks[h];
            for (int j = 0; j < seq; ++j) {
                if (j > q_pos) continue;
                if (window > 0 && j < q_pos - window + 1) continue;
                const float* kr = &k[static_cast<size_t>(j * kKVD + kv * kHD)];
                float s = 0.0f;
                for (int d = 0; d < kHD; ++d) s += qr[d] * kr[d];
                if (s * scale > m) m = s * scale;
            }
            float sum = std::exp(sinks[h] - m);
            for (int j = 0; j < seq; ++j) {
                if (j > q_pos) continue;
                if (window > 0 && j < q_pos - window + 1) continue;
                const float* kr = &k[static_cast<size_t>(j * kKVD + kv * kHD)];
                float s = 0.0f;
                for (int d = 0; d < kHD; ++d) s += qr[d] * kr[d];
                sum += std::exp(s * scale - m);
            }
            float* orow = &out[static_cast<size_t>(i * kQD + h * kHD)];
            for (int j = 0; j < seq; ++j) {
                if (j > q_pos) continue;
                if (window > 0 && j < q_pos - window + 1) continue;
                const float* kr = &k[static_cast<size_t>(j * kKVD + kv * kHD)];
                const float* vr = &v[static_cast<size_t>(j * kKVD + kv * kHD)];
                float s = 0.0f;
                for (int d = 0; d < kHD; ++d) s += qr[d] * kr[d];
                const float w = std::exp(s * scale - m) / sum;
                for (int d = 0; d < kHD; ++d) orow[d] += w * vr[d];
            }
        }
    }
    return out;
}

// One routed expert (SwiGLU-OAI with per-expert gate/up/down biases). Expert
// tensors are innermost-first {K, N, E}: expert e is a contiguous [N, K] block
// at offset e*K*N; gate/up bias [N, E] (expert e at e*kF), down bias [kE, E]
// (expert e at e*kE).
static void expert_out(const float* h, int32_t e, const float* gate_e, const float* up_e,
                       const float* down_e, const float* gate_b, const float* up_b,
                       const float* down_b, float* o) {
    const size_t base = static_cast<size_t>(e) * kE * kF;
    float hh[kF];
    for (int i = 0; i < kF; ++i) {
        float ag = 0.0f, au = 0.0f;
        for (int d = 0; d < kE; ++d) {
            const size_t idx = base + static_cast<size_t>(i) * kE + static_cast<size_t>(d);
            ag += gate_e[idx] * h[d];
            au += up_e[idx] * h[d];
        }
        hh[i] = swiglu_oai_f(ag + gate_b[static_cast<size_t>(e) * kF + static_cast<size_t>(i)],
                             au + up_b[static_cast<size_t>(e) * kF + static_cast<size_t>(i)]);
    }
    for (int d = 0; d < kE; ++d) {
        float acc = 0.0f;
        for (int i = 0; i < kF; ++i)
            acc += down_e[base + static_cast<size_t>(d) * kF + static_cast<size_t>(i)] * hh[i];
        o[d] = acc + down_b[static_cast<size_t>(e) * kE + static_cast<size_t>(d)];
    }
}

std::vector<float> gptoss_full_reference(const llama_model& m, const std::vector<uint32_t>& toks,
                                         std::vector<std::vector<int32_t>>* selected = nullptr) {
    const auto* emb = m.get_weight_data("token_embd");
    const auto* head = m.get_weight_data("output");
    const auto* out_norm = m.get_weight_data("output_norm");
    if (!emb || !head || !out_norm) throw std::runtime_error("reference: missing top-level");

    const size_t T = toks.size();
    std::vector<float> resid(T * kE);
    for (size_t t = 0; t < T; ++t)
        for (int d = 0; d < kE; ++d)
            resid[t * kE + static_cast<size_t>(d)] =
                emb->data()[static_cast<size_t>(toks[t]) * kE + static_cast<size_t>(d)];

    std::vector<std::vector<int32_t>> sel;
    for (int i = 0; i < kNL; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        const auto* attn_norm = m.get_weight_data(p + "attn_norm");
        const auto* wq = m.get_weight_data(p + "attn_q");
        const auto* bq = m.get_weight_data(p + "attn_q.bias");
        const auto* wk = m.get_weight_data(p + "attn_k");
        const auto* bk = m.get_weight_data(p + "attn_k.bias");
        const auto* wv = m.get_weight_data(p + "attn_v");
        const auto* bv = m.get_weight_data(p + "attn_v.bias");
        const auto* sinks = m.get_weight_data(p + "attn_sinks");
        const auto* wo = m.get_weight_data(p + "attn_output");
        const auto* bo = m.get_weight_data(p + "attn_output.bias");
        const auto* post_norm = m.get_weight_data(p + "post_attention_norm");
        const auto* router = m.get_weight_data(p + "ffn_gate_inp");
        const auto* router_b = m.get_weight_data(p + "ffn_gate_inp_b");
        const auto* gate_e = m.get_weight_data(p + "ffn_gate_exps");
        const auto* gate_b = m.get_weight_data(p + "ffn_gate_exps_b");
        const auto* up_e = m.get_weight_data(p + "ffn_up_exps");
        const auto* up_b = m.get_weight_data(p + "ffn_up_exps_b");
        const auto* down_e = m.get_weight_data(p + "ffn_down_exps");
        const auto* down_b = m.get_weight_data(p + "ffn_down_exps_b");
        if (!attn_norm || !wq || !bq || !wk || !bk || !wv || !bv || !sinks || !wo || !bo ||
            !post_norm || !router || !router_b || !gate_e || !gate_b || !up_e || !up_b ||
            !down_e || !down_b) {
            throw std::runtime_error("gptoss reference: missing layer " + p);
        }
        const int64_t window = (i % 2 == 0) ? kSW : 0;  // even=window, odd=global

        // 1. attn_norm (RMS) per token.
        std::vector<float> h(T * kE);
        for (size_t t = 0; t < T; ++t)
            rms_row(&resid[t * kE], attn_norm->data(), &h[t * kE]);

        // 2. QKV projections + bias per token (q is q_dim, k/v are kv_dim).
        std::vector<float> qf(T * kQD), kf(T * kKVD), vf(T * kKVD);
        for (size_t t = 0; t < T; ++t) {
            const float* ht = &h[t * kE];
            for (int o = 0; o < kQD; ++o) {
                float acc = bq->data()[o];
                for (int d = 0; d < kE; ++d)
                    acc += wq->data()[static_cast<size_t>(o) * kE + static_cast<size_t>(d)] * ht[d];
                qf[t * kQD + static_cast<size_t>(o)] = acc;
            }
            for (int o = 0; o < kKVD; ++o) {
                float ak = bk->data()[o], av = bv->data()[o];
                for (int d = 0; d < kE; ++d) {
                    ak += wk->data()[static_cast<size_t>(o) * kE + static_cast<size_t>(d)] * ht[d];
                    av += wv->data()[static_cast<size_t>(o) * kE + static_cast<size_t>(d)] * ht[d];
                }
                kf[t * kKVD + static_cast<size_t>(o)] = ak;
                vf[t * kKVD + static_cast<size_t>(o)] = av;
            }
        }
        // 3. RoPE on q and k (position = token index in this prefill).
        for (size_t t = 0; t < T; ++t) {
            const float pos = static_cast<float>(t);
            for (int hh = 0; hh < kH; ++hh)
                rope_head(&qf[t * kQD + static_cast<size_t>(hh) * kHD], pos);
            for (int kh = 0; kh < kHKV; ++kh)
                rope_head(&kf[t * kKVD + static_cast<size_t>(kh) * kHD], pos);
        }
        // 4. Windowed + sinked causal GQA attention over the sequence.
        std::vector<float> aflat = ref_attention(qf, kf, vf, static_cast<int>(T), window, sinks->data());
        // 5. O projection + bias, residual add.
        for (size_t t = 0; t < T; ++t) {
            const float* at = &aflat[t * kQD];
            for (int o = 0; o < kE; ++o) {
                float acc = bo->data()[o];
                for (int d = 0; d < kQD; ++d)
                    acc += wo->data()[static_cast<size_t>(o) * kQD + static_cast<size_t>(d)] * at[d];
                resid[t * kE + static_cast<size_t>(o)] += acc;
            }
        }
        // 6. post_attention_norm (RMS) + MoE (swiglu_oai, softmax gating, biases).
        for (size_t t = 0; t < T; ++t) {
            rms_row(&resid[t * kE], post_norm->data(), &h[t * kE]);
            const float* ht = &h[t * kE];
            // Router: raw logit + bias, top-k (score desc, tie -> lower index),
            // softmax over the selected logits.
            std::vector<std::pair<float, int32_t>> s(kNE);
            for (int e = 0; e < kNE; ++e) {
                float acc = router_b->data()[e];
                for (int d = 0; d < kE; ++d)
                    acc += router->data()[static_cast<size_t>(e) * kE + static_cast<size_t>(d)] * ht[d];
                s[static_cast<size_t>(e)] = {acc, e};
            }
            std::sort(s.begin(), s.end(), [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });
            const float max_l = s[0].first;
            float sum = 0.0f;
            for (int i = 0; i < kTK; ++i) sum += std::exp(s[static_cast<size_t>(i)].first - max_l);
            for (int i = 0; i < kTK; ++i)
                s[static_cast<size_t>(i)].first = std::exp(s[static_cast<size_t>(i)].first - max_l) / sum;
            if (selected) sel.push_back({s[0].second, s[1].second});

            float o0[kE], o1[kE];
            expert_out(ht, s[0].second, gate_e->data(), up_e->data(), down_e->data(),
                       gate_b->data(), up_b->data(), down_b->data(), o0);
            expert_out(ht, s[1].second, gate_e->data(), up_e->data(), down_e->data(),
                       gate_b->data(), up_b->data(), down_b->data(), o1);
            for (int d = 0; d < kE; ++d)
                resid[t * kE + static_cast<size_t>(d)] +=
                    s[0].first * o0[d] + s[1].first * o1[d];
        }
    }

    // Final RMSNorm (no mean-centering) * output_norm, then the head.
    std::vector<float> logits(T * kV);
    for (size_t t = 0; t < T; ++t) {
        float y[kE];
        rms_row(&resid[t * kE], out_norm->data(), y);
        for (int v = 0; v < kV; ++v) {
            float acc = 0.0f;
            for (int d = 0; d < kE; ++d)
                acc += y[d] * head->data()[static_cast<size_t>(v) * kE + static_cast<size_t>(d)];
            logits[t * kV + static_cast<size_t>(v)] = acc;
        }
    }
    if (selected) *selected = std::move(sel);
    return logits;
}

}  // namespace

// ── Executor vs reference: full 2-layer gpt-oss forward (CPU) ───────────
TEST(gpt_oss_e2e_matches_reference) {
    auto model = make_gptoss_full_model();

    // 6-token prefill (M > 1): exercises the sliding window (even layer:
    // queries attend to only the last 4 keys) and multi-key causal attention.
    const std::vector<uint32_t> toks6 = {1, 2, 3, 4, 5, 6};
    CpuBackend cpu;
    std::vector<float> got = run_gptoss(&cpu, cpu.allocator(), model, toks6);
    std::vector<std::vector<int32_t>> sel;
    std::vector<float> want = gptoss_full_reference(*model, toks6, &sel);
    CHECK(got.size() == want.size());
    if (got.size() == want.size()) {
        double max_err = 0.0;
        for (size_t i = 0; i < got.size(); ++i)
            max_err = std::max(max_err, std::abs(static_cast<double>(got[i]) -
                                                 static_cast<double>(want[i])));
        std::cout << "  gpt-oss 6-token CPU max err vs reference: " << max_err << std::endl;
        CHECK(max_err < 1e-4);
    }
    // The random router must have exercised more than one expert.
    std::set<int32_t> used;
    for (const auto& row : sel) for (int e : row) used.insert(e);
    std::cout << "  gpt-oss distinct experts used: " << used.size() << std::endl;
    CHECK(used.size() >= 3);

    // Single token (M == 1 path; window=4 > 1 key so only the self-key + sink).
    const std::vector<uint32_t> toks1 = {7};
    got = run_gptoss(&cpu, cpu.allocator(), model, toks1);
    want = gptoss_full_reference(*model, toks1);
    CHECK(got.size() == want.size());
    if (got.size() == want.size()) {
        double max_err = 0.0;
        for (size_t i = 0; i < got.size(); ++i)
            max_err = std::max(max_err, std::abs(static_cast<double>(got[i]) -
                                                 static_cast<double>(want[i])));
        std::cout << "  gpt-oss 1-token CPU max err vs reference: " << max_err << std::endl;
        CHECK(max_err < 1e-4);
    }
}

#ifdef HAVE_METAL
// ── CPU<->Metal parity over the full gpt-oss forward ────────────────────
TEST(gpt_oss_e2e_metal_parity) {
    if (!MetalBackend::is_available()) {
        std::cout << "  gpt-oss metal SKIP (not available)" << std::endl;
        return;
    }
    auto model = make_gptoss_full_model();
    const std::vector<uint32_t> toks6 = {1, 2, 3, 4, 5, 6};
    std::vector<float> want = gptoss_full_reference(*model, toks6);
    CpuBackend cpu;
    std::vector<float> got_cpu = run_gptoss(&cpu, cpu.allocator(), model, toks6);
    MetalBackend metal;
    std::vector<float> got_metal = run_gptoss(&metal, metal.allocator(), model, toks6);
    CHECK(got_cpu.size() == want.size() && got_metal.size() == want.size());
    if (got_cpu.size() == want.size() && got_metal.size() == want.size()) {
        double merr = 0.0, par = 0.0;
        for (size_t i = 0; i < want.size(); ++i) {
            merr = std::max(merr, std::abs(static_cast<double>(got_metal[i]) -
                                           static_cast<double>(want[i])));
            par = std::max(par, std::abs(static_cast<double>(got_metal[i]) -
                                         static_cast<double>(got_cpu[i])));
        }
        std::cout << "  gpt-oss 6-token Metal max_err=" << merr
                  << " cpu<->metal=" << par << std::endl;
        CHECK(merr < 1e-4);
        CHECK(par < 1e-4);
    }
}
#endif

TEST_MAIN();
