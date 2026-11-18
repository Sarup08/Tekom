// Coverage:
//   MLA (multi-head latent attention, M6 deepseek2): q/kv_a projections,
//   strided latent RMSNorm (attn_kv_a_norm), kv_b expansion, RoPE on the
//   rope tails only (shared k-rope rotated once per token), K=[k_nope|k_rope]
//   / V=[v|0] assembly, flash over head_dim with the d_qk scaling, the
//   v_dim slice, O projection — through the real builder + CPU executor,
//   checked against an independent in-test reference that re-derives every
//   step from the same weight tensors.
//   A third test checks the KV-cache round trip: decode-after-prefill must
//   equal the full-prefill logits (the paged cache stores MLA's padded
//   192-style rows exactly in FP32).
//   The FFN is plain dense SwiGLU (the MoE stage is covered by
//   test_moe_ffn); this test isolates the attention sublayer.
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

// ── Synthetic MLA model (GGUF tensor names) ─────────────────────────────
// n_embd 16, n_vocab 32, 1 layer. MLA: 2 heads, qk_nope 8 + qk_rope 4
// (= head_dim 12), v_dim 8, kv_lora 8. Weight shapes (innermost-first):
//   attn_q {16, 24}  [embd, heads*(nope+rope)]
//   attn_kv_a_mqa {16, 12} [embd, kv_lora+rope]
//   attn_kv_a_norm {8}     latent gamma
//   attn_kv_b {8, 32}  [kv_lora, heads*(nope+v)]
//   attn_output {16, 16} [heads*v, embd]
const int32_t kE = 16;      // n_embd
const int32_t kV = 32;      // n_vocab
const int32_t kH = 2;       // n_head
const int32_t kNope = 8;    // qk_nope_dim
const int32_t kRope = 4;    // qk_rope_dim
const int32_t kHD = kNope + kRope;  // head_dim (q/k width, KV cache dim)
const int32_t kVD = 8;      // v_dim
const int32_t kLA = 8;      // kv_lora_rank
const int32_t kFF = 32;     // dense FFN width
const float kEps = 1e-6f;   // matches IBackend::dispatch_rms_norm{,_with_weights}
const float kBase = 10000.0f;  // llama_model_meta::freq_base default

std::shared_ptr<llama_model> make_mla_model() {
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
    model->set_weight_data(p + "attn_norm", {kE}, rnd(static_cast<size_t>(kE)));
    model->set_weight_data(p + "attn_q", {kE, kH * kHD},
                           rnd(static_cast<size_t>(kE) * kH * kHD));
    model->set_weight_data(p + "attn_kv_a_mqa", {kE, kLA + kRope},
                           rnd(static_cast<size_t>(kE) * (kLA + kRope)));
    model->set_weight_data(p + "attn_kv_a_norm", {kLA}, rnd(static_cast<size_t>(kLA)));
    model->set_weight_data(p + "attn_kv_b", {kLA, kH * (kNope + kVD)},
                           rnd(static_cast<size_t>(kLA) * kH * (kNope + kVD)));
    model->set_weight_data(p + "attn_output", {kH * kVD, kE},
                           rnd(static_cast<size_t>(kH * kVD) * kE));

    model->set_weight_data(p + "ffn_norm", {kE}, rnd(static_cast<size_t>(kE)));
    model->set_weight_data(p + "ffn_gate", {kE, kFF}, rnd(static_cast<size_t>(kE) * kFF));
    model->set_weight_data(p + "ffn_up", {kE, kFF}, rnd(static_cast<size_t>(kE) * kFF));
    model->set_weight_data(p + "ffn_down", {kFF, kE}, rnd(static_cast<size_t>(kFF) * kE));

    llama_model_meta meta;
    meta.n_vocab = kV;
    meta.n_embd = kE;
    meta.n_layer = 1;
    meta.n_head = kH;
    meta.n_head_kv = kH;
    meta.n_ff = kFF;
    model->set_meta(meta);
    return model;
}

// Prefills the tokens and returns the full [n_tokens, n_vocab] logits.
std::vector<float> run_mla(const std::shared_ptr<llama_model>& model,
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

// Prefills `pre` tokens, then decodes the tokens of `dec` one by one on the
// same executor (KV cache carries the prefix). Returns the decoded rows.
std::vector<float> run_mla_decode(const std::shared_ptr<llama_model>& model,
                                  const std::vector<uint32_t>& pre,
                                  const std::vector<uint32_t>& dec) {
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

    llama_batch b = llama_batch::init(static_cast<int32_t>(pre.size()), 1);
    for (size_t i = 0; i < pre.size(); ++i) {
        b.add_token(pre[i], static_cast<int32_t>(i), 0, i + 1 == pre.size());
    }
    executor.prefill(b);

    std::vector<float> out;
    int32_t pos = static_cast<int32_t>(pre.size());
    for (uint32_t tok : dec) {
        llama_batch d = llama_batch::init(1, 1);
        d.add_token(tok, pos++, 0, true);
        Tensor dl = executor.decode(d);
        const float* p = static_cast<const float*>(dl.data_ptr());
        const int64_t n = dl.shape().size();
        out.insert(out.end(), p, p + n);
    }
    return out;
}

// ── Reference (independent re-derivation of the same math) ──────────────
// GGUF tensors are innermost-first: shape {A,B} element (a,b) at b*A+a.

float sigmoid_f(float x) { return 1.0f / (1.0f + std::exp(-x)); }

// rmsnorm row with learned gamma (the backend kernel's math).
void rms_w(const float* x, const float* gamma, float* out, int32_t n, float eps) {
    double ss = 0.0;
    for (int d = 0; d < n; ++d) {
        ss += static_cast<double>(x[d]) * static_cast<double>(x[d]);
    }
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / n) + eps);
    for (int d = 0; d < n; ++d) out[d] = x[d] * inv * gamma[d];
}

// y = x @ W^T, W shape {K, N} innermost-first (element (k,n) at n*K+k).
void gemm_row(const float* x, const float* w, int32_t K, int32_t N, float* y) {
    for (int n = 0; n < N; ++n) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
            acc += x[k] * w[static_cast<size_t>(n) * static_cast<size_t>(K) +
                            static_cast<size_t>(k)];
        }
        y[n] = acc;
    }
}

std::vector<float> mla_reference(const llama_model& m,
                                 const std::vector<uint32_t>& toks) {
    const auto* emb = m.get_weight_data("token_embd");
    const auto* head = m.get_weight_data("output");
    const auto* out_norm = m.get_weight_data("output_norm");
    const auto* attn_norm = m.get_weight_data("blk.0.attn_norm");
    const auto* wq = m.get_weight_data("blk.0.attn_q");
    const auto* wka = m.get_weight_data("blk.0.attn_kv_a_mqa");
    const auto* kva_norm = m.get_weight_data("blk.0.attn_kv_a_norm");
    const auto* wkb = m.get_weight_data("blk.0.attn_kv_b");
    const auto* wo = m.get_weight_data("blk.0.attn_output");
    const auto* ffn_norm = m.get_weight_data("blk.0.ffn_norm");
    const auto* wgate = m.get_weight_data("blk.0.ffn_gate");
    const auto* wup = m.get_weight_data("blk.0.ffn_up");
    const auto* wdown = m.get_weight_data("blk.0.ffn_down");
    if (!emb || !head || !out_norm || !attn_norm || !wq || !wka || !kva_norm ||
        !wkb || !wo || !ffn_norm || !wgate || !wup || !wdown) {
        throw std::runtime_error("reference: missing weight data");
    }

    // RoPE freqs for the rope space: standard path (no YaRN in the synthetic
    // meta), freqs[d] = base^(-2d/rope_dim) * scale(1.0), mscale 1.0 —
    // exactly build_rope_freqs' non-YaRN branch.
    float freqs[kRope / 2];
    for (int d = 0; d < kRope / 2; ++d) {
        freqs[d] = std::pow(kBase, -2.0f * static_cast<float>(d) / static_cast<float>(kRope));
    }

    // Per-token attention inputs, accumulated across the causal prefix.
    const size_t T = toks.size();
    std::vector<float> logits(T * kV);
    // K[t][h][kHD], V[t][h][kHD] (V padded: last kHD-kVD zero).
    std::vector<float> K(T * kH * kHD), V(T * kH * kHD);
    for (size_t t = 0; t < T; ++t) {
        const float* x1 = emb->data() + static_cast<size_t>(toks[t]) * kE;

        // Attention sublayer.
        float h[kE];
        rms_w(x1, attn_norm->data(), h, kE, kEps);
        float q[kH * kHD];
        gemm_row(h, wq->data(), kE, kH * kHD, q);
        float kva[kLA + kRope];
        gemm_row(h, wka->data(), kE, kLA + kRope, kva);
        float lat[kLA];
        rms_w(kva, kva_norm->data(), lat, kLA, kEps);
        float kvb[kH * (kNope + kVD)];
        gemm_row(lat, wkb->data(), kLA, kH * (kNope + kVD), kvb);

        const float pos = static_cast<float>(t);
        // Shared k-rope rotates ONCE per token.
        for (int d = 0; d < kRope / 2; ++d) {
            const float a = pos * freqs[d];
            const float c = std::cos(a), s = std::sin(a);
            float k0 = kva[kLA + 2 * d], k1 = kva[kLA + 2 * d + 1];
            kva[kLA + 2 * d]     = k0 * c - k1 * s;
            kva[kLA + 2 * d + 1] = k1 * c + k0 * s;
        }
        // Q rope tails (per head).
        for (int hi = 0; hi < kH; ++hi) {
            for (int d = 0; d < kRope / 2; ++d) {
                const float a = pos * freqs[d];
                const float c = std::cos(a), s = std::sin(a);
                float q0 = q[hi * kHD + kNope + 2 * d];
                float q1 = q[hi * kHD + kNope + 2 * d + 1];
                q[hi * kHD + kNope + 2 * d]     = q0 * c - q1 * s;
                q[hi * kHD + kNope + 2 * d + 1] = q1 * c + q0 * s;
            }
        }
        // Assemble K = [k_nope | k_rope(shared)], V = [v | 0].
        for (int hi = 0; hi < kH; ++hi) {
            float* krow = K.data() + (t * static_cast<size_t>(kH) + static_cast<size_t>(hi)) *
                          static_cast<size_t>(kHD);
            std::memcpy(krow, kvb + hi * kNope, static_cast<size_t>(kNope) * sizeof(float));
            std::memcpy(krow + kNope, kva + kLA, static_cast<size_t>(kRope) * sizeof(float));
            float* vrow = V.data() + (t * static_cast<size_t>(kH) + static_cast<size_t>(hi)) *
                           static_cast<size_t>(kHD);
            std::memcpy(vrow, kvb + kH * kNope + hi * kVD,
                        static_cast<size_t>(kVD) * sizeof(float));
            std::memset(vrow + kVD, 0, static_cast<size_t>(kHD - kVD) * sizeof(float));
        }

        // Causal attention, scale 1/sqrt(head_dim) — the d_qk scaling.
        float attn_out[kH * kVD];
        for (int hi = 0; hi < kH; ++hi) {
            const float* qrow = q + hi * kHD;
            const float scale = 1.0f / std::sqrt(static_cast<float>(kHD));
            float max_s = -1e30f;
            std::vector<float> scores(t + 1);  // causal keys k = 0..t inclusive
            for (size_t k = 0; k <= t; ++k) {
                const float* krow =
                    K.data() + (k * static_cast<size_t>(kH) + static_cast<size_t>(hi)) *
                               static_cast<size_t>(kHD);
                float dot = 0.0f;
                for (int j = 0; j < kHD; ++j) dot += qrow[j] * krow[j];
                scores[k] = dot * scale;
                max_s = std::max(max_s, scores[k]);
            }
            float z = 0.0f;
            for (size_t k = 0; k <= t; ++k) {
                scores[k] = std::exp(scores[k] - max_s);
                z += scores[k];
            }
            for (int j = 0; j < kVD; ++j) {
                float acc = 0.0f;
                for (size_t k = 0; k <= t; ++k) {
                    const float* vrow =
                        V.data() + (k * static_cast<size_t>(kH) + static_cast<size_t>(hi)) *
                                   static_cast<size_t>(kHD);
                    acc += (scores[k] / z) * vrow[j];
                }
                attn_out[hi * kVD + j] = acc;
            }
        }
        // O projection + residual.
        float x2[kE];
        for (int o = 0; o < kE; ++o) {
            float acc = 0.0f;
            for (int d = 0; d < kH * kVD; ++d) {
                acc += attn_out[d] *
                       wo->data()[static_cast<size_t>(o) * static_cast<size_t>(kE) +
                                  static_cast<size_t>(d)];
            }
            x2[o] = x1[o] + acc;
        }

        // Dense SwiGLU FFN.
        float h2[kE];
        rms_w(x2, ffn_norm->data(), h2, kE, kEps);
        float gate[kFF], up[kFF];
        gemm_row(h2, wgate->data(), kE, kFF, gate);
        gemm_row(h2, wup->data(), kE, kFF, up);
        float x3[kE];
        for (int o = 0; o < kE; ++o) {
            float acc = 0.0f;
            for (int i = 0; i < kFF; ++i) {
                acc += (gate[i] * sigmoid_f(gate[i]) * up[i]) *
                       wdown->data()[static_cast<size_t>(o) * static_cast<size_t>(kFF) +
                                     static_cast<size_t>(i)];
            }
            x3[o] = x2[o] + acc;
        }

        // Final RMS (no weights) * output_norm, then the head.
        double ss = 0.0;
        for (int d = 0; d < kE; ++d) ss += static_cast<double>(x3[d]) * static_cast<double>(x3[d]);
        const float inv = 1.0f / std::sqrt(static_cast<float>(ss / kE) + kEps);
        for (int v = 0; v < kV; ++v) {
            float acc = 0.0f;
            for (int d = 0; d < kE; ++d) {
                acc += (x3[d] * inv * out_norm->data()[d]) *
                       head->data()[static_cast<size_t>(v) * static_cast<size_t>(kE) +
                                    static_cast<size_t>(d)];
            }
            logits[t * static_cast<size_t>(kV) + static_cast<size_t>(v)] = acc;
        }
    }
    return logits;
}

}  // namespace

// ── Builder: MLA spec detected from the latent KV tensor ────────────────
TEST(mla_builder_spec) {
    auto model = make_mla_model();
    ModelGraph graph = build_model_graph(*model);
    const auto& attn = graph.layers[0].attn;
    CHECK(attn.kind == AttentionSpec::Kind::Mla);
    CHECK(attn.n_head == kH);
    CHECK(attn.n_head_kv == kH);       // k_nope/v are per head
    CHECK(attn.head_dim == kHD);       // q/k width = KV cache + flash dim
    CHECK(attn.qk_nope_dim == kNope);
    CHECK(attn.qk_rope_dim == kRope);
    CHECK(attn.v_dim == kVD);
    CHECK(attn.kv_lora_rank == kLA);
    CHECK(!attn.gate && !attn.qkv_fused && attn.causal);
    // Dense FFN is untouched by the MLA branch.
    CHECK(graph.layers[0].ffn.kind == FFNSpec::Kind::Dense);
    CHECK(graph.layers[0].ffn.n_ff == kFF);
}

// ── Executor vs reference: full MLA forward (M>1 and M==1) ──────────────
TEST(mla_matches_reference) {
    auto model = make_mla_model();

    const std::vector<uint32_t> toks3 = {1, 2, 3};
    std::vector<float> got = run_mla(model, toks3);
    std::vector<float> want = mla_reference(*model, toks3);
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

    const std::vector<uint32_t> toks1 = {7};
    got = run_mla(model, toks1);
    want = mla_reference(*model, toks1);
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

// ── KV-cache round trip: decode-after-prefill == full prefill ───────────
TEST(mla_decode_matches_prefill) {
    auto model = make_mla_model();
    const std::vector<uint32_t> all = {1, 2, 3};
    const std::vector<uint32_t> pre = {1, 2};
    const std::vector<uint32_t> dec = {3};

    std::vector<float> full = run_mla(model, all);
    std::vector<float> dec_rows = run_mla_decode(model, pre, dec);
    CHECK(dec_rows.size() == kV);
    if (dec_rows.size() == kV) {
        double max_err = 0.0;
        for (int v = 0; v < kV; ++v) {
            max_err = std::max(
                max_err, std::abs(static_cast<double>(dec_rows[static_cast<size_t>(v)]) -
                                  static_cast<double>(full[static_cast<size_t>(2 * kV + v)])));
        }
        std::cout << "  decode vs prefill (token 2) max err: " << max_err << std::endl;
        CHECK(max_err < 1e-4);
    }
}

TEST_MAIN();
