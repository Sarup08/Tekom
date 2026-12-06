// Coverage:
//   qwen4exp (arch "qwen4exp"): HyperConnections wide residual + gated
//   delta-net SSM (sigmoid gate) + fused Q+gate full attention + MoE with
//   sigmoid-gated shared expert + PLE engram. This test verifies the builder
//   + executor run a synthetic qwen4 model end-to-end (prefill produces
//   finite, non-zero logits) without throwing.
//   QSA (sparse attention) system checks: a top_k >= context QSA run must
//   reproduce the DENSE logits exactly (the dense run is the equivalence
//   reference — every token keeps exactly its causal cells); with zeroed
//   indexer projections every score is 0 -> ties break to the lower pool ->
//   the selection is pure geometry, pinned row by row (pool completion
//   timing, the tail, the tie rule) against the dense run, including one
//   decode step through the masked path.
// Run: ctest --output-on-failure
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "tekom/core/tensor.h"
#include "tekom/model/llama_model.h"
#include "tekom/model/model_graph_builder.h"
#include "tekom/runtime/transformer_executor.h"
#include "tekom/core/log.h"
#include "tekom/backend/cpu/cpu_backend.h"
#include "tekom/backend/cpu/cpu_allocator.h"
#include "tekom/test/test_common.h"

using namespace tekom;

namespace {

// ── Synthetic qwen4 model (2 layers: i=0 SSM, i=1 full-attn) ─────────────
// n_embd=8, hc=2, hc_lr=4, n_head=2, n_head_kv=1, head_dim=4, n_vocab=8,
// 2 layers, MoE 4 experts top-2 + shared width 4, SSM k_heads=2 v_heads=4
// hd=4 conv_k=4. PLE on layer 0 (ngram=2, heads_per_ngram=2 → 2 heads,
// head_dim=4).
const int32_t kE = 8;
const int32_t kHc = 2;
const int32_t kHcLr = 4;
const int32_t kH = 2;
const int32_t kHkv = 1;
const int32_t kHeadDim = 4;
const int32_t kV = 8;
const int32_t kNL = 2;
const int32_t kExperts = 4;
const int32_t kTopK = 2;
const int32_t kNffExp = 4;
const int32_t kSharedW = 4;
const int32_t kRecrKHeads = 2;
const int32_t kRecrVHeads = 4;
const int32_t kRecrHd = 4;
const int32_t kRecrConvK = 4;
const int32_t kPleNgram = 2;
const int32_t kPleHeadsPerNgram = 2;
const int32_t kPleHeadDim = 4;
const int32_t kPleNHeads = (kPleNgram - 1) * kPleHeadsPerNgram;  // 2
const float kEps = 1e-6f;
const int32_t kIdxH = 2;    // indexer heads
const int32_t kIdxDim = 8;  // indexer key length (>= n_rot so rotation is partial)

// QSA knobs for a synthetic run. compress = the full-attn layer's
// compress_ratio (0 = dense); top_k = indexer top_k (n_top_pool = top_k /
// compress); zero_indexer zeroes the indexer projections -> all scores 0 ->
// deterministic tie-to-lower-pool selection (pure geometry for the tests).
struct QsaOpts {
    int32_t compress = 0;
    int32_t top_k = 4;
    bool zero_indexer = false;
};

std::shared_ptr<llama_model> make_qwen4_model(const QsaOpts& o = QsaOpts{}) {
    auto model = std::make_shared<llama_model>(llama_model_config{});
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-0.3f, 0.3f);
    auto rnd = [&](size_t n) {
        std::vector<float> v(n);
        for (auto& x : v) x = dist(rng);
        return v;
    };

    const int64_t hc_dim = kHc * kE;
    const int64_t di_dim = kHcLr + kHc;  // fused down+inject width

    model->set_weight_data("token_embd", {kE, kV}, rnd(static_cast<size_t>(kE) * kV));
    // Output HC (the final mixer = output norm).
    model->set_weight_data("output_hc_norm", {hc_dim}, rnd(static_cast<size_t>(hc_dim)));
    // [K, N] innermost-first like every weight: down is hc_dim -> hc_lr,
    // up is hc_lr -> hc_dim (the driver's output-hc GEMMs). kE here would
    // under-size K by the hc factor — the GEMM then reads past the tensor
    // (ASan: heap-buffer-overflow in dispatch_matmul_nk) and the logits
    // jitter with adjacent-heap garbage.
    model->set_weight_data("output_hc_down", {hc_dim, kHcLr},
                           rnd(static_cast<size_t>(hc_dim) * kHcLr));
    model->set_weight_data("output_hc_up", {kHcLr, hc_dim},
                           rnd(static_cast<size_t>(kHcLr) * hc_dim));
    model->set_weight_data("output", {kE, kV}, rnd(static_cast<size_t>(kE) * kV));

    // PLE engram table (small for the test).
    const int64_t engram_rows = 64;
    model->set_weight_data("per_layer_token_embd",
                           {kPleHeadDim, engram_rows},
                           rnd(static_cast<size_t>(kPleHeadDim) * engram_rows));

    for (int32_t i = 0; i < kNL; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        // HC norms (flat [hc_dim]).
        model->set_weight_data(p + "hc_attn_norm", {hc_dim}, rnd(static_cast<size_t>(hc_dim)));
        model->set_weight_data(p + "hc_ffn_norm", {hc_dim}, rnd(static_cast<size_t>(hc_dim)));
        // HC fused down+inject [hc_dim, di_dim].
        model->set_weight_data(p + "hc_attn_down_inject", {hc_dim, di_dim},
                               rnd(static_cast<size_t>(hc_dim) * di_dim));
        model->set_weight_data(p + "hc_ffn_down_inject", {hc_dim, di_dim},
                               rnd(static_cast<size_t>(hc_dim) * di_dim));
        // HC up [hc_lr, hc_dim].
        model->set_weight_data(p + "hc_attn_up", {kHcLr, hc_dim},
                               rnd(static_cast<size_t>(kHcLr) * hc_dim));
        model->set_weight_data(p + "hc_ffn_up", {kHcLr, hc_dim},
                               rnd(static_cast<size_t>(kHcLr) * hc_dim));
        // MoE: separate gate/up/down experts + shared + routers.
        model->set_weight_data(p + "ffn_gate_inp", {kE, kExperts},
                               rnd(static_cast<size_t>(kE) * kExperts));
        model->set_weight_data(p + "ffn_gate_inp_shexp", {kE}, rnd(static_cast<size_t>(kE)));
        model->set_weight_data(p + "ffn_gate_exps", {kE, kNffExp, kExperts},
                               rnd(static_cast<size_t>(kE) * kNffExp * kExperts));
        model->set_weight_data(p + "ffn_up_exps", {kE, kNffExp, kExperts},
                               rnd(static_cast<size_t>(kE) * kNffExp * kExperts));
        model->set_weight_data(p + "ffn_down_exps", {kNffExp, kE, kExperts},
                               rnd(static_cast<size_t>(kNffExp) * kE * kExperts));
        model->set_weight_data(p + "ffn_gate_shexp", {kE, kSharedW},
                               rnd(static_cast<size_t>(kE) * kSharedW));
        model->set_weight_data(p + "ffn_up_shexp", {kE, kSharedW},
                               rnd(static_cast<size_t>(kE) * kSharedW));
        model->set_weight_data(p + "ffn_down_shexp", {kSharedW, kE},
                               rnd(static_cast<size_t>(kSharedW) * kE));
        // NO ffn_norm here — the real qwen4 GGUF has none: the HC mix applies
        // hc_ffn_norm and execute_ffn_moe skips its stage norm for qwen4
        // (the fixture used to carry a phantom ffn_norm that masked this).

        if (i == 1) {
            // Full attention: fused Q+gate [kE, 2*kH*kHeadDim], K/V, O, QK norms.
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
            // QSA indexer (only read when compress_ratios[1] > 0): q/k
            // projections + per-head RMS gammas. zero_indexer -> every score
            // is 0 -> ties break to the lower pool index.
            const int64_t idx_q_dim = kIdxH * kIdxDim;
            std::vector<float> iq = rnd(static_cast<size_t>(kE) * idx_q_dim);
            std::vector<float> ik = rnd(static_cast<size_t>(kE) * kIdxDim);
            if (o.zero_indexer) {
                std::fill(iq.begin(), iq.end(), 0.0f);
                std::fill(ik.begin(), ik.end(), 0.0f);
            }
            model->set_weight_data(p + "indexer.q_proj", {kE, idx_q_dim}, iq);
            model->set_weight_data(p + "indexer.k_proj", {kE, kIdxDim}, ik);
            model->set_weight_data(p + "indexer.q_norm", {kIdxDim},
                                   rnd(static_cast<size_t>(kIdxDim)));
            model->set_weight_data(p + "indexer.k_norm", {kIdxDim},
                                   rnd(static_cast<size_t>(kIdxDim)));
        } else {
            // SSM: fused attn_qkv_gate [kE, conv_ch + value_dim], ssm_beta_alpha,
            // ssm_conv1d, ssm_a, ssm_dt.bias, ssm_norm, ssm_out.
            const int64_t key_dim = kRecrKHeads * kRecrHd;
            const int64_t value_dim = kRecrVHeads * kRecrHd;
            const int64_t conv_ch = key_dim * 2 + value_dim;
            model->set_weight_data(p + "attn_qkv_gate", {kE, conv_ch + value_dim},
                                   rnd(static_cast<size_t>(kE) * (conv_ch + value_dim)));
            model->set_weight_data(p + "ssm_beta_alpha", {kE, 2 * kRecrVHeads},
                                   rnd(static_cast<size_t>(kE) * 2 * kRecrVHeads));
            model->set_weight_data(p + "ssm_conv1d", {kRecrConvK, conv_ch},
                                   rnd(static_cast<size_t>(kRecrConvK) * conv_ch));
            model->set_weight_data(p + "ssm_a", {kRecrVHeads}, rnd(static_cast<size_t>(kRecrVHeads)));
            model->set_weight_data(p + "ssm_dt.bias", {kRecrVHeads}, rnd(static_cast<size_t>(kRecrVHeads)));
            model->set_weight_data(p + "ssm_norm", {kRecrHd}, rnd(static_cast<size_t>(kRecrHd)));
            model->set_weight_data(p + "ssm_out", {value_dim, kE},
                                   rnd(static_cast<size_t>(value_dim) * kE));
            // PLE weights (layer 0 is a PLE layer).
            model->set_weight_data(p + "ple_key", {kE, hc_dim},
                                   rnd(static_cast<size_t>(kE) * hc_dim));
            model->set_weight_data(p + "ple_value", {kE, kE},
                                   rnd(static_cast<size_t>(kE) * kE));
            model->set_weight_data(p + "ple_norm_key", {hc_dim}, rnd(static_cast<size_t>(hc_dim)));
            model->set_weight_data(p + "ple_norm_query", {hc_dim}, rnd(static_cast<size_t>(hc_dim)));
            model->set_weight_data(p + "ple_norm_conv", {hc_dim}, rnd(static_cast<size_t>(hc_dim)));
            model->set_weight_data(p + "ple_conv1d", {kPleNgram, hc_dim},
                                   rnd(static_cast<size_t>(kPleNgram) * hc_dim));
        }
    }

    llama_model_meta meta;
    meta.arch_id = llama_arch::QWEN4;
    meta.n_vocab = kV;
    meta.n_embd = kE;
    meta.n_layer = kNL;
    meta.n_head = kH;
    meta.n_head_kv = kHkv;
    meta.n_ff = kNffExp;
    meta.freq_base = 1.0e7f;
    meta.norm_eps = kEps;
    meta.rope_dimension_count_qwen35 = 4;  // n_rot
    meta.rope_sections = {1, 1, 1, 0};
    meta.full_attention_interval = 2;
    meta.key_length = kHeadDim;
    meta.value_length = kHeadDim;
    meta.ssm_group_count = kRecrKHeads;
    meta.ssm_time_step_rank = kRecrVHeads;
    meta.ssm_state = kRecrHd;
    meta.ssm_conv_k = kRecrConvK;
    meta.ssm_inner_size = kRecrVHeads * kRecrHd;
    meta.hc_count = kHc;
    meta.hc_low_rank = kHcLr;
    meta.indexer_head_count = kIdxH;
    meta.indexer_key_length = kIdxDim;
    meta.indexer_top_k = o.top_k;
    meta.compress_ratios = {0, o.compress};
    meta.expert_count = kExperts;
    meta.expert_used_count = kTopK;
    meta.expert_ff = kNffExp;
    meta.expert_shared_ff = kSharedW;
    meta.embedding_length_per_layer_input = kPleHeadDim;
    meta.ple_ngram_size = kPleNgram;
    meta.ple_heads_per_ngram = kPleHeadsPerNgram;
    meta.ple_conv_kernel = kPleNgram;
    meta.ple_eos_token_id = 0;
    meta.ple_image_token_id = 0;
    meta.ple_layers = {0};
    meta.ple_head_offsets = {0, 16};
    meta.ple_head_vocab_sizes = {16, 16};
    meta.ple_layer_multipliers = {3, 5};
    meta.recurrent_layers = {1, 0};  // layer 0 = SSM, layer 1 = full-attn
    model->set_meta(meta);
    return model;
}

}  // namespace

// ── Builder + executor smoke: prefill produces finite non-zero logits ─────
TEST(qwen4_executor_smoke) {
    auto model = make_qwen4_model();
    ModelGraph graph = build_model_graph(*model);

    // Builder sanity.
    CHECK(graph.qwen4.active == true);
    CHECK(graph.qwen4.hc_count == kHc);
    CHECK(graph.layers.size() == 2);
    CHECK(graph.layers[0].attn.kind == AttentionSpec::Kind::Qwen4Recr);
    CHECK(graph.layers[1].attn.kind == AttentionSpec::Kind::Softmax);

    // Executor: prefill 3 tokens.
    CpuBackend backend;
    auto allocator = std::make_shared<CpuMemoryAllocator>();
    TransformerExecutor executor(graph, 64, 16, &backend, allocator);
    executor.load_weights(*model);
    executor.init_kv_cache(64);

    llama_batch batch = llama_batch::init(3, 1);
    batch.add_token(1, 0, 0, true);
    batch.add_token(2, 1, 0, true);
    batch.add_token(3, 2, 0, true);

    Tensor logits = executor.prefill(batch);
    CHECK(logits.shape().dims.size() >= 1);
    CHECK(logits.shape().dims[0] == 3);  // 3 tokens

    // Verify finite + non-zero.
    const float* lp = static_cast<const float*>(logits.data_ptr());
    const int64_t n_logits = logits.nbytes() / sizeof(float);
    bool all_finite = true;
    bool any_nonzero = false;
    for (int64_t i = 0; i < n_logits; ++i) {
        if (!std::isfinite(lp[i])) { all_finite = false; break; }
        if (lp[i] != 0.0f) any_nonzero = true;
    }
    CHECK(all_finite == true);
    CHECK(any_nonzero == true);

    executor.unload_weights();
}

// ── QSA system checks ─────────────────────────────────────────────────────
// One run: prefill `n_tokens` tokens (positions 0..n-1), optionally decode
// one more (position n). Returns the logits rows flattened [rows * kV].
struct QsaRun {
    std::vector<float> logits;
    int rows = 0;
};

static QsaRun run_qwen4(const QsaOpts& o, int n_tokens, bool decode_one = false) {
    auto model = make_qwen4_model(o);
    ModelGraph graph = build_model_graph(*model);
    CpuBackend backend;
    auto allocator = std::make_shared<CpuMemoryAllocator>();
    TransformerExecutor executor(graph, 64, 16, &backend, allocator);
    executor.load_weights(*model);
    executor.init_kv_cache(64);

    llama_batch batch = llama_batch::init(n_tokens, 1);
    for (int i = 0; i < n_tokens; ++i)
        batch.add_token(static_cast<uint32_t>(i + 1), i, 0, true);
    Tensor prefill = executor.prefill(batch);
    CHECK(prefill.shape().dims[0] == n_tokens);

    QsaRun r;
    r.rows = decode_one ? n_tokens + 1 : n_tokens;
    const int64_t total = static_cast<int64_t>(r.rows) * kV;
    r.logits.assign(total, 0.0f);
    const int64_t pre = static_cast<int64_t>(n_tokens) * kV;
    std::memcpy(r.logits.data(), prefill.data_ptr(), static_cast<size_t>(pre) * sizeof(float));
    if (decode_one) {
        llama_batch d = llama_batch::init(1, 1);
        d.add_token(static_cast<uint32_t>(n_tokens + 1), n_tokens, 0, true);
        Tensor dl = executor.decode(d);
        CHECK(dl.shape().dims[0] == 1);
        std::memcpy(r.logits.data() + pre, dl.data_ptr(), static_cast<size_t>(kV) * sizeof(float));
    }
    for (int i = 0; i < total; ++i) CHECK(std::isfinite(r.logits[static_cast<size_t>(i)]));
    executor.unload_weights();
    return r;
}

// Max abs diff over one logits row.
static float row_diff(const std::vector<float>& a, const std::vector<float>& b, int row) {
    float m = 0.0f;
    for (int c = 0; c < kV; ++c) {
        const float d = std::fabs(a[static_cast<size_t>(row) * kV + c] -
                                  b[static_cast<size_t>(row) * kV + c]);
        m = std::max(m, d);
    }
    return m;
}

// A top_k >= context QSA run keeps exactly the causal cells for every token
// (all visible pools + the tail), so it must reproduce the dense logits.
// This pins the whole wiring: cache lifecycle, mask construction/coverage,
// mask threading through the fast-path gates, and the masked kernel.
TEST(qwen4_qsa_full_topk_equals_dense) {
    const QsaRun dense = run_qwen4(QsaOpts{}, 4);
    const QsaRun dense2 = run_qwen4(QsaOpts{}, 4);
    const QsaRun dense3 = run_qwen4(QsaOpts{}, 4);
    const QsaRun qsa = run_qwen4(QsaOpts{ /*compress*/ 2, /*top_k*/ 1000000 }, 4);
    for (int run = 0; run < 4; ++run) {
        const std::vector<float>& r = run == 0 ? dense.logits : run == 1 ? dense2.logits
                                    : run == 2 ? dense3.logits : qsa.logits;
        std::cout << "  run" << run << " row0: " << r[0] << " " << r[1] << " " << r[2] << std::endl;
    }
    for (int row = 0; row < dense.rows; ++row) {
        const float d = row_diff(dense.logits, qsa.logits, row);
        const float dd = row_diff(dense.logits, dense2.logits, row);
        const float d3 = row_diff(dense.logits, dense3.logits, row);
        std::cout << "  row " << row << " dense-vs-QSA(full top_k): " << d
                  << " | dense-vs-dense2: " << dd << " | dense-vs-dense3: " << d3 << std::endl;
        REQUIRE(d < 1e-6f);
    }
}

// Geometry with deterministic selection: zeroed indexer projections -> all
// scores 0 -> ties break to pool 0. kpool=2, top_k=2 (n_top=1), 4-token
// prefill + one decode step:
//   t0 {0} | t1 {0,1} | t2 {0,1,2}  == the causal sets -> identical rows
//   t3 drops {2,3} (pool 1 unselected, tail empty)    -> differs
//   t4 (decode, cell 4) keeps {0,1,4} vs dense {0..4} -> differs
// and top_k=4 (n_top=2) covers every visible pool -> identical everywhere.
TEST(qwen4_qsa_selection_geometry) {
    const QsaRun dense = run_qwen4(QsaOpts{}, 4, /*decode_one*/ true);
    const QsaRun zeroed = run_qwen4(QsaOpts{2, 2, true}, 4, true);

    for (int row = 0; row <= 2; ++row) {
        const float d = row_diff(dense.logits, zeroed.logits, row);
        std::cout << "  row " << row << " zero-proj geometry: " << d << std::endl;
        REQUIRE(d < 1e-6f);  // selection == causal here
    }
    const float d3 = row_diff(dense.logits, zeroed.logits, 3);
    const float d4 = row_diff(dense.logits, zeroed.logits, 4);
    std::cout << "  row 3 drop: " << d3 << " | row 4 (decode) drop: " << d4 << std::endl;
    // The dropped-cell rows differ (observed ~6e-4 — the attention delta
    // attenuates through HC + MoE + head); identical-mask rows are exactly 0,
    // so 1e-5 separates the two with ~60x margin either way.
    REQUIRE(d3 > 1e-5f);   // cells {2,3} dropped
    REQUIRE(d4 > 1e-5f);   // decode step: {2,3} dropped, {4} (tail) kept

    // top_k=4 -> n_top=2 covers both visible pools at t3/t4: full-topk again.
    const QsaRun wide = run_qwen4(QsaOpts{2, 4, true}, 4);
    for (int row = 0; row < wide.rows; ++row)
        REQUIRE(row_diff(dense.logits, wide.logits, row) < 1e-6f);
}

// Random indexer projections exercise the full indexer numerics (RMS norms,
// NeoX MRoPE, pooling mean->norm->rotate, lightning scores) end to end:
// finite outputs, the score-independent geometry rows still match dense, and
// the score-dependent row still drops cells.
TEST(qwen4_qsa_scores_active) {
    const QsaRun dense = run_qwen4(QsaOpts{}, 4);
    const QsaRun qsa = run_qwen4(QsaOpts{2, 2, /*zero_indexer*/ false}, 4);
    for (int row = 0; row <= 2; ++row)
        REQUIRE(row_diff(dense.logits, qsa.logits, row) < 1e-6f);
    const float d3 = row_diff(dense.logits, qsa.logits, 3);
    std::cout << "  row 3 with live scores: " << d3 << std::endl;
    REQUIRE(d3 > 1e-5f);  // selection drops cells whatever the scores picked
}

// Regression pin: two identical dense runs must be bit-identical. The
// output-hc weight shapes once under-sized K (kE instead of hc_dim), so the
// head GEMM read past the tensor and the logits jittered with adjacent-heap
// garbage (ASan: heap-buffer-overflow in dispatch_matmul_nk).
TEST(qwen4_prefill_deterministic) {
    const QsaRun a = run_qwen4(QsaOpts{}, 4);
    const QsaRun b = run_qwen4(QsaOpts{}, 4);
    float worst = 0.0f;
    for (int r = 0; r < a.rows; ++r) worst = std::max(worst, row_diff(a.logits, b.logits, r));
    std::cout << "  dense run-to-run worst row diff: " << worst << std::endl;
    REQUIRE(worst == 0.0f);
}

// The gather path (decode) stages ONLY the selected cells and runs the
// unmasked kernel; the masked-dense path scores every cell with -inf folds.
// Same selection → same result up to softmax block partitioning (fp-drift
// class), never a semantic difference. TEKOM_QSA_GATHER=0 forces the mask
// path (the A/B knob), making the equivalence testable in one process.
// The temporary DEBUG level makes the gather branch log its staging — the
// firing evidence in this test's output (exactly one gather line: the
// single QSA layer's single decode step; the mask-forced run logs none).
TEST(qwen4_qsa_decode_gather_equals_masked) {
    const QsaOpts o{2, 2, true};  // pruned: the decode keeps {0,1,4} of 5 cells
    setenv("TEKOM_QSA_GATHER", "1", 1);
    tekom::g_log_level() = tekom::LogLevel::DEBUG;
    const QsaRun gathered = run_qwen4(o, 4, /*decode_one*/ true);
    tekom::g_log_level() = tekom::LogLevel::INFO;
    setenv("TEKOM_QSA_GATHER", "0", 1);
    const QsaRun masked = run_qwen4(o, 4, /*decode_one*/ true);
    unsetenv("TEKOM_QSA_GATHER");

    float worst = 0.0f;
    for (int row = 0; row < gathered.rows; ++row)
        worst = std::max(worst, row_diff(gathered.logits, masked.logits, row));
    std::cout << "  gather-vs-masked worst row diff: " << worst << std::endl;
    // Rows 0-3 are prefill (mask path in both runs); row 4 is the gathered
    // decode. The two paths sum the same finite cells in the same ascending
    // order — the only possible difference is softmax block partitioning.
    REQUIRE(worst < 1e-4f);

    // Pruning evidence: the gathered decode row must differ from a DENSE
    // run (else the equivalence would be vacuous — nothing was dropped).
    const QsaRun dense = run_qwen4(QsaOpts{}, 4, /*decode_one*/ true);
    const float d4 = row_diff(gathered.logits, dense.logits, 4);
    std::cout << "  gather-vs-dense row 4 (pruning must show): " << d4 << std::endl;
    REQUIRE(d4 > 1e-5f);
}

TEST_MAIN();