// Coverage:
//   qwen4exp (arch "qwen4exp"): HyperConnections wide residual + gated
//   delta-net SSM (sigmoid gate) + fused Q+gate full attention + MoE with
//   sigmoid-gated shared expert + PLE engram. This test verifies the builder
//   + executor run a synthetic qwen4 model end-to-end (prefill produces
//   finite, non-zero logits) without throwing.
// Run: ctest --output-on-failure
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "tekom/core/tensor.h"
#include "tekom/model/llama_model.h"
#include "tekom/model/model_graph_builder.h"
#include "tekom/runtime/transformer_executor.h"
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

std::shared_ptr<llama_model> make_qwen4_model() {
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
    model->set_weight_data("output_hc_down", {kE, kHcLr}, rnd(static_cast<size_t>(kE) * kHcLr));
    model->set_weight_data("output_hc_up", {kHcLr, kE}, rnd(static_cast<size_t>(kHcLr) * kE));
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
        // FFN norm (the executor's execute_ffn_moe reads ffn_norm).
        model->set_weight_data(p + "ffn_norm", {kE}, rnd(static_cast<size_t>(kE)));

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
    meta.indexer_head_count = 1;
    meta.indexer_key_length = kHeadDim;
    meta.indexer_top_k = 4;
    meta.compress_ratios = {0, 0};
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

TEST_MAIN();