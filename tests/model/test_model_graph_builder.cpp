// Coverage:
//   model_graph_builder.cpp | build_model_graph | structure from tensor presence
//     (block kind, qk_norm, gate, head_dim from O-proj, rope/YaRN params,
//      demo defaults, GGUF ".weight" name variant, positional-embed policy)
//
// Run: ctest --output-on-failure
#include "tekom/model/model_graph_builder.h"
#include "tekom/model/llama_model.h"

#include <memory>
#include <vector>

#include "tekom/test/test_common.h"

using namespace tekom;

namespace {

std::vector<float> zeros(size_t n) { return std::vector<float>(n, 0.0f); }

// One attention block: attn_norm + q/k/v + attn_output ([q_dim, n_embd]) + FFN.
// The attn_output input dim drives the builder's head_dim derivation.
void add_attention_block(llama_model& m, int i, int32_t n_embd, int32_t q_dim,
                         int32_t n_ff) {
    const size_t embd = static_cast<size_t>(n_embd);
    const size_t qd = static_cast<size_t>(q_dim);
    const size_t ff = static_cast<size_t>(n_ff);
    const std::string p = "blk." + std::to_string(i) + ".";
    m.set_weight_data(p + "attn_norm", {n_embd}, zeros(embd));
    m.set_weight_data(p + "attn_q", {q_dim, n_embd}, zeros(qd * embd));
    m.set_weight_data(p + "attn_k", {q_dim, n_embd}, zeros(qd * embd));
    m.set_weight_data(p + "attn_v", {q_dim, n_embd}, zeros(qd * embd));
    m.set_weight_data(p + "attn_output", {q_dim, n_embd}, zeros(qd * embd));
    m.set_weight_data(p + "ffn_norm", {n_embd}, zeros(embd));
    m.set_weight_data(p + "ffn_gate", {n_ff, n_embd}, zeros(ff * embd));
    m.set_weight_data(p + "ffn_up", {n_ff, n_embd}, zeros(ff * embd));
    m.set_weight_data(p + "ffn_down", {n_embd, n_ff}, zeros(ff * embd));
}

void add_shortconv_block(llama_model& m, int i, int32_t n_embd, int32_t n_ff) {
    const size_t embd = static_cast<size_t>(n_embd);
    const size_t ff = static_cast<size_t>(n_ff);
    const std::string p = "blk." + std::to_string(i) + ".";
    m.set_weight_data(p + "attn_norm", {n_embd}, zeros(embd));
    m.set_weight_data(p + "shortconv.in_proj", {3 * n_embd, n_embd}, zeros(3 * embd * embd));
    m.set_weight_data(p + "shortconv.out_proj", {n_embd, n_embd}, zeros(embd * embd));
    m.set_weight_data(p + "shortconv.conv", {n_embd, 3}, zeros(embd * 3));
    m.set_weight_data(p + "ffn_norm", {n_embd}, zeros(embd));
    m.set_weight_data(p + "ffn_gate", {n_ff, n_embd}, zeros(ff * embd));
    m.set_weight_data(p + "ffn_up", {n_ff, n_embd}, zeros(ff * embd));
    m.set_weight_data(p + "ffn_down", {n_embd, n_ff}, zeros(ff * embd));
}

// One GPT-2 attention block: fused attn_qkv [n_embd, qkv_row] (no separate
// q/k/v, no ffn_gate — the GELU FFN has none).
void add_gpt2_block(llama_model& m, int i, int32_t n_embd, int32_t qkv_row) {
    const size_t embd = static_cast<size_t>(n_embd);
    const size_t qkv = static_cast<size_t>(qkv_row);
    const size_t ff = static_cast<size_t>(16);
    const std::string p = "blk." + std::to_string(i) + ".";
    m.set_weight_data(p + "attn_norm", {n_embd}, zeros(embd));
    m.set_weight_data(p + "attn_qkv", {qkv_row, n_embd}, zeros(qkv * embd));
    m.set_weight_data(p + "attn_output", {n_embd, n_embd}, zeros(embd * embd));
    m.set_weight_data(p + "ffn_norm", {n_embd}, zeros(embd));
    m.set_weight_data(p + "ffn_up", {16, n_embd}, zeros(ff * embd));
    m.set_weight_data(p + "ffn_down", {n_embd, 16}, zeros(ff * embd));
}

// One gpt-oss attention+MoE block: split QKV, O projection [q_dim, n_embd],
// per-head attention sinks, the pre-FFN norm (stored post_attention_norm), and
// the 3D expert tensors that trigger MoE detection. Sizing: n_embd 8, q_dim
// 16 (n_head 4 * head_dim 4), kv_dim 8 (n_head_kv 2 * head_dim 4), per-expert
// width 8, 4 experts.
void add_gptoss_block(llama_model& m, int i, int32_t n_embd, int32_t q_dim,
                      int32_t kv_dim, int32_t n_ff, int32_t n_experts,
                      int32_t n_head) {
    const size_t e = static_cast<size_t>(n_embd), qd = static_cast<size_t>(q_dim);
    const size_t kvd = static_cast<size_t>(kv_dim), ff = static_cast<size_t>(n_ff);
    const size_t ne = static_cast<size_t>(n_experts);
    const std::string p = "blk." + std::to_string(i) + ".";
    m.set_weight_data(p + "attn_norm", {n_embd}, zeros(e));
    m.set_weight_data(p + "attn_q", {n_embd, q_dim}, zeros(e * qd));
    m.set_weight_data(p + "attn_k", {n_embd, kv_dim}, zeros(e * kvd));
    m.set_weight_data(p + "attn_v", {n_embd, kv_dim}, zeros(e * kvd));
    m.set_weight_data(p + "attn_output", {q_dim, n_embd}, zeros(qd * e));
    m.set_weight_data(p + "attn_sinks", {n_head}, zeros(static_cast<size_t>(n_head)));
    m.set_weight_data(p + "post_attention_norm", {n_embd}, zeros(e));
    m.set_weight_data(p + "ffn_gate_inp", {n_embd, n_experts}, zeros(e * ne));
    m.set_weight_data(p + "ffn_gate_exps", {n_embd, n_ff, n_experts}, zeros(e * ff * ne));
    m.set_weight_data(p + "ffn_up_exps", {n_embd, n_ff, n_experts}, zeros(e * ff * ne));
    m.set_weight_data(p + "ffn_down_exps", {n_ff, n_embd, n_experts}, zeros(ff * e * ne));
}

// n_embd 8, n_head 2, n_head_kv 1, n_ff 16, n_vocab 5, 2 layers.
llama_model_meta base_meta(llama_arch arch, int32_t n_layer) {
    llama_model_meta m;
    m.arch_id = arch;
    m.n_vocab = 5;
    m.n_embd = 8;
    m.n_layer = n_layer;
    m.n_head = 2;
    m.n_head_kv = 1;
    m.n_ff = 16;
    return m;
}

}  // namespace

// ── Standard attention stack (GQA, square q_dim) ──────────────────────
TEST(builder_standard_attention) {
    auto model = std::make_shared<llama_model>(llama_model_config{});
    add_attention_block(*model, 0, 8, 8, 16);
    add_attention_block(*model, 1, 8, 8, 16);
    model->set_meta(base_meta(llama_arch::OTHER, 2));

    ModelGraph g = build_model_graph(*model);
    CHECK(g.layers.size() == 2);
    CHECK(g.embed.n_embd == 8);
    CHECK(g.embed.n_vocab == 5);
    CHECK(g.embed.add_positional_embeddings == false);  // not a GPT-2-family arch
    CHECK(g.final_norm.kind == NormKind::RMS);
    CHECK(g.loop_factor == 1);
    for (const LayerSpec& l : g.layers) {
        CHECK(l.attn.kind == AttentionSpec::Kind::Softmax);
        CHECK(l.attn.n_head == 2);
        CHECK(l.attn.n_head_kv == 1);
        CHECK(l.attn.head_dim == 4);  // q_dim 8 / n_head 2
        CHECK(l.attn.gate == false);
        CHECK(l.qk_norm.kind == NormKind::None);
        CHECK(l.ffn.n_ff == 16);
        CHECK(l.rope.kind == RopeSpec::Kind::RoPE);
        CHECK(l.rope.scaling == RopeScaling::Standard);
        CHECK(l.rope.base == 10000.0f);
    }
}

// ── GPT-2 arch: LayerNorm stages, GELU FFN, no RoPE, learned pos table ──
TEST(builder_gpt2_spec) {
    auto model = std::make_shared<llama_model>(llama_model_config{});
    // q_dim = n_head*head_dim = 8, kv_dim = n_head_kv*head_dim = 4
    // -> fused row width 8 + 2*4 = 16.
    add_gpt2_block(*model, 0, 8, 16);
    add_gpt2_block(*model, 1, 8, 16);
    model->set_meta(base_meta(llama_arch::GPT2, 2));

    ModelGraph g = build_model_graph(*model);
    CHECK(g.embed.add_positional_embeddings == true);
    CHECK(g.final_norm.kind == NormKind::LayerNorm);
    // GGUF-spelling renames: real GPT-2 stores position_embd and X.bias
    // norm biases; the executor loads position_embeddings and X_b.
    CHECK(g.name_map.at("position_embd") == "position_embeddings");
    CHECK(g.name_map.at("attn_norm.bias") == "attn_norm_b");
    CHECK(g.name_map.at("ffn_norm.bias") == "ffn_norm_b");
    CHECK(g.name_map.at("output_norm.bias") == "output_norm_b");
    for (const LayerSpec& l : g.layers) {
        CHECK(l.attn.kind == AttentionSpec::Kind::Softmax);
        CHECK(l.attn.qkv_fused == true);
        CHECK(l.pre_norm.kind == NormKind::LayerNorm);
        CHECK(l.ffn.act == FFNSpec::Act::GELU);
        CHECK(l.rope.kind == RopeSpec::Kind::None);
    }
}

// ── BERT arch (bge/RoBERTa family): encoder-only graph spec ────────────
TEST(builder_bert_spec) {
    auto model = std::make_shared<llama_model>(llama_model_config{});
    const std::string p = "blk.0.";
    model->set_weight_data("token_embd", {8, 5}, zeros(40));
    model->set_weight_data("position_embd", {8, 64}, zeros(512));
    model->set_weight_data("token_types", {8, 2}, zeros(16));
    model->set_weight_data("token_embd_norm", {8}, zeros(8));
    model->set_weight_data("token_embd_norm.bias", {8}, zeros(8));
    // Split QKV with biases (BGE spelling), pre-attention/pre-FFN norms,
    // GELU FFN with biases.
    model->set_weight_data(p + "attn_q", {8, 8}, zeros(64));
    model->set_weight_data(p + "attn_q.bias", {8}, zeros(8));
    model->set_weight_data(p + "attn_k", {8, 8}, zeros(64));
    model->set_weight_data(p + "attn_k.bias", {8}, zeros(8));
    model->set_weight_data(p + "attn_v", {8, 8}, zeros(64));
    model->set_weight_data(p + "attn_v.bias", {8}, zeros(8));
    model->set_weight_data(p + "attn_output_norm", {8}, zeros(8));
    model->set_weight_data(p + "attn_output_norm.bias", {8}, zeros(8));
    model->set_weight_data(p + "attn_output", {8, 8}, zeros(64));
    model->set_weight_data(p + "attn_output.bias", {8}, zeros(8));
    model->set_weight_data(p + "layer_output_norm", {8}, zeros(8));
    model->set_weight_data(p + "layer_output_norm.bias", {8}, zeros(8));
    model->set_weight_data(p + "ffn_up", {16, 8}, zeros(128));
    model->set_weight_data(p + "ffn_up.bias", {16}, zeros(16));
    model->set_weight_data(p + "ffn_down", {8, 16}, zeros(128));
    model->set_weight_data(p + "ffn_down.bias", {8}, zeros(8));
    llama_model_meta m = base_meta(llama_arch::BERT, 1);
    m.n_head_kv = 2;  // bge: n_head_kv == n_head
    model->set_meta(m);

    ModelGraph g = build_model_graph(*model);
    CHECK(g.embed.add_positional_embeddings == true);
    CHECK(g.embed.embed_norm == NormKind::LayerNorm);
    CHECK(g.embed.add_segment_embeddings == true);
    CHECK(g.final_norm.kind == NormKind::None);  // BertModel: no final norm
    CHECK(g.head.use_lm_head == false);          // CLS head, not an LM head
    const LayerSpec& l = g.layers[0];
    CHECK(l.attn.kind == AttentionSpec::Kind::Softmax);
    CHECK(l.attn.causal == false);               // bidirectional attention
    CHECK(l.attn.qkv_fused == false);            // split Q/K/V + biases
    CHECK(l.attn.n_head_kv == 2);
    CHECK(l.pre_norm.kind == NormKind::LayerNorm);
    CHECK(l.ffn.act == FFNSpec::Act::GELU);
    CHECK(l.rope.kind == RopeSpec::Kind::None);
    // GGUF-spelling renames (executor loads the mapped names).
    CHECK(g.name_map.at("position_embd") == "position_embeddings");
    CHECK(g.name_map.at("attn_output_norm") == "attn_norm");
    CHECK(g.name_map.at("attn_output_norm.bias") == "attn_norm_b");
    CHECK(g.name_map.at("layer_output_norm") == "ffn_norm");
    CHECK(g.name_map.at("layer_output_norm.bias") == "ffn_norm_b");

    // nomic-bert: same encoder graph but keeps RoPE.
    llama_model_meta nm = m;
    nm.arch_id = llama_arch::NOMIC_BERT;
    model->set_meta(nm);
    ModelGraph g2 = build_model_graph(*model);
    CHECK(g2.layers[0].attn.causal == false);
    CHECK(g2.layers[0].rope.kind == RopeSpec::Kind::RoPE);
}

// ── MiniCPM-style: n_head*head_dim != n_embd, head_dim from O-proj ─────
TEST(builder_head_dim_from_o_proj) {
    auto model = std::make_shared<llama_model>(llama_model_config{});
    // q_dim 4 with n_embd 8 and n_head 2: n_embd/n_head (4) would be WRONG;
    // the O projection says the attention space is 4-wide -> head_dim 2.
    add_attention_block(*model, 0, 8, 4, 16);
    model->set_meta(base_meta(llama_arch::OTHER, 1));

    ModelGraph g = build_model_graph(*model);
    CHECK(g.layers[0].attn.head_dim == 2);
}

// ── LFM2 hybrid: shortconv + attention blocks, arch LFM2 ───────────────
TEST(builder_lfm2_shortconv_routing) {
    auto model = std::make_shared<llama_model>(llama_model_config{});
    add_shortconv_block(*model, 0, 8, 16);
    add_attention_block(*model, 1, 8, 8, 16);
    model->set_meta(base_meta(llama_arch::LFM2, 2));

    ModelGraph g = build_model_graph(*model);
    CHECK(g.layers[0].attn.kind == AttentionSpec::Kind::Shortconv);
    CHECK(g.layers[1].attn.kind == AttentionSpec::Kind::Softmax);
    CHECK(g.embed.add_positional_embeddings == false);  // LFM2 is RoPE-only
}

// ── Qwen-style: QK norm + attention gate, detected by presence ─────────
TEST(builder_qk_norm_and_gate) {
    auto model = std::make_shared<llama_model>(llama_model_config{});
    add_attention_block(*model, 0, 8, 8, 16);
    model->set_weight_data("blk.0.attn_q_norm", {4}, zeros(4));
    model->set_weight_data("blk.0.attn_k_norm", {4}, zeros(4));
    model->set_weight_data("blk.0.attn_gate", {8, 8}, zeros(64));
    model->set_meta(base_meta(llama_arch::OTHER, 1));

    ModelGraph g = build_model_graph(*model);
    CHECK(g.layers[0].qk_norm.kind == NormKind::RMS);
    CHECK(g.layers[0].attn.gate == true);
}

// ── GGUF ".weight" name variant detects the same structure ─────────────
TEST(builder_gguf_name_variant) {
    auto model = std::make_shared<llama_model>(llama_model_config{});
    const std::string p = "blk.0.";
    model->set_weight_data(p + "attn_norm.weight", {8}, zeros(8));
    model->set_weight_data(p + "attn_q.weight", {8, 8}, zeros(64));
    model->set_weight_data(p + "attn_k.weight", {8, 8}, zeros(64));
    model->set_weight_data(p + "attn_v.weight", {8, 8}, zeros(64));
    model->set_weight_data(p + "attn_output.weight", {8, 8}, zeros(64));
    model->set_weight_data(p + "attn_q_norm.weight", {4}, zeros(4));
    model->set_weight_data(p + "attn_k_norm.weight", {4}, zeros(4));
    model->set_weight_data(p + "attn_gate.weight", {8, 8}, zeros(64));
    model->set_meta(base_meta(llama_arch::OTHER, 1));

    ModelGraph g = build_model_graph(*model);
    CHECK(g.layers[0].attn.kind == AttentionSpec::Kind::Softmax);
    CHECK(g.layers[0].qk_norm.kind == NormKind::RMS);
    CHECK(g.layers[0].attn.gate == true);
    CHECK(g.layers[0].attn.head_dim == 4);
}

// ── Demo mode: no metadata, no tensors -> runnable 1-layer default ─────
TEST(builder_demo_defaults) {
    auto model = std::make_shared<llama_model>(llama_model_config{});
    ModelGraph g = build_model_graph(*model);
    CHECK(g.layers.size() == 1);
    CHECK(g.embed.n_embd == 128);
    CHECK(g.layers[0].attn.n_head == 1);
    CHECK(g.layers[0].attn.n_head_kv == 1);
    CHECK(g.layers[0].attn.head_dim == 128);
    CHECK(g.layers[0].ffn.n_ff == 0);
}

// ── YaRN params carried through from meta ──────────────────────────────
TEST(builder_yarn_params) {
    auto model = std::make_shared<llama_model>(llama_model_config{});
    add_attention_block(*model, 0, 8, 8, 16);
    llama_model_meta m = base_meta(llama_arch::OTHER, 1);
    m.freq_base = 500000.0f;
    m.freq_scale = 0.8f;
    m.rope_scaling_type = true;  // yarn
    m.rope_scaling_yarn_ext_factor = 0.7f;
    m.rope_scaling_yarn_attn_factor = 0.85f;
    m.rope_scaling_yarn_beta_fast = 32.0f;
    m.rope_scaling_yarn_beta_slow = 1.0f;
    m.rope_scaling_orig_ctx = 4096;
    model->set_meta(m);

    ModelGraph g = build_model_graph(*model);
    const RopeSpec& r = g.layers[0].rope;
    CHECK(r.scaling == RopeScaling::YaRN);
    CHECK(r.base == 500000.0f);
    CHECK(r.scale == 0.8f);
    CHECK(r.ext_factor == static_cast<double>(0.7f));   // float-stored in meta
    CHECK(r.attn_factor == static_cast<double>(0.85f));
    CHECK(r.orig_ctx == 4096);
}

// ── gpt-oss (openai-moe): swiglu_oai MoE + softmax gating + sinks + window ──
TEST(builder_gpt_oss_spec) {
    auto model = std::make_shared<llama_model>(llama_model_config{});
    add_gptoss_block(*model, 0, 8, 16, 8, 8, 4, 4);
    add_gptoss_block(*model, 1, 8, 16, 8, 8, 4, 4);
    model->set_weight_data("token_embd", {8, 16}, zeros(128));
    model->set_weight_data("output", {8, 16}, zeros(128));
    model->set_weight_data("output_norm", {8}, zeros(8));
    llama_model_meta m = base_meta(llama_arch::GPT_OSS, 2);
    m.n_head = 4;
    m.n_head_kv = 2;
    m.expert_used_count = 2;
    m.sliding_window = 4;
    model->set_meta(m);

    ModelGraph g = build_model_graph(*model);
    CHECK(g.layers.size() == 2);
    const LayerSpec& l0 = g.layers[0];
    const LayerSpec& l1 = g.layers[1];
    // Attention: GQA, head_dim from the O projection (16 / 4 heads).
    CHECK(l0.attn.kind == AttentionSpec::Kind::Softmax);
    CHECK(l0.attn.n_head == 4);
    CHECK(l0.attn.n_head_kv == 2);
    CHECK(l0.attn.head_dim == 4);
    // Per-head sinks (presence-gated) and period-2 sliding window: even layers
    // use the window, odd layers stay global.
    CHECK(l0.attn.has_sinks == true);
    CHECK(l0.attn.window == 4);
    CHECK(l1.attn.window == 0);
    // MoE: swiglu_oai + softmax gating, no shared expert (width from tensors).
    CHECK(l0.ffn.kind == FFNSpec::Kind::MoE);
    CHECK(l0.ffn.n_experts == 4);
    CHECK(l0.ffn.top_k == 2);
    CHECK(l0.ffn.n_ff == 8);
    CHECK(l0.ffn.shared_width == 0);
    CHECK(l0.ffn.act == FFNSpec::Act::SwiGLU_OAI);
    CHECK(l0.ffn.route_softmax == true);
    // GGUF-spelling renames (the executor loads the mapped names).
    CHECK(g.name_map.at("post_attention_norm") == "ffn_norm");
    CHECK(g.name_map.at("ffn_gate_inp.bias") == "ffn_gate_inp_b");
    CHECK(g.name_map.at("ffn_gate_exps.bias") == "ffn_gate_exps_b");
    CHECK(g.name_map.at("ffn_up_exps.bias") == "ffn_up_exps_b");
    CHECK(g.name_map.at("ffn_down_exps.bias") == "ffn_down_exps_b");
}

TEST_MAIN();
