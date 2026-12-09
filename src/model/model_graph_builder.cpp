#include "tekom/model/model_graph_builder.h"
#include "tekom/model/llama_model.h"

#include <cstdlib>
#include <stdexcept>
#include <string>

namespace tekom {

namespace {

// tensor_infos_ is keyed by the name the tensor was stored under: GGUF-parsed
// models carry the ".weight" suffix ("blk.0.attn_q.weight"), test-injected
// models (set_weight_data) do not ("blk.0.attn_q"). Presence checks must try
// both spellings.
bool has_tensor(const llama_model& model, const std::string& name) {
    return model.get_tensor_info(name) != nullptr ||
           model.get_tensor_info(name + ".weight") != nullptr;
}

const llama_tensor_info* tensor_any(const llama_model& model, const std::string& name) {
    const llama_tensor_info* info = model.get_tensor_info(name);
    return info ? info : model.get_tensor_info(name + ".weight");
}

}  // namespace

ModelGraph build_model_graph(const llama_model& model) {
    // Demo-mode defaults: a metadata-less model (n_layer 0) still gets a
    // runnable 1-layer graph — mirrors the pre-refactor llama_context defaults.
    int32_t n_layer = model.n_layer();
    int32_t n_head_kv = model.n_head_kv();
    int32_t n_embd = model.n_embd();
    int32_t n_head = model.n_head();
    if (n_layer == 0) n_layer = 1;
    if (n_head_kv == 0) n_head_kv = 1;
    if (n_embd == 0) n_embd = 128;
    if (n_head == 0) n_head = 1;

    ModelGraph graph;
    graph.embed.n_embd = n_embd;
    graph.embed.n_vocab = model.n_vocab();
    graph.norm_eps = model.meta().norm_eps;
    graph.final_norm.kind = NormKind::RMS;  // every current arch ends in RMSNorm
    graph.layers.resize(static_cast<size_t>(n_layer));

    // head_dim: some archs (MiniCPM) use n_head*head_dim != n_embd — the QKV
    // projection runs in the wider space and the O projection maps back.
    // Read the true attention width from the O projection's input dim
    // (attn_output is [n_head*head_dim, n_embd], innermost-first), falling
    // back to n_embd/n_head when the tensor is absent (demo/synthetic).
    int32_t head_dim = n_embd / n_head;
    if (head_dim == 0) head_dim = 128;
    const llama_tensor_info* o_info = tensor_any(model, "blk.0.attn_output");
    if (o_info && o_info->shape.size() >= 1 && n_head > 0 &&
        o_info->shape[0] % n_head == 0 && o_info->shape[0] / n_head > 0) {
        head_dim = static_cast<int32_t>(o_info->shape[0] / n_head);
    }

    // GPT-2 (arch "gpt2"): LayerNorm stages, plain GELU FFN, no RoPE, and a
    // learned position table — the executor row-gathers the
    // position_embeddings weight by position when present (sinusoidal
    // fallback for synthetic models without the table).
    // GPT-J/BLOOM/GPT-bigcode are follow-ups (ALiBi/RoPE variants); until
    // then they get no positional embeddings instead of the sinusoids that
    // silently corrupted them (at position 0 the sinusoid is [0,1,0,1,...]).
    llama_arch arch = model.meta().arch_id;
    // qwen3_5 (Track 3): MRoPE (NeoX pairing over the first n_rot dims) +
    // gated-delta-net recurrent layers + fused Q+gate full attention + dense
    // SILU FFN. Per-layer routing by weight presence (ssm_conv1d -> recurrent,
    // attn_q -> full attention), like the other hybrid archs.
    const bool is_qwen35 = arch == llama_arch::QWEN35;
    // qwen4 (qwen4exp): HyperConnections wide residual + hybrid gated-delta-net
    // SSM / QSA-indexed full attention + PLE n-gram engram + MoE with a shared
    // expert. Per-layer routing by the recurrent_layers metadata array.
    const bool is_qwen4 = arch == llama_arch::QWEN4;
    const bool is_gpt2 = arch == llama_arch::GPT2;
    // BERT (M7 encoder track): BertModel = GPT-2-style stages (LayerNorm,
    // GELU, learned position table) but bidirectional attention, NO final
    // norm after the stack, a LayerNorm on the embedding sum (token_embd_norm,
    // BGE/XLM-R), segment embeddings (token_types), and a pooler/CLS head
    // instead of the LM head. NOMIC_BERT = same stack + RoPE.
    const bool is_bert = arch == llama_arch::BERT || arch == llama_arch::NOMIC_BERT;
    // Granite (M5 granitehybrid): Mamba2 SSM blocks + GQA blocks, all-MoE FFN,
    // NO RoPE (position_embedding_type "nope" — the GGUF rope.* keys are
    // converter metadata, not a RoPE instruction), arch-wide scale knobs.
    const bool is_granite = arch == llama_arch::GRANITE_HYBRID;
    // gpt-oss (openai-moe): GQA + MoE (swiglu_oai, softmax gating), per-head
    // attention sinks, period-2 sliding-window/global attention, YaRN RoPE.
    // MoE/routing/activation come from the arch; sinks + window are gated
    // below by tensor presence and metadata.
    const bool is_gptoss = arch == llama_arch::GPT_OSS;
    // MiniMax-01: hybrid Lightning (linear) + full-GQA attention, all-MoE.
    // The residual stream carries the SCALED STAGE-NORMED input (not the raw
    // input) — a non-standard norm-residual, so it needs residual_is_normed
    // (see execute_*), plus the residual_scale from metadata.
    const bool is_minimax = arch == llama_arch::MINIMAX_01;
    // Kimi-Linear: hybrid Kimi Delta Attention (KDA, a gated delta-net, no
    // RoPE) + no-RoPE MLA; a leading dense-FFN block then MoE with a
    // routed_scaling_factor. Plain residual (NOT the MiniMax norm-residual).
    const bool is_kimi_linear = arch == llama_arch::KIMI_LINEAR;
    // Inkling-2: looped hybrid SWA/full no-RoPE attention + situ-beta MoE, with
    // cross-pass depth control over the looped core band (see InklingSpec).
    const bool is_inkling = arch == llama_arch::INKLING2;
    // gemma4 (Track 3): SWA/full hybrid, shared-KV layers, PLE (per-layer
    // embeddings), proportional rope (full layers), V RMS-norm, attn/ffn
    // post-norms, layer-out scale, and a final logit soft-cap. Per-layer
    // attention/FFN specs are filled in the loop below.
    const bool is_gemma4 = arch == llama_arch::GEMMA4;
    // DFlash2 (arch "dflash" + selector_hidden presence): block-diffusion draft
    // model — fusion input (target hidden states at target_layer_ids), conv-
    // augmented sliding-window non-causal block attention, candidate-selector
    // head. The plain DFlash / DSpark / LiliCorr heads share the arch and are
    // NOT implemented — fail loudly rather than run them silently wrong.
    const bool is_dflash2 = arch == llama_arch::DFLASH2 &&
                            has_tensor(model, "selector_hidden");
    if (arch == llama_arch::DFLASH2 && !is_dflash2) {
        throw std::runtime_error(
            "dflash: unsupported head variant — only DFLASH2 (selector_hidden) "
            "is implemented; this file carries no selector tensors");
    }
    if (is_gemma4) {
        graph.embed.scale = std::sqrt(static_cast<float>(n_embd));
        graph.head.logit_softcap = model.meta().final_logit_softcapping;
        graph.gemma4.active = true;
        graph.gemma4.ple_dim = model.meta().embedding_length_per_layer_input;
        graph.gemma4.n_layer_kv_from_start =
            n_layer - model.meta().shared_kv_layers;
    }
    // Qwen3.5 (Track 3): no arch-wide scale knobs; the per-layer attention/FFN
    // specs are filled in the loop below.
    if (is_qwen35) {
        const auto& meta = model.meta();
        graph.qwen35.active = true;
        graph.qwen35.rope_dimension_count = meta.rope_dimension_count_qwen35;
        graph.qwen35.rope_sections = meta.rope_sections;
        graph.qwen35.full_attention_interval = meta.full_attention_interval;
        graph.qwen35.key_length = meta.key_length;
        graph.qwen35.value_length = meta.value_length;
    }
    // Qwen4 (qwen4exp): the arch-wide HC / QSA-indexer / PLE-engram / MRoPE
    // knobs. The per-layer SSM/full-attention routing + MoE spec are filled in
    // the layer loop below.
    if (is_qwen4) {
        const auto& meta = model.meta();
        graph.qwen4.active = true;
        graph.qwen4.hc_count = meta.hc_count;
        graph.qwen4.hc_low_rank = meta.hc_low_rank;
        graph.qwen4.indexer_head_count = meta.indexer_head_count;
        graph.qwen4.indexer_key_length = meta.indexer_key_length;
        graph.qwen4.indexer_top_k = meta.indexer_top_k;
        // QSA uses one compress ratio for the whole model; take the first nonzero.
        for (int32_t r : meta.compress_ratios) {
            if (r > 0) { graph.qwen4.compress_ratio = r; break; }
        }
        graph.qwen4.ple_ngram_size = meta.ple_ngram_size;
        graph.qwen4.ple_heads_per_ngram = meta.ple_heads_per_ngram;
        graph.qwen4.ple_n_heads =
            (meta.ple_ngram_size - 1) * meta.ple_heads_per_ngram;
        graph.qwen4.ple_head_dim = meta.embedding_length_per_layer_input;
        graph.qwen4.ple_conv_kernel = meta.ple_conv_kernel;
        graph.qwen4.ple_eos_token_id = meta.ple_eos_token_id;
        graph.qwen4.ple_image_token_id = meta.ple_image_token_id;
        graph.qwen4.ple_layers = meta.ple_layers;
        graph.qwen4.ple_head_offsets = meta.ple_head_offsets;
        graph.qwen4.ple_head_vocab_sizes = meta.ple_head_vocab_sizes;
        graph.qwen4.ple_layer_multipliers = meta.ple_layer_multipliers;
        graph.qwen4.rope_dimension_count = meta.rope_dimension_count_qwen35;
        graph.qwen4.rope_sections = meta.rope_sections;
        graph.qwen4.full_attention_interval = meta.full_attention_interval;
        graph.qwen4.key_length = meta.key_length;
        graph.qwen4.value_length = meta.value_length;
    }
    if (is_dflash2) {
        const auto& meta = model.meta();
        graph.dflash2.active = true;
        graph.dflash2.block_size = meta.dflash_block_size;
        graph.dflash2.conv_kernel = meta.dflash_conv_kernel;
        graph.dflash2.conv_group = meta.dflash_conv_group;
        graph.dflash2.selector_rank = meta.dflash_selector_rank;
        graph.dflash2.selector_top_k = meta.dflash_selector_top_k;
        graph.dflash2.selector_softcap_post = meta.dflash_selector_softcap_post;
        graph.dflash2.mask_token_id = meta.dflash_mask_token_id;
        graph.dflash2.target_layer_ids = meta.dflash_target_layers;
        graph.dflash2.n_embd_inp =
            static_cast<int32_t>(meta.dflash_target_layers.size()) * n_embd;
        graph.dflash2.logit_softcap = meta.final_logit_softcapping;
        // token_embd_norm: RMS on the (borrowed) token embeddings before the stack.
        graph.embed.embed_norm = NormKind::RMS;
        // The dflash GGUF carries NO vocab_size key (the converter writes only
        // the tokenizer arrays), so meta n_vocab is 0. The selector codebooks
        // are [rank, n_vocab] rows in the unpadded vocab space — the draft's
        // effective vocab (the candidate gather indexes exactly those rows).
        if (meta.n_vocab == 0) {
            if (const llama_tensor_info* sel = tensor_any(model, "selector_predecessor");
                sel && sel->shape.size() >= 2) {
                graph.embed.n_vocab = static_cast<int32_t>(sel->shape[1]);
            }
        }
        // Softcap placement mirrors the reference: the cap lands on the logits
        // ONLY when the selector does not cap the lattice scores itself.
        if (!meta.dflash_selector_softcap_post) {
            graph.head.logit_softcap = meta.final_logit_softcapping;
        }
    }
    if (is_granite) {
        graph.embed.scale = model.meta().embedding_scale;
        graph.residual_scale = model.meta().residual_scale;
        graph.head.logit_scale = model.meta().logit_scale;
    }
    if (is_minimax) {
        graph.residual_scale = model.meta().residual_scale;
        graph.residual_is_normed = true;
    }
    // Inkling-2: an embedding RMS norm (token_embd_norm), the arch-wide loop +
    // attention/MoE knobs (see InklingSpec), and the LM-head logit soft-cap.
    // Per-layer attention/FFN specs are filled in the loop below.
    if (is_inkling) {
        graph.embed.embed_norm = NormKind::RMS;
        graph.inkling.active = true;
        graph.inkling.loop_start = model.meta().loop_start;
        graph.inkling.loop_end = model.meta().loop_end;
        graph.inkling.n_passes = model.meta().loop_count;
        graph.inkling.gate_rank = model.meta().loop_gate_rank;
        graph.inkling.varying = model.meta().loop_varying;
        graph.inkling.attn_res_block_size = model.meta().attn_res_block_size;
        graph.inkling.attn_conv_k = model.meta().attn_conv_k;
        graph.inkling.relative_length = model.meta().relative_length;
        graph.inkling.relative_extent = model.meta().relative_extent;
        graph.inkling.relative_clip = model.meta().relative_clip;
        graph.inkling.qk_clip = model.meta().qk_clip;
        graph.inkling.log_scale_floor = model.meta().log_scale_floor;
        graph.inkling.log_scale_alpha = model.meta().log_scale_alpha;
        graph.inkling.situ_beta = model.meta().situ_beta;
        graph.inkling.situ_linear_beta = model.meta().situ_linear_beta;
        graph.head.logit_softcap = model.meta().final_logit_softcapping;
        graph.embed.n_vocab_unpadded = model.meta().n_vocab_unpadded;
    }
    graph.embed.add_positional_embeddings = is_gpt2 || is_bert;
    if (is_gpt2) {
        graph.final_norm.kind = NormKind::LayerNorm;
    }
    if (is_bert) {
        graph.final_norm.kind = NormKind::None;
        graph.head.use_lm_head = false;
        graph.embed.embed_norm = NormKind::LayerNorm;
        graph.embed.add_segment_embeddings = true;
    }

    // One rope spec for the whole stack (per-layer rope is a future axis).
    RopeSpec rope;
    rope.base = model.rope_freq_base();
    rope.scale = model.rope_freq_scale();
    if (model.rope_scaling_yarn()) {
        rope.scaling = RopeScaling::YaRN;
        // meta stores the YARN knobs as float; the spec keeps double for the
        // frequency math (explicit promotion at the boundary).
        rope.ext_factor = static_cast<double>(model.yarn_ext_factor());
        rope.attn_factor = static_cast<double>(model.yarn_attn_factor());
        rope.beta_fast = static_cast<double>(model.yarn_beta_fast());
        rope.beta_slow = static_cast<double>(model.yarn_beta_slow());
        rope.orig_ctx = model.rope_orig_ctx();
    }

    // Qwen3.5: full-attention layers get a dense 0..N-1 KV-cache slot
    // (recurrent layers carry none) — one shared counter across the loop.
    int32_t next_kv_slot = 0;

    // Qwen4 (qwen4exp): per-layer routing by the recurrent_layers metadata
    // array (1 = gated delta-net SSM, 0 = full attention); fall back to the
    // full-attention interval when the array is absent. SSM layers carry no
    // RoPE / KV cache; full-attention layers carry the fused Q+gate attn_q,
    // QK RMS norms, NeoX-paired MRoPE, and a dense KV slot. Shared with the
    // MTP block spec below the loop — the MTP block is ALWAYS full attention
    // (upstream's is_recr guard is `i < n_layer`), and calling this with
    // i = n_layer after the loop hands it the next dense kv_slot.
    auto fill_qwen4_layer = [&](LayerSpec& layer, int32_t i, const std::string& prefix) {
        const auto& meta = model.meta();
        bool recurrent;
        if (i >= n_layer) {
            recurrent = false;  // MTP block: never recurrent (upstream guard)
        } else if (!meta.recurrent_layers.empty() &&
                   i < static_cast<int32_t>(meta.recurrent_layers.size())) {
            recurrent = meta.recurrent_layers[static_cast<size_t>(i)] != 0;
        } else {
            const int32_t interval =
                meta.full_attention_interval > 0 ? meta.full_attention_interval : 4;
            recurrent = (i + 1) % interval != 0;
        }
        if (recurrent) {
            layer.attn.kind = AttentionSpec::Kind::Qwen4Recr;
            layer.attn.n_head = 0;
            layer.attn.n_head_kv = 0;
            layer.attn.head_dim = 0;
            layer.attn.recr_k_heads = meta.ssm_group_count > 0 ? meta.ssm_group_count : 1;
            layer.attn.recr_v_heads = meta.ssm_time_step_rank;
            layer.attn.recr_head_dim = meta.ssm_state;
            layer.attn.recr_conv_k = meta.ssm_conv_k;
            layer.rope.kind = RopeSpec::Kind::None;
            layer.qk_norm.kind = NormKind::None;
            layer.attn.gate = false;
            layer.attn.fused_q_gate = false;
            layer.attn.kv_slot = -1;  // no KV cache
            layer.ffn.act = FFNSpec::Act::SwiGLU;
        } else {
            layer.attn.kind = AttentionSpec::Kind::Softmax;
            layer.attn.fused_q_gate = true;  // attn_q is [Q|gate] per head
            layer.attn.n_head = n_head;
            layer.attn.n_head_kv = n_head_kv;
            layer.attn.head_dim = meta.key_length > 0 ? meta.key_length : head_dim;
            layer.attn.causal = true;
            layer.attn.scale = 0.0f;  // 1/sqrt(head_dim)
            layer.attn.gate = false;
            layer.attn.qkv_fused = false;
            if (has_tensor(model, prefix + "attn_q_norm") &&
                has_tensor(model, prefix + "attn_k_norm")) {
                layer.qk_norm.kind = NormKind::RMS;
            }
            layer.rope = rope;
            layer.rope.n_rot = meta.rope_dimension_count_qwen35;
            layer.rope.neox_pairs = true;
            layer.attn.kv_slot = next_kv_slot++;
            // QSA per-layer flag: compress_ratios[i] > 0 marks a QSA
            // full-attn layer (the reference gates qsa = ratios[il] > 0;
            // 0 = dense causal). SSM layers never carry QSA.
            if (i < static_cast<int32_t>(meta.compress_ratios.size())) {
                layer.attn.qsa_compress =
                    meta.compress_ratios[static_cast<size_t>(i)];
            }
            layer.ffn.act = FFNSpec::Act::SwiGLU;
        }
        // MoE: the ffn_gate_exps detection set kind/experts/top_k/shared_width
        // (trunk loop's generic block; the MTP spec runs its own copy below);
        // qwen4 routes by softmax over the top-k logits.
        if (layer.ffn.kind == FFNSpec::Kind::MoE) {
            layer.ffn.route_softmax = true;
            layer.ffn.expert_weights_scale = meta.expert_weights_scale;
        }
    };
    for (int32_t i = 0; i < n_layer; ++i) {
        const std::string prefix = "blk." + std::to_string(i) + ".";
        LayerSpec& layer = graph.layers[static_cast<size_t>(i)];
        layer.attn.n_head = n_head;
        layer.attn.n_head_kv = n_head_kv;
        layer.attn.head_dim = head_dim;
        layer.rope = rope;
        layer.ffn.n_ff = model.n_ff();

        // MoE (M5/M6): a block stores 3D expert tensors (ffn_gate_exps
        // [K, N, E] innermost-first — expert-major, so each expert is a
        // contiguous [N, K] slice). n_ff becomes the PER-EXPERT width; the
        // dense width only matters for leading dense blocks (DeepSeek block 0),
        // which keep the metadata n_ff.
        if (const llama_tensor_info* exps = tensor_any(model, prefix + "ffn_gate_exps");
            exps && exps->shape.size() == 3 && exps->shape[2] > 1) {
            layer.ffn.kind = FFNSpec::Kind::MoE;
            layer.ffn.n_experts = static_cast<int32_t>(exps->shape[2]);
            layer.ffn.n_ff = static_cast<int32_t>(exps->shape[1]);
            layer.ffn.top_k = model.meta().expert_used_count;
            if (const llama_tensor_info* shexp =
                    tensor_any(model, prefix + "ffn_gate_shexp");
                shexp && shexp->shape.size() >= 2) {
                layer.ffn.shared_width = static_cast<int32_t>(shexp->shape[1]);
            }
        }
        // MLA (M6 deepseek2): presence of the latent KV projection
        // (attn_kv_a_mqa). All dims derive from tensor shapes
        // (innermost-first): q = [embd, n_head*(nope+rope)],
        // kv_a = [embd, kv_lora+rope], kv_b = [kv_lora, n_head*(nope+v)],
        // O = [n_head*v, embd]. The KV cache stores n_head heads of width
        // (nope+rope) — k_nope/v are per head; only the rope part is shared.
        if (const llama_tensor_info* kva = tensor_any(model, prefix + "attn_kv_a_mqa");
            kva && kva->shape.size() == 2) {
            layer.attn.kind = AttentionSpec::Kind::Mla;
            const llama_tensor_info* q_info = tensor_any(model, prefix + "attn_q");
            const llama_tensor_info* kvb = tensor_any(model, prefix + "attn_kv_b");
            const llama_tensor_info* o_loc = tensor_any(model, prefix + "attn_output");
            const int32_t qk_total =
                (q_info && q_info->shape.size() == 2 && n_head > 0 &&
                 q_info->shape[1] % n_head == 0)
                    ? static_cast<int32_t>(q_info->shape[1] / n_head)
                    : layer.attn.head_dim;
            const int32_t v_dim =
                (o_loc && o_loc->shape.size() >= 1 && n_head > 0 &&
                 o_loc->shape[0] % n_head == 0)
                    ? static_cast<int32_t>(o_loc->shape[0] / n_head)
                    : 128;
            const int32_t nope =
                (kvb && kvb->shape.size() == 2 && n_head > 0 &&
                 kvb->shape[1] % n_head == 0)
                    ? static_cast<int32_t>(kvb->shape[1] / n_head - v_dim)
                    : qk_total / 2;
            layer.attn.head_dim = qk_total;  // q/k width = KV cache + flash dim
            layer.attn.v_dim = v_dim;
            layer.attn.qk_nope_dim = nope;
            layer.attn.qk_rope_dim = qk_total - nope;
            layer.attn.kv_lora_rank =
                static_cast<int32_t>(kva->shape[1]) - layer.attn.qk_rope_dim;
            layer.attn.n_head_kv = n_head;
        }

        // gemma4: SWA vs full per the layer's sliding-window pattern
        // (1 = sliding-window layer, 0 = full attention). SWA layers use
        // key_length_swa (the Q width), full layers use rope.dimension_count
        // (identical values for gemma4). The per-layer head_dim comes from
        // the rope/key-length metadata (not the layer-0 O tensor, which is
        // SWA-width). SWA layers attend only the last `sliding_window` keys
        // (standard RoPE with freq_base_swa); full layers use proportional
        // RoPE via the shared rope_freqs tensor (freq_base). Attention is
        // scaled by 1.0 (no pre-attn scaling).
        if (is_gemma4) {
            const auto& meta = model.meta();
            const bool swa = meta.sliding_window_pattern.empty()
                ? false
                : (i < static_cast<int32_t>(meta.sliding_window_pattern.size()) &&
                   meta.sliding_window_pattern[static_cast<size_t>(i)]);
            const int32_t rope_dim = swa
                ? (meta.key_length_swa > 0 ? meta.key_length_swa
                                          : meta.rope_dimension_count_swa)
                : meta.rope_dimension_count;
            if (rope_dim > 0) layer.attn.head_dim = rope_dim;
            layer.attn.window = swa ? meta.sliding_window : 0;
            layer.attn.full_attn = !swa;
            layer.attn.scale = 1.0f;
            layer.rope = rope;
            layer.rope.base = swa ? meta.rope_freq_base_swa : meta.freq_base;
            layer.attn.causal = true;
            layer.v_norm = true;
            layer.proportional_rope = !swa;
            layer.attn_post_norm = NormSpec{NormKind::RMS};
            layer.ffn_post_norm = NormSpec{NormKind::RMS};
            if (!meta.layer_ff.empty() &&
                i < static_cast<int32_t>(meta.layer_ff.size())) {
                layer.ffn.n_ff = meta.layer_ff[static_cast<size_t>(i)];
            }
            // GEGLU FFN (LLM_FFN_GELU + LLM_FFN_PAR: gelu(gate) ⊙ up).
            layer.ffn.act = FFNSpec::Act::GeGlu;
        }

        // Qwen3.5 (Track 3): per-layer routing by weight presence — a layer
        // with ssm_conv1d is a gated delta-net recurrent layer; otherwise a
        // full-attention layer. Full layers carry the fused Q+gate attn_q
        // weight (per head: [Q(head_dim)|gate(head_dim)]), NeoX-paired MRoPE
        // (first n_rot dims), QK RMS norms, and a dense SwiGLU FFN.
        if (is_qwen35) {
            const auto& meta = model.meta();
            const bool recurrent = has_tensor(model, prefix + "ssm_conv1d");
            // Every qwen3.5 layer has post_attention_norm loaded as the FFN
            // stage norm (name_map below); no attn_post_norm on the attn side.
            layer.attn.full_attn = !recurrent;
            if (recurrent) {
                layer.attn.kind = AttentionSpec::Kind::Qwen35Recr;
                layer.attn.n_head = 0;
                layer.attn.n_head_kv = 0;
                layer.attn.head_dim = 0;
                layer.attn.recr_k_heads = meta.ssm_group_count > 0
                    ? meta.ssm_group_count : 1;
                layer.attn.recr_v_heads = meta.ssm_time_step_rank;
                layer.attn.recr_head_dim = meta.ssm_state;
                layer.attn.recr_conv_k = meta.ssm_conv_k;
                layer.rope.kind = RopeSpec::Kind::None;
                layer.qk_norm.kind = NormKind::None;
                layer.attn.gate = false;
                layer.attn.qkv_fused = false;
                layer.attn.fused_q_gate = false;
                layer.attn.kv_slot = -1;  // no KV cache
                layer.ffn.act = FFNSpec::Act::SwiGLU;
            } else {
                layer.attn.kind = AttentionSpec::Kind::Softmax;
                layer.attn.fused_q_gate = true;
                layer.attn.n_head = n_head;
                layer.attn.n_head_kv = n_head_kv;
                // Full-attention head_dim from metadata (attention.key_length),
                // not the layer-0 O tensor (which is recurrent and has none).
                layer.attn.head_dim = meta.key_length > 0 ? meta.key_length
                                                          : head_dim;
                layer.attn.causal = true;
                layer.attn.scale = 0.0f;  // 1/sqrt(head_dim)
                layer.attn.gate = false;  // gate comes from the fused attn_q
                layer.attn.qkv_fused = false;
                if (has_tensor(model, prefix + "attn_q_norm") &&
                    has_tensor(model, prefix + "attn_k_norm")) {
                    layer.qk_norm.kind = NormKind::RMS;
                }
                // MRoPE: NeoX pairing over the first n_rot dims (the text
                // collapse of the reference's IMROPE); everything else
                // untouched. Scaling defaults to standard.
                layer.rope = rope;
                layer.rope.n_rot = meta.rope_dimension_count_qwen35;
                layer.rope.neox_pairs = true;
                // KV slot: dense 0..N-1 across the full layers only, so the
                // cache view holds one slot per full-attention layer.
                layer.attn.kv_slot = next_kv_slot++;
                layer.ffn.act = FFNSpec::Act::SwiGLU;
            }
        }

        // Qwen4 (qwen4exp): per-layer routing — the fill_qwen4_layer lambda
        // above (shared with the MTP block spec below the loop).
        if (is_qwen4) {
            fill_qwen4_layer(layer, i, prefix);
        }

        // DFlash2: non-causal block attention (the metadata says so) over a
        // sliding window (pattern-gated per layer); QK RMS norms where the
        // tensors exist; SwiGLU FFN; the conv-augmented pair by presence.
        // head_dim/n_head/n_head_kv come from the generic fill (the O tensor
        // gives head_dim = 128, not n_embd/n_head = 72).
        if (is_dflash2) {
            const auto& meta = model.meta();
            layer.attn.causal = meta.dflash_causal;
            const bool swa = meta.dflash_swa_pattern.empty() ||
                (static_cast<size_t>(i) < meta.dflash_swa_pattern.size() &&
                 meta.dflash_swa_pattern[static_cast<size_t>(i)] != 0);
            layer.attn.window = swa ? meta.sliding_window : 0;
            if (has_tensor(model, prefix + "attn_q_norm") &&
                has_tensor(model, prefix + "attn_k_norm")) {
                layer.qk_norm.kind = NormKind::RMS;
            }
            layer.ffn.act = FFNSpec::Act::SwiGLU;
            layer.dflash_conv = has_tensor(model, prefix + "attn_conv_base") &&
                                has_tensor(model, prefix + "ffn_conv_base");
        }

        // GPT-2 stage specs (see the arch-gated block above). BERT reuses the
        // same stage specs plus non-causal attention.
        if (is_gpt2 || is_bert) {
            layer.pre_norm = NormSpec{NormKind::LayerNorm};
            layer.ffn.act = FFNSpec::Act::GELU;
            if (is_gpt2 || arch == llama_arch::BERT) {
                layer.rope.kind = RopeSpec::Kind::None;  // nomic-bert keeps RoPE
            }
            if (is_bert) {
                layer.attn.causal = false;
            }
        }

        // Block kind by weight presence — the same test the executor's
        // is_shortconv_layer runs (a shortconv block stores
        // shortconv.in_proj; an attention block stores attn_q).
        if (has_tensor(model, prefix + "shortconv.in_proj")) {
            layer.attn.kind = AttentionSpec::Kind::Shortconv;
        }

        // Granite SSM block by weight presence (mirrors the shortconv test):
        // an SSM block stores ssm_in. All dims derive from tensor shapes
        // (innermost-first): ssm_norm [inner], ssm_conv1d.weight [conv_k,
        // conv_dim] with conv_dim = inner + 2*groups*state, ssm_dt.bias
        // [dt_rank = mamba_n_heads]; d_head = inner / dt_rank at run time.
        if (is_granite && has_tensor(model, prefix + "ssm_in")) {
            const llama_tensor_info* norm = tensor_any(model, prefix + "ssm_norm");
            const llama_tensor_info* conv = tensor_any(model, prefix + "ssm_conv1d");
            const llama_tensor_info* dt = tensor_any(model, prefix + "ssm_dt.bias");
            layer.attn.kind = AttentionSpec::Kind::Ssm;
            layer.attn.ssm_inner = (norm && norm->shape.size() >= 1)
                ? static_cast<int32_t>(norm->shape[0]) : 0;
            layer.attn.ssm_dt_rank = (dt && dt->shape.size() >= 1)
                ? static_cast<int32_t>(dt->shape[0]) : 0;
            layer.attn.ssm_conv_k = (conv && conv->shape.size() >= 1)
                ? static_cast<int32_t>(conv->shape[0]) : 0;
            const int32_t conv_dim = (conv && conv->shape.size() >= 2)
                ? static_cast<int32_t>(conv->shape[1]) : 0;
            const int32_t groups = model.meta().ssm_group_count > 0
                ? model.meta().ssm_group_count : 1;
            layer.attn.ssm_groups = groups;
            layer.attn.ssm_state = (conv_dim > layer.attn.ssm_inner)
                ? (conv_dim - layer.attn.ssm_inner) / (2 * groups) : 0;
        }

        // Granite per-block overrides (all 40 blocks share them).
        if (is_granite) {
            layer.rope.kind = RopeSpec::Kind::None;  // no RoPE anywhere
            layer.ffn.route_softmax = true;          // raw-logits top-k + softmax
            if (layer.attn.kind == AttentionSpec::Kind::Softmax) {
                layer.attn.scale = model.meta().attention_scale;  // 1/128 (0 = default)
            }
        }

        // gpt-oss: swiglu_oai MoE with softmax gating (the MoE kind/n_experts/
        // n_ff/top_k were already set from the ffn_gate_exps tensor above);
        // per-head attention sinks (presence-gated); and period-2 sliding
        // window (reference load_swa_pattern(2): even layers use the window,
        // odd layers attend to the full context). Window width from metadata
        // (0 = all-global fallback).
        if (is_gptoss) {
            layer.ffn.act = FFNSpec::Act::SwiGLU_OAI;
            layer.ffn.route_softmax = true;
            if (has_tensor(model, prefix + "attn_sinks")) {
                layer.attn.has_sinks = true;
            }
            layer.attn.window = (i % 2 == 0) ? model.meta().sliding_window : 0;
        }

        // MiniMax-01: Lightning-attention (linear) layers store a FUSED attn_qkv
        // + attn_gate + attn_norm_2; full-attention layers store split attn_q/k/v.
        // Route by presence — the fused attn_qkv appears only on linear layers.
        // d = per-head dim, derived from the fused QKV width (3*n_head*d).
        // All layers are MoE with softmax-over-top-k gating (route_softmax).
        if (is_minimax) {
            layer.ffn.route_softmax = true;
            if (has_tensor(model, prefix + "attn_qkv")) {
                const llama_tensor_info* qkv = tensor_any(model, prefix + "attn_qkv");
                layer.attn.kind = AttentionSpec::Kind::LinearLa;
                layer.rope.kind = RopeSpec::Kind::None;  // no RoPE on linear layers
                // attn_qkv is [n_embd, 3*n_head*d] (innermost-first: dims[0]=K,
                // dims[1]=N = 3*n_head*d).
                const int32_t qkv_out =
                    (qkv && qkv->shape.size() == 2)
                        ? static_cast<int32_t>(qkv->shape[1]) : 0;
                layer.attn.la_head_dim =
                    (n_head > 0 && qkv_out % (3 * n_head) == 0)
                        ? qkv_out / (3 * n_head) : 0;
            }
        }

        // Kimi-Linear per-layer routing. KDA (gated delta-net) layers store
        // ssm_f_a (route by presence); MLA layers store attn_kv_a_mqa (kind
        // already set to Mla by the presence block above). Both kinds are
        // RoPE-free. The per-head dim d is read from the QKV width — fused
        // attn_qkv is [n_embd, 3*n_head*d], split attn_q is [n_embd, n_head*d]
        // — and the conv kernel from the conv1d tensor (ne[0] = d_conv).
        if (is_kimi_linear) {
            if (has_tensor(model, prefix + "ssm_f_a")) {
                layer.attn.kind = AttentionSpec::Kind::Kda;
                layer.rope.kind = RopeSpec::Kind::None;
                if (const llama_tensor_info* qkv = tensor_any(model, prefix + "attn_qkv");
                    qkv && qkv->shape.size() == 2 && n_head > 0 &&
                    qkv->shape[1] % (3 * n_head) == 0) {
                    layer.attn.kda_head_dim =
                        static_cast<int32_t>(qkv->shape[1] / (3 * n_head));
                } else if (const llama_tensor_info* q =
                               tensor_any(model, prefix + "attn_q");
                           q && q->shape.size() == 2 && n_head > 0 &&
                           q->shape[1] % n_head == 0) {
                    layer.attn.kda_head_dim =
                        static_cast<int32_t>(q->shape[1] / n_head);
                }
                if (const llama_tensor_info* conv =
                        tensor_any(model, prefix + "ssm_conv1d_q");
                    conv && conv->shape.size() >= 1) {
                    layer.attn.kda_conv_k = static_cast<int32_t>(conv->shape[0]);
                }
            } else if (layer.attn.kind == AttentionSpec::Kind::Mla) {
                layer.rope.kind = RopeSpec::Kind::None;  // Kimi MLA: no RoPE
            }
            // MoE layers: the routed_scaling_factor (Kimi 2.446) scales the
            // routed-expert sum (shared experts unscaled).
            if (layer.ffn.kind == FFNSpec::Kind::MoE) {
                layer.ffn.expert_weights_scale = model.meta().expert_weights_scale;
            }
        }

        // Inkling-2: every layer is a conv-augmented no-RoPE attention block
        // (SWA or full) + a situ-beta MoE. Full-attn layers are routed by the
        // presence of the dynamic conv projection (attn_k_conv_proj); they also
        // carry the relative-position bias + per-head qk/rel clips + QKV
        // inp-norms, while SWA layers attend only the sliding window.
        if (is_inkling) {
            layer.attn.kind = AttentionSpec::Kind::Inkling;
            layer.rope.kind = RopeSpec::Kind::None;
            layer.attn.conv_k = model.meta().attn_conv_k;
            layer.attn.gate = true;  // learned sigmoid gate (attn_gate)
            const bool full = has_tensor(model, prefix + "attn_k_conv_proj");
            layer.attn.full_attn = full;
            layer.attn.window = full ? 0 : model.meta().sliding_window;
            // situ-beta MoE: fused gate_up experts + down experts; per-expert
            // width from the down tensor's input dim (innermost-first).
            if (const llama_tensor_info* gu = tensor_any(model, prefix + "ffn_gate_up_exps");
                gu && gu->shape.size() == 3 && gu->shape[2] > 1) {
                layer.ffn.kind = FFNSpec::Kind::MoE;
                layer.ffn.n_experts = static_cast<int32_t>(gu->shape[2]);
                layer.ffn.top_k = model.meta().expert_used_count;
                layer.ffn.act = FFNSpec::Act::Situ;
                layer.ffn.gate_up_fused = true;
                layer.ffn.route_softmax = true;
                layer.ffn.expert_weights_scale = model.meta().expert_weights_scale;
                const llama_tensor_info* down = tensor_any(model, prefix + "ffn_down_exps");
                layer.ffn.n_ff = (down && down->shape.size() >= 1)
                    ? static_cast<int32_t>(down->shape[0]) : model.n_ff();
            }
        }

        // Fused QKV by presence: GPT-2 stores one attn_qkv (split Q|K|V per
        // row); the Llama family stores separate attn_q/k/v. Softmax layers only.
        if (layer.attn.kind == AttentionSpec::Kind::Softmax &&
            has_tensor(model, prefix + "attn_qkv")) {
            layer.attn.qkv_fused = true;
        }

        // Per-head QK norm, by presence (the executor enforces both-or-neither
        // at run time).
        if (has_tensor(model, prefix + "attn_q_norm") &&
            has_tensor(model, prefix + "attn_k_norm")) {
            layer.qk_norm.kind = NormKind::RMS;
        }

        // Gated attention: a learned sigmoid gate on the attention output
        // (attn_out = attn_out * sigmoid(W_gate @ x_normed)). Present in the
        // gated-attention archs (muse-spark / muse-glimmer, qwen35 dense blocks,
        // some Mistral-family models) — NOT in standard Qwen2/3, which have no
        // attn_gate tensor. Detected by presence on Softmax layers only.
        if (layer.attn.kind == AttentionSpec::Kind::Softmax &&
            has_tensor(model, prefix + "attn_gate")) {
            layer.attn.gate = true;
        }
    }

    // MTP block (qwen4): nextn_predict_layers == 1 with a
    // blk.<n_layer>.nextn.eh_proj tensor in the GGUF → one extra full-attention
    // QSA layer beyond the trunk, driven from the trunk's final wide residual
    // (TransformerExecutor::execute_mtp + the speculative-decode driver,
    // ADR 0012). The dispatcher already loads blk.<n_layer>.* under the GGUF
    // names (no renames); only the spec is missing here. It mirrors a trunk
    // full-attention layer — fill_qwen4_layer with i = n_layer never routes
    // recurrent and hands it the next dense kv_slot — plus the same MoE
    // detection the trunk loop's generic block runs. TEKOM_MTP=0 is the
    // kill switch (the graph then has no MTP block and every MTP path is a
    // no-op; the weights still load).
    const char* mtp_env = std::getenv("TEKOM_MTP");
    const bool mtp_env_off = mtp_env != nullptr && std::string(mtp_env) == "0";
    if (is_qwen4 && model.meta().nextn_predict_layers == 1 && !mtp_env_off) {
        const std::string mtp_prefix = "blk." + std::to_string(n_layer) + ".";
        if (has_tensor(model, mtp_prefix + "nextn.eh_proj")) {
            graph.qwen4.mtp = true;
            LayerSpec& m = graph.qwen4.mtp_spec;
            m.ffn.n_ff = model.n_ff();
            if (const llama_tensor_info* exps =
                    tensor_any(model, mtp_prefix + "ffn_gate_exps");
                exps && exps->shape.size() == 3 && exps->shape[2] > 1) {
                m.ffn.kind = FFNSpec::Kind::MoE;
                m.ffn.n_experts = static_cast<int32_t>(exps->shape[2]);
                m.ffn.n_ff = static_cast<int32_t>(exps->shape[1]);
                m.ffn.top_k = model.meta().expert_used_count;
                if (const llama_tensor_info* shexp =
                        tensor_any(model, mtp_prefix + "ffn_gate_shexp");
                    shexp && shexp->shape.size() >= 2) {
                    m.ffn.shared_width = static_cast<int32_t>(shexp->shape[1]);
                }
            }
            fill_qwen4_layer(m, n_layer, mtp_prefix);
        }
    }

    // Naming axis: per-arch GGUF->executor tensor renames (applied by the
    // dispatcher after the ".weight" strip). Every arch uses the standard
    // embedding name; non-standard-name archs add entries here — data, not
    // dispatcher code.
    graph.name_map["tok_embeddings"] = "token_embd";

    // GPT-2 GGUF spellings differ from the executor names for the position
    // table ("position_embd") and the norm biases (GGUF stores X.bias; the
    // executor loads X_b). Without these the learned position table and every
    // LayerNorm beta silently go missing.
    if (is_gpt2) {
        graph.name_map["position_embd"] = "position_embeddings";
        graph.name_map["attn_norm.bias"] = "attn_norm_b";
        graph.name_map["ffn_norm.bias"] = "ffn_norm_b";
        graph.name_map["output_norm.bias"] = "output_norm_b";
    }

    // BERT GGUF spellings (unsloth/BGE): the two per-layer norms are named by
    // what follows them, and the position table uses the GPT-2 spelling.
    // token_embd_norm / token_types / attn biases keep their GGUF names.
    if (is_bert) {
        graph.name_map["position_embd"] = "position_embeddings";
        graph.name_map["attn_output_norm"] = "attn_norm";
        graph.name_map["attn_output_norm.bias"] = "attn_norm_b";
        graph.name_map["layer_output_norm"] = "ffn_norm";
        graph.name_map["layer_output_norm.bias"] = "ffn_norm_b";
    }

    // gpt-oss: the pre-FFN norm is stored as post_attention_norm (the executor
    // loads it as ffn_norm), and the router/expert biases use the executor's
    // "_b" spelling (GGUF stores X.bias). Attention biases keep the literal
    // ".bias" name — the executor fetches those directly, so they pass through.
    if (is_gptoss) {
        graph.name_map["post_attention_norm"] = "ffn_norm";
        graph.name_map["ffn_gate_inp.bias"] = "ffn_gate_inp_b";
        graph.name_map["ffn_gate_exps.bias"] = "ffn_gate_exps_b";
        graph.name_map["ffn_up_exps.bias"] = "ffn_up_exps_b";
        graph.name_map["ffn_down_exps.bias"] = "ffn_down_exps_b";
    }

    // Inkling-2: the situ-beta expert-selection bias is stored as
    // exp_probs_b.bias (GGUF); the executor reads it as a plain FP32 vector
    // under ffn_exp_probs_b.
    if (is_inkling) {
        graph.name_map["exp_probs_b.bias"] = "ffn_exp_probs_b";
    }

    // Kimi-Linear: the KDA decay-rate bias is stored as ssm_dt.bias (GGUF);
    // the executor reads it as a plain FP32 vector under ssm_dt. Scoped here
    // (not global) — Granite's SSM reuses the ssm_dt.bias name for its own bias
    // and reads it under the ".bias" spelling.
    if (is_kimi_linear) {
        graph.name_map["ssm_dt.bias"] = "ssm_dt";
    }

    // qwen3.5: the pre-FFN norm is stored as post_attention_norm (the FFN
    // stage norm loads it as ffn_norm), like gpt-oss. Attention biases keep
    // the literal ".bias" name.
    if (is_qwen35) {
        graph.name_map["post_attention_norm"] = "ffn_norm";
    }

    // gemma4: per-block norm/scale/PLE tensors keep their GGUF spellings; add
    // the executor-side renames so the executor can fetch attn/ffn post-norms,
    // the layer-out scale, and the per-layer embedding weights.
    if (is_gemma4) {
        graph.name_map["post_attention_norm"] = "attn_post_norm";
        graph.name_map["post_ffw_norm"] = "ffn_post_norm";
        graph.name_map["layer_output_scale"] = "out_scale";
        graph.name_map["inp_gate"] = "per_layer_inp_gate";
        graph.name_map["proj"] = "per_layer_proj";
        graph.name_map["post_norm"] = "per_layer_post_norm";
    }

    return graph;
}

}  // namespace tekom
