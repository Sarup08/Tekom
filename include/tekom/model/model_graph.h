#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace tekom {

// ── ModelGraph: the typed layer stack a model is run as ────────────────
//
// Every model the executor runs is a fixed-order stack:
//   embed → (N × layer, repeated loop_factor times) → final-norm → head
// A graph is pure data produced by a per-family *builder* (build_model_graph
// in model_graph_builder.h) from GGUF metadata + tensor presence. The
// executor runs whatever stack the graph describes; backends supply kernels.
//
// This is deliberately NOT a general DAG/IR: no topological sort, no fusion
// passes — all targets are linear decoder stacks (.current_goal.md,
// "Target architecture"). A new arch is a builder filling these specs, plus
// a new *kind* only when a genuinely new sub-layer appears.
//
// Kinds below cover what current builders emit. MoE is in (M5/M6);
// MLA/SSM attention kinds land with their archs (Milestones 6/5).

// Norm applied at a stage (per-head QK norm, pre-projection stage norm, final
// norm). RMS = RMSNorm (Llama/Qwen family, no mean-centering, no bias);
// LayerNorm = mean-centered with an affine gamma+beta (GPT-2 and friends).
enum class NormKind { None, RMS, LayerNorm };

struct NormSpec {
    NormKind kind = NormKind::None;
};

// Position-encoding scheme for one layer's attention.
enum class RopeScaling { Standard, YaRN };

struct RopeSpec {
    enum class Kind { None, RoPE } kind = Kind::RoPE;
    RopeScaling scaling = RopeScaling::Standard;
    float base = 10000.0f;   // rope_theta
    float scale = 1.0f;      // global frequency multiplier (NTK-style)
    // YaRN parameters (used when scaling == YaRN), from GGUF rope_scaling.*:
    double ext_factor = -1.0;  // -1 = unset (auto)
    double attn_factor = 1.0;
    double beta_fast = 32.0;
    double beta_slow = 1.0;
    int32_t orig_ctx = 0;      // context length the base frequencies target
    // Qwen3.5 (IMROPE): rotate only the first n_rot dims with NeoX pairing
    // (j, j + n_rot/2) instead of consecutive pairing over the full head_dim.
    // n_rot <= 0 = rotate the whole head_dim (default, consecutive pairing).
    int32_t n_rot = 0;
    bool neox_pairs = false;
};

struct EmbedSpec {
    int32_t n_embd = 0;
    int32_t n_vocab = 0;
    // 0 = use n_vocab. Inkling-2: the token_embd/output matrices are n_vocab
    // (padded) wide; the LM-head logits are dropped to this (the unpadded
    // tokenizer size) and sampling runs over it.
    int32_t n_vocab_unpadded = 0;
    bool tie_to_head = false;              // embedding matrix doubles as LM head
    bool add_positional_embeddings = false; // classic GPT-2/GPT-J family adds
                                            // sinusoidal embeddings to tokens
    // Embedding-stage LayerNorm applied after token+position(+segment) adds
    // (XLM-R/BGE style "token_embd_norm"; None for all decoder archs).
    NormKind embed_norm = NormKind::None;
    // BERT segment/type embeddings: add the token_types row 0 (single-segment
    // inputs) to the embedding sum. Presence-gated (BGE/RoBERTa store the
    // tensor; classic decoders do not).
    bool add_segment_embeddings = false;
    // Multiplier applied after the embedding lookup (granitehybrid
    // embedding_multiplier = 12; 1.0 everywhere else).
    float scale = 1.0f;
};

struct AttentionSpec {
    // Softmax = standard causal attention (GQA when n_head_kv < n_head).
    // Shortconv = LFM2-style convolution block replacing attention.
    // Mla = DeepSeek-V2 latent attention: q = W_q@h -> n_head*(qk_nope+qk_rope);
    //       kv_a = W_kv_a@h -> [kv_lora_rank latent | qk_rope shared k-rope];
    //       latent RMSNorm -> kv_b -> n_head*qk_nope k_nope + n_head*v_dim v.
    //       K per head = concat(k_nope, shared k_rope) = head_dim dims, so the
    //       KV cache and flash run at head_dim with V zero-padded to it and
    //       sliced back to v_dim before the output projection.
    // Ssm = Mamba2 selective-SSM block replacing attention (granitehybrid).
    // LinearLa = MiniMax-01 Lightning attention (decay-gated linear attention,
    //   recurrent): a per-head d×d state; out = S@(Q·q_decay) + V·(K·Q), then
    //   RMS over [n_head·d] + sigmoid gate + O-proj. No RoPE, no KV cache.
    // Kda = Kimi-Linear "Kimi Delta Attention" (gated delta-net): causal conv on
    //   Q/K/V, L2-normed q/k, a per-head d×d state run as a gated delta-rule
    //   recurrence (S = S·diag(exp g); S += k⊗(β·(v−Sᵀk)); o = Sᵀ·(q/√d)), then
    //   an o_norm·sigmoid(gate) output. No RoPE, no KV cache.
    // Qwen35Recr = Qwen3.5 gated delta net: causal depthwise conv over the fused
    //   Q|K|V buffer, per-v-head scalar gate (softplus(alpha+dt)*ssm_a), L2-norm
    //   on q/k, a per-v-head [d×d] state run as the gated delta-rule recurrence
    //   (s *= exp g; sk = sᵀk; d = (v−sk)·β; s += k⊗d; o = sᵀ(q/√d)), then a
    //   z-gated RMS-normed output. No RoPE, no KV cache.
    enum class Kind { Softmax, Shortconv, Mla, Ssm, LinearLa, Kda, Inkling, Qwen35Recr, Qwen4Recr } kind = Kind::Softmax;
    int32_t n_head = 0;
    int32_t n_head_kv = 0;
    int32_t head_dim = 0;  // Softmax/Shortconv: per-head dim. Mla: q/k width
                           // (qk_nope_dim + qk_rope_dim) = KV cache + flash dim.
    bool gate = false;   // learned sigmoid output gate on the attention result (Qwen3)
    // true = single fused attn_qkv weight [n_embd, q_dim+2*kv_dim] split into
    // Q|K|V per row (GPT-2); false = separate attn_q/attn_k/attn_v (Llama family).
    bool qkv_fused = false;
    // true (default) = causal (decoder) mask; false = full bidirectional
    // attention (BERT/encoder track, Milestone 7).
    bool causal = true;
    // Mla (kind == Mla) only:
    int32_t kv_lora_rank = 0;  // latent width c (attn_kv_a_mqa output minus rope)
    int32_t qk_nope_dim = 0;   // no-RoPE part of q/k per head
    int32_t qk_rope_dim = 0;   // RoPE part (shared k-rope across heads)
    int32_t v_dim = 0;         // value width per head (O-proj input = n_head*v_dim)
    // Softmax only: override the softmax scale (granitehybrid stores 1/128,
    // not 1/sqrt(head_dim)); 0.0 = the usual 1/sqrt(head_dim).
    float scale = 0.0f;
    // Softmax only: sliding-window attention (gpt-oss). 0 = full causal context;
    // >0 = each query attends only to the last `window` key positions (plus the
    // sinks, which are always attended). gpt-oss even layers use 128, odd 0.
    int32_t window = 0;
    // Softmax only: per-head attention sinks (gpt-oss, StreamingLLM-style). Each of
    // the n_heads rows adds a virtual always-attended token scored by the head's
    // sink logit, with NO V contribution: it seeds the softmax max and adds
    // exp(sink - max) to the denominator. The executor fetches the attn_sinks
    // weight (shape n_head) and passes it when this is true.
    bool has_sinks = false;
    // Ssm (kind == Ssm) only, all shape-derived by the builder:
    int32_t ssm_inner = 0;   // d_inner (gate/x width; = n_heads * d_head)
    int32_t ssm_state = 0;   // d_state (SSM state width per head)
    int32_t ssm_groups = 1;  // mamba_n_groups (B/C grouping; 1 here)
    int32_t ssm_conv_k = 0;  // causal conv kernel width
    int32_t ssm_dt_rank = 0; // mamba_n_heads (per-head d/dt width; d_head =
                             // ssm_inner / ssm_dt_rank)
    // LinearLa (kind == LinearLa) only, shape-derived by the builder:
    int32_t la_head_dim = 0;  // per-head dim d (state is [n_head, d, d]; the
                              // fused QKV projects to 3*n_head*d). = the
                              // full-attn kv head dim (n_embd_head_la).
    // Kda (kind == Kda) only, shape-derived by the builder:
    int32_t kda_head_dim = 0; // per-head dim d (state [n_head, d, d]; d_inner =
                              // n_head*d; Q/K/V each [d_inner]). n_embd_head_kda.
    int32_t kda_conv_k = 0;   // causal conv kernel width (ssm_d_conv; 4 in Kimi).
    // Inkling (kind == Inkling) only, shape-derived by the builder:
    int32_t conv_k = 0;      // causal conv kernel width (shortconv l_cache = 4)
    bool full_attn = false;  // true = full-context layer (relative bias + per-head
                             // qk/rel clips + dynamic conv proj + QKV inp-norms);
                             // false = sliding-window layer (window = sliding_window)
    // Qwen3.5 full-attention layers (kind == Softmax): a SINGLE fused
    //   attn_q weight [n_embd, 2*head_dim*n_head] holds Q and the
    //   sigmoid gate (per head: [Q(head_dim)|gate(head_dim)]). qkv_fused is
    //   for GPT-2-style [Q|K|V] rows and does NOT apply. The gate is applied
    //   to the attention output before the O projection (attn_out * sigmoid(gate)).
    bool fused_q_gate = false;
    // Qwen4 full-attention layers only (kind == Softmax): QSA sparse attention.
    //   >0 = the layer scores blocks of qsa_compress cells (+ the incomplete
    //   tail) with the indexer and runs masked dense attention over the selected
    //   cells; 0 = dense causal. The reference requires all QSA layers to share
    //   one ratio (Qwen4Spec::compress_ratio).
    int32_t qsa_compress = 0;
    // KV-cache slot for this layer (-1 = the layer carries no KV cache;
    // recurrent layers, or any layer whose kind never touches the cache).
    // Full-attention layers in hybrid stacks get a dense 0..N-1 slot index.
    int32_t kv_slot = -1;
    // Qwen3.5 recurrent layers (kind == Qwen35Recr), shape-derived by the builder:
    int32_t recr_k_heads = 0;   // num_k_heads (ssm_group_count; 16 in Qwen3.5-4B)
    int32_t recr_v_heads = 0;   // num_v_heads (ssm_time_step_rank; 32 in Qwen3.5-4B)
    int32_t recr_head_dim = 0;  // per-head dim d (ssm_state_size; 128 in Qwen3.5-4B)
    int32_t recr_conv_k = 0;    // causal conv kernel width (ssm_conv_kernel; 4)
};

struct FFNSpec {
    // Dense = plain gated/plain FFN. MoE = top-k routed experts + optional
    // always-on shared expert(s) (M5/M6: granitehybrid, deepseek2).
    enum class Kind { Dense, MoE } kind = Kind::Dense;
    int32_t n_ff = 0;  // Dense: intermediate width. MoE: PER-EXPERT width.
    // SwiGLU = gated (h = down @ (swish(gate@x) ⊙ up@x), Llama/Qwen family).
    // SwiGLU_OAI = gpt-oss gated (h = down @ (gate@x/(1+e^-1.702 gate@x) ⊙
    // (clamp(up@x,-7,7)+1)); biases on all three expert tensors).
    // GELU = plain GPT-2 FFN (h = down @ gelu(up@x + up_b) + down_b; no gate
    // tensor, biases present).
    // GeGlu = gemma4 gated GELU FFN (h = down @ (gelu(gate@x) ⊙ up@x); no biases).
    enum class Act { SwiGLU, SwiGLU_OAI, GELU, GeGlu, Situ } act = Act::SwiGLU;
    // MoE (kind == MoE) only:
    int32_t n_experts = 0;     // routed expert count (expert-major 3D tensors)
    int32_t top_k = 0;         // experts per token
    int32_t shared_width = 0;  // 0 = no shared experts; else total width of
                               // the fused shared tensor — N shared experts of
                               // equal width sum to one plain SwiGLU of this
                               // width (h@W_down^T over stacked rows = the sum
                               // of the per-expert downs), so it runs as dense.
    // false (default) = DeepSeek-V2 routing: sigmoid on all logits, top-k,
    // normalize the selected weights. true = Granite routing: top-k by RAW
    // logits (tie -> lower index), softmax over just the k selected logits.
    bool route_softmax = false;
    // MoE only: multiplier on the routed-expert output (routed_scaling_factor;
    // Kimi-Linear 2.446 with moe_renormalize). 1.0 = no extra scaling (the
    // route_softmax weights already sum to 1).
    float expert_weights_scale = 1.0f;
    // MoE only (Inkling): gate and up projections FUSED in one expert tensor
    // ffn_gate_up_exps [n_embd, 2*n_ff, E]; false = separate ffn_gate_exps/up_exps.
    bool gate_up_fused = false;
};

struct LayerSpec {
    AttentionSpec attn;
    FFNSpec ffn;
    RopeSpec rope;
    NormSpec qk_norm;             // per-head RMSNorm on q/k before RoPE (Qwen/Gemma)
    NormSpec pre_norm{NormKind::RMS};  // attn/FFN stage norm (default RMS; GPT-2
                                       // sets LayerNorm — gamma+beta, no RoPE family)
    double attn_out_scale = 1.0;  // Gemma "s" factor on the attention output
    // gemma4 (Track 3) per-layer knobs. Defaults leave every other arch untouched.
    NormSpec attn_post_norm;      // RMS with weight, applied post O-proj (before residual)
    NormSpec ffn_post_norm;       // RMS with weight, applied post FFN (before residual)
    bool v_norm = false;          // weightless V RMS-norm (eps only, no weight) after V reshape
    bool proportional_rope = false;  // full layers only: use the shared rope_freqs tensor
    // DFlash2 (draft model) per-layer knob: this layer carries the conv-augmented
    // pair (attn_conv_base/proj + ffn_conv_base/proj). The executor applies the
    // per-token dynamic grouped conv BEFORE and AFTER the attention output and
    // BEFORE and AFTER the FFN output (one coefficient projection per pair,
    // shared by both sides). Presence-gated by the builder.
    bool dflash_conv = false;
};

struct HeadSpec {
    bool use_lm_head = true;  // false = pooler/classifier head (BERT track)
    // Divisor applied to the LM-head logits (granitehybrid logits_scaling =
    // 6; 1.0 everywhere else).
    float logit_scale = 1.0f;
    // Soft-cap (Inkling final_logit_softcapping = 30): logits = c*tanh(l/c);
    // 0 = no softcap.
    float logit_softcap = 0.0f;
};

// gemma4 arch-wide knobs (the per-layer attention/FFN knobs live in the
// LayerSpec; these are shared across the whole stack). active=false for every
// other arch. See llama_model_meta for the GGUF source of each field.
struct Gemma4Spec {
    bool active = false;
    int32_t ple_dim = 0;                  // per-layer embedding width (256 for E2B)
    int32_t n_layer_kv_from_start = 0;    // first shared-KV layer (15 = n_layer - 20)
};

// Qwen3.5 arch-wide knobs (the per-layer attention/FFN knobs live in the
// LayerSpec; these are shared across the whole stack). active=false for every
// other arch. See llama_model_meta for the GGUF source of each field.
struct Qwen35Spec {
    bool active = false;
    int32_t rope_dimension_count = 0;     // n_rot (rotated dims; 64 in Qwen3.5-4B)
    std::vector<int32_t> rope_sections;   // [t, h, w, e] (4 sections; [11,11,10,0])
    int32_t full_attention_interval = 4;  // every 4th layer is full attention
    int32_t key_length = 0;               // full-attention head_dim (256)
    int32_t value_length = 0;             // full-attention head_dim (256)
};

// Qwen4 (qwen4exp) arch-wide knobs (the per-layer attention/FFN knobs live in
// the LayerSpec; these are shared across the whole stack). active=false for
// every other arch. See llama_model_meta for the GGUF source of each field.
struct Qwen4Spec {
    bool active = false;
    // HyperConnections: the residual is hc_count parallel streams of n_embd
    // (wide: 4*2048 = 8192), initialized as hc copies of the token embedding.
    // Each sublayer mixes the streams (grouped RMSNorm + down/SiLU/up gate +
    // mean) and scatters back (2*sigmoid(inject) broadcast add).
    int32_t hc_count = 1;
    int32_t hc_low_rank = 0;
    // QSA sparse attention (full-attention layers): the indexer scores blocks of
    // compress_ratio cells via a pooled key; top_k selects blocks + the tail.
    // One compress ratio for the whole model (the reference requires it).
    int32_t indexer_head_count = 0;
    int32_t indexer_key_length = 0;
    int32_t indexer_top_k = 0;
    int32_t compress_ratio = 0;       // QSA block size (0 = no QSA layer)
    // PLE n-gram hash embeddings: each token gathers ple_n_heads rows of the
    // per_layer_token_embd engram via a host-side int64 XOR hash, then a
    // key/value project + grouped-norm + signed-sqrt sigmoid gate + dilated
    // depthwise conv, added to the residual at the PLE layers.
    int32_t ple_ngram_size = 0;
    int32_t ple_heads_per_ngram = 0;
    int32_t ple_n_heads = 0;          // (ngram_size - 1) * heads_per_ngram
    int32_t ple_head_dim = 0;         // embedding_length_per_layer_input
    int32_t ple_conv_kernel = 0;
    int32_t ple_eos_token_id = 0;
    int32_t ple_image_token_id = 0;
    std::vector<int32_t> ple_layers;               // the PLE layer indices
    std::vector<int32_t> ple_head_offsets;         // engram row-range starts
    std::vector<int32_t> ple_head_vocab_sizes;     // engram row-range sizes
    std::vector<int64_t> ple_layer_multipliers;    // n-gram hash multipliers
    // MRoPE + full-attention geometry (mirrored onto each full layer's rope spec).
    int32_t rope_dimension_count = 0;   // n_rot (rotated dims)
    std::vector<int32_t> rope_sections; // [t, h, w, e] (4 sections)
    int32_t full_attention_interval = 4;
    int32_t key_length = 0;             // full-attention head_dim
    int32_t value_length = 0;
    // MTP (multi-token prediction): when nextn_predict_layers == 1 and the GGUF
    // carries a blk.<n_layer>.nextn.* block, the model has one extra full-attn
    // QSA layer beyond the trunk. It is driven from the trunk's final wide
    // residual by the executor's MTP path + the speculative-decode driver
    // (ADR 0012). mtp_spec mirrors a trunk full-attention layer; its kv_slot
    // continues the dense numbering.
    bool mtp = false;
    LayerSpec mtp_spec;
};

// Inkling-2 arch-wide knobs (the per-layer attention/FFN knobs live in the
// LayerSpec; these are shared across the whole stack). active=false for every
// other arch. See llama_model_meta for the GGUF source of each field.
struct InklingSpec {
    bool active = false;
    int32_t loop_start = 0, loop_end = 0, n_passes = 1, gate_rank = 0;
    bool varying = false;
    int32_t attn_res_block_size = 0;
    int32_t attn_conv_k = 0;
    int32_t relative_length = 0;
    int32_t relative_extent = 0;
    float relative_clip = 0.0f;
    float qk_clip = 0.0f;
    int32_t log_scale_floor = 0;
    float log_scale_alpha = 0.0f;
    float situ_beta = 0.0f;
    float situ_linear_beta = 0.0f;
};

// DFlash2 arch-wide knobs (block-diffusion draft model for two-model
// speculative decoding; the per-layer knobs live in the LayerSpec). active=false
// for every other arch. See llama_model_meta for the GGUF source of each field.
// The draft GGUF carries NO token_embd/output tensors — the executor borrows the
// target model's (upstream: ctx_other) — and the selector codebooks are
// [rank, n_vocab] rows in the UNPADDED vocab space (the converter slices them).
struct DFlash2Spec {
    bool active = false;
    int32_t block_size = 0;               // dflash.block_size (8); drafts block_size-1
    int32_t conv_kernel = 0;              // dflash.conv_kernel_size (2 taps)
    int32_t conv_group = 0;               // dflash.conv_group_size (channels per group)
    int32_t selector_rank = 0;            // dflash.selector_rank (codebook width)
    int32_t selector_top_k = 0;           // dflash.selector_top_k (candidates per position)
    bool selector_softcap_post = false;   // softcap the lattice scores, not the logits
    int32_t mask_token_id = 0;            // tokenizer.ggml.mask_token_id
    std::vector<int32_t> target_layer_ids; // dflash.target_layers (target logical ids)
    int32_t n_embd_inp = 0;               // target_layer_ids.size() * n_embd (fusion input width)
    float logit_softcap = 0.0f;           // dflash.final_logit_softcapping (30)
};

struct ModelGraph {
    EmbedSpec embed;
    std::vector<LayerSpec> layers;  // one per block, run in order
    NormSpec final_norm;            // builder sets explicitly (RMS for all today)
    float norm_eps = 1e-6f;         // LayerNorm epsilon (GGUF attention.layer_norm_eps)
    // Multiplier on each sublayer output before its residual add (granitehybrid
    // residual_multiplier = 0.22 on BOTH attention/SSM and FFN; 1.0 elsewhere).
    float residual_scale = 1.0f;
    // When true (MiniMax-01) the residual stream carries the SCALED STAGE-NORMED
    // input, not the raw input: out = sublayer(RMS(x)) + residual_scale*RMS(x).
    // The raw x is dropped from the residual. false (default) = the usual
    // out = x + residual_scale*sublayer(x).
    bool residual_is_normed = false;
    HeadSpec head;
    int32_t loop_factor = 1;        // >1 = stack repeated, weights shared (Dory)
    InklingSpec inkling;            // Inkling-2 arch-wide knobs (active only for INKLING2)
    Gemma4Spec gemma4;              // gemma4 arch-wide knobs (active only for GEMMA4)
    Qwen35Spec qwen35;              // qwen3.5 arch-wide knobs (active only for QWEN35)
    Qwen4Spec qwen4;                // qwen4 arch-wide knobs (active only for QWEN4)
    DFlash2Spec dflash2;            // dflash2 arch-wide knobs (active only for DFLASH2)
    // Naming axis: gguf tensor name -> executor weight name, applied by the
    // weight dispatcher after the ".weight" suffix strip. The builder fills
    // the arch's rules (base rule for every arch: tok_embeddings ->
    // token_embd); an empty map passes names through unchanged.
    std::unordered_map<std::string, std::string> name_map;
};

}  // namespace tekom
