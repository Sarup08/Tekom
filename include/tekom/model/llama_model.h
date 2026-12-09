#pragma once
#include <vector>
#include <cstdint>
#include <string>
#include <map>
#include <memory>
#include <stdexcept>
#include "tekom/ir/raw_bytes.h"
#include "tekom/core/types.h"
#include "tekom/core/tensor.h"
#include "tekom/core/memory.h"

namespace tekom {

class ITokenizer;

/**
 * @brief Quantization types for GGUF models (reference-implementation compatible).
 */
enum class llama_quant_type : uint8_t {
    F32     = 0,
    F16     = 1,
    Q4_0    = 2,
    Q4_1    = 3,
    Q5_0    = 6,
    Q5_1    = 7,
    Q8_0    = 8,
    Q8_1    = 9,
    Q2_K    = 10,
    Q3_K    = 11,
    Q4_K    = 12,
    Q5_K    = 13,
    Q6_K    = 14,
    Q8_K    = 15,
    IQ2_XXS = 16,
    IQ2_XS  = 17,
    IQ3_XXS = 18,
    IQ1_S   = 19,
    IQ4_NL  = 20,
    IQ3_S   = 21,
    IQ2_S   = 22,
    IQ4_XS  = 23,
    I8      = 24,
    I16     = 25,
    I32     = 26,
    I64     = 27,
    F64     = 28,
    IQ1_M   = 29,
    BF16    = 30,
    TQ1_0   = 34,
    TQ2_0   = 35,
    MXFP4   = 39,
    NVFP4   = 40,
    Q1_0    = 41,
    Q2_0    = 42,
    // tekom-specific types that are NOT real current reference types. Isolated in
    // 100+ so they never collide with a real reference type byte (this enum mirrors
    // QuantType in tekom/core/types.h and is cast to/from it by numeric value,
    // so the two must stay identical).
    Q1_0_LEGACY = 100,  // legacy, QK=32
    Q2_0_LEGACY = 101,  // legacy, QK=64 bf16 scale (real Q2_0 = byte 42 uses f16)
    Q2_1     = 102,  // legacy
    Q3_0     = 103,  // legacy
    Q3_1     = 104,  // legacy
    Q6_0     = 105,  // 4-bit-proprietary; NOT the classic 6-bit Q6_0 (byte 42 = Q2_0)
    IQ8_S    = 106,  // not a reference type
    FP8_E4M3 = 107,  // tekom-specific fp8
    FP8_E5M2 = 108,  // tekom-specific fp8
};

/**
 * @brief Model architecture type.
 */
enum class llama_arch : uint8_t {
    OTHER,
    LLAMA,
    FALCON,
    BAICHUAN,
    GROK,
    GPT2,
    GPTJ,
    GPT_BIGCODE,
    MPT,
    BLOOM,
    STABLELM,
    PHI2,
    PHI3,
    QWEN2,
    QWEN2MOS,
    ERNIE4_5,
    PLATERO,
    MISTRAL,
    COSMO,
    COHERE,
    DEEPSEEK2,
    LFM2,
    BERT,      // encoder-only (bge/RoBERTa family): non-causal attention, no final norm
    NOMIC_BERT,   // nomic-embed: BERT + RoPE
    GRANITE_HYBRID, // granite-4.0-h: Mamba2 SSM + GQA blocks, all-MoE, no RoPE
    GPT_OSS,       // openai gpt-oss: GQA + MoE (swiglu_oai, softmax gating),
                   // per-head attention sinks, period-2 sliding-window/global
                   // attention, YaRN RoPE
    MINIMAX_01,    // MiniMax-01: hybrid Lightning (linear) attention + full GQA
                  // every 8th layer, all-MoE, scaled norm-residual,
    KIMI_LINEAR,   // Kimi-Linear: hybrid KDA (gated delta-net) + no-RoPE MLA,
                   // leading dense FFN then MoE
    INKLING2,      // Inkling-2: looped hybrid SWA/full no-RoPE attention
                   // (conv + relative bias + per-head sinks + depth-mixing) +
                   // situ-beta MoE, cross-pass depth control over the core
    GEMMA4,        // Gemma-4: SWA/dense hybrid, proportional rope (full layers),
                   // V RMS-norm, attn/ffn post-norms, PLE (per-layer embeddings),
                   // shared-KV layers, MoE router, final logit softcap
    QWEN35,        // Qwen3.5: MRoPE (4-section) + gated-delta-net recurrent layers,
                   // fused QKV (q=2*head_dim per head), per-layer attn routing
    QWEN4,         // Qwen4 (qwen4exp): HyperConnections wide residual + hybrid
                   // gated-delta-net SSM / QSA-indexed full attention + PLE n-gram
                   // engram embeddings + MoE with a shared expert
    DFLASH2        // DFlash2: block-diffusion DRAFT model (two-model speculative
                   // decoding) — fusion input from target hidden states, conv-
                   // augmented sliding-window non-causal attention, candidate-
                   // selector head; borrows the target's token_embd/output
};

/**
 * @brief Configuration for a llama model.
 */
struct llama_model_config {
    std::string model_path;
    std::string model_alias;
    std::string lora_path;
    std::map<std::string, float> lora_scales;
    int32_t n_gpu_layers = 0;
    std::string tensor_split;
    bool flash_attn = false;
    // KV cache storage type: f32 (default), f16, bf16, q8_0, q4_0, q5_0, q4_1, q5_1.
    // K/V are stored in this type; f32 matches the historical FP32-resident cache.
    std::string kv_cache_type = "f32";
    int32_t ctx_size = 4096;
    int32_t batch_size = 512;
    uint64_t seed = 1234;
    bool memory_f16 = true;
    bool no_mmap = false;
    // Opt-in zero-copy weight loading: borrow raw bytes from a live mmap instead
    // of copying them into host RAM. Env var TEKOM_ZERO_COPY_WEIGHTS=1 also works.
    bool zero_copy = false;
    bool mlock = false;
    float rope_freq_base = 10000.0f;
    float rope_freq_scale = 1.0f;
    float yarn_ext_factor = -1.0f;
    float yarn_attn_factor = 1.0f;
    float yarn_beta_fast = 32.0f;
    float yarn_beta_slow = 1.0f;
    int32_t yarn_orig_ctx = 0;
    float defrag_threshold = -1.0f;
};

/**
 * @brief Metadata for a single model tensor.
 */
struct llama_tensor_info {
    std::string name;
    std::vector<int64_t> shape;
    llama_quant_type quant;
    DType dequantized_dtype = DType::FLOAT32;
    size_t offset = 0;
    size_t size = 0;
    // Raw quantized bytes as stored in the gguf file, preserved verbatim.
    // Owned (eager) or borrowed (zero-copy).
    tekom::RawBytes raw_data;
};

/**
 * @brief Metadata for the entire model.
 */
struct llama_model_meta {
    std::string name;
    std::string architecture;
    llama_arch arch_id = llama_arch::OTHER;
    int32_t n_vocab = 0;
    // Padded vocabulary (Inkling-2: the token_embd/output matrices are this
    // wide); the LM-head logits are dropped to n_vocab_unpadded and sampling
    // runs over it. 0 = not present (every other arch) -> use n_vocab.
    int32_t n_vocab_unpadded = 0;
    int32_t n_ctx_train = 0;
    int32_t n_embd = 0;
    int32_t n_layer = 0;
    int32_t n_head = 0;
    int32_t n_head_kv = 0;
    int32_t n_ff = 0;
    // MoE (M5/M6, GGUF {arch}.expert_* / leading_dense_block_count): routed
    // expert count, top-k, per-expert width, always-on shared expert count,
    // and the number of leading dense-FFN blocks (DeepSeek-V2 block 0).
    int32_t expert_count = 0;
    int32_t expert_used_count = 0;
    int32_t expert_ff = 0;
    int32_t expert_shared_count = 0;
    int32_t leading_dense_block_count = 0;
    // MoE routed-expert scaling factor (Kimi-Linear routed_scaling_factor =
    // 2.446): multiplies the routed experts' normalized weighted sum (the
    // shared experts are unscaled). 1.0 = no extra scaling (DeepSeek-V2).
    float expert_weights_scale = 1.0f;
    // SSM (granitehybrid): conv-state groups (GGUF ssm.group_count).
    int32_t ssm_group_count = 1;
    // Arch-wide scale knobs (granitehybrid; defaults leave every other arch
    // bit-identical). embedding_scale multiplies the token embeddings;
    // residual_scale multiplies each sublayer output before its residual add;
    // logit_scale DIVIDES the LM-head logits; attention_scale overrides the
    // softmax scale (0 = the usual 1/sqrt(head_dim)).
    float embedding_scale = 1.0f;
    float residual_scale = 1.0f;
    float logit_scale = 1.0f;
    float attention_scale = 0.0f;
    // Sliding-window attention width (gpt-oss attention.sliding_window = 128);
    // 0 = the arch has no per-layer window. The gpt-oss builder applies it to
    // even layers; odd layers attend to the full context.
    int32_t sliding_window = 0;
    // Inkling-2 arch-specific knobs (inkling2_loop.* GGUF keys; defaults leave
    // every other arch untouched). The decoder loops the core band [loop_start,
    // loop_end) loop_count times: n_slot = n_layer + (loop_count-1)*(loop_end-
    // loop_start) cache slots, weights shared per physical layer. Attention is
    // no-RoPE with a relative-position bias, per-head sinks, and a short causal
    // conv (attn_conv_k); SWA layers use sliding_window, full layers attend the
    // whole context. The FFN is MoE with the "situ" beta activation;
    // final_logit_softcapping soft-caps the LM-head logits.
    int32_t loop_start = 0;
    int32_t loop_end = 0;
    int32_t loop_count = 1;
    int32_t loop_gate_rank = 0;
    bool loop_varying = false;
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
    float final_logit_softcapping = 0.0f;
    float norm_eps = 1e-6f;   // LayerNorm epsilon (GGUF attention.layer_norm_eps)
    float freq_base = 10000.0f;
    float freq_scale = 1.0f;
    // gemma4 (Track 3): GGUF gemma4.* keys. 1 = SWA layer, 0 = full attention.
    // All defaults leave every other arch bit-identical.
    int32_t shared_kv_layers = 0;                       // gemma4.attention.shared_kv_layers
    std::vector<bool> sliding_window_pattern;           // gemma4.attention.sliding_window_pattern
    int32_t key_length_swa = 0;                         // gemma4.attention.key_length_swa
    int32_t value_length_swa = 0;                       // gemma4.attention.value_length_swa
    int32_t rope_dimension_count = 0;                   // gemma4.rope.dimension_count (full layers)
    int32_t rope_dimension_count_swa = 0;               // gemma4.rope.dimension_count_swa (SWA layers)
    int32_t embedding_length_per_layer_input = 0;       // gemma4.embedding_length_per_layer_input (PLE)
    float rope_freq_base_swa = 0.0f;                    // gemma4.rope.freq_base_swa
    std::vector<int32_t> layer_ff;                      // gemma4.feed_forward_length (per-layer)
    // Qwen3.5 (Track 3): GGUF qwen35.* keys. All defaults leave every other
    // arch bit-identical. n_layer is trunk-only (block_count - nextn).
    int32_t rope_dimension_count_qwen35 = 0;            // qwen35.rope.dimension_count (n_rot)
    std::vector<int32_t> rope_sections;                 // qwen35.rope.dimension_sections (4)
    int32_t full_attention_interval = 4;                // qwen35.full_attention_interval
    int32_t key_length = 0;                             // qwen35/dflash attention.key_length (head width; dflash: 128 ≠ n_embd/n_head)
    int32_t value_length = 0;                           // qwen35/dflash attention.value_length
    int32_t ssm_conv_k = 0;                             // qwen35.ssm.conv_kernel
    int32_t ssm_state = 0;                              // qwen35.ssm.state_size (head dim)
    int32_t ssm_time_step_rank = 0;                     // qwen35.ssm.time_step_rank (v-head count)
    int32_t nextn_predict_layers = 0;                   // qwen35.nextn_predict_layers (MTP, out of scope)
    // Qwen4 (qwen4exp) arch-specific knobs (GGUF qwen4exp.* keys; defaults leave
    // every other arch untouched). qwen4 REUSES qwen3.5's MRoPE fields
    // (rope_dimension_count_qwen35 / rope_sections), full_attention_interval,
    // key/value_length, ssm_conv_k/state/time_step_rank, nextn_predict_layers,
    // and embedding_length_per_layer_input; ssm_group_count / expert_count /
    // expert_used_count / expert_ff are read globally. The new knobs below are
    // HyperConnections (hc_count streams widen the residual to hc_count*n_embd),
    // the QSA sparse-attention indexer + per-layer compress ratios, and the PLE
    // n-gram hash embeddings that gather from the per_layer_token_embd engram.
    int32_t hc_count = 1;                  // qwen4exp.hyper_connection.count (residual streams)
    int32_t hc_low_rank = 0;               // qwen4exp.hyper_connection.low_rank
    int32_t indexer_head_count = 0;        // qwen4exp.attention.indexer.head_count
    int32_t indexer_key_length = 0;        // qwen4exp.attention.indexer.key_length
    int32_t indexer_top_k = 0;             // qwen4exp.attention.indexer.top_k
    int32_t ssm_inner_size = 0;            // qwen4exp.ssm.inner_size (d_inner)
    int32_t expert_shared_ff = 0;          // qwen4exp.expert_shared_feed_forward_length
    std::vector<int32_t> recurrent_layers; // qwen4exp.attention.recurrent_layers (1=SSM, 0=full attn)
    std::vector<int32_t> compress_ratios;  // qwen4exp.attention.compress_ratios (QSA block; 0=none)
    // PLE n-gram hash embeddings (gather from the per_layer_token_embd engram):
    int32_t ple_ngram_size = 0;            // qwen4exp.ple.ngram_size
    int32_t ple_heads_per_ngram = 0;       // qwen4exp.ple.heads_per_ngram
    int32_t ple_conv_kernel = 0;           // qwen4exp.ple.conv_kernel
    int32_t ple_eos_token_id = 0;          // qwen4exp.ple.eos_token_id
    int32_t ple_image_token_id = 0;        // qwen4exp.ple.image_token_id
    std::vector<int32_t> ple_layers;       // qwen4exp.ple.layers (PLE layer indices)
    std::vector<int32_t> ple_head_offsets; // qwen4exp.ple.head_offsets (engram row starts)
    std::vector<int32_t> ple_head_vocab_sizes; // qwen4exp.ple.head_vocab_sizes
    std::vector<int64_t> ple_layer_multipliers; // qwen4exp.ple.layer_multipliers (exceed int32)
    // DFlash2 (dflash.* GGUF keys — block-diffusion draft model for two-model
    // speculative decoding; the head variant is told apart by tensor presence in
    // the builder). Defaults leave every other arch untouched.
    int32_t dflash_block_size = 0;            // dflash.block_size (8)
    int32_t dflash_conv_kernel = 0;           // dflash.conv_kernel_size (2)
    int32_t dflash_conv_group = 0;            // dflash.conv_group_size (16)
    int32_t dflash_selector_rank = 0;         // dflash.selector_rank (256)
    int32_t dflash_selector_top_k = 0;        // dflash.selector_top_k (16)
    bool dflash_selector_softcap_post = false; // dflash.selector_softcap_after_correction
    bool dflash_causal = true;                // dflash.attention.causal (false = block-diffusion)
    std::vector<int32_t> dflash_swa_pattern;  // dflash.attention.sliding_window_pattern
    std::vector<int32_t> dflash_target_layers; // dflash.target_layers (target logical ids)
    int32_t dflash_mask_token_id = 0;         // tokenizer.ggml.mask_token_id
    float rope_scaling_yarn_ext_factor = -1.0f;
    float rope_scaling_yarn_attn_factor = 1.0f;
    float rope_scaling_yarn_beta_fast = 32.0f;
    float rope_scaling_yarn_beta_slow = 1.0f;
    int32_t rope_scaling_orig_ctx = 0;
    bool rope_scaling_type = false; // false=linear, true=yarn
    std::string tokenizer_model;
    std::vector<std::string> tokenizer_pre;
    // Chat template ("tokenizer.chat_template" GGUF key, or a sibling
    // tokenizer_config.json's `chat_template`). The server applies it to
    // messages instead of the hardcoded role:content format when present.
    std::string chat_template;
};

/**
 * @brief Holds model weights, quantization metadata, and layer configurations.
 *
 * Corresponds to the reference implementation's llama_model. Manages the full set of model
 * parameters loaded from a GGUF or safetensors file.
 */
class llama_model {
public:
    explicit llama_model(const llama_model_config& config);

    ~llama_model();

    /**
     * @brief Load model from file (GGUF or safetensors).
     */
    void load();

    /**
     * @brief Get model metadata.
     */
    const llama_model_meta& meta() const { return meta_; }

    /**
     * @brief Get tensor info for a named tensor.
     */
    const llama_tensor_info* get_tensor_info(const std::string& name) const;

    /**
     * @brief Get a pointer to the dequantized weight data for a named tensor.
     * @param name Tensor name (e.g., "tok_embeddings.weight", "output.weight")
     * @return Pointer to float array, or nullptr if tensor not found.
     *
     * The returned data is dequantized to float32 and owned by the model.
     * Do not free or modify the returned pointer.
     */
    const std::vector<float>* get_weight(const std::string& name) const;

    /**
     * @brief List all tensor names.
     */
    std::vector<std::string> tensor_names() const;

    /**
     * @brief Get weight data for a named tensor.
     * @param name Tensor name
     * @return Pointer to weight data, or nullptr if not found
     */
    const std::vector<float>* get_weight_data(const std::string& name) const;

    /**
     * @brief Get the number of layers in the model.
     */
    int32_t n_layer() const { return meta_.n_layer; }

    /**
     * @brief Get the embedding dimension.
     */
    int32_t n_embd() const { return meta_.n_embd; }

    /**
     * @brief Get the number of attention heads.
     */
    int32_t n_head() const { return meta_.n_head; }

    /**
     * @brief Get the number of KV heads.
     */
    int32_t n_head_kv() const { return meta_.n_head_kv; }

    /**
     * @brief Get the feed-forward dimension.
     */
    int32_t n_ff() const { return meta_.n_ff; }

    /**
     * @brief Get the vocabulary size.
     */
    int32_t n_vocab() const { return meta_.n_vocab; }

    /**
     * @brief Get the RoPE frequency base.
     */
    float rope_freq_base() const { return meta_.freq_base; }

    /**
     * @brief Get the RoPE frequency scale.
     */
    float rope_freq_scale() const { return meta_.freq_scale; }

    /**
     * @brief Check if YaRN rope scaling is enabled.
     */
    bool rope_scaling_yarn() const { return meta_.rope_scaling_type; }

    /**
     * @brief Get the original context length for YaRN.
     */
    int32_t rope_orig_ctx() const { return meta_.rope_scaling_orig_ctx; }

    /**
     * @brief Get the YaRN extension factor.
     */
    float yarn_ext_factor() const { return meta_.rope_scaling_yarn_ext_factor; }

    /**
     * @brief Get the YaRN attention factor.
     */
    float yarn_attn_factor() const { return meta_.rope_scaling_yarn_attn_factor; }

    /**
     * @brief Get the YaRN beta fast.
     */
    float yarn_beta_fast() const { return meta_.rope_scaling_yarn_beta_fast; }

    /**
     * @brief Get the YaRN beta slow.
     */
    float yarn_beta_slow() const { return meta_.rope_scaling_yarn_beta_slow; }

    /**
     * @brief Check if flash attention is enabled.
     */
    bool flash_attn() const { return config_.flash_attn; }

    /**
     * @brief Get the configured KV cache type.
     */
    const std::string& kv_cache_type() const { return config_.kv_cache_type; }

    /**
     * @brief Get the model config.
     */
    const llama_model_config& config() const { return config_; }

    /**
     * @brief Free all model memory.
     */
    void free();

    /**
     * @brief Release the host-side storage for one tensor.
     *
     * Returns the tensor's FP32 weight data and raw quantized bytes to the OS
     * (swap-with-empty, not clear(), so the buffer is actually freed). The
     * tensor name and its (now byte-empty) info entry are kept, so
     * tensor_names() / get_tensor_info() shapes still work. Used by the weight
     * upload path to flatten the host+device co-residency peak: each tensor's
     * host bytes go as soon as its device upload succeeds, instead of all of
     * them staying resident for the whole upload.
     */
    void release_tensor(const std::string& name);

    /**
     * @brief Inject weights directly (for testing).
     *
     * Populates the model's internal weight storage without file I/O.
     * Each entry maps a tensor name to its flat float data and shape.
     *
     * @param weights Map from tensor name to (shape, data) pairs
     */
    void inject_weights(
        const std::map<std::string, std::pair<std::vector<int64_t>, std::vector<float>>>& weights);

    /**
     * @brief Override the dequantized weight data for a named tensor (for testing).
     *
     * Replaces the stored FP32 weight data for `name`, registering the tensor
     * with the given shape if it is not known yet. All file-based loaders
     * (GGUF/safetensors) dequantize eagerly to FP32 and record F32, so tests
     * use this hook together with set_tensor_quant() to exercise
     * WeightDispatcher paths for non-F32 quantization types without a GGUF
     * file.
     */
    void set_weight_data(const std::string& name, const std::vector<int64_t>& shape,
                         const std::vector<float>& data);

    /**
     * @brief Override the recorded quantization type of a named tensor (for testing).
     *
     * llama_model::parse_gguf() currently records F32 for every tensor (the
     * GgufParser dequantizes eagerly and the raw quantized bytes are not
     * preserved), so tests use this hook to tag a tensor with its original
     * GGUF quantization type before handing the model to WeightDispatcher.
     *
     * @return true if the tensor was found and updated, false otherwise.
     */
    bool set_tensor_quant(const std::string& name, llama_quant_type quant);

    /**
     * @brief Set model metadata (for testing).
     *
     * @param meta The metadata to set
     */
    void set_meta(const llama_model_meta& meta) { meta_ = meta; }

    /**
     * @brief Set the tokenizer directly (for testing).
     *
     * Mirrors the other in-memory test hooks: replaces the tokenizer without
     * file I/O so a test can drive real EOS / vocab behavior on a synthetic
     * model. @param tokenizer The tokenizer to install (nullptr to clear).
     */
    void set_tokenizer(std::unique_ptr<ITokenizer> tokenizer);

    /**
     * @brief Load tokenizer from the same directory as the model.
     * @param model_path Path to the model file
     * @return true if tokenizer loaded successfully, false otherwise
     */
    bool load_tokenizer(const std::string& model_path);

    /**
     * @brief Get the loaded tokenizer.
     * @return Pointer to the tokenizer, or nullptr if not loaded
     */
    const ITokenizer* tokenizer() const { return tokenizer_.get(); }

    /**
     * @brief Get the tokenizer vocabulary size.
     * @return Vocabulary size from tokenizer, or 0 if no tokenizer loaded
     */
    int32_t tokenizer_vocab_size() const { return tokenizer_vocab_size_; }

private:
    llama_model_config config_;
    llama_model_meta meta_;
    std::map<std::string, llama_tensor_info> tensor_infos_;
    std::map<std::string, std::vector<float>> weight_data_;
    std::vector<std::string> tensor_names_;
    std::unique_ptr<ITokenizer> tokenizer_;
    int32_t tokenizer_vocab_size_ = 0;

    void parse_gguf();
    void parse_safetensors();
    // B5: fold the config's LoRA adapter (config_.lora_path) into the loaded
    // weights — W' = W + s·(BᵀAᵀ) in FP32 on weight_data_, re-quantizing
    // raw_data for non-F32 targets. Called at the end of load().
    void apply_lora();
    // Reads model dimensions from GGUF-style string metadata. Every lookup tries
    // the architecture-prefixed key first (e.g. "lfm2.block_count"), then the
    // bare key ("block_count"), and a small set of llama.cpp / HuggingFace
    // aliases. Real GGUF files (LFM2.5, Qwen3.5/"qwen35", ...) store their
    // hyperparameters under the arch-prefixed keys only, so the bare lookups
    // alone find nothing (F8).
    void extract_metadata(const std::map<std::string, std::string>& meta);
    llama_arch detect_architecture(const std::string& arch) const;
};

} // namespace tekom
