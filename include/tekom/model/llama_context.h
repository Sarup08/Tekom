#pragma once
#include <vector>
#include <cstdint>
#include <string>
#include <map>
#include <memory>
#include <stdexcept>
#include "tekom/core/types.h"
#include "tekom/core/tensor.h"
#include "tekom/core/memory.h"
#include "tekom/backend/cpu/cpu_backend.h"
#include "tekom/model/llama_model.h"

namespace tekom {

// Forward declaration — full definition included in llama_context.cpp
class TransformerExecutor;

/**
 * @brief A single token in a batch.
 */
struct llama_token_data {
    uint32_t id;
    float logit;
    float p; // probability (after softmax)
};

/**
 * @brief Sampling parameters for token generation.
 */
struct llama_sampling_params {
    float temperature = 0.8f;
    float top_p = 0.95f;
    int32_t top_k = 40;
    float min_p = 0.05f;
    int32_t penalty_range = 0;
    float penalty_repeat = 1.0f;
    float penalty_freq = 0.0f;
    float penalty_present = 0.0f;
    int32_t dry_multiplier = 0;
    float dry_base = 1.75f;
    int32_t dry_allowed_length = 2;
    int32_t dry_penalty_last_n = 0;
    std::string grammar; // GBNF grammar string for constrained decoding
    std::vector<uint32_t> penalize_nl_token_id = {198}; // newline token
    std::vector<uint32_t> prev_tokens; // Generated token history for scheduling
};

/**
 * @brief Sampling state for a single sequence.
 */
struct llama_sampling_ctx {
    llama_sampling_params params;
    std::vector<llama_token_data> candidates;
    std::vector<llama_token_data> dry_candidates;
    std::vector<uint32_t> prev_tokens;
    uint64_t rng = 0;
    int32_t n_prev = 0;
    int32_t n_probs = 0;
    int32_t min_keep = 0;
    bool grammar_initialized = false;
};

/**
 * @brief Sampler with temperature, top-p, top-k, min-p, and GBNF grammar.
 *
 * Corresponds to the reference implementation's llama_sampler. Applies sampling strategies
 * to logits to select the next token. Supports constrained decoding via
 * GBNF grammar state machines.
 */
class llama_sampler {
public:
    explicit llama_sampler(const llama_sampling_params& params = {});
    ~llama_sampler();

    /**
     * @brief Initialize sampling candidates from logits.
     * @param logits Pointer to logits array of size n_vocab
     * @param n_vocab Vocabulary size
     */
    void init(const float* logits, int32_t n_vocab);

    /**
     * @brief Apply top-k filtering.
     */
    void apply_top_k();

    /**
     * @brief Apply top-p (nucleus) filtering.
     */
    void apply_top_p();

    /**
     * @brief Apply min-p filtering.
     */
    void apply_min_p();

    /**
     * @brief Apply temperature scaling.
     */
    void apply_temperature();

    /**
     * @brief Apply GBNF grammar constraints (mask invalid tokens).
     */
    void apply_grammar();

    /**
     * @brief Compute softmax and select next token.
     * @return The selected token ID
     */
    uint32_t sample();

    /**
     * @brief Softmax over all candidates.
     */
    void softmax();

    /**
     * @brief Get the current candidate list.
     */
    const std::vector<llama_token_data>& candidates() const { return candidates_; }

    /**
     * @brief Reset sampling state.
     */
    void reset();

    /**
     * @brief Add a token to the penalty history.
     */
    void accept(uint32_t token_id);

    /**
     * @brief Check if grammar is configured.
     */
    bool has_grammar() const { return !params_.grammar.empty(); }

private:
    llama_sampling_params params_;
    std::vector<llama_token_data> candidates_;
    std::vector<uint32_t> prev_tokens_;
    uint64_t rng_;
    int32_t n_vocab_ = 0;

    // GBNF grammar state machine
    struct grammar_state {
        std::vector<std::vector<std::pair<std::string, std::vector<uint32_t>>>> rules;
        std::vector<uint32_t> stack;
        size_t pos = 0;
        bool initialized = false;
    };
    grammar_state grammar_;

    void build_grammar();
    void mask_grammar(uint32_t token_id, bool& allowed);
    uint64_t rng_next();
};

/**
 * @brief KV cache block — a page of tokens in the paged KV cache.
 */
struct llama_kv_block {
    std::vector<float> key;   // [n_layer][n_head_kv][head_dim] per token
    std::vector<float> value; // [n_layer][n_head_kv][head_dim] per token
    bool freed = false;
    int32_t ref_count = 1;
};

/**
 * @brief Paged KV cache view — manages virtual-to-physical block mapping.
 *
 * Implements PagedAttention memory management:
 *   - Virtualizes KV cache into physical blocks of size KV_BLOCK_SIZE tokens
 *   - Maps logical token indices to physical block table entries
 *   - Reference counting for shared prefixes (APC/RadixAttention)
 *   - Zero-fragmentation pool allocation
 *
 * Physical address: BlockTable[floor(i/B)] * B + (i mod B)
 */
class llama_kv_cache_view {
public:
    llama_kv_cache_view(int32_t n_layer = 1, int32_t n_head_kv = 1,
                        int32_t head_dim = 128, int32_t max_tokens = 4096,
                        int32_t block_size = 16);
    ~llama_kv_cache_view();

    /**
     * @brief Allocate a new KV cache block.
     * @return Block index, or -1 if cache is full
     */
    int32_t alloc_block();

    /**
     * @brief Free a KV cache block.
     */
    void free_block(int32_t block_idx);

    /**
     * @brief Increment reference count for shared prefix.
     */
    void inc_ref(int32_t block_idx);

    /**
     * @brief Decrement reference count; free if zero.
     */
    void dec_ref(int32_t block_idx);

    /**
     * @brief Map a logical token index to physical memory.
     * @param token_idx Logical token position
     * @param layer Which transformer layer
     * @return Pointer to the key data for this token/layer
     */
    float* key_ptr(int32_t token_idx, int32_t layer);
    const float* key_ptr(int32_t token_idx, int32_t layer) const;

    /**
     * @brief Map a logical token index to physical memory (value).
     */
    float* value_ptr(int32_t token_idx, int32_t layer);
    const float* value_ptr(int32_t token_idx, int32_t layer) const;

    /**
     * @brief Get the block table entry for a token index.
     */
    int32_t block_table_entry(int32_t token_idx) const;

    /**
     * @brief Set block table entry for a token index.
     */
    void set_block_table_entry(int32_t token_idx, int32_t block_idx) {
        if (token_idx >= 0 && token_idx < static_cast<int32_t>(block_table_.size())) {
            block_table_[token_idx] = block_idx;
        }
    }

    /**
     * @brief Set block offset for a token index.
     */
    void set_block_offset(int32_t token_idx, int32_t offset) {
        if (token_idx >= 0 && token_idx < static_cast<int32_t>(block_offsets_.size())) {
            block_offsets_[token_idx] = offset;
        }
    }

    /**
     * @brief Get number of free blocks.
     */
    int32_t free_blocks() const { return static_cast<int32_t>(free_list_.size()); }

    /**
     * @brief Get total number of blocks.
     */
    int32_t total_blocks() const { return total_blocks_; }

    /**
     * @brief Get block size (tokens per block).
     */
    int32_t block_size() const { return block_size_; }

    /**
     * @brief Get total capacity in tokens.
     */
    int32_t capacity_tokens() const { return total_blocks_ * block_size_; }

    /**
     * @brief Get number of allocated (used) blocks.
     */
    int32_t used_blocks() const;

    /**
     * @brief Get memory usage in bytes.
     */
    size_t memory_used_bytes() const;

    /**
     * @brief Get total memory allocated in bytes.
     */
    size_t memory_total_bytes() const;

    /**
     * @brief Clear all blocks (reset cache).
     */
    void clear();

    /**
     * @brief Defragment the cache — compact blocks.
     */
    bool defrag(float threshold = 0.5f);

    /**
     * @brief Get number of layers.
     */
    int32_t n_layer() const { return n_layer_; }

    /**
     * @brief Get number of KV heads.
     */
    int32_t n_head_kv() const { return n_head_kv_; }

    /**
     * @brief Get head dimension.
     */
    int32_t head_dim() const { return head_dim_; }

    /**
     * @brief Get the KV cache type (f16, q8_0, q4_0, fp8_e5m2).
     */
    const std::string& cache_type() const { return cache_type_; }

    /**
     * @brief Set KV cache type (affects memory layout).
     */
    void set_cache_type(const std::string& type) { cache_type_ = type; }

private:
    int32_t n_layer_;
    int32_t n_head_kv_;
    int32_t head_dim_;
    int32_t block_size_;
    int32_t total_blocks_;
    std::string cache_type_;

    std::vector<std::shared_ptr<llama_kv_block>> blocks_;
    std::vector<int32_t> free_list_;
    std::vector<int32_t> block_table_; // token_idx -> block index
    std::vector<int32_t> block_offsets_; // token_idx -> offset within block

    int32_t next_block_idx_ = 0;

    // Size of key/value data per token per layer
    int32_t kv_elem_per_token_per_layer() const;
    // Size of key/value data per token (all layers)
    int32_t kv_elem_per_token() const;
};

/**
 * @brief Batch container for token arrays, sequence IDs, and logits request flags.
 *
 * Corresponds to the reference implementation's llama_batch. Holds the input tokens for a single
 * forward pass, along with per-token metadata (sequence IDs, positions, logit flags).
 */
struct llama_batch {
    std::vector<uint32_t> tokens;
    std::vector<int32_t>  positions;
    std::vector<int32_t>  seq_ids;
    std::vector<bool>     logits;
    int32_t n_tokens = 0;

    static llama_batch init(int32_t n_tokens_max, int32_t n_seq_max);
    void add_token(uint32_t token, int32_t pos, int32_t seq_id, bool logit);
    void clear();
    int32_t size() const { return n_tokens; }
};

/**
 * @brief Decoding statistics for a single sequence.
 */
struct llama_seq_stats {
    int32_t n_tokens_generated = 0;
    int32_t n_tokens_prompt = 0;
    int64_t t_start = 0;
    int64_t t_first_token = 0;
    int64_t t_last_token = 0;
    double ttft_ms = 0.0;
    double itl_ms = 0.0;
    bool prompt_done = false;
};

/**
 * @brief Manages KV cache state, active prompt sessions, and PagedAttention memory tables.
 *
 * Corresponds to the reference implementation's llama_context. Owns the KV cache, tracks active
 * sequences, and coordinates chunked prefill + decode scheduling.
 */
class llama_context {
public:
    llama_context(std::shared_ptr<llama_model> model, int32_t ctx_size);
    ~llama_context();

    /**
     * @brief Encode (prefill) a prompt.
     * @param batch Input batch with prompt tokens
     * @return Logits tensor [n_tokens, n_vocab]
     */
    Tensor encode(const llama_batch& batch);

    /**
     * @brief Decode one token (autoregressive step).
     * @param batch Single-token batch
     * @return Logits tensor [1, n_vocab]
     */
    Tensor decode(const llama_batch& batch);

    /**
     * @brief Run a full sequence: encode prompt then autoregressively decode.
     * @param prompt_tokens Input token IDs
     * @param n_predict Maximum tokens to generate
     * @param sampling_params Sampling configuration
     * @return Vector of generated token IDs
     */
    std::vector<uint32_t> complete(
        const std::vector<uint32_t>& prompt_tokens,
        int32_t n_predict,
        const llama_sampling_params& params = {});

    /**
     * @brief Get the KV cache view.
     */
    llama_kv_cache_view& kv_cache() { return kv_cache_; }
    const llama_kv_cache_view& kv_cache() const { return kv_cache_; }

    /**
     * @brief Get the model.
     */
    const std::shared_ptr<llama_model>& model() const { return model_; }

    /**
     * @brief Get context size.
     */
    int32_t ctx_size() const { return ctx_size_; }

    /**
     * @brief Get a sequence's stats.
     */
    const llama_seq_stats& seq_stats(int32_t seq_id) const;

    /**
     * @brief Reset a sequence's state (free KV cache blocks).
     */
    void reset_sequence(int32_t seq_id);

    /**
     * @brief Reset all sequences.
     */
    void reset_all();

    /**
     * @brief Get number of active sequences.
     */
    int32_t n_sequences() const { return static_cast<int32_t>(seq_stats_.size()); }

    /**
     * @brief Get KV cache memory usage.
     */
    size_t kv_cache_memory_used() const { return kv_cache_.memory_used_bytes(); }
    size_t kv_cache_memory_total() const { return kv_cache_.memory_total_bytes(); }

    /**
     * @brief Trigger emergency VRAM purge (SIGINT handler).
     */
    void emergency_purge();

private:
    std::shared_ptr<llama_model> model_;
    int32_t ctx_size_;
    llama_kv_cache_view kv_cache_;
    std::map<int32_t, llama_seq_stats> seq_stats_;
    std::map<int32_t, std::vector<uint32_t>> seq_tokens_; // token history per seq

    // Chunked prefill state
    static constexpr int32_t PREFILL_CHUNK_SIZE = 512;
    int32_t prefill_chunk_pos_ = 0;

    // Inference executor (real model forward pass via TransformerExecutor)
    std::unique_ptr<TransformerExecutor> executor_;
    std::shared_ptr<IMemoryAllocator> executor_allocator_;

    // CPU backend — must outlive the executor (executor stores a raw pointer to it).
    // Using a member ensures the backend's lifetime matches the context's lifetime.
    CpuBackend cpu_backend_;

    // Compute logits from a forward pass through the model
    Tensor forward_pass(const llama_batch& batch, int32_t position);

    // RoPE application
    void apply_rope(float* key_data, int32_t position, int32_t n_head, int32_t head_dim) const;
    void apply_rope_yarn(float* key_data, int32_t position, int32_t n_head, int32_t head_dim) const;

    /**
     * @brief Apply RoPE to all cached KV cache keys at a given position.
     *
     * Called before decode() so that attention can use properly rotated keys.
     * The executor applies RoPE internally during attention, but the cached
     * keys must also be rotated for consistency when they're read by other
     * components (e.g., the scheduler).
     */
    void apply_rope_to_cached_keys(int32_t position);

    // Chunked prefill loop
    Tensor chunked_prefill(const llama_batch& batch);
};

} // namespace tekom
