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

#include "tekom/model/llama_model.h"
#include "tekom/tokenizer/tokenizer_base.h"
#include "tekom/grammar/gbnf.h"

namespace tekom {

// Forward declaration — full definition included in llama_context.cpp
class TransformerExecutor;
// DFlash2 drafter (ADR 0013) — defined in runtime/speculative_decode.h; the
// unique_ptr member is destroyed by the out-of-line ~llama_context.
class DFlash2Drafter;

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
    // PRNG seed for stochastic sampling. 0 (default) = auto: drawn from the
    // OS RNG per sampler, so concurrent requests are uncorrelated. A nonzero
    // seed makes the request's sampling reproducible (tests, debugging).
    uint32_t seed = 0;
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
 * Corresponds to the reference implementation's llama_sampler. `sample()`
 * applies the reference chain order: grammar (mask) -> temperature -> top_k
 * -> top_p -> min_p -> softmax. temperature <= 0 is greedy (argmax of the
 * filtered logits). The stochastic draw is a 24-bit uniform in [0,1) from a
 * per-instance xorshift64 (seed from `llama_sampling_params::seed`, 0 = OS
 * RNG), so concurrent requests are uncorrelated and a fixed seed is
 * reproducible. Supports constrained decoding via GBNF grammar state machines.
 */
class llama_sampler {
public:
    /**
     * @brief Construct a sampler.
     * @param params Sampling parameters (including an optional GBNF `grammar`).
     * @param tok Tokenizer for grammar-constrained decoding: its token texts
     *        drive the mask and its `eos_token_id()` the end-of-generation set.
     *        May be null when no grammar is set.
     */
    explicit llama_sampler(const llama_sampling_params& params = {},
                           const ITokenizer* tok = nullptr);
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
     *
     * Runs first in `sample()`: the grammar defines the feasible token set and
     * the other filters (temperature -> top_k -> top_p -> min_p, the reference
     * chain order) operate within it. EoG tokens (0 and the tokenizer's eos)
     * are allowed only once the grammar is complete. Throws if no token is
     * allowed at the current state.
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
     * @brief The sampling params this sampler was constructed with.
     */
    const llama_sampling_params& params() const { return params_; }

    /**
     * @brief One uniform draw in [0,1) from the sampler's RNG stream — the
     * same 24-bit uniform sample() draws. Speculative rejection acceptance
     * draws from the TARGET sampler's stream (upstream parity: the draws stay
     * independent of what was drafted).
     */
    float uniform01();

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

    // GBNF constrained decoding (B4): the parsed grammar, its current match
    // state, and the per-request full-vocab token-text table — ITokenizer has
    // no single-token id->text API, so the table is built once on first use.
    const ITokenizer* tokenizer_ = nullptr;
    std::unique_ptr<gbnf::grammar> grammar_;
    gbnf::grammar::state grammar_state_;
    std::vector<std::string> token_text_;

    void build_grammar();
    uint64_t rng_next();
};

/**
 * @brief KV cache block — metadata for one page of tokens in the paged KV
 *        cache.
 *
 * Storage is NOT per block: the view owns one contiguous key pool and one
 * value pool (kv_bytes_per_block() bytes per block, at index *
 * kv_bytes_per_block() into the pool). Contiguity is what lets the Metal
 * paged-attention kernel bind a single device buffer spanning every block;
 * the per-block vectors that lived here were scattered allocations the GPU
 * could not address directly.
 */
struct llama_kv_block {
    bool freed = false;
    int32_t ref_count = 1;
};

/**
 * @brief Backing storage for one contiguous KV pool: either a plain RAM
 *        vector (the historical path — TEKOM_KV_STORAGE=ram, the byte-identity
 *        oracle) or an mmap(MAP_SHARED) of an unlink-at-open temp file (the
 *        SSD tier: the macOS page cache IS the hot/cold manager — hot pages
 *        stay in RAM, cold pages fault back from SSD under pressure; untouched
 *        slots cost nothing).
 *
 * File mode grows by ftruncate + remap on the same fd — the page cache
 * preserves the data, so growth is copy-free; the mapping length always
 * equals the file size (touching pages beyond EOF would SIGBUS). No
 * msync/fsync by design: the file is ephemeral (no directory entry), KV dies
 * with the process and is regenerable by re-prefill. Not copyable — the view
 * is unique_ptr-held.
 */
class kv_pool_storage {
public:
    // dir empty -> RAM mode. Otherwise: create the unlink-at-open temp file
    // in dir now (loud throw on a full/unwritable volume — the creation-time
    // half of the SIGBUS guard); the mapping materializes on first growth.
    explicit kv_pool_storage(const std::string& dir);
    ~kv_pool_storage();
    kv_pool_storage(const kv_pool_storage&) = delete;
    kv_pool_storage& operator=(const kv_pool_storage&) = delete;

    // std::vector<uint8_t>-compatible surface (the view's only usage):
    // resize/assign value-fill [old_size, n) with v; data()/size()/begin()/end().
    void resize(size_t n, uint8_t v);
    void assign(size_t n, uint8_t v);
    uint8_t* data() { return file_ ? static_cast<uint8_t*>(base_) : ram_.data(); }
    const uint8_t* data() const { return file_ ? static_cast<const uint8_t*>(base_) : ram_.data(); }
    size_t size() const { return file_ ? size_ : ram_.size(); }
    uint8_t* begin() { return data(); }
    uint8_t* end() { return data() + size(); }
    const uint8_t* begin() const { return data(); }
    const uint8_t* end() const { return data() + size(); }
    bool file_backed() const { return file_; }
    // Advisory page-cache hint for the hot-tier manager (ADR 0020 Phase 2):
    // cold=true -> demote (MADV_COLD on Linux; MADV_DONTNEED on macOS —
    // no MADV_COLD there; spike-verified data-safe for file-backed shared
    // mappings: XNU writes dirty pages back), false -> MADV_WILLNEED
    // (prefetch). No-op in RAM mode; best-effort — failures are ignored (the
    // page cache keeps managing itself). off/len are byte offsets into the
    // mapping; off must be page-aligned.
    void advise(size_t off, size_t len, bool cold);

private:
    void grow_file(size_t n);  // ftruncate + remap so cap_ >= n (exception-safe)
    void* base_ = nullptr;
    int fd_ = -1;
    size_t cap_ = 0;   // mapped file size (page multiple); file mode only
    size_t size_ = 0;  // logical size; file mode only
    bool file_ = false;
    std::vector<uint8_t> ram_;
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
                        int32_t block_size = 16, int32_t n_slots = 1);
    ~llama_kv_cache_view();

    /**
     * @brief Allocate a new KV cache block from the shared pool.
     *
     * The pool starts EMPTY and grows on demand up to n_slots *
     * ceil(max_tokens/block_size) (D6 continuous batching); growth is
     * bounded and exhaustion returns -1. (F4: the ctor used to preallocate
     * one slot's worth — a zero-fill paid even by short runs.)
     * @return Block index, or -1 if the pool is exhausted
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

    // ── Slot-aware access (D6 continuous batching) ──────────────────────
    // Each slot is an independent sequence with its own block table; all
    // physical blocks come from one shared on-demand pool. The overloads
    // WITHOUT a `slot` argument are slot 0 — the historical single-stream
    // API (bit-identical behavior).

    /**
     * @brief Store one token's keys (FP32, [n_head_kv][head_dim]) at this
     *        layer in `slot`, quantized to the cache type.
     */
    void store_key(int32_t slot, int32_t token_idx, int32_t layer, const float* src);
    void store_key(int32_t token_idx, int32_t layer, const float* src) {
        store_key(0, token_idx, layer, src);
    }

    void store_value(int32_t slot, int32_t token_idx, int32_t layer, const float* src);
    void store_value(int32_t token_idx, int32_t layer, const float* src) {
        store_value(0, token_idx, layer, src);
    }

    /**
     * @brief Load one token's keys (cache type -> FP32, [n_head_kv][head_dim]).
     * @return false (dst untouched) if the token has no cache entry, e.g. a
     *         sparse prefix position — mirroring the old null key_ptr behavior.
     */
    bool load_key(int32_t slot, int32_t token_idx, int32_t layer, float* dst) const;
    bool load_key(int32_t token_idx, int32_t layer, float* dst) const {
        return load_key(0, token_idx, layer, dst);
    }

    bool load_value(int32_t slot, int32_t token_idx, int32_t layer, float* dst) const;
    bool load_value(int32_t token_idx, int32_t layer, float* dst) const {
        return load_value(0, token_idx, layer, dst);
    }

    /**
     * @brief Pointer to one token's cached keys in CACHE-TYPE storage
     *        (kv_bytes_per_token_layer() bytes, the [n_head_kv][head_dim]
     *        layout in the type's block encoding).
     * @return nullptr if the token has no cache entry — mirroring load_key.
     *
     * The quantized-KV attention path (D3) copies these rows into one compact
     * staging buffer so the attention kernel can dequant on the fly.
     */
    const uint8_t* raw_key_row(int32_t slot, int32_t token_idx, int32_t layer) const;
    const uint8_t* raw_key_row(int32_t token_idx, int32_t layer) const {
        return raw_key_row(0, token_idx, layer);
    }

    const uint8_t* raw_value_row(int32_t slot, int32_t token_idx, int32_t layer) const;
    const uint8_t* raw_value_row(int32_t token_idx, int32_t layer) const {
        return raw_value_row(0, token_idx, layer);
    }

    int32_t block_table_entry(int32_t slot, int32_t token_idx) const;
    int32_t block_table_entry(int32_t token_idx) const {
        return block_table_entry(0, token_idx);
    }

    // Set the block table entry / offset for (slot, token_idx). Throws on
    // an out-of-range slot or token (F6 — silently no-op'd before); a
    // block_idx of -1 is the legal "hole" marker (loads report no entry).
    void set_block_table_entry(int32_t slot, int32_t token_idx, int32_t block_idx);
    void set_block_table_entry(int32_t token_idx, int32_t block_idx) {
        set_block_table_entry(0, token_idx, block_idx);
    }

    void set_block_offset(int32_t slot, int32_t token_idx, int32_t offset);
    void set_block_offset(int32_t token_idx, int32_t offset) {
        set_block_offset(0, token_idx, offset);
    }

    /**
     * @brief Free every block `slot` owns and clear its block table/offsets.
     *        Called when a sequence finishes (frees its KV for other slots).
     */
    void clear_slot(int32_t slot);

    /**
     * @brief Speculative-decode rollback (ADR 0012): hole every block-table
     *        entry of `slot` at/after `from_pos` (the rejected draft
     *        positions) and free the physical blocks no surviving entry
     *        references. Committed positions (< from_pos) are untouched; a
     *        block shared by a committed and a rejected position survives —
     *        the retry re-stores into it in place (store_key overwrites).
     *        Holed entries make the staging scan skip the positions, which is
     *        REQUIRED for QSA layers (the mask width is cell-count and must
     *        match the staged row count).
     */
    void rollback_from(int32_t slot, int32_t from_pos);

    /**
     * @brief Get number of free blocks.
     */
    int32_t free_blocks() const { return static_cast<int32_t>(free_list_.size()); }

    /**
     * @brief Get per-slot capacity in blocks.
     */
    int32_t total_blocks() const { return total_blocks_; }

    /**
     * @brief Get the number of slots (independent sequences).
     */
    int32_t n_slots() const { return n_slots_; }

    /**
     * @brief Get block size (tokens per block).
     */
    int32_t block_size() const { return block_size_; }

    /**
     * @brief Get per-slot capacity in tokens.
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
     * @brief Get total memory of the pool (all slots at capacity).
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
     * @brief Base of the contiguous key/value pools, each pool_blocks() *
     *        kv_bytes_per_block() bytes. Block b's key data is at
     *        key_pool() + b * kv_bytes_per_block(); value_pool() the same.
     *        The Metal paged-attention kernel binds these directly.
     */
    const uint8_t* key_pool() const { return k_pool_.data(); }
    const uint8_t* value_pool() const { return v_pool_.data(); }
    int32_t pool_blocks() const { return static_cast<int32_t>(blocks_.size()); }
    // True when the pools are file-backed (mmap of an unlink-at-open temp
    // file — the SSD tier); false on the RAM path (TEKOM_KV_STORAGE=ram).
    bool pool_file_backed() const { return k_pool_.file_backed(); }

    /**
     * @brief Mark the blocks covering `positions` as fetched by this decode
     *        pass (ADR 0020 Phase 2 hot tier). Stamps them, MADV_WILLNEEDs
     *        any block becoming hot again, and — when the hot set exceeds
     *        TEKOM_KV_HOT_BUDGET bytes — demotes the least-recently-fetched
     *        hot blocks down to budget (MADV_COLD on Linux, MADV_DONTNEED
     *        on macOS; blocks fetched in THIS call are never demoted).
     *        Purely advisory: pool content and outputs never change. No-op
     *        unless the knob is set AND the pools are file-backed. The
     *        QSA-gather path is the only caller today (dense decode fetches
     *        everything — nothing selective to manage); it is single-stream
     *        by construction (QSA multi-slot throws), so no synchronization
     *        is needed.
     */
    void mark_fetched(int32_t slot, const int32_t* positions, int64_t n);

    /**
     * @brief True when `block` is currently in the hot tier (observability).
     */
    bool block_hot(int32_t block) const;

    /**
     * @brief Raw per-token block tables for one slot: table[t] = physical
     *        block of token t (-1 = empty), offset_table[t] = in-block token
     *        offset. Both have table_tokens() entries. The paged-attention
     *        kernel binds these directly.
     */
    const int32_t* block_table(int32_t slot) const {
        return block_table_[static_cast<size_t>(slot)].data();
    }
    const int32_t* block_offset_table(int32_t slot) const {
        return block_offsets_[static_cast<size_t>(slot)].data();
    }
    int32_t table_tokens() const {
        return static_cast<int32_t>(block_table_[static_cast<size_t>(0)].size());
    }

    /**
     * @brief Get number of KV heads.
     */
    int32_t n_head_kv() const { return n_head_kv_; }

    /**
     * @brief Get head dimension.
     */
    int32_t head_dim() const { return head_dim_; }

    /**
     * @brief Get the KV cache type name (f32, f16, bf16, q8_0, q4_0, q5_0, q4_1,
     *        q5_1, turbo, nvfp4).
     */
    const std::string& cache_type() const { return cache_type_name_; }

    /**
     * @brief Get the KV cache type.
     */
    QuantType cache_quant_type() const { return cache_quant_type_; }

    /**
     * @brief Bytes of key (or value) data per token per layer, in the cache
     *        type — the size of one raw_key_row()/raw_value_row() row.
     */
    size_t kv_bytes_per_token_layer() const;

    /**
     * @brief Set KV cache type (changes the storage layout and memory
     *        footprint). Supported: f32, f16, bf16, q8_0, q4_0, q5_0, q4_1,
     *        q5_1, turbo, nvfp4 (case-insensitive; "turbo"/"turboq"/"turboquant"
     *        all map to the TurboQuant codebook scheme, "fp4" is an nvfp4
     *        alias). "turbo" additionally requires head_dim to be a power of
     *        two, "nvfp4" requires head_dim % 16 == 0 (its 9-byte block holds
     *        16 values). Only valid while no blocks are in use; unknown types,
     *        in-use caches, and alignment failures all throw.
     */
    void set_cache_type(const std::string& type);

private:
    int32_t n_layer_;
    int32_t n_head_kv_;
    int32_t head_dim_;
    int32_t block_size_;
    int32_t n_slots_;
    int32_t total_blocks_; // blocks per slot
    int32_t pool_cap_;     // n_slots_ * total_blocks_ — max physical blocks
    std::string cache_type_name_;
    QuantType cache_quant_type_;

    std::vector<std::shared_ptr<llama_kv_block>> blocks_; // shared pool (on demand)
    // Contiguous block storage: invariant k_pool_.size() == v_pool_.size() ==
    // blocks_.size() * kv_bytes_per_block(). Block b's slice starts at
    // data() + b * kv_bytes_per_block() (see key_pool()/value_pool()).
    // Backing: RAM vector or file-backed mmap (TEKOM_KV_STORAGE, ADR 0020) —
    // the layout is byte-identical either way.
    kv_pool_storage k_pool_;
    kv_pool_storage v_pool_;
    std::vector<int32_t> free_list_;
    std::vector<std::vector<int32_t>> block_table_; // [slot][pos] -> block index
    std::vector<std::vector<int32_t>> block_offsets_; // [slot][pos] -> offset in block

    int32_t next_block_idx_ = 0;

    // Phase-2 hot-tier tracking (TEKOM_KV_HOT_BUDGET, ADR 0020 Phase 2).
    // Per-block fetch stamp + state (0 unknown / 1 hot / 2 cold), lazily
    // sized to the pool; hot_bytes_ = sum of kv_bytes_per_block over hot
    // blocks. Advisory madvise only — never affects data or outputs.
    uint64_t hot_budget_ = 0;   // bytes; 0 = off (unset/unparseable env)
    uint32_t fetch_step_ = 0;   // monotonic mark_fetched counter
    uint64_t hot_bytes_ = 0;
    uint32_t hot_blocks_ = 0;   // count of state==1 blocks (== hot_bytes_/per_block)
    std::vector<uint32_t> block_stamp_;
    std::vector<uint8_t> block_state_;

    // Bytes of one physical block of key (or value): block_size tokens
    size_t kv_bytes_per_block() const;
    // Bounds check shared by store_*/load_*
    bool kv_ptr_in_range(int32_t slot, int32_t token_idx, int32_t layer) const;
    // Byte offset of (offset-within-block, layer) inside one block's data
    size_t kv_block_base(int32_t offset, int32_t layer) const;
    // Append one zeroed, freed block to the pool and its free list
    void push_free_block();
    // Phase-2 hot-tier internals: page-aligned-outward MADV_COLD/WILLNEED
    // over one block's slice of both pools; demote oldest hot blocks down
    // to budget; drop all tracking state (clear/defrag/free invalidate it).
    void advise_block(int32_t block, bool cold);
    void enforce_hot_budget();
    void reset_hot_tier();
};

/**
 * @brief Image-embedding payload carried on a llama_batch.
 *
 * One patch covers ONE image in the prompt: the vision encoder produces
 * `rows` (n_rows * n_embd FP32) and the caller places `n_rows` placeholder
 * tokens at the matching batch slots (placeholder_indices). The executor
 * overwrites the placeholder rows after the token lookup with these embeddings.
 */
struct VisionImagePatch {
    std::vector<int32_t> placeholder_indices;  // batch slots of placeholder tokens
    std::vector<float> rows;                   // [placeholder_indices.size() * n_embd] FP32
};

/**
 * @brief Re-index a patch for one chunk of a chunked prefill.
 *
 * Slots outside [chunk_start, chunk_end) are dropped, along with their rows.
 * Rows are per-slot (n_rows * n_embd FP32), so a slot kept in the chunk keeps
 * exactly its own n_embd rows. Throws runtime_error on a malformed patch
 * (no slots, or rows.size() % slots != 0).
 *
 * Split out of llama_context::chunked_prefill so the re-indexing contract is
 * directly unit-testable.
 */
VisionImagePatch carry_patch_for_chunk(const VisionImagePatch& patch,
                                       int32_t chunk_start, int32_t chunk_end);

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
    std::vector<VisionImagePatch> image_patches;  // per-image embedding insertions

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
    // n_slots sizes the paged KV cache for continuous batching (D6): one
    // block table per concurrent sequence. 1 (default) = single-stream.
    llama_context(std::shared_ptr<llama_model> model, int32_t ctx_size,
                  int32_t n_slots = 1);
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
    llama_kv_cache_view& kv_cache() { return *kv_cache_; }
    const llama_kv_cache_view& kv_cache() const { return *kv_cache_; }

    /**
     * @brief The inference executor (non-null once a model is loaded). The
     * MTP speculative-decode driver (MtpSpecDecoder) composes over it.
     */
    TransformerExecutor& executor() { return *executor_; }
    const TransformerExecutor& executor() const { return *executor_; }

    /**
     * @brief Get the model.
     */
    const std::shared_ptr<llama_model>& model() const { return model_; }

    /**
     * @brief Get context size.
     */
    int32_t ctx_size() const { return ctx_size_; }

    /**
     * @brief Attach a DFlash2 block-diffusion drafter (ADR 0013): two-model
     * speculative decoding for an inkling2 target. The drafter loads its own
     * GGUF (borrowing this context's token embeddings / LM head), mirrors the
     * target's slot count, and receives every single-stream forward's
     * captured hidden states through the inject hook (encode + decode).
     * Throws on any geometry violation — call once, before serving.
     */
    void enable_dflash2_draft(const std::string& draft_model_path);

    /// The attached drafter (null when DFlash2 is off).
    DFlash2Drafter* dflash2_draft() const { return dflash2_.get(); }
    bool dflash2_available() const { return dflash2_ != nullptr; }

    /**
     * @brief The vocab width the sampler runs at: the executor's effective
     * logit row width. Inkling trims LM-head logits to the unpadded
     * (tokenizer) vocab — model n_vocab() is the PADDED embedding width.
     */
    int32_t sampling_vocab() const;

    /**
     * @brief Release a KV slot: clears the target's rows AND the drafter's
     * injected rows for it, so a reused slot never drafts over a previous
     * occupant's context.
     */
    void clear_slot(int32_t slot);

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
    size_t kv_cache_memory_used() const { return kv_cache_->memory_used_bytes(); }
    size_t kv_cache_memory_total() const { return kv_cache_->memory_total_bytes(); }

    /**
     * @brief Trigger emergency VRAM purge (SIGINT handler).
     */
    void emergency_purge();

private:
    std::shared_ptr<llama_model> model_;
    int32_t ctx_size_;
    // The context OWNS the paged KV cache and attaches it to the executor
    // (one view, one block table, one allocation — see
    // TransformerExecutor::attach_kv_cache).
    std::unique_ptr<llama_kv_cache_view> kv_cache_;
    std::map<int32_t, llama_seq_stats> seq_stats_;
    std::map<int32_t, std::vector<uint32_t>> seq_tokens_; // token history per seq

    // Chunked prefill state
    static constexpr int32_t PREFILL_CHUNK_SIZE = 512;
    int32_t prefill_chunk_pos_ = 0;

    // Inference executor (real model forward pass via TransformerExecutor)
    std::unique_ptr<TransformerExecutor> executor_;
    std::shared_ptr<IMemoryAllocator> executor_allocator_;

    // DFlash2 (ADR 0013): the block-diffusion drafter, when enabled. Owned
    // here so the inject hook (every encode/decode forward) and both round
    // drivers (complete(), scheduler) reach it. The out-of-line destructor
    // destroys it — this header only forward-declares the type.
    std::unique_ptr<DFlash2Drafter> dflash2_;

    // The process() hook: feed this forward's captured target hidden states
    // into the draft KV at the batch's own positions. No-op without a
    // drafter or without capture rows (multi-slot batches clear them).
    void dflash2_inject(const llama_batch& batch);

    // The executor's backend comes from the BackendFactory singleton (CUDA >
    // Metal > CPU, per available hardware). The singleton outlives every
    // context, so the raw pointer the executor stores stays valid.

    // Compute logits from a forward pass through the model
    Tensor forward_pass(const llama_batch& batch, int32_t position);

    // Chunked prefill loop
    Tensor chunked_prefill(const llama_batch& batch);
};

} // namespace tekom
