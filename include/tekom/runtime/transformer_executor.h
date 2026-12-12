#pragma once
#include <memory>
#include <string>
#include <vector>
#include <map>
#include <mutex>
#include <atomic>
#include <future>
#include <functional>
#include "tekom/core/types.h"
#include "tekom/core/tensor.h"
#include "tekom/core/memory.h"
#include "tekom/backend/backend.h"
#include "tekom/runtime/layer_scheduler.h"
#include "tekom/runtime/weight_dispatcher.h"
#include "tekom/runtime/kpool_cache.h"
#include "tekom/model/model_graph.h"
#include "tekom/model/llama_context.h"
#include "tekom/model/llama_model.h"

namespace tekom {

/**
 * @brief GPU Tensor Residency Tracker.
 *
 * Tracks which tensors reside on the GPU and manages their lifecycle.
 * Ensures tensors are on the correct device before execution and
 * handles async transfers when needed.
 */
class GpuTensorTracker {
public:
    explicit GpuTensorTracker(std::shared_ptr<IMemoryAllocator> allocator);

    /**
     * @brief Ensure a tensor is on the GPU device.
     * @param tensor The tensor to check/move
     * @return true if the tensor was already on GPU, false if it was transferred
     */
    bool ensure_on_device(Tensor& tensor);

    /**
     * @brief Mark a tensor as resident on the GPU.
     * @param name Unique identifier for the tensor
     * @param tensor The GPU-resident tensor
     */
    void register_tensor(const std::string& name, Tensor tensor);

    /**
     * @brief Get a GPU-resident tensor by name.
     * @param name Unique identifier
     * @return The tensor, or an empty tensor if not found
     */
    Tensor get_tensor(const std::string& name) const;

    /**
     * @brief Check if a tensor is registered on the GPU.
     */
    bool has_tensor(const std::string& name) const;

    /**
     * @brief Unregister a tensor from the GPU.
     */
    void unregister_tensor(const std::string& name);

    /**
     * @brief Clear all registered tensors.
     */
    void clear();

    /**
     * @brief Get total GPU memory used by tracked tensors.
     */
    size_t total_memory_bytes() const;

    /**
     * @brief Get number of tracked tensors.
     */
    size_t tensor_count() const;

private:
    std::shared_ptr<IMemoryAllocator> allocator_;
    std::map<std::string, Tensor> tensors_;
    mutable std::mutex mutex_;
};

/**
 * @brief Asynchronous execution handle.
 *
 * Tracks the state of an async operation and provides:
 *   - completion status (completed, in_progress, failed)
 *   - callback execution on completion
 *   - synchronization mechanism (Metal command buffer, CUDA stream, etc.)
 *
 * Thread safety: The handle itself is not thread-safe. External
 * synchronization is required if the handle is accessed from multiple threads.
 */
struct AsyncHandle {
    /**
     * @brief Completion state of the async operation.
     */
    enum class State : uint8_t {
        IN_PROGRESS = 0,
        COMPLETED = 1,
        FAILED = 2
    };

    // atomic: complete_async_op writes it from the worker thread while
    // pollers read it without async_mutex_ (TSan race, 2026-12-06). The
    // implicit load/store keep every existing call site source-compatible;
    // error_message is written before the store and read after an acquire
    // load, so a FAILED handle's message is always visible.
    std::atomic<State> state{State::IN_PROGRESS};

    /**
     * @brief Callback to execute upon completion.
     *
     * The callback is executed exactly once when the operation completes.
     * If the operation is already complete when wait() is called,
     * the callback is executed immediately.
     */
    std::function<void()> callback;

    /**
     * @brief Opaque stream handle (CUDA stream or Metal command buffer).
     *
     * For Metal: points to an id<MTLCommandBuffer> (owned by the executor).
     * For CUDA: points to a cudaStream_t.
     * For CPU: nullptr (synchronous execution).
     */
    void* stream = nullptr;

    /**
     * @brief Error message if the operation failed.
     */
    std::string error_message;

    /**
     * @brief Operation ID for lookup in the executor's async ops map.
     */
     uint64_t op_id = 0;

     /**
      * @brief Tensor holding the operation's output logits (prefill/decode result).
      *
      * Populated by prefill_async/decode_async before completion. Valid only when
      * state == COMPLETED. Copy-safe (shared_ptr-backed value handle).
      */
     Tensor result;

     /**
      * @brief Check if the operation is complete.
     */
    bool is_complete() const { return state == State::COMPLETED; }

    /**
     * @brief Check if the operation is in progress.
     */
    bool is_in_progress() const { return state == State::IN_PROGRESS; }

    /**
     * @brief Check if the operation failed.
     */
    bool is_failed() const { return state == State::FAILED; }
};

/**
 * @brief TransformerExecutor — orchestrates transformer layer execution on GPU.
 *
 * Responsibilities:
 *   - Iterate transformer layers in order
 *   - Execute layer pipeline (attention, FFN, norm)
 *   - Maintain GPU tensor residency (weights, KV cache)
 *   - Support prefill (full sequence processing)
 *   - Support decode (single token with KV cache)
 *   - Support batching (multiple sequences)
 *   - Support asynchronous execution (non-blocking)
 *
 * Design:
 *   - Owns GPU-resident tensors (weights, KV cache blocks)
 *   - Dispatches to IBackend for actual kernel execution
 *   - Manages tensor residency (ensures tensors are on GPU before use)
 *   - Supports both synchronous and asynchronous execution
 *
 * Usage:
 *   1. Create executor with config and backend
 *   2. Load model weights to GPU
 *   3. Call prefill() for prompt processing
 *   4. Call decode() for autoregressive generation
 *   5. Optionally use async variants for overlapping compute/transfer
 */
class TransformerExecutor {
public:
    /**
     * @brief Construct a TransformerExecutor.
     * @param graph The typed layer stack to run (from build_model_graph); the
     *        executor is arch-agnostic and runs whatever the graph describes.
     * @param ctx_size Maximum context size in tokens (KV cache capacity)
     * @param block_size KV cache paged-block size (tokens per physical block)
     * @param backend GPU backend for kernel dispatch
     * @param allocator Memory allocator for GPU tensors
     */
    TransformerExecutor(
        const ModelGraph& graph,
        int32_t ctx_size,
        int32_t block_size,
        IBackend* backend,
        std::shared_ptr<IMemoryAllocator> allocator);

    ~TransformerExecutor();

    // ── Execution Modes ────────────────────────────────────────────────

    /**
     * @brief Prefill: process full prompt sequence.
     *
     * Processes all tokens in the batch through all transformer layers.
     * Uses FlashAttention or PagedAttention depending on configuration.
     *
     * @param batch Input batch with prompt tokens
     * @return Logits tensor [n_tokens, n_vocab]
     */
    Tensor prefill(const llama_batch& batch);

    /**
     * @brief Decode: process single token with KV cache.
     *
     * Processes one token at a time, reusing KV cache from previous steps.
     * Uses PagedAttention for efficient KV cache management.
     *
     * @param batch Single-token batch
     * @return Logits tensor [1, n_vocab]
     */
    Tensor decode(const llama_batch& batch);

    /**
     * @brief MTP (nextn) block forward — qwen4 speculative decoding (ADR 0012).
     *
     * Runs the blk.<n_layer> MTP block over h_in: the trunk's t_h_nextn rows
     * [n_tokens, hc*n_embd] (row t = stream-major s*n_embd+d, the layout
     * mtp_h_rows() hands back), paired with batch.tokens at batch.positions /
     * batch.seq_ids (single slot — the QSA kpool cell↔position mapping is
     * single-stream, ADR 0009). Per token:
     *   hnorm(h) + enorm(tok_embd) → per-stream [e | h_s] → eh_proj → res_hc
     *   → hc_mix(attn) → full-attn QSA (own KV slot + kpool) → hc_combine
     *   → hc_mix(ffn) → MoE → hc_combine → t_h_nextn (h_out)
     *   → nextn hc_head_mix → the SHARED output head → logits.
     * Sets current_positions_/current_seq_ids_ like decode() (the flash/QSA
     * path reads them) and clears them on return. h_in row 0 may be zeros
     * (a sequence's first token pairs with an empty history, the reference's
     * initial pending_h).
     *
     * @param batch Tokens/positions/seq_ids of the MTP forward's rows
     * @param h_in Trunk t_h_nextn rows [n_tokens, hc*n_embd]
     * @param logits_out Draft logits [n_tokens, n_vocab]
     * @param h_out This block's t_h_nextn rows [n_tokens, hc*n_embd]
     */
    void execute_mtp(const llama_batch& batch, const Tensor& h_in,
                     Tensor& logits_out, Tensor& h_out);

    /**
     * @brief Whether this executor's model carries a qwen4 MTP (nextn) block.
     * Set by the builder when nextn_predict_layers == 1 and the GGUF has the
     * blk.<n_layer>.nextn.* tensors (and TEKOM_MTP != 0).
     */
    bool mtp_available() const { return graph_.qwen4.mtp; }

    /**
     * @brief The MTP block's layer index (== trunk layer count; weights live
     * under blk.<n_layer>.*, KV slot and kpool slot continue the trunk's).
     */
    int32_t mtp_layer_idx() const { return static_cast<int32_t>(graph_.layers.size()); }

    /**
     * @brief The trunk's t_h_nextn rows from the LAST prefill/decode call
     * [n_tokens, hc*n_embd] (empty when the graph has no MTP block). The
     * speculative-decode driver reads this after each trunk pass: row i pairs
     * with the token at row i (the draft/catch-up h input for the NEXT
     * position is row i+… — see MtpSpecDecoder). Valid until the next trunk
     * prefill/decode.
     */
    const Tensor& mtp_h_rows() const { return mtp_h_rows_; }

    /**
     * @brief Per-slot pending trunk h (the t_h_nextn row at the slot's last
     * committed position — the draft loop's h for the next token). Updated by
     * the prefill catch-up and read/written by the speculative-decode driver.
     */
    void set_mtp_h_pending(int32_t slot, const std::vector<float>& h);
    const std::vector<float>& mtp_h_pending(int32_t slot) const;

    /**
     * @brief DFlash2 target export: enable capture of the hidden states ENTERING
     * the enabled logical layer VISIT ids. Upstream semantics
     * (llama_set_embeddings_layer_inp): inkling2-loop indexes captures by layer
     * visit, not cache slot — visit order is prelude, core pass 0..n-1, postlude.
     * Valid ids: [0, n_logical] where n_logical = total layer visits
     * (n_phys + n_passes*(loop_end-loop_start)). Ids below n_logical capture the
     * PRE-norm hidden entering that layer visit; id n_logical itself is the
     * post-loop final hidden AFTER depth-mix + output norm (upstream
     * build_output registers t_layer_inp[n_layer] after the norm —
     * inkling2.cpp:441-445).
     * Rows land in dflash2_h_rows() as [n_rows, n_ids, n_embd] in ASCENDING id
     * order (upstream's device path requires ascending ids). Valid until the
     * next inkling prefill/decode (the mtp_h_rows() contract). Single-stream
     * batches only — a multi-slot batch clears the rows and warns (kpool
     * precedent). An empty list disables capture.
     */
    void set_dflash2_capture(const std::vector<int32_t>& layer_ids);
    const Tensor& dflash2_h_rows() const { return dflash2_h_rows_; }

    /**
     * @brief DFlash2 (ADR 0013): borrow another executor's weights for the
     * names this one lacks (token_embd / LM head — the drafter GGUF ships
     * neither; upstream's ctx_other equivalent). Non-owning: the donor must
     * outlive the borrower. Local weights always win; only missing names
     * fall through to the donor. CPU<->CPU (same-device) only — the borrowed
     * FP32 views are read on this executor's device.
     */
    void set_borrowed_weights(const TransformerExecutor& donor);

    /**
     * @brief Allocate an execute_mtp h_in buffer [n_rows, hc*n_embd]: copies
     * `rows` (n_rows*hc_dim floats) and zero-fills anything missing (the
     * reference pairs a sequence's first token with a zero pending_h).
     */
    Tensor mtp_h_input(const float* rows, int64_t n_rows);

    /**
     * @brief DFlash2 (block-diffusion draft model) injection decode — the draft's
     *        context-seeding pass (upstream build_inject). Rows of fused target
     *        features [n_rows, dflash2.n_embd_inp] (the target's hidden states at
     *        target_layer_ids, concatenated in that order) are projected
     *        (fc → enc norm) and written straight into this layer's KV cells at
     *        `positions` — no attention, no FFN: the draft's memory of the
     *        context IS the injected target features. Requires an attached KV
     *        cache; single slot.
     */
    void execute_dflash2_inject(const float* features, int64_t n_rows,
                                int32_t slot, const int32_t* positions);

    /**
     * @brief DFlash2 block decode — ONE forward over a noise block
     *        [id_last, mask × (block_size-1)] (upstream graph_dflash2). Returns
     *        the block logits [n_rows, embed.n_vocab] (padded-head rows trimmed
     *        to the draft vocab; scale/softcap per HeadSpec) and fills
     *        `lattice_out` [n_rows, top_k + top_k*top_k] with the packed
     *        candidate-selector lattice: row 0 = zeros (the anchor); row t ≥ 1 =
     *        [top_k candidate ids as floats, top_k×top_k transition scores,
     *        predecessor-major — score for (predecessor a, candidate b) at
     *        K + a*K + b]. The host Markov walk over the lattice lives in
     *        speculative_decode (the two-model driver). Single stream,
     *        n_rows ≤ block_size; sets/clears current_positions_/current_seq_ids_
     *        like execute_mtp.
     */
    Tensor execute_dflash2_block(const std::vector<uint32_t>& tokens, int32_t slot,
                                 const std::vector<int32_t>& positions,
                                 float* lattice_out);

    /**
     * @brief Speculative-decode rollback state (ADR 0012): the executor's
     * persistent per-position state a multi-row verify pass pollutes for
     * rejected positions and that cannot be recomputed — the SSM scan states
     * + conv tails (qwen4 reuses the qwen35 vectors) and the PLE conv
     * windows. Snapshot before the verify pass; restore on partial
     * acceptance. The QSA k-pools roll back by TRUNCATION instead (their
     * per-cell mirror keeps the committed cells exact — spec_kpool_rollback),
     * and the KV block table via llama_kv_cache_view::rollback_from.
     * Slot-scoped since ADR 0018: the SSM vectors are [layer][slot], so the
     * snapshot captures only the round's slot column — another slot's state
     * is never copied or clobbered.
     * ponytail: the snapshot copies the captured slot's full state (~60
     * MB/round for qwen4-35B's SSM scan states) even on full acceptance;
     * the verify pass dominates anyway — per-layer lazy snapshots if
     * MTP-round profiling ever shows the snapshot copy hot.
     */
    struct SpecStateSnapshot {
        int32_t slot = -1;  // the KV slot whose columns were captured (>= 0)
        // Per layer: the captured slot's state blob (empty = the slot had
        // no column yet — restore skips it). qwen4's PLE conv is
        // batch-global (single-stream), copied whole.
        std::vector<std::vector<float>> ssm_states;
        std::vector<std::vector<float>> ssm_conv_tails;
        std::vector<std::vector<float>> ple_conv_states;
    };
    /// @param slot the KV slot (>= 0) the verify pass will run at
    SpecStateSnapshot snapshot_spec_state(int32_t slot);
    void restore_spec_state(const SpecStateSnapshot& s);

    /**
     * @brief DFlash2 (ADR 0013) inkling rollback state: the conv tails + the
     * pre-verify KV row count, PER LOGICAL LAYER VISIT. Inkling's persistent
     * state IS the per-visit KV/conv vectors (the paged view is a PLACEHOLDER,
     * and the vectors are keyed by layer visit 0..n_logical-1 — NOT by batch
     * slot), so MTP's kpool/SSM machinery does not apply here.
     *
     * The verify pass appends K/V rows and pushes the conv for EVERY row it
     * processes, so a partial round rolls back in two steps (the driver
     * orchestrates): snapshot before the verify pass; on partial acceptance
     * rollback_inkling_to() restores the conv and truncates the KV to the
     * snapshot's row count, and the driver then REPLAYS the committed rows
     * through the trunk — one multi-row forward that re-appends exactly the
     * committed K/V and re-pushes the conv, ending in the state plain decode
     * would have produced. The conv tails are fixed-size, so the snapshot
     * never copies the (context-length-growing) KV.
     * Slot-scoped since ADR 0018: the state vectors are [visit][seq], so the
     * snapshot captures only the round's seq column.
     */
    struct InklingRollbackState {
        int32_t seq = -1;  // the KV slot whose columns were captured (>= 0)
        std::vector<std::vector<float>> conv;  // per visit (n_sconv·ntail floats)
        std::vector<int64_t> nkv;              // per visit, pre-verify row count
    };
    /// @param seq the KV slot (>= 0) the verify/replay rounds run at
    InklingRollbackState snapshot_inkling_rollback(int32_t seq) const;
    void rollback_inkling_to(const InklingRollbackState& s);

    /**
     * @brief Truncate the QSA k-pools to the committed cell counts (ADR
     * 0012): every existing trunk QSA layer's pool to `trunk_cells` (the
     * verify pass's cells for committed positions are exact and stay; the
     * rejected positions' go), the MTP block's pool (if built) to
     * `mtp_cells` (the draft loop's cells carry draft-h values — wrong for
     * every position; the catch-up re-pushes the committed rows).
     */
    void spec_kpool_rollback(int64_t trunk_cells, int64_t mtp_cells);

    /**
     * @brief Compute the embedding tensor for a batch.
     *
     * Token lookup -> image-embedding interleave (batch.image_patches) ->
     * positional embeddings -> embedding post-stage (BERT-style segment
     * embedding + embedding norm). The same sequence prefill()/decode() run;
     * exposed so tests can assert the interleave in isolation.
     *
     * @param batch Input batch (tokens, positions, seq_ids, image_patches)
     * @return Embedding tensor [n_tokens, n_embd]
     */
    Tensor compute_embeddings(const llama_batch& batch);

    /**
     * @brief True when the layer's "operator norm" feeds a shortconv block rather
     * than standard attention. Detected by the presence of `shortconv.in_proj`
     * in the weight set (the GGUF stores one or the other per block). Public so
     * tests and callers can inspect the per-block arch routing.
     */
    bool is_shortconv_layer(int32_t layer_idx) const;

    /**
     * @brief Complete: prefill + autoregressive decode.
     *
     * Runs a full sequence: encode prompt then autoregressively decode.
     *
     * @param prompt_tokens Input token IDs
     * @param n_predict Maximum tokens to generate
     * @param sampling_params Sampling configuration
     * @return Vector of generated token IDs
     */
    std::vector<uint32_t> complete(
        const std::vector<uint32_t>& prompt_tokens,
        int32_t n_predict,
        const llama_sampling_params& params = {});

    // ── Async Execution ────────────────────────────────────────────────

    /**
     * @brief Async prefill: process prompt without blocking.
     * @param batch Input batch
     * @param stream CUDA stream or Metal command buffer (nullptr for default)
     * @return Shared pointer to AsyncHandle for completion tracking
     */
    std::shared_ptr<AsyncHandle> prefill_async(const llama_batch& batch, void* stream = nullptr);

    /**
     * @brief Async decode: process single token without blocking.
     * @param batch Single-token batch
     * @param stream CUDA stream or Metal command buffer
     * @return Shared pointer to AsyncHandle for completion tracking
     */
    std::shared_ptr<AsyncHandle> decode_async(const llama_batch& batch, void* stream = nullptr);

    /**
     * @brief Wait for async operation to complete.
     * @param handle The async handle to wait on
     */
    void wait(const AsyncHandle& handle);

    // ── Async Internal Helpers ─────────────────────────────────────────

    /**
     * @brief Register an async operation for tracking.
     * @return The async operation ID
     */
    uint64_t register_async_op(const std::shared_ptr<AsyncHandle>& handle);

    /**
     * @brief Mark an async operation as complete.
     * @param op_id The async operation ID
     * @param success Whether the operation succeeded
     * @param error_msg Error message if failed
     */
    void complete_async_op(uint64_t op_id, bool success = true,
                          const std::string& error_msg = "");

    /**
     * @brief Execute the callback for an async handle if not already executed.
     * @param handle The async handle
     */
    void execute_callback(const std::shared_ptr<AsyncHandle>& handle);

    /**
     * @brief Find an async handle by op_id.
     * @param op_id The operation ID
     * @return Shared pointer to the handle, or nullptr if not found
     */
    std::shared_ptr<AsyncHandle> find_async_op(uint64_t op_id);

    // ── Tensor Residency Management ────────────────────────────────────

    /**
     * @brief Load model weights to GPU.
     * @param model The model to load weights from. Non-const: the dispatcher
     *        releases each tensor's host bytes after its device upload
     *        succeeds (flattens the 2x-file-size load peak).
     */
    void load_weights(llama_model& model);

    /**
     * @brief Unload model weights from GPU.
     */
    void unload_weights();

    /**
     * @brief Ensure a tensor is on the GPU before use.
     * @param tensor The tensor to check/move
     */
    void ensure_on_device(Tensor& tensor);

    /**
     * @brief Synchronize all GPU operations.
     */
    void sync();

    // ── KV Cache Management ────────────────────────────────────────────

    /**
     * @brief Initialize KV cache on GPU.
     * @param ctx_size Maximum context size in tokens
     * @param cache_type KV cache storage type (f32 default, f16, bf16,
     *        q8_0, q4_0, q5_0, q4_1, q5_1). K/V are stored quantized in this
     *        type and dequantized to FP32 for attention.
     */
    void init_kv_cache(int32_t ctx_size, const std::string& cache_type = "f32",
                       int32_t n_slots = 1);

    /**
     * @brief Clear one cache slot (or the whole cache). The DFlash2 drafter's
     * private view is reset alongside the target's on slot release / request
     * start, so a reused slot never drafts over a previous occupant's
     * injected rows (stale rows sit inside later SWA windows — acceptance
     * keeps the output correct either way, but the drafts would be wasted).
     */
    void clear_kv_slot(int32_t slot);
    void clear_kv();

    /**
     * @brief Release one KV slot's persistent RECURRENT state (ADR 0018):
     * clears the slot's column of every [layer][slot] state container and
     * drops its MTP pending-h / qwen4 token-history entries. Insurance —
     * the per-slot pos-0 reset already guarantees a reused slot starts
     * clean; this stops stale map entries growing across slot reuses and
     * keeps released slots' memory from being held.
     */
    void clear_recurrent_state(int32_t slot);

    /**
     * @brief Attach an externally owned KV cache view (non-owning).
     *
     * llama_context uses this so the context and the executor share ONE
     * paged KV cache (one allocation, one block table) instead of each
     * keeping a private copy. The view must outlive the executor; an
     * attached view is detached (not cleared/freed) by reset_kv_cache().
     * @param view KV cache view owned by the caller
     */
    void attach_kv_cache(llama_kv_cache_view* view);

    /**
     * @brief Reset KV cache (free all blocks).
     */
    void reset_kv_cache();

    /**
     * @brief Get KV cache memory usage.
     */
    size_t kv_cache_memory_used() const;

    /**
     * @brief Check if KV cache is initialized.
     */
    bool kv_cache_initialized() const { return kv_cache_initialized_; }

    // ── Statistics ─────────────────────────────────────────────────────

    /**
     * @brief Get total GPU memory used (weights + KV cache + activations).
     */
    size_t total_gpu_memory_used() const;

    /**
     * @brief Get number of active sequences.
     */
    int32_t n_sequences() const;

    /**
     * @brief Get the graph the executor runs.
     */
    const ModelGraph& graph() const { return graph_; }

    /**
     * @brief Get the backend.
     */
    IBackend* backend() const { return backend_; }

    // ── Scheduler Configuration ────────────────────────────────────────

    /**
     * @brief Get the layer execution scheduler.
     */
    LayerExecutionScheduler* scheduler() const { return scheduler_.get(); }

    /**
     * @brief Get the scheduler configuration.
     */
    const LayerSchedulerConfig& scheduler_config() const { return scheduler_config_; }

    /**
     * @brief Set the scheduler configuration and rebuild the scheduler.
     *
     * Calling this replaces the existing scheduler with a new one
     * using the updated configuration.
     */
    void set_scheduler_config(const LayerSchedulerConfig& config);

private:
    ModelGraph graph_;
    int32_t ctx_size_;    // KV cache capacity (tokens)
    int32_t block_size_;  // KV paged-block size (tokens per physical block)
    IBackend* backend_;
    std::shared_ptr<IMemoryAllocator> allocator_;

    // GPU tensor residency
    GpuTensorTracker tensor_tracker_;

    // Weight dispatcher (quantization-aware)
    std::unique_ptr<WeightDispatcher> weight_dispatcher_;
    // DFlash2 (ADR 0013): the donor dispatcher for borrowed weights (see
    // set_borrowed_weights). Null = nothing borrowed.
    WeightDispatcher* borrowed_dispatcher_ = nullptr;

    // Layer execution scheduler (overlaps compute and memory movement)
    std::unique_ptr<LayerExecutionScheduler> scheduler_;
    LayerSchedulerConfig scheduler_config_;

    // KV cache. kv_cache_owner_ holds the view in standalone mode
    // (init_kv_cache); in attached mode (attach_kv_cache) it is empty and
    // kv_cache_ is a non-owning pointer to the caller's view.
    std::unique_ptr<llama_kv_cache_view> kv_cache_owner_;
    llama_kv_cache_view* kv_cache_ = nullptr;
    bool kv_cache_initialized_ = false;

    // Active sequences
    std::map<int32_t, std::vector<uint32_t>> active_sequences_;
    std::map<int32_t, int32_t> seq_positions_;
    mutable std::mutex sequences_mutex_;

    // ── Async Execution State ──────────────────────────────────────────

    /**
     * @brief Track in-flight async operations.
     *
     * Maps async operation IDs to their handles and completion events.
     * Used to track multiple in-flight operations and provide
     * synchronization primitives.
     */
    mutable std::mutex async_mutex_;
    std::map<uint64_t, std::shared_ptr<AsyncHandle>> active_async_ops_;
    uint64_t async_op_counter_ = 0;

    // Current positions for RoPE (set by prefill/decode, read by execute_attention)
    std::vector<int32_t> current_positions_;
    // Current per-token KV slots (== batch seq_ids; D6 continuous batching).
    // execute_attention stores K/V per slot and groups attention per slot.
    std::vector<int32_t> current_seq_ids_;

    // gemma4 (Track 3) PLE: the per-layer input projections [n_tokens, ple_dim * n_layer]
    // (gather by token id + sqrt(ple_dim) scale + per_layer_model_proj + RMS-norm +
    // 1/sqrt(2) scale), computed once per batch by the prefill/decode drivers and
    // read by execute_gemma4_ple_layer. Empty for non-gemma4 graphs.
    Tensor ple_inputs_;

    // Per-slot grouping of the current batch's rows (ADR 0018): rows are
    // grouped by current_seq_ids_ (the KV slot each row belongs to) so each
    // recurrent family runs its scan per stream against per-slot state.
    // Throws on a seq_id outside [0, n_slots) — callers invoke it BEFORE any
    // state mutation, so a rejected batch leaves state intact. Batches
    // without per-row seq_ids (legacy single-stream) run as one group at
    // slot 0, identical to the pre-ADR-0018 iteration.
    struct SlotGroups {
        std::vector<std::vector<int64_t>> rows;  // rows[slot], batch order
        std::vector<int32_t> slots;              // non-empty slots, ascending
        int32_t n_slots = 1;
    };
    SlotGroups batch_rows_by_slot(int64_t n_tokens) const;

    // SSM (granitehybrid) persistent state, indexed [layer][slot] (ADR 0018):
    // ssm_states_[l][s] = [dt_rank, ssm_state, d_head] FP32 scan state,
    // ssm_conv_tails_[l][s] = (ssm_conv_k - 1) * conv_dim conv tail. Slots
    // allocate lazily on first use (an untouched slot never allocates). A
    // group of rows whose minimum position is 0 resets ONLY that slot.
    std::vector<std::vector<std::vector<float>>> ssm_states_;
    std::vector<std::vector<std::vector<float>>> ssm_conv_tails_;

    // Shortconv (LFM2) persistent state, indexed [layer][slot] (ADR 0018):
    // the last (l_cache-1) pre-conv rows per slot, oldest first, each
    // n_embd floats. HF LFM2 keeps a conv_state across decode steps
    // (causal_conv1d_update); without it a 1-token decode sees only its own
    // row. Slots allocate lazily on first use; a group of rows whose minimum
    // position is 0 resets ONLY that slot.
    std::vector<std::vector<std::vector<float>>> shortconv_states_;

    // Lightning-attention (MiniMax-01) persistent state, indexed
    // [layer][slot] (ADR 0018): la_states_[l][s] = [n_head, d, d] FP32 (the
    // per-head S_h matrix). Zero at start; slots allocate lazily on first
    // use; a group of rows whose minimum position is 0 resets ONLY that slot.
    std::vector<std::vector<std::vector<float>>> la_states_;

    // KDA (Kimi-Linear "Kimi Delta Attention") persistent state, indexed
    // [layer][slot] (ADR 0018): kda_states_[l][s] = [n_head, d, d] FP32 (the
    // per-head delta-rule S_h matrix), kda_conv_tails_[l][s] =
    // 3·(kda_conv_k-1)·d_inner (the causal-conv tails for Q, K, V each,
    // oldest first). Zero at start; slots allocate lazily on first use; a
    // group of rows whose minimum position is 0 resets ONLY that slot.
    std::vector<std::vector<std::vector<float>>> kda_states_;
    std::vector<std::vector<std::vector<float>>> kda_conv_tails_;

    // Qwen3.5 (Track 3) persistent state, indexed [layer][slot] (ADR 0018):
    // qwen35_states_[l][s] = [num_v_heads, d, d] FP32 (the per-v-head
    // delta-rule S_h matrix), qwen35_conv_tails_[l][s] = (conv_k-1)·
    // conv_channels (the causal-conv tail for the fused Q|K|V buffer, oldest
    // first). Zero at start; slots allocate lazily on first use; a group of
    // rows whose minimum position is 0 resets ONLY that slot. Shared with
    // qwen4's SSM branch (executor_qwen4.cpp — single-stream, indexed by
    // the request's slot) and copied slot-scoped by the MTP spec snapshot.
    std::vector<std::vector<std::vector<float>>> qwen35_states_;
    std::vector<std::vector<std::vector<float>>> qwen35_conv_tails_;

    // Qwen4 (qwen4exp) HyperConnections wide residual state, indexed by
    // layer_idx: qwen4_hc_[l] = [hc, n_tokens, n_embd] FP32. Layer 0
    // initializes from the token embedding; each layer reads the previous
    // layer's state and writes its own. Reset on new sequence (min_pos==0).
    std::vector<std::vector<float>> qwen4_hc_;

    // Qwen4 MTP (ADR 0012): the trunk's t_h_nextn rows [n_tokens, hc*n_embd]
    // from the last prefill/decode (empty when no MTP block), and the
    // per-slot pending trunk h (the row at the slot's last committed position
    // — the draft loop's h input for the next token). mtp_h_pending_ is
    // written by the prefill catch-up and by the speculative-decode driver.
    Tensor mtp_h_rows_;
    std::map<int32_t, std::vector<float>> mtp_h_pending_;

    // DFlash2 target export: the captured hidden rows [n_rows, n_ids, n_embd]
    // (ascending capture-id order) + the enabled logical visit ids (sorted,
    // deduped; empty = capture off). Written by run_inkling_forward.
    Tensor dflash2_h_rows_;
    std::vector<int32_t> dflash2_capture_ids_;

    // Qwen4 PLE: the current batch's token ids (set by prefill/decode, read by
    // the PLE n-gram hash) + a per-sequence token history indexed by absolute
    // position (the n-gram context reads positions p, p-1, …, p-(ngram-1);
    // decode needs the predecessors from earlier steps). Both persist across
    // prefill/decode for one generation.
    std::vector<uint32_t> current_tokens_;
    std::map<int32_t, std::vector<uint32_t>> qwen4_token_hist_;

    // Qwen4 PLE dilated-conv state, indexed by the PLE layer's position in
    // q4.ple_layers: [(ple_conv_kernel-1)*ngram_size, hc_dim] FP32 — the rolling
    // history of grouped-normed gated-value rows (oldest first) the dilated
    // depthwise causal conv reads. Zero at start; reset on new sequence.
    std::vector<std::vector<float>> qwen4_ple_conv_state_;

    // Qwen4 QSA (sparse attention): the per-layer indexer k-pool state
    // (ADR 0009) — pooled indexer keys + the in-progress block's raw-key
    // staging, for QSA layers (attn.qsa_compress > 0). Lazily constructed,
    // reset on a new sequence (min_pos==0) like the HC/SSM states; the
    // single-stream shared-state ceiling applies (same precedent).
    std::vector<std::unique_ptr<KpoolCache>> qwen4_kpool_;

    // Inkling-2 (inkling2_loop) persistent state, indexed [visit][seq]
    // (ADR 0018). n_visit = 48 = 24 physical + (n_passes-1)*(core_end-
    // core_start) re-runs; a visit's weights come from its PHYSICAL layer
    // (layer_phys), but each (visit, seq) keeps its own KV + conv state —
    // concurrent sequences never share a buffer. A sequence whose first row
    // is at position 0 resets ONLY its own columns (run_inkling_forward).
    //   inkling_conv_[v][s] = n_sconv_channels·(n_conv-1) FP32 — the shared
    //       causal-conv state (K@0, V@n_embd_k_gqa, attn-post@2·n_embd_k_gqa,
    //       ffn-post@2·n_embd_k_gqa+n_embd); conv_state[ch·(n_conv-1)+lag],
    //       lag oldest→recent.
    //   inkling_k_/v_[v][s] = growing KV, each row n_kv·head_dim floats
    //       (row i = the sequence's i-th token); inkling_nkv_[v][s] = the
    //       row count before the current batch.
    std::vector<std::vector<std::vector<float>>> inkling_conv_;
    std::vector<std::vector<std::vector<float>>> inkling_k_;
    std::vector<std::vector<std::vector<float>>> inkling_v_;
    std::vector<std::vector<int64_t>> inkling_nkv_;

    // ── Layer Execution ────────────────────────────────────────────────

    /**
     * @brief Execute a single transformer layer.
     * @param layer_idx Layer index
     * @param input Input tensor [batch, seq_len, n_embd]
     * @param output Output tensor [batch, seq_len, n_embd]
     */
    void execute_layer(int32_t layer_idx, const Tensor& input, Tensor& output);

    /**
     * @brief Execute a gemma4 per-layer PLE step + layer-out scale (Track 3).
     *
     * After the attention+FFN sublayer (+ their residuals): the per-layer
     * embedding branch (gelu(W_gate @ hidden) ⊙ ple_slice, W_proj, RMS-norm,
     * residual add) is applied, then the optional layer_output_scale (out_scale)
     * multiplies the layer output. No-op for non-gemma4 graphs.
     * @param layer_idx Layer index
     * @param hidden_states Layer output [n_tokens, n_embd] (modified in-place)
     */
    void execute_gemma4_ple_layer(int32_t layer_idx, Tensor& hidden_states);

    /**
     * @brief Build the gemma4 PLE per-layer input projections [n_tokens, ple_dim * n_layer].
     *
     * Gathers per_layer_token_embd rows by token id (sqrt(ple_dim) scale),
     * projects the (already embed-scaled) embeddings by per_layer_model_proj
     * (1/sqrt(n_embd) scale), RMS-normalizes each (token, layer) 256-row with
     * per_layer_proj_norm, adds, and scales by 1/sqrt(2). Stored in ple_inputs_
     * for execute_gemma4_ple_layer. No-op for non-gemma4 graphs.
     * @param batch The batch (for the token ids)
     * @param embeddings Scaled embedding rows [n_tokens, n_embd]
     */
    void compute_gemma4_ple(const llama_batch& batch, const Tensor& embeddings);

    /**
     * @brief Execute attention sub-layer with fused RMSNorm+QKV projection.
     * @param layer_idx Layer index
     * @param input Input tensor [n_tokens, n_embd]
     * @param output Output tensor [n_tokens, n_embd]
     */
    void execute_attention(
        int32_t layer_idx,
        const Tensor& input,
        Tensor& output);

    /**
     * @brief Execute FFN sub-layer.
     * @param layer_idx Layer index
     * @param input Input tensor
     * @param output Output tensor
     */
    void execute_ffn(int32_t layer_idx, const Tensor& input, Tensor& output);

    /**
     * @brief Execute a MoE FFN sub-layer (M5/M6: granitehybrid, deepseek2).
     *
     * stage-norm → router (sigmoid) → per-token top-k (weights normalized) →
     * expert-major accumulation: for each routed expert, one batched gate/up
     * GEMM + SwiGLU + down GEMM over exactly the tokens that routed to it,
     * scaled by the token's weight and added to the shared output. Shared
     * expert(s) (fused into one width-`shared_width` tensor) run as a plain
     * dense SwiGLU on all tokens and are added unweighted. Residual add last.
     *
     * @param layer_idx Layer index (MoE block)
     * @param input Input tensor [n_tokens, n_embd]
     * @param output Output tensor [n_tokens, n_embd] (input + MoE result)
     */
    void execute_ffn_moe(int32_t layer_idx, const Tensor& input, Tensor& output,
                         bool do_residual = true);

    /**
     * @brief Execute a DeepSeek-V2 MLA (multi-head latent attention) block
     * (M6 deepseek2; replaces the standard attention sublayer).
     *
     * stage-norm → q = W_q@h and kv_a = W_kv_a@h (→ [kv_lora latent | shared
     * k-rope]) → latent RMSNorm (attn_kv_a_norm, host: strided block) →
     * kv_b = W_kv_b@latent (→ per-head k_nope ‖ v) → RoPE on the rope tails
     * (qk_rope_dim freqs; q per head, shared k-rope once per token) → K =
     * [k_nope | k_rope], V zero-padded to head_dim → flash attention through
     * the KV cache (run_flash_with_cache, scale 1/sqrt(head_dim)) → slice the
     * first v_dim of each head → O projection → residual add.
     *
     * @param layer_idx Layer index (MLA block)
     * @param input Input tensor [n_tokens, n_embd]
     * @param output Output tensor [n_tokens, n_embd] (input + MLA result)
     */
    void execute_mla(int32_t layer_idx, const Tensor& input, Tensor& output);

    /**
     * @brief Execute a Granite Mamba2 SSM block (M5 granitehybrid; replaces the
     * attention sublayer).
     *
     * stage-norm → in_proj [N, inner*2 + 2*groups*state + dt_rank] → split
     * (gate | conv-in | dt) → depthwise causal conv1d + bias + silu on
     * conv-in → split (x | B | C) → per-head selective scan over x with the
     * persistent (state, conv tail) below → gated RMSNorm (y*silu(gate) first,
     * then global RMS over d_inner) → out_proj → ×residual_scale → residual
     * add.
     *
     * State: per-slot per SSM layer — ssm_states_[l][slot] / conv tails
     * (ADR 0018). Batch rows are grouped by seq_id; each group's scan runs
     * against its own slot's state, and a group whose minimum position is 0
     * resets only that slot (concurrent streams are independent).
     *
     * @param layer_idx Layer index (SSM block)
     * @param input Input tensor [n_tokens, n_embd]
     * @param output Output tensor [n_tokens, n_embd] (input + SSM result)
     */
    void execute_ssm(int32_t layer_idx, const Tensor& input, Tensor& output);

    /**
     * @brief Execute one MiniMax-01 Lightning-attention (linear) block.
     *
     * Decay-gated linear attention with a per-head d×d recurrent state
     * (no RoPE, no KV cache, no conv). Pre-normalize → W_qkv → silu → split
     * Q/K/V → per-head recurrence (out = S@(Q·q_decay) + V·(K·Q); state
     * S ← S·e^{-slope} + K⊗V) → RMS over [n_head·d] (attn_norm_2) →
     * sigmoid gate (W_g) → W_o. The block output is added to the SCALED
     * STAGE-NORMED input (residual_is_normed), not the raw input. Prefill is
     * a sequential per-token scan (token t reads token t-1's state), like
     * execute_ssm. Host recurrence on unified memory; GEMMs on the backend.
     *
     * @param layer_idx Layer index (linear-attention block)
     * @param input Input tensor [n_tokens, n_embd]
     * @param output Output tensor [n_tokens, n_embd] (block result)
     */
    void execute_linear_la(int32_t layer_idx, const Tensor& input, Tensor& output);

    /**
     * @brief Kimi-Linear KDA (Kimi Delta Attention) block — gated delta-net
     * linear attention. RMS(attn_norm) → fused/split QKV → causal conv1d (siLU,
     * persistent tail) per Q/K/V → decay g1 = softplus(A·(f_b(f_a)+dt_b)),
     * beta = sigmoid(W_beta) → L2-norm q/k → per-head gated delta-rule
     * recurrence (S = S·diag(exp g); S += k⊗(β(v−Sᵀk)); o = Sᵀ(q/√d)) →
     * o_norm·sigmoid(gate) → W_o. Standard residual add. Prefill is a
     * sequential per-token scan (token t reads token t-1's state), like
     * execute_ssm. Host recurrence on unified memory; GEMMs on the backend.
     *
     * @param layer_idx Layer index (KDA block)
     * @param input Input tensor [n_tokens, n_embd]
     * @param output Output tensor [n_tokens, n_embd] (block result)
     */
    void execute_kda(int32_t layer_idx, const Tensor& input, Tensor& output);

    /**
     * @brief Qwen3.5 gated-delta-net (recurrent) block. RMS(attn_norm) →
     *        fused attn_qkv + attn_gate + ssm_beta/ssm_alpha projections →
     *        gate = softplus(alpha+dt_bias)·ssm_a (per v-head), beta =
     *        sigmoid(ssm_beta) → causal depthwise conv over the fused
     *        [Q|K|V] buffer (siLU, persistent tail) → L2-norm q/k per head →
     *        per-v-head delta-rule recurrence (s *= exp(gate);
     *        sk = sᵀk; d = (v−skᵀ)·β; s += k⊗d; o = sᵀ(q/√d)) →
     *        rms_norm(o, ssm_norm)·silu(z) → W_out. Standard residual add.
     *        Prefill is a sequential per-token scan (token t reads token t-1's
     *        state), like execute_kda. Host recurrence on unified memory;
     *        GEMMs on the backend.
     *
     * @param layer_idx Layer index (recurrent block)
     * @param input Input tensor [n_tokens, n_embd]
     * @param output Output tensor [n_tokens, n_embd] (block result)
     */
    void execute_qwen35_recr(int32_t layer_idx, const Tensor& input, Tensor& output);

    /**
     * @brief Qwen4 (qwen4exp) layer: HC wide residual + attn/SSM + MoE.
     *
     * Owns the full layer forward: hc_mix → attn/SSM → hc_combine → hc_mix
     * → MoE(+shared) → hc_combine. The HC residual [hc, n_tokens, n_embd]
     * persists across layers in qwen4_hc_ (layer 0 initializes from the
     * embedding; each layer reads the previous layer's state). The fused
     * hc_down_inject [hc_dim, hc_lr+hc] is GEMM'd as one and the output
     * split into down + inject columns.
     */
    void execute_qwen4_layer(int32_t layer_idx, const Tensor& input, Tensor& output);

    // ── DFlash2 helpers (executor_dflash2.cpp) ────────────────────────
    // One conv-augmented draft layer: attn branch (stage norm → dynamic conv →
    // QKV → non-causal windowed flash → O-proj → conv) + FFN branch (norm →
    // conv → SwiGLU → conv), residuals per the upstream build_layers.
    void execute_dflash2_layer(int32_t layer_idx, const Tensor& input, Tensor& output);
    // Pack the candidate-selector lattice rows (top_k + transition scores) from
    // the final normalized hidden (the gate source) and the trimmed logits.
    void dflash2_selector_lattice(const Tensor& t_embd, const Tensor& logits,
                                  const std::vector<uint32_t>& tokens, float* out);

    // ── Qwen4 HC helpers (shared by execute_qwen4_layer, the prefill/decode
    //    output collapse, and execute_mtp — ADR 0012) ──────────────────────

    /** hc_mix result: the mixed [n_tokens, n_embd] row + the per-stream inject [n_tokens, hc]. */
    struct HcMixResult { Tensor mixed; Tensor inject; };

    /**
     * @brief One HC mix: grouped RMSNorm over the [hc, n_tokens, n_embd]
     *        residual → fused down+inject GEMM → SiLU(/hc) → up GEMM →
     *        sigmoid gate → mean over streams. Weights: prefix + hc_<tag>_{norm,down_inject,up}.
     */
    HcMixResult qwen4_hc_mix(int32_t layer_idx, const float* hc_data,
                             int64_t n_tokens, const std::string& tag);

    /**
     * @brief One HC combine: res += block_out * 2·sigmoid(inject/hc),
     *        broadcast over streams (in-place on hc_io).
     */
    void qwen4_hc_combine(float* hc_io, const float* block_out,
                          const float* inject, int64_t n_tokens);

    /**
     * @brief The qwen4 full-attention sublayer (fused Q+gate, QK norm,
     *        MRoPE, QSA mask/gather, output gate, O proj) writing
     *        [n_tokens, n_embd] into block_ptr. QSA layers (qsa_compress > 0)
     *        score via qsa_select; layer_idx may be the MTP block's
     *        (== trunk n_layer) — the extended layer_spec/weight-prefix
     *        accessors route its spec and blk.<n_layer>.* weights.
     */
    void qwen4_full_attn(int32_t layer_idx, const float* cur_ptr,
                         int64_t n_tokens, int32_t min_pos, float* block_ptr);

    /**
     * @brief The inject-free HC head mix (grouped RMSNorm → down → SiLU(/hc)
     *        → up → sigmoid gate → mean over streams → [n_tokens, n_embd]).
     *        Used by the prefill/decode output collapse (output_hc_*) and the
     *        MTP head mix (blk.<n>.nextn.hc_head_*) — the reference's
     *        build_hc_mix with null inject.
     */
    Tensor qwen4_hc_collapse(const float* hc_data, int64_t n_tokens,
                             const std::string& norm_w,
                             const std::string& down_w,
                             const std::string& up_w);

    /**
     * @brief Flatten [hc, n_tokens, n_embd] → [n_tokens, hc*n_embd]
     *        (row t = s*n_embd + d — the reference's t_h_nextn reshape_2d).
     */
    Tensor qwen4_hc_flatten(const float* hc_data, int64_t n_tokens);

   /**
    * @brief Inkling-2 (inkling2_loop) looped forward: prelude [loop_start..) →
    *        n_passes × core [loop_start, loop_end) (cross-pass bank / message
    *        control) → postlude [loop_end..). Owns the block residual-
    *        checkpoints. Replaces the per-layer execute_layer loop when
    *        graph_.inkling.active. Prefill + decode are one per-token scan.
     *        Output logits are compacted to the batch's FLAGGED rows (the
     *        ADR-0011 contract, ADR 0017 follow-up); the dflash2 captures
     *        still cover every position (they read hidden states, not
     *        logits).
     */
    void run_inkling_forward(Tensor& hidden_states, const llama_batch& batch);

   /**
    * @brief One Inkling-2 layer (attention + causal conv + situ-MoE + ffn
    *        conv + residual), keyed by layer visit (KV/conv state is
    *        [visit][seq] — ADR 0018) and physical layer (weights). `ip` is
    *        the block-visit index (ip % attn_res-block_size == 0 pushes a
    *        residual checkpoint); `blocks` accumulates checkpoints; `message`
    *        ([4, n_tokens, n_embd]) + the physical layer's loop weights carry
    *        the cross-pass control (nullptr on pass 0 / non-core layers).
    */
   Tensor execute_inkling_layer(int32_t visit, int32_t physical, int32_t ip,
                                const Tensor& cur_in, std::vector<Tensor>& blocks,
                                const Tensor* message);

   /**
    * @brief Inkling-2 depth-mix: soft-attention over the RMS-normed
    *        block-checkpoint stack (last-first) + cur, with `n_queries` learned
    *        query rows (query[q·n_embd + i]). Returns [n_queries, n_tokens,
    *        n_embd]: out[q,t] = Σ_s softmax_s(states_s·query_q/√n_embd)·states_s.
    */
   Tensor inkling_mix(const std::vector<Tensor>& blocks, const Tensor& cur,
                      const float* query, int64_t n_queries,
                      int64_t n_tokens, int64_t n_embd);

   /**
    * @brief Inkling-2 loop control (passes 2+): (1-forget)·cur + gain·message,
    *        where gain/forget = tanh(LoRA(rms_norm([cur; message]))) and the
    *        LoRA matrices are the physical layer's loop_<c>_ctrl_down/gain/
    *        forget. In-place on cur; message is [4, n_tokens, n_embd].
    */
   void inkling_control(float* cur, const float* message, int32_t physical,
                        int32_t ctrl, int64_t n_tokens, int64_t n_embd);

    /**
     * @brief Store K/V into the per-slot KV cache and run flash attention
     * grouped by slot (D6 continuous batching). Shared by execute_attention
     * (Softmax) and execute_mla (Mla): the grouped staging, the quantized /
     * FP32 KV build, and the multi-group Q staging/scatter live here so the
     * two paths never diverge.
     *
     * All tensors are attention layout [n_tokens, n_{kv_}heads, head_dim]
     * (out: [n_tokens, n_heads, head_dim]); q/k/v are read, out is zeroed
     * then written. With no KV cache attached (demo mode) the current K/V are
     * attended directly.
     *
     * mask (QSA, qwen4): [n_tokens, staged-kv] row-major additive keep mask
     * (0 keep / -inf drop) for the single-stream path — its columns follow
     * the staged kv range in position order (dense from cell 0 for qwen4).
     * nullptr = dense causal selection. A non-null mask with multiple slot
     * groups throws (single-stream ceiling, ADR 0009); masked calls fall
     * through the paged/quant fast paths to the FP32-build flash path.
     *
     * sel_idxs/n_sel (QSA gather, decode): kept-cell indices from
     * qsa_build_sel, in staged-row space. When provided and safe (single
     * query token, single slot group, no window/sinks, the staged rows align
     * with cells cell-for-cell, TEKOM_QSA_GATHER != "0"), the FP32-build
     * path stages ONLY those rows and runs the unmasked kernel over the
     * compact set — pruning then skips the dequant + attention work of the
     * dropped cells (masked-dense computed every cell; ADR 0009's ceiling).
     * Any condition missing → the masked-dense path, unchanged.
     */
    void run_flash_with_cache(int32_t layer_idx, int64_t n_tokens, int64_t n_heads,
                              int64_t n_kv_heads, int64_t head_dim,
                              const float* q, const float* k, const float* v,
                              float* out, const float* mask = nullptr,
                              const int32_t* sel_idxs = nullptr, int64_t n_sel = 0);

    /**
     * @brief QSA selection for one qwen4 full-attention layer (qsa_compress > 0).
     *
     * Pushes this batch's raw indexer keys into the layer's KpoolCache
     * (pooling each completed block: mean -> RMS norm -> MRoPE at the block's
     * first member position), scores the pools with the lightning indexer and
     * builds the [n_tokens, first_cell + n_tokens] 0/-inf keep mask returned
     * for run_flash_with_cache's mask param. Host-side compute; single stream.
     *
     * @param sel_out optional (decode only, n_tokens == 1 — throws otherwise):
     *        also fills the kept-cell indices (ascending) for
     *        run_flash_with_cache's gather params.
     */
    Tensor qsa_select(int32_t layer_idx, const float* cur_ptr,
                      int64_t n_tokens, int32_t min_pos,
                      std::vector<int32_t>* sel_out = nullptr);

    /**
     * @brief Execute an LFM2 shortconv (gated conv) block in place of attention.
     *
     * LFM2 hybrid models interleave standard-attention blocks with stateless
     * shortconv blocks. The shortconv block: RMSNorm(input) → in_proj [N,3D]
     * → split into (b,c,x) → b*x → 3-tap centered causal conv (l_cache taps)
     * → elementwise (c * conv) → out_proj → residual add. No cross-token state
     * (the conv is a fixed kernel over the current token stream), so it is a
     * pure per-batch function — ideal for the existing executor's scratch model.
     *
     * @param layer_idx Layer index (shortconv block)
     * @param input Input tensor [n_tokens, n_embd]
     * @param output Output tensor [n_tokens, n_embd]
     */
    void execute_shortconv(int32_t layer_idx, const Tensor& input, Tensor& output);

    /**
     * @brief Apply per-head RMSNorm to Q and/or K in attention layout, using the
     * model's learned `attn_q_norm` / `attn_k_norm` weights (each of length
     * head_dim). LFM2 applies this after QKV projection and before RoPE. Other
     * archs lack these weights, so this is a no-op unless they are present.
     */
    void apply_qk_norm(int32_t layer_idx, Tensor& q, Tensor& k, int64_t n_tokens);

    /**
     * @brief attn/FFN stage norm: RMSNorm via the backend kernel (all current
     *        RMS archs), or host LayerNorm when `spec` is LayerNorm (GPT-2).
     *        `gamma` is the learned scale (attn_norm / ffn_norm), `beta` the
     *        learned shift (attn_norm_b / ffn_norm_b) or nullptr.
     */
    void apply_stage_norm(const NormSpec& spec, const float* in, const float* gamma,
                          const float* beta, float* out, int64_t n_tokens, int64_t n_embd);

    /**
     * @brief FP32 data of an optional bias vector, or nullptr when absent.
     *        Fails loudly if present but quantized (no FP32 view).
     */
    const float* weight_bias_data(const std::string& name);

public:
    /**
     * @brief Apply RoPE to Q and K tensors. Public (rather than private) so
     * the rotation convention can be unit-tested in isolation — see
     * rope_numerical in tests/core/test_transformer_executor.cpp.
     * @param q Query tensor (modified in-place)
     * @param k Key tensor (modified in-place)
     * @param positions Token positions
     * @param layer The layer's spec (head dims + position-encoding rope)
     */
    void apply_rope(Tensor& q, Tensor& k, const std::vector<int32_t>& positions,
                    int64_t n_tokens, const LayerSpec& layer);

    /**
     * @brief Host LayerNorm over one row: (x - mean) / sqrt(var + eps) * gamma
     *        + beta, with `var` the population variance (ggml_norm convention).
     *        `beta` may be nullptr (arch without a norm bias). Public so the
     *        math is unit-testable in isolation (see tests/runtime/test_gpt2_executor).
     */
    static void layer_norm_row(const float* x, const float* gamma, const float* beta,
                               float* out, int64_t n, float eps);

    /**
     * @brief HF tanh-approx GELU: 0.5x(1 + tanh(sqrt(2/pi)·x·(1 + 0.044715x²))),
     *        the ggml_gelu_f32 reference (ggml-cpu/vec.h). GPT-2's plain FFN
     *        activation (NOT GEGLU/SwiGLU). Public so the math is unit-testable.
     */
    static float gelu(float x);

    /**
     * @brief Build the GPU execution plan for one transformer layer: a
     *        single op whose launch runs the full attention/FFN pipeline
     *        through backend dispatches. Public so the plan contract is
     *        unit-testable (see gpu_layer_plan_is_single_op in
     *        tests/runtime/test_memory_planner.cpp).
     */
    ExecutionPlan build_gpu_layer_plan(
        int32_t layer_idx,
        const Tensor& input,
        Tensor& output);

private:
    /**
     * @brief Compute attention scores and output.
     * @param q Query [n_tokens, n_embd]
     * @param k Key [n_tokens, n_embd]
     * @param v Value [n_tokens, n_embd]
     * @param n_tokens Number of tokens
     * @param n_heads Number of attention heads
     * @param n_kv_heads Number of KV heads
     * @param head_dim Dimension per head
     * @return Output [n_tokens, n_embd]
     */
    Tensor compute_attention(
        const Tensor& q,
        const Tensor& k,
        const Tensor& v,
        int64_t n_tokens,
        int64_t n_heads,
        int64_t n_kv_heads,
        int64_t head_dim);

    /**
     * @brief Reshape [n_tokens, n_embd] → [n_tokens, n_heads, head_dim].
     */
    void embd_to_attention(
        const float* in, float* out,
        int64_t n_tokens, int64_t n_heads, int64_t head_dim, int64_t stride);

    /**
     * @brief Reshape [n_tokens, n_heads, head_dim] → [n_tokens, stride].
     * @param stride Row width of the destination (n_embd for Q/O, n_kv_heads*head_dim for GQA K/V).
     */
    void attention_to_embd(
        const float* in, float* out,
        int64_t n_tokens, int64_t n_heads, int64_t head_dim, int64_t stride);

    // ── Helper Methods ─────────────────────────────────────────────────

    /**
     * @brief Total number of executor steps: layers × loop_factor (loop_factor
     *        >1 repeats the stack, sharing weights and per-block KV).
     */
    int32_t n_layers() const {
        return static_cast<int32_t>(graph_.layers.size()) * graph_.loop_factor;
    }

    /**
     * @brief The spec of the stack block backing executor step `layer_idx`
     *        (wraps around when loop_factor > 1).
     */
    const LayerSpec& layer_spec(int32_t layer_idx) const {
        const int32_t n = static_cast<int32_t>(graph_.layers.size());
        // MTP block (qwen4): index n is the nextn layer — the wraparound
        // (layer_idx % n) would silently alias it onto block 0.
        if (layer_idx == n && graph_.qwen4.mtp) return graph_.qwen4.mtp_spec;
        return graph_.layers[static_cast<size_t>(layer_idx % n)];
    }

    /**
     * @brief Get the scale factor for a layer's attention (1/sqrt(head_dim)).
     */
    float attention_scale(int32_t layer_idx) const {
        const LayerSpec& spec = layer_spec(layer_idx);
        // granitehybrid stores an explicit softmax scale (1/128, the
        // attention_multiplier) instead of 1/sqrt(head_dim); 0 = the default.
        if (spec.attn.scale != 0.0f) return spec.attn.scale;
        return 1.0f / std::sqrt(static_cast<float>(spec.attn.head_dim));
    }

    /**
     * @brief Weight name prefix ("blk.N.") for executor step `layer_idx`
     *        (wraps around when loop_factor > 1).
     */
    std::string layer_weight_prefix(int32_t layer_idx) const {
        const int32_t n = static_cast<int32_t>(graph_.layers.size());
        if (layer_idx == n && graph_.qwen4.mtp)
            return "blk." + std::to_string(n) + ".";
        return "blk." + std::to_string(layer_idx % n) + ".";
    }

    /**
     * @brief Allocate a scratch tensor for intermediate computations.
     */
    Tensor allocate_scratch(const Shape& shape, DType dtype = DType::FLOAT32);

    /**
     * @brief Get the device type for the backend.
     */
    DeviceType device_type() const;

    // ── Embedding & LM Head Operations ─────────────────────────────────

    /**
     * @brief Overwrite image placeholder token rows with vision-encoder output rows.
     *
     * For every VisionImagePatch in batch.image_patches, copy `rows[i * n_embd : (i+1) * n_embd]`
     * into the embedding row at slot `placeholder_indices[i]`. The placeholder tokens' own
     * embedding rows (from lookup_token_embeddings) are discarded.
     *
     * @param embeddings Embedding tensor [n_tokens, n_embd] (modified in-place)
     * @param batch The batch carrying the image_patches payload
     */
    void interleave_image_embeddings(Tensor& embeddings, const llama_batch& batch);

    /**
     * @brief Look up token embeddings from the embedding table.
     *
     * Performs GEMV with the token embedding weight matrix to retrieve
     * embeddings for the given token IDs.
     *
     * @param tokens Vector of token IDs
     * @param output Output tensor [n_tokens, n_embd] containing embeddings
     */
    void lookup_token_embeddings(
        const std::vector<uint32_t>& tokens,
        Tensor& output);

    /**
     * @brief Add positional embeddings to token embeddings.
     *
     * Computes sinusoidal positional embeddings and adds them to the
     * token embeddings. Supports YaRN scaling if configured.
     *
     * @param embeddings Token embeddings tensor [n_tokens, n_embd] (modified in-place)
     * @param positions Token positions [n_tokens]
     */
    void add_positional_embeddings(
        Tensor& embeddings,
        const std::vector<int32_t>& positions);

    /**
     * @brief BERT embedding post-stage (M7): segment-embedding row 0 add +
     *        embedding LayerNorm (token_embd_norm), after the token/position
     *        adds. Graph-gated; no-op for decoder archs.
     *
     * @param embeddings Token embeddings tensor [n_tokens, n_embd] (modified in-place)
     */
    void apply_embedding_post_stage(Tensor& embeddings);

    /**
     * @brief Apply final RMSNorm before LM head projection.
     *
     * Normalizes the hidden states using RMSNorm with the configured epsilon.
     *
     * @param hidden_states Hidden states tensor [n_tokens, n_embd] (read-only)
     * @return Normalized tensor [n_tokens, n_embd]. Out-of-place on purpose —
     *         see the implementation note on the rms_norm kernel's `constant`
     *         address-space binding.
     */
    Tensor apply_final_rms_norm(const Tensor& hidden_states);

    /**
     * @brief Project normalized states through LM head to produce logits.
     *
     * Performs GEMV with the output/LM head weight matrix to compute
     * logits over the vocabulary.
     *
     * @param normalized_states Normalized hidden states [n_tokens, n_embd]
     * @return Logits tensor [n_tokens, n_vocab]
     */
    Tensor project_lm_head(const Tensor& normalized_states);
};

} // namespace tekom
