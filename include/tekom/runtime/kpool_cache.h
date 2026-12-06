#pragma once

#include <cstdint>
#include <vector>

namespace tekom {

/**
 * @brief QSA indexer k-pool state for ONE layer, single stream (ADR 0009).
 *
 * Pool p covers the cells [p*kpool, (p+1)*kpool) in sequence order. Raw
 * indexer keys accumulate in a kpool-row staging buffer; when a block
 * completes, push_raw_key hands the caller the block's mean raw key, which
 * the executor norms (index_k_norm) + MRoPE-rotates (first member position)
 * and stores via set_pooled. Raw keys are NEVER persisted: each is read
 * exactly once, at block completion. The upstream reference keeps them per
 * cell only to re-pool after sequence edits (mem_idx_stale) — tekom has no
 * sequence edits in these caches (reset on a new sequence clears everything),
 * so the per-cell mirror is dead weight (~8x the storage at 1M ctx).
 *
 * Persistent state = pooled keys only: [n_pools, idx_dim] FP32, grown on
 * demand. Single-stream shared-state ceiling, like the SSM/HC states: reset
 * on a new sequence (min_pos == 0), one sequence at a time.
 */
class KpoolCache {
public:
    KpoolCache(int32_t kpool, int32_t idx_dim);

    // New sequence: drop every cell, staged raw key and pooled key.
    void reset();

    /**
     * @brief Push one token's raw indexer key (cells must arrive in sequence
     *        order, one push per cell).
     * @param key idx_dim floats.
     * @param cell_pos the key's sequence position — remembered for the staged
     *        row so a block completing across a ubatch boundary can still be
     *        rotated to its FIRST member's position.
     * @param completed_mean required (idx_dim floats): when this push
     *        completes a block, the caller receives the mean of the block's
     *        raw keys (fp32 sum, scaled by 1/kpool — the reference's pooling
     *        math before norm/rope).
     * @param completed_head_pos required: on completion, the first member's
     *        position; untouched otherwise.
     * @return the completed block's index (>= 0, feed to set_pooled after
     *         norm+rope), or -1 when the block is still incomplete.
     */
    int64_t push_raw_key(const float* key, int32_t cell_pos,
                         float* completed_mean, int32_t* completed_head_pos);

    // Store a pooled key (the normed+roped block mean) for block `pool`.
    void set_pooled(int64_t pool, const float* key);

    // Pooled key row for block `pool`, or nullptr when not stored.
    const float* pooled_key(int64_t pool) const;

    int64_t n_pooled() const { return n_pooled_; }   // completed blocks
    int64_t n_cells() const { return n_cells_; }     // cells pushed
    int32_t kpool() const { return kpool_; }
    int32_t idx_dim() const { return idx_dim_; }

    /**
     * @brief Speculative-decode rollback (ADR 0012): drop every cell ≥
     *        `target_cells`.
     *
     * A draft/verify pass pushes cells for positions that may be rejected;
     * the cell↔position mapping (cell c means position c) must hold after
     * the round. Truncate to the committed cell count and rebuild the
     * in-progress block's staging from the per-cell raw-key mirror (raw keys
     * are otherwise read exactly once, at block completion — the mirror is
     * what makes truncation exact; upstream keeps the same mirror to re-pool
     * after sequence edits). Pooled rows beyond the new n_pooled_ are
     * unreachable (readers iterate pp < n_pooled_).
     * @throws std::runtime_error if target_cells > n_cells() (never extend).
     */
    void truncate(int64_t target_cells);

private:
    int32_t kpool_;
    int32_t idx_dim_;
    std::vector<float> staging_;   // [kpool * idx_dim] the in-progress block
    std::vector<int32_t> staging_pos_;  // [kpool] each staged row's position
    int64_t n_staged_ = 0;         // rows of staging_ filled
    std::vector<float> pooled_;    // [n_pooled * idx_dim]
    int64_t n_pooled_ = 0;
    int64_t n_cells_ = 0;
    // Per-cell raw-key mirror (truncate()'s re-pool source — ADR 0012).
    // [n_cells * idx_dim] keys + [n_cells] positions; grows on push.
    std::vector<float> cell_keys_;
    std::vector<int32_t> cell_pos_;
};

} // namespace tekom