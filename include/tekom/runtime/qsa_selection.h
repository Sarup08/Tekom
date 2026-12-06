#pragma once

#include <cstdint>
#include <vector>

namespace tekom {

/**
 * @brief QSA (qwen4 sparse attention) selection — the host-side equivalents of
 *        the reference's ggml_lightning_indexer + build_qsa_sel selection
 *        (semantics confirmed in .plan.md step 0, ADR 0008/0009 context).
 *
 * Kept free of executor state so the selection is unit-testable against a
 * brute-force host reference (the inkling lesson: the synthetic reference
 * must be independent of the implementation).
 */

/**
 * @brief Lightning-indexer scores.
 *
 * score[p*n_tokens + t] = (1/sqrt(idx_dim)) * Σ_h relu(dot(q[t,h,:], pooled[p,:]))
 *
 * The reference sums the RECTIFIED per-head scores unweighted, scaled by
 * 1/sqrt(idx_dim) (the lightning indexer with every head weight set to that
 * scale — qwen4exp.cpp build_qsa_sel).
 *
 * @param q      [n_tokens, n_idx_h, idx_dim] row-major (normed + rotated).
 * @param pooled [n_pool, idx_dim] row-major (normed + rotated pooled keys).
 * @param scores [n_pool, n_tokens] row-major, caller-sized.
 */
void qsa_lightning_scores(const float* q, const float* pooled,
                          int64_t n_tokens, int64_t n_idx_h, int64_t idx_dim,
                          int64_t n_pool, float* scores);

/**
 * @brief Selection mask: 0 keep / -INFINITY drop, the dispatch_flash_attention
 *        additive-mask layout [n_tokens, n_kv] row-major (mask[t*n_kv + cell]).
 *
 * Per token t (cell c = first_cell + t):
 *  - visible pools: the (c+1)/kpool complete blocks, capped at n_pool;
 *  - candidates: the top min(visible, top_k/kpool) pools by score, ties to
 *    the lower pool index;
 *  - kept cells: every cell of the picked pools + the incomplete tail
 *    [visible*kpool, c] (the reference's tail_idxs — kpool-1 slots, missing
 *    ones simply absent);
 *  - everything else in [0, n_kv): -INFINITY.
 *
 * All retained cells are ≤ c, so the mask is causal by construction and the
 * caller may still pass is_causal=true (the intersection is the mask).
 *
 * @param first_cell cell index of token 0 (cells pushed before this ubatch).
 * @param n_kv       total staged kv cells for the attention (≥ first_cell + n_tokens).
 * @param n_pool     pooled keys available (KpoolCache::n_pooled after the pushes).
 * @param scores     [n_pool, n_tokens] from qsa_lightning_scores.
 * @param mask       [n_tokens, n_kv] caller-sized.
 */
void qsa_build_mask(int64_t first_cell, int64_t n_tokens, int64_t n_kv,
                    int64_t kpool, int64_t top_k, int64_t n_pool,
                    const float* scores, float* mask);

/**
 * @brief Kept-cell indices for the single-query (decode) case — the gather
 *        path's input.
 *
 * The same selection math as qsa_build_mask (shared helper): the cells of
 * the top min(visible, top_k/kpool) pools plus the incomplete tail, returned
 * as ascending cell indices in [0, n_kv) (ascending = the dense visit order,
 * keeping the gathered accumulation order as close to masked-dense as
 * possible). Single query only — prefill keeps the mask (per-query ragged
 * selection is the recorded ceiling). The caller must guarantee the staged
 * rows align with cells cell-for-cell; run_flash_with_cache re-checks that
 * and falls back to the mask path when they do not.
 *
 * @param first_cell cell index of the query token (cells pushed before it).
 * @param n_kv       total staged kv cells (≥ first_cell + 1).
 * @param kpool, top_k, n_pool, scores
 *                   same contract as qsa_build_mask (scores is [n_pool, 1];
 *                   nullptr when n_pool == 0).
 * @param sel        out: the kept cells, ascending, no duplicates.
 */
void qsa_build_sel(int64_t first_cell, int64_t n_kv, int64_t kpool, int64_t top_k,
                   int64_t n_pool, const float* scores, std::vector<int32_t>* sel);

} // namespace tekom