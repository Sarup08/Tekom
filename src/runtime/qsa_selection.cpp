#include "tekom/runtime/qsa_selection.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace tekom {

void qsa_lightning_scores(const float* q, const float* pooled,
                          int64_t n_tokens, int64_t n_idx_h, int64_t idx_dim,
                          int64_t n_pool, float* scores) {
    // The reference's op order (ggml_lightning_indexer): per head, rectify
    // then multiply the pre-scaled weight, then accumulate — `score +=
    // MAX(qk, 0) * w` with w = 1/sqrt(idx_dim) for every qwen4 head.
    const float w = 1.0f / std::sqrt(static_cast<float>(idx_dim));
    for (int64_t p = 0; p < n_pool; ++p) {
        const float* pk = pooled + p * static_cast<size_t>(idx_dim);
        for (int64_t t = 0; t < n_tokens; ++t) {
            const float* qt = q + static_cast<size_t>(t) * static_cast<size_t>(n_idx_h) *
                                       static_cast<size_t>(idx_dim);
            float s = 0.0f;
            for (int64_t h = 0; h < n_idx_h; ++h) {
                const float* qh = qt + static_cast<size_t>(h) * static_cast<size_t>(idx_dim);
                float dot = 0.0f;
                for (int64_t d = 0; d < idx_dim; ++d) dot += qh[d] * pk[d];
                s += (dot > 0.0f ? dot : 0.0f) * w;
            }
            scores[static_cast<size_t>(p) * static_cast<size_t>(n_tokens) +
                   static_cast<size_t>(t)] = s;
        }
    }
}

namespace {

// The kept-cell set for one query token: the cells of the top
// min(visible, top_k/kpool) visible pools (ties to the lower pool index)
// plus the incomplete tail. ONE copy of the selection math — the mask
// builder writes it as 0/-inf, the gather builder returns it as indices
// (drift between the two is exactly the inkling-lesson bug class).
// `order` is reusable [0, n_pool) scratch; `scores` is [n_pool, n_tokens]
// and is never dereferenced when n_pool == 0.
std::vector<int32_t> qsa_kept_cells(int64_t cell, int64_t n_kv, int64_t kpool,
                                    int64_t top_k, int64_t n_pool,
                                    const float* scores, int64_t n_tokens, int64_t t,
                                    std::vector<int64_t>& order) {
    std::vector<int32_t> kept;
    int64_t visible = (cell + 1) / kpool;          // complete blocks so far
    if (visible > n_pool) visible = n_pool;        // never beyond stored keys
    const int64_t n_top = std::min(visible, top_k / kpool);

    // Rank the visible pools by (-score, index): ties to the lower pool.
    std::sort(order.begin(), order.begin() + static_cast<long>(visible),
              [t, n_tokens, scores](int64_t a, int64_t b) {
                  const float sa = scores[static_cast<size_t>(a) * static_cast<size_t>(n_tokens) +
                                          static_cast<size_t>(t)];
                  const float sb = scores[static_cast<size_t>(b) * static_cast<size_t>(n_tokens) +
                                          static_cast<size_t>(t)];
                  if (sa != sb) return sa > sb;
                  return a < b;
              });
    for (int64_t i = 0; i < n_top; ++i) {
        const int64_t p = order[static_cast<size_t>(i)];
        for (int64_t k = 0; k < kpool; ++k) {
            const int64_t c2 = p * kpool + k;
            if (c2 < n_kv) kept.push_back(static_cast<int32_t>(c2));
        }
    }
    // The incomplete tail: the block's cells up to this token (the
    // reference's tail_idxs; cells past `cell` are simply absent).
    for (int64_t c2 = visible * kpool; c2 <= cell && c2 < n_kv; ++c2)
        kept.push_back(static_cast<int32_t>(c2));
    return kept;
}

}  // namespace

void qsa_build_mask(int64_t first_cell, int64_t n_tokens, int64_t n_kv,
                    int64_t kpool, int64_t top_k, int64_t n_pool,
                    const float* scores, float* mask) {
    const float NEG = -std::numeric_limits<float>::infinity();
    // ponytail: a full per-token sort of the visible pools — fine at
    // synthetic/smoke scale and for decode (one token); at 1M-context
    // prefill this is O(T·P log P) on the host, the reference's fused
    // top-k op is not. Revisit if a long-context smoke ever runs QSA
    // prefill (the gather path is decode-only; prefill still builds the
    // mask).
    std::vector<int64_t> order(static_cast<size_t>(n_pool));
    for (int64_t p = 0; p < n_pool; ++p) order[static_cast<size_t>(p)] = p;

    for (int64_t t = 0; t < n_tokens; ++t) {
        float* row = mask + static_cast<size_t>(t) * static_cast<size_t>(n_kv);
        for (int64_t c = 0; c < n_kv; ++c) row[static_cast<size_t>(c)] = NEG;
        for (int32_t c : qsa_kept_cells(first_cell + t, n_kv, kpool, top_k, n_pool,
                                        scores, n_tokens, t, order))
            row[static_cast<size_t>(c)] = 0.0f;
    }
}

void qsa_build_sel(int64_t first_cell, int64_t n_kv, int64_t kpool, int64_t top_k,
                   int64_t n_pool, const float* scores, std::vector<int32_t>* sel) {
    // Single-query (decode) selection — the same kept set as the mask, as
    // ascending cell indices (ascending = the dense visit order, so the
    // gathered summation order stays closest to masked-dense).
    std::vector<int64_t> order(static_cast<size_t>(n_pool));
    for (int64_t p = 0; p < n_pool; ++p) order[static_cast<size_t>(p)] = p;
    *sel = qsa_kept_cells(first_cell, n_kv, kpool, top_k, n_pool, scores,
                          1, 0, order);  // n_tokens = 1, t = 0
    std::sort(sel->begin(), sel->end());
}

} // namespace tekom