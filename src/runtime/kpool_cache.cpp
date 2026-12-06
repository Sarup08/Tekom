#include "tekom/runtime/kpool_cache.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace tekom {

KpoolCache::KpoolCache(int32_t kpool, int32_t idx_dim)
    : kpool_(kpool), idx_dim_(idx_dim),
      staging_(static_cast<size_t>(kpool) * static_cast<size_t>(idx_dim), 0.0f),
      staging_pos_(static_cast<size_t>(kpool), 0) {}

void KpoolCache::reset() {
    std::fill(staging_.begin(), staging_.end(), 0.0f);
    n_staged_ = 0;
    n_pooled_ = 0;
    n_cells_ = 0;
    pooled_.clear();  // keeps the capacity — the next sequence reuses it
}

int64_t KpoolCache::push_raw_key(const float* key, int32_t cell_pos,
                                 float* completed_mean, int32_t* completed_head_pos) {
    std::memcpy(&staging_[static_cast<size_t>(n_staged_) * static_cast<size_t>(idx_dim_)],
                key, static_cast<size_t>(idx_dim_) * sizeof(float));
    staging_pos_[static_cast<size_t>(n_staged_)] = cell_pos;
    // Per-cell mirror (truncate()'s re-pool source — ADR 0012).
    const size_t cell = static_cast<size_t>(n_cells_);
    if (cell_keys_.size() < (cell + 1) * static_cast<size_t>(idx_dim_))
        cell_keys_.resize(std::max((cell + 1) * static_cast<size_t>(idx_dim_),
                                   cell_keys_.size() * 2), 0.0f);
    if (cell_pos_.size() <= cell)
        cell_pos_.resize(std::max(cell + 1, cell_pos_.size() * 2), 0);
    std::memcpy(&cell_keys_[cell * static_cast<size_t>(idx_dim_)], key,
                static_cast<size_t>(idx_dim_) * sizeof(float));
    cell_pos_[cell] = cell_pos;
    ++n_staged_;
    ++n_cells_;
    if (n_staged_ < kpool_) return -1;

    *completed_head_pos = staging_pos_[0];  // the block's first member

    // The block completed: mean of its raw keys — fp32 sum scaled by
    // 1/kpool, the reference's pooling math (before norm + rope, which the
    // executor applies and stores via set_pooled).
    const float inv = 1.0f / static_cast<float>(kpool_);
    for (int32_t d = 0; d < idx_dim_; ++d) {
        float sum = 0.0f;
        for (int32_t k = 0; k < kpool_; ++k)
            sum += staging_[static_cast<size_t>(k) * static_cast<size_t>(idx_dim_) +
                            static_cast<size_t>(d)];
        completed_mean[d] = sum * inv;
    }
    n_staged_ = 0;
    return n_pooled_++;
}

void KpoolCache::set_pooled(int64_t pool, const float* key) {
    const size_t needed = static_cast<size_t>(pool + 1) * static_cast<size_t>(idx_dim_);
    if (pooled_.size() < needed) pooled_.resize(needed, 0.0f);
    std::memcpy(&pooled_[static_cast<size_t>(pool) * static_cast<size_t>(idx_dim_)],
                key, static_cast<size_t>(idx_dim_) * sizeof(float));
}

void KpoolCache::truncate(int64_t target_cells) {
    if (target_cells > n_cells_)
        throw std::runtime_error("KpoolCache::truncate: cannot extend the pool (" +
            std::to_string(target_cells) + " > " + std::to_string(n_cells_) + " cells)");
    if (target_cells < 0) target_cells = 0;
    n_cells_ = target_cells;
    n_pooled_ = target_cells / kpool_;
    // Rebuild the in-progress block's staging from the mirror: the staged rows
    // are the cells [n_pooled_*kpool, n_cells_), in order.
    const int64_t block_start = n_pooled_ * kpool_;
    n_staged_ = target_cells - block_start;
    for (int64_t k = 0; k < n_staged_; ++k) {
        const int64_t cell = block_start + k;
        std::memcpy(&staging_[static_cast<size_t>(k) * static_cast<size_t>(idx_dim_)],
                    &cell_keys_[static_cast<size_t>(cell) * static_cast<size_t>(idx_dim_)],
                    static_cast<size_t>(idx_dim_) * sizeof(float));
        staging_pos_[static_cast<size_t>(k)] = cell_pos_[static_cast<size_t>(cell)];
    }
}

const float* KpoolCache::pooled_key(int64_t pool) const {
    // Guard the STORAGE, not n_pooled_: a completed block whose key was never
    // set_pooled'd must not hand out an out-of-bounds row.
    if (pool < 0 ||
        static_cast<size_t>(pool + 1) * static_cast<size_t>(idx_dim_) > pooled_.size())
        return nullptr;
    return &pooled_[static_cast<size_t>(pool) * static_cast<size_t>(idx_dim_)];
}

} // namespace tekom