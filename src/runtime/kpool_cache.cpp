#include "tekom/runtime/kpool_cache.h"

#include <algorithm>
#include <cstring>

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

const float* KpoolCache::pooled_key(int64_t pool) const {
    // Guard the STORAGE, not n_pooled_: a completed block whose key was never
    // set_pooled'd must not hand out an out-of-bounds row.
    if (pool < 0 ||
        static_cast<size_t>(pool + 1) * static_cast<size_t>(idx_dim_) > pooled_.size())
        return nullptr;
    return &pooled_[static_cast<size_t>(pool) * static_cast<size_t>(idx_dim_)];
}

} // namespace tekom