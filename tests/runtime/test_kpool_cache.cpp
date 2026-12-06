// Coverage:
//   KpoolCache (ADR 0009) — the QSA indexer's per-layer pool state:
//   block membership (pool p = cells [p*kpool, (p+1)*kpool)), completion
//   detection, the completed-block mean vs a brute-force host computation,
//   the pooled-key store/gather roundtrip, and reset-on-new-sequence.
//
// Run: ctest --output-on-failure -R kpool_cache
#include "tekom/test/test_common.h"
#include "tekom/runtime/kpool_cache.h"

#include <cmath>
#include <vector>

using namespace tekom;
using namespace tekom::test;

static const int32_t kKpool = 4;
static const int32_t kIdxDim = 8;

// Deterministic key stream: key(cell, d) = cell + 0.125*d.
static float key_val(int cell, int d) {
    return static_cast<float>(cell) + 0.125f * static_cast<float>(d);
}

// Brute-force mean of pool p's raw keys (cells [p*kpool, (p+1)*kpool)).
static void brute_mean(int pool, std::vector<float>& dst) {
    dst.assign(static_cast<size_t>(kIdxDim), 0.0f);
    for (int k = 0; k < kKpool; ++k) {
        const int cell = pool * kKpool + k;
        for (int d = 0; d < kIdxDim; ++d)
            dst[static_cast<size_t>(d)] += key_val(cell, d);
    }
    for (int d = 0; d < kIdxDim; ++d)
        dst[static_cast<size_t>(d)] /= static_cast<float>(kKpool);
}

// Completion indices, mean math, and the store/gather roundtrip over a
// growing sequence (101 cells = 25 complete pools + 1 staged cell).
TEST(kpool_growing_sequence) {
    KpoolCache cache(kKpool, kIdxDim);
    std::vector<float> key(static_cast<size_t>(kIdxDim));
    std::vector<float> mean(static_cast<size_t>(kIdxDim));
    std::vector<float> want(static_cast<size_t>(kIdxDim));

    const int n_cells = 101;
    int completions = 0;
    for (int c = 0; c < n_cells; ++c) {
        for (int d = 0; d < kIdxDim; ++d) key[static_cast<size_t>(d)] = key_val(c, d);
        int32_t head_pos = -1;
        const int64_t done = cache.push_raw_key(key.data(), c, mean.data(), &head_pos);
        const bool completes = (c % kKpool) == static_cast<int>(kKpool) - 1;
        REQUIRE(completes == (done >= 0));
        if (!completes) continue;
        // Pool indices come out in order, 0, 1, 2, ...; the head position is
        // the block's first cell (positions here == cell indices).
        REQUIRE(done == completions);
        REQUIRE(head_pos == static_cast<int32_t>(done * kKpool));
        ++completions;
        brute_mean(static_cast<int>(done), want);
        for (int d = 0; d < kIdxDim; ++d) {
            const float err = std::fabs(mean[static_cast<size_t>(d)] - want[static_cast<size_t>(d)]);
            REQUIRE(err < 1e-6f);
        }
        cache.set_pooled(done, mean.data());
    }

    REQUIRE(cache.n_cells() == n_cells);
    REQUIRE(cache.n_pooled() == n_cells / kKpool);  // 25 — the partial block is not pooled
    for (int p = 0; p < n_cells / kKpool; ++p) {
        const float* row = cache.pooled_key(p);
        REQUIRE(row != nullptr);
        brute_mean(p, want);
        for (int d = 0; d < kIdxDim; ++d) {
            const float err = std::fabs(row[d] - want[static_cast<size_t>(d)]);
            REQUIRE(err < 1e-6f);
        }
    }
    REQUIRE(cache.pooled_key(n_cells / kKpool) == nullptr);  // out of range
    REQUIRE(cache.pooled_key(-1) == nullptr);
}

// Reset drops every cell, staged raw key and pooled key — and the cache is
// usable again immediately (new-sequence rule, like the SSM/HC states).
TEST(kpool_reset) {
    KpoolCache cache(kKpool, kIdxDim);
    std::vector<float> key(static_cast<size_t>(kIdxDim), 1.0f);
    std::vector<float> mean(static_cast<size_t>(kIdxDim), 0.0f);
    for (int c = 0; c < 9; ++c) {
        int32_t head_pos = -1;
        const int64_t done = cache.push_raw_key(key.data(), c, mean.data(), &head_pos);
        if (done >= 0) cache.set_pooled(done, mean.data());
    }
    REQUIRE(cache.n_pooled() == 2);
    REQUIRE(cache.pooled_key(0) != nullptr);
    for (int d = 0; d < kIdxDim; ++d) REQUIRE(cache.pooled_key(0)[d] == 1.0f);

    cache.reset();
    REQUIRE(cache.n_cells() == 0);
    REQUIRE(cache.n_pooled() == 0);
    REQUIRE(cache.pooled_key(0) == nullptr);

    // Fresh sequence: the first block completes again at index 0.
    for (int c = 0; c < kKpool; ++c) {
        int32_t head_pos = -1;
        const int64_t done = cache.push_raw_key(key.data(), 100 + c, mean.data(), &head_pos);
        REQUIRE(done == (c == kKpool - 1 ? 0 : -1));
        if (c == kKpool - 1) REQUIRE(head_pos == 100);  // positions reset with the sequence
    }
    for (int d = 0; d < kIdxDim; ++d) REQUIRE(mean[static_cast<size_t>(d)] == 1.0f);
}

// Speculative rollback (ADR 0012): truncate() drops cells ≥ target and
// rebuilds the in-progress staging from the per-cell mirror — the cache then
// continues EXACTLY as if the dropped cells were never pushed: the next
// block completes with the right head position and mean. Positions here are
// deliberately NOT the cell indices (cell c ↔ position 10·c), which is what
// the mirrored cell_pos_ exists for.
TEST(kpool_truncate_repools_from_mirror) {
    KpoolCache cache(kKpool, kIdxDim);
    std::vector<float> key(static_cast<size_t>(kIdxDim));
    std::vector<float> mean(static_cast<size_t>(kIdxDim));
    std::vector<float> want(static_cast<size_t>(kIdxDim));

    // Push 10 cells: pools 0-1 complete, cells 8-9 staged.
    for (int c = 0; c < 10; ++c) {
        for (int d = 0; d < kIdxDim; ++d) key[static_cast<size_t>(d)] = key_val(c, d);
        int32_t head_pos = -1;
        const int64_t done = cache.push_raw_key(key.data(), c * 10, mean.data(), &head_pos);
        if (done >= 0) cache.set_pooled(done, mean.data());
    }
    REQUIRE(cache.n_cells() == 10);
    REQUIRE(cache.n_pooled() == 2);

    // Truncate to 6 cells: pool 1 dropped (unreachable — readers stop at
    // n_pooled_), cells 4-5 (positions 40, 50) back in staging.
    cache.truncate(6);
    REQUIRE(cache.n_cells() == 6);
    REQUIRE(cache.n_pooled() == 1);

    // Cells 6-7 complete pool 1 again: head = the block's first member's
    // position (cell 4 → 40), mean = cells 4..7.
    for (int c = 6; c < 8; ++c) {
        for (int d = 0; d < kIdxDim; ++d) key[static_cast<size_t>(d)] = key_val(c, d);
        int32_t head_pos = -1;
        const int64_t done = cache.push_raw_key(key.data(), c * 10, mean.data(), &head_pos);
        REQUIRE(done == (c == 7 ? 1 : -1));
        if (c == 7) {
            REQUIRE(head_pos == 40);
            brute_mean(1, want);
            for (int d = 0; d < kIdxDim; ++d) {
                const float err = std::fabs(mean[static_cast<size_t>(d)] - want[static_cast<size_t>(d)]);
                REQUIRE(err < 1e-6f);
            }
        }
    }
    REQUIRE(cache.n_cells() == 8);
    REQUIRE(cache.n_pooled() == 2);
}

// Truncate-to-zero re-arms the first block; extending the pool throws (the
// driver only ever truncates to a committed prefix).
TEST(kpool_truncate_bounds) {
    KpoolCache cache(kKpool, kIdxDim);
    std::vector<float> key(static_cast<size_t>(kIdxDim), 2.0f);
    std::vector<float> mean(static_cast<size_t>(kIdxDim), 0.0f);
    for (int c = 0; c < 5; ++c) {
        int32_t head_pos = -1;
        const int64_t done = cache.push_raw_key(key.data(), c, mean.data(), &head_pos);
        if (done >= 0) cache.set_pooled(done, mean.data());
    }
    REQUIRE(cache.n_pooled() == 1);

    cache.truncate(0);
    REQUIRE(cache.n_cells() == 0);
    REQUIRE(cache.n_pooled() == 0);

    // The first block completes again at pool 0 after the reset.
    for (int c = 0; c < kKpool; ++c) {
        int32_t head_pos = -1;
        const int64_t done = cache.push_raw_key(key.data(), 100 + c, mean.data(), &head_pos);
        REQUIRE(done == (c == kKpool - 1 ? 0 : -1));
    }

    bool threw = false;
    try {
        cache.truncate(1000);  // beyond n_cells
    } catch (const std::runtime_error&) {
        threw = true;
    }
    REQUIRE(threw);
}

TEST_MAIN();