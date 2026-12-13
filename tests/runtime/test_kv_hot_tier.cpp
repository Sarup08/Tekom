// Coverage:
//   Phase-2 hot-tier residency (TEKOM_KV_HOT_BUDGET; ADR 0020 Phase 2).
//   view.mark_fetched() stamps the blocks a decode pass fetched and drives
//   ADVISORY madvise on the file-backed pools: MADV_WILLNEED when a block
//   becomes hot again, a demote hint (MADV_COLD on Linux; MADV_DONTNEED on
//   macOS — spike-verified data-safe) on the least-recently-fetched hot
//   blocks when the hot set exceeds the budget (blocks fetched in the
//   current call are never demoted). KV content and outputs never change —
//   that is the invariant pinned here:
//     * state machine: first fetch marks hot; re-fetch is idempotent;
//       exceeding the budget demotes the oldest non-current blocks down to
//       budget/per-block, the current fetch set stays hot;
//     * advisory-only: store -> mark -> load round-trips bit-identically
//       with the budget on (madvise never touches pool data);
//     * default-off: without the knob, mark_fetched is a complete no-op.
//   The QSA-gather executor hook is glue (one gated call — dense decode
//   fetches everything, so there is nothing selective to manage); the perf
//   gate (insulation vs co-tenant page-cache churn) lives in the
//   .tmp/kv_tier_ab harness, not here.
// Run: ctest --output-on-failure -R runtime_test_kv_hot_tier
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "tekom/core/types.h"
#include "tekom/model/llama_context.h"
#include "tekom/test/test_common.h"

using namespace tekom;

// Geometry: f32, 1 kv head, head_dim 16 -> 64 B/token/layer; block_size 16
// -> 1024 B/block. Budget 3072 B = 3 hot blocks. max_tokens 256 -> 16
// blocks per slot, plenty. (Constructed in place — the view is not movable:
// its kv_pool_storage members delete copy.)

// Allocate n blocks for slot 0 and map tokens [i*16, i*16+16) -> block i.
static std::vector<int32_t> setup_slot(llama_kv_cache_view& view, int n) {
    std::vector<int32_t> blocks;
    for (int i = 0; i < n; ++i) {
        const int32_t b = view.alloc_block();
        if (b < 0) throw std::runtime_error("alloc_block exhausted");
        blocks.push_back(b);
    }
    for (int i = 0; i < n; ++i) {
        for (int t = 0; t < 16; ++t) {
            view.set_block_table_entry(0, i * 16 + t, blocks[static_cast<size_t>(i)]);
            view.set_block_offset(0, i * 16 + t, t);
        }
    }
    return blocks;
}

static std::vector<int32_t> positions_of(int block) {
    std::vector<int32_t> p(16);
    for (int t = 0; t < 16; ++t) p[static_cast<size_t>(t)] = block * 16 + t;
    return p;
}

TEST(hot_tier_state_machine) {
    setenv("TEKOM_KV_HOT_BUDGET", "3072", 1);  // 3 blocks of 1024 B
    llama_kv_cache_view view(1, 1, 16, 256, 16);
    // The hot tier is file-backed-only (RAM mode has no page cache to
    // steer); under TEKOM_KV_STORAGE=ram there is nothing to exercise.
    if (!view.pool_file_backed()) {
        std::cout << "  SKIP: RAM-mode lane (hot tier is file-backed only)\n";
        return;
    }
    const std::vector<int32_t> blocks = setup_slot(view, 6);

    // First fetch: blocks[0] and blocks[1] are hot (2048 B <= budget).
    std::vector<int32_t> p01;
    for (int i = 0; i < 32; ++i) p01.push_back(i);
    view.mark_fetched(0, p01.data(), static_cast<int64_t>(p01.size()));
    CHECK(view.block_hot(blocks[0]));
    CHECK(view.block_hot(blocks[1]));
    CHECK(!view.block_hot(blocks[2]));

    // Re-fetch is idempotent (still hot, no double-count).
    view.mark_fetched(0, p01.data(), static_cast<int64_t>(p01.size()));
    CHECK(view.block_hot(blocks[0]));
    CHECK(view.block_hot(blocks[1]));

    // Grow the fetch set past the budget one block per call. Enforcement
    // demotes the OLDEST non-current hot block each time: after fetching
    // blocks[2..5], the hot set is the three newest.
    for (int i = 2; i <= 5; ++i) {
        const std::vector<int32_t> p = positions_of(i);
        view.mark_fetched(0, p.data(), static_cast<int64_t>(p.size()));
    }
    CHECK(view.block_hot(blocks[3]));
    CHECK(view.block_hot(blocks[4]));
    CHECK(view.block_hot(blocks[5]));
    CHECK(!view.block_hot(blocks[0]));
    CHECK(!view.block_hot(blocks[1]));
    CHECK(!view.block_hot(blocks[2]));

    // Re-fetching a demoted block re-heats it; the current fetch set is
    // protected, so it stays hot even though the hot set is over budget.
    const std::vector<int32_t> p0 = positions_of(0);
    view.mark_fetched(0, p0.data(), static_cast<int64_t>(p0.size()));
    CHECK(view.block_hot(blocks[0]));

    // Out-of-range inputs are skipped, never fatal.
    const int32_t bad[2] = {-1, 99999};
    view.mark_fetched(0, bad, 2);          // positions out of range
    view.mark_fetched(7, p0.data(), 16);   // slot out of range
    CHECK(view.block_hot(blocks[0]));     // unchanged
}

TEST(hot_tier_advisory_only) {
    setenv("TEKOM_KV_HOT_BUDGET", "3072", 1);
    llama_kv_cache_view view(1, 1, 16, 256, 16);
    const std::vector<int32_t> blocks = setup_slot(view, 6);

    // Store known rows, then mark EVERY block (enforcement demotes most of
    // them), then load back: bits must be untouched (f32 store/load is a
    // raw copy, so equality is exact).
    const int n = 6 * 16;
    std::vector<float> src(static_cast<size_t>(n) * 16), dst(static_cast<size_t>(n) * 16);
    size_t s = 4242;
    for (auto& v : src) {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        v = static_cast<float>((s >> 40) & 0xFFFFFF) / 8388608.0f - 1.0f;
    }
    for (int i = 0; i < 6; ++i) {
        const std::vector<int32_t> p = positions_of(i);
        for (int t = 0; t < 16; ++t) {
            view.store_key(0, i * 16 + t, 0, src.data() + static_cast<size_t>(i * 16 + t) * 16);
            view.store_value(0, i * 16 + t, 0, src.data() + static_cast<size_t>(i * 16 + t) * 16);
        }
        view.mark_fetched(0, p.data(), static_cast<int64_t>(p.size()));
    }
    bool identical = true;
    for (int i = 0; i < n; ++i) {
        view.load_key(0, i, 0, dst.data() + static_cast<size_t>(i) * 16);
        if (std::memcmp(dst.data() + static_cast<size_t>(i) * 16,
                        src.data() + static_cast<size_t>(i) * 16, 64) != 0) {
            identical = false;
        }
    }
    CHECK(identical);
}

TEST(hot_tier_default_off) {
    unsetenv("TEKOM_KV_HOT_BUDGET");
    llama_kv_cache_view view(1, 1, 16, 256, 16);
    const std::vector<int32_t> blocks = setup_slot(view, 4);
    const std::vector<int32_t> p = positions_of(0);
    view.mark_fetched(0, p.data(), static_cast<int64_t>(p.size()));
    // Knob unset -> the whole mechanism is a no-op (no block is hot).
    CHECK(!view.block_hot(blocks[0]));
    CHECK(!view.block_hot(blocks[1]));
    CHECK(!view.block_hot(blocks[2]));
    CHECK(!view.block_hot(blocks[3]));
}

TEST_MAIN()