// Coverage:
//   kvcache KV cache population, prefill→decode continuity, multiple decode positions, reset/reuse, batch>1
// Run: ctest --output-on-failure
#include "tekom/runtime/transformer_executor.h"

#include <iostream>
#include <vector>
#include <cmath>
#include <cstring>
#include <memory>

#include "tekom/test/test_graph.h"
#include "tekom/test/test_common.h"
#include "tekom/core/types.h"
#include "tekom/core/tensor.h"
#include "tekom/core/memory.h"
#include "tekom/backend/cpu/cpu_backend.h"
#include "tekom/backend/cpu/cpu_allocator.h"
#include "tekom/model/llama_context.h"
#include "tekom/test/synthetic_model.h"

using namespace tekom;
using namespace tekom::test;

static bool arrays_equal(const float* a, const float* b, int64_t n, float tol = 1e-4f) {
    for (int64_t i = 0; i < n; ++i) {
        if (std::abs(a[i] - b[i]) > tol) return false;
    }
    return true;
}

TEST(kv_cache_population) {
    SyntheticModel::Config config;
    config.n_layer = 2;
    config.n_embd = 64;
    config.n_head = 4;
    config.n_head_kv = 4;
    config.n_ff = 128;
    config.n_vocab = 1000;
    config.ctx_size = 256;
    config.block_size = 8;

    auto model = SyntheticModel(config).create_model();
    auto allocator = std::make_shared<CpuMemoryAllocator>();
    CpuBackend backend;

    ModelGraph graph = make_test_graph(config.n_layer, config.n_embd, config.n_head,
                                       config.n_head_kv, config.n_ff, config.n_vocab);

    TransformerExecutor executor(graph, config.ctx_size, config.block_size, &backend, allocator);
    executor.load_weights(*model);
    executor.init_kv_cache(config.ctx_size);

    // Prefill 3 tokens
    llama_batch prefill_batch = llama_batch::init(3, 1);
    prefill_batch.add_token(10, 0, 0, false);
    prefill_batch.add_token(20, 1, 0, false);
    prefill_batch.add_token(30, 2, 0, true);
    Tensor prefill_logits = executor.prefill(prefill_batch);

    // Check that KV cache has allocated blocks
    CHECK(executor.kv_cache_memory_used() > 0);

    // Decode token at position 3
    llama_batch decode_batch = llama_batch::init(1, 1);
    decode_batch.add_token(40, 3, 0, true);
    Tensor decode_logits = executor.decode(decode_batch);

    // Check that decode produces valid logits
    auto shape = decode_logits.shape().dims;
    CHECK(shape.size() == 2);
    if (shape.size() == 2) {
        CHECK(shape[0] == 1);
        CHECK(shape[1] == 1000);
    }

    auto* logits_ptr = static_cast<float*>(decode_logits.data_ptr());
    bool non_zero = false;
    for (int64_t i = 0; i < 1000; ++i) {
        if (std::abs(logits_ptr[i]) > 1e-6f) {
            non_zero = true;
            break;
        }
    }
    CHECK(non_zero);

    executor.reset_kv_cache();
    executor.unload_weights();
}

TEST(prefill_decode_continuity) {
    SyntheticModel::Config config;
    config.n_layer = 2;
    config.n_embd = 64;
    config.n_head = 4;
    config.n_head_kv = 4;
    config.n_ff = 128;
    config.n_vocab = 1000;
    config.ctx_size = 256;
    config.block_size = 8;

    auto model = SyntheticModel(config).create_model();
    auto allocator = std::make_shared<CpuMemoryAllocator>();
    CpuBackend backend;

    ModelGraph graph = make_test_graph(config.n_layer, config.n_embd, config.n_head,
                                       config.n_head_kv, config.n_ff, config.n_vocab);

    TransformerExecutor executor(graph, config.ctx_size, config.block_size, &backend, allocator);
    executor.load_weights(*model);
    executor.init_kv_cache(config.ctx_size);

    // Run 1: Prefill + decode
    llama_batch prefill_batch1 = llama_batch::init(3, 1);
    prefill_batch1.add_token(10, 0, 0, false);
    prefill_batch1.add_token(20, 1, 0, false);
    prefill_batch1.add_token(30, 2, 0, true);
    executor.prefill(prefill_batch1);

    llama_batch decode_batch1 = llama_batch::init(1, 1);
    decode_batch1.add_token(40, 3, 0, true);
    Tensor decode_logits1 = executor.decode(decode_batch1);

    // Run 2: Reset and replay same sequence
    executor.reset_kv_cache();
    executor.init_kv_cache(config.ctx_size);

    llama_batch prefill_batch2 = llama_batch::init(3, 1);
    prefill_batch2.add_token(10, 0, 0, false);
    prefill_batch2.add_token(20, 1, 0, false);
    prefill_batch2.add_token(30, 2, 0, true);
    executor.prefill(prefill_batch2);

    llama_batch decode_batch2 = llama_batch::init(1, 1);
    decode_batch2.add_token(40, 3, 0, true);
    Tensor decode_logits2 = executor.decode(decode_batch2);

    // Compare decode logits
    auto* logits1 = static_cast<float*>(decode_logits1.data_ptr());
    auto* logits2 = static_cast<float*>(decode_logits2.data_ptr());
    CHECK(arrays_equal(logits1, logits2, 1000, 1e-4f));

    executor.reset_kv_cache();
    executor.unload_weights();
}

TEST(multiple_decode_positions) {
    SyntheticModel::Config config;
    config.n_layer = 2;
    config.n_embd = 64;
    config.n_head = 4;
    config.n_head_kv = 4;
    config.n_ff = 128;
    config.n_vocab = 1000;
    config.ctx_size = 256;
    config.block_size = 8;

    auto model = SyntheticModel(config).create_model();
    auto allocator = std::make_shared<CpuMemoryAllocator>();
    CpuBackend backend;

    ModelGraph graph = make_test_graph(config.n_layer, config.n_embd, config.n_head,
                                       config.n_head_kv, config.n_ff, config.n_vocab);

    TransformerExecutor executor(graph, config.ctx_size, config.block_size, &backend, allocator);
    executor.load_weights(*model);
    executor.init_kv_cache(config.ctx_size);

    // Prefill 2 tokens
    llama_batch prefill_batch = llama_batch::init(2, 1);
    prefill_batch.add_token(10, 0, 0, false);
    prefill_batch.add_token(20, 1, 0, true);
    executor.prefill(prefill_batch);

    // Decode 3 consecutive tokens
    std::vector<Tensor> decode_logits;
    for (int pos = 2; pos < 5; ++pos) {
        llama_batch decode_batch = llama_batch::init(1, 1);
        decode_batch.add_token(30, pos, 0, true);
        decode_logits.push_back(executor.decode(decode_batch));
    }

    // All decode logits should be valid
    for (size_t i = 0; i < decode_logits.size(); ++i) {
        auto* logits = static_cast<float*>(decode_logits[i].data_ptr());
        bool non_zero = false;
        for (int j = 0; j < 1000; ++j) {
            if (std::abs(logits[j]) > 1e-6f) {
                non_zero = true;
                break;
            }
        }
        CHECK(non_zero);
    }

    executor.reset_kv_cache();
    executor.unload_weights();
}

TEST(cache_reset) {
    SyntheticModel::Config config;
    config.n_layer = 2;
    config.n_embd = 64;
    config.n_head = 4;
    config.n_head_kv = 4;
    config.n_ff = 128;
    config.n_vocab = 1000;
    config.ctx_size = 256;
    config.block_size = 8;

    auto model = SyntheticModel(config).create_model();
    auto allocator = std::make_shared<CpuMemoryAllocator>();
    CpuBackend backend;

    ModelGraph graph = make_test_graph(config.n_layer, config.n_embd, config.n_head,
                                       config.n_head_kv, config.n_ff, config.n_vocab);

    TransformerExecutor executor(graph, config.ctx_size, config.block_size, &backend, allocator);
    executor.load_weights(*model);
    executor.init_kv_cache(config.ctx_size);

    // Prefill and decode
    llama_batch prefill_batch = llama_batch::init(2, 1);
    prefill_batch.add_token(10, 0, 0, false);
    prefill_batch.add_token(20, 1, 0, true);
    executor.prefill(prefill_batch);

    llama_batch decode_batch = llama_batch::init(1, 1);
    decode_batch.add_token(30, 2, 0, true);
    Tensor logits_before = executor.decode(decode_batch);

    // Reset cache
    executor.reset_kv_cache();
    CHECK(executor.kv_cache_memory_used() == 0);
    CHECK(!executor.kv_cache_initialized());

    // Re-init and replay
    executor.init_kv_cache(config.ctx_size);
    executor.prefill(prefill_batch);
    Tensor logits_after = executor.decode(decode_batch);

    // Results should match (deterministic)
    auto* before = static_cast<float*>(logits_before.data_ptr());
    auto* after = static_cast<float*>(logits_after.data_ptr());
    CHECK(arrays_equal(before, after, 1000, 1e-4f));

    executor.reset_kv_cache();
    executor.unload_weights();
}

TEST(batch_behavior) {
    SyntheticModel::Config config;
    config.n_layer = 2;
    config.n_embd = 64;
    config.n_head = 4;
    config.n_head_kv = 4;
    config.n_ff = 128;
    config.n_vocab = 1000;
    config.ctx_size = 256;
    config.block_size = 8;

    auto model = SyntheticModel(config).create_model();
    auto allocator = std::make_shared<CpuMemoryAllocator>();
    CpuBackend backend;

    ModelGraph graph = make_test_graph(config.n_layer, config.n_embd, config.n_head,
                                       config.n_head_kv, config.n_ff, config.n_vocab);

    TransformerExecutor executor(graph, config.ctx_size, config.block_size, &backend, allocator);
    executor.load_weights(*model);
    executor.init_kv_cache(config.ctx_size);

    // Test batch=2 prefill. Both tokens flagged: prefill logits are compacted
    // to flagged rows, and this test compares the two position rows.
    llama_batch batch2 = llama_batch::init(2, 1);
    batch2.add_token(10, 0, 0, true);
    batch2.add_token(20, 1, 0, true);

    try {
        Tensor logits = executor.prefill(batch2);
        auto shape = logits.shape().dims;
        CHECK(shape.size() == 2);
        if (shape.size() == 2) {
            CHECK(shape[0] == 2);
            CHECK(shape[1] == 1000);
        }
        auto* logits_ptr = static_cast<float*>(logits.data_ptr());
        bool any_nonzero = false;
        bool rows_differ = false;
        for (int64_t v = 0; v < 1000; ++v) {
            float r0 = logits_ptr[v];
            float r1 = logits_ptr[1000 + v];
            if (r0 != 0.0f || r1 != 0.0f) any_nonzero = true;
            if (std::abs(r0 - r1) > 1e-4f) rows_differ = true;
        }
        CHECK(any_nonzero);
        CHECK(rows_differ);
    } catch (const std::exception& e) {
        CHECK(false);
    }

    executor.reset_kv_cache();
    executor.unload_weights();
}

// F1 regression (2026-12-06 KV review): the pool grows on demand beyond
// total_blocks_ in multi-slot configs; grown blocks MUST be freeable — the
// old total_blocks_ bound made free_block a silent no-op for them, leaking
// the pool until bogus "exhaustion" failures.
TEST(kv_pool_grown_blocks_are_freeable) {
    // 2 slots, 8 blocks of per-slot capacity: total_blocks_=8, pool_cap_=16.
    llama_kv_cache_view kv(1, 1, 64, 64, 8, 2);
    std::vector<int32_t> ids;
    for (int i = 0; i < 12; ++i) ids.push_back(kv.alloc_block());
    for (int id : ids) CHECK(id >= 0);
    bool grew = false;
    for (int id : ids) if (id >= 8) grew = true;  // pool actually grew
    CHECK(grew);
    for (int id : ids) kv.free_block(id);
    CHECK(kv.used_blocks() == 0);
    for (int i = 0; i < 12; ++i) CHECK(kv.alloc_block() >= 0);  // fully recovered
}

// F2/F3 regression: free self-guards (a double free must NOT hand the same
// block to two owners), dec_ref recycles at the last reference (the old code
// decremented to 0 first and free_block's guard then rejected it), and an
// inc_ref'd shared block drops one reference per free.
TEST(kv_block_refcount_semantics) {
    {
        llama_kv_cache_view kv(1, 1, 64, 64, 8, 1);
        const int32_t b = kv.alloc_block();
        CHECK(b >= 0);
        kv.free_block(b);
        kv.free_block(b);  // self-guarded no-op — must not double-push
        const int32_t x = kv.alloc_block();
        const int32_t y = kv.alloc_block();
        CHECK(x >= 0);
        CHECK(y >= 0);
        CHECK(x != y);
    }
    {
        llama_kv_cache_view kv(1, 1, 64, 64, 8, 1);
        const int32_t b = kv.alloc_block();
        kv.dec_ref(b);  // last reference -> recycled
        CHECK(kv.used_blocks() == 0);
        CHECK(kv.alloc_block() == b);
    }
    {
        llama_kv_cache_view kv(1, 1, 64, 64, 8, 1);
        const int32_t s = kv.alloc_block();
        kv.inc_ref(s);        // ref 2
        kv.free_block(s);     // shared: drops one reference, stays used
        CHECK(kv.used_blocks() == 1);
        kv.free_block(s);     // last reference: freed
        CHECK(kv.used_blocks() == 0);
    }
}

// Speculative rollback (ADR 0012): rollback_from(slot, from) holes the
// entries ≥ `from` and frees the blocks only the holed region referenced; a
// block shared with a committed position survives, and re-establishing the
// mapping at a holed position (what run_flash_with_cache does on a retry)
// self-heals the table.
TEST(kv_rollback_from) {
    // 1 slot, block_size 8, max_tokens 32 (table = 32 entries).
    llama_kv_cache_view kv(1, 1, 64, 32, 8, 1);
    std::vector<float> row(64, 0.5f);
    // The executor's store path allocates a block at the block start and
    // copies the entry down the range (store_key requires the mapping) —
    // mirror it. Positions 0..19 → blocks covering [0..7], [8..15], [16..23].
    auto write_pos = [&](int32_t p) {
        const int32_t first = (p / 8) * 8;
        if (kv.block_table_entry(0, first) < 0) {
            const int32_t b = kv.alloc_block();
            CHECK(b >= 0);
            kv.set_block_table_entry(0, first, b);
            kv.set_block_offset(0, first, 0);
        }
        if (kv.block_table_entry(0, p) < 0) {
            kv.set_block_table_entry(0, p, kv.block_table_entry(0, first));
            kv.set_block_offset(0, p, p % 8);
        }
        kv.store_key(0, p, 0, row.data());
        kv.store_value(0, p, 0, row.data());
    };
    for (int p = 0; p < 20; ++p) write_pos(p);
    CHECK(kv.used_blocks() == 3);

    // Roll back from 10: the [16..19] block is orphaned → freed; [8..15] is
    // still referenced by the committed positions 8, 9 → survives.
    kv.rollback_from(0, 10);
    CHECK(kv.block_table_entry(0, 9) >= 0);
    CHECK(kv.block_table_entry(0, 10) == -1);
    CHECK(kv.block_table_entry(0, 19) == -1);
    CHECK(kv.used_blocks() == 2);

    // Roll back from 8: the [8..15] block is now orphaned → freed.
    kv.rollback_from(0, 8);
    CHECK(kv.block_table_entry(0, 8) == -1);
    CHECK(kv.used_blocks() == 1);

    // Self-heal: re-establish the mapping at the holed positions (the
    // executor's store path: alloc at the block start, copy the entry down
    // the range) and store again.
    const int32_t b = kv.alloc_block();
    CHECK(b >= 0);
    for (int p = 8; p < 12; ++p) {
        kv.set_block_table_entry(0, p, b);
        kv.set_block_offset(0, p, p % 8);
        kv.store_key(0, p, 0, row.data());
    }
    CHECK(kv.block_table_entry(0, 8) >= 0);
    CHECK(kv.block_table_entry(0, 11) >= 0);
    CHECK(kv.used_blocks() == 2);

    // Guards: bad slot / beyond-table / negative from_pos are no-ops (a
    // negative is a caller bug — NOT a clamp to 0, which would clear the slot).
    kv.rollback_from(5, 0);
    kv.rollback_from(0, 1000);
    kv.rollback_from(0, -3);
    CHECK(kv.block_table_entry(0, 9) >= 0);  // the committed entry survived
}

TEST_MAIN()
