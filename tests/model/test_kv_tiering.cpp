// Coverage:
//   KV pool SSD tiering (ADR 0020): the file-backed (mmap, MAP_SHARED of an
//   unlink-at-open temp file) pool is BYTE-IDENTICAL to the RAM pool across
//   the full mutation surface (on-demand growth, store/load, free zero-fill,
//   rollback holes, refcounts, defrag, clear, cache-type re-layout); the
//   pinned block behaviors hold on the file-backed path; executor decode
//   logits are identical. The RAM path (TEKOM_KV_STORAGE=ram) is the oracle.
// Run: ctest --output-on-failure
#include "tekom/runtime/transformer_executor.h"

#include <iostream>
#include <vector>
#include <cmath>
#include <cstring>
#include <cstdlib>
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

namespace {

// TEKOM_KV_STORAGE for the duration of a scope; restores the previous value.
struct StorageMode {
    std::string prev_;
    bool had_ = false;
    explicit StorageMode(const char* mode) {
        if (const char* p = getenv("TEKOM_KV_STORAGE")) { prev_ = p; had_ = true; }
        setenv("TEKOM_KV_STORAGE", mode, 1);
    }
    ~StorageMode() {
        if (had_) setenv("TEKOM_KV_STORAGE", prev_.c_str(), 1);
        else unsetenv("TEKOM_KV_STORAGE");
    }
};

// Deterministic KV row pattern (n_head_kv * head_dim floats; no libm, so the
// bytes are bit-identical across storage backings by construction).
void fill_row(float* row, size_t n, int seed) {
    for (size_t i = 0; i < n; ++i)
        row[i] = static_cast<float>((seed * 37 + static_cast<int>(i) * 11) % 251) * 0.25f - 30.0f;
}

struct Snapshots {
    std::vector<uint8_t> ops_k, ops_v;    // after the full op sequence
    std::vector<uint8_t> clear_k, clear_v; // after clear() (all zeros)
    std::vector<uint8_t> quant_k, quant_v; // after q8_0 re-layout + quantized stores
};

// One fixed op sequence over every pool mutation site, run under whatever
// TEKOM_KV_STORAGE the caller set. expect_file asserts the view actually
// honors the knob (a vacuous both-ram comparison would pass trivially).
Snapshots run_view_sequence(bool expect_file) {
    // 2 layers, 2 kv heads, head_dim 64, 128 tokens/slot, block 8, 2 slots.
    llama_kv_cache_view kv(2, 2, 64, 128, 8, 2);
    CHECK(kv.pool_file_backed() == expect_file);
    const size_t row_n = 2 * 64;  // n_head_kv * head_dim
    std::vector<float> row(row_n);

    // Mirror the executor's store path: alloc at the block start, copy the
    // entry down the range, store each position (test_kvcache's pattern).
    auto write_pos = [&](int slot, int p, int seed) {
        const int first = (p / 8) * 8;
        if (kv.block_table_entry(slot, first) < 0) {
            const int32_t b = kv.alloc_block();
            CHECK(b >= 0);
            kv.set_block_table_entry(slot, first, b);
            kv.set_block_offset(slot, first, 0);
        }
        kv.set_block_table_entry(slot, p, kv.block_table_entry(slot, first));
        kv.set_block_offset(slot, p, p % 8);
        fill_row(row.data(), row_n, seed);
        kv.store_key(slot, p, 0, row.data());
        fill_row(row.data(), row_n, seed + 7);  // value pattern differs from key
        kv.store_value(slot, p, 1, row.data());
    };
    for (int p = 0; p < 32; ++p) write_pos(0, p, p);       // slot 0: 4 blocks
    for (int p = 0; p < 16; ++p) write_pos(1, p, 1000 + p); // slot 1: 2 blocks
    CHECK(kv.used_blocks() == 6);

    // f32 round-trip is exact (qk==1 layout = raw fp32 rows).
    {
        std::vector<float> dst(row_n), expect(row_n);
        bool exact = true;
        for (int p = 0; p < 32; ++p) {
            fill_row(expect.data(), row_n, p);
            CHECK(kv.load_key(0, p, 0, dst.data()));
            if (memcmp(dst.data(), expect.data(), row_n * sizeof(float)) != 0) exact = false;
            fill_row(expect.data(), row_n, p + 7);  // slot 0 values stored at layer 1
            CHECK(kv.load_value(0, p, 1, dst.data()));
            if (memcmp(dst.data(), expect.data(), row_n * sizeof(float)) != 0) exact = false;
        }
        CHECK(exact);
    }

    // Free + realloc: the recycled block comes back (LIFO) and is overwritten.
    const int32_t freed = kv.block_table_entry(0, 8);
    kv.free_block(freed);
    CHECK(kv.used_blocks() == 5);
    const int32_t reused = kv.alloc_block();
    CHECK(reused == freed);
    for (int p = 8; p < 16; ++p) {
        kv.set_block_table_entry(0, p, reused);
        kv.set_block_offset(0, p, p % 8);
        fill_row(row.data(), row_n, 5000 + p);
        kv.store_key(0, p, 0, row.data());
    }

    // Rollback: hole slot 1 from 8; its [8..15] block is orphaned -> freed.
    kv.rollback_from(1, 8);
    CHECK(kv.block_table_entry(1, 7) >= 0);
    CHECK(kv.block_table_entry(1, 8) == -1);
    CHECK(kv.used_blocks() == 5);

    // Refcount on a fresh block: shared free drops one ref, dec_ref frees.
    const int32_t extra = kv.alloc_block();
    CHECK(extra >= 0);
    kv.inc_ref(extra);
    kv.free_block(extra);
    CHECK(kv.used_blocks() == 6);
    kv.dec_ref(extra);
    CHECK(kv.used_blocks() == 5);

    // Defrag: compaction moves blocks + remaps tables; every live position
    // still loads its exact pattern afterwards.
    CHECK(kv.defrag(0.5f));
    CHECK(kv.used_blocks() == 5);
    {
        std::vector<float> dst(row_n), expect(row_n);
        bool all = true;
        for (int p = 0; p < 32; ++p) {
            if (!kv.load_key(0, p, 0, dst.data())) { all = false; break; }
            fill_row(expect.data(), row_n, (p >= 8 && p < 16) ? 5000 + p : p);
            if (memcmp(dst.data(), expect.data(), row_n * sizeof(float)) != 0) { all = false; break; }
        }
        CHECK(all);
    }

    Snapshots s;
    const size_t pool_bytes = static_cast<size_t>(kv.pool_blocks()) *
                              static_cast<size_t>(kv.block_size()) *
                              static_cast<size_t>(kv.n_layer()) * kv.kv_bytes_per_token_layer();
    s.ops_k.assign(kv.key_pool(), kv.key_pool() + pool_bytes);
    s.ops_v.assign(kv.value_pool(), kv.value_pool() + pool_bytes);

    // clear(): whole-pool zero-fill.
    kv.clear();
    CHECK(kv.used_blocks() == 0);
    s.clear_k.assign(kv.key_pool(), kv.key_pool() + pool_bytes);
    s.clear_v.assign(kv.value_pool(), kv.value_pool() + pool_bytes);

    // Cache-type re-layout (assign) + quantized store on the new layout.
    kv.set_cache_type("q8_0");
    CHECK(kv.cache_quant_type() == QuantType::Q8_0);
    const int32_t b = kv.alloc_block();
    CHECK(b >= 0);
    kv.set_block_table_entry(0, 0, b);
    kv.set_block_offset(0, 0, 0);
    fill_row(row.data(), row_n, 42);
    kv.store_key(0, 0, 0, row.data());
    kv.store_value(0, 0, 0, row.data());
    // q8_0 round-trip is approximate; the A/B byte-identity is the bar.
    {
        std::vector<float> dst(row_n);
        fill_row(row.data(), row_n, 42);
        CHECK(kv.load_key(0, 0, 0, dst.data()));
        float max_err = 0.0f;
        for (size_t i = 0; i < row_n; ++i) max_err = std::max(max_err, std::fabs(dst[i] - row[i]));
        CHECK(max_err < 0.2f);  // q8_0 bound is max_abs/254 (~0.13 for this range)
    }
    const size_t q_bytes = static_cast<size_t>(kv.pool_blocks()) *
                           static_cast<size_t>(kv.block_size()) *
                           static_cast<size_t>(kv.n_layer()) * kv.kv_bytes_per_token_layer();
    s.quant_k.assign(kv.key_pool(), kv.key_pool() + q_bytes);
    s.quant_v.assign(kv.value_pool(), kv.value_pool() + q_bytes);
    return s;
}

}  // namespace

TEST(kv_tiering_pool_contents_identical) {
    Snapshots a, b;
    {
        StorageMode m("file");
        a = run_view_sequence(true);
    }
    {
        StorageMode m("ram");
        b = run_view_sequence(false);
    }
    CHECK(a.ops_k == b.ops_k);
    CHECK(a.ops_v == b.ops_v);
    CHECK(a.clear_k == b.clear_k);
    CHECK(a.clear_v == b.clear_v);
    CHECK(a.quant_k == b.quant_k);
    CHECK(a.quant_v == b.quant_v);
}

TEST(kv_tiering_pinned_behaviors_file_backed) {
    StorageMode m("file");
    {
        // F1 mirror: grown blocks (beyond per-slot capacity) are freeable and
        // the pool fully recovers.
        llama_kv_cache_view kv(1, 1, 64, 64, 8, 2);
        std::vector<int32_t> ids;
        for (int i = 0; i < 12; ++i) ids.push_back(kv.alloc_block());
        for (int id : ids) CHECK(id >= 0);
        bool grew = false;
        for (int id : ids) if (id >= 8) grew = true;
        CHECK(grew);
        for (int id : ids) kv.free_block(id);
        CHECK(kv.used_blocks() == 0);
        for (int i = 0; i < 12; ++i) CHECK(kv.alloc_block() >= 0);
    }
    {
        // Exhaustion: pool_cap_ = n_slots * total_blocks; beyond that, -1.
        llama_kv_cache_view kv(1, 1, 64, 32, 8, 1);
        for (int i = 0; i < 4; ++i) CHECK(kv.alloc_block() >= 0);
        CHECK(kv.alloc_block() == -1);
    }
    {
        // F2/F3 mirror: self-guarded double free, shared block drops one
        // reference per free, dec_ref recycles at the last reference.
        llama_kv_cache_view kv(1, 1, 64, 64, 8, 1);
        const int32_t b = kv.alloc_block();
        kv.free_block(b);
        kv.free_block(b);  // self-guarded no-op — must not double-push
        const int32_t x = kv.alloc_block();
        const int32_t y = kv.alloc_block();
        CHECK(x >= 0 && y >= 0 && x != y);
        CHECK(kv.used_blocks() == 2);
        const int32_t s = kv.alloc_block();
        kv.inc_ref(s);      // ref 2
        kv.free_block(s);   // shared: drops to ref 1, stays used
        CHECK(kv.used_blocks() == 3);
        kv.free_block(s);   // last reference: freed
        CHECK(kv.used_blocks() == 2);
        const int32_t d = kv.alloc_block();
        kv.dec_ref(d);      // ref 1 -> freed at the last reference
        CHECK(kv.used_blocks() == 2);
        CHECK(kv.alloc_block() == d);  // the freed block recycles
    }
    {
        // rollback holes + self-heal (abbreviated mirror of kv_rollback_from).
        llama_kv_cache_view kv(1, 1, 64, 32, 8, 1);
        std::vector<float> row(64, 0.5f);
        auto write_pos = [&](int p) {
            const int first = (p / 8) * 8;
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
        kv.rollback_from(0, 10);
        CHECK(kv.block_table_entry(0, 9) >= 0);
        CHECK(kv.block_table_entry(0, 10) == -1);
        CHECK(kv.used_blocks() == 2);
        const int32_t b = kv.alloc_block();
        CHECK(b >= 0);
        for (int p = 8; p < 12; ++p) {
            kv.set_block_table_entry(0, p, b);
            kv.set_block_offset(0, p, p % 8);
            kv.store_key(0, p, 0, row.data());
        }
        CHECK(kv.used_blocks() == 3);
    }
    {
        // set_cache_type: rejected while blocks are in use, allowed after
        // clear (the re-layout assign path on the file-backed pool).
        llama_kv_cache_view kv(1, 2, 64, 32, 8, 1);
        const int32_t b = kv.alloc_block();
        kv.set_block_table_entry(0, 0, b);
        bool threw = false;
        try { kv.set_cache_type("f16"); } catch (const std::exception&) { threw = true; }
        CHECK(threw);
        kv.clear();
        kv.set_cache_type("f16");
        CHECK(kv.cache_type() == "f16");
    }
}

TEST(kv_tiering_executor_decode_identical) {
    SyntheticModel::Config config;
    config.n_layer = 2;
    config.n_embd = 64;
    config.n_head = 4;
    config.n_head_kv = 4;
    config.n_ff = 128;
    config.n_vocab = 1000;
    config.ctx_size = 256;
    config.block_size = 8;

    auto model = SyntheticModel(config).create_model();  // seeded: identical weights
    auto allocator = std::make_shared<CpuMemoryAllocator>();
    CpuBackend backend;
    ModelGraph graph = make_test_graph(config.n_layer, config.n_embd, config.n_head,
                                       config.n_head_kv, config.n_ff, config.n_vocab);

    auto run_logits = [&](const char* mode) {
        StorageMode m(mode);
        TransformerExecutor executor(graph, config.ctx_size, config.block_size, &backend, allocator);
        executor.load_weights(*model);
        executor.init_kv_cache(config.ctx_size);
        llama_batch prefill = llama_batch::init(3, 1);
        prefill.add_token(10, 0, 0, false);
        prefill.add_token(20, 1, 0, false);
        prefill.add_token(30, 2, 0, true);
        executor.prefill(prefill);
        std::vector<std::vector<float>> out;
        for (int pos = 3; pos < 5; ++pos) {
            llama_batch dec = llama_batch::init(1, 1);
            dec.add_token(static_cast<uint32_t>(40 + pos), pos, 0, true);
            Tensor t = executor.decode(dec);
            const float* p = static_cast<const float*>(t.data_ptr());
            out.emplace_back(p, p + 1000);
        }
        executor.unload_weights();
        return out;
    };

    const auto file = run_logits("file");
    const auto ram = run_logits("ram");
    CHECK(file.size() == ram.size());
    bool identical = file.size() == ram.size();
    for (size_t i = 0; identical && i < file.size(); ++i)
        identical = file[i] == ram[i];  // exact: same ops over identical bytes
    CHECK(identical);
}

TEST_MAIN()