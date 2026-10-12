// Coverage:
//   kvcache KV cache population, prefill→decode continuity, multiple decode positions, reset/reuse, batch>1
// Run: ctest --output-on-failure
#include "tekom/runtime/transformer_executor.h"

#include <iostream>
#include <vector>
#include <cmath>
#include <cstring>
#include <memory>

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

    TransformerExecutorConfig exec_config;
    exec_config.n_layer = config.n_layer;
    exec_config.n_embd = config.n_embd;
    exec_config.n_head = config.n_head;
    exec_config.n_head_kv = config.n_head_kv;
    exec_config.n_ff = config.n_ff;
    exec_config.n_vocab = config.n_vocab;
    exec_config.ctx_size = config.ctx_size;
    exec_config.head_dim = config.n_embd / config.n_head;
    exec_config.block_size = config.block_size;

    TransformerExecutor executor(exec_config, &backend, allocator);
    executor.load_weights(*model);
    executor.init_kv_cache(exec_config.ctx_size);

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

    TransformerExecutorConfig exec_config;
    exec_config.n_layer = config.n_layer;
    exec_config.n_embd = config.n_embd;
    exec_config.n_head = config.n_head;
    exec_config.n_head_kv = config.n_head_kv;
    exec_config.n_ff = config.n_ff;
    exec_config.n_vocab = config.n_vocab;
    exec_config.ctx_size = config.ctx_size;
    exec_config.head_dim = config.n_embd / config.n_head;
    exec_config.block_size = config.block_size;

    TransformerExecutor executor(exec_config, &backend, allocator);
    executor.load_weights(*model);
    executor.init_kv_cache(exec_config.ctx_size);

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
    executor.init_kv_cache(exec_config.ctx_size);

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

    TransformerExecutorConfig exec_config;
    exec_config.n_layer = config.n_layer;
    exec_config.n_embd = config.n_embd;
    exec_config.n_head = config.n_head;
    exec_config.n_head_kv = config.n_head_kv;
    exec_config.n_ff = config.n_ff;
    exec_config.n_vocab = config.n_vocab;
    exec_config.ctx_size = config.ctx_size;
    exec_config.head_dim = config.n_embd / config.n_head;
    exec_config.block_size = config.block_size;

    TransformerExecutor executor(exec_config, &backend, allocator);
    executor.load_weights(*model);
    executor.init_kv_cache(exec_config.ctx_size);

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

    TransformerExecutorConfig exec_config;
    exec_config.n_layer = config.n_layer;
    exec_config.n_embd = config.n_embd;
    exec_config.n_head = config.n_head;
    exec_config.n_head_kv = config.n_head_kv;
    exec_config.n_ff = config.n_ff;
    exec_config.n_vocab = config.n_vocab;
    exec_config.ctx_size = config.ctx_size;
    exec_config.head_dim = config.n_embd / config.n_head;
    exec_config.block_size = config.block_size;

    TransformerExecutor executor(exec_config, &backend, allocator);
    executor.load_weights(*model);
    executor.init_kv_cache(exec_config.ctx_size);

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
    executor.init_kv_cache(exec_config.ctx_size);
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

    TransformerExecutorConfig exec_config;
    exec_config.n_layer = config.n_layer;
    exec_config.n_embd = config.n_embd;
    exec_config.n_head = config.n_head;
    exec_config.n_head_kv = config.n_head_kv;
    exec_config.n_ff = config.n_ff;
    exec_config.n_vocab = config.n_vocab;
    exec_config.ctx_size = config.ctx_size;
    exec_config.head_dim = config.n_embd / config.n_head;
    exec_config.block_size = config.block_size;

    TransformerExecutor executor(exec_config, &backend, allocator);
    executor.load_weights(*model);
    executor.init_kv_cache(exec_config.ctx_size);

    // Test batch=2 prefill
    llama_batch batch2 = llama_batch::init(2, 1);
    batch2.add_token(10, 0, 0, false);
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

TEST_MAIN()
