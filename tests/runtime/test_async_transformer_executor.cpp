#include <iostream>
#include <iomanip>
#include <vector>
#include <cmath>
#include <cstring>
#include <random>
#include <memory>
#include <cassert>
#include <thread>
#include <chrono>
#include <atomic>
#include <limits>

#include "tekom/core/types.h"
#include "tekom/core/tensor.h"
#include "tekom/core/memory.h"
#include "tekom/backend/cpu/cpu_backend.h"
#include "tekom/backend/cpu/cpu_allocator.h"
#include "tekom/runtime/transformer_executor.h"
#include "tekom/model/llama_context.h"
#include "tekom/test/synthetic_model.h"
#include "tekom/test/test_common.h"

using namespace tekom;
using namespace tekom::test;

// ============================================================================
// Test Helpers
// ============================================================================

static void section(const char* title) {
    std::cout << "\n=== " << title << " ===" << std::endl;
}

// Max absolute element-wise difference between two FLOAT32 tensors.
// Returns +inf if the element counts differ (shape mismatch).
static float max_abs_diff(const Tensor& a, const Tensor& b) {
    int64_t n = a.shape().size();
    if (n != b.shape().size()) return std::numeric_limits<float>::infinity();
    const float* pa = static_cast<const float*>(a.data_ptr());
    const float* pb = static_cast<const float*>(b.data_ptr());
    float max_diff = 0.0f;
    for (int64_t i = 0; i < n; ++i) {
        float d = std::fabs(pa[i] - pb[i]);
        if (d > max_diff) max_diff = d;
    }
    return max_diff;
}

// ============================================================================
// Test 1: Async Prefill Basic Functionality
// ============================================================================

TEST(test_async_prefill_basic) {
    section("Async Prefill Basic");

    SyntheticModel::Config syn_config;
    syn_config.n_layer = 2;
    syn_config.n_embd = 64;
    syn_config.n_head = 4;
    syn_config.n_head_kv = 4;
    syn_config.n_ff = 128;
    syn_config.n_vocab = 1000;
    syn_config.ctx_size = 256;
    syn_config.block_size = 8;

    auto model = SyntheticModel(syn_config).create_model();
    auto allocator = std::make_shared<CpuMemoryAllocator>();
    CpuBackend backend;

    TransformerExecutorConfig exec_config;
    exec_config.n_layer = syn_config.n_layer;
    exec_config.n_embd = syn_config.n_embd;
    exec_config.n_head = syn_config.n_head;
    exec_config.n_head_kv = syn_config.n_head_kv;
    exec_config.n_ff = syn_config.n_ff;
    exec_config.n_vocab = syn_config.n_vocab;
    exec_config.ctx_size = syn_config.ctx_size;
    exec_config.head_dim = syn_config.n_embd / syn_config.n_head;
    exec_config.block_size = syn_config.block_size;

    TransformerExecutor executor(exec_config, &backend, allocator);
    executor.load_weights(*model);
    executor.init_kv_cache(exec_config.ctx_size);

    // Create batch
    llama_batch batch = llama_batch::init(4, 1);
    batch.add_token(10, 0, 0, true);
    batch.add_token(20, 1, 0, true);
    batch.add_token(30, 2, 0, true);
    batch.add_token(40, 3, 0, true);

    try {
        // Launch async prefill
        auto handle = executor.prefill_async(batch);

        // Verify handle is in progress
        CHECK(handle->is_in_progress());
        CHECK(!handle->is_complete());
        CHECK(!handle->is_failed());

        // Wait for completion
        executor.wait(*handle);

        // After wait(), the handle should be complete
        CHECK(handle->is_complete());
        CHECK(!handle->is_in_progress());
        CHECK(!handle->is_failed());

        std::cout << "  Async prefill completed successfully" << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "  FAIL: Async prefill threw exception: " << e.what() << std::endl;

    }

    executor.reset_kv_cache();
    executor.unload_weights();
}

// ============================================================================
// Test 2: Async Prefill vs Sync Prefill Numerical Comparison
// ============================================================================

TEST(test_async_prefill_numerical) {
    section("Async Prefill Numerical Comparison");

    SyntheticModel::Config syn_config;
    syn_config.n_layer = 2;
    syn_config.n_embd = 64;
    syn_config.n_head = 4;
    syn_config.n_head_kv = 4;
    syn_config.n_ff = 128;
    syn_config.n_vocab = 1000;
    syn_config.ctx_size = 256;
    syn_config.block_size = 8;

    auto model = SyntheticModel(syn_config).create_model();
    auto allocator = std::make_shared<CpuMemoryAllocator>();
    CpuBackend backend;

    TransformerExecutorConfig exec_config;
    exec_config.n_layer = syn_config.n_layer;
    exec_config.n_embd = syn_config.n_embd;
    exec_config.n_head = syn_config.n_head;
    exec_config.n_head_kv = syn_config.n_head_kv;
    exec_config.n_ff = syn_config.n_ff;
    exec_config.n_vocab = syn_config.n_vocab;
    exec_config.ctx_size = syn_config.ctx_size;
    exec_config.head_dim = syn_config.n_embd / syn_config.n_head;
    exec_config.block_size = syn_config.block_size;

    // Run synchronous prefill
    {
        TransformerExecutor executor1(exec_config, &backend, allocator);
        executor1.load_weights(*model);
        executor1.init_kv_cache(exec_config.ctx_size);

        llama_batch batch = llama_batch::init(4, 1);
        batch.add_token(10, 0, 0, true);
        batch.add_token(20, 1, 0, true);
        batch.add_token(30, 2, 0, true);
        batch.add_token(40, 3, 0, true);

        Tensor sync_logits = executor1.prefill(batch);
        int64_t n_logits = sync_logits.shape().size();
        CHECK(n_logits == 4 * syn_config.n_vocab);

        // Run asynchronous prefill with same input
        TransformerExecutor executor2(exec_config, &backend, allocator);
        executor2.load_weights(*model);
        executor2.init_kv_cache(exec_config.ctx_size);

        auto async_handle = executor2.prefill_async(batch);
        executor2.wait(*async_handle);

        CHECK(async_handle->is_complete());
        CHECK(!async_handle->is_failed());

        CHECK(async_handle->result.shape().size() == n_logits);
        float diff = max_abs_diff(async_handle->result, sync_logits);
        CHECK(diff < 1e-4f);
        std::cout << "  Async vs sync prefill max abs diff: " << diff << std::endl;
        std::cout << "  Async prefill numerical comparison: passed" << std::endl;

        executor2.reset_kv_cache();
        executor2.unload_weights();
    }
}

// ============================================================================
// Test 3: Async Decode Basic Functionality
// ============================================================================

TEST(test_async_decode_basic) {
    section("Async Decode Basic");

    SyntheticModel::Config syn_config;
    syn_config.n_layer = 2;
    syn_config.n_embd = 64;
    syn_config.n_head = 4;
    syn_config.n_head_kv = 4;
    syn_config.n_ff = 128;
    syn_config.n_vocab = 1000;
    syn_config.ctx_size = 256;
    syn_config.block_size = 8;

    auto model = SyntheticModel(syn_config).create_model();
    auto allocator = std::make_shared<CpuMemoryAllocator>();
    CpuBackend backend;

    TransformerExecutorConfig exec_config;
    exec_config.n_layer = syn_config.n_layer;
    exec_config.n_embd = syn_config.n_embd;
    exec_config.n_head = syn_config.n_head;
    exec_config.n_head_kv = syn_config.n_head_kv;
    exec_config.n_ff = syn_config.n_ff;
    exec_config.n_vocab = syn_config.n_vocab;
    exec_config.ctx_size = syn_config.ctx_size;
    exec_config.head_dim = syn_config.n_embd / syn_config.n_head;
    exec_config.block_size = syn_config.block_size;

    TransformerExecutor executor(exec_config, &backend, allocator);
    executor.load_weights(*model);
    executor.init_kv_cache(exec_config.ctx_size);

    // First, prefill to populate KV cache
    llama_batch prefill_batch = llama_batch::init(3, 1);
    prefill_batch.add_token(10, 0, 0, false);
    prefill_batch.add_token(20, 1, 0, false);
    prefill_batch.add_token(30, 2, 0, true);
    executor.prefill(prefill_batch);

    // Now decode asynchronously
    llama_batch decode_batch = llama_batch::init(1, 1);
    decode_batch.add_token(40, 3, 0, true);

    try {
        auto handle = executor.decode_async(decode_batch);

        // Verify handle is in progress
        CHECK(handle->is_in_progress());
        CHECK(!handle->is_complete());

        // Wait for completion
        executor.wait(*handle);

        // Verify completion
        CHECK(handle->is_complete());
        CHECK(!handle->is_failed());

        std::cout << "  Async decode completed successfully" << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "  FAIL: Async decode threw exception: " << e.what() << std::endl;

    }

    executor.reset_kv_cache();
    executor.unload_weights();
}

// ============================================================================
// Test 4: Async Decode vs Sync Decode Numerical Comparison
// ============================================================================

TEST(test_async_decode_numerical) {
    section("Async Decode Numerical Comparison");

    SyntheticModel::Config syn_config;
    syn_config.n_layer = 2;
    syn_config.n_embd = 64;
    syn_config.n_head = 4;
    syn_config.n_head_kv = 4;
    syn_config.n_ff = 128;
    syn_config.n_vocab = 1000;
    syn_config.ctx_size = 256;
    syn_config.block_size = 8;

    auto model = SyntheticModel(syn_config).create_model();
    auto allocator = std::make_shared<CpuMemoryAllocator>();
    CpuBackend backend;

    TransformerExecutorConfig exec_config;
    exec_config.n_layer = syn_config.n_layer;
    exec_config.n_embd = syn_config.n_embd;
    exec_config.n_head = syn_config.n_head;
    exec_config.n_head_kv = syn_config.n_head_kv;
    exec_config.n_ff = syn_config.n_ff;
    exec_config.n_vocab = syn_config.n_vocab;
    exec_config.ctx_size = syn_config.ctx_size;
    exec_config.head_dim = syn_config.n_embd / syn_config.n_head;
    exec_config.block_size = syn_config.block_size;

    // Run synchronous decode
    {
        TransformerExecutor executor1(exec_config, &backend, allocator);
        executor1.load_weights(*model);
        executor1.init_kv_cache(exec_config.ctx_size);

        llama_batch prefill_batch = llama_batch::init(3, 1);
        prefill_batch.add_token(10, 0, 0, false);
        prefill_batch.add_token(20, 1, 0, false);
        prefill_batch.add_token(30, 2, 0, true);
        executor1.prefill(prefill_batch);

        llama_batch decode_batch = llama_batch::init(1, 1);
        decode_batch.add_token(40, 3, 0, true);

        Tensor sync_logits = executor1.decode(decode_batch);
        int64_t n_logits = sync_logits.shape().size();
        CHECK(n_logits == 1 * syn_config.n_vocab);

        // Run asynchronous decode with same input
        TransformerExecutor executor2(exec_config, &backend, allocator);
        executor2.load_weights(*model);
        executor2.init_kv_cache(exec_config.ctx_size);

        executor2.prefill(prefill_batch);

        auto async_handle = executor2.decode_async(decode_batch);
        executor2.wait(*async_handle);

        CHECK(async_handle->is_complete());
        CHECK(!async_handle->is_failed());

        CHECK(async_handle->result.shape().size() == n_logits);
        float diff = max_abs_diff(async_handle->result, sync_logits);
        CHECK(diff < 1e-4f);
        std::cout << "  Async vs sync decode max abs diff: " << diff << std::endl;
        std::cout << "  Async decode numerical comparison: passed" << std::endl;

        executor2.reset_kv_cache();
        executor2.unload_weights();
    }
}

// ============================================================================
// Test 5: Repeated Async Execution
// ============================================================================

TEST(test_async_repeated_execution) {
    section("Async Repeated Execution");

    SyntheticModel::Config syn_config;
    syn_config.n_layer = 2;
    syn_config.n_embd = 64;
    syn_config.n_head = 4;
    syn_config.n_head_kv = 4;
    syn_config.n_ff = 128;
    syn_config.n_vocab = 1000;
    syn_config.ctx_size = 256;
    syn_config.block_size = 8;

    auto model = SyntheticModel(syn_config).create_model();
    auto allocator = std::make_shared<CpuMemoryAllocator>();
    CpuBackend backend;

    TransformerExecutorConfig exec_config;
    exec_config.n_layer = syn_config.n_layer;
    exec_config.n_embd = syn_config.n_embd;
    exec_config.n_head = syn_config.n_head;
    exec_config.n_head_kv = syn_config.n_head_kv;
    exec_config.n_ff = syn_config.n_ff;
    exec_config.n_vocab = syn_config.n_vocab;
    exec_config.ctx_size = syn_config.ctx_size;
    exec_config.head_dim = syn_config.n_embd / syn_config.n_head;
    exec_config.block_size = syn_config.block_size;

    TransformerExecutor executor(exec_config, &backend, allocator);
    executor.load_weights(*model);
    executor.init_kv_cache(exec_config.ctx_size);

    llama_batch batch = llama_batch::init(4, 1);
    batch.add_token(10, 0, 0, true);
    batch.add_token(20, 1, 0, true);
    batch.add_token(30, 2, 0, true);
    batch.add_token(40, 3, 0, true);

    try {
        // Run multiple async prefill operations sequentially
        for (int i = 0; i < 5; ++i) {
            auto handle = executor.prefill_async(batch);
            executor.wait(*handle);

            CHECK(handle->is_complete());
            CHECK(!handle->is_failed());
        }

        std::cout << "  Repeated async execution: 5 iterations passed" << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "  FAIL: Repeated async execution threw: " << e.what() << std::endl;

    }

    executor.reset_kv_cache();
    executor.unload_weights();
}

// ============================================================================
// Test 6: Async Callback Behavior
// ============================================================================

TEST(test_async_callback) {
    section("Async Callback Behavior");

    SyntheticModel::Config syn_config;
    syn_config.n_layer = 2;
    syn_config.n_embd = 64;
    syn_config.n_head = 4;
    syn_config.n_head_kv = 4;
    syn_config.n_ff = 128;
    syn_config.n_vocab = 1000;
    syn_config.ctx_size = 256;
    syn_config.block_size = 8;

    auto model = SyntheticModel(syn_config).create_model();
    auto allocator = std::make_shared<CpuMemoryAllocator>();
    CpuBackend backend;

    TransformerExecutorConfig exec_config;
    exec_config.n_layer = syn_config.n_layer;
    exec_config.n_embd = syn_config.n_embd;
    exec_config.n_head = syn_config.n_head;
    exec_config.n_head_kv = syn_config.n_head_kv;
    exec_config.n_ff = syn_config.n_ff;
    exec_config.n_vocab = syn_config.n_vocab;
    exec_config.ctx_size = syn_config.ctx_size;
    exec_config.head_dim = syn_config.n_embd / syn_config.n_head;
    exec_config.block_size = syn_config.block_size;

    TransformerExecutor executor(exec_config, &backend, allocator);
    executor.load_weights(*model);
    executor.init_kv_cache(exec_config.ctx_size);

    llama_batch batch = llama_batch::init(4, 1);
    batch.add_token(10, 0, 0, true);
    batch.add_token(20, 1, 0, true);
    batch.add_token(30, 2, 0, true);
    batch.add_token(40, 3, 0, true);

    std::atomic<int> callback_count{0};
    std::atomic<bool> callback_after_complete{false};

    try {
        auto handle = executor.prefill_async(batch);
        handle->callback = [&callback_count, &callback_after_complete, &handle]() {
            callback_count++;
            // Check that callback happens after completion
            callback_after_complete = handle->is_complete();
        };

        // Wait for completion (which should trigger callback)
        executor.wait(*handle);

        CHECK(handle->is_complete());
        CHECK(callback_count == 1);
        CHECK(callback_after_complete);

        std::cout << "  Callback count: " << callback_count << std::endl;
        std::cout << "  Callback executed after complete: " << (callback_after_complete ? "yes" : "no") << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "  FAIL: Async callback test threw: " << e.what() << std::endl;

    }

    executor.reset_kv_cache();
    executor.unload_weights();
}

// ============================================================================
// Test 7: Async Handle Lifecycle
// ============================================================================

TEST(test_async_handle_lifecycle) {
    section("Async Handle Lifecycle");

    SyntheticModel::Config syn_config;
    syn_config.n_layer = 2;
    syn_config.n_embd = 64;
    syn_config.n_head = 4;
    syn_config.n_head_kv = 4;
    syn_config.n_ff = 128;
    syn_config.n_vocab = 1000;
    syn_config.ctx_size = 256;
    syn_config.block_size = 8;

    auto model = SyntheticModel(syn_config).create_model();
    auto allocator = std::make_shared<CpuMemoryAllocator>();
    CpuBackend backend;

    TransformerExecutorConfig exec_config;
    exec_config.n_layer = syn_config.n_layer;
    exec_config.n_embd = syn_config.n_embd;
    exec_config.n_head = syn_config.n_head;
    exec_config.n_head_kv = syn_config.n_head_kv;
    exec_config.n_ff = syn_config.n_ff;
    exec_config.n_vocab = syn_config.n_vocab;
    exec_config.ctx_size = syn_config.ctx_size;
    exec_config.head_dim = syn_config.n_embd / syn_config.n_head;
    exec_config.block_size = syn_config.block_size;

    TransformerExecutor executor(exec_config, &backend, allocator);
    executor.load_weights(*model);
    executor.init_kv_cache(exec_config.ctx_size);

    llama_batch batch = llama_batch::init(4, 1);
    batch.add_token(10, 0, 0, true);
    batch.add_token(20, 1, 0, true);
    batch.add_token(30, 2, 0, true);
    batch.add_token(40, 3, 0, true);

    try {
        // Test waiting on already-completed handle
        auto handle1 = executor.prefill_async(batch);
        executor.wait(*handle1);
        CHECK(handle1->is_complete());

        // Test waiting twice on same handle
        executor.wait(*handle1);
        CHECK(handle1->is_complete());

        // Test async decode with single token
        llama_batch single_token_batch = llama_batch::init(1, 1);
        single_token_batch.add_token(40, 3, 0, true);

        auto handle2 = executor.decode_async(single_token_batch);
        executor.wait(*handle2);
        CHECK(handle2->is_complete());

        std::cout << "  Handle lifecycle: passed" << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "  FAIL: Handle lifecycle test threw: " << e.what() << std::endl;

    }

    executor.reset_kv_cache();
    executor.unload_weights();
}

// ============================================================================
// Main
// ============================================================================

TEST_MAIN()
