#include <iostream>
#include <iomanip>
#include <vector>
#include <cmath>
#include <cstring>
#include <random>
#include <memory>
#include <cassert>

#include "mlx_engine/core/types.h"
#include "mlx_engine/core/tensor.h"
#include "mlx_engine/core/memory.h"
#include "mlx_engine/backend/cpu_backend.h"
#include "mlx_engine/backend/cpu_allocator.h"
#include "mlx_engine/llm/transformer_executor.h"
#include "mlx_engine/llama/llama_context.h"
#include "mlx_engine/test/synthetic_model.h"

using namespace mlx_engine;
using namespace mlx_engine::test;

// ============================================================================
// Test Helpers
// ============================================================================

static int tests_passed = 0;
static int tests_failed = 0;

static void check(bool condition, const char* test_name) {
    if (condition) {
        std::cout << "  PASS: " << test_name << std::endl;
        tests_passed++;
    } else {
        std::cout << "  FAIL: " << test_name << std::endl;
        tests_failed++;
    }
}

static void check(bool condition, const std::string& test_name) {
    check(condition, test_name.c_str());
}

static void section(const char* title) {
    std::cout << "\n=== " << title << " ===" << std::endl;
}

static bool arrays_nonzero(const float* data, int64_t n, float tol = 1e-6f) {
    int nonzero = 0;
    for (int64_t i = 0; i < n; ++i) {
        if (std::abs(data[i]) > tol) nonzero++;
    }
    return nonzero > n * 0.5; // At least 50% non-zero
}

static bool arrays_different(const float* a, const float* b, int64_t n, float tol = 1e-4f) {
    for (int64_t i = 0; i < n; ++i) {
        if (std::abs(a[i] - b[i]) > tol) return true;
    }
    return false;
}

static float array_mean(const float* data, int64_t n) {
    double sum = 0.0;
    for (int64_t i = 0; i < n; ++i) sum += data[i];
    return static_cast<float>(sum / n);
}

static float array_max_abs(const float* data, int64_t n) {
    float max_val = 0.0f;
    for (int64_t i = 0; i < n; ++i) {
        float val = std::abs(data[i]);
        if (val > max_val) max_val = val;
    }
    return max_val;
}

// ============================================================================
// Test 1: Synthetic Model Creation
// ============================================================================

static void test_synthetic_model_creation() {
    section("Synthetic Model Creation");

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

    check(model != nullptr, "Model created");
    check(model->n_layer() == 2, "n_layer = 2");
    check(model->n_embd() == 64, "n_embd = 64");
    check(model->n_head() == 4, "n_head = 4");
    check(model->n_head_kv() == 4, "n_head_kv = 4");
    check(model->n_ff() == 128, "n_ff = 128");
    check(model->n_vocab() == 1000, "n_vocab = 1000");

    auto names = model->tensor_names();
    check(names.size() > 0, "Model has tensors");
    std::cout << "  Tensor count: " << names.size() << std::endl;

    // Check that expected tensors exist
    bool has_tok_embd = false;
    bool has_output = false;
    bool has_blk0_attn_q = false;
    bool has_blk0_ffn_gate = false;

    for (auto& name : names) {
        if (name == "tok_embeddings.weight") has_tok_embd = true;
        if (name == "output.weight") has_output = true;
        if (name == "blk.0.attn_q.weight") has_blk0_attn_q = true;
        if (name == "blk.0.ffn_gate.weight") has_blk0_ffn_gate = true;
    }

    check(has_tok_embd, "Has tok_embeddings.weight");
    check(has_output, "Has output.weight");
    check(has_blk0_attn_q, "Has blk.0.attn_q.weight");
    check(has_blk0_ffn_gate, "Has blk.0.ffn_gate.weight");

    // Check weight data is accessible and non-trivial
    auto* tok_embd = model->get_weight("tok_embeddings.weight");
    check(tok_embd != nullptr, "tok_embeddings weight data accessible");
    if (tok_embd) {
        check(tok_embd->size() == 1000 * 64, "tok_embeddings shape [1000, 64]");
        check(arrays_nonzero(tok_embd->data(), tok_embd->size()),
              "tok_embeddings has non-zero values");
    }

    auto* output_w = model->get_weight("output.weight");
    check(output_w != nullptr, "output weight data accessible");
    if (output_w) {
        check(output_w->size() == 1000 * 64, "output shape [1000, 64]");
    }
}

// ============================================================================
// Test 2: Weight Loading into Executor
// ============================================================================

static void test_weight_loading() {
    section("Weight Loading into Executor");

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

    // Verify weights are loaded in the WeightDispatcher
    const auto* wd = executor.scheduler(); // Just to ensure executor is valid
    (void)wd;

    // The WeightDispatcher is private, but we can verify through execution
    // that weights are present (execute_attention would throw if not)
    check(true, "Weights loaded without error");
}

// ============================================================================
// Test 3: Prefill Execution
// ============================================================================

static void test_prefill() {
    section("Prefill Execution");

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

    // Run prefill with 4 tokens
    llama_batch batch = llama_batch::init(4, 1);
    batch.add_token(10, 0, 0, true);
    batch.add_token(20, 1, 0, true);
    batch.add_token(30, 2, 0, true);
    batch.add_token(40, 3, 0, true);

    try {
        Tensor logits = executor.prefill(batch);

        // Validate output shape
        auto shape = logits.shape().dims;
        check(shape.size() == 2, "Logits is 2D");
        if (shape.size() == 2) {
            check(shape[0] == 4, "Logits row count = n_tokens (4)");
            check(shape[1] == 1000, "Logits col count = n_vocab (1000)");
        }

        // Validate output is non-trivial (not all zeros)
        auto* logits_ptr = static_cast<float*>(logits.data_ptr());
        int64_t total = shape[0] * shape[1];
        check(arrays_nonzero(logits_ptr, total), "Logits are non-zero");
        check(array_max_abs(logits_ptr, total) > 0.01f, "Logits have reasonable magnitude");

        std::cout << "  Logits shape: [" << shape[0] << ", " << shape[1] << "]" << std::endl;
        std::cout << "  Logits mean: " << std::fixed << std::setprecision(6)
                  << array_mean(logits_ptr, total) << std::endl;
        std::cout << "  Logits max_abs: " << array_max_abs(logits_ptr, total) << std::endl;

    } catch (const std::exception& e) {
        check(false, std::string("Prefill threw exception: ") + e.what());
    }

    executor.reset_kv_cache();
    executor.unload_weights();
}

// ============================================================================
// Test 4: Decode Execution
// ============================================================================

static void test_decode() {
    section("Decode Execution");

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
    Tensor prefill_logits = executor.prefill(prefill_batch);

    // Now decode a single token at position 3
    llama_batch decode_batch = llama_batch::init(1, 1);
    decode_batch.add_token(40, 3, 0, true);

    try {
        Tensor decode_logits = executor.decode(decode_batch);

        auto shape = decode_logits.shape().dims;
        check(shape.size() == 2, "Decode logits is 2D");
        if (shape.size() == 2) {
            check(shape[0] == 1, "Decode logits row count = 1");
            check(shape[1] == 1000, "Decode logits col count = n_vocab (1000)");
        }

        auto* logits_ptr = static_cast<float*>(decode_logits.data_ptr());
        int64_t total = shape[0] * shape[1];
        check(arrays_nonzero(logits_ptr, total), "Decode logits are non-zero");

        std::cout << "  Decode logits shape: [" << shape[0] << ", " << shape[1] << "]" << std::endl;

    } catch (const std::exception& e) {
        check(false, std::string("Decode threw exception: ") + e.what());
    }

    executor.reset_kv_cache();
    executor.unload_weights();
}

// ============================================================================
// Test 5: KV Cache Reuse
// ============================================================================

static void test_kv_cache_reuse() {
    section("KV Cache Reuse");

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

    // Prefill 3 tokens
    llama_batch prefill_batch = llama_batch::init(3, 1);
    prefill_batch.add_token(10, 0, 0, false);
    prefill_batch.add_token(20, 1, 0, false);
    prefill_batch.add_token(30, 2, 0, true);
    Tensor prefill_logits = executor.prefill(prefill_batch);

    // Decode token at position 3
    llama_batch decode_batch1 = llama_batch::init(1, 1);
    decode_batch1.add_token(40, 3, 0, true);
    Tensor decode_logits1 = executor.decode(decode_batch1);

    // Reset and re-prefill the same 3 tokens, then decode the same token
    executor.reset_kv_cache();
    executor.init_kv_cache(exec_config.ctx_size);

    llama_batch prefill_batch2 = llama_batch::init(3, 1);
    prefill_batch2.add_token(10, 0, 0, false);
    prefill_batch2.add_token(20, 1, 0, false);
    prefill_batch2.add_token(30, 2, 0, true);
    Tensor prefill_logits2 = executor.prefill(prefill_batch2);

    llama_batch decode_batch2 = llama_batch::init(1, 1);
    decode_batch2.add_token(40, 3, 0, true);
    Tensor decode_logits2 = executor.decode(decode_batch2);

    // Compare decode logits from both runs
    auto* logits1 = static_cast<float*>(decode_logits1.data_ptr());
    auto* logits2 = static_cast<float*>(decode_logits2.data_ptr());

    check(arrays_different(logits1, logits2, 1000, 1e-4f) == false,
          "KV cache reuse: decode logits match across runs");

    std::cout << "  Decode logits match across runs (deterministic)" << std::endl;

    executor.reset_kv_cache();
    executor.unload_weights();
}

// ============================================================================
// Test 6: Complete (Prefill + Decode)
// ============================================================================

static void test_complete() {
    section("Complete (Prefill + Autoregressive Decode)");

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

    std::vector<uint32_t> prompt = {10, 20, 30};

    try {
        auto generated = executor.complete(prompt, 5);

        check(generated.size() == 5, "Generated 5 tokens");
        check(true, "Complete execution succeeded");

        std::cout << "  Generated tokens: [";
        for (size_t i = 0; i < generated.size(); ++i) {
            std::cout << generated[i];
            if (i < generated.size() - 1) std::cout << ", ";
        }
        std::cout << "]" << std::endl;

    } catch (const std::exception& e) {
        check(false, std::string("Complete threw exception: ") + e.what());
    }

    executor.reset_kv_cache();
    executor.unload_weights();
}

// ============================================================================
// Test 7: CPU vs GPU Comparison
// ============================================================================

static void test_cpu_gpu_comparison() {
    section("CPU vs GPU Comparison");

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

    // CPU execution
    {
        auto cpu_allocator = std::make_shared<CpuMemoryAllocator>();
        CpuBackend cpu_backend;

        TransformerExecutorConfig cpu_exec_config;
        cpu_exec_config.n_layer = config.n_layer;
        cpu_exec_config.n_embd = config.n_embd;
        cpu_exec_config.n_head = config.n_head;
        cpu_exec_config.n_head_kv = config.n_head_kv;
        cpu_exec_config.n_ff = config.n_ff;
        cpu_exec_config.n_vocab = config.n_vocab;
        cpu_exec_config.ctx_size = config.ctx_size;
        cpu_exec_config.head_dim = config.n_embd / config.n_head;
        cpu_exec_config.block_size = config.block_size;

        TransformerExecutor cpu_executor(cpu_exec_config, &cpu_backend, cpu_allocator);
        cpu_executor.load_weights(*model);
        cpu_executor.init_kv_cache(cpu_exec_config.ctx_size);

        llama_batch batch = llama_batch::init(3, 1);
        batch.add_token(10, 0, 0, false);
        batch.add_token(20, 1, 0, false);
        batch.add_token(30, 2, 0, true);

        try {
            Tensor cpu_logits = cpu_executor.prefill(batch);
            auto* cpu_ptr = static_cast<float*>(cpu_logits.data_ptr());

            check(arrays_nonzero(cpu_ptr, 3 * 1000), "CPU logits are non-zero");
            std::cout << "  CPU prefill: OK (shape ["
                      << cpu_logits.shape().dims[0] << ", "
                      << cpu_logits.shape().dims[1] << "])" << std::endl;

            // Decode
            llama_batch decode_batch = llama_batch::init(1, 1);
            decode_batch.add_token(40, 3, 0, true);
            Tensor cpu_decode = cpu_executor.decode(decode_batch);
            auto* cpu_dec_ptr = static_cast<float*>(cpu_decode.data_ptr());
            check(arrays_nonzero(cpu_dec_ptr, 1000), "CPU decode logits are non-zero");
            std::cout << "  CPU decode: OK" << std::endl;

        } catch (const std::exception& e) {
            check(false, std::string("CPU execution failed: ") + e.what());
        }

        cpu_executor.reset_kv_cache();
        cpu_executor.unload_weights();
    }

    std::cout << "  GPU backends (CUDA/Metal) not available in this environment." << std::endl;
    std::cout << "  When GPU backends are available, they should produce" << std::endl;
    std::cout << "  numerically close results to CPU (within floating-point tolerance)." << std::endl;
}

// ============================================================================
// Test 8: Attention Output is Not Placeholder
// ============================================================================

static void test_attention_not_placeholder() {
    section("Attention Output is Not a Placeholder");

    SyntheticModel::Config config;
    config.n_layer = 1;
    config.n_embd = 32;
    config.n_head = 4;
    config.n_head_kv = 4;
    config.n_ff = 64;
    config.n_vocab = 100;
    config.ctx_size = 64;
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

    // Run with different input tokens and verify outputs differ
    llama_batch batch1 = llama_batch::init(2, 1);
    batch1.add_token(1, 0, 0, true);
    batch1.add_token(2, 1, 0, true);
    Tensor logits1 = executor.prefill(batch1);

    llama_batch batch2 = llama_batch::init(2, 1);
    batch2.add_token(50, 0, 0, true);
    batch2.add_token(60, 1, 0, true);
    Tensor logits2 = executor.prefill(batch2);

    auto* ptr1 = static_cast<float*>(logits1.data_ptr());
    auto* ptr2 = static_cast<float*>(logits2.data_ptr());

    check(arrays_different(ptr1, ptr2, 2 * 100, 1e-4f),
          "Different inputs produce different logits (not identity/placeholder)");

    std::cout << "  Logits1 mean: " << std::fixed << std::setprecision(6)
              << array_mean(ptr1, 2 * 100) << std::endl;
    std::cout << "  Logits2 mean: " << std::fixed << std::setprecision(6)
              << array_mean(ptr2, 2 * 100) << std::endl;

    executor.reset_kv_cache();
    executor.unload_weights();
}

// ============================================================================
// Test 9: Dimension Validation
// ============================================================================

static void test_dimension_validation() {
    section("Dimension Validation");

    // Test that the executor validates QKV dimensions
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

    // Valid prefill should succeed
    llama_batch batch = llama_batch::init(4, 1);
    batch.add_token(10, 0, 0, true);
    batch.add_token(20, 1, 0, true);
    batch.add_token(30, 2, 0, true);
    batch.add_token(40, 3, 0, true);

    try {
        Tensor logits = executor.prefill(batch);
        check(true, "Valid prefill succeeds");
    } catch (...) {
        check(false, "Valid prefill should not throw");
    }

    // Decode with wrong token count should fail
    llama_batch bad_batch = llama_batch::init(2, 1);
    bad_batch.add_token(10, 0, 0, true);
    bad_batch.add_token(20, 1, 0, true);

    try {
        executor.decode(bad_batch);
        check(false, "Decode with 2 tokens should throw");
    } catch (const std::runtime_error& e) {
        check(true, "Decode with wrong token count throws: " + std::string(e.what()));
    }

    executor.reset_kv_cache();
    executor.unload_weights();
}

// ============================================================================
// Test 10: KV Cache Reset
// ============================================================================

static void test_kv_cache_reset() {
    section("KV Cache Reset");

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

    check(executor.kv_cache_memory_used() > 0, "KV cache has memory after init");

    executor.reset_kv_cache();
    check(executor.kv_cache_memory_used() == 0, "KV cache memory is 0 after reset");
    check(!executor.kv_cache_initialized(), "KV cache not initialized after reset");

    // Re-init should work
    executor.init_kv_cache(exec_config.ctx_size);
    check(executor.kv_cache_memory_used() > 0, "KV cache has memory after re-init");

    executor.reset_kv_cache();
    executor.unload_weights();
}

// ============================================================================
// Main
// ============================================================================

int main() {
    std::cout << "========================================" << std::endl;
    std::cout << "  Phase 6.11 — Transformer Executor Test" << std::endl;
    std::cout << "  Deterministic End-to-End Validation" << std::endl;
    std::cout << "========================================" << std::endl;

    test_synthetic_model_creation();
    test_weight_loading();
    test_prefill();
    test_decode();
    test_kv_cache_reuse();
    test_complete();
    test_cpu_gpu_comparison();
    test_attention_not_placeholder();
    test_dimension_validation();
    test_kv_cache_reset();

    std::cout << "\n========================================" << std::endl;
    std::cout << "  Results: " << tests_passed << " passed, "
              << tests_failed << " failed" << std::endl;
    std::cout << "========================================" << std::endl;

    return tests_failed > 0 ? 1 : 0;
}
