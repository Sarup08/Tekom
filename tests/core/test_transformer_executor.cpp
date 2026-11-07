// Coverage:
//   transformer_executor.h | TransformerExecutor | synthetic model creation, prefill/decode, KV cache, RoPE (MHA/GQA/MQA)
// Run: ctest --output-on-failure
#include <iostream>
#include <iomanip>
#include <vector>
#include <cmath>
#include <cstring>
#include <random>
#include <memory>
#include <cassert>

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
// Synthetic Model Creation
// ============================================================================

TEST(synthetic_model_creation) {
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

    CHECK(model != nullptr);
    CHECK(model->n_layer() == 2);
    CHECK(model->n_embd() == 64);
    CHECK(model->n_head() == 4);
    CHECK(model->n_head_kv() == 4);
    CHECK(model->n_ff() == 128);
    CHECK(model->n_vocab() == 1000);

    auto names = model->tensor_names();
    CHECK(names.size() > 0);
    std::cout << "  Tensor count: " << names.size() << std::endl;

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

    CHECK(has_tok_embd);
    CHECK(has_output);
    CHECK(has_blk0_attn_q);
    CHECK(has_blk0_ffn_gate);

    auto* tok_embd = model->get_weight("tok_embeddings.weight");
    CHECK(tok_embd != nullptr);
    if (tok_embd) {
        CHECK(tok_embd->size() == 1000 * 64);
        CHECK(arrays_nonzero(tok_embd->data(), tok_embd->size()));
    }

    auto* output_w = model->get_weight("output.weight");
    CHECK(output_w != nullptr);
    if (output_w) {
        CHECK(output_w->size() == 1000 * 64);
    }
}

// ============================================================================
// Weight Loading into Executor
// ============================================================================

TEST(weight_loading) {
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

    const auto* wd = executor.scheduler(); // Just to ensure executor is valid
    (void)wd;

    llama_batch batch = llama_batch::init(4, 1);
    batch.add_token(10, 0, 0, true);
    batch.add_token(20, 1, 0, true);
    batch.add_token(30, 2, 0, true);
    batch.add_token(40, 3, 0, true);
    Tensor logits = executor.prefill(batch);
    auto shape = logits.shape().dims;
    CHECK(shape.size() == 2);
    if (shape.size() == 2) {
        CHECK(shape[0] == 4);
        CHECK(shape[1] == 1000);
    }
    CHECK(arrays_nonzero(static_cast<float*>(logits.data_ptr()), 4 * 1000));
}

// ============================================================================
// Prefill Execution
// ============================================================================

TEST(prefill_execution) {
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
        Tensor logits = executor.prefill(batch);

        auto shape = logits.shape().dims;
        CHECK(shape.size() == 2);
        if (shape.size() == 2) {
            CHECK(shape[0] == 4);
            CHECK(shape[1] == 1000);
        }

        auto* logits_ptr = static_cast<float*>(logits.data_ptr());
        int64_t total = shape[0] * shape[1];
        CHECK(arrays_nonzero(logits_ptr, total));
        CHECK(array_max_abs(logits_ptr, total) > 0.01f);

        std::cout << "  Logits shape: [" << shape[0] << ", " << shape[1] << "]" << std::endl;
        std::cout << "  Logits mean: " << std::fixed << std::setprecision(6)
                  << array_mean(logits_ptr, total) << std::endl;
        std::cout << "  Logits max_abs: " << array_max_abs(logits_ptr, total) << std::endl;

    } catch (const std::exception& e) {
        CHECK(false);
    }

    executor.reset_kv_cache();
    executor.unload_weights();
}

// ============================================================================
// Decode Execution
// ============================================================================

TEST(decode_execution) {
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

    llama_batch prefill_batch = llama_batch::init(3, 1);
    prefill_batch.add_token(10, 0, 0, false);
    prefill_batch.add_token(20, 1, 0, false);
    prefill_batch.add_token(30, 2, 0, true);
    Tensor prefill_logits = executor.prefill(prefill_batch);

    llama_batch decode_batch = llama_batch::init(1, 1);
    decode_batch.add_token(40, 3, 0, true);

    try {
        Tensor decode_logits = executor.decode(decode_batch);

        auto shape = decode_logits.shape().dims;
        CHECK(shape.size() == 2);
        if (shape.size() == 2) {
            CHECK(shape[0] == 1);
            CHECK(shape[1] == 1000);
        }

        auto* logits_ptr = static_cast<float*>(decode_logits.data_ptr());
        int64_t total = shape[0] * shape[1];
        CHECK(arrays_nonzero(logits_ptr, total));

        std::cout << "  Decode logits shape: [" << shape[0] << ", " << shape[1] << "]" << std::endl;
        std::cout << "  Decode logits[0]=" << logits_ptr[0]
                  << " logits[100]=" << logits_ptr[100]
                  << " logits[500]=" << logits_ptr[500]
                  << " logits[999]=" << logits_ptr[999] << std::endl;

    } catch (const std::exception& e) {
        CHECK(false);
    }

    executor.reset_kv_cache();
    executor.unload_weights();
}

// ============================================================================
// KV Cache Reuse
// ============================================================================

TEST(kv_cache_reuse) {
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

    llama_batch prefill_batch = llama_batch::init(3, 1);
    prefill_batch.add_token(10, 0, 0, false);
    prefill_batch.add_token(20, 1, 0, false);
    prefill_batch.add_token(30, 2, 0, true);
    Tensor prefill_logits = executor.prefill(prefill_batch);

    llama_batch decode_batch1 = llama_batch::init(1, 1);
    decode_batch1.add_token(40, 3, 0, true);
    Tensor decode_logits1 = executor.decode(decode_batch1);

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

    auto* logits1 = static_cast<float*>(decode_logits1.data_ptr());
    auto* logits2 = static_cast<float*>(decode_logits2.data_ptr());

    CHECK(arrays_different(logits1, logits2, 1000, 1e-4f) == false);

    std::cout << "  Decode logits match across runs (deterministic)" << std::endl;

    executor.reset_kv_cache();
    executor.unload_weights();
}

// ============================================================================
// Complete (Prefill + Autoregressive Decode)
// ============================================================================

TEST(complete) {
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

        CHECK(generated.size() == 5);
        for (size_t i = 0; i < generated.size(); ++i) {
            CHECK(generated[i] < 1000);
        }

        std::cout << "  Generated tokens: [";
        for (size_t i = 0; i < generated.size(); ++i) {
            std::cout << generated[i];
            if (i < generated.size() - 1) std::cout << ", ";
        }
        std::cout << "]" << std::endl;

    } catch (const std::exception& e) {
        CHECK(false);
    }

    executor.reset_kv_cache();
    executor.unload_weights();
}

// ============================================================================
// CPU vs GPU Comparison
// ============================================================================

TEST(cpu_gpu_comparison) {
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

            CHECK(arrays_nonzero(cpu_ptr, 3 * 1000));
            std::cout << "  CPU prefill: OK (shape ["
                      << cpu_logits.shape().dims[0] << ", "
                      << cpu_logits.shape().dims[1] << "])" << std::endl;

            llama_batch decode_batch = llama_batch::init(1, 1);
            decode_batch.add_token(40, 3, 0, true);
            Tensor cpu_decode = cpu_executor.decode(decode_batch);
            auto* cpu_dec_ptr = static_cast<float*>(cpu_decode.data_ptr());
            CHECK(arrays_nonzero(cpu_dec_ptr, 1000));
            std::cout << "  CPU decode: OK" << std::endl;

        } catch (const std::exception& e) {
            CHECK(false);
        }

        cpu_executor.reset_kv_cache();
        cpu_executor.unload_weights();
    }

    std::cout << "  GPU backends (CUDA/Metal) not available in this environment." << std::endl;
    std::cout << "  When GPU backends are available, they should produce" << std::endl;
    std::cout << "  numerically close results to CPU (within floating-point tolerance)." << std::endl;
}

// ============================================================================
// Attention Output is Not Placeholder
// ============================================================================

TEST(attention_not_placeholder) {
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

    CHECK(arrays_different(ptr1, ptr2, 2 * 100, 1e-4f));

    std::cout << "  Logits1 mean: " << std::fixed << std::setprecision(6)
              << array_mean(ptr1, 2 * 100) << std::endl;
    std::cout << "  Logits2 mean: " << std::fixed << std::setprecision(6)
              << array_mean(ptr2, 2 * 100) << std::endl;

    executor.reset_kv_cache();
    executor.unload_weights();
}

// ============================================================================
// Dimension Validation
// ============================================================================

TEST(dimension_validation) {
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
        Tensor logits = executor.prefill(batch);
        CHECK(logits.shape().dims.size() == 2);
        CHECK(array_max_abs(static_cast<float*>(logits.data_ptr()), 4 * 1000) > 0.01f);
    } catch (...) {
        CHECK(false);
    }

    llama_batch bad_batch = llama_batch::init(2, 1);
    bad_batch.add_token(10, 0, 0, true);
    bad_batch.add_token(20, 1, 0, true);

    try {
        executor.decode(bad_batch);
        CHECK(false);
    } catch (const std::runtime_error& e) {
        CHECK(e.what() != nullptr && e.what()[0] != '\0');
    }

    executor.reset_kv_cache();
    executor.unload_weights();
}

// ============================================================================
// KV Cache Reset
// ============================================================================

TEST(kv_cache_reset) {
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

    // A freshly-initialized cache has no allocated (used) blocks yet — all
    // blocks start in the free pool. Memory "used" reflects allocated blocks,
    // so it is 0 until a forward pass allocates them.
    CHECK(executor.kv_cache_memory_used() == 0);

    executor.reset_kv_cache();
    CHECK(executor.kv_cache_memory_used() == 0);
    CHECK(!executor.kv_cache_initialized());

    executor.init_kv_cache(exec_config.ctx_size);
    CHECK(executor.kv_cache_memory_used() == 0);

    executor.reset_kv_cache();
    executor.unload_weights();
}

// ============================================================================
// RoPE Prefill (n_tokens=4, n_heads=4, n_kv_heads=4, head_dim=16)
// ============================================================================

TEST(rope_prefill) {
    SyntheticModel::Config syn_config;
    syn_config.n_layer = 1;
    syn_config.n_embd = 64;       // head_dim = 64/4 = 16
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
        Tensor logits = executor.prefill(batch);
        auto shape = logits.shape().dims;
        CHECK(shape.size() == 2);
        if (shape.size() == 2) {
            CHECK(shape[0] == 4);
            CHECK(shape[1] == 1000);
        }
        auto* logits_ptr = static_cast<float*>(logits.data_ptr());
        CHECK(arrays_nonzero(logits_ptr, shape[0] * shape[1]));
        CHECK(array_max_abs(logits_ptr, shape[0] * shape[1]) > 0.01f);
    } catch (const std::exception& e) {
        CHECK(false);
    }

    executor.reset_kv_cache();
    executor.unload_weights();
}

// ============================================================================
// RoPE Single-Token Decode
// ============================================================================

TEST(rope_decode) {
    SyntheticModel::Config syn_config;
    syn_config.n_layer = 1;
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

    llama_batch prefill_batch = llama_batch::init(3, 1);
    prefill_batch.add_token(10, 0, 0, false);
    prefill_batch.add_token(20, 1, 0, false);
    prefill_batch.add_token(30, 2, 0, true);
    executor.prefill(prefill_batch);

    llama_batch decode_batch = llama_batch::init(1, 1);
    decode_batch.add_token(40, 3, 0, true);

    try {
        Tensor logits = executor.decode(decode_batch);
        auto shape = logits.shape().dims;
        CHECK(shape.size() == 2);
        if (shape.size() == 2) {
            CHECK(shape[0] == 1);
            CHECK(shape[1] == 1000);
        }
        auto* logits_ptr = static_cast<float*>(logits.data_ptr());
        CHECK(arrays_nonzero(logits_ptr, shape[0] * shape[1]));
        CHECK(array_max_abs(logits_ptr, shape[0] * shape[1]) > 0.01f);
    } catch (const std::exception& e) {
        CHECK(false);
    }

    executor.reset_kv_cache();
    executor.unload_weights();
}

// ============================================================================
// RoPE GQA (n_heads=4, n_kv_heads=2)
// ============================================================================

TEST(rope_gqa) {
    SyntheticModel::Config syn_config;
    syn_config.n_layer = 1;
    syn_config.n_embd = 64;
    syn_config.n_head = 4;
    syn_config.n_head_kv = 2;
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
        Tensor logits = executor.prefill(batch);
        auto shape = logits.shape().dims;
        CHECK(shape.size() == 2);
        if (shape.size() == 2) {
            CHECK(shape[0] == 4);
            CHECK(shape[1] == 1000);
        }
        auto* logits_ptr = static_cast<float*>(logits.data_ptr());
        CHECK(arrays_nonzero(logits_ptr, shape[0] * shape[1]));
        CHECK(array_max_abs(logits_ptr, shape[0] * shape[1]) > 0.01f);
    } catch (const std::exception& e) {
        CHECK(false);
    }

    executor.reset_kv_cache();
    executor.unload_weights();
}

// ============================================================================
// RoPE MQA (n_heads=4, n_kv_heads=1)
// ============================================================================

TEST(rope_mqa) {
    SyntheticModel::Config syn_config;
    syn_config.n_layer = 1;
    syn_config.n_embd = 64;
    syn_config.n_head = 4;
    syn_config.n_head_kv = 1;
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
        Tensor logits = executor.prefill(batch);
        auto shape = logits.shape().dims;
        CHECK(shape.size() == 2);
        if (shape.size() == 2) {
            CHECK(shape[0] == 4);
            CHECK(shape[1] == 1000);
        }
        auto* logits_ptr = static_cast<float*>(logits.data_ptr());
        CHECK(arrays_nonzero(logits_ptr, shape[0] * shape[1]));
        CHECK(array_max_abs(logits_ptr, shape[0] * shape[1]) > 0.01f);
    } catch (const std::exception& e) {
        CHECK(false);
    }

    executor.reset_kv_cache();
    executor.unload_weights();
}

// ============================================================================
// RoPE Non-Zero Positions (positions={10,11,12,13})
// ============================================================================

TEST(rope_nonzero_positions) {
    SyntheticModel::Config syn_config;
    syn_config.n_layer = 1;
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

    llama_batch batch_nonzero = llama_batch::init(4, 1);
    batch_nonzero.add_token(10, 10, 0, true);
    batch_nonzero.add_token(20, 11, 0, true);
    batch_nonzero.add_token(30, 12, 0, true);
    batch_nonzero.add_token(40, 13, 0, true);

    llama_batch batch_zero = llama_batch::init(4, 1);
    batch_zero.add_token(10, 0, 0, true);
    batch_zero.add_token(20, 1, 0, true);
    batch_zero.add_token(30, 2, 0, true);
    batch_zero.add_token(40, 3, 0, true);

    try {
        Tensor logits_nonzero = executor.prefill(batch_nonzero);
        executor.reset_kv_cache();
        executor.init_kv_cache(exec_config.ctx_size);
        Tensor logits_zero = executor.prefill(batch_zero);

        auto* ptr_nonzero = static_cast<float*>(logits_nonzero.data_ptr());
        auto* ptr_zero = static_cast<float*>(logits_zero.data_ptr());
        int64_t total = 4 * 1000;

        CHECK(arrays_different(ptr_nonzero, ptr_zero, total, 1e-4f));
        CHECK(arrays_nonzero(ptr_nonzero, total));
        CHECK(arrays_nonzero(ptr_zero, total));
    } catch (const std::exception& e) {
        CHECK(false);
    }

    executor.reset_kv_cache();
    executor.unload_weights();
}

// ============================================================================
// RoPE Multi-Layer (2 layers)
// ============================================================================

TEST(rope_multi_layer) {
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
        Tensor logits = executor.prefill(batch);
        auto shape = logits.shape().dims;
        CHECK(shape.size() == 2);
        if (shape.size() == 2) {
            CHECK(shape[0] == 4);
            CHECK(shape[1] == 1000);
        }
        auto* logits_ptr = static_cast<float*>(logits.data_ptr());
        CHECK(arrays_nonzero(logits_ptr, shape[0] * shape[1]));
        CHECK(array_max_abs(logits_ptr, shape[0] * shape[1]) > 0.01f);
    } catch (const std::exception& e) {
        CHECK(false);
    }

    executor.reset_kv_cache();
    executor.unload_weights();
}

// ============================================================================
// RoPE Numerical Validation
// ============================================================================

TEST(rope_numerical) {
    // Locks in the RoPE convention TransformerExecutor::apply_rope must use —
    // llama.cpp's "normal RoPE" for LLM_ARCH_LLAMA/MINICPM: consecutive
    // dimension pairs (2d, 2d+1), rotated by pos * base^(-2d/head_dim).
    // The HF-style rotate_half pairing (d, d+head_dim/2) is a different
    // rotation: on MiniCPM5-1B it kept the single-key (pos-0) row exact
    // while corrupting every multi-key score (" Paris" rank ~28k).
    const int64_t n_tokens = 4;
    const int64_t n_heads = 4;
    const int64_t n_kv_heads = 2;
    const int64_t head_dim = 16;
    const float freq_base = 10000.0f;
    const std::vector<int32_t> positions = {0, 1, 2, 3};

    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> q_data(n_tokens * n_heads * head_dim);
    std::vector<float> k_data(n_tokens * n_kv_heads * head_dim);
    for (auto& x : q_data) x = dist(rng);
    for (auto& x : k_data) x = dist(rng);

    // Hand-computed reference: consecutive-pair rotation per head.
    auto rotate_ref = [&positions, freq_base](
                          std::vector<float>& data, int64_t n_heads_local) {
        for (int64_t t = 0; t < n_tokens; ++t)
            for (int64_t h = 0; h < n_heads_local; ++h) {
                float* head =
                    &data[static_cast<size_t>(t * n_heads_local + h) * head_dim];
                for (int64_t d = 0; d < head_dim / 2; ++d) {
                    float angle =
                        static_cast<float>(positions[static_cast<size_t>(t)]) *
                        std::pow(freq_base,
                                 -2.0f * static_cast<float>(d) /
                                     static_cast<float>(head_dim));
                    float c = std::cos(angle);
                    float s = std::sin(angle);
                    float x0 = head[2 * d], x1 = head[2 * d + 1];
                    head[2 * d] = x0 * c - x1 * s;
                    head[2 * d + 1] = x1 * c + x0 * s;
                }
            }
    };
    std::vector<float> q_ref = q_data, k_ref = k_data;
    rotate_ref(q_ref, n_heads);
    rotate_ref(k_ref, n_kv_heads);

    TransformerExecutorConfig exec_config;
    exec_config.n_layer = 1;
    exec_config.n_embd = 64;
    exec_config.n_head = n_heads;
    exec_config.n_head_kv = n_kv_heads;
    exec_config.n_ff = 128;
    exec_config.n_vocab = 1000;
    exec_config.ctx_size = 256;
    exec_config.head_dim = head_dim;
    exec_config.block_size = 8;
    exec_config.rope_freq_base = freq_base;

    auto allocator = std::make_shared<CpuMemoryAllocator>();
    CpuBackend backend;
    TransformerExecutor executor(exec_config, &backend, allocator);

    auto make_tensor = [&](std::vector<float>& src, int64_t n_heads_local) {
        float* buf = static_cast<float*>(std::malloc(src.size() * sizeof(float)));
        std::memcpy(buf, src.data(), src.size() * sizeof(float));
        return Tensor(Shape{n_tokens, n_heads_local, head_dim}, DType::FLOAT32,
                      std::make_shared<Buffer>(buf, src.size() * sizeof(float),
                                               "cpu:0", allocator));
    };
    Tensor q = make_tensor(q_data, n_heads);
    Tensor k = make_tensor(k_data, n_kv_heads);

    executor.apply_rope(q, k, positions, n_tokens);

    const float* q_out = static_cast<const float*>(q.data_ptr());
    const float* k_out = static_cast<const float*>(k.data_ptr());
    bool q_ok = true, k_ok = true;
    for (size_t i = 0; i < q_data.size(); ++i)
        q_ok = q_ok && std::abs(q_out[i] - q_ref[i]) < 1e-5f;
    for (size_t i = 0; i < k_data.size(); ++i)
        k_ok = k_ok && std::abs(k_out[i] - k_ref[i]) < 1e-5f;
    CHECK(q_ok);
    CHECK(k_ok);
}

// ============================================================================
// Flash Attention Layout Contract
// ============================================================================

TEST(flash_attention_token_major_contract) {
    // The CPU reference (dispatch_flash_attention in cpu_backend.h) is the
    // normative flash-attention layout: Q/Out token-major
    // [batch, seq_q, n_heads, head_dim], K/V token-major
    // [batch, seq_k, n_kv_heads, head_dim]. A kernel assuming the head-major
    // [batch, heads, seq, dim] variant matches this only at seq_q==1 &&
    // seq_k==1, so this test runs seq_q=2 / seq_k=3 with a hand-computed
    // reference and fails on any layout regression. (The Metal
    // flash_attention_v2 kernel had exactly this bug — fixed 2026-11-01 —
    // and no test covered the contract before.)
    CpuBackend backend;

    const int64_t seq_q = 2;
    const int64_t seq_k = 3;
    const int64_t n_heads = 4;
    const int64_t n_kv_heads = 2;  // GQA: kvh = h * n_kv_heads / n_heads
    const int64_t head_dim = 4;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    std::vector<float> q(seq_q * n_heads * head_dim);
    std::vector<float> k(seq_k * n_kv_heads * head_dim);
    std::vector<float> v(seq_k * n_kv_heads * head_dim);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto& x : q) x = dist(rng);
    for (auto& x : k) x = dist(rng);
    for (auto& x : v) x = dist(rng);

    // Decode-shaped call: two new query tokens against a 3-key cache.
    const std::vector<int32_t> positions = {0, 1, 2};
    std::vector<float> out(seq_q * n_heads * head_dim, 0.0f);
    backend.dispatch_flash_attention(
        q.data(), k.data(), v.data(), out.data(),
        1, n_heads, n_kv_heads, seq_q, seq_k, head_dim, scale, true,
        positions.data());

    // Hand reference mirroring the documented contract: query i's position is
    // positions[seq_k - seq_q + i] (positions spans the full kv range); a key
    // is visible iff positions[j] <= q_pos.
    for (int64_t i = 0; i < seq_q; ++i) {
        const int32_t q_pos = positions[static_cast<size_t>(seq_k - seq_q + i)];
        for (int64_t h = 0; h < n_heads; ++h) {
            const int64_t kvh = (h * n_kv_heads) / n_heads;
            const float* q_row = &q[static_cast<size_t>((i * n_heads + h) * head_dim)];
            auto score = [&](int64_t j) {
                const float* k_row =
                    &k[static_cast<size_t>((j * n_kv_heads + kvh) * head_dim)];
                float s = 0.0f;
                for (int64_t dd = 0; dd < head_dim; ++dd)
                    s += q_row[dd] * k_row[dd];
                return s * scale;
            };
            float max_val = -1e30f;
            for (int64_t j = 0; j < seq_k; ++j)
                if (positions[static_cast<size_t>(j)] <= q_pos)
                    max_val = std::max(max_val, score(j));
            float sum = 0.0f;
            for (int64_t j = 0; j < seq_k; ++j)
                if (positions[static_cast<size_t>(j)] <= q_pos)
                    sum += std::exp(score(j) - max_val);
            for (int64_t d = 0; d < head_dim; ++d) {
                float acc = 0.0f;
                for (int64_t j = 0; j < seq_k; ++j) {
                    if (positions[static_cast<size_t>(j)] > q_pos) continue;
                    const float* v_row =
                        &v[static_cast<size_t>((j * n_kv_heads + kvh) * head_dim)];
                    acc += std::exp(score(j) - max_val) / sum * v_row[d];
                }
                float got = out[static_cast<size_t>((i * n_heads + h) * head_dim + d)];
                CHECK(std::abs(got - acc) < 1e-4f);
            }
        }
    }
}

TEST_MAIN();
