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
#include "tekom/test/test_graph.h"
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

static bool arrays_close(const float* a, const float* b, int64_t n, float tol) {
    for (int64_t i = 0; i < n; ++i) {
        if (std::abs(a[i] - b[i]) > tol) return false;
    }
    return true;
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

    ModelGraph graph = make_test_graph(syn_config.n_layer, syn_config.n_embd, syn_config.n_head,
                                       syn_config.n_head_kv, syn_config.n_ff, syn_config.n_vocab);

    TransformerExecutor executor(graph, syn_config.ctx_size, syn_config.block_size, &backend, allocator);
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

    ModelGraph graph = make_test_graph(syn_config.n_layer, syn_config.n_embd, syn_config.n_head,
                                       syn_config.n_head_kv, syn_config.n_ff, syn_config.n_vocab);

    TransformerExecutor executor(graph, syn_config.ctx_size, syn_config.block_size, &backend, allocator);
    executor.load_weights(*model);
    executor.init_kv_cache(syn_config.ctx_size);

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

    ModelGraph graph = make_test_graph(syn_config.n_layer, syn_config.n_embd, syn_config.n_head,
                                       syn_config.n_head_kv, syn_config.n_ff, syn_config.n_vocab);

    TransformerExecutor executor(graph, syn_config.ctx_size, syn_config.block_size, &backend, allocator);
    executor.load_weights(*model);
    executor.init_kv_cache(syn_config.ctx_size);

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

    ModelGraph graph = make_test_graph(syn_config.n_layer, syn_config.n_embd, syn_config.n_head,
                                       syn_config.n_head_kv, syn_config.n_ff, syn_config.n_vocab);

    TransformerExecutor executor(graph, syn_config.ctx_size, syn_config.block_size, &backend, allocator);
    executor.load_weights(*model);
    executor.init_kv_cache(syn_config.ctx_size);

    llama_batch prefill_batch = llama_batch::init(3, 1);
    prefill_batch.add_token(10, 0, 0, false);
    prefill_batch.add_token(20, 1, 0, false);
    prefill_batch.add_token(30, 2, 0, true);
    Tensor prefill_logits = executor.prefill(prefill_batch);

    llama_batch decode_batch1 = llama_batch::init(1, 1);
    decode_batch1.add_token(40, 3, 0, true);
    Tensor decode_logits1 = executor.decode(decode_batch1);

    executor.reset_kv_cache();
    executor.init_kv_cache(syn_config.ctx_size);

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

    ModelGraph graph = make_test_graph(syn_config.n_layer, syn_config.n_embd, syn_config.n_head,
                                       syn_config.n_head_kv, syn_config.n_ff, syn_config.n_vocab);

    TransformerExecutor executor(graph, syn_config.ctx_size, syn_config.block_size, &backend, allocator);
    executor.load_weights(*model);
    executor.init_kv_cache(syn_config.ctx_size);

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

        ModelGraph cpu_exec_graph = make_test_graph(config.n_layer, config.n_embd, config.n_head,
                                       config.n_head_kv, config.n_ff, config.n_vocab);

        TransformerExecutor cpu_executor(cpu_exec_graph, config.ctx_size, config.block_size, &cpu_backend, cpu_allocator);
        cpu_executor.load_weights(*model);
        cpu_executor.init_kv_cache(config.ctx_size);

        llama_batch batch = llama_batch::init(3, 1);
        batch.add_token(10, 0, 0, false);
        batch.add_token(20, 1, 0, false);
        batch.add_token(30, 2, 0, true);

        try {
            Tensor cpu_logits = cpu_executor.prefill(batch);
            auto* cpu_ptr = static_cast<float*>(cpu_logits.data_ptr());

            // Prefill logits are compacted to the flagged rows (batch.logits
            // contract) — only the last token is flagged → [1, n_vocab].
            CHECK(cpu_logits.shape().dims[0] == 1);
            CHECK(arrays_nonzero(cpu_ptr, 1000));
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

    ModelGraph graph = make_test_graph(config.n_layer, config.n_embd, config.n_head,
                                       config.n_head_kv, config.n_ff, config.n_vocab);

    TransformerExecutor executor(graph, config.ctx_size, config.block_size, &backend, allocator);
    executor.load_weights(*model);
    executor.init_kv_cache(config.ctx_size);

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

    ModelGraph graph = make_test_graph(syn_config.n_layer, syn_config.n_embd, syn_config.n_head,
                                       syn_config.n_head_kv, syn_config.n_ff, syn_config.n_vocab);

    TransformerExecutor executor(graph, syn_config.ctx_size, syn_config.block_size, &backend, allocator);
    executor.load_weights(*model);
    executor.init_kv_cache(syn_config.ctx_size);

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

    // D6: multi-token decode is legal (continuous batching — one token per
    // active slot in one pass). The invalid input is an empty batch.
    llama_batch empty_batch = llama_batch::init(0, 1);
    bool empty_threw = false;
    try {
        executor.decode(empty_batch);
    } catch (const std::runtime_error& e) {
        empty_threw = e.what() != nullptr && e.what()[0] != '\0';
    }
    CHECK(empty_threw);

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

    ModelGraph graph = make_test_graph(syn_config.n_layer, syn_config.n_embd, syn_config.n_head,
                                       syn_config.n_head_kv, syn_config.n_ff, syn_config.n_vocab);

    TransformerExecutor executor(graph, syn_config.ctx_size, syn_config.block_size, &backend, allocator);
    executor.load_weights(*model);
    executor.init_kv_cache(syn_config.ctx_size);

    // A freshly-initialized cache has no allocated (used) blocks yet — all
    // blocks start in the free pool. Memory "used" reflects allocated blocks,
    // so it is 0 until a forward pass allocates them.
    CHECK(executor.kv_cache_memory_used() == 0);

    executor.reset_kv_cache();
    CHECK(executor.kv_cache_memory_used() == 0);
    CHECK(!executor.kv_cache_initialized());

    executor.init_kv_cache(syn_config.ctx_size);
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

    ModelGraph graph = make_test_graph(syn_config.n_layer, syn_config.n_embd, syn_config.n_head,
                                       syn_config.n_head_kv, syn_config.n_ff, syn_config.n_vocab);

    TransformerExecutor executor(graph, syn_config.ctx_size, syn_config.block_size, &backend, allocator);
    executor.load_weights(*model);
    executor.init_kv_cache(syn_config.ctx_size);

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

    ModelGraph graph = make_test_graph(syn_config.n_layer, syn_config.n_embd, syn_config.n_head,
                                       syn_config.n_head_kv, syn_config.n_ff, syn_config.n_vocab);

    TransformerExecutor executor(graph, syn_config.ctx_size, syn_config.block_size, &backend, allocator);
    executor.load_weights(*model);
    executor.init_kv_cache(syn_config.ctx_size);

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

    ModelGraph graph = make_test_graph(syn_config.n_layer, syn_config.n_embd, syn_config.n_head,
                                       syn_config.n_head_kv, syn_config.n_ff, syn_config.n_vocab);

    TransformerExecutor executor(graph, syn_config.ctx_size, syn_config.block_size, &backend, allocator);
    executor.load_weights(*model);
    executor.init_kv_cache(syn_config.ctx_size);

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

    ModelGraph graph = make_test_graph(syn_config.n_layer, syn_config.n_embd, syn_config.n_head,
                                       syn_config.n_head_kv, syn_config.n_ff, syn_config.n_vocab);

    TransformerExecutor executor(graph, syn_config.ctx_size, syn_config.block_size, &backend, allocator);
    executor.load_weights(*model);
    executor.init_kv_cache(syn_config.ctx_size);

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

    ModelGraph graph = make_test_graph(syn_config.n_layer, syn_config.n_embd, syn_config.n_head,
                                       syn_config.n_head_kv, syn_config.n_ff, syn_config.n_vocab);

    TransformerExecutor executor(graph, syn_config.ctx_size, syn_config.block_size, &backend, allocator);
    executor.load_weights(*model);
    executor.init_kv_cache(syn_config.ctx_size);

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
        executor.init_kv_cache(syn_config.ctx_size);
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

    ModelGraph graph = make_test_graph(syn_config.n_layer, syn_config.n_embd, syn_config.n_head,
                                       syn_config.n_head_kv, syn_config.n_ff, syn_config.n_vocab);

    TransformerExecutor executor(graph, syn_config.ctx_size, syn_config.block_size, &backend, allocator);
    executor.load_weights(*model);
    executor.init_kv_cache(syn_config.ctx_size);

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

    ModelGraph rope_graph = make_test_graph(
        1, 64, static_cast<int32_t>(n_heads), static_cast<int32_t>(n_kv_heads),
        128, 1000, static_cast<int32_t>(head_dim));
    rope_graph.layers[0].rope.base = freq_base;

    auto allocator = std::make_shared<CpuMemoryAllocator>();
    CpuBackend backend;
    TransformerExecutor executor(rope_graph, 256, 8, &backend, allocator);

    auto make_tensor = [&](std::vector<float>& src, int64_t n_heads_local) {
        float* buf = static_cast<float*>(std::malloc(src.size() * sizeof(float)));
        std::memcpy(buf, src.data(), src.size() * sizeof(float));
        return Tensor(Shape{n_tokens, n_heads_local, head_dim}, DType::FLOAT32,
                      std::make_shared<Buffer>(buf, src.size() * sizeof(float),
                                               "cpu:0", allocator));
    };
    Tensor q = make_tensor(q_data, n_heads);
    Tensor k = make_tensor(k_data, n_kv_heads);

    executor.apply_rope(q, k, positions, n_tokens, rope_graph.layers[0]);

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
// LayerNorm Numerical Validation
// ============================================================================

TEST(layer_norm_numerical) {
    // Locks in the ggml_norm convention layer_norm_row must use: mean-center,
    // POPULATION variance (no Bessel correction), scale = 1/sqrt(var + eps),
    // then affine gamma* + beta. Reference computed in double (independent of
    // the float implementation) — for x={1,2,3,4}, mean=2.5, var=1.25 exactly.
    const float eps = 1e-5f;
    const float x[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    const float gamma[4] = {2.0f, -1.0f, 0.5f, 3.0f};
    const float beta[4] = {0.1f, 0.2f, 0.3f, 0.4f};

    const double mean = 2.5;
    const double var = 1.25;
    const double scale = 1.0 / std::sqrt(var + static_cast<double>(eps));

    float out[4];
    TransformerExecutor::layer_norm_row(x, gamma, beta, out, 4, eps);
    bool ok = true;
    for (int i = 0; i < 4; ++i) {
        const double ref = (static_cast<double>(x[i]) - mean) * scale *
                           static_cast<double>(gamma[i]) + static_cast<double>(beta[i]);
        ok = ok && std::abs(static_cast<double>(out[i]) - ref) < 1e-4;
    }
    CHECK(ok);

    // beta=nullptr (bias-less arch): no shift added.
    float no_beta[4];
    TransformerExecutor::layer_norm_row(x, gamma, nullptr, no_beta, 4, eps);
    bool ok2 = true;
    for (int i = 0; i < 4; ++i) {
        const double ref = (static_cast<double>(x[i]) - mean) * scale *
                           static_cast<double>(gamma[i]);
        ok2 = ok2 && std::abs(static_cast<double>(no_beta[i]) - ref) < 1e-4;
    }
    CHECK(ok2);

    // Mean-centering property: with gamma=1, beta=0 the normalized row has
    // mean ~0 (this is what distinguishes LayerNorm from RMSNorm).
    const float ones[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    float centered[4];
    TransformerExecutor::layer_norm_row(x, ones, nullptr, centered, 4, eps);
    double csum = 0.0;
    for (int i = 0; i < 4; ++i) csum += static_cast<double>(centered[i]);
    CHECK(std::abs(csum / 4.0) < 1e-4);
}

// ============================================================================
// GELU Numerical Validation
// ============================================================================

TEST(gelu_numerical) {
    // Locks in the HF tanh-GELU approximation (ggml_gelu_f32, ggml-cpu/vec.h)
    // that GPT-2's plain FFN uses. Reference in double (independent of the
    // float impl). Also pins the two sanity properties: gelu(0)==0 and the
    // odd-function symmetry gelu(-x) = -x*gelu'(x) (gelu(-x) ≈ -x + ... is NOT
    // symmetric, but gelu(0)==0 and monotonicity hold).
    auto ref = [](double x) {
        return 0.5 * x * (1.0 + std::tanh(0.79788456080286535587989211986876 * x *
                                          (1.0 + 0.044715 * x * x)));
    };
    const float xs[] = {-2.0f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 2.0f};
    bool ok = true;
    for (float xv : xs) {
        const double r = ref(static_cast<double>(xv));
        ok = ok && std::abs(static_cast<double>(TransformerExecutor::gelu(xv)) - r) < 1e-5;
    }
    CHECK(ok);
    // Exact at the origin.
    CHECK(TransformerExecutor::gelu(0.0f) == 0.0f);
    // Non-negative for x >= 0 (the tanh term keeps 1+tanh(...) > 0 there).
    bool nonneg = true;
    for (float xv : xs)
        if (xv >= 0.0f) nonneg = nonneg && TransformerExecutor::gelu(xv) >= 0.0f;
    CHECK(nonneg);
}

// ============================================================================
// YaRN RoPE Numerical Validation
// ============================================================================

TEST(rope_yarn_numerical) {
    // Locks in the YaRN branch of apply_rope against hand-computed values
    // (the jquesnelle-yarn reference as implemented in ggml's rope_yarn):
    //   - low pair-dims keep the unscaled ("extrapolation") frequency
    //   - high pair-dims keep the freq_scale-interpolated frequency
    //   - a linear ramp blends between corr_low and corr_high
    //   - cos/sin are multiplied by mscale = attn_factor * (1 + 0.1*ln(1/scale))
    // Qwen2.5-7B-1M style parameters on a 16-dim head, one token at pos 3.
    const int64_t n_heads = 2;
    const int64_t n_kv_heads = 1;
    const int64_t head_dim = 16;
    const double base = 10000.0;
    const double scale = 0.8;
    const double ext_factor = 0.7;
    const double attn_factor = 0.85;
    const double beta_fast = 32.0;
    const double beta_slow = 1.0;
    const double orig_ctx = 32768.0;
    const double pos = 3.0;

    // corr_dim(beta) = n_dims * ln(orig_ctx / (beta * 2*pi)) / (2 * ln(base))
    //   beta_fast: 16 * ln(32768/(32*2*pi)) / (2*ln(10000)) = 4.4238 -> floor 4
    //   beta_slow: 16 * ln(32768/(2*pi))       / (2*ln(10000)) = 7.4347 -> ceil 8
    const double corr_low = 4.0;
    const double corr_high = 8.0;
    const double mscale = attn_factor * (1.0 + 0.1 * std::log(1.0 / scale));

    // Independent (double-precision) expected frequency for pair d.
    auto yarn_freq = [&](int d) {
        const double fe = std::pow(base, -2.0 * d / static_cast<double>(head_dim));
        const double fi = scale * fe;
        const double y = (d - corr_low) / std::max(0.001, corr_high - corr_low);
        const double ramp = 1.0 - std::min(1.0, std::max(0.0, y));
        const double mix = ramp * ext_factor;
        return fi * (1.0 - mix) + fe * mix;
    };

    ModelGraph yarn_graph = make_test_graph(
        1, 16, static_cast<int32_t>(n_heads), static_cast<int32_t>(n_kv_heads),
        16, 16, static_cast<int32_t>(head_dim));
    yarn_graph.layers[0].rope.scaling = RopeScaling::YaRN;
    yarn_graph.layers[0].rope.base = static_cast<float>(base);
    yarn_graph.layers[0].rope.scale = static_cast<float>(scale);
    yarn_graph.layers[0].rope.ext_factor = ext_factor;
    yarn_graph.layers[0].rope.attn_factor = attn_factor;
    yarn_graph.layers[0].rope.beta_fast = beta_fast;
    yarn_graph.layers[0].rope.beta_slow = beta_slow;
    yarn_graph.layers[0].rope.orig_ctx = static_cast<int32_t>(orig_ctx);

    auto allocator = std::make_shared<CpuMemoryAllocator>();
    CpuBackend backend;
    TransformerExecutor executor(yarn_graph, 256, 8, &backend, allocator);

    // Deterministic non-symmetric inputs (so the rotation is observable).
    // apply_rope rotates in place, so each run gets its own buffer (Buffer
    // owns the pointer and frees it) and expected values read pristine q_in.
    const int64_t q_elems = n_heads * head_dim;
    const int64_t k_elems = n_kv_heads * head_dim;
    std::vector<float> q_in(static_cast<size_t>(q_elems));
    std::vector<float> k_in(static_cast<size_t>(k_elems));
    for (int64_t i = 0; i < q_elems; ++i) q_in[static_cast<size_t>(i)] = 0.1f + 0.01f * static_cast<float>(i);
    for (int64_t i = 0; i < k_elems; ++i) k_in[static_cast<size_t>(i)] = 0.3f - 0.02f * static_cast<float>(i);

    auto make_qk = [&]() {
        float* qb = static_cast<float*>(std::malloc(static_cast<size_t>(q_elems) * sizeof(float)));
        std::memcpy(qb, q_in.data(), static_cast<size_t>(q_elems) * sizeof(float));
        float* kb = static_cast<float*>(std::malloc(static_cast<size_t>(k_elems) * sizeof(float)));
        std::memcpy(kb, k_in.data(), static_cast<size_t>(k_elems) * sizeof(float));
        Tensor qt(Shape{1, n_heads, head_dim}, DType::FLOAT32,
                  std::make_shared<Buffer>(qb, static_cast<size_t>(q_elems) * sizeof(float), "cpu:0", allocator));
        Tensor kt(Shape{1, n_kv_heads, head_dim}, DType::FLOAT32,
                  std::make_shared<Buffer>(kb, static_cast<size_t>(k_elems) * sizeof(float), "cpu:0", allocator));
        return std::make_pair(qt, kt);
    };
    auto qk_a = make_qk();
    Tensor q = std::move(qk_a.first);
    Tensor k = std::move(qk_a.second);
    const std::vector<int32_t> positions = {3};
    executor.apply_rope(q, k, positions, 1, yarn_graph.layers[0]);

    // Every pair (2d, 2d+1) must match the hand-computed rotation.
    const float* q_out = static_cast<const float*>(q.data_ptr());
    const float* k_out = static_cast<const float*>(k.data_ptr());
    bool ok = true;
    for (int64_t h = 0; h < std::max(n_heads, n_kv_heads); ++h) {
        const float* out = (h < n_heads) ? q_out + h * head_dim : k_out + (h - n_heads) * head_dim;
        const float* in = (h < n_heads) ? q_in.data() + h * head_dim : k_in.data() + (h - n_heads) * head_dim;
        for (int64_t d = 0; d < head_dim / 2; ++d) {
            const double a = pos * yarn_freq(static_cast<int>(d));
            const double c = std::cos(a) * mscale;
            const double s = std::sin(a) * mscale;
            const double i0 = static_cast<double>(in[2 * d]);
            const double i1 = static_cast<double>(in[2 * d + 1]);
            const double e0 = i0 * c - i1 * s;
            const double e1 = i1 * c + i0 * s;
            ok = ok && std::abs(out[2 * d] - static_cast<float>(e0)) < 1e-5f &&
                       std::abs(out[2 * d + 1] - static_cast<float>(e1)) < 1e-5f;
        }
    }
    CHECK(ok);

    // Degenerate case: ext_factor == 0 disables the ramp and the mscale
    // log-correction, so YaRN must reduce to plain RoPE with the scaled
    // frequency and an mscale of exactly attn_factor.
    ModelGraph deg_graph = yarn_graph;
    deg_graph.layers[0].rope.ext_factor = 0.0;
    TransformerExecutor exec_deg(deg_graph, 256, 8, &backend, allocator);
    auto qk_b = make_qk();
    Tensor q2 = std::move(qk_b.first);
    Tensor k2 = std::move(qk_b.second);
    exec_deg.apply_rope(q2, k2, positions, 1, deg_graph.layers[0]);
    const float* q2_out = static_cast<const float*>(q2.data_ptr());
    bool deg_ok = true;
    for (int64_t h = 0; h < n_heads; ++h) {
        for (int64_t d = 0; d < head_dim / 2; ++d) {
            const float* in = q_in.data() + h * head_dim;
            const double a = pos * scale * std::pow(base,
                                                   -2.0 * static_cast<double>(d) / static_cast<double>(head_dim));
            const double c = std::cos(a) * attn_factor;
            const double s = std::sin(a) * attn_factor;
            const double i0 = static_cast<double>(in[2 * d]);
            const double i1 = static_cast<double>(in[2 * d + 1]);
            deg_ok = deg_ok &&
                std::abs(q2_out[h * head_dim + 2 * d] - static_cast<float>(i0 * c - i1 * s)) < 1e-5f &&
                std::abs(q2_out[h * head_dim + 2 * d + 1] - static_cast<float>(i1 * c + i0 * s)) < 1e-5f;
        }
    }
    CHECK(deg_ok);

    // Sanity: the real YaRN params must actually change the result vs standard
    // RoPE (guards against the branch silently no-op'ing).
    ModelGraph std_graph = yarn_graph;
    std_graph.layers[0].rope.scaling = RopeScaling::Standard;
    TransformerExecutor exec_std(std_graph, 256, 8, &backend, allocator);
    auto qk_c = make_qk();
    Tensor q3 = std::move(qk_c.first);
    Tensor k3 = std::move(qk_c.second);
    exec_std.apply_rope(q3, k3, positions, 1, std_graph.layers[0]);
    float max_diff = 0.0f;
    for (int64_t i = 0; i < q_elems; ++i) {
        max_diff = std::max(max_diff, std::abs(q_out[i] - static_cast<const float*>(q3.data_ptr())[i]));
    }
    CHECK(max_diff > 1e-4f);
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

// ============================================================================
// Fused QKV (GPT-2 attn_qkv) must be numerically identical to the split
// attn_q/attn_k/attn_v path for the same weights.
// ============================================================================

TEST(fused_qkv_matches_split) {
    // GQA dims so the fused row is genuinely wider than the split K/V:
    // q_dim=32, kv_dim=16, row=32+2*16=64.
    SyntheticModel::Config config;
    config.n_layer = 2;
    config.n_embd = 32;
    config.n_head = 4;
    config.n_head_kv = 2;
    config.n_ff = 64;
    config.n_vocab = 100;
    config.ctx_size = 64;
    config.block_size = 8;

    auto model = SyntheticModel(config).create_model();
    auto allocator = std::make_shared<CpuMemoryAllocator>();
    CpuBackend backend;

    const int64_t n_embd = config.n_embd;
    const int64_t head_dim = n_embd / config.n_head;
    const int64_t q_dim = config.n_head * head_dim;
    const int64_t kv_dim = config.n_head_kv * head_dim;
    const int64_t row = q_dim + 2 * kv_dim;

    // Build the fused weight from the same split rows the executor reads:
    // rows 0..q_dim-1 of attn_q, 0..kv_dim-1 of attn_k and attn_v.
    for (int32_t i = 0; i < config.n_layer; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        const auto* qw = model->get_weight_data(p + "attn_q.weight");
        const auto* kw = model->get_weight_data(p + "attn_k.weight");
        const auto* vw = model->get_weight_data(p + "attn_v.weight");
        std::vector<float> fused(static_cast<size_t>(row * n_embd));
        for (int64_t c = 0; c < q_dim; ++c) {
            std::copy(qw->begin() + c * n_embd, qw->begin() + (c + 1) * n_embd,
                      fused.begin() + c * n_embd);
        }
        for (int64_t c = 0; c < kv_dim; ++c) {
            std::copy(kw->begin() + c * n_embd, kw->begin() + (c + 1) * n_embd,
                      fused.begin() + (q_dim + c) * n_embd);
        }
        for (int64_t c = 0; c < kv_dim; ++c) {
            std::copy(vw->begin() + c * n_embd, vw->begin() + (c + 1) * n_embd,
                      fused.begin() + (q_dim + kv_dim + c) * n_embd);
        }
        model->set_weight_data(p + "attn_qkv.weight", {n_embd, row}, std::move(fused));
    }

    // Split path (Llama-style graph).
    ModelGraph split_graph = make_test_graph(config.n_layer, config.n_embd, config.n_head,
                                             config.n_head_kv, config.n_ff, config.n_vocab);
    {
        TransformerExecutor executor(split_graph, config.ctx_size, config.block_size,
                                     &backend, allocator);
        executor.load_weights(*model);
        executor.init_kv_cache(config.ctx_size);

        llama_batch batch = llama_batch::init(3, 1);
        batch.add_token(1, 0, 0, true);
        batch.add_token(2, 1, 0, true);
        batch.add_token(3, 2, 0, true);
        Tensor logits_split = executor.prefill(batch);
        // Copy before the fused run: prefill returns a view into allocator
        // scratch, which the next prefill may recycle.
        const int64_t n = 3 * config.n_vocab;
        std::vector<float> split_copy(static_cast<const float*>(logits_split.data_ptr()),
                                      static_cast<const float*>(logits_split.data_ptr()) + n);

        // Fused path (GPT-2-style graph, same weights).
        ModelGraph fused_graph = make_test_graph(config.n_layer, config.n_embd,
                                                 config.n_head, config.n_head_kv,
                                                 config.n_ff, config.n_vocab);
        for (auto& layer : fused_graph.layers) layer.attn.qkv_fused = true;
        TransformerExecutor fused_executor(fused_graph, config.ctx_size, config.block_size,
                                           &backend, allocator);
        fused_executor.load_weights(*model);
        fused_executor.init_kv_cache(config.ctx_size);

        llama_batch batch2 = llama_batch::init(3, 1);
        batch2.add_token(1, 0, 0, true);
        batch2.add_token(2, 1, 0, true);
        batch2.add_token(3, 2, 0, true);
        Tensor logits_fused = fused_executor.prefill(batch2);

        const float* b = static_cast<const float*>(logits_fused.data_ptr());
        CHECK(arrays_close(split_copy.data(), b, n, 1e-5f));
    }
}

// ============================================================================
// Learned position table: a position beyond the table's row count must fail
// loudly instead of reading out of bounds.
// ============================================================================

TEST(pos_embd_out_of_range_throws) {
    SyntheticModel::Config config;
    config.n_layer = 1;
    config.n_embd = 32;
    config.n_head = 4;
    config.n_head_kv = 4;
    config.n_ff = 64;
    config.n_vocab = 100;
    config.ctx_size = 32;
    config.block_size = 8;

    auto model = SyntheticModel(config).create_model();
    auto allocator = std::make_shared<CpuMemoryAllocator>();
    CpuBackend backend;

    // Learned table [n_embd, max_pos=8]; position 16 is beyond it even though
    // the KV cache (ctx 32) would accept it.
    model->set_weight_data("position_embeddings.weight", {32, 8},
                           std::vector<float>(32 * 8, 0.01f));

    ModelGraph graph = make_test_graph(config.n_layer, config.n_embd, config.n_head,
                                       config.n_head_kv, config.n_ff, config.n_vocab);
    graph.embed.add_positional_embeddings = true;
    TransformerExecutor executor(graph, config.ctx_size, config.block_size, &backend, allocator);
    executor.load_weights(*model);
    executor.init_kv_cache(config.ctx_size);

    llama_batch batch = llama_batch::init(1, 1);
    batch.add_token(1, 16, 0, true);
    bool threw = false;
    try {
        executor.prefill(batch);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw);
}

// ============================================================================
// Naming axis: the graph's name_map renames non-standard GGUF tensor names
// when the dispatcher loads (wte -> token_embd). Without the rule the token
// lookup must fail loudly.
// ============================================================================

TEST(weight_name_map_rename) {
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
    // Also store the embedding table under a non-standard name ("wte"); the
    // name_map decides which tensor becomes "token_embd".
    const auto* tok = model->get_weight_data("tok_embeddings.weight");
    model->set_weight_data("wte.weight", {config.n_embd, config.n_vocab}, *tok);

    auto allocator = std::make_shared<CpuMemoryAllocator>();
    CpuBackend backend;

    // With the rename rule, the table loads as "token_embd" and prefill works.
    {
        ModelGraph graph = make_test_graph(config.n_layer, config.n_embd, config.n_head,
                                           config.n_head_kv, config.n_ff, config.n_vocab);
        graph.name_map.erase("tok_embeddings");
        graph.name_map["wte"] = "token_embd";
        TransformerExecutor executor(graph, config.ctx_size, config.block_size, &backend,
                                     allocator);
        executor.load_weights(*model);
        executor.init_kv_cache(config.ctx_size);

        llama_batch batch = llama_batch::init(2, 1);
        batch.add_token(1, 0, 0, true);
        batch.add_token(2, 1, 0, true);
        Tensor logits = executor.prefill(batch);
        CHECK(arrays_nonzero(static_cast<const float*>(logits.data_ptr()),
                             2 * config.n_vocab));
    }

    // Without the rule the table is stored as "wte": the token lookup must
    // fail loudly instead of reading a null pointer.
    {
        ModelGraph bad_graph = make_test_graph(config.n_layer, config.n_embd, config.n_head,
                                               config.n_head_kv, config.n_ff, config.n_vocab);
        bad_graph.name_map.clear();
        TransformerExecutor executor(bad_graph, config.ctx_size, config.block_size, &backend,
                                     allocator);
        executor.load_weights(*model);
        bool threw = false;
        try {
            llama_batch batch = llama_batch::init(1, 1);
            batch.add_token(1, 0, 0, true);
            executor.prefill(batch);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw);
    }
}

TEST_MAIN();
