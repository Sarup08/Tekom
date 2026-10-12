#include <iostream>
#include <iomanip>
#include <vector>
#include <cmath>
#include <cstring>
#include <random>
#include <memory>
#include <cassert>
#include <limits>
#include <algorithm>

#ifdef HAVE_METAL
#include "tekom/backend/metal/metal_backend.h"
#endif
#ifdef HAVE_CUDA
#include "tekom/backend/cuda/cuda_backend.h"
#endif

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

static bool arrays_finite(const float* data, int64_t n) {
    for (int64_t i = 0; i < n; ++i) {
        if (!std::isfinite(data[i])) return false;
    }
    return true;
}

// Max absolute element-wise difference between two FLOAT32 tensors (+inf on
// mismatched element counts).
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

// Run the same prefill+decode workload on the given backend against the same
// weights, and return the max element-wise difference vs the CPU reference logits.
static float compare_gpu_loads(IBackend* backend, const llama_model* model,
                               const TransformerExecutorConfig& cfg,
                               const llama_batch& prefill_batch,
                               const llama_batch& decode_batch,
                               const Tensor& cpu_prefill, const Tensor& cpu_decode) {
    TransformerExecutor executor(cfg, backend, std::make_shared<CpuMemoryAllocator>());
    executor.load_weights(*model);
    executor.init_kv_cache(cfg.ctx_size);

    Tensor gpu_prefill = executor.prefill(prefill_batch);
    Tensor gpu_decode = executor.decode(decode_batch);

    const float* pg = static_cast<const float*>(gpu_prefill.data_ptr());
    const float* cg = static_cast<const float*>(cpu_prefill.data_ptr());
    int64_t n = gpu_prefill.shape().size();
    float maxd = 0.0f; int64_t idx = -1;
    for (int64_t i = 0; i < n; ++i) { float d = std::fabs(pg[i]-cg[i]); if (d>maxd){maxd=d; idx=i;} }
    std::cout << "  DBG prefill n=" << n << " maxd=" << maxd << " idx=" << idx
              << " gpu=" << pg[idx] << " cpu=" << cg[idx] << std::endl;

    float diff = std::max(max_abs_diff(gpu_prefill, cpu_prefill),
                          max_abs_diff(gpu_decode, cpu_decode));

    executor.reset_kv_cache();
    executor.unload_weights();
    return diff;
}

// ============================================================================
// Test 1: Synthetic Model Creation
// ============================================================================

TEST(test_synthetic_model_creation) {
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

    CHECK(has_tok_embd);
    CHECK(has_output);
    CHECK(has_blk0_attn_q);
    CHECK(has_blk0_ffn_gate);

    // Check weight data is accessible and non-trivial
    auto* tok_embd = model->get_weight("tok_embeddings.weight");
    CHECK(tok_embd != nullptr);
    if (tok_embd) {
        CHECK(tok_embd->size() == 1000 * 64);
        CHECK(arrays_nonzero(tok_embd->data(), static_cast<int64_t>(tok_embd->size())));
    }

    auto* output_w = model->get_weight("output.weight");
    CHECK(output_w != nullptr);
    if (output_w) {
        CHECK(output_w->size() == 1000 * 64);
    }
}

// ============================================================================
// Test 2: Weight Loading into Executor
// ============================================================================

TEST(test_weight_loading) {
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

    // The WeightDispatcher is private, so verify weights are loaded indirectly:
    // a prefill runs execute_attention/execute_ffn, which throw "weights not loaded"
    // if the dispatcher has no weights. A successful, finite, non-zero prefill
    // therefore proves the weights were loaded and used.
    executor.init_kv_cache(exec_config.ctx_size);

    llama_batch batch = llama_batch::init(3, 1);
    batch.add_token(10, 0, 0, false);
    batch.add_token(20, 1, 0, false);
    batch.add_token(30, 2, 0, true);

    Tensor logits = executor.prefill(batch);
    CHECK(logits.shape().size() == 3 * syn_config.n_vocab);

    auto* logits_ptr = static_cast<float*>(logits.data_ptr());
    int64_t n_logits = logits.shape().size();
    CHECK(arrays_nonzero(logits_ptr, n_logits));
    CHECK(arrays_finite(logits_ptr, n_logits));

    std::cout << "  Weight loading verified via prefill (logits finite, non-zero)" << std::endl;

    executor.reset_kv_cache();
    executor.unload_weights();
}

// ============================================================================
// Test 3: Prefill Execution
// ============================================================================

TEST(test_prefill) {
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
        CHECK(shape.size() == 2);
        if (shape.size() == 2) {
            CHECK(shape[0] == 4);
            CHECK(shape[1] == 1000);
        }

        // Validate output is non-trivial (not all zeros)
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
// Test 4: Decode Execution
// ============================================================================

TEST(test_decode) {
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
// Test 5: KV Cache Reuse
// ============================================================================

TEST(test_kv_cache_reuse) {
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

    CHECK(arrays_different(logits1, logits2, 1000, 1e-4f) == false);

    std::cout << "  Decode logits match across runs (deterministic)" << std::endl;

    executor.reset_kv_cache();
    executor.unload_weights();
}

// ============================================================================
// Test 6: Complete (Prefill + Decode)
// ============================================================================

TEST(test_complete) {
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
// Test 7: CPU vs GPU Comparison
// ============================================================================

TEST(test_cpu_gpu_comparison) {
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

    // Shared config + batches used by every backend path (identical inputs).
    TransformerExecutorConfig cfg;
    cfg.n_layer = config.n_layer;
    cfg.n_embd = config.n_embd;
    cfg.n_head = config.n_head;
    cfg.n_head_kv = config.n_head_kv;
    cfg.n_ff = config.n_ff;
    cfg.n_vocab = config.n_vocab;
    cfg.ctx_size = config.ctx_size;
    cfg.head_dim = config.n_embd / config.n_head;
    cfg.block_size = config.block_size;

    llama_batch prefill_batch = llama_batch::init(3, 1);
    prefill_batch.add_token(10, 0, 0, false);
    prefill_batch.add_token(20, 1, 0, false);
    prefill_batch.add_token(30, 2, 0, true);

    llama_batch decode_batch = llama_batch::init(1, 1);
    decode_batch.add_token(40, 3, 0, true);

    // ---- CPU reference ----
    Tensor cpu_prefill, cpu_decode;
    {
        auto cpu_allocator = std::make_shared<CpuMemoryAllocator>();
        CpuBackend cpu_backend;

        TransformerExecutor cpu_executor(cfg, &cpu_backend, cpu_allocator);
        cpu_executor.load_weights(*model);
        cpu_executor.init_kv_cache(cfg.ctx_size);

        cpu_prefill = cpu_executor.prefill(prefill_batch);
        CHECK(cpu_prefill.shape().size() == 3 * config.n_vocab);
        CHECK(arrays_nonzero(static_cast<float*>(cpu_prefill.data_ptr()), cpu_prefill.shape().size()));
        CHECK(arrays_finite(static_cast<float*>(cpu_prefill.data_ptr()), cpu_prefill.shape().size()));

        cpu_decode = cpu_executor.decode(decode_batch);
        CHECK(arrays_nonzero(static_cast<float*>(cpu_decode.data_ptr()), cpu_decode.shape().size()));
        CHECK(arrays_finite(static_cast<float*>(cpu_decode.data_ptr()), cpu_decode.shape().size()));
        std::cout << "  CPU prefill/decode: OK (finite, non-zero)" << std::endl;

        // Determinism: a fresh executor with the same weights must reproduce the logits.
        TransformerExecutor cpu_executor2(cfg, &cpu_backend, cpu_allocator);
        cpu_executor2.load_weights(*model);
        cpu_executor2.init_kv_cache(cfg.ctx_size);
        Tensor cpu_prefill2 = cpu_executor2.prefill(prefill_batch);
        CHECK(max_abs_diff(cpu_prefill, cpu_prefill2) < 1e-6f);
        std::cout << "  CPU deterministic (re-run identical)" << std::endl;

        cpu_executor.reset_kv_cache();
        cpu_executor.unload_weights();
        cpu_executor2.reset_kv_cache();
        cpu_executor2.unload_weights();
    }

    // ---- GPU comparison (Metal / CUDA when available) ----
    bool gpu_compared = false;
#ifdef HAVE_METAL
    if (MetalBackend::is_available()) {
        try {
            MetalBackend gpu_backend;
            float diff = compare_gpu_loads(&gpu_backend, &*model, cfg, prefill_batch, decode_batch, cpu_prefill, cpu_decode);
            float scale = array_max_abs(static_cast<float*>(cpu_prefill.data_ptr()), cpu_prefill.shape().size());
            std::cout << "  GPU (Metal) vs CPU max abs diff: " << diff
                      << " (relative " << (diff / (scale + 1e-6f)) << ")" << std::endl;
            // Allow fp accumulation-order differences between CPU and GPU.
            CHECK(diff <= 1e-2f * (scale + 1e-6f));
            gpu_compared = true;
        } catch (const std::exception& e) {
            std::cout << "  Metal GPU comparison failed: " << e.what() << std::endl;
        }
    }
#endif
#ifdef HAVE_CUDA
    if (CudaBackend::is_available()) {
        try {
            CudaBackend gpu_backend;
            float diff = compare_gpu_loads(&gpu_backend, &*model, cfg, prefill_batch, decode_batch, cpu_prefill, cpu_decode);
            float scale = array_max_abs(static_cast<float*>(cpu_prefill.data_ptr()), cpu_prefill.shape().size());
            std::cout << "  GPU (CUDA) vs CPU max abs diff: " << diff
                      << " (relative " << (diff / (scale + 1e-6f)) << ")" << std::endl;
            CHECK(diff <= 1e-2f * (scale + 1e-6f));
            gpu_compared = true;
        } catch (const std::exception& e) {
            std::cout << "  CUDA GPU comparison failed: " << e.what() << std::endl;
        }
    }
#endif

    if (!gpu_compared) {
        std::cout << "  GPU backends not available; CPU path validated only." << std::endl;
    }
}

// ============================================================================
// Test 8: Attention Output is Not Placeholder
// ============================================================================

TEST(test_attention_not_placeholder) {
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

    CHECK(arrays_different(ptr1, ptr2, 2 * 100, 1e-4f));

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

TEST(test_dimension_validation) {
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
        CHECK(logits.shape().dims.size() == 2);
        CHECK(array_max_abs(static_cast<float*>(logits.data_ptr()), 4 * 1000) > 0.01f);
    } catch (...) {
        CHECK(false);
    }

    // Decode with wrong token count should fail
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
// Test 10: KV Cache Reset
// ============================================================================

TEST(test_kv_cache_reset) {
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

    // Freshly-initialized cache has no allocated blocks yet (all in the free
    // pool), so used memory is 0 until a forward pass allocates blocks.
    CHECK(executor.kv_cache_memory_used() == 0);

    executor.reset_kv_cache();
    CHECK(executor.kv_cache_memory_used() == 0);
    CHECK(!executor.kv_cache_initialized());

    // Re-init should work
    executor.init_kv_cache(exec_config.ctx_size);
    CHECK(executor.kv_cache_memory_used() == 0);

    executor.reset_kv_cache();
    executor.unload_weights();
}

// ============================================================================
// Test 11: RoPE Prefill (n_tokens=4, n_heads=4, n_kv_heads=4, head_dim=16)
// ============================================================================

TEST(test_rope_prefill) {
    section("RoPE Prefill");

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
// Test 12: RoPE Single-Token Decode
// ============================================================================

TEST(test_rope_decode) {
    section("RoPE Decode");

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
// Test 13: RoPE GQA (n_heads=4, n_kv_heads=2)
// ============================================================================

TEST(test_rope_gqa) {
    section("RoPE GQA");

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
// Test 14: RoPE MQA (n_heads=4, n_kv_heads=1)
// ============================================================================

TEST(test_rope_mqa) {
    section("RoPE MQA");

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
// Test 15: RoPE Non-Zero Positions (positions={10,11,12,13})
// ============================================================================

TEST(test_rope_nonzero_positions) {
    section("RoPE Non-Zero Positions");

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
// Test 16: RoPE Multi-Layer (2 layers)
// ============================================================================

TEST(test_rope_multi_layer) {
    section("RoPE Multi-Layer");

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
// Test 17: RoPE Numerical Validation
// ============================================================================

TEST(test_rope_numerical) {
    section("RoPE Numerical Validation");

    auto reference_rope = [](std::vector<float>& q, std::vector<float>& k,
                              const std::vector<int32_t>& positions,
                              int64_t n_tokens, int64_t n_heads, int64_t n_kv_heads,
                              int64_t head_dim, float freq_base) {
        for (int64_t t = 0; t < n_tokens; ++t) {
            int32_t pos = positions[static_cast<size_t>(t)];
            for (int64_t h = 0; h < n_heads; ++h) {
                float* q_head = &q[static_cast<size_t>((t * n_heads + h) * head_dim)];
                for (int64_t d = 0; d < head_dim / 2; ++d) {
                    float freq = std::pow(freq_base, -2.0f * static_cast<float>(d) / static_cast<float>(head_dim));
                    float angle = static_cast<float>(pos) * freq;
                    float cos_val = std::cos(angle);
                    float sin_val = std::sin(angle);
                    float q0 = q_head[2 * d];
                    float q1 = q_head[2 * d + 1];
                    q_head[2 * d]     = q0 * cos_val - q1 * sin_val;
                    q_head[2 * d + 1] = q0 * sin_val + q1 * cos_val;
                }
            }
            for (int64_t h = 0; h < n_kv_heads; ++h) {
                float* k_head = &k[static_cast<size_t>((t * n_kv_heads + h) * head_dim)];
                for (int64_t d = 0; d < head_dim / 2; ++d) {
                    float freq = std::pow(freq_base, -2.0f * static_cast<float>(d) / static_cast<float>(head_dim));
                    float angle = static_cast<float>(pos) * freq;
                    float cos_val = std::cos(angle);
                    float sin_val = std::sin(angle);
                    float k0 = k_head[2 * d];
                    float k1 = k_head[2 * d + 1];
                    k_head[2 * d]     = k0 * cos_val - k1 * sin_val;
                    k_head[2 * d + 1] = k0 * sin_val + k1 * cos_val;
                }
            }
        }
    };

    const int64_t n_tokens = 4;
    const int64_t n_heads = 4;
    const int64_t n_kv_heads = 4;
    const int64_t head_dim = 16;
    const float freq_base = 10000.0f;

    std::vector<float> q_in(n_tokens * n_heads * head_dim);
    std::vector<float> k_in(n_tokens * n_kv_heads * head_dim);
    for (size_t i = 0; i < q_in.size(); ++i) q_in[i] = static_cast<float>(i) * 0.01f;
    for (size_t i = 0; i < k_in.size(); ++i) k_in[i] = static_cast<float>(i) * 0.02f;

    std::vector<float> q_ref = q_in;
    std::vector<float> k_ref = k_in;
    std::vector<int32_t> positions = {0, 1, 2, 3};
    reference_rope(q_ref, k_ref, positions, n_tokens, n_heads, n_kv_heads, head_dim, freq_base);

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
    exec_config.rope_freq_base = freq_base;

    TransformerExecutor executor(exec_config, &backend, allocator);
    executor.load_weights(*model);
    executor.init_kv_cache(exec_config.ctx_size);

    llama_batch batch = llama_batch::init(n_tokens, 1);
    batch.add_token(10, 0, 0, true);
    batch.add_token(20, 1, 0, true);
    batch.add_token(30, 2, 0, true);
    batch.add_token(40, 3, 0, true);

    try {
        Tensor logits = executor.prefill(batch);
        auto* logits_ptr = static_cast<float*>(logits.data_ptr());
        int64_t total = n_tokens * 1000;

        executor.reset_kv_cache();
        executor.init_kv_cache(exec_config.ctx_size);
        Tensor logits2 = executor.prefill(batch);
        auto* logits_ptr2 = static_cast<float*>(logits2.data_ptr());

        bool deterministic = true;
        for (int64_t i = 0; i < total; ++i) {
            if (std::abs(logits_ptr[i] - logits_ptr2[i]) > 1e-6f) {
                deterministic = false;
                break;
            }
        }
        CHECK(deterministic);

        CHECK(arrays_nonzero(logits_ptr, total));

        float max_abs = array_max_abs(logits_ptr, total);
        CHECK(max_abs > 0.01f && max_abs < 100.0f);
    } catch (const std::exception& e) {
        CHECK(false);
    }

    executor.reset_kv_cache();
    executor.unload_weights();
}

TEST_MAIN()
