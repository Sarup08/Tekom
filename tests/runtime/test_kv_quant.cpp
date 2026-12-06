// Coverage:
//   llama_kv_cache_view storage quantization — round-trip for all 8 cache
//   types (f32, f16, bf16, q8_0, q4_0, q5_0, q4_1, q5_1), per-type memory
//   accounting, type validation, and end-to-end prefill+decode per type vs
//   the f32 baseline.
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
#include "tekom/core/quant_block.h"
#include "tekom/core/tensor.h"
#include "tekom/core/memory.h"
#include "tekom/backend/cpu/cpu_backend.h"
#include "tekom/backend/cpu/cpu_allocator.h"
#include "tekom/model/llama_context.h"
#include "tekom/test/synthetic_model.h"

using namespace tekom;
using namespace tekom::test;

static const char* kCacheTypes[] = {"f32", "f16", "bf16", "q8_0", "q4_0", "q5_0", "q4_1", "q5_1"};

// Deterministic pseudo-random float in [-1, 1).
static float frand(size_t& s) {
    s = s * 6364136223846793005ull + 1442695040888963407ull;
    return static_cast<float>((s >> 40) & 0xFFFFFF) / static_cast<float>(1ull << 24) * 2.0f - 1.0f;
}

// Per-type worst-case round-trip error for inputs in [-1, 1]. Symmetric types
// (q4_0: d=amax/8, q5_0: d=amax/16) clamp the max-amplitude element to the top
// code, costing one full ULP there; the _1 types split the range over their
// codes (q4_1: d=(mx-mn)/15, q5_1: d=(mx-mn)/30).
static float roundtrip_tol(const char* type) {
    if (std::strcmp(type, "f32") == 0) return 0.0f;
    if (std::strcmp(type, "f16") == 0) return 1e-3f;
    if (std::strcmp(type, "bf16") == 0) return 1e-2f;
    if (std::strcmp(type, "q8_0") == 0) return 0.01f;   // half-ULP = amax/254
    if (std::strcmp(type, "q5_0") == 0) return 0.07f;   // top clamp = amax/16
    if (std::strcmp(type, "q5_1") == 0) return 0.05f;   // half-ULP = range/60
    if (std::strcmp(type, "q4_1") == 0) return 0.08f;   // half-ULP = range/30
    return 0.13f;  // q4_0: top clamp = amax/8
}

// Store one token row, load it back, measure max abs error vs the original.
static float roundtrip_error(const std::string& type, size_t seed, float* out_src,
                             int n_head_kv, int head_dim) {
    llama_kv_cache_view view(1, n_head_kv, head_dim, 32, 8);
    view.set_cache_type(type);
    int32_t blk = view.alloc_block();
    view.set_block_table_entry(0, blk);
    view.set_block_offset(0, 0);

    int n = n_head_kv * head_dim;
    size_t s = seed;
    for (int i = 0; i < n; ++i) out_src[i] = frand(s);
    view.store_key(0, 0, out_src);

    float dst[512];
    view.load_key(0, 0, dst);

    float max_err = 0.0f;
    for (int i = 0; i < n; ++i) max_err = std::max(max_err, std::abs(dst[i] - out_src[i]));
    return max_err;
}

TEST(kv_cache_roundtrip_per_type) {
    float src[512];
    for (const char* type : kCacheTypes) {
        float err = roundtrip_error(type, 12345u, src, /*n_head_kv=*/2, /*head_dim=*/64);
        CHECK(err <= roundtrip_tol(type));
    }
    // Ordering sanity: 8-bit beats 4-bit by a wide margin on the same data.
    float err_q8 = roundtrip_error("q8_0", 12345u, src, 2, 64);
    float err_q4 = roundtrip_error("q4_0", 12345u, src, 2, 64);
    CHECK(err_q8 < err_q4);
}

TEST(kv_cache_memory_by_type) {
    // n_layer=2, n_head_kv=4, head_dim=128, max_tokens=64, block_size=16
    // -> 4 blocks. Bytes per token per layer (key or value):
    //   f32: 512 elems * 4 = 2048, f16/bf16: 1024,
    //   q8_0: 4 rows * 4 blocks * 34 = 544, q4_0: 288, q5_0: 352, q4_1: 320, q5_1: 384
    const int total_blocks = 4;
    const size_t per_block_elems = 16 /*tokens*/ * 2 /*layers*/ * 4 * 128;
    const size_t expected_per_type[] = {
        per_block_elems * 4,       // f32
        per_block_elems * 2,       // f16
        per_block_elems * 2,       // bf16
        16 * 2 * 4 * 4 * 34,       // q8_0
        16 * 2 * 4 * 4 * 18,       // q4_0
        16 * 2 * 4 * 4 * 22,       // q5_0
        16 * 2 * 4 * 4 * 20,       // q4_1
        16 * 2 * 4 * 4 * 24,       // q5_1
    };
    size_t f32_total = 0;
    for (size_t i = 0; i < 8; ++i) {
        llama_kv_cache_view view(2, 4, 128, 64, 16);
        view.set_cache_type(kCacheTypes[i]);
        CHECK(view.cache_type() == std::string(kCacheTypes[i]));
        CHECK(view.memory_used_bytes() == 0);
        size_t expected = 2 * total_blocks * expected_per_type[i];  // key + value
        CHECK(view.memory_total_bytes() == expected);
        if (i == 0) f32_total = expected;
        else CHECK(view.memory_total_bytes() < f32_total);
    }
}

TEST(kv_cache_type_validation) {
    llama_kv_cache_view view(1, 2, 64, 32, 8);
    // Case-insensitive accept
    view.set_cache_type("F16");
    CHECK(view.cache_quant_type() == QuantType::F16);
    // Unsupported types throw (fp8_e5m2 was a label-only type before storage was real)
    bool threw = false;
    try { view.set_cache_type("fp8_e5m2"); } catch (const std::runtime_error&) { threw = true; }
    CHECK(threw);
    threw = false;
    try { view.set_cache_type("q2_k"); } catch (const std::runtime_error&) { threw = true; }
    CHECK(threw);
    // Changing the type once blocks are in use throws
    view.alloc_block();
    threw = false;
    try { view.set_cache_type("q8_0"); } catch (const std::runtime_error&) { threw = true; }
    CHECK(threw);
    // head_dim not divisible by 32 rejects block types
    llama_kv_cache_view view16(1, 2, 16, 32, 8);
    threw = false;
    try { view16.set_cache_type("q8_0"); } catch (const std::runtime_error&) { threw = true; }
    CHECK(threw);
}

// End-to-end: prefill 4 tokens + decode 1, per cache type, vs the f32 baseline.
static void run_prefill_decode(const std::string& cache_type, Tensor& logits_out) {
    SyntheticModel::Config config;
    config.n_layer = 2;
    config.n_embd = 64;
    config.n_head = 2;      // head_dim = 32 (divisible by 32 for block types)
    config.n_head_kv = 2;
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
    executor.init_kv_cache(config.ctx_size, cache_type);

    llama_batch prefill_batch = llama_batch::init(4, 1);
    prefill_batch.add_token(10, 0, 0, false);
    prefill_batch.add_token(20, 1, 0, false);
    prefill_batch.add_token(30, 2, 0, false);
    prefill_batch.add_token(40, 3, 0, false);
    executor.prefill(prefill_batch);

    llama_batch decode_batch = llama_batch::init(1, 1);
    decode_batch.add_token(50, 4, 0, true);
    logits_out = executor.decode(decode_batch);
}

static int top1(const float* logits, int n) {
    int best = 0;
    for (int i = 1; i < n; ++i) if (logits[i] > logits[best]) best = i;
    return best;
}

TEST(kv_quant_e2e_per_type) {
    Tensor baseline, variant;
    run_prefill_decode("f32", baseline);
    auto* base_ptr = static_cast<const float*>(baseline.data_ptr());

    for (const char* type : kCacheTypes) {
        run_prefill_decode(type, variant);
        auto* var_ptr = static_cast<const float*>(variant.data_ptr());

        // All finite
        bool finite = true;
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (int i = 0; i < 1000; ++i) {
            if (!std::isfinite(var_ptr[i])) finite = false;
            dot += static_cast<double>(var_ptr[i]) * base_ptr[i];
            na += static_cast<double>(var_ptr[i]) * var_ptr[i];
            nb += static_cast<double>(base_ptr[i]) * base_ptr[i];
        }
        CHECK(finite);
        if (std::strcmp(type, "f32") == 0) {
            // Baseline is deterministic: identical logits
            for (int i = 0; i < 1000; ++i) CHECK(var_ptr[i] == base_ptr[i]);
            continue;
        }
        float cos = static_cast<float>(dot / std::sqrt(na * nb));
        CHECK(cos > 0.99f);
        CHECK(top1(var_ptr, 1000) == top1(base_ptr, 1000));
    }
}

// D3 (turbo-quant): prefill attention consumes K/V in the cache type — the
// current chunk round-trips through the quantized cache (the step-5 readback),
// so the given quant is what prefill actually computes with. Pin:
//   f32    — bit-identical to the no-cache FP32 reference (lossless readback);
//   others — finite, cos>0.99 vs f32, and NOT bit-identical (the quantization
//            error is in the prefill math; before D3 a one-shot prefill
//            bypassed the cache entirely and was bit-identical to FP32).
static Tensor run_prefill_only(const std::string& cache_type, bool with_cache) {
    SyntheticModel::Config config;
    config.n_layer = 2;
    config.n_embd = 64;
    config.n_head = 2;      // head_dim = 32 (divisible by 32 for block types)
    config.n_head_kv = 2;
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
    if (with_cache) executor.init_kv_cache(config.ctx_size, cache_type);

    llama_batch prefill_batch = llama_batch::init(4, 1);
    prefill_batch.add_token(10, 0, 0, false);
    prefill_batch.add_token(20, 1, 0, false);
    prefill_batch.add_token(30, 2, 0, false);
    // Flag the last token: prefill logits are compacted to flagged rows.
    prefill_batch.add_token(40, 3, 0, true);
    return executor.prefill(prefill_batch);
}

TEST(turbo_prefill_uses_cache_type) {
    // Prefill logits are compacted to the flagged rows — only the last token.
    const int n = 1 /*flagged token*/ * 1000 /*vocab*/;
    Tensor ref = run_prefill_only("f32", /*with_cache=*/false);
    Tensor f32 = run_prefill_only("f32", /*with_cache=*/true);
    auto* ref_ptr = static_cast<const float*>(ref.data_ptr());
    auto* f32_ptr = static_cast<const float*>(f32.data_ptr());
    // f32 readback is lossless: cached prefill == raw FP32 prefill, bit-for-bit.
    for (int i = 0; i < n; ++i) CHECK(f32_ptr[i] == ref_ptr[i]);

    for (const char* type : {"f16", "bf16", "q8_0", "q4_0"}) {
        Tensor v = run_prefill_only(type, /*with_cache=*/true);
        auto* v_ptr = static_cast<const float*>(v.data_ptr());
        bool finite = true;
        bool identical = true;
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (int i = 0; i < n; ++i) {
            if (!std::isfinite(v_ptr[i])) finite = false;
            if (v_ptr[i] != f32_ptr[i]) identical = false;
            dot += static_cast<double>(v_ptr[i]) * f32_ptr[i];
            na += static_cast<double>(v_ptr[i]) * v_ptr[i];
            nb += static_cast<double>(f32_ptr[i]) * f32_ptr[i];
        }
        CHECK(finite);
        CHECK(!identical);  // the quant is in the prefill math, not just storage
        float cos = static_cast<float>(dot / std::sqrt(na * nb));
        CHECK(cos > 0.99f);
    }
}

TEST_MAIN()
