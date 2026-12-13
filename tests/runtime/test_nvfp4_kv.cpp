// Coverage:
//   NVFP4 KV cache type (`nvfp4`/`fp4`) — 9 bytes per 16-value block (4.5 bpw),
//   the vLLM/SGLang COMPRESSED_KV convention (reference: splash
//   runtime/metal/kernels/common/kv_nvfp4.h). NOT the GGUF weight type
//   NVFP4=40 ({d[4];qs[32]} 36B/64, scale-first, j/j+8 nibble pairing).
//     * codec golden blocks (hand-computed): all-zero → scale byte 0x01 +
//       zeros; single 1.0 spike → byte 0x23, decode 1.03125 exactly (E2M1
//       grid 6 × scale 11/64); all -6.0 → byte 0x38, -6.0 exactly; saturation
//       (100.0 alone) → byte 0x58, 96.0 (= 6 × scale 16); a NaN or Inf value
//       → the 0x7F marker byte and EVERY element of the block decodes NaN.
//       Random-pattern round-trip: cosine + the absolute error bound.
//     * KV view: nvfp4 store_key/load_key round-trip, exact memory accounting
//       (turbo < nvfp4 < q8_0 < f16 < f32), type-name validation and the
//       head_dim % 16 guard.
//     * end-to-end: synthetic-model prefill+decode with the nvfp4 cache vs the
//       f32 baseline (finite, cosine, quant actually in the math).
//     * CPU<->Metal parity (the executor routes nvfp4 through the shared
//       FP32-build flash path — in-kernel dequant is a recorded follow-up).
// Run: ctest --output-on-failure -R runtime_test_nvfp4_kv
#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>
#include <vector>

#include "tekom/runtime/transformer_executor.h"
#include "tekom/test/test_graph.h"
#include "tekom/test/test_common.h"
#include "tekom/test/synthetic_model.h"
#include "tekom/core/types.h"
#include "tekom/core/quant_block.h"
#include "tekom/core/tensor.h"
#include "tekom/core/memory.h"
#include "tekom/backend/cpu/cpu_backend.h"
#include "tekom/backend/cpu/cpu_allocator.h"
#include "tekom/model/llama_context.h"
#ifdef HAVE_METAL
#include "tekom/backend/metal/metal_backend.h"
#endif

using namespace tekom;
using namespace tekom::test;

// Deterministic pseudo-random float in [-1, 1).
static float frand(size_t& s) {
    s = s * 6364136223846793005ull + 1442695040888963407ull;
    return static_cast<float>((s >> 40) & 0xFFFFFF) / static_cast<float>(1ull << 24) * 2.0f - 1.0f;
}

static double cosine(const float* a, const float* b, int n) {
    double dot = 0, na = 0, nb = 0;
    for (int i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    return dot / std::sqrt(na * nb);
}

// ── codec: golden blocks (hand-computed from the reference algorithm) ────
TEST(nvfp4_codec_golden_blocks) {
    uint8_t blk[9];
    float x[16], out;

    // All zeros: y clamps to the 2^-9 floor → scale byte 0x01; codes 0 → 0.
    std::memset(x, 0, sizeof(x));
    quantize_block(QuantType::NVFP4_KV, x, blk);
    CHECK(blk[8] == 0x01);
    for (int i = 0; i < 16; ++i) CHECK(dequant_element(QuantType::NVFP4_KV, blk, i) == 0.0f);

    // Spike [1.0, 0...]: y = 1/6 → quantum 2^-6 → scale = 11×2^-6 = 0.171875
    // → byte = half(0.171875/256) >> 7 = 0x23. The spike lands on E2M1 code 7
    // (magnitude 6): 6 × 11/64 = 1.03125 exactly; byte 0 low nibble = code 7.
    std::memset(x, 0, sizeof(x));
    x[0] = 1.0f;
    quantize_block(QuantType::NVFP4_KV, x, blk);
    CHECK(blk[8] == 0x23);
    CHECK((blk[0] & 0x0F) == 7);
    out = dequant_element(QuantType::NVFP4_KV, blk, 0);
    CHECK(out == 1.03125f);
    for (int i = 1; i < 16; ++i) CHECK(dequant_element(QuantType::NVFP4_KV, blk, i) == 0.0f);

    // All -6.0: y = 1 → scale 1.0 → byte = half(1/256) >> 7 = 0x38. Codes 15
    // (magnitude 7 + sign): kvalues 2×E2M1 = -12 with the ×0.5 UE4M3 decode
    // convention → -12 × 0.5 = -6.0 exactly. Every byte 0xFF.
    for (int i = 0; i < 16; ++i) x[i] = -6.0f;
    quantize_block(QuantType::NVFP4_KV, x, blk);
    CHECK(blk[8] == 0x38);
    CHECK(blk[0] == 0xFF);
    for (int i = 0; i < 16; ++i) CHECK(dequant_element(QuantType::NVFP4_KV, blk, i) == -6.0f);

    // Saturation: 100.0 alone → y = 50/3 → quantum 2 → scale 16 → byte 0x58.
    // Code 7 (6 × 16 = 96): values above 6×scale saturate to the grid top.
    std::memset(x, 0, sizeof(x));
    x[0] = 100.0f;
    quantize_block(QuantType::NVFP4_KV, x, blk);
    CHECK(blk[8] == 0x58);
    out = dequant_element(QuantType::NVFP4_KV, blk, 0);
    CHECK(out == 96.0f);

    // Non-finite block: any NaN or Inf → the 0x7F marker; every element
    // decodes NaN (the Splash/vLLM convention: non-finite blocks read back
    // non-finite, like a BF16 page's would).
    std::memset(x, 0, sizeof(x));
    x[3] = std::numeric_limits<float>::quiet_NaN();
    quantize_block(QuantType::NVFP4_KV, x, blk);
    CHECK(blk[8] == 0x7F);
    for (int i = 0; i < 16; ++i)
        CHECK(std::isnan(dequant_element(QuantType::NVFP4_KV, blk, i)));

    std::memset(x, 0, sizeof(x));
    x[5] = std::numeric_limits<float>::infinity();
    quantize_block(QuantType::NVFP4_KV, x, blk);
    CHECK(blk[8] == 0x7F);
    for (int i = 0; i < 16; ++i)
        CHECK(std::isnan(dequant_element(QuantType::NVFP4_KV, blk, i)));
}

// ── codec: random-pattern round-trip within the error bound ──────────────
TEST(nvfp4_codec_roundtrip) {
    size_t s = 12345;
    double cs_sum = 0;
    int blocks = 0;
    double worst_rel = 0;
    for (int t = 0; t < 64; ++t) {
        float x[16], back[16];
        float amax = 0;
        for (int i = 0; i < 16; ++i) { x[i] = frand(s); amax = std::max(amax, std::fabs(x[i])); }
        uint8_t blk[9];
        quantize_block(QuantType::NVFP4_KV, x, blk);
        for (int i = 0; i < 16; ++i) back[i] = dequant_element(QuantType::NVFP4_KV, blk, i);
        const double cs = cosine(x, back, 16);
        cs_sum += cs;
        ++blocks;
        // Error bound: the E2M1 grid error is ≤ one scale (≤ ~amax/6 rounded,
        // or the 2^-9 floor for tiny blocks); 0.25×amax + 2^-8 is generous
        // but catches any scale-application bug (those err by ~amax).
        for (int i = 0; i < 16; ++i) {
            const double err = std::fabs(static_cast<double>(x[i]) - back[i]);
            const double bound = 0.25 * amax + 0.00390625;  // 2^-8
            CHECK(err <= bound);
            if (amax > 0.25f) worst_rel = std::max(worst_rel, err / amax);
        }
    }
    std::cout << "  nvfp4 roundtrip cos=" << cs_sum / blocks
              << " worst_rel_err=" << worst_rel << std::endl;
    CHECK(cs_sum / blocks > 0.98);
}

// ── view level: store/load round-trip through the paged cache ───────────
TEST(nvfp4_kv_roundtrip) {
    llama_kv_cache_view view(1, 2, 64, 32, 8);
    view.set_cache_type("nvfp4");
    CHECK(view.cache_quant_type() == QuantType::NVFP4_KV);
    const int32_t b = view.alloc_block();
    CHECK(b >= 0);
    view.set_block_table_entry(0, 0, b);
    view.set_block_offset(0, 0, 0);
    const int n = 2 * 64;  // n_head_kv × head_dim
    std::vector<float> src(n), dst(n);
    size_t s = 777;
    for (int i = 0; i < n; ++i) src[i] = frand(s);
    view.store_key(0, 0, 0, src.data());
    view.store_value(0, 0, 0, src.data());
    CHECK(view.load_key(0, 0, 0, dst.data()));
    const double cs = cosine(src.data(), dst.data(), n);
    std::cout << "  kv round-trip cos=" << cs << std::endl;
    CHECK(cs > 0.98);
    for (int i = 0; i < n; ++i) CHECK(std::isfinite(dst[i]));
}

// ── memory accounting: exact bytes + compression ordering ────────────────
TEST(nvfp4_kv_memory_and_compression) {
    // n_layer=2, n_head_kv=4, head_dim=128, max_tokens=64, block_size=16.
    const int total_blocks = 4;
    auto total_for = [](const std::string& type) {
        llama_kv_cache_view view(2, 4, 128, 64, 16);
        view.set_cache_type(type);
        return view.memory_total_bytes();
    };
    const size_t nvfp4_total = total_for("nvfp4");
    const size_t turbo_total = total_for("turbo");
    const size_t q8_total = total_for("q8_0");
    const size_t f16_total = total_for("f16");
    const size_t f32_total = total_for("f32");

    // Exact: key+value × blocks × tokens × layers × heads × row bytes, with
    // row bytes = (128/16) × 9 = 72 (9 B per 16-value block).
    const size_t expect = 2 * total_blocks * 16 * 2 * 4 * 72;
    CHECK(nvfp4_total == expect);
    std::cout << "  nvfp4 bpw = " << 8.0 * 72 / 128 << std::endl;
    CHECK(turbo_total < nvfp4_total);   // turbo ~3.125 bpw is smaller
    CHECK(nvfp4_total < q8_total);      // 4.5 < 8.5
    CHECK(q8_total < f16_total);
    CHECK(f16_total < f32_total);
}

// ── type-name validation + the head_dim % 16 guard ──────────────────────
TEST(nvfp4_kv_type_validation) {
    for (const char* alias : {"nvfp4", "fp4", "NVFP4", "Fp4"}) {
        llama_kv_cache_view view(1, 2, 64, 32, 8);
        view.set_cache_type(alias);
        CHECK(view.cache_quant_type() == QuantType::NVFP4_KV);
    }
    // 24 % 16 != 0 → rejected by the shared block-type guard.
    llama_kv_cache_view bad(1, 2, 24, 32, 8);
    bool threw = false;
    try { bad.set_cache_type("nvfp4"); } catch (const std::runtime_error&) { threw = true; }
    CHECK(threw);
    // 16 is the minimum aligned head_dim → accepted.
    llama_kv_cache_view ok(1, 2, 16, 32, 8);
    ok.set_cache_type("nvfp4");
    CHECK(ok.cache_quant_type() == QuantType::NVFP4_KV);
    // Unknown names still throw.
    threw = false;
    try { llama_kv_cache_view v(1, 2, 64, 32, 8); v.set_cache_type("nvfp5"); }
    catch (const std::runtime_error&) { threw = true; }
    CHECK(threw);
}

// ── end-to-end: synthetic prefill+decode vs the f32 baseline ────────────
// Synthetic-model config (head_dim = 64/2 = 32, divisible by 16).
static SyntheticModel::Config nvfp4_config() {
    SyntheticModel::Config config;
    config.n_layer = 2;
    config.n_embd = 64;
    config.n_head = 2;
    config.n_head_kv = 2;
    config.n_ff = 128;
    config.n_vocab = 1000;
    config.ctx_size = 256;
    config.block_size = 8;
    return config;
}

static Tensor run_prefill_decode_cpu(const std::string& cache_type) {
    SyntheticModel::Config config = nvfp4_config();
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
    return executor.decode(decode_batch);
}

TEST(nvfp4_kv_e2e_prefill_decode) {
    Tensor baseline = run_prefill_decode_cpu("f32");
    auto* base_ptr = static_cast<const float*>(baseline.data_ptr());
    Tensor nv = run_prefill_decode_cpu("nvfp4");
    auto* nv_ptr = static_cast<const float*>(nv.data_ptr());

    bool finite = true;
    bool identical = true;
    for (int i = 0; i < 1000; ++i) {
        if (!std::isfinite(nv_ptr[i])) finite = false;
        if (nv_ptr[i] != base_ptr[i]) identical = false;
    }
    CHECK(finite);
    // The NVFP4 quant is in the math (FP32-build path), so it is NOT
    // bit-identical to f32 — but close.
    CHECK(!identical);
    const double cs = cosine(base_ptr, nv_ptr, 1000);
    std::cout << "  e2e nvfp4 vs f32 cos=" << cs << std::endl;
    CHECK(cs > 0.98);
}

// CPU<->Metal parity: the executor routes nvfp4 through the shared FP32-build
// flash path on both backends (the quant kernels have no NVFP4 dequant case —
// excluded like TURBO), so decode logits must agree to float tolerance.
TEST(nvfp4_cpu_metal_parity) {
    SyntheticModel::Config config = nvfp4_config();
    auto model = SyntheticModel(config).create_model();

    auto run = [&](IBackend* backend, std::shared_ptr<IMemoryAllocator> allocator) {
        ModelGraph graph = make_test_graph(config.n_layer, config.n_embd, config.n_head,
                                           config.n_head_kv, config.n_ff, config.n_vocab);
        TransformerExecutor executor(graph, config.ctx_size, config.block_size, backend, allocator);
        executor.load_weights(*model);
        executor.init_kv_cache(config.ctx_size, "nvfp4");
        llama_batch prefill_batch = llama_batch::init(4, 1);
        prefill_batch.add_token(10, 0, 0, false);
        prefill_batch.add_token(20, 1, 0, false);
        prefill_batch.add_token(30, 2, 0, false);
        prefill_batch.add_token(40, 3, 0, false);
        executor.prefill(prefill_batch);
        llama_batch decode_batch = llama_batch::init(1, 1);
        decode_batch.add_token(50, 4, 0, true);
        return executor.decode(decode_batch);
    };

    CpuBackend cpu_backend;
    std::shared_ptr<IMemoryAllocator> cpu_alloc = std::make_shared<CpuMemoryAllocator>();
    Tensor cpu_out = run(&cpu_backend, cpu_alloc);

#ifdef HAVE_METAL
    if (MetalBackend::is_available()) {
        MetalBackend metal_backend;
        std::shared_ptr<IMemoryAllocator> metal_alloc(
            metal_backend.allocator(), [](IMemoryAllocator*) {});
        Tensor metal_out = run(&metal_backend, metal_alloc);
        auto* c_ptr = static_cast<const float*>(cpu_out.data_ptr());
        auto* m_ptr = static_cast<const float*>(metal_out.data_ptr());
        double max_abs = 0.0;
        for (int i = 0; i < 1000; ++i)
            max_abs = std::max(max_abs, std::abs((double)m_ptr[i] - (double)c_ptr[i]));
        std::cout << "  CPU<->Metal nvfp4 decode max abs diff: " << max_abs << std::endl;
        CHECK(max_abs < 1e-3);
    } else {
        std::cout << "  SKIP: Metal not available on this machine" << std::endl;
    }
#else
    std::cout << "  SKIP: built without HAVE_METAL" << std::endl;
#endif
}

TEST_MAIN()