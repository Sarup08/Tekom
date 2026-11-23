// Coverage:
//   TurboQuant codebook KV cache (Q6) — the `turbo` cache type.
//     * codec: turbo_encode/turbo_decode round-trip (cosine + RMSE) for every
//       power-of-two head_dim, the fixed Lloyd-Max codebook (symmetric +
//       monotone), exact row-byte/compression accounting, the zero-row fast
//       path, and the power-of-two guard (non-pow2 d throws).
//     * KV view: turbo store_key/load_key round-trip, per-type memory
//       accounting vs the scalar types (turbo is the smallest), and type-name
//       validation (turbo/turboq/turboquant; non-power-of-two head_dim throws).
//     * end-to-end: synthetic-model prefill+decode with the turbo cache vs the
//       f32 baseline (finite, cosine, and the codebook quant is actually in the
//       prefill math — not bit-identical to f32).
//     * CPU<->Metal parity for the turbo path (the executor routes turbo to the
//       shared FP32-build flash path, so both backends must agree).
// Run: ctest --output-on-failure -R runtime_test_turbo_kv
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
#include "tekom/core/turbo_quant.h"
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

// Codec round-trip: for each power-of-two head_dim, encode/decode a random row
// and check cosine + per-element RMSE. Also validates the fixed codebook and
// the exact byte accounting.
TEST(turbo_codec_roundtrip) {
    // Codebook: 2^3 = 8 entries, symmetric and strictly increasing.
    const int nc = turbo_num_centroids();
    CHECK(turbo_bits() == 3);
    CHECK(nc == 8);
    const float* cb = turbo_codebook();
    for (int c = 0; c < nc / 2; ++c)
        CHECK(std::fabs(cb[c] + cb[nc - 1 - c]) < 1e-4f);  // symmetric
    for (int c = 1; c < nc; ++c)
        CHECK(cb[c] > cb[c - 1]);                          // strictly increasing

    size_t seed = 0xC0FFEEull;
    for (int d : {16, 32, 64, 128}) {
        const int rb = turbo_row_bytes(d);
        // Exact accounting: f16 scale (2B) + 3-bit index per element.
        CHECK(rb == 2 + (3 * d + 7) / 8);

        std::vector<float> x(d), xr(d, 0.0f);
        for (int i = 0; i < d; ++i) x[i] = frand(seed);
        std::vector<uint8_t> row(rb);
        turbo_encode(x.data(), d, row.data());
        turbo_decode(row.data(), d, xr.data());

        const double cs = cosine(x.data(), xr.data(), d);
        double sq = 0;
        for (int i = 0; i < d; ++i) { double e = x[i] - xr[i]; sq += e * e; }
        const double rmse = std::sqrt(sq / d);
        std::cout << "  codec d=" << d << " cos=" << cs << " rmse=" << rmse
                  << " bytes=" << rb << " (" << 8.0 * rb / d << " bpw)" << std::endl;
        CHECK(cs > 0.97);
        CHECK(std::isfinite(rmse));
    }

    // Zero row decodes to exactly zero (the s==0 fast path).
    {
        const int d = 64;
        std::vector<float> z(d, 0.0f), zr(d, -1.0f);
        std::vector<uint8_t> row(turbo_row_bytes(d));
        turbo_encode(z.data(), d, row.data());
        turbo_decode(row.data(), d, zr.data());
        for (int i = 0; i < d; ++i) CHECK(zr[i] == 0.0f);
    }
    // Non-power-of-two row length throws (the Walsh-Hadamard requirement).
    {
        bool threw = false;
        try { turbo_row_bytes(96); } catch (const std::runtime_error&) { threw = true; }
        CHECK(threw);
        std::vector<float> x(96, 1.0f); std::vector<uint8_t> row(40);
        threw = false;
        try { turbo_encode(x.data(), 96, row.data()); } catch (const std::runtime_error&) { threw = true; }
        CHECK(threw);
    }
}

// KV view round-trip: turbo store_key -> load_key is close to the source.
TEST(turbo_kv_roundtrip) {
    const int n_head_kv = 2, head_dim = 64;  // head_dim is a power of two
    llama_kv_cache_view view(1, n_head_kv, head_dim, 32, 8);
    view.set_cache_type("turbo");
    CHECK(view.cache_quant_type() == QuantType::TURBO);
    int32_t blk = view.alloc_block();
    view.set_block_table_entry(0, blk);
    view.set_block_offset(0, 0);

    const int n = n_head_kv * head_dim;
    std::vector<float> src(n), dst(n, 0.0f);
    size_t seed = 4242u;
    for (int i = 0; i < n; ++i) src[i] = frand(seed);
    view.store_key(0, 0, src.data());
    CHECK(view.load_key(0, 0, dst.data()));
    const double cs = cosine(src.data(), dst.data(), n);
    std::cout << "  kv round-trip cos=" << cs << std::endl;
    CHECK(cs > 0.95);

    // Values are finite and no value blew up (a corrupt decode often shows up
    // as a large magnitude).
    for (int i = 0; i < n; ++i) CHECK(std::isfinite(dst[i]));
}

// Memory accounting: turbo is the smallest of the cache types, and the exact
// per-token byte count is n_head_kv * turbo_row_bytes(head_dim).
TEST(turbo_kv_memory_and_compression) {
    // n_layer=2, n_head_kv=4, head_dim=128, max_tokens=64, block_size=16
    const int total_blocks = 4;
    auto total_for = [](const std::string& type) {
        llama_kv_cache_view view(2, 4, 128, 64, 16);
        view.set_cache_type(type);
        return view.memory_total_bytes();
    };
    const size_t turbo_total = total_for("turbo");
    const size_t q8_total = total_for("q8_0");
    const size_t f16_total = total_for("f16");
    const size_t f32_total = total_for("f32");

    // Exact: key+value, 2 layers, 4 blocks * 16 tokens * 4 heads * row_bytes(128).
    const size_t expect = 2 * total_blocks * 16 * 2 * 4 * turbo_row_bytes(128);
    CHECK(turbo_total == expect);
    std::cout << "  turbo bytes/token/layer = " << turbo_row_bytes(128) * 4
              << " (128-dim, 4 heads); bpw = "
              << 8.0 * turbo_row_bytes(128) / 128 << std::endl;
    CHECK(turbo_total < q8_total);
    CHECK(q8_total < f16_total);
    CHECK(f16_total < f32_total);
}

// Type-name validation: the turbo aliases map to TURBO (case-insensitive), and
// a non-power-of-two head_dim is rejected for turbo.
TEST(turbo_kv_type_validation) {
    for (const char* alias : {"turbo", "turboq", "turboquant", "TURBO", "TurboQuant"}) {
        llama_kv_cache_view view(1, 2, 64, 32, 8);
        view.set_cache_type(alias);
        CHECK(view.cache_quant_type() == QuantType::TURBO);
    }
    // 96 is not a power of two -> turbo_row_bytes throws inside set_cache_type.
    llama_kv_cache_view bad(1, 2, 96, 32, 8);
    bool threw = false;
    try { bad.set_cache_type("turbo"); } catch (const std::runtime_error&) { threw = true; }
    CHECK(threw);
    // 16 is a power of two -> accepted.
    llama_kv_cache_view ok(1, 2, 16, 32, 8);
    ok.set_cache_type("turbo");
    CHECK(ok.cache_quant_type() == QuantType::TURBO);
    // Unknown type still throws.
    threw = false;
    try { llama_kv_cache_view v(1, 2, 64, 32, 8); v.set_cache_type("turbo2"); }
    catch (const std::runtime_error&) { threw = true; }
    CHECK(threw);
}

// Synthetic-model config (head_dim = 64/2 = 32, a power of two).
static SyntheticModel::Config turbo_config() {
    SyntheticModel::Config config;
    config.n_layer = 2;
    config.n_embd = 64;
    config.n_head = 2;      // head_dim = 32 (power of two)
    config.n_head_kv = 2;
    config.n_ff = 128;
    config.n_vocab = 1000;
    config.ctx_size = 256;
    config.block_size = 8;
    return config;
}

// Prefill 4 + decode 1, returning the decode logits, for a given cache type.
static Tensor run_prefill_decode_cpu(const std::string& cache_type) {
    SyntheticModel::Config config = turbo_config();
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

TEST(turbo_kv_e2e_prefill_decode) {
    Tensor baseline = run_prefill_decode_cpu("f32");
    auto* base_ptr = static_cast<const float*>(baseline.data_ptr());
    Tensor turbo = run_prefill_decode_cpu("turbo");
    auto* t_ptr = static_cast<const float*>(turbo.data_ptr());

    bool finite = true;
    bool identical = true;
    for (int i = 0; i < 1000; ++i) {
        if (!std::isfinite(t_ptr[i])) finite = false;
        if (t_ptr[i] != base_ptr[i]) identical = false;
    }
    CHECK(finite);
    // The codebook quant is in the math, so turbo is NOT bit-identical to f32…
    CHECK(!identical);
    // …but close.
    const double cs = cosine(base_ptr, t_ptr, 1000);
    std::cout << "  e2e turbo vs f32 cos=" << cs << std::endl;
    CHECK(cs > 0.98);
}

// CPU<->Metal parity: the executor routes turbo through the shared FP32-build
// flash path on both backends, so the decode logits must agree to float
// tolerance (the KV encode/decode is pure-CPU and identical on both legs).
TEST(turbo_cpu_metal_parity) {
    SyntheticModel::Config config = turbo_config();
    auto model = SyntheticModel(config).create_model();

    auto run = [&](IBackend* backend, std::shared_ptr<IMemoryAllocator> allocator) {
        ModelGraph graph = make_test_graph(config.n_layer, config.n_embd, config.n_head,
                                           config.n_head_kv, config.n_ff, config.n_vocab);
        TransformerExecutor executor(graph, config.ctx_size, config.block_size, backend, allocator);
        executor.load_weights(*model);
        executor.init_kv_cache(config.ctx_size, "turbo");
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
        // Non-owning: the stack-local backend outlives the executor in `run`.
        std::shared_ptr<IMemoryAllocator> metal_alloc(
            metal_backend.allocator(), [](IMemoryAllocator*) {});
        Tensor metal_out = run(&metal_backend, metal_alloc);
        auto* c_ptr = static_cast<const float*>(cpu_out.data_ptr());
        auto* m_ptr = static_cast<const float*>(metal_out.data_ptr());
        double max_abs = 0.0;
        for (int i = 0; i < 1000; ++i)
            max_abs = std::max(max_abs, std::abs((double)m_ptr[i] - (double)c_ptr[i]));
        std::cout << "  CPU<->Metal turbo decode max abs diff: " << max_abs << std::endl;
        CHECK(max_abs < 1e-3);
    } else {
        std::cout << "  SKIP: Metal not available on this machine" << std::endl;
    }
#else
    std::cout << "  SKIP: built without HAVE_METAL" << std::endl;
#endif
}

TEST_MAIN()
