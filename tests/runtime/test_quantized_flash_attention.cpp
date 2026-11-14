// Coverage:
//   D3 quantized attention: dispatch_flash_attention_quant (CPU + Metal) with
//   K/V kept in KV-cache-type storage (f32/f16/bf16/q8_0/q4_0/q5_0/q4_1/q5_1),
//   driven end-to-end through the paged KV view exactly the way the executor's
//   step 5 does (store_key -> raw_key_row/raw_value_row -> one compact staging
//   buffer), compared against dispatch_flash_attention on the dequantized K/V
//   (load_key). Same dequant values + same op order => bit-exact is the
//   contract. Metal is cross-checked against CPU with a float tolerance
//   (MSL exp() and libm exp() need not agree at the last bit).
//
// Run: ctest --output-on-failure -R runtime_quantized_flash_attention
#include "tekom/test/test_common.h"

#ifdef HAVE_METAL
#include "tekom/backend/metal/metal_backend.h"
#endif
#include "tekom/backend/cpu/cpu_backend.h"
#include "tekom/model/llama_context.h"
#include "tekom/core/quant_block.h"
#include "tekom/core/types.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

using namespace tekom;
using namespace tekom::test;

static uint64_t rng_state = 0x2545F4914F6CDD1Dull;
static uint32_t rng() {
    rng_state ^= rng_state >> 12;
    rng_state ^= rng_state << 25;
    rng_state ^= rng_state >> 27;
    return static_cast<uint32_t>(rng_state);
}

// Deterministic row of O(0.5) magnitudes so scores stay small and exp() stable
// (global rng state keeps the whole run reproducible).
static std::vector<float> make_row(size_t n) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
        v[i] = (static_cast<float>(rng() % 21) - 10.0f) * 0.05f;
    }
    return v;
}

// Bit-exact float comparison (memcmp-style; distinguishes ±0).
static bool bit_exact(const float* a, const float* b, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, &a[i], sizeof(uint32_t));
        std::memcpy(&ub, &b[i], sizeof(uint32_t));
        if (ua != ub) return false;
    }
    return true;
}

// NaN guard: a fully-NaN output is bit-identical to another NaN output and
// max_rel_err skips NaN silently (std::max returns the non-NaN operand), so
// without this a kernel that never wrote would "pass". Finite input + identity
// positions can never produce NaN, so any NaN is a kernel/launch bug.
static bool all_finite(const float* a, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i])) return false;
    }
    return true;
}

static double max_rel_err(const float* a, const float* b, size_t n) {
    double err = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double e = std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i])) /
                   std::fmax(1.0, std::abs(static_cast<double>(a[i])));
        err = std::max(err, e);
    }
    return err;
}

static const char* kTypeNames[] = {"f32", "f16", "bf16", "q8_0", "q4_0", "q5_0", "q4_1", "q5_1"};
static const QuantType kTypes[] = {
    QuantType::FP32, QuantType::F16, QuantType::BF16, QuantType::Q8_0,
    QuantType::Q4_0, QuantType::Q5_0, QuantType::Q4_1, QuantType::Q5_1,
};
static const int kNumTypes = 8;

// Problem shape: GQA 4 query heads -> 2 KV heads, head_dim 32 (divisible by
// the qk=32 block types), 7 cached tokens, 3 current query tokens.
static const int kNHeads = 4;
static const int kNKvHeads = 2;
static const int kHeadDim = 32;
static const int kSeqK = 7;
static const int kSeqQ = 3;

// Build one type's fixture the way the executor does: store FP32 K/V rows into
// the (typed) paged view, copy the raw rows into one compact staging buffer,
// and load_key/load_value the dequantized reference K/V.
struct Fixture {
    std::vector<uint8_t> k_raw, v_raw;              // [seq_k][row_bytes]
    std::vector<float> k_ref, v_ref;                // [seq_k][n_kv][head_dim]
    std::vector<float> q;                           // [seq_q][n_heads][head_dim]
    std::vector<int32_t> positions;                 // [seq_k], identity
};

static void fill_fixture(const char* name, Fixture& f) {
    llama_kv_cache_view view(1, kNKvHeads, kHeadDim, kSeqK, 4);
    view.set_cache_type(name);
    // Every token in a block gets the block's entry (mirrors the executor's
    // step 4 — the first token allocates, the rest share its block).
    for (int t = 0; t < kSeqK; ++t) {
        if (t % 4 == 0) {
            int32_t b = view.alloc_block();
            REQUIRE(b >= 0);
            view.set_block_table_entry(t, b);
        } else {
            view.set_block_table_entry(t, view.block_table_entry(t - 1));
        }
        view.set_block_offset(t, t % 4);
    }
    for (int t = 0; t < kSeqK; ++t) {
        std::vector<float> kr = make_row(kNKvHeads * kHeadDim);
        std::vector<float> vr = make_row(kNKvHeads * kHeadDim);
        view.store_key(t, 0, kr.data());
        view.store_value(t, 0, vr.data());
    }
    const size_t row_bytes = view.kv_bytes_per_token_layer();
    f.k_raw.assign(kSeqK * row_bytes, 0);
    f.v_raw.assign(kSeqK * row_bytes, 0);
    f.k_ref.assign(kSeqK * kNKvHeads * kHeadDim, 0.0f);
    f.v_ref.assign(f.k_ref.size(), 0.0f);
    for (int t = 0; t < kSeqK; ++t) {
        const uint8_t* rk = view.raw_key_row(t, 0);
        const uint8_t* rv = view.raw_value_row(t, 0);
        REQUIRE(rk != nullptr);
        REQUIRE(rv != nullptr);
        std::memcpy(f.k_raw.data() + static_cast<size_t>(t) * row_bytes, rk, row_bytes);
        std::memcpy(f.v_raw.data() + static_cast<size_t>(t) * row_bytes, rv, row_bytes);
        REQUIRE(view.load_key(t, 0, f.k_ref.data() + static_cast<size_t>(t) * kNKvHeads * kHeadDim));
        REQUIRE(view.load_value(t, 0, f.v_ref.data() + static_cast<size_t>(t) * kNKvHeads * kHeadDim));
    }
    f.q = make_row(kSeqQ * kNHeads * kHeadDim);
    for (int t = 0; t < kSeqK; ++t) f.positions.push_back(t);
}

// CPU: quantized-KV dispatch must be bit-exact with the FP32 dispatch on the
// dequantized K/V, for every cache type.
TEST(cpu_flash_attention_quant_all_types) {
    CpuBackend cpu;
    const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
    for (int ti = 0; ti < kNumTypes; ++ti) {
        const QuantType qt = kTypes[ti];
        Fixture f;
        fill_fixture(kTypeNames[ti], f);
        const size_t n_out = kSeqQ * kNHeads * kHeadDim;
        std::vector<float> out_q(n_out, 0.0f), out_f(n_out, 0.0f);
        cpu.dispatch_flash_attention_quant(
            f.q.data(), f.k_raw.data(), f.v_raw.data(), out_q.data(), qt,
            1, kNHeads, kNKvHeads, kSeqQ, kSeqK, kHeadDim, scale, true, f.positions.data());
        cpu.dispatch_flash_attention(
            f.q.data(), f.k_ref.data(), f.v_ref.data(), out_f.data(),
            1, kNHeads, kNKvHeads, kSeqQ, kSeqK, kHeadDim, scale, true, f.positions.data());
        REQUIRE(all_finite(out_q.data(), n_out));
        REQUIRE(all_finite(out_f.data(), n_out));
        std::cout << "  " << kTypeNames[ti] << ": bit-exact = " << (bit_exact(out_q.data(), out_f.data(), n_out) ? "yes" : "NO") << std::endl;
        REQUIRE(bit_exact(out_q.data(), out_f.data(), n_out));
    }
}

// The capability is advertised, the op name resolves, and a non-KV-cache
// quant type (a weight type the cache can never hold) throws.
TEST(flash_attention_quant_caps) {
    CpuBackend cpu;
    REQUIRE(cpu.capabilities().flash_attention_quant);
    REQUIRE(cpu.capabilities().supports("flash_attention_quant"));
    bool threw = false;
    std::vector<float> q(kSeqQ * kNHeads * kHeadDim, 0.0f), out(kSeqQ * kNHeads * kHeadDim, 0.0f);
    std::vector<uint8_t> raw(4, 0);
    try {
        cpu.dispatch_flash_attention_quant(q.data(), raw.data(), raw.data(), out.data(),
                                           QuantType::Q4_K, 1, kNHeads, kNKvHeads,
                                           kSeqQ, kSeqK, kHeadDim, 1.0f, true, nullptr);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    REQUIRE(threw);
}

// Metal: same fixture; the quantized kernel must be bit-exact with the FP32
// kernel on dequantized K/V (same kernel, only the K/V read path differs), and
// within float tolerance of the CPU quantized result (cross-checks the MSL
// dequant expressions against CPU dequant_element for all 8 types).
TEST(metal_flash_attention_quant_all_types) {
#ifdef HAVE_METAL
    if (!MetalBackend::is_available()) {
        std::cout << "  SKIP: Metal not available on this machine" << std::endl;
        return;
    }
    CpuBackend cpu;
    MetalBackend metal;
    if (!metal.capabilities().flash_attention_quant) {
        std::cout << "  SKIP: Metal does not advertise flash_attention_quant yet" << std::endl;
        return;
    }
    const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
    for (int ti = 0; ti < kNumTypes; ++ti) {
        const QuantType qt = kTypes[ti];
        Fixture f;
        fill_fixture(kTypeNames[ti], f);
        const size_t n_out = kSeqQ * kNHeads * kHeadDim;
        std::vector<float> out_mq(n_out, 0.0f), out_mf(n_out, 0.0f), out_cq(n_out, 0.0f);
        metal.dispatch_flash_attention_quant(
            f.q.data(), f.k_raw.data(), f.v_raw.data(), out_mq.data(), qt,
            1, kNHeads, kNKvHeads, kSeqQ, kSeqK, kHeadDim, scale, true, f.positions.data());
        metal.dispatch_flash_attention(
            f.q.data(), f.k_ref.data(), f.v_ref.data(), out_mf.data(),
            1, kNHeads, kNKvHeads, kSeqQ, kSeqK, kHeadDim, scale, true, f.positions.data());
        cpu.dispatch_flash_attention_quant(
            f.q.data(), f.k_raw.data(), f.v_raw.data(), out_cq.data(), qt,
            1, kNHeads, kNKvHeads, kSeqQ, kSeqK, kHeadDim, scale, true, f.positions.data());
        REQUIRE(all_finite(out_mq.data(), n_out));
        REQUIRE(all_finite(out_mf.data(), n_out));
        REQUIRE(all_finite(out_cq.data(), n_out));
        const double cross_err = max_rel_err(out_mq.data(), out_cq.data(), n_out);
        std::cout << "  " << kTypeNames[ti] << ": bit-exact vs FP32 = "
                  << (bit_exact(out_mq.data(), out_mf.data(), n_out) ? "yes" : "NO")
                  << ", cross-backend rel err = " << cross_err << std::endl;
        REQUIRE(bit_exact(out_mq.data(), out_mf.data(), n_out));
        REQUIRE(cross_err < 1e-6);
    }
#else
    std::cout << "  SKIP: built without HAVE_METAL" << std::endl;
#endif
}

TEST_MAIN()
