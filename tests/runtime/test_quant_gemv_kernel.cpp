// Coverage:
//   bit-identity of the dedicated hoisted GEMV kernels (gemv_q4_0_hoisted,
//   gemv_q8_0_hoisted, gemv_q4_k_hoisted, gemv_q6_k_hoisted, gemv_iq1_s_hoisted,
//   gemv_iq2_xxs_hoisted, gemv_iq2_xs_hoisted, gemv_iq2_s_hoisted,
//   gemv_iq3_xxs_hoisted, gemv_iq3_s_hoisted, gemv_iq1_m_hoisted,
//   gemv_iq4_xs_hoisted) against the uniform per-element path
//   (dequant_element per element) for Q4_0/Q8_0/Q4_K/Q6_K + the IQ family
//   (IQ1_S/IQ2_XXS closed the 0c8ede5 gap; IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/IQ1_M/
//   IQ4_XS are the 2026-12-06 hoist extension).
//
// Why this exists: the golden test (test_quant_golden) locks byte-exact dequant
// against the reference, but it cannot catch a scale-hoisting bug in the GEMV kernels
// (e.g. a wrong scale application, a dropped dmin, or a nibble/scale-index slip)
// because both the kernel and a naive reference would share the same dequant math.
// This test instead feeds a deterministic byte pattern, computes the GEMV two ways
// — (a) the new dedicated hoisted kernel, (b) a reference that calls dequant_element
// per element (the old uniform approach) — and checks the float BITS are identical.
//
// Codegen sensitivity: the TSan lane excludes this test (sanitize_check.sh) —
// under TSan instrumentation IQ3_XXS/IQ3_S contract FMA differently than the
// reference (1-ULP-class drift). The PLAIN build is the bit-identity enforcer.
//
// Run: ctest --output-on-failure -R runtime_quant_gemv_kernel
#include "tekom/test/test_common.h"
#include "tekom/backend/cpu/cpu_backend.h"
#include "tekom/core/quant_block.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

using namespace tekom;

// ── Deterministic data (ported from goldenref/bench_gemv.cpp) ────────────────
static uint64_t rng_state = 0x9E3779B97F4A7C15ull;
static uint64_t rng() {
    rng_state ^= rng_state >> 12;
    rng_state ^= rng_state << 25;
    rng_state ^= rng_state >> 27;
    return rng_state;
}
// A normal (non-denormal/inf) f16 so f16_to_float takes its fast path, as with
// real weights. This keeps the bit-identity check well-defined (no NaN/Inf).
static uint16_t rand_f16() {
    uint32_t exp  = 1 + (rng() % 30);      // 1..30
    uint32_t mant = rng() & 0x3FF;
    uint32_t sign = rng() & 1u;
    return static_cast<uint16_t>((sign << 15) | (exp << 10) | mant);
}
static void put_f16(uint8_t* p, uint16_t h) { p[0] = h & 0xFF; p[1] = h >> 8; }

// Fill one block with a deterministic byte pattern, then force the f16 scale
// field(s) to normal values (realistic fast-path scales).
static void fill_block(QuantType t, uint8_t* blk) {
    const int bb = quant_layout(t).block_bytes;
    for (int i = 0; i < bb; ++i) blk[i] = static_cast<uint8_t>(rng() & 0xFF);
    switch (t) {
        case QuantType::Q4_0: put_f16(blk + 0, rand_f16()); break;             // d
        case QuantType::Q8_0: put_f16(blk + 0, rand_f16()); break;             // d
        case QuantType::Q4_K: put_f16(blk + 0, rand_f16()); put_f16(blk + 2, rand_f16()); break;  // d,dmin
        case QuantType::Q6_K: put_f16(blk + 208, rand_f16()); break;           // d
        case QuantType::IQ1_S: put_f16(blk + 0, rand_f16()); break;             // d
        case QuantType::IQ2_XXS: put_f16(blk + 0, rand_f16()); break;           // d
        case QuantType::IQ2_XS: put_f16(blk + 0, rand_f16()); break;            // d
        case QuantType::IQ2_S: put_f16(blk + 0, rand_f16()); break;             // d
        case QuantType::IQ3_XXS: put_f16(blk + 0, rand_f16()); break;           // d
        case QuantType::IQ3_S: put_f16(blk + 0, rand_f16()); break;             // d
        case QuantType::IQ4_XS: put_f16(blk + 0, rand_f16()); break;            // d
        case QuantType::IQ1_M: {  // scale = one f16 nibble-packed across u16[4] at blk+48
            const uint16_t h = static_cast<uint16_t>(rand_f16() & 0x7FFF);      // positive, normal
            const uint16_t sc[4] = {
                static_cast<uint16_t>((h & 0xF) << 12),
                static_cast<uint16_t>(((h >> 4) & 0xF) << 8),
                static_cast<uint16_t>(((h >> 8) & 0xF) << 4),
                h,
            };
            for (int k = 0; k < 4; ++k) {
                blk[48 + 2 * k] = static_cast<uint8_t>(sc[k] & 0xFF);
                blk[49 + 2 * k] = static_cast<uint8_t>(sc[k] >> 8);
            }
            break;
        }
        default: break;
    }
}

static uint32_t float_bits(float f) {
    uint32_t b;
    std::memcpy(&b, &f, sizeof(b));
    return b;
}

// The old uniform per-element path: dequant_element per element (scale re-decoded
// per element). This is the reference the hoisted kernels must match bit-for-bit.
static void ref_gemv(QuantType q, const uint8_t* A, const float* x, float* y,
                     int64_t n_rows, int64_t n_cols) {
    QuantLayout L = quant_layout(q);
    for (int64_t r = 0; r < n_rows; ++r) {
        int64_t blocks = (n_cols + L.qk - 1) / L.qk;
        const uint8_t* row = A + r * blocks * L.block_bytes;
        float sum = 0.0f;
        for (int64_t b = 0; b < blocks; ++b) {
            const uint8_t* blk = row + b * L.block_bytes;
            for (int64_t i = 0; i < L.qk && b * L.qk + i < n_cols; ++i) {
                sum += dequant_element(q, blk, static_cast<int>(i)) * x[b * L.qk + i];
            }
        }
        y[r] = sum;
    }
}

// Route to the dedicated hoisted kernel for the given type.
static void run_hoisted(QuantType q, const uint8_t* A, const float* x, float* y,
                        int64_t n_rows, int64_t n_cols) {
    switch (q) {
        case QuantType::Q4_0: CpuBackend::gemv_q4_0_hoisted(A, x, y, n_rows, n_cols); break;
        case QuantType::Q8_0: CpuBackend::gemv_q8_0_hoisted(A, x, y, n_rows, n_cols); break;
        case QuantType::Q4_K: CpuBackend::gemv_q4_k_hoisted(A, x, y, n_rows, n_cols); break;
        case QuantType::Q6_K: CpuBackend::gemv_q6_k_hoisted(A, x, y, n_rows, n_cols); break;
        case QuantType::IQ1_S: CpuBackend::gemv_iq1_s_hoisted(A, x, y, n_rows, n_cols); break;
        case QuantType::IQ2_XXS: CpuBackend::gemv_iq2_xxs_hoisted(A, x, y, n_rows, n_cols); break;
        case QuantType::IQ2_XS: CpuBackend::gemv_iq2_xs_hoisted(A, x, y, n_rows, n_cols); break;
        case QuantType::IQ2_S: CpuBackend::gemv_iq2_s_hoisted(A, x, y, n_rows, n_cols); break;
        case QuantType::IQ3_XXS: CpuBackend::gemv_iq3_xxs_hoisted(A, x, y, n_rows, n_cols); break;
        case QuantType::IQ3_S: CpuBackend::gemv_iq3_s_hoisted(A, x, y, n_rows, n_cols); break;
        case QuantType::IQ1_M: CpuBackend::gemv_iq1_m_hoisted(A, x, y, n_rows, n_cols); break;
        case QuantType::IQ4_XS: CpuBackend::gemv_iq4_xs_hoisted(A, x, y, n_rows, n_cols); break;
        default: throw std::runtime_error("gemv_kernel test: unsupported type");
    }
}

// For each type, fill a deterministic buffer, compute the GEMV via the
// dedicated hoisted kernel and via the dequant_element reference, and check the
// output float bits are identical. Two column counts are exercised: K=256 (all
// blocks full) and K=300 (last block partial, exercising the b*qk+i<n_cols guard).
TEST(gemv_hoisted_bitidentical) {
    struct Spec { QuantType q; const char* name; };
    const Spec specs[] = {
        {QuantType::Q4_0, "Q4_0"},
        {QuantType::Q8_0, "Q8_0"},
        {QuantType::Q4_K, "Q4_K"},
        {QuantType::Q6_K, "Q6_K"},
        {QuantType::IQ1_S, "IQ1_S"},
        {QuantType::IQ2_XXS, "IQ2_XXS"},
        {QuantType::IQ2_XS, "IQ2_XS"},
        {QuantType::IQ2_S, "IQ2_S"},
        {QuantType::IQ3_XXS, "IQ3_XXS"},
        {QuantType::IQ3_S, "IQ3_S"},
        {QuantType::IQ1_M, "IQ1_M"},
        {QuantType::IQ4_XS, "IQ4_XS"},
    };
    const int64_t N = 4;
    const int64_t kvals[] = {256, 300};

    for (const Spec& s : specs) {
        const QuantLayout L = quant_layout(s.q);
        for (int64_t K : kvals) {
            const int64_t blocks = (K + L.qk - 1) / L.qk;
            std::vector<uint8_t> A(static_cast<size_t>(N) * blocks * L.block_bytes);
            for (int64_t i = 0; i < N * blocks; ++i)
                fill_block(s.q, A.data() + i * L.block_bytes);

            std::vector<float> x(K);
            for (int64_t i = 0; i < K; ++i)
                x[i] = static_cast<float>((rng() % 1000) / 1000.0 - 0.5) * 0.1f;

            std::vector<float> y_hoisted(N), y_ref(N);
            run_hoisted(s.q, A.data(), x.data(), y_hoisted.data(), N, K);
            ref_gemv(s.q, A.data(), x.data(), y_ref.data(), N, K);

            bool identical = true;
            for (int64_t r = 0; r < N; ++r) {
                if (float_bits(y_hoisted[r]) != float_bits(y_ref[r])) {
                    identical = false;
                    std::cout << "    -> " << s.name << " K=" << K << " row" << r
                              << " MISMATCH: hoisted=" << y_hoisted[r]
                              << " ref=" << y_ref[r] << std::endl;
                }
            }
            CHECK(identical);
        }
    }
}

// Also confirm dispatch_gemv now routes these types to the hoisted kernels and
// stays bit-identical to the dequant_element reference (guards the wiring, not just
// the kernels).
TEST(gemv_dispatch_wiring_bitidentical) {
    CpuBackend backend;
    struct Spec { QuantType q; const char* name; };
    const Spec specs[] = {
        {QuantType::Q4_0, "Q4_0"},
        {QuantType::Q8_0, "Q8_0"},
        {QuantType::Q4_K, "Q4_K"},
        {QuantType::Q6_K, "Q6_K"},
        {QuantType::IQ1_S, "IQ1_S"},
        {QuantType::IQ2_XXS, "IQ2_XXS"},
        {QuantType::IQ2_XS, "IQ2_XS"},
        {QuantType::IQ2_S, "IQ2_S"},
        {QuantType::IQ3_XXS, "IQ3_XXS"},
        {QuantType::IQ3_S, "IQ3_S"},
        {QuantType::IQ1_M, "IQ1_M"},
        {QuantType::IQ4_XS, "IQ4_XS"},
    };
    const int64_t N = 4, K = 256;

    for (const Spec& s : specs) {
        const QuantLayout L = quant_layout(s.q);
        const int64_t blocks = (K + L.qk - 1) / L.qk;
        std::vector<uint8_t> A(static_cast<size_t>(N) * blocks * L.block_bytes);
        for (int64_t i = 0; i < N * blocks; ++i)
            fill_block(s.q, A.data() + i * L.block_bytes);

        std::vector<float> x(K);
        for (int64_t i = 0; i < K; ++i)
            x[i] = static_cast<float>((rng() % 1000) / 1000.0 - 0.5) * 0.1f;

        std::vector<float> y_dispatch(N), y_ref(N);
        backend.dispatch_gemv(s.q, A.data(), x.data(), y_dispatch.data(), N, K);
        ref_gemv(s.q, A.data(), x.data(), y_ref.data(), N, K);

        bool identical = true;
        for (int64_t r = 0; r < N; ++r) {
            if (float_bits(y_dispatch[r]) != float_bits(y_ref[r])) {
                identical = false;
                std::cout << "    -> " << s.name << " row" << r
                          << " MISMATCH: dispatch=" << y_dispatch[r]
                          << " ref=" << y_ref[r] << std::endl;
            }
        }
        CHECK(identical);
    }
}

TEST_MAIN()
