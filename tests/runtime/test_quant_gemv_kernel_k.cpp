// Coverage:
//   bit-identity of the dedicated hoisted GEMV kernels (gemv_q5_k_hoisted,
//   gemv_q8_k_hoisted) against the uniform per-element path (dequant_element per
//   element) for Q5_K / Q8_K.
//
// Why this exists: the golden test (test_quant_golden) locks byte-exact dequant
// against the reference, but it cannot catch a scale-hoisting bug in the GEMV kernels
// (e.g. a wrong scale application, a dropped dmin, or a qh/nibble/scale-index slip)
// because both the kernel and a naive reference would share the same dequant math.
// This test instead feeds a deterministic byte pattern, computes the GEMV two ways
// — (a) the new dedicated hoisted kernel, (b) a reference that calls dequant_element
// per element (the old uniform approach) — and checks the float BITS are identical.
//
// Run: ctest --output-on-failure -R runtime_quant_gemv_kernel_k
#include "tekom/test/test_common.h"
#include "tekom/backend/cpu/cpu_backend.h"
#include "tekom/core/quant_block.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

using namespace tekom;

// ── Deterministic data (ported from test_quant_gemv_kernel.cpp) ──────────────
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
// A normal (non-denormal/inf) f32: exp in 1..254 keeps it finite and non-subnormal.
static void put_f32(uint8_t* p, uint32_t bits) {
    p[0] = static_cast<uint8_t>(bits);
    p[1] = static_cast<uint8_t>(bits >> 8);
    p[2] = static_cast<uint8_t>(bits >> 16);
    p[3] = static_cast<uint8_t>(bits >> 24);
}
static uint32_t rand_f32_bits() {
    uint32_t exp  = 1 + (rng() % 254);     // 1..254 -> finite, non-subnormal
    uint32_t mant = rng() & 0x7FFFFF;
    uint32_t sign = rng() & 1u;
    return (sign << 31) | (exp << 23) | mant;
}

// Fill one block with a deterministic byte pattern, then force the scale field(s)
// to normal values (realistic fast-path scales).
static void fill_block(QuantType t, uint8_t* blk) {
    const int bb = quant_layout(t).block_bytes;
    for (int i = 0; i < bb; ++i) blk[i] = static_cast<uint8_t>(rng() & 0xFF);
    switch (t) {
        case QuantType::Q5_K: put_f16(blk + 0, rand_f16()); put_f16(blk + 2, rand_f16()); break;  // d,dmin
        case QuantType::Q8_K: put_f32(blk + 0, rand_f32_bits()); break;                          // f32 d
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
        case QuantType::Q5_K: CpuBackend::gemv_q5_k_hoisted(A, x, y, n_rows, n_cols); break;
        case QuantType::Q8_K: CpuBackend::gemv_q8_k_hoisted(A, x, y, n_rows, n_cols); break;
        default: throw std::runtime_error("gemv_kernel_k test: unsupported type");
    }
}

// For each of the 2 types, fill a deterministic buffer, compute the GEMV via the
// dedicated hoisted kernel and via the dequant_element reference, and check the
// output float bits are identical. Two column counts are exercised: K=256 (all
// blocks full) and K=300 (last block partial, exercising the b*qk+i<n_cols guard).
TEST(gemv_hoisted_k_bitidentical) {
    struct Spec { QuantType q; const char* name; };
    const Spec specs[] = {
        {QuantType::Q5_K, "Q5_K"},
        {QuantType::Q8_K, "Q8_K"},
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

// Also confirm dispatch_gemv now routes these 2 types to the hoisted kernels and
// stays bit-identical to the dequant_element reference (guards the wiring, not just
// the kernels).
TEST(gemv_dispatch_wiring_k_bitidentical) {
    CpuBackend backend;
    struct Spec { QuantType q; const char* name; };
    const Spec specs[] = {
        {QuantType::Q5_K, "Q5_K"},
        {QuantType::Q8_K, "Q8_K"},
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
