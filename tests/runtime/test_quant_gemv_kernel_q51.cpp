// Coverage:
//   bit-identity of the dedicated hoisted GEMV kernel (gemv_q5_1_hoisted) against
//   the uniform per-element path (dequant_element per element) for Q5_1.
//
// Why this exists: the golden test (test_quant_golden) locks byte-exact dequant
// against the reference, but it cannot catch a scale-hoisting bug in the GEMV kernels
// (e.g. a wrong scale application, a dropped minv, or a qh/nibble index slip)
// because both the kernel and a naive reference would share the same dequant math.
// This test instead feeds a deterministic byte pattern, computes the GEMV two ways
// — (a) the dedicated hoisted kernel, (b) a reference that calls dequant_element
// per element (the old uniform approach) — and checks the float BITS are identical.
//
// Run: ctest --output-on-failure -R runtime_quant_gemv_kernel_q51
#include "tekom/test/test_common.h"
#include "tekom/backend/cpu/cpu_backend.h"
#include "tekom/core/quant_block.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

using namespace tekom;

// ── Deterministic data (ported from test_quant_gemv_kernel_k.cpp) ─────────────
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

// Q5_1: {f16 d; f16 m; u32 qh; u8 qs[16]} 24 B / 32 elems. Fill with a
// deterministic byte pattern, then force the f16 d/m scale fields to normal
// values (realistic fast-path scales). qh/qs stay random (they are just bits).
static void fill_block(uint8_t* blk) {
    const int bb = quant_layout(QuantType::Q5_1).block_bytes;
    for (int i = 0; i < bb; ++i) blk[i] = static_cast<uint8_t>(rng() & 0xFF);
    put_f16(blk + 0, rand_f16());  // f16 d
    put_f16(blk + 2, rand_f16());  // f16 m
}

static uint32_t float_bits(float f) {
    uint32_t b;
    std::memcpy(&b, &f, sizeof(b));
    return b;
}

// The old uniform per-element path: dequant_element per element (scale re-decoded
// per element). This is the reference the hoisted kernel must match bit-for-bit.
static void ref_gemv(const uint8_t* A, const float* x, float* y,
                     int64_t n_rows, int64_t n_cols) {
    QuantLayout L = quant_layout(QuantType::Q5_1);
    for (int64_t r = 0; r < n_rows; ++r) {
        int64_t blocks = (n_cols + L.qk - 1) / L.qk;
        const uint8_t* row = A + r * blocks * L.block_bytes;
        float sum = 0.0f;
        for (int64_t b = 0; b < blocks; ++b) {
            const uint8_t* blk = row + b * L.block_bytes;
            for (int64_t i = 0; i < L.qk && b * L.qk + i < n_cols; ++i) {
                sum += dequant_element(QuantType::Q5_1, blk, static_cast<int>(i)) * x[b * L.qk + i];
            }
        }
        y[r] = sum;
    }
}

// Fill a deterministic buffer, compute the GEMV via the dedicated hoisted kernel
// and via the dequant_element reference, and check the output float bits are
// identical. Two column counts are exercised: K=128 (all blocks full) and K=150
// (last block partial, exercising the b*qk+i<n_cols guard).
TEST(gemv_hoisted_q51_bitidentical) {
    const int64_t N = 4;
    const int64_t kvals[] = {128, 150};
    const QuantLayout L = quant_layout(QuantType::Q5_1);

    for (int64_t K : kvals) {
        const int64_t blocks = (K + L.qk - 1) / L.qk;
        std::vector<uint8_t> A(static_cast<size_t>(N) * blocks * L.block_bytes);
        for (int64_t i = 0; i < N * blocks; ++i)
            fill_block(A.data() + i * L.block_bytes);

        std::vector<float> x(K);
        for (int64_t i = 0; i < K; ++i)
            x[i] = static_cast<float>((rng() % 1000) / 1000.0 - 0.5) * 0.1f;

        std::vector<float> y_hoisted(N), y_ref(N);
        CpuBackend::gemv_q5_1_hoisted(A.data(), x.data(), y_hoisted.data(), N, K);
        ref_gemv(A.data(), x.data(), y_ref.data(), N, K);

        bool identical = true;
        for (int64_t r = 0; r < N; ++r) {
            if (float_bits(y_hoisted[r]) != float_bits(y_ref[r])) {
                identical = false;
                std::cout << "    -> Q5_1 K=" << K << " row" << r
                          << " MISMATCH: hoisted=" << y_hoisted[r]
                          << " ref=" << y_ref[r] << std::endl;
            }
        }
        CHECK(identical);
    }
}

// Also confirm dispatch_gemv routes Q5_1 to the hoisted kernel and stays
// bit-identical to the dequant_element reference (guards the wiring, not just
// the kernel).
TEST(gemv_dispatch_wiring_q51_bitidentical) {
    CpuBackend backend;
    const int64_t N = 4, K = 128;
    const QuantLayout L = quant_layout(QuantType::Q5_1);
    const int64_t blocks = (K + L.qk - 1) / L.qk;

    std::vector<uint8_t> A(static_cast<size_t>(N) * blocks * L.block_bytes);
    for (int64_t i = 0; i < N * blocks; ++i)
        fill_block(A.data() + i * L.block_bytes);

    std::vector<float> x(K);
    for (int64_t i = 0; i < K; ++i)
        x[i] = static_cast<float>((rng() % 1000) / 1000.0 - 0.5) * 0.1f;

    std::vector<float> y_dispatch(N), y_ref(N);
    backend.dispatch_gemv(QuantType::Q5_1, A.data(), x.data(), y_dispatch.data(), N, K);
    ref_gemv(A.data(), x.data(), y_ref.data(), N, K);

    bool identical = true;
    for (int64_t r = 0; r < N; ++r) {
        if (float_bits(y_dispatch[r]) != float_bits(y_ref[r])) {
            identical = false;
            std::cout << "    -> Q5_1 row" << r
                      << " MISMATCH: dispatch=" << y_dispatch[r]
                      << " ref=" << y_ref[r] << std::endl;
        }
    }
    CHECK(identical);
}

TEST_MAIN()
