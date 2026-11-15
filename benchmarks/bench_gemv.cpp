// bench_gemv.cpp — wall-time benchmark for CpuBackend::dispatch_gemv per QuantType.
//
// Standalone (own main, no test harness). For each type it builds a deterministic
// weight buffer A (n_rows * ceil(n_cols/qk) * block_bytes bytes), a deterministic x
// (n_cols floats), runs dispatch_gemv in a timed loop (5 warmup + 50 runs, median),
// and prints `type  qk=..  n=..  median_ms=..`. A volatile sink accumulates the
// output so the optimizer cannot delete the work.
//
// Six types: Q4_0/Q8_0/Q4_K/Q6_K (dedicated hoisted kernels) and Q5_1/Q8_K
// (routed to the uniform dequant_element loop).
//
// Deterministic data: a 64-bit xorshift fills every byte; the f16/f32 scale fields
// are then forced to a normal value (1.0) so f16_to_float takes its fast path, as
// with real weights. Portable: <chrono> only, no external deps.
//
// Build: make bench_gemv   (CMake target; binary -> build/benchmarks/bench_gemv)
// D5: also benchmarks MetalBackend (HAVE_METAL) for before/after split-K numbers.

#include "tekom/backend/cpu/cpu_backend.h"
#include "tekom/core/quant_block.h"
#ifdef HAVE_METAL
#include "tekom/backend/metal/metal_backend.h"
#endif

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace tekom;
using Clock = std::chrono::high_resolution_clock;

// ── Deterministic data ─────────────────────────────────────────────────────
static uint64_t rng_state = 0x9E3779B97F4A7C15ull;
static uint64_t rng() {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return rng_state;
}
static void put_f16(uint8_t* p, uint16_t h) {
    p[0] = static_cast<uint8_t>(h & 0xFF);
    p[1] = static_cast<uint8_t>(h >> 8);
}
static void put_f32(uint8_t* p, float f) {
    std::memcpy(p, &f, sizeof(float));
}

// 0x3C00 is f16 1.0 (exp=15, mant=0) — a normal value so f16_to_float uses the
// ldexpf fast path. Fill one block with xorshift bytes, then force its scale
// field(s) to 1.0 (realistic; the per-element quant bytes stay varied).
static void fill_block(QuantType t, uint8_t* blk) {
    const int bb = quant_layout(t).block_bytes;
    for (int i = 0; i < bb; ++i) blk[i] = static_cast<uint8_t>(rng() & 0xFFu);
    switch (t) {
        case QuantType::Q4_0: put_f16(blk + 0, 0x3C00); break;          // d
        case QuantType::Q8_0: put_f16(blk + 0, 0x3C00); break;          // d
        case QuantType::Q5_1: put_f16(blk + 0, 0x3C00); put_f16(blk + 2, 0x3C00); break;  // d, m
        case QuantType::Q4_K: put_f16(blk + 0, 0x3C00); put_f16(blk + 2, 0x3C00); break; // d, dmin
        case QuantType::Q6_K: put_f16(blk + 208, 0x3C00); break;        // d
        case QuantType::Q8_K: put_f32(blk + 0, 1.0f); break;            // d (f32)
        default: break;
    }
}

// ── Timing harness ─────────────────────────────────────────────────────────
template <class F>
static double median_ms(F fn, int runs, int warmup) {
    for (int i = 0; i < warmup; ++i) fn();
    std::vector<double> t(static_cast<size_t>(runs));
    for (int i = 0; i < runs; ++i) {
        const auto t0 = Clock::now();
        fn();
        const auto t1 = Clock::now();
        t[static_cast<size_t>(i)] = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    std::sort(t.begin(), t.end());
    return t[static_cast<size_t>(runs / 2)];
}

// Sink so the optimizer can't delete the work; also a checksum.
static volatile float g_sink = 0.f;
static void checksum(const float* y, int64_t n) {
    float s = 0.f;
    for (int64_t i = 0; i < n; ++i) s += y[static_cast<size_t>(i)];
    g_sink += s;
}

int main() {
    const int64_t n_rows = 1024, n_cols = 4096;
    const int runs = 50, warmup = 5;

    CpuBackend backend;
    std::vector<float> x(static_cast<size_t>(n_cols));
    for (int64_t i = 0; i < n_cols; ++i) {
        const int v = static_cast<int>(rng() % 1000ull);
        x[static_cast<size_t>(i)] = static_cast<float>(v) * 0.001f - 0.5f;
    }

    struct Type { QuantType q; const char* name; };
    const Type types[] = {
        {QuantType::Q4_0, "Q4_0"},
        {QuantType::Q8_0, "Q8_0"},
        {QuantType::Q4_K, "Q4_K"},
        {QuantType::Q6_K, "Q6_K"},
        {QuantType::Q5_1, "Q5_1"},
        {QuantType::Q8_K, "Q8_K"},
    };

    std::printf("bench_gemv: n_rows=%lld n_cols=%lld  (%d runs, %d warmup, median ms)\n",
                static_cast<long long>(n_rows), static_cast<long long>(n_cols), runs, warmup);
    std::printf("%-6s  qk=%-5d bb=%-5d n=%-6lld  median_ms\n",
                "type", 0, 0, static_cast<long long>(n_cols));
    std::printf("-------  -----  -----  -------  ---------\n");

    auto run_types = [&](IBackend& be) {
        for (const Type& ty : types) {
            const QuantLayout L = quant_layout(ty.q);
            const int64_t blocks = (n_cols + L.qk - 1) / L.qk;
            const size_t a_size = static_cast<size_t>(n_rows) *
                                  static_cast<size_t>(blocks) *
                                  static_cast<size_t>(L.block_bytes);
            std::vector<uint8_t> A(a_size);
            for (int64_t r = 0; r < n_rows; ++r) {
                for (int64_t b = 0; b < blocks; ++b) {
                    fill_block(ty.q, A.data() +
                        static_cast<size_t>(r * blocks + b) * static_cast<size_t>(L.block_bytes));
                }
            }
            std::vector<float> y(static_cast<size_t>(n_rows));

            const double ms = median_ms([&] {
                be.dispatch_gemv(ty.q, A.data(), x.data(), y.data(), n_rows, n_cols);
                checksum(y.data(), n_rows);
            }, runs, warmup);

            std::printf("%-6s  qk=%-5d bb=%-5d n=%-6lld  %.3f\n",
                        ty.name, L.qk, L.block_bytes, static_cast<long long>(n_cols), ms);
        }
    };
    run_types(backend);

#ifdef HAVE_METAL
    if (MetalBackend::is_available()) {
        std::printf("\n-- Metal --\n");
        MetalBackend mbe;
        run_types(mbe);
    } else {
        std::printf("\n-- Metal not available --\n");
    }
#endif
    std::printf("(sink=%.4f)\n", static_cast<double>(g_sink));
    return 0;
}
