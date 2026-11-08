// Coverage:
//   dispatch_gemv routing for every dequant-capable QuantType on every
//   available backend (CPU + Metal). For each type can_dequant accepts, the
//   call must complete without throwing — a type that silently fell out of a
//   switch statement (no dedicated kernel AND no fallback) is the exact class
//   of bug this test locks.
//
// Why this exists: test_metal_quant_gemv checks values for the types that have
//   dedicated Metal kernels, but the 17 types riding the dequant+matmul
//   fallback (F16, BF16, Q1_0_LEGACY..Q6_0, FP8_E4M3, IQ8_S, MXFP4, NVFP4, Q2_0) have
//   no routing coverage.
//
// Run: ctest --output-on-failure -R gemv_routing
#include "tekom/test/test_common.h"

#ifdef HAVE_METAL
#include "tekom/backend/metal/metal_backend.h"
#endif
#include "tekom/backend/cpu/cpu_backend.h"
#include "tekom/core/quant_block.h"
#include "tekom/core/types.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace tekom;
using namespace tekom::test;

static uint64_t rng_state = 0x9E3779B97F4A7C15ull;
static uint32_t rng() {
    rng_state ^= rng_state >> 12;
    rng_state ^= rng_state << 25;
    rng_state ^= rng_state >> 27;
    return static_cast<uint32_t>(rng_state);
}

// Every type can_dequant accepts (mirrors the switch in quant_block.cpp).
static const QuantType kDequantCapable[] = {
    QuantType::FP32, QuantType::F16, QuantType::BF16,
    QuantType::I8, QuantType::I16, QuantType::I32,
    QuantType::I64, QuantType::F64,
    QuantType::Q4_0, QuantType::Q8_0, QuantType::Q4_1,
    QuantType::Q5_0, QuantType::Q5_1, QuantType::Q8_1,
    QuantType::Q1_0, QuantType::Q1_0_LEGACY,
    QuantType::Q2_0_LEGACY, QuantType::Q2_1,
    QuantType::Q3_0, QuantType::Q3_1, QuantType::Q6_0,
    QuantType::FP8_E4M3, QuantType::FP8_E5M2, QuantType::IQ8_S,
    QuantType::MXFP4, QuantType::NVFP4, QuantType::Q2_0,
    QuantType::TQ1_0, QuantType::TQ2_0,
    QuantType::Q2_K, QuantType::Q3_K, QuantType::Q4_K,
    QuantType::Q5_K, QuantType::Q6_K, QuantType::Q8_K,
    QuantType::IQ2_XXS, QuantType::IQ2_XS, QuantType::IQ2_S,
    QuantType::IQ3_XXS, QuantType::IQ3_S, QuantType::IQ1_S,
    QuantType::IQ1_M, QuantType::IQ4_NL, QuantType::IQ4_XS,
};

// Deterministic raw bytes sized by the type's block layout; n_cols=300
// exercises a full block plus a partial one for every qk.
static std::vector<uint8_t> make_A(QuantType q, int n_rows, int n_cols) {
    const QuantLayout L = quant_layout(q);
    const int blocks = (n_cols + L.qk - 1) / L.qk;
    std::vector<uint8_t> A(static_cast<size_t>(n_rows) * blocks * L.block_bytes);
    for (auto& b : A) b = static_cast<uint8_t>(rng() & 0xFF);
    return A;
}

static std::vector<float> make_x(int n_cols) {
    std::vector<float> x(static_cast<size_t>(n_cols));
    for (auto& v : x) v = (static_cast<float>(rng() % 21) - 10.0f) * 0.05f;
    return x;
}

template <class Backend>
static void check_all_types(Backend& backend, const char* name) {
    const int n_rows = 2, n_cols = 300;
    std::vector<float> x = make_x(n_cols);
    for (QuantType q : kDequantCapable) {
        REQUIRE(can_dequant(q));  // list stays in sync with the implementation
        std::vector<uint8_t> A = make_A(q, n_rows, n_cols);
        std::vector<float> y(static_cast<size_t>(n_rows), 0.0f);
        try {
            backend.dispatch_gemv(q, A.data(), x.data(), y.data(), n_rows, n_cols);
        } catch (const std::exception& e) {
            std::cout << "  " << name << " dispatch_gemv threw for type "
                      << static_cast<int>(q) << ": " << e.what() << std::endl;
            REQUIRE(false);
        }
    }
    std::cout << "  " << name << ": all " << sizeof(kDequantCapable) / sizeof(kDequantCapable[0])
              << " dequant-capable types routed without throwing" << std::endl;
}

TEST(gemv_routing_cpu) {
    CpuBackend backend;
    check_all_types(backend, "CPU");
}

#ifdef HAVE_METAL
TEST(gemv_routing_metal) {
    if (!MetalBackend::is_available()) {
        std::cout << "  SKIP: Metal not available on this machine" << std::endl;
        return;
    }
    MetalBackend backend;
    check_all_types(backend, "Metal");
}
#else
TEST(gemv_routing_metal) {
    std::cout << "  SKIP: built without Metal (HAVE_METAL undefined)" << std::endl;
}
#endif

TEST_MAIN()
