// Coverage:
//   end-to-end synthetic GEMV for EVERY dequant-capable QuantType, driven through
//   the real CpuBackend::dispatch_gemv entry point (the same dispatch the runtime
//   uses: hoisted kernels for Q4_0/Q8_0/Q4_K/Q6_K, the fp8_e5m2 kernel, the FP32
//   matmul path, and the uniform per-element dequant path for the rest).
//
// Why this exists: the golden test locks byte-exact dequant against the reference and
// the gemv_kernel test locks bit-identity of the hoisted kernels, but neither runs
// the full dispatch_gemv switch across all 44 dequant-capable types at once. This
// test feeds each type a deterministic tensor (the matching golden block bytes where
// a golden ref exists, else a bounded byte pattern) plus a deterministic x, runs
// dispatch_gemv, and requires every output to be finite — catching a type that
// mis-decodes to inf/nan, an out-of-bounds block read (ASan), or a wrong layout size,
// across the whole quant surface in one pass.
//
// Purely synthetic: no model files, no .gguf, no ~/.lmstudio.
//
// Run: ctest --output-on-failure -R runtime_test_quant_e2e
#include "tekom/test/test_common.h"
#include "tekom/backend/cpu/cpu_backend.h"
#include "tekom/core/quant_block.h"

#include "golden_data.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

using namespace tekom;

// Every QuantType value in the enum, with its canonical name. The E2E runs each
// one for which can_dequant() is true (all 44 currently are). Listing them here —
// rather than scanning the sparse enum — is the single source of the type surface.
struct TypeSpec {
    QuantType q;
    const char* name;
};
static const TypeSpec kAllTypes[] = {
    {QuantType::FP32, "FP32"},     {QuantType::F16, "F16"},
    {QuantType::Q4_0, "Q4_0"},     {QuantType::Q4_1, "Q4_1"},
    {QuantType::Q5_0, "Q5_0"},     {QuantType::Q5_1, "Q5_1"},
    {QuantType::Q8_0, "Q8_0"},     {QuantType::Q8_1, "Q8_1"},
    {QuantType::Q2_K, "Q2_K"},     {QuantType::Q3_K, "Q3_K"},
    {QuantType::Q4_K, "Q4_K"},     {QuantType::Q5_K, "Q5_K"},
    {QuantType::Q6_K, "Q6_K"},     {QuantType::Q8_K, "Q8_K"},
    {QuantType::IQ2_XXS, "IQ2_XXS"}, {QuantType::IQ2_XS, "IQ2_XS"},
    {QuantType::IQ3_XXS, "IQ3_XXS"}, {QuantType::IQ1_S, "IQ1_S"},
    {QuantType::IQ4_NL, "IQ4_NL"}, {QuantType::IQ3_S, "IQ3_S"},
    {QuantType::IQ2_S, "IQ2_S"},   {QuantType::IQ4_XS, "IQ4_XS"},
    {QuantType::IQ1_M, "IQ1_M"},   {QuantType::BF16, "BF16"},
    {QuantType::I8, "I8"},         {QuantType::I16, "I16"},
    {QuantType::I32, "I32"},       {QuantType::I64, "I64"},
    {QuantType::F64, "F64"},       {QuantType::TQ1_0, "TQ1_0"},
    {QuantType::MXFP4, "MXFP4"},   {QuantType::NVFP4, "NVFP4"},
    {QuantType::TQ2_0, "TQ2_0"},   {QuantType::Q2_0, "Q2_0"},
    {QuantType::Q1_0, "Q1_0"},     {QuantType::Q1_0_LEGACY, "Q1_0_LEGACY"},
    {QuantType::Q2_0_LEGACY, "Q2_0_LEGACY"},
    {QuantType::Q2_1, "Q2_1"},     {QuantType::Q3_0, "Q3_0"},
    {QuantType::Q3_1, "Q3_1"},     {QuantType::Q6_0, "Q6_0"},
    {QuantType::IQ8_S, "IQ8_S"},   {QuantType::FP8_E4M3, "FP8_E4M3"},
    {QuantType::FP8_E5M2, "FP8_E5M2"},
};
static const int kNumTypes = static_cast<int>(sizeof(kAllTypes) / sizeof(kAllTypes[0]));

// Find a golden ref whose tekom_name matches; nullptr if none. The golden table
// stores names (not enums) so it stays readable; this binds them for the E2E.
static const GoldenRef* find_golden(const char* name) {
    for (int t = 0; t < kNumGoldenRefs; ++t)
        if (std::strcmp(kGoldenRefs[t].tekom_name, name) == 0)
            return &kGoldenRefs[t];
    return nullptr;
}

// Bounded deterministic byte pattern for types without a golden ref.
// ponytail: bytes stay in 0..62 so every float/f16/bf16/fp8 scale field decodes to
// a FINITE value (the exponent bits never reach the inf/nan range) — required because
// the E2E asserts finiteness of every output. (i*7+1)%63 is non-zero and index-
// dependent; 7|63 so it is a short 9-value cycle, which is fine for a finiteness check.
static void fill_pattern(std::vector<uint8_t>& A) {
    for (std::size_t i = 0; i < A.size(); ++i)
        A[i] = static_cast<uint8_t>((i * 7 + 1) % 63);
}

TEST(quant_e2e_all_types) {
    CpuBackend backend;
    int types_ok = 0;
    for (int t = 0; t < kNumTypes; ++t) {
        const QuantType q = kAllTypes[t].q;
        const char* name = kAllTypes[t].name;

        if (!can_dequant(q)) {  // not dequant-capable: nothing to run
            std::cout << "  " << name << "  SKIP (not dequant-capable)" << std::endl;
            continue;
        }

        const QuantLayout L = quant_layout(q);
        REQUIRE(L.qk > 0);  // a dequant-capable type must have a known block layout

        const int64_t n_rows = 2;
        const int64_t n_cols = 2 * L.qk;             // a multiple of qk
        const int64_t n_blocks = n_cols / L.qk;      // == 2
        const int64_t a_bytes = n_rows * n_blocks * L.block_bytes;

        // Input tensor A: golden block bytes (repeated to fill every block) if a
        // golden ref exists, else the bounded deterministic pattern.
        std::vector<uint8_t> A(static_cast<size_t>(a_bytes), 0);
        const GoldenRef* ref = find_golden(name);
        if (ref) {
            for (int64_t r = 0; r < n_rows; ++r)
                for (int64_t b = 0; b < n_blocks; ++b)
                    std::memcpy(A.data() + (r * n_blocks + b) * L.block_bytes,
                                ref->block, static_cast<size_t>(L.block_bytes));
        } else {
            fill_pattern(A);
        }

        // Deterministic x: values in {-0.5,-0.25,0,0.25,0.5}, all finite.
        std::vector<float> x(static_cast<size_t>(n_cols));
        for (int64_t i = 0; i < n_cols; ++i)
            x[static_cast<std::size_t>(i)] = static_cast<float>(i % 5 - 2) * 0.25f;

        std::vector<float> y(static_cast<size_t>(n_rows), 0.0f);
        backend.dispatch_gemv(q, A.data(), x.data(), y.data(), n_rows, n_cols);

        bool finite = true;
        for (int64_t r = 0; r < n_rows; ++r)
            if (!std::isfinite(y[static_cast<std::size_t>(r)]))
                finite = false;

        CHECK(y.size() == static_cast<size_t>(n_rows));
        CHECK(finite);
        if (finite) {
            ++types_ok;
            std::cout << "  " << name << "  qk=" << L.qk << "  block=" << L.block_bytes
                      << (ref ? "  (golden)" : "  (pattern)") << "  OK" << std::endl;
        } else {
            std::cout << "  " << name << "  qk=" << L.qk << "  block=" << L.block_bytes
                      << "  FAIL (non-finite output)" << std::endl;
        }
    }
    std::cout << "  e2e: " << types_ok << "/" << kNumTypes
              << " types produced finite outputs" << std::endl;
}

TEST_MAIN()
