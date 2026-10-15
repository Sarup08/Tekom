// Coverage:
//   4x-FP32-memory fix — quantized GGUF tensors keep only their raw bytes on
//   device (no per-tensor FP32 copy):
//     - parse + load: quantized weight has no FP32 view, raw bytes present
//     - total_memory_bytes() <= 2.1x the raw byte count (the acceptance bound)
//     - M==1 dispatch_gemm routes to the native Q8_0 GEMV (matches CPU reference)
//     - M>1 dispatch_gemm dequantizes into the shared scratch and matmuls
//       (matches CPU reference)
// Run: ctest --output-on-failure
#include "tekom/runtime/weight_dispatcher.h"

#include <iostream>
#include <fstream>
#include <vector>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <stdexcept>
#include <memory>
#include <string>

#include "tekom/test/test_common.h"
#include "tekom/core/types.h"
#include "tekom/core/tensor.h"
#include "tekom/core/memory.h"
#include "tekom/backend/cpu/cpu_backend.h"
#include "tekom/backend/cpu/cpu_allocator.h"
#include "tekom/model/llama_model.h"

using namespace tekom;

// ============================================================================
// GGUF File Writer (minimal, one tensor)
// ============================================================================

static void w_u32(std::ofstream& f, uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); }
static void w_u64(std::ofstream& f, uint64_t v) { f.write(reinterpret_cast<const char*>(&v), 8); }
static void w_i64(std::ofstream& f, int64_t v)  { f.write(reinterpret_cast<const char*>(&v), 8); }
static void w_str(std::ofstream& f, const std::string& s) {
    w_u64(f, s.size());
    f.write(s.data(), s.size());
}

// Write a minimal GGUF v2 file with one tensor of the given quant type.
static std::string write_gguf_one_tensor(const std::string& path,
                                          const std::string& name,
                                          const std::vector<int64_t>& shape,
                                          uint32_t quant_type,
                                          const std::vector<uint8_t>& data) {
    std::ofstream f(path, std::ios::binary);

    // Header
    w_u32(f, 0x46554747);  // magic "gguf"
    w_u32(f, 2);           // version
    w_u64(f, 1);           // tensor_count
    w_u64(f, 0);           // metadata_count

    // Tensor info
    w_str(f, name);
    w_u32(f, static_cast<uint32_t>(shape.size()));
    for (auto d : shape) w_i64(f, d);
    w_u32(f, quant_type);

    // Per the GGUF spec, the tensor `offset` field is RELATIVE TO THE TENSOR
    // DATA SECTION (end of header+tensor-info, padded to alignment 32), not the
    // file start. Place the single tensor at the data section start (offset 0).
    // Header: 4+4+8+8 = 24
    // Tensor info: name(8+len) + ndim(4) + dims(8*ndim) + type(4) + offset(8)
    size_t name_bytes = 8 + name.size();
    size_t tensor_info_bytes = name_bytes + 4 + 8 * shape.size() + 4 + 8;
    size_t infos_end = 24 + tensor_info_bytes;
    size_t data_start = (infos_end + 31) / 32 * 32;  // pad up to 32
    w_u64(f, 0);  // offset relative to the tensor data section

    // Pad the header+tensor-info region up to data_start
    size_t current = infos_end;
    while (current < data_start) { f.put(0); current++; }

    // Tensor data
    f.write(reinterpret_cast<const char*>(data.data()), data.size());
    f.close();
    return path;
}

// f16 bit pattern for a known scale (little-endian bytes).
static void put_f16(std::vector<uint8_t>& v, uint16_t bits) {
    v.push_back(static_cast<uint8_t>(bits & 0xFF));
    v.push_back(static_cast<uint8_t>(bits >> 8));
}

// ============================================================================
// Build a Q8_0 tensor: N rows x K cols, one 34-byte block per row
// (f16 scale + K int8). Returns the raw bytes and the reference FP32 matrix.
// ============================================================================

static std::vector<uint8_t> build_q8_0(int64_t N, int64_t K,
                                        std::vector<float>& W_fp32,
                                        uint16_t scale_bits) {
    std::vector<uint8_t> raw;
    W_fp32.assign(static_cast<size_t>(N) * K, 0.0f);
    for (int64_t r = 0; r < N; ++r) {
        put_f16(raw, scale_bits);
        for (int64_t k = 0; k < K; ++k) {
            int8_t q = static_cast<int8_t>((r * 31 + k * 7) % 17 - 8);  // -8..8
            raw.push_back(static_cast<uint8_t>(q));
        }
    }
    // Reference: dequantize (scale is f16; 0x3C00 == 1.0f).
    float scale = 1.0f;
    {
        uint16_t bits;
        std::memcpy(&bits, raw.data(), 2);
        // f16 -> float (same math as f16_to_float in quant_block.h)
        uint32_t e = (bits >> 10) & 0x1Fu;
        uint32_t f16m = bits & 0x3FFu;
        if (e == 0) {
            scale = std::ldexpf(static_cast<float>(f16m), -14);
        } else if (e != 31) {
            scale = std::ldexpf(1.0f + static_cast<float>(f16m) / 1024.0f,
                                static_cast<int>(e) - 15);
        }
        if (bits & 0x8000u) scale = -scale;
    }
    for (int64_t r = 0; r < N; ++r) {
        for (int64_t k = 0; k < K; ++k) {
            int8_t q = static_cast<int8_t>(raw[2 + r * (K + 2) + k]);
            W_fp32[static_cast<size_t>(r) * K + k] = static_cast<float>(q) * scale;
        }
    }
    return raw;
}

// ============================================================================
// Test 1: quantized weight loads raw-only; memory stays <= 2.1x raw
// ============================================================================

TEST(weight_memory_raw_only) {
    const int64_t N = 4, K = 32;
    std::vector<float> W_fp32;
    std::vector<uint8_t> raw = build_q8_0(N, K, W_fp32, 0x3C00 /*f16 1.0*/);
    size_t raw_bytes = raw.size();
    CHECK(raw_bytes == static_cast<size_t>(N) * (2 + K));

    std::string path = "/tmp/weight_memory_q80.gguf";
    write_gguf_one_tensor(path, "w", {N, K}, 8 /*Q8_0*/, raw);

    llama_model_config mc;
    mc.model_path = path;
    llama_model model(mc);
    model.load();

    // Parse kept the raw bytes verbatim.
    auto* info = model.get_tensor_info("w");
    CHECK(info != nullptr);
    if (!info) { std::remove(path.c_str()); return; }
    CHECK(info->quant == llama_quant_type::Q8_0);
    CHECK(info->raw_data == raw);
    // No eager FP32 copy in the model either.
    const auto* wd = model.get_weight_data("w");
    CHECK(wd != nullptr && wd->empty());

    CpuBackend backend;
    auto allocator = std::make_shared<CpuMemoryAllocator>();
    WeightDispatcher dispatcher(&backend, allocator);
    dispatcher.load_weights(model);

    auto* w = dispatcher.get_weight("w");
    CHECK(w != nullptr);
    if (!w) { std::remove(path.c_str()); return; }

    // THE fix: no FP32 view for a quantized weight...
    CHECK(w->gpu_tensor.device_type() == DeviceType::UNKNOWN);
    // ...and the raw bytes are resident on the device exactly once.
    CHECK(w->raw_gpu_tensor != nullptr);
    if (w->raw_gpu_tensor) {
        CHECK(w->raw_gpu_tensor->nbytes() == raw_bytes);
    }

    // Acceptance bound: total device memory for weights (+ scratch, none yet)
    // must stay within 2.1x the raw byte count. The old eager-FP32 path used
    // 4x the element count (raw + 4*nelem bytes) — ~6x the raw size for Q8_0.
    size_t total = dispatcher.total_memory_bytes();
    CHECK(total <= static_cast<size_t>(2.1 * static_cast<double>(raw_bytes)));
    std::cout << "  raw=" << raw_bytes << " B, total=" << total
              << " B (" << (100.0 * total / raw_bytes) << "% of raw)" << std::endl;

    dispatcher.unload_weights();
    std::remove(path.c_str());
}

// ============================================================================
// Test 2: M==1 GEMV and M>1 scratch-dequant matmul match the CPU reference
// ============================================================================

TEST(weight_memory_numeric_paths) {
    const int64_t N = 4, K = 32;
    std::vector<float> W_fp32;
    std::vector<uint8_t> raw = build_q8_0(N, K, W_fp32, 0x3C00 /*f16 1.0*/);

    std::string path = "/tmp/weight_memory_q80_num.gguf";
    write_gguf_one_tensor(path, "w", {N, K}, 8 /*Q8_0*/, raw);

    llama_model_config mc;
    mc.model_path = path;
    llama_model model(mc);
    model.load();

    CpuBackend backend;
    auto allocator = std::make_shared<CpuMemoryAllocator>();
    WeightDispatcher dispatcher(&backend, allocator);
    dispatcher.load_weights(model);

    // Fixed pseudo-random inputs (deterministic, non-trivial).
    auto make_x = [&](int64_t M) {
        std::vector<float> x(static_cast<size_t>(M) * K);
        for (int64_t m = 0; m < M; ++m)
            for (int64_t k = 0; k < K; ++k)
                x[static_cast<size_t>(m) * K + k] =
                    static_cast<float>((m * 13 + k * 5) % 11) - 5.0f;
        return x;
    };

    // ── M == 1: native Q8_0 GEMV on the raw device bytes ──
    {
        auto x = make_x(1);
        std::vector<float> y(N, 0.0f);
        dispatcher.dispatch_gemm("w", x.data(), y.data(), /*M=*/1, K, N);

        for (int64_t r = 0; r < N; ++r) {
            float ref = 0.0f;
            for (int64_t k = 0; k < K; ++k)
                ref += W_fp32[static_cast<size_t>(r) * K + k] * x[k];
            float err = std::abs(y[r] - ref);
            CHECK(err < 1e-3f * (1.0f + std::abs(ref)));
        }
    }

    // ── M > 1: shared-scratch dequant + matmul ──
    {
        const int64_t M = 3;
        auto x = make_x(M);
        std::vector<float> y(static_cast<size_t>(M) * N, 0.0f);
        dispatcher.dispatch_gemm("w", x.data(), y.data(), M, K, N);

        for (int64_t m = 0; m < M; ++m) {
            for (int64_t r = 0; r < N; ++r) {
                float ref = 0.0f;
                for (int64_t k = 0; k < K; ++k)
                    ref += W_fp32[static_cast<size_t>(r) * K + k] *
                           x[static_cast<size_t>(m) * K + k];
                float got = y[static_cast<size_t>(m) * N + r];
                float err = std::abs(got - ref);
                CHECK(err < 1e-3f * (1.0f + std::abs(ref)));
            }
        }
    }

    dispatcher.unload_weights();
    std::remove(path.c_str());
}

TEST_MAIN()
