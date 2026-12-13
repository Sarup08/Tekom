#pragma once
#include <vector>
#include <cstdint>
#include <string>
#include <stdexcept>

namespace tekom {

/**
 * @brief Represents the shape of a tensor (e.g., [3, 224, 224]).
 *
 * Uses std::vector<int64_t> for dynamic shape support during graph building.
 * High-performance paths can flatten this later without changing the API.
 */
struct Shape {
    std::vector<int64_t> dims;

    Shape() = default;
    Shape(std::initializer_list<int64_t> init) : dims(init) {}
    Shape(const std::vector<int64_t>& d) : dims(d) {}

    // Total number of elements (with overflow protection)
    int64_t size() const {
        int64_t s = 1;
        for (int64_t d : dims) {
            if (d == 0) return 0;
            // Check for overflow before multiplication
            if (s > INT64_MAX / d) {
                std::string shape_str = "[";
                for (size_t i = 0; i < dims.size(); ++i) {
                    shape_str += std::to_string(dims[i]);
                    if (i < dims.size() - 1) shape_str += ", ";
                }
                shape_str += "]";
                throw std::runtime_error("Tensor dimension product overflow: " + shape_str);
            }
            s *= d;
        }
        return s;
    }

    bool operator==(const Shape& other) const {
        return dims == other.dims;
    }
};

/**
 * @brief Supported data types for tensor elements.
 */
enum class DType : uint8_t {
    FLOAT32,
    FLOAT16,
    BFLOAT16,
    INT32,
    UINT8,
    INT8,
    INT4,
};

inline size_t dtype_byte_size(DType type) {
    switch (type) {
        case DType::FLOAT32: return 4;
        case DType::FLOAT16:
        case DType::BFLOAT16: return 2;
        case DType::INT32: return 4;
        case DType::UINT8:
        case DType::INT8: return 1;
        case DType::INT4: return 1; // Packed 2 elements per byte
        default: throw std::runtime_error("Unknown DType");
    }
}

inline std::string dtype_to_string(DType type) {
    switch (type) {
        case DType::FLOAT32: return "float32";
        case DType::FLOAT16: return "float16";
        case DType::BFLOAT16: return "bfloat16";
        case DType::INT32: return "int32";
        case DType::UINT8: return "uint8";
        case DType::INT8: return "int8";
        case DType::INT4: return "int4";
        default: return "unknown";
    }
}

/**
 * @brief Canonical quantization-type identifiers.
 *
 * Mirrors the reference implementation's `llama_quant_type` enum so a value read from a
 * gguf header casts directly to this enum (and back) without loss. The backend
 * dispatch layer switches on this type to route GEMV kernels.
 */
enum class QuantType : uint8_t {
    // Reference-compatible values: MUST match the GGUF tensor-type codes exactly,
    // because the raw uint32 read from a GGUF tensor's "type" field is cast directly
    // to this enum. Every real reference type byte (0-42) is implemented; the only
    // missing codes are the ones the reference itself removed (4, 5, 31-33, 36-38),
    // which can never appear in a live GGUF tensor.
    FP32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    IQ2_XXS = 16,
    IQ2_XS = 17,
    IQ3_XXS = 18,
    IQ1_S = 19,
    IQ4_NL = 20,
    IQ3_S = 21,
    IQ2_S = 22,
    IQ4_XS = 23,
    I8 = 24,      // {i8} 1B — signed 8-bit scalar, qk=1
    I16 = 25,     // {i16} 2B — signed 16-bit scalar, qk=1
    I32 = 26,     // {i32} 4B — signed 32-bit scalar, qk=1
    I64 = 27,     // {i64} 8B — signed 64-bit scalar, qk=1
    F64 = 28,     // {f64} 8B — IEEE-754 double scalar, qk=1
    IQ1_M = 29,
    BF16 = 30,
    // Real reference types (verified against reference/llama.cpp @ f1168ac). Bytes
    // 31-33 and 36-38 are types the reference removed — they are never a live tensor.
    TQ1_0 = 34,   // {u8 qs[48]; u8 qh[4]; f16 d} 54B/256 — ternary, base-3 trits
    TQ2_0 = 35,   // {u8 qs[64]; f16 d} 66B/256 — 2-bit ternary, y=(q-1)*d
    MXFP4 = 39,   // {u8 e (E8M0); u8 qs[16]} 17B/32 — OCP MX FP4 (E2M1), 32-elem blocks
    NVFP4 = 40,   // {u8 d[4] (UE4M3); u8 qs[32]} 36B/64 — FP4 (E2M1), 4 x 16-elem sub-blocks
    Q1_0 = 41,    // {f16 d; u8 qs[16]} 18B/128 — 1-bit, y = bit ? d : -d
    Q2_0 = 42,    // {f16 d; u8 qs[16]} 18B/64 — 2-bit, code-1 in {-1, 0, +1, +2}
    // tekom-specific types that are NOT real current reference types (removed from or
    // never present in the reference implementation, and/or with differing layouts).
    // Isolated in 100+ so they can never collide with a real reference type byte
    // (24=I8, 25=I16, 26=I32, 27=I64, 28=F64, 29=IQ1_M in master). These are
    // reachable only from tekom-internal/synthetic models, never real GGUF.
    Q1_0_LEGACY = 100,  // legacy, QK=32 (bf16 scale; differs from the reference Q1_0)
    Q2_0_LEGACY = 101,  // legacy, QK=64 bf16 scale; the real reference Q2_0 (byte 42,
                         // member Q2_0) has the same layout + code grid but an f16 scale
    Q2_1 = 102,   // legacy
    Q3_0 = 103,   // legacy
    Q3_1 = 104,   // legacy
    Q6_0 = 105,   // 4-bit-proprietary (16x8/32); NOT the classic 6-bit Q6_0 (byte 42 = Q2_0; Q6_0 removed from the reference implementation)
    IQ8_S = 106,  // not a reference type
    FP8_E4M3 = 107,  // tekom-specific fp8 (no dequant in the reference implementation)
    FP8_E5M2 = 108,  // tekom-specific fp8 (no dequant in the reference implementation)
    // TurboQuant codebook KV cache type (Q6): NOT a scalar quant. Per head_dim
    // row it stores a per-row f16 scale + b-bit codebook indices over a
    // Hadamard-rotated, norm-normalized vector (fixed N(0,1) Lloyd-Max codebook,
    // no calibration). The KV cache view (llama_kv_cache_view) is its only user
    // and encodes/decodes via turbo_quant.{h,cpp}; quant_layout reports an
    // unknown block, can_dequant is false, and quantize_block/dequant_element
    // throw — these scalar-quant helpers are never called for TURBO.
    TURBO = 109,
    // NVFP4 KV cache type — the vLLM/SGLang COMPRESSED_KV convention
    // (reference: splash runtime/metal/kernels/common/kv_nvfp4.h): per
    // 16-value block, 8 E2M1 code bytes (dim 2j in byte j's LOW nibble,
    // 2j+1 in the high) + 1 UE4M3 scale byte at offset 8 =
    // clamp(amax/6, 2^-9, 448) rounded nearest-even; 0x7F marks a block
    // holding a non-finite value (every element of such a block decodes
    // NaN). 9 B/16 = 4.5 bpw. Distinct from the GGUF weight type NVFP4=40
    // ({d[4];qs[32]} 36B/64, scale-first, j/j+8 nibble pairing) — KV-only,
    // reachable via --kv-cache-type/set_cache_type, never from a real GGUF.
    NVFP4_KV = 110,
};

// ============================================================================
// Device & Residency Types
// ============================================================================

/**
 * @brief Physical device where tensor data resides.
 */
enum class DeviceType : uint8_t {
    CPU,    // Host memory (std::malloc)
    CUDA,   // NVIDIA GPU (cudaMalloc)
    METAL,  // Apple GPU (MTLBuffer)
    UNKNOWN
};

/**
 * @brief Current residency state of a tensor's buffer.
 *
 * Tracks whether data is on the device, staged for transfer, or needs migration.
 */
enum class ResidencyState : uint8_t {
    ON_DEVICE,      // Data is resident on the device
    STAGING,        // Data is in a staging buffer being transferred
    NEEDS_TRANSFER, // Data needs to be moved to device before use
    HOST_ONLY,      // Data only exists on host (CPU)
    UNKNOWN
};

/**
 * @brief Convert DeviceType to a human-readable string.
 */
inline std::string device_type_to_string(DeviceType dt) {
    switch (dt) {
        case DeviceType::CPU:    return "cpu";
        case DeviceType::CUDA:   return "cuda";
        case DeviceType::METAL:  return "metal";
        case DeviceType::UNKNOWN: return "unknown";
        default: return "unknown";
    }
}

/**
 * @brief Convert ResidencyState to a human-readable string.
 */
inline std::string residency_state_to_string(ResidencyState rs) {
    switch (rs) {
        case ResidencyState::ON_DEVICE:    return "on_device";
        case ResidencyState::STAGING:      return "staging";
        case ResidencyState::NEEDS_TRANSFER: return "needs_transfer";
        case ResidencyState::HOST_ONLY:    return "host_only";
        case ResidencyState::UNKNOWN:      return "unknown";
        default: return "unknown";
    }
}

} // namespace tekom
