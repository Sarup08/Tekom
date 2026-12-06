#pragma once
#include <string>
#include <iostream>
#include <stdexcept>
#include <algorithm>
#include <thread>
#include <vector>
#include "tekom/backend/backend.h"
#include "tekom/backend/cpu/cpu_allocator.h"
#include "tekom/core/quant_block.h"
#include "tekom/core/quant_tables.h"

namespace tekom {

/**
 * @brief CPU backend implementing IBackend with inline dispatch.
 *
 * Delegates all dispatch calls to the static Backend struct methods.
 * Provides fused kernel implementations for RMSNorm+GEMV and Add+SwiGLU.
 */
class CpuBackend : public IBackend {
public:
    std::string backend_id() const override { return "cpu:simd"; }

    // ── Device Capability Queries ────────────────────────────────────────

    DeviceType device_type() const override { return DeviceType::CPU; }

    /**
     * @brief CPU backend supports all operations — it is the universal fallback.
     */
    KernelCapability capabilities() const override {
        KernelCapability caps;
        // CPU supports everything natively (see dispatch_* implementations below)
        caps.add = true;
        caps.mul = true;
        caps.fill = true;
        caps.matmul = true;
        caps.rms_norm = true;
        caps.swiglu = true;
        caps.yarn_rope = true;
        caps.gemv_fp8_e5m2 = true;
        caps.gemv = true;  // Phase 6.20: generic dispatch_gemv implemented
        caps.matmul_nk = true;  // D1: host-transpose + matmul (behavior-identical)
        caps.flash_attention = true;   // naive O(N^2) CPU fallback
        caps.flash_attention_quant = true;  // D3: dequant rows, then naive 3-pass
        caps.paged_attention = false;  // not implemented on CPU
        caps.paged_attention_fp8 = false;
        caps.paged_attention_int8 = false;
        caps.fused_rms_norm_gemv = true;
        caps.fused_add_swiglu = true;
        return caps;
    }

    /**
     * @brief CPU device transfers are no-ops — data is already on "device" (host).
     */
    bool copy_to_device(void** /*device_ptr*/, const void* /*host_ptr*/, size_t /*nbytes*/) override {
        return true;  // data is already on host
    }

    bool copy_from_device(void* /*host_ptr*/, const void* /*device_ptr*/, size_t /*nbytes*/) override {
        return true;  // data is already on host
    }

    // ── Elementwise Operations ─────────────────────────────────────────
    void dispatch_add(const float* a, const float* b, float* c, int64_t n) override {
        Backend::dispatch_add(a, b, c, n);
    }
    void dispatch_mul(const float* a, const float* b, float* c, int64_t n) override {
        Backend::dispatch_mul(a, b, c, n);
    }
    void dispatch_fill(float value, float* data, int64_t n) override {
        Backend::dispatch_fill(value, data, n);
    }

    // ── Matrix Operations ──────────────────────────────────────────────
    void dispatch_matmul(const float* A, const float* B, float* C,
                         int64_t M, int64_t K, int64_t N) override {
        // Row-parallel (ADR 0011 ceiling — the next perf lever). Each thread
        // runs the SAME static kernel on a contiguous row chunk via pointer
        // offsets: per-row math and order are unchanged and rows are disjoint,
        // so results are bit-identical to the serial call by construction.
        // The work threshold keeps small calls serial (thread spawn is
        // ~50-100us; below the threshold the parallel version would lose).
        const unsigned hw = std::thread::hardware_concurrency();
        if (M >= 2 && K > 0 && N > 0 && hw > 1 && M * K * N >= 35000000) {
            const int64_t nt = std::min<int64_t>(static_cast<int64_t>(hw),
                                                 std::min<int64_t>(M, 8));
            if (nt > 1) {
                const int64_t chunk = (M + nt - 1) / nt;
                std::vector<std::thread> threads;
                threads.reserve(static_cast<size_t>(nt - 1));
                for (int64_t t = 1; t < nt; ++t) {
                    const int64_t i0 = t * chunk;
                    const int64_t i1 = std::min(i0 + chunk, M);
                    if (i0 >= i1) break;
                    threads.emplace_back([A, B, C, K, N, i0, i1]() {
                        Backend::dispatch_matmul(A + i0 * K, B, C + i0 * N,
                                                 i1 - i0, K, N);
                    });
                }
                Backend::dispatch_matmul(A, B, C, std::min(chunk, M), K, N);
                for (auto& th : threads) th.join();
                return;
            }
        }
        Backend::dispatch_matmul(A, B, C, M, K, N);
    }

    // D1: B stored [N,K] (rows = outputs). Host == device on CPU, so a
    // host-side transpose into a temp followed by the standard matmul is
    // behavior-identical to the pre-D1 dispatcher path (same kernel, same op
    // order). No dequant_weight: the dispatcher's CPU dequant path IS the
    // reference.
    void dispatch_matmul_nk(const float* A, const float* B_nk, float* C,
                            int64_t M, int64_t K, int64_t N) override {
        const size_t k_sz = static_cast<size_t>(K);
        const size_t n_sz = static_cast<size_t>(N);
        // Reused across calls: a fresh vector mallocs + first-touches K*N*4
        // bytes PER GEMM (8.4 MB × ~20k expert calls per prefill; 100 MB per
        // projection) — pure allocation/page-fault churn. thread_local so the
        // async executor's worker threads never share it.
        thread_local std::vector<float> b_kn;
        b_kn.resize(k_sz * n_sz);
        for (size_t k = 0; k < k_sz; ++k) {
            for (size_t n = 0; n < n_sz; ++n) {
                b_kn[k * n_sz + n] = B_nk[n * k_sz + k];
            }
        }
        dispatch_matmul(A, b_kn.data(), C, M, K, N);
    }

    // ── Phase 2: Fused Elementwise Kernels ─────────────────────────────
    void dispatch_rms_norm(const float* x, float* y, int64_t hidden_dim, float eps = 1e-6f) override {
        Backend::dispatch_rms_norm(x, y, hidden_dim, eps);
    }
    void dispatch_rms_norm_with_weights(const float* x, const float* weights, float* y,
                                         int64_t n_tokens, int64_t hidden_dim,
                                         float eps = 1e-6f) override {
        Backend::dispatch_rms_norm_with_weights(x, weights, y, n_tokens, hidden_dim, eps);
    }
    void dispatch_swiglu(const float* x, const float* gate, float* y, int64_t hidden_dim) override {
        Backend::dispatch_swiglu(x, gate, y, hidden_dim);
    }
    void dispatch_swiglu_oai(const float* gate, const float* up, float* y, int64_t hidden_dim) override {
        Backend::dispatch_swiglu_oai(gate, up, y, hidden_dim);
    }
    void dispatch_yarn_rope(float* q, float* k, const int32_t* positions,
                            int64_t n_tokens, int64_t n_heads_q,
                            int64_t n_heads_k, int64_t head_dim,
                            const float* freqs, float mscale) override {
        // Reference RoPE — the same per-pair math the executor's host
        // apply_rope uses (consecutive pairs, angle = pos*freqs[d], cos/sin
        // scaled by mscale), so the CPU path is bit-identical to the host path.
        for (int64_t t = 0; t < n_tokens; ++t) {
            const float pos = static_cast<float>(positions[t]);
            for (int64_t h = 0; h < n_heads_q; ++h) {
                float* q_head = q + (t * n_heads_q + h) * head_dim;
                for (int64_t d = 0; d < head_dim / 2; ++d) {
                    const float angle = pos * freqs[static_cast<size_t>(d)];
                    const float cos_val = std::cos(angle) * mscale;
                    const float sin_val = std::sin(angle) * mscale;
                    const float q0 = q_head[2 * d];
                    const float q1 = q_head[2 * d + 1];
                    q_head[2 * d]     = q0 * cos_val - q1 * sin_val;
                    q_head[2 * d + 1] = q1 * cos_val + q0 * sin_val;
                }
            }
            for (int64_t h = 0; h < n_heads_k; ++h) {
                float* k_head = k + (t * n_heads_k + h) * head_dim;
                for (int64_t d = 0; d < head_dim / 2; ++d) {
                    const float angle = pos * freqs[static_cast<size_t>(d)];
                    const float cos_val = std::cos(angle) * mscale;
                    const float sin_val = std::sin(angle) * mscale;
                    const float k0 = k_head[2 * d];
                    const float k1 = k_head[2 * d + 1];
                    k_head[2 * d]     = k0 * cos_val - k1 * sin_val;
                    k_head[2 * d + 1] = k1 * cos_val + k0 * sin_val;
                }
            }
        }
    }

    // ── Phase 2: Quantized GEMV Kernels (CPU fallbacks) ───────────────
    void dispatch_gemv_fp8_e5m2(const uint8_t* A, const float* x, float* y,
                                int64_t n_rows, int64_t n_cols) override {
        for (int64_t r = 0; r < n_rows; ++r) {
            const uint8_t* row = A + r * n_cols;
            float sum = 0.0f;
            for (int64_t i = 0; i < n_cols; ++i) {
                uint32_t bits = static_cast<uint32_t>(row[i]);
                uint32_t sign = (bits >> 7) & 0x1;
                uint32_t exp = (bits >> 2) & 0x1F;
                uint32_t mant = bits & 0x3;
                uint32_t float_bits;
                if (exp == 0) {
                    // Zero or subnormal. E5M2 subnormal value = mant * 2^-16
                    // (2^(1-bias) * mant/4 with bias=15), mant in {1,2,3}.
                    if (mant == 0) {
                        float_bits = sign << 31;  // +/-0
                    } else {
                        float v = std::ldexpf(static_cast<float>(mant), -16);
                        if (sign) v = -v;
                        std::memcpy(&float_bits, &v, sizeof(float));
                    }
                } else if (exp == 31) {
                    float_bits = mant == 0 ? ((sign << 31) | (0xFF << 23))
                        : ((sign << 31) | (0xFF << 23) | (mant << 21));
                } else {
                    float_bits = (sign << 31) | ((exp + (127 - 15)) << 23) | (mant << 21);
                }
                float a_val;
                std::memcpy(&a_val, &float_bits, sizeof(float));
                sum += a_val * x[i];
            }
            y[r] = sum;
        }
    }

    // ── Phase 6.20: Dedicated hoisted GEMV kernels (CPU, real reference layouts) ──
    //
    // Per-type GEMV kernels over the packed buffer. Each decodes the block's
    // scale(s) ONCE, then applies the pre-decoded scale to every element in the
    // block. Bit-identical to the uniform per-element loop (which calls
    // dequant_element, re-decoding the scale per element) — only the scale decode
    // moves out of the inner element loop. dispatch_gemv routes
    // Q4_0/Q8_0/Q4_K/Q6_K/Q5_K/Q8_K/Q5_1 here.

    // Q4_0: {f16 d; u8 qs[16]} 32 elems / 18 B. Scale = f16 d.
    static void gemv_q4_0_hoisted(const uint8_t* A, const float* x, float* y,
                                  int64_t n_rows, int64_t n_cols) {
        constexpr int qk = 32, bb = 18;
        for (int64_t r = 0; r < n_rows; ++r) {
            int64_t blocks = (n_cols + qk - 1) / qk;
            const uint8_t* row = A + r * blocks * bb;
            float sum = 0.0f;
            for (int64_t b = 0; b < blocks; ++b) {
                const uint8_t* blk = row + b * bb;
                const float scale = f16_to_float(*reinterpret_cast<const uint16_t*>(blk));
                for (int64_t i = 0; i < qk && b * qk + i < n_cols; ++i) {
                    const int idx = (i < 16) ? static_cast<int>(i) : static_cast<int>(i) - 16;
                    const uint8_t byte = blk[2 + idx];
                    const int val = (i < 16) ? (byte & 0x0F) : (byte >> 4);
                    sum += static_cast<float>(val - 8) * scale * x[b * qk + i];
                }
            }
            y[r] = sum;
        }
    }

    // Q8_0: {f16 d; i8 qs[32]} 32 elems / 34 B. Scale = f16 d.
    static void gemv_q8_0_hoisted(const uint8_t* A, const float* x, float* y,
                                  int64_t n_rows, int64_t n_cols) {
        constexpr int qk = 32, bb = 34;
        for (int64_t r = 0; r < n_rows; ++r) {
            int64_t blocks = (n_cols + qk - 1) / qk;
            const uint8_t* row = A + r * blocks * bb;
            float sum = 0.0f;
            for (int64_t b = 0; b < blocks; ++b) {
                const uint8_t* blk = row + b * bb;
                const float scale = f16_to_float(*reinterpret_cast<const uint16_t*>(blk));
                const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                for (int64_t i = 0; i < qk && b * qk + i < n_cols; ++i) {
                    sum += static_cast<float>(qs[i]) * scale * x[b * qk + i];
                }
            }
            y[r] = sum;
        }
    }

    // Q4_K: {f16 d, dmin; u8 scales[12]; u8 qs[128]} 256 elems / 144 B.
    // d/dmin are f16 super-block scales; scales[] packs 8 six-bit (scale,min)
    // pairs (one per 32-elem half of each 64-elem group). Hoist d/dmin once and
    // pre-expand the 8 pairs into pre-scaled ds/dm arrays.
    static void gemv_q4_k_hoisted(const uint8_t* A, const float* x, float* y,
                                  int64_t n_rows, int64_t n_cols) {
        constexpr int qk = 256, bb = 144;
        for (int64_t r = 0; r < n_rows; ++r) {
            int64_t blocks = (n_cols + qk - 1) / qk;
            const uint8_t* row = A + r * blocks * bb;
            float sum = 0.0f;
            for (int64_t b = 0; b < blocks; ++b) {
                const uint8_t* blk = row + b * bb;
                const uint8_t* scales = blk + 4;
                const uint8_t* qs = blk + 16;
                const float d = f16_to_float(*reinterpret_cast<const uint16_t*>(blk + 0));
                const float dmin = f16_to_float(*reinterpret_cast<const uint16_t*>(blk + 2));
                float ds[8], dm[8];
                for (int h = 0; h < 8; ++h) {
                    uint8_t sc, m;
                    if (h < 4) {
                        sc = scales[h] & 63;
                        m = scales[h + 4] & 63;
                    } else {
                        sc = static_cast<uint8_t>((scales[h + 4] & 0xF) | ((scales[h - 4] >> 6) << 4));
                        m = static_cast<uint8_t>((scales[h + 4] >> 4) | ((scales[h - 0] >> 6) << 4));
                    }
                    ds[h] = d * static_cast<float>(sc);
                    dm[h] = dmin * static_cast<float>(m);
                }
                for (int64_t i = 0; i < qk && b * qk + i < n_cols; ++i) {
                    const int group = static_cast<int>(i) / 64;
                    const int sub = (static_cast<int>(i) % 64) / 32;
                    const int l = static_cast<int>(i) % 32;
                    const uint8_t q4 = sub ? (qs[group * 32 + l] >> 4) : (qs[group * 32 + l] & 0xF);
                    const int h = group * 2 + sub;
                    sum += (static_cast<float>(q4) * ds[h] - dm[h]) * x[b * qk + i];
                }
            }
            y[r] = sum;
        }
    }

    // Q6_K: {u8 ql[128]; u8 qh[64]; i8 scales[16]; f16 d} 256 elems / 210 B.
    // Only the f16 d is an expensive re-decode; the 16 i8 sub-scales are cheap
    // byte reads, so d is hoisted and the i8 scale stays per element.
    static void gemv_q6_k_hoisted(const uint8_t* A, const float* x, float* y,
                                  int64_t n_rows, int64_t n_cols) {
        constexpr int qk = 256, bb = 210;
        for (int64_t r = 0; r < n_rows; ++r) {
            int64_t blocks = (n_cols + qk - 1) / qk;
            const uint8_t* row = A + r * blocks * bb;
            float sum = 0.0f;
            for (int64_t b = 0; b < blocks; ++b) {
                const uint8_t* blk = row + b * bb;
                const uint8_t* ql = blk;
                const uint8_t* qh = blk + 128;
                const int8_t* scales = reinterpret_cast<const int8_t*>(blk + 192);
                const float d = f16_to_float(*reinterpret_cast<const uint16_t*>(blk + 208));
                for (int64_t i = 0; i < qk && b * qk + i < n_cols; ++i) {
                    const int super = static_cast<int>(i) / 128;
                    const int pos = static_cast<int>(i) % 128;
                    const int group = pos / 32;
                    const int l = pos % 32;
                    const int is = l / 16;
                    const uint8_t qlb = ql[super * 64 + l + ((group & 1) ? 32 : 0)];
                    const uint8_t lo = (group < 2) ? (qlb & 0xF) : (qlb >> 4);
                    const uint8_t hi = (qh[super * 32 + l] >> (group * 2)) & 3;
                    const int q6 = static_cast<int>(lo | (hi << 4)) - 32;
                    sum += d * static_cast<float>(scales[super * 8 + group * 2 + is]) *
                           static_cast<float>(q6) * x[b * qk + i];
                }
            }
            y[r] = sum;
        }
    }

    // Q5_K: {f16 d, dmin; u8 scales[12]; u8 qh[32]; u8 qs[128]} 256 elems / 176 B.
    // Like Q4_K, d/dmin are f16 super-block scales and scales[] packs 8 six-bit
    // (scale,min) pairs; qh adds one high bit per 32-elem half. Hoist d/dmin once
    // and pre-expand the 8 pairs into pre-scaled ds/dm arrays (bit-identical to
    // dequant_element's d*sc*q5 - dmin*m).
    static void gemv_q5_k_hoisted(const uint8_t* A, const float* x, float* y,
                                  int64_t n_rows, int64_t n_cols) {
        constexpr int qk = 256, bb = 176;
        for (int64_t r = 0; r < n_rows; ++r) {
            int64_t blocks = (n_cols + qk - 1) / qk;
            const uint8_t* row = A + r * blocks * bb;
            float sum = 0.0f;
            for (int64_t b = 0; b < blocks; ++b) {
                const uint8_t* blk = row + b * bb;
                const uint8_t* scales = blk + 4;
                const uint8_t* qh = blk + 16;
                const uint8_t* qs = blk + 48;
                const float d = f16_to_float(*reinterpret_cast<const uint16_t*>(blk + 0));
                const float dmin = f16_to_float(*reinterpret_cast<const uint16_t*>(blk + 2));
                float ds[8], dm[8];
                for (int h = 0; h < 8; ++h) {
                    uint8_t sc, m;
                    if (h < 4) {
                        sc = scales[h] & 63;
                        m = scales[h + 4] & 63;
                    } else {
                        sc = static_cast<uint8_t>((scales[h + 4] & 0xF) | ((scales[h - 4] >> 6) << 4));
                        m = static_cast<uint8_t>((scales[h + 4] >> 4) | ((scales[h - 0] >> 6) << 4));
                    }
                    ds[h] = d * static_cast<float>(sc);
                    dm[h] = dmin * static_cast<float>(m);
                }
                for (int64_t i = 0; i < qk && b * qk + i < n_cols; ++i) {
                    const int group = static_cast<int>(i) / 64;
                    const int sub = (static_cast<int>(i) % 64) / 32;
                    const int l = static_cast<int>(i) % 32;
                    const uint8_t u = static_cast<uint8_t>(sub ? (2 << (2 * group)) : (1 << (2 * group)));
                    const uint8_t q5 = static_cast<uint8_t>(
                        (sub ? (qs[group * 32 + l] >> 4) : (qs[group * 32 + l] & 0xF))
                        + ((qh[l] & u) ? 16 : 0));
                    const int h = group * 2 + sub;
                    sum += (static_cast<float>(q5) * ds[h] - dm[h]) * x[b * qk + i];
                }
            }
            y[r] = sum;
        }
    }

    // Q8_K: {f32 d; i8 qs[256]; i16 bsums[16]} 256 elems / 292 B. d is an f32
    // super-block scale (not f16); qs[i] is a plain i8. Hoist the f32 d read once
    // per block (bit-identical to dequant_element's d * qs[i]).
    static void gemv_q8_k_hoisted(const uint8_t* A, const float* x, float* y,
                                  int64_t n_rows, int64_t n_cols) {
        constexpr int qk = 256, bb = 292;
        for (int64_t r = 0; r < n_rows; ++r) {
            int64_t blocks = (n_cols + qk - 1) / qk;
            const uint8_t* row = A + r * blocks * bb;
            float sum = 0.0f;
            for (int64_t b = 0; b < blocks; ++b) {
                const uint8_t* blk = row + b * bb;
                float d;
                std::memcpy(&d, blk, 4);  // f32 super-block scale
                const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 4);
                for (int64_t i = 0; i < qk && b * qk + i < n_cols; ++i) {
                    sum += d * static_cast<float>(qs[i]) * x[b * qk + i];
                }
            }
            y[r] = sum;
        }
    }

    // Q5_1: {f16 d; f16 m; u32 qh; u8 qs[16]} 32 elems / 24 B.
    // Hoist the f16 d/m decodes and the u32 qh read once per block; per element
    // assemble the 5-bit value exactly as dequant_element does (qs nibble | qh
    // high bit) and apply val*scale + minv (bit-identical to the uniform loop).
    static void gemv_q5_1_hoisted(const uint8_t* A, const float* x, float* y,
                                  int64_t n_rows, int64_t n_cols) {
        constexpr int qk = 32, bb = 24;
        for (int64_t r = 0; r < n_rows; ++r) {
            int64_t blocks = (n_cols + qk - 1) / qk;
            const uint8_t* row = A + r * blocks * bb;
            float sum = 0.0f;
            for (int64_t b = 0; b < blocks; ++b) {
                const uint8_t* blk = row + b * bb;
                uint16_t d16, m16;
                std::memcpy(&d16, blk + 0, 2);
                std::memcpy(&m16, blk + 2, 2);
                const float scale = f16_to_float(d16);
                const float minv  = f16_to_float(m16);
                uint32_t qh;
                std::memcpy(&qh, blk + 4, 4);
                for (int64_t i = 0; i < qk && b * qk + i < n_cols; ++i) {
                    const int idx = (i < 16) ? static_cast<int>(i) : static_cast<int>(i) - 16;
                    const uint8_t xh0 = ((qh >> idx) << 4) & 0x10;
                    const uint8_t xh1 = ((qh >> (idx + 12)) & 0x10);
                    const int x0 = (blk[8 + idx] & 0x0F) | xh0;
                    const int x1 = (blk[8 + idx] >> 4) | xh1;
                    const int val = (i < 16) ? x0 : x1;
                    sum += (static_cast<float>(val) * scale + minv) * x[b * qk + i];
                }
            }
            y[r] = sum;
        }
    }

    // BF16: qk=1, 2-byte elements. Inline the <<16 conversion — the
    // out-of-line dequant_element switch costs more than the decode itself.
    static void gemv_bf16(const uint8_t* A, const float* x, float* y,
                          int64_t n_rows, int64_t n_cols) {
        for (int64_t r = 0; r < n_rows; ++r) {
            const uint8_t* row = A + static_cast<size_t>(r) * n_cols * 2;
            float sum = 0.0f;
            for (int64_t c = 0; c < n_cols; ++c) {
                uint16_t h;
                std::memcpy(&h, row + static_cast<size_t>(c) * 2, 2);
                sum += bf16_to_float(h) * x[c];
            }
            y[r] = sum;
        }
    }

    // IQ4_NL: {f16 d; u8 qs[16]} 18B/32 — hoist the f16 scale decode once
    // per block (the generic per-element path re-decodes it 32×). The nibble
    // → codebook math mirrors dequant_element exactly: d * (float)table[idx],
    // accumulated in ascending column order (bit-identical to the fallback).
    static void gemv_iq4_nl_hoisted(const uint8_t* A, const float* x, float* y,
                                    int64_t n_rows, int64_t n_cols) {
        constexpr int qk = 32, bb = 18;
        for (int64_t r = 0; r < n_rows; ++r) {
            const int64_t blocks = (n_cols + qk - 1) / qk;
            const uint8_t* row = A + static_cast<size_t>(r) * blocks * bb;
            float sum = 0.0f;
            for (int64_t b = 0; b < blocks; ++b) {
                const uint8_t* blk = row + static_cast<size_t>(b) * bb;
                uint16_t d16;
                std::memcpy(&d16, blk, 2);
                const float d = f16_to_float(d16);
                for (int64_t i = 0; i < qk && b * qk + i < n_cols; ++i) {
                    const int j = (i < 16) ? static_cast<int>(i)
                                           : static_cast<int>(i) - 16;
                    const uint8_t q = blk[2 + j];
                    const int idx = (i < 16) ? (q & 0xF) : (q >> 4);
                    const float w = d * static_cast<float>(kvalues_iq4nl[idx]);
                    sum += w * x[b * qk + i];
                }
            }
            y[r] = sum;
        }
    }

    // IQ1_S: {f16 d; u8 qs[32]; u16 qh[8]} 50B/256 — hoist the f16 scale per
    // block and (dl, delta) per 32-element subblock; per element it's one grid
    // byte + two multiplies. Mirrors dequant_element's IQ1_S case exactly:
    // same products, same grouping, and the nested ib/l/j loops visit i in
    // ascending order (= the generic branch's accumulation order), so results
    // are bit-identical with -ffp-contract=off.
    static void gemv_iq1_s_hoisted(const uint8_t* A, const float* x, float* y,
                                   int64_t n_rows, int64_t n_cols) {
        constexpr int qk = 256, bb = 50;
        constexpr float kIQ1S_DELTA = 0.125f;  // mirrors quant_block.cpp IQ1S_DELTA
        for (int64_t r = 0; r < n_rows; ++r) {
            const int64_t blocks = (n_cols + qk - 1) / qk;
            const uint8_t* row = A + static_cast<size_t>(r) * blocks * bb;
            float sum = 0.0f;
            for (int64_t b = 0; b < blocks; ++b) {
                const uint8_t* blk = row + static_cast<size_t>(b) * bb;
                uint16_t d16;
                std::memcpy(&d16, blk, 2);
                const float d = f16_to_float(d16);
                for (int64_t ib = 0; ib < 8; ++ib) {
                    const int64_t i_base = b * qk + ib * 32;
                    if (i_base >= n_cols) break;
                    const uint16_t qh = static_cast<uint16_t>(
                        blk[34 + 2 * ib] | (blk[35 + 2 * ib] << 8));
                    const float dl = d * (2.f * static_cast<float>((qh >> 12) & 7) + 1.f);
                    const float delta = (qh & 0x8000) ? -kIQ1S_DELTA : kIQ1S_DELTA;
                    for (int64_t l = 0; l < 4; ++l) {
                        const int64_t i0 = i_base + l * 8;
                        if (i0 >= n_cols) break;
                        const int idx = static_cast<int>(blk[2 + 4 * ib + l]) |
                                        (((qh >> (3 * l)) & 7) << 8);
                        const int8_t* g =
                            reinterpret_cast<const int8_t*>(&iq1s_grid[idx]);
                        const int64_t jmax = std::min<int64_t>(8, n_cols - i0);
                        for (int64_t j = 0; j < jmax; ++j) {
                            sum += dl * (static_cast<float>(g[j]) + delta) * x[i0 + j];
                        }
                    }
                }
            }
            y[r] = sum;
        }
    }

    // IQ2_XXS: {f16 d; u16 qs[32]} 66B/256 — hoist d per block, the per-
    // subblock a1/db and the per-(subblock,l) sign byte + grid row. Mirrors
    // dequant_element's IQ2_XXS case exactly (same products/grouping/order;
    // bit-identical with -ffp-contract=off).
    static void gemv_iq2_xxs_hoisted(const uint8_t* A, const float* x, float* y,
                                     int64_t n_rows, int64_t n_cols) {
        constexpr int qk = 256, bb = 66;
        for (int64_t r = 0; r < n_rows; ++r) {
            const int64_t blocks = (n_cols + qk - 1) / qk;
            const uint8_t* row = A + static_cast<size_t>(r) * blocks * bb;
            float sum = 0.0f;
            for (int64_t b = 0; b < blocks; ++b) {
                const uint8_t* blk = row + static_cast<size_t>(b) * bb;
                uint16_t d16;
                std::memcpy(&d16, blk, 2);
                const float d = f16_to_float(d16);
                for (int64_t ib = 0; ib < 8; ++ib) {
                    const int64_t i_base = b * qk + ib * 32;
                    if (i_base >= n_cols) break;
                    const int64_t base = 2 + 8 * ib;
                    uint32_t a1 = 0;
                    for (int t = 0; t < 4; ++t) {
                        a1 |= static_cast<uint32_t>(blk[base + 4 + t]) << (8 * t);
                    }
                    const float db = d * (0.5f + static_cast<float>(a1 >> 28)) * 0.25f;
                    for (int64_t l = 0; l < 4; ++l) {
                        const int64_t i0 = i_base + l * 8;
                        if (i0 >= n_cols) break;
                        const uint8_t* g = reinterpret_cast<const uint8_t*>(
                            &iq2xxs_grid[blk[base + l]]);
                        const uint8_t signs = ksigns_iq2xs[(a1 >> (7 * l)) & 127];
                        const int64_t jmax = std::min<int64_t>(8, n_cols - i0);
                        for (int64_t j = 0; j < jmax; ++j) {
                            sum += db * static_cast<float>(g[j]) *
                                   (signs & kmask_iq2xs[j] ? -1.f : 1.f) * x[i0 + j];
                        }
                    }
                }
            }
            y[r] = sum;
        }
    }

    // IQ2_XS: {f16 d; u16 qs[32]; u8 scales[8]} 74B/256 — hoist d per block,
    // the subblock scale byte per ib, and (db, grid row, signs) per (ib,l).
    // Mirrors dequant_element's IQ2_XS case exactly (same products/grouping/
    // order; bit-identical with -ffp-contract=off).
    static void gemv_iq2_xs_hoisted(const uint8_t* A, const float* x, float* y,
                                    int64_t n_rows, int64_t n_cols) {
        constexpr int qk = 256, bb = 74;
        for (int64_t r = 0; r < n_rows; ++r) {
            const int64_t blocks = (n_cols + qk - 1) / qk;
            const uint8_t* row = A + static_cast<size_t>(r) * blocks * bb;
            float sum = 0.0f;
            for (int64_t b = 0; b < blocks; ++b) {
                const uint8_t* blk = row + static_cast<size_t>(b) * bb;
                uint16_t d16;
                std::memcpy(&d16, blk, 2);
                const float d = f16_to_float(d16);
                for (int64_t ib = 0; ib < 8; ++ib) {
                    const int64_t i_base = b * qk + ib * 32;
                    if (i_base >= n_cols) break;
                    const uint8_t sc = blk[66 + ib];
                    const int64_t qbase = 2 + 8 * ib;
                    for (int64_t l = 0; l < 4; ++l) {
                        const int64_t i0 = i_base + l * 8;
                        if (i0 >= n_cols) break;
                        const float db = d * (0.5f + static_cast<float>(l / 2 ? (sc >> 4) : (sc & 0xF))) * 0.25f;
                        const uint16_t u = static_cast<uint16_t>(
                            blk[qbase + 2 * l] | (blk[qbase + 2 * l + 1] << 8));
                        const uint8_t* g = reinterpret_cast<const uint8_t*>(&iq2xs_grid[u & 511]);
                        const uint8_t signs = ksigns_iq2xs[u >> 9];
                        const int64_t jmax = std::min<int64_t>(8, n_cols - i0);
                        for (int64_t j = 0; j < jmax; ++j) {
                            sum += db * static_cast<float>(g[j]) *
                                   (signs & kmask_iq2xs[j] ? -1.f : 1.f) * x[i0 + j];
                        }
                    }
                }
            }
            y[r] = sum;
        }
    }

    // IQ2_S: {f16 d; u8 qs[64]; u8 qh[8]; u8 scales[8]} 82B/256 — hoist d
    // per block, (sc, qhb) per ib, and (dl, grid row, signs) per (ib,l).
    // Mirrors dequant_element's IQ2_S case exactly (bit-identical with
    // -ffp-contract=off).
    static void gemv_iq2_s_hoisted(const uint8_t* A, const float* x, float* y,
                                   int64_t n_rows, int64_t n_cols) {
        constexpr int qk = 256, bb = 82;
        for (int64_t r = 0; r < n_rows; ++r) {
            const int64_t blocks = (n_cols + qk - 1) / qk;
            const uint8_t* row = A + static_cast<size_t>(r) * blocks * bb;
            float sum = 0.0f;
            for (int64_t b = 0; b < blocks; ++b) {
                const uint8_t* blk = row + static_cast<size_t>(b) * bb;
                uint16_t d16;
                std::memcpy(&d16, blk, 2);
                const float d = f16_to_float(d16);
                for (int64_t ib = 0; ib < 8; ++ib) {
                    const int64_t i_base = b * qk + ib * 32;
                    if (i_base >= n_cols) break;
                    const uint8_t sc = blk[74 + ib];
                    const uint8_t qhb = blk[66 + ib];
                    for (int64_t l = 0; l < 4; ++l) {
                        const int64_t i0 = i_base + l * 8;
                        if (i0 >= n_cols) break;
                        const float dl = d * (0.5f + static_cast<float>(l / 2 ? (sc >> 4) : (sc & 0xF))) * 0.25f;
                        const uint8_t qsb = blk[2 + 4 * ib + l];
                        const uint16_t grid_idx =
                            static_cast<uint16_t>(qsb | ((qhb << (8 - 2 * l)) & 0x300));
                        const uint8_t* g = reinterpret_cast<const uint8_t*>(&iq2s_grid[grid_idx]);
                        const uint8_t signs = blk[34 + 4 * ib + l];
                        const int64_t jmax = std::min<int64_t>(8, n_cols - i0);
                        for (int64_t j = 0; j < jmax; ++j) {
                            sum += dl * static_cast<float>(g[j]) *
                                   (signs & kmask_iq2xs[j] ? -1.f : 1.f) * x[i0 + j];
                        }
                    }
                }
            }
            y[r] = sum;
        }
    }

    // IQ3_XXS: {f16 d; u8 qs[96]} 98B/256 — hoist d per block, (aux, db)
    // per ib, and (signs, the two grid rows — the sel byte depends on j<4)
    // per (ib,l). Mirrors dequant_element's IQ3_XXS case exactly
    // (bit-identical with -ffp-contract=off).
    static void gemv_iq3_xxs_hoisted(const uint8_t* A, const float* x, float* y,
                                     int64_t n_rows, int64_t n_cols) {
        constexpr int qk = 256, bb = 98;
        for (int64_t r = 0; r < n_rows; ++r) {
            const int64_t blocks = (n_cols + qk - 1) / qk;
            const uint8_t* row = A + static_cast<size_t>(r) * blocks * bb;
            float sum = 0.0f;
            for (int64_t b = 0; b < blocks; ++b) {
                const uint8_t* blk = row + static_cast<size_t>(b) * bb;
                uint16_t d16;
                std::memcpy(&d16, blk, 2);
                const float d = f16_to_float(d16);
                const uint8_t* qs = blk + 2;
                for (int64_t ib = 0; ib < 8; ++ib) {
                    const int64_t i_base = b * qk + ib * 32;
                    if (i_base >= n_cols) break;
                    const uint32_t aux = static_cast<uint32_t>(blk[66 + 4 * ib]) |
                        (static_cast<uint32_t>(blk[67 + 4 * ib]) << 8) |
                        (static_cast<uint32_t>(blk[68 + 4 * ib]) << 16) |
                        (static_cast<uint32_t>(blk[69 + 4 * ib]) << 24);
                    const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
                    for (int64_t l = 0; l < 4; ++l) {
                        const int64_t i0 = i_base + l * 8;
                        if (i0 >= n_cols) break;
                        const uint8_t signs = ksigns_iq2xs[(aux >> (7 * l)) & 127];
                        const uint32_t* g_lo = &iq3xxs_grid[qs[8 * ib + 2 * l]];
                        const uint32_t* g_hi = &iq3xxs_grid[qs[8 * ib + 2 * l + 1]];
                        const int64_t jmax = std::min<int64_t>(8, n_cols - i0);
                        for (int64_t j = 0; j < jmax; ++j) {
                            const uint8_t* g =
                                reinterpret_cast<const uint8_t*>((j < 4) ? g_lo : g_hi);
                            sum += db * static_cast<float>(g[j & 3]) *
                                   (signs & kmask_iq2xs[j] ? -1.f : 1.f) * x[i0 + j];
                        }
                    }
                }
            }
            y[r] = sum;
        }
    }

    // IQ3_S: {f16 d; u8 qs[64]; u8 qh[8]; u8 signs[32]; u8 scales[4]}
    // 110B/256 — hoist d per block, (sc, db, qh) per ib, and (signs, the two
    // grid rows — the sel byte and shift depend on j<4) per (ib,l). Mirrors
    // dequant_element's IQ3_S case exactly (bit-identical with
    // -ffp-contract=off).
    static void gemv_iq3_s_hoisted(const uint8_t* A, const float* x, float* y,
                                   int64_t n_rows, int64_t n_cols) {
        constexpr int qk = 256, bb = 110;
        for (int64_t r = 0; r < n_rows; ++r) {
            const int64_t blocks = (n_cols + qk - 1) / qk;
            const uint8_t* row = A + static_cast<size_t>(r) * blocks * bb;
            float sum = 0.0f;
            for (int64_t b = 0; b < blocks; ++b) {
                const uint8_t* blk = row + static_cast<size_t>(b) * bb;
                uint16_t d16;
                std::memcpy(&d16, blk, 2);
                const float d = f16_to_float(d16);
                for (int64_t ib = 0; ib < 8; ++ib) {
                    const int64_t i_base = b * qk + ib * 32;
                    if (i_base >= n_cols) break;
                    const uint8_t sc = blk[106 + ib / 2];
                    const float db = d * (1.f + 2.f * static_cast<float>(ib % 2 ? (sc >> 4) : (sc & 0xF)));
                    const uint8_t qh = blk[66 + ib];
                    for (int64_t l = 0; l < 4; ++l) {
                        const int64_t i0 = i_base + l * 8;
                        if (i0 >= n_cols) break;
                        const uint8_t signs = blk[74 + 4 * ib + l];
                        const uint8_t qsb_lo = blk[2 + 8 * ib + 2 * l];
                        const uint8_t qsb_hi = blk[2 + 8 * ib + 2 * l + 1];
                        const uint32_t* g_lo = &iq3s_grid[qsb_lo | ((qh << (8 - 2 * l)) & 0x100)];
                        const uint32_t* g_hi = &iq3s_grid[qsb_hi | ((qh << (7 - 2 * l)) & 0x100)];
                        const int64_t jmax = std::min<int64_t>(8, n_cols - i0);
                        for (int64_t j = 0; j < jmax; ++j) {
                            const uint8_t* g =
                                reinterpret_cast<const uint8_t*>((j < 4) ? g_lo : g_hi);
                            sum += db * static_cast<float>(g[j & 3]) *
                                   (signs & kmask_iq2xs[j] ? -1.f : 1.f) * x[i0 + j];
                        }
                    }
                }
            }
            y[r] = sum;
        }
    }

    // IQ1_M: {u8 qs[32]; u8 qh[16]; u8 scales[8]=u16[4]} 56B/256 — hoist the
    // nibble-packed scale (d) per block, scv per ib, and (s6, dl, qhb, idx,
    // grid row, delta) per (ib,l). Shares IQ1S_DELTA with IQ1_S. Mirrors
    // dequant_element's IQ1_M case exactly (bit-identical with
    // -ffp-contract=off).
    static void gemv_iq1_m_hoisted(const uint8_t* A, const float* x, float* y,
                                   int64_t n_rows, int64_t n_cols) {
        constexpr int qk = 256, bb = 56;
        constexpr float kIQ1S_DELTA = 0.125f;  // mirrors quant_block.cpp IQ1S_DELTA
        for (int64_t r = 0; r < n_rows; ++r) {
            const int64_t blocks = (n_cols + qk - 1) / qk;
            const uint8_t* row = A + static_cast<size_t>(r) * blocks * bb;
            float sum = 0.0f;
            for (int64_t b = 0; b < blocks; ++b) {
                const uint8_t* blk = row + static_cast<size_t>(b) * bb;
                const uint16_t* sc = reinterpret_cast<const uint16_t*>(blk + 48);
                const uint16_t scale_u16 = static_cast<uint16_t>(
                    (sc[0] >> 12) | ((sc[1] >> 8) & 0xF0) | ((sc[2] >> 4) & 0xF00) | (sc[3] & 0xF000));
                const float d = f16_to_float(scale_u16);
                const uint8_t* qs = blk;
                const uint8_t* qh = blk + 32;
                for (int64_t ib = 0; ib < 8; ++ib) {
                    const int64_t i_base = b * qk + ib * 32;
                    if (i_base >= n_cols) break;
                    const uint16_t scv = sc[ib / 2];
                    for (int64_t l = 0; l < 4; ++l) {
                        const int64_t i0 = i_base + l * 8;
                        if (i0 >= n_cols) break;
                        const uint8_t s6 = static_cast<uint8_t>(
                            (scv >> (6 * (ib % 2) + (l >= 2 ? 3 : 0))) & 7);
                        const float dl = d * (2.f * static_cast<float>(s6) + 1.f);
                        const uint8_t qhb = qh[2 * ib + (l >= 2 ? 1 : 0)];
                        const int idx = static_cast<int>(qs[4 * ib + l]) |
                                        ((qhb << ((l % 2) ? 4 : 8)) & 0x700);
                        const int8_t* g = reinterpret_cast<const int8_t*>(&iq1s_grid[idx]);
                        const float delta = (qhb & ((l % 2) ? 0x80 : 0x08)) ? -kIQ1S_DELTA : kIQ1S_DELTA;
                        const int64_t jmax = std::min<int64_t>(8, n_cols - i0);
                        for (int64_t j = 0; j < jmax; ++j) {
                            sum += dl * (static_cast<float>(g[j]) + delta) * x[i0 + j];
                        }
                    }
                }
            }
            y[r] = sum;
        }
    }

    // IQ4_XS: {f16 d; u16 scales_h; u8 scales_l[4]; u8 qs[128]} 136B/256 —
    // hoist d+scales_h per block and the 6-bit scale (dl) per 32-element
    // subblock. Mirrors dequant_element's IQ4_XS case exactly (bit-identical
    // with -ffp-contract=off).
    static void gemv_iq4_xs_hoisted(const uint8_t* A, const float* x, float* y,
                                    int64_t n_rows, int64_t n_cols) {
        constexpr int qk = 256, bb = 136;
        for (int64_t r = 0; r < n_rows; ++r) {
            const int64_t blocks = (n_cols + qk - 1) / qk;
            const uint8_t* row = A + static_cast<size_t>(r) * blocks * bb;
            float sum = 0.0f;
            for (int64_t b = 0; b < blocks; ++b) {
                const uint8_t* blk = row + static_cast<size_t>(b) * bb;
                uint16_t d16;
                std::memcpy(&d16, blk, 2);
                const float d = f16_to_float(d16);
                const uint16_t scales_h = static_cast<uint16_t>(blk[2] | (blk[3] << 8));
                for (int64_t ib = 0; ib < 8; ++ib) {
                    const int64_t i_base = b * qk + ib * 32;
                    if (i_base >= n_cols) break;
                    const uint8_t sl = blk[4 + ib / 2];
                    const int ls = ((sl >> (4 * (ib % 2))) & 0xF) |
                                   (((scales_h >> (2 * ib)) & 3) << 4);
                    const float dl = d * static_cast<float>(ls - 32);
                    const int64_t jmax = std::min<int64_t>(32, n_cols - i_base);
                    for (int64_t pos = 0; pos < jmax; ++pos) {
                        const int64_t jj = (pos < 16) ? pos : pos - 16;
                        const uint8_t q = blk[8 + 16 * ib + jj];
                        const int idx = (pos < 16) ? (q & 0xF) : (q >> 4);
                        sum += dl * static_cast<float>(kvalues_iq4nl[idx]) * x[i_base + pos];
                    }
                }
            }
            y[r] = sum;
        }
    }

    // ── Phase 6.20: Generic Quantized GEMV (CPU, real reference layouts) ────
    void dispatch_gemv(QuantType quant, const uint8_t* A,
                       const float* x, float* y,
                       int64_t n_rows, int64_t n_cols) override {
        switch (quant) {
            case QuantType::FP32:
                // y = W * x with row-major W [n_rows, n_cols], N=1 column of x.
                dispatch_matmul(reinterpret_cast<const float*>(A), x, y,
                                n_rows, n_cols, 1);
                break;

            case QuantType::FP8_E5M2:
                dispatch_gemv_fp8_e5m2(A, x, y, n_rows, n_cols);
                break;

            // Dedicated hoisted kernels (scale decoded once per block).
            case QuantType::Q4_0:
                gemv_q4_0_hoisted(A, x, y, n_rows, n_cols);
                break;
            case QuantType::Q8_0:
                gemv_q8_0_hoisted(A, x, y, n_rows, n_cols);
                break;
            case QuantType::Q4_K:
                gemv_q4_k_hoisted(A, x, y, n_rows, n_cols);
                break;
            case QuantType::Q6_K:
                gemv_q6_k_hoisted(A, x, y, n_rows, n_cols);
                break;
            case QuantType::Q5_K:
                gemv_q5_k_hoisted(A, x, y, n_rows, n_cols);
                break;
            case QuantType::Q8_K:
                gemv_q8_k_hoisted(A, x, y, n_rows, n_cols);
                break;
            case QuantType::Q5_1:
                gemv_q5_1_hoisted(A, x, y, n_rows, n_cols);
                break;
            case QuantType::BF16:
                gemv_bf16(A, x, y, n_rows, n_cols);
                break;
            case QuantType::IQ4_NL:
                gemv_iq4_nl_hoisted(A, x, y, n_rows, n_cols);
                break;
            case QuantType::IQ1_S:
                gemv_iq1_s_hoisted(A, x, y, n_rows, n_cols);
                break;
            case QuantType::IQ2_XXS:
                gemv_iq2_xxs_hoisted(A, x, y, n_rows, n_cols);
                break;
            case QuantType::IQ2_XS:
                gemv_iq2_xs_hoisted(A, x, y, n_rows, n_cols);
                break;
            case QuantType::IQ2_S:
                gemv_iq2_s_hoisted(A, x, y, n_rows, n_cols);
                break;
            case QuantType::IQ3_XXS:
                gemv_iq3_xxs_hoisted(A, x, y, n_rows, n_cols);
                break;
            case QuantType::IQ3_S:
                gemv_iq3_s_hoisted(A, x, y, n_rows, n_cols);
                break;
            case QuantType::IQ1_M:
                gemv_iq1_m_hoisted(A, x, y, n_rows, n_cols);
                break;
            case QuantType::IQ4_XS:
                gemv_iq4_xs_hoisted(A, x, y, n_rows, n_cols);
                break;

            default: {
                if (!can_dequant(quant)) {
                    throw std::runtime_error("dispatch_gemv: unimplemented "
                        "quantization type on CPU");
                }
                QuantLayout L = quant_layout(quant);
                // Uniform per-element GEMV: y[r] = sum over columns of
                // dequant_element(block, i) * x[col].
                for (int64_t r = 0; r < n_rows; ++r) {
                    int64_t blocks = (n_cols + L.qk - 1) / L.qk;
                    const uint8_t* row = A + r * blocks * L.block_bytes;
                    float sum = 0.0f;
                    for (int64_t b = 0; b < blocks; ++b) {
                        const uint8_t* blk = row + b * L.block_bytes;
                        for (int64_t i = 0; i < L.qk && b * L.qk + i < n_cols; ++i) {
                            // ponytail: dequant_element re-reads the block scale per
                            // element; hoist it per block if a profiler shows a GEMV
                            // throughput regression.
                            sum += dequant_element(quant, blk, static_cast<int>(i)) *
                                   x[b * L.qk + i];
                        }
                    }
                    y[r] = sum;
                }
                break;
            }
        }
    }

    // ── Phase 3: FlashAttention (CPU fallback — naive) ─────────────────
    void dispatch_flash_attention(
        const float* q, const float* k, const float* v, float* out,
        int64_t batch_size, int64_t n_heads, int64_t n_kv_heads,
        int64_t seq_q, int64_t seq_k, int64_t head_dim,
        float scale, bool is_causal,
        const int32_t* positions = nullptr,
        int64_t window = 0, const float* sinks = nullptr,
        const float* mask = nullptr) override
    {
        // Naive O(N^2) attention as CPU fallback.
        // Q/K/V are in the token-major layout produced by the executor
        // (embd_to_attention): Q is [seq_q, n_heads, head_dim] (flat index
        // (t*n_heads + h)*head_dim + d); K/V are [seq_k, n_kv_heads, head_dim]
        // ((t*n_kv_heads + h)*head_dim + d). An earlier version assumed a
        // head-major [heads, seq, dim] layout, which silently scrambled every
        // tensor whenever seq > 1 (the single-token decode Q row happened to
        // coincide, so only prefill/multi-token paths broke). GQA: Q head h
        // reads KV head (h * n_kv_heads / n_heads). `out` is pre-zeroed by the
        // caller, so the final pass accumulates into it.
        for (int64_t b = 0; b < batch_size; ++b) {
            for (int64_t i = 0; i < seq_q; ++i) {
                const float* q_row = q + (b * seq_q + i) * n_heads * head_dim;
                float* out_row = out + (b * seq_q + i) * n_heads * head_dim;
                // Query i is the (seq_k - seq_q + i)-th entry of `positions`:
                // the positions array spans the FULL kv range (cached +
                // current tokens), while i indexes the current batch only.
                // (Reading positions[i] treated the first decode query as
                // position 0, so the causal mask kept only key 0.)
                int32_t q_pos = positions ? positions[seq_k - seq_q + i]
                                          : static_cast<int32_t>(i);
                for (int64_t h = 0; h < n_heads; ++h) {
                    const float* q_ptr = q_row + h * head_dim;
                    const int64_t kv_head = (h * n_kv_heads) / n_heads;
                    // Pass 1: max for numerically-stable softmax. Sinks seed it
                    // with the head's sink logit (the virtual token's score).
                    float max_val = sinks ? sinks[h] : -1e30f;
                    for (int64_t j = 0; j < seq_k; ++j) {
                        const float* k_ptr = k + (b * seq_k + j) * n_kv_heads * head_dim
                                             + kv_head * head_dim;
                        float score = 0.0f;
                        for (int64_t d = 0; d < head_dim; ++d)
                            score += q_ptr[d] * k_ptr[d];
                        score *= scale;
                        if (mask) score += mask[i * seq_k + j];
                        int32_t k_pos = positions ? positions[j] : static_cast<int32_t>(j);
                        if ((is_causal && k_pos > q_pos) ||
                            (window > 0 && k_pos < q_pos - window + 1)) continue;
                        max_val = std::max(max_val, score);
                    }
                    // Pass 2: sum of exp(score - max). Sinks add the virtual
                    // token's weight, exp(sink - max); it has no V contribution.
                    float sum = sinks ? std::exp(sinks[h] - max_val) : 0.0f;
                    for (int64_t j = 0; j < seq_k; ++j) {
                        const float* k_ptr = k + (b * seq_k + j) * n_kv_heads * head_dim
                                             + kv_head * head_dim;
                        float score = 0.0f;
                        for (int64_t d = 0; d < head_dim; ++d)
                            score += q_ptr[d] * k_ptr[d];
                        score *= scale;
                        if (mask) score += mask[i * seq_k + j];
                        int32_t k_pos = positions ? positions[j] : static_cast<int32_t>(j);
                        if ((is_causal && k_pos > q_pos) ||
                            (window > 0 && k_pos < q_pos - window + 1)) continue;
                        sum += std::exp(score - max_val);
                    }
                    // Pass 3: accumulate weighted V into the (pre-zeroed) output.
                    float* out_ptr = out_row + h * head_dim;
                    for (int64_t j = 0; j < seq_k; ++j) {
                        const float* k_ptr = k + (b * seq_k + j) * n_kv_heads * head_dim
                                             + kv_head * head_dim;
                        const float* v_ptr = v + (b * seq_k + j) * n_kv_heads * head_dim
                                             + kv_head * head_dim;
                        float score = 0.0f;
                        for (int64_t d = 0; d < head_dim; ++d)
                            score += q_ptr[d] * k_ptr[d];
                        score *= scale;
                        if (mask) score += mask[i * seq_k + j];
                        int32_t k_pos = positions ? positions[j] : static_cast<int32_t>(j);
                        if ((is_causal && k_pos > q_pos) ||
                            (window > 0 && k_pos < q_pos - window + 1)) continue;
                        float w = std::exp(score - max_val) / sum;
                        for (int64_t d = 0; d < head_dim; ++d)
                            out_ptr[d] += w * v_ptr[d];
                    }
                }
            }
        }
    }

    // ── Phase 3: FlashAttention quantized KV (D3, CPU) ─────────────────
    // K/V stay in cache-type storage: the caller passes compact raw rows
    // (token-major [seq_k, n_kv_heads, head_dim], the same block encoding
    // the KV cache uses per row — see llama_kv_cache_view::raw_key_row).
    // The CPU reference dequants each row once with dequant_element — the
    // same values, in the same order, as the old load_key-then-dispatch
    // path — then runs the naive 3-pass kernel above unchanged, so the
    // result is bit-exact with dispatch_flash_attention on dequantized K/V.
    void dispatch_flash_attention_quant(
        const float* q, const uint8_t* k_raw, const uint8_t* v_raw, float* out,
        QuantType kv_quant,
        int64_t batch_size, int64_t n_heads, int64_t n_kv_heads,
        int64_t seq_q, int64_t seq_k, int64_t head_dim,
        float scale, bool is_causal,
        const int32_t* positions = nullptr) override
    {
        // The KV cache stores only the 8 cache types (see set_cache_type);
        // anything else — e.g. a weight quant type — is a caller bug.
        const bool kv_ok = kv_quant == QuantType::FP32 || kv_quant == QuantType::F16 ||
                           kv_quant == QuantType::BF16 || kv_quant == QuantType::Q8_0 ||
                           kv_quant == QuantType::Q4_0 || kv_quant == QuantType::Q5_0 ||
                           kv_quant == QuantType::Q4_1 || kv_quant == QuantType::Q5_1;
        if (!kv_ok) {
            throw std::runtime_error("dispatch_flash_attention_quant: KV type not a KV cache type");
        }
        const QuantLayout L = quant_layout(kv_quant);
        if (L.qk <= 0) {
            throw std::runtime_error("dispatch_flash_attention_quant: KV type has no known layout");
        }
        if (L.qk != 1 && head_dim % L.qk != 0) {
            throw std::runtime_error("dispatch_flash_attention_quant: KV type requires head_dim divisible by " +
                std::to_string(L.qk) + ", got " + std::to_string(head_dim));
        }
        const size_t row_bytes = (L.qk == 1)
            ? static_cast<size_t>(n_kv_heads) * static_cast<size_t>(head_dim) * static_cast<size_t>(L.block_bytes)
            : static_cast<size_t>(n_kv_heads) * static_cast<size_t>(head_dim / L.qk) * static_cast<size_t>(L.block_bytes);
        const int64_t row_elems = n_kv_heads * head_dim;
        const size_t n_rows = static_cast<size_t>(batch_size) * static_cast<size_t>(seq_k);
        std::vector<float> k_deq(n_rows * static_cast<size_t>(row_elems));
        std::vector<float> v_deq(k_deq.size());
        for (size_t r = 0; r < n_rows; ++r) {
            const uint8_t* k_row = k_raw + r * row_bytes;
            const uint8_t* v_row = v_raw + r * row_bytes;
            float* kd = k_deq.data() + r * static_cast<size_t>(row_elems);
            float* vd = v_deq.data() + r * static_cast<size_t>(row_elems);
            for (int64_t i = 0; i < row_elems; ++i) {
                const uint8_t* kb = (L.qk == 1) ? (k_row + static_cast<size_t>(i) * static_cast<size_t>(L.block_bytes))
                                                : (k_row + static_cast<size_t>(i / L.qk) * static_cast<size_t>(L.block_bytes));
                const uint8_t* vb = (L.qk == 1) ? (v_row + static_cast<size_t>(i) * static_cast<size_t>(L.block_bytes))
                                                : (v_row + static_cast<size_t>(i / L.qk) * static_cast<size_t>(L.block_bytes));
                int e = (L.qk == 1) ? 0 : static_cast<int>(i % L.qk);
                kd[i] = dequant_element(kv_quant, kb, e);
                vd[i] = dequant_element(kv_quant, vb, e);
            }
        }
        dispatch_flash_attention(q, k_deq.data(), v_deq.data(), out,
                                 batch_size, n_heads, n_kv_heads,
                                 seq_q, seq_k, head_dim, scale, is_causal, positions);
    }

    // ── Phase 4: PagedAttention (CPU fallback — not implemented) ───────
    void dispatch_paged_attention(
        const float* q, const float* k_cache, const float* v_cache, float* out,
        const int32_t* block_tables, const int32_t* context_lens,
        int64_t batch_size, int64_t n_heads, int64_t n_kv_heads,
        int64_t head_dim, int64_t block_size, int64_t max_blocks_per_seq,
        float scale) override
    {
        std::cerr << "[CpuBackend] PagedAttention CPU fallback not implemented." << std::endl;
    }

    void dispatch_paged_attention_fp8(
        const float* q, const uint8_t* k_cache, const uint8_t* v_cache, float* out,
        const int32_t* block_tables, const int32_t* context_lens,
        int64_t batch_size, int64_t n_heads, int64_t n_kv_heads,
        int64_t head_dim, int64_t block_size, int64_t max_blocks_per_seq,
        float scale) override
    {
        std::cerr << "[CpuBackend] PagedAttention FP8 CPU fallback not implemented." << std::endl;
    }

    void dispatch_paged_attention_int8(
        const float* q, const int8_t* k_cache, const int8_t* v_cache,
        const float* k_scales, const float* v_scales, float* out,
        const int32_t* block_tables, const int32_t* context_lens,
        int64_t batch_size, int64_t n_heads, int64_t n_kv_heads,
        int64_t head_dim, int64_t block_size, int64_t max_blocks_per_seq,
        float scale) override
    {
        std::cerr << "[CpuBackend] PagedAttention INT8 CPU fallback not implemented." << std::endl;
    }

    // ── Phase 6: Fused Kernels ───────────────────────────────────────
    void dispatch_fused_rms_norm_gemv(
        const float* x, const float* W, float* out,
        int64_t hidden_dim, int64_t out_dim, float eps = 1e-6f) override
    {
        Backend::dispatch_fused_rms_norm_gemv(x, W, out, hidden_dim, out_dim, eps);
    }

    void dispatch_fused_add_swiglu(
        const float* x, const float* bias, const float* gate, float* out,
        int64_t hidden_dim) override
    {
        Backend::dispatch_fused_add_swiglu(x, bias, gate, out, hidden_dim);
    }

    // ── Memory Allocation ────────────────────────────────────────────────

    /**
     * @brief The CPU backend's own host allocator (process-lifetime, owned
     *        by this backend).
     */
    IMemoryAllocator* allocator() override { return &cpu_allocator_; }

private:
    CpuMemoryAllocator cpu_allocator_;
};

} // namespace tekom
