// Coverage:
//   dispatch_flash_attention's optional additive selection mask (QSA, qwen4
//   sparse attention): [seq_q, seq_k] row-major, 0.0f keep / -INFINITY drop,
//   folded into the scaled score before the softmax, shared across the batch.
//   mask=nullptr is byte-identical to the old signature (every other arch).
//   Each config runs CPU and Metal against an in-test brute-force reference
//   (max -> sum -> weighted V, same fold) and checks CPU<->Metal parity.
//
// Run: ctest --output-on-failure -R masked_attention
#include "tekom/test/test_common.h"
#include "tekom/backend/cpu/cpu_backend.h"

#ifdef HAVE_METAL
#include "tekom/backend/metal/metal_backend.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

using namespace tekom;
using namespace tekom::test;

static const float NEG_INF = -INFINITY;

// Deterministic, small-magnitude Q/K/V (keeps the softmax away from overflow
// so CPU/Metal rounding is the only difference).
static float q_val(int t, int h, int d) {
    return 0.25f * (static_cast<float>((t * 5 + h * 17 + d * 31) % 13) - 6.0f) / 6.0f;
}
static float k_val(int t, int h, int d) {
    return 0.25f * (static_cast<float>((t * 7 + h * 13 + d * 29) % 17) - 8.0f) / 8.0f;
}
static float v_val(int t, int h, int d) {
    return 0.25f * (static_cast<float>((t * 11 + h * 3 + d * 5) % 19) - 9.0f) / 9.0f;
}

static void build_qkv(std::vector<float>& q, std::vector<float>& k, std::vector<float>& v,
                      int n_heads, int n_kv, int hd, int seq_q, int seq_k) {
    q.assign(static_cast<size_t>(seq_q * n_heads * hd), 0.0f);
    k.assign(static_cast<size_t>(seq_k * n_kv * hd), 0.0f);
    v.assign(static_cast<size_t>(seq_k * n_kv * hd), 0.0f);
    for (int t = 0; t < seq_q; ++t)
        for (int h = 0; h < n_heads; ++h)
            for (int d = 0; d < hd; ++d)
                q[static_cast<size_t>(t * n_heads * hd + h * hd + d)] = q_val(t, h, d);
    for (int t = 0; t < seq_k; ++t)
        for (int h = 0; h < n_kv; ++h)
            for (int d = 0; d < hd; ++d) {
                k[static_cast<size_t>(t * n_kv * hd + h * hd + d)] = k_val(t, h, d);
                v[static_cast<size_t>(t * n_kv * hd + h * hd + d)] = v_val(t, h, d);
            }
}

// Brute-force reference: the mask folds additively into the scaled score
// (-inf cells contribute exp(-inf)=0); the causal rule uses the kernels'
// position math (q_pos = positions[seq_k-seq_q+i] when positions are given,
// else i; k_pos = positions[j] else j). Mirrors the kernel's op order so the
// only difference is GPU rounding.
static std::vector<float> reference_masked(
    const std::vector<float>& q, const std::vector<float>& k, const std::vector<float>& v,
    const std::vector<float>* mask, const std::vector<int32_t>* positions,
    int n_heads, int n_kv, int hd, int seq_q, int seq_k, bool is_causal, float scale) {
    std::vector<float> out(static_cast<size_t>(seq_q * n_heads * hd), 0.0f);
    for (int i = 0; i < seq_q; ++i) {
        const int q_pos = positions
            ? (*positions)[static_cast<size_t>(seq_k - seq_q + i)] : i;
        for (int h = 0; h < n_heads; ++h) {
            const int kv = (h * n_kv) / n_heads;
            const float* qr = &q[static_cast<size_t>(i * n_heads * hd + h * hd)];
            auto score = [&](int j) {
                const float* kr = &k[static_cast<size_t>(j * n_kv * hd + kv * hd)];
                float s = 0.0f;
                for (int d = 0; d < hd; ++d) s += qr[d] * kr[d];
                s *= scale;
                if (mask) s += (*mask)[static_cast<size_t>(i * seq_k + j)];
                return s;
            };
            auto kept = [&](int j) {
                const int k_pos = positions ? (*positions)[static_cast<size_t>(j)] : j;
                return !(is_causal && k_pos > q_pos);
            };
            float m = -1e30f, sum = 0.0f;
            for (int j = 0; j < seq_k; ++j)
                if (kept(j)) m = std::max(m, score(j));
            for (int j = 0; j < seq_k; ++j)
                if (kept(j)) sum += std::exp(score(j) - m);
            float* orow = &out[static_cast<size_t>(i * n_heads * hd + h * hd)];
            for (int j = 0; j < seq_k; ++j) {
                if (!kept(j)) continue;
                const float* vr = &v[static_cast<size_t>(j * n_kv * hd + kv * hd)];
                const float w = std::exp(score(j) - m) / sum;
                for (int d = 0; d < hd; ++d) orow[d] += w * vr[d];
            }
        }
    }
    return out;
}

// Mask patterns (deterministic). Every pattern keeps the diagonal, so no row
// is fully masked (the documented caller contract).

// keep unless (i*37 + j*17) % 5 == 0
static std::vector<float> mask_sparse(int seq_q, int seq_k) {
    std::vector<float> m(static_cast<size_t>(seq_q * seq_k), NEG_INF);
    for (int i = 0; i < seq_q; ++i)
        for (int j = 0; j < seq_k; ++j)
            if ((i * 37 + j * 17) % 5 != 0 || i == j)
                m[static_cast<size_t>(i * seq_k + j)] = 0.0f;
    return m;
}

// QSA-like: blocks of 4 cells; a block is kept when (i + block) % 3 != 0,
// plus the diagonal and the last 3 cells (the "tail").
static std::vector<float> mask_qsa_like(int seq_q, int seq_k) {
    std::vector<float> m(static_cast<size_t>(seq_q * seq_k), NEG_INF);
    for (int i = 0; i < seq_q; ++i)
        for (int j = 0; j < seq_k; ++j)
            if ((i + j / 4) % 3 != 0 || i == j || j >= seq_k - 3)
                m[static_cast<size_t>(i * seq_k + j)] = 0.0f;
    return m;
}

// Run one config on CPU (and Metal when available) and check both against the
// reference; also requires CPU<->Metal parity.
static void check_config(const char* name, int n_heads, int n_kv, int hd,
                         int seq_q, int seq_k, bool is_causal,
                         const std::vector<float>* mask,
                         const std::vector<int32_t>* positions = nullptr) {
    std::vector<float> q, k, v;
    build_qkv(q, k, v, n_heads, n_kv, hd, seq_q, seq_k);
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const float* mask_ptr = mask ? mask->data() : nullptr;
    const int32_t* pos_ptr = positions ? positions->data() : nullptr;

    std::vector<float> ref = reference_masked(q, k, v, mask, positions,
                                              n_heads, n_kv, hd, seq_q, seq_k,
                                              is_causal, scale);

    CpuBackend cpu;
    std::vector<float> out(static_cast<size_t>(seq_q * n_heads * hd), 0.0f);
    cpu.dispatch_flash_attention(q.data(), k.data(), v.data(), out.data(),
                                 1, n_heads, n_kv, seq_q, seq_k, hd, scale, is_causal,
                                 pos_ptr, 0, nullptr, mask_ptr);
    float err = 0.0f;
    for (size_t i = 0; i < out.size(); ++i)
        err = std::max(err, std::fabs(out[i] - ref[i]));
    std::cout << "  " << name << " CPU: max_err=" << err << std::endl;
    REQUIRE(err < 1e-5f);

#ifdef HAVE_METAL
    if (MetalBackend::is_available()) {
        MetalBackend metal;
        std::vector<float> gout(static_cast<size_t>(seq_q * n_heads * hd), 0.0f);
        metal.dispatch_flash_attention(q.data(), k.data(), v.data(), gout.data(),
                                       1, n_heads, n_kv, seq_q, seq_k, hd, scale, is_causal,
                                       pos_ptr, 0, nullptr, mask_ptr);
        float merr = 0.0f;
        for (size_t i = 0; i < gout.size(); ++i)
            merr = std::max(merr, std::fabs(gout[i] - ref[i]));
        float par = 0.0f;
        for (size_t i = 0; i < gout.size(); ++i)
            par = std::max(par, std::fabs(gout[i] - out[i]));
        std::cout << "  " << name << " Metal: max_err=" << merr
                  << " cpu<->metal=" << par << std::endl;
        REQUIRE(merr < 1e-4f);
        REQUIRE(par < 1e-4f);
    } else {
        std::cout << "  " << name << " SKIP Metal (not available)" << std::endl;
    }
#endif
}

// An all-zero mask == no mask: the fold adds 0.0f (exact), so the masked call
// must be bit-identical to the mask=nullptr call.
TEST(flash_mask_zero_equals_null) {
    const int seq = 12, n_heads = 4, n_kv = 2, hd = 16;
    std::vector<float> q, k, v;
    build_qkv(q, k, v, n_heads, n_kv, hd, seq, seq);
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    std::vector<float> zero(static_cast<size_t>(seq * seq), 0.0f);

    CpuBackend cpu;
    std::vector<float> a(static_cast<size_t>(seq * n_heads * hd), 0.0f);
    std::vector<float> b(a.size(), 0.0f);
    cpu.dispatch_flash_attention(q.data(), k.data(), v.data(), a.data(),
                                 1, n_heads, n_kv, seq, seq, hd, scale, false,
                                 nullptr, 0, nullptr, nullptr);
    cpu.dispatch_flash_attention(q.data(), k.data(), v.data(), b.data(),
                                 1, n_heads, n_kv, seq, seq, hd, scale, false,
                                 nullptr, 0, nullptr, zero.data());
    float bit = 0.0f;
    for (size_t i = 0; i < a.size(); ++i)
        bit = std::max(bit, std::fabs(a[i] - b[i]));
    std::cout << "  zero-mask vs null-mask CPU: max_err=" << bit << std::endl;
    REQUIRE(bit == 0.0f);

    check_config("GQA 4:2 zero mask", n_heads, n_kv, hd, seq, seq, false, &zero);
}

// A sparse 0/-inf mask (diagonal kept) vs the brute-force reference.
TEST(flash_mask_sparse) {
    auto m16 = mask_sparse(16, 16);
    check_config("GQA 8:2 sparse mask", 8, 2, 32, 16, 16, false, &m16);
    auto m12 = mask_sparse(12, 12);
    check_config("MHA 4:4 sparse mask", 4, 4, 64, 12, 12, false, &m12);
}

// QSA-like block mask + causal (the executor passes both: the mask replaces
// the causal selector; causal remains a no-op on the retained cells).
TEST(flash_mask_qsa_like_causal) {
    auto m16 = mask_qsa_like(16, 16);
    check_config("GQA 8:2 qsa-like + causal", 8, 2, 32, 16, 16, true, &m16);
    auto m24 = mask_qsa_like(24, 24);
    check_config("MHA 4:4 qsa-like + causal", 4, 4, 16, 24, 24, true, &m24);
}

// Decode-shaped chunk: seq_q < seq_k with positions spanning the full kv
// range (q_pos = positions[seq_k - seq_q + i]); mask + causal over the chunk.
TEST(flash_mask_decode_chunk) {
    const int seq_q = 4, seq_k = 16, n_heads = 8, n_kv = 2, hd = 32;
    auto m = mask_qsa_like(seq_q, seq_k);
    std::vector<int32_t> positions(static_cast<size_t>(seq_k));
    for (int j = 0; j < seq_k; ++j) positions[static_cast<size_t>(j)] = j;
    check_config("GQA 8:2 decode chunk", n_heads, n_kv, hd, seq_q, seq_k, true,
                 &m, &positions);
}

// Semantic pin: a mask that keeps ONLY the diagonal must reproduce v exactly
// (single-element softmax: w = exp(0)/exp(0) = 1) — independent of the
// reference's arithmetic.
TEST(flash_mask_diagonal_only) {
    const int seq = 12, n_heads = 4, n_kv = 2, hd = 16;
    std::vector<float> q, k, v;
    build_qkv(q, k, v, n_heads, n_kv, hd, seq, seq);
    std::vector<float> m(static_cast<size_t>(seq * seq), NEG_INF);
    for (int i = 0; i < seq; ++i) m[static_cast<size_t>(i * seq + i)] = 0.0f;

    CpuBackend cpu;
    std::vector<float> out(static_cast<size_t>(seq * n_heads * hd), 0.0f);
    cpu.dispatch_flash_attention(q.data(), k.data(), v.data(), out.data(),
                                 1, n_heads, n_kv, seq, seq, hd,
                                 1.0f / std::sqrt(static_cast<float>(hd)), false,
                                 nullptr, 0, nullptr, m.data());
    float err = 0.0f;
    for (int i = 0; i < seq; ++i)
        for (int h = 0; h < n_heads; ++h)
            for (int d = 0; d < hd; ++d) {
                const float got = out[static_cast<size_t>(i * n_heads * hd + h * hd + d)];
                const float want =
                    v[static_cast<size_t>(i * n_kv * hd + ((h * n_kv) / n_heads) * hd + d)];
                err = std::max(err, std::fabs(got - want));
            }
    std::cout << "  diagonal-only vs v: max_err=" << err << std::endl;
    REQUIRE(err < 1e-6f);
}

TEST_MAIN();