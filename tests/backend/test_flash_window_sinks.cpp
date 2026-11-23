// Coverage:
//   flash_attention_v2 sliding-window + attention-sink support (gpt-oss).
//   window: each query attends only to the last `window` key positions.
//   sinks: a per-head virtual always-attended token (score = the head's sink
//          logit, no V contribution) — it seeds the softmax max and adds
//          exp(sink - max) to the denominator.
//   window=0 / sinks=null is byte-identical to the plain causal path.
//   Each config runs CPU and Metal against a hand-written reference that uses
//   the SAME op order (max -> sum -> weighted V) so the only difference is
//   GPU rounding.
//
// Run: ctest --output-on-failure -R flash_window_sinks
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
static float sink_val(int h) {
    // Span a range so the sink dilution is visible (negative-ish logits).
    return -6.0f + 0.5f * static_cast<float>(h);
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

// Reference causal attention with an optional sliding window and an optional
// per-head sink. `seq_q == seq_k`: query i is at position i (the kernel's
// null-positions path), attending to keys j in [i-window+1, i]. Mirrors the
// kernel's max -> sum -> weighted-V order, with the sink seeding max and sum.
static std::vector<float> reference_flash(
    const std::vector<float>& q, const std::vector<float>& k, const std::vector<float>& v,
    int n_heads, int n_kv, int hd, int seq, int64_t window, const float* sinks, float scale) {
    std::vector<float> out(static_cast<size_t>(seq * n_heads * hd), 0.0f);
    for (int i = 0; i < seq; ++i) {
        const int q_pos = i;
        for (int h = 0; h < n_heads; ++h) {
            const int kv = (h * n_kv) / n_heads;
            const float* qr = &q[static_cast<size_t>(i * n_heads * hd + h * hd)];
            float m = sinks ? sinks[h] : -1e30f;
            for (int j = 0; j < seq; ++j) {
                if (j > q_pos) continue;
                if (window > 0 && j < q_pos - window + 1) continue;
                const float* kr = &k[static_cast<size_t>(j * n_kv * hd + kv * hd)];
                float s = 0.0f;
                for (int d = 0; d < hd; ++d) s += qr[d] * kr[d];
                s *= scale;
                if (s > m) m = s;
            }
            float sum = sinks ? std::exp(sinks[h] - m) : 0.0f;
            for (int j = 0; j < seq; ++j) {
                if (j > q_pos) continue;
                if (window > 0 && j < q_pos - window + 1) continue;
                const float* kr = &k[static_cast<size_t>(j * n_kv * hd + kv * hd)];
                float s = 0.0f;
                for (int d = 0; d < hd; ++d) s += qr[d] * kr[d];
                s *= scale;
                sum += std::exp(s - m);
            }
            float* orow = &out[static_cast<size_t>(i * n_heads * hd + h * hd)];
            for (int j = 0; j < seq; ++j) {
                if (j > q_pos) continue;
                if (window > 0 && j < q_pos - window + 1) continue;
                const float* kr = &k[static_cast<size_t>(j * n_kv * hd + kv * hd)];
                const float* vr = &v[static_cast<size_t>(j * n_kv * hd + kv * hd)];
                float s = 0.0f;
                for (int d = 0; d < hd; ++d) s += qr[d] * kr[d];
                s *= scale;
                const float w = std::exp(s - m) / sum;
                for (int d = 0; d < hd; ++d) orow[d] += w * vr[d];
            }
        }
    }
    return out;
}

// Run one config on CPU (and Metal when available) and check both against the
// reference; also requires CPU<->Metal parity.
static void check_config(const char* name, int n_heads, int n_kv, int hd, int seq,
                         int64_t window, bool use_sinks) {
    std::vector<float> q, k, v;
    build_qkv(q, k, v, n_heads, n_kv, hd, seq, seq);
    std::vector<float> sinks(static_cast<size_t>(n_heads), 0.0f);
    if (use_sinks)
        for (int h = 0; h < n_heads; ++h) sinks[static_cast<size_t>(h)] = sink_val(h);
    const float* sinks_ptr = use_sinks ? sinks.data() : nullptr;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));

    std::vector<float> ref =
        reference_flash(q, k, v, n_heads, n_kv, hd, seq, window, sinks_ptr, scale);

    CpuBackend cpu;
    std::vector<float> out(static_cast<size_t>(seq * n_heads * hd), 0.0f);
    cpu.dispatch_flash_attention(q.data(), k.data(), v.data(), out.data(),
                                 1, n_heads, n_kv, seq, seq, hd, scale, true,
                                 nullptr, window, sinks_ptr);
    float err = 0.0f;
    for (size_t i = 0; i < out.size(); ++i)
        err = std::max(err, std::fabs(out[i] - ref[i]));
    std::cout << "  " << name << " CPU: max_err=" << err << std::endl;
    REQUIRE(err < 1e-5f);

#ifdef HAVE_METAL
    if (MetalBackend::is_available()) {
        MetalBackend metal;
        std::vector<float> gout(static_cast<size_t>(seq * n_heads * hd), 0.0f);
        metal.dispatch_flash_attention(q.data(), k.data(), v.data(), gout.data(),
                                       1, n_heads, n_kv, seq, seq, hd, scale, true,
                                       nullptr, window, sinks_ptr);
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

// window=0 / no sinks: the plain causal path (regression guard for every other
// arch — these exact params are what non-gpt-oss layers pass).
TEST(flash_default_unchanged) {
    check_config("GQA 8:2 causal", 8, 2, 32, 16, 0, false);
    check_config("MHA 4:4 causal", 4, 4, 64, 12, 0, false);
}

// Sliding window: each query attends only to the last `window` keys.
TEST(flash_sliding_window) {
    check_config("GQA 8:2 window=8", 8, 2, 32, 16, 8, false);
    check_config("GQA 8:2 window=1 (self only)", 8, 2, 32, 16, 1, false);
    // window larger than the context is a no-op (== full causal).
    check_config("GQA 8:2 window>ctx", 8, 2, 32, 16, 64, false);
}

// Attention sinks: per-head virtual token dilutes the softmax.
TEST(flash_attention_sinks) {
    check_config("GQA 8:2 sinks", 8, 2, 32, 16, 0, true);
    check_config("MHA 4:4 sinks", 4, 4, 64, 12, 0, true);
}

// Window + sinks together (the gpt-oss even-layer shape): the sink is always
// attended even though it is a virtual (non-position) token.
TEST(flash_window_and_sinks) {
    check_config("GQA 8:2 window=8 + sinks", 8, 2, 32, 16, 8, true);
    check_config("GQA 8:2 window=1 + sinks", 8, 2, 32, 16, 1, true);
}

TEST_MAIN();
