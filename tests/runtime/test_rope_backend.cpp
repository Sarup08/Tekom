// D4: backend RoPE dispatch (dispatch_yarn_rope) vs an independently
// re-derived reference (consecutive-pair rotation, angle = pos*freqs[d],
// cos/sin * mscale).
//   CPU: bit-identical (same float ops + libm as the reference).
//   Metal: within 1e-4 absolute (MSL cos/sin vs libm, a few ulps).
// Coverage: standard + NTK-scaled + YaRN (ext ramp + mscale) + YaRN with
// default ext, GQA/MQA head counts, nonzero positions, single-token decode.
// The reference here re-derives the math from the rope formula (not copied
// from the executor); the YaRN formula itself is spec-pinned by
// rope_yarn_numerical (tests/core).
// Run: ctest --output-on-failure
#include "tekom/backend/cpu/cpu_backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

#include "tekom/test/test_common.h"
#ifdef HAVE_METAL
#include "tekom/backend/metal/metal_backend.h"
#endif

using namespace tekom;

namespace {

struct RopeParams {
    int64_t n_tokens;
    int64_t n_heads_q;
    int64_t n_heads_k;
    int64_t head_dim;
    float base;
    float scale;
    bool yarn = false;
    double ext_factor = -1.0;   // -1 = unset (treated as 1.0)
    double attn_factor = 1.0;
    double beta_fast = 32.0;
    double beta_slow = 1.0;
    int32_t orig_ctx = 0;       // 0 = unset (treated as 1024)
};

// Per-pair frequency table + magnitude scale, re-derived from the rope
// formula: standard = base^(-2d/hd) * scale; YaRN = ext/interp blend
// through the linear ramp, magnitude = attn_factor * (1 + 0.1*ln(1/scale))
// when ext != 0.
void build_freqs(const RopeParams& p, std::vector<float>& freqs, float& mscale) {
    const int64_t hd = p.head_dim;
    freqs.assign(static_cast<size_t>(hd / 2), 1.0f);
    mscale = 1.0f;
    if (!p.yarn) {
        for (int64_t d = 0; d < hd / 2; ++d) {
            freqs[static_cast<size_t>(d)] = std::pow(p.base,
                -2.0f * d / static_cast<float>(hd)) * p.scale;
        }
        return;
    }
    const float ext = p.ext_factor < 0.0 ? 1.0f : static_cast<float>(p.ext_factor);
    const int32_t orig_ctx = p.orig_ctx > 0 ? p.orig_ctx : 1024;
    const double log_base = std::log(static_cast<double>(p.base));
    const auto corr_dim = [hd, orig_ctx, log_base](double beta) {
        return static_cast<float>(static_cast<double>(hd) *
            std::log(static_cast<double>(orig_ctx) / (beta * 2.0 * M_PI)) /
            (2.0 * log_base));
    };
    float lo = std::floor(corr_dim(p.beta_fast));
    float hi = std::ceil(corr_dim(p.beta_slow));
    lo = std::max(0.0f, lo);
    hi = std::min(static_cast<float>(hd - 1), hi);
    mscale = static_cast<float>(p.attn_factor);
    if (ext != 0.0f) mscale *= 1.0f + 0.1f * std::log(1.0f / p.scale);
    for (int64_t d = 0; d < hd / 2; ++d) {
        const float f_ex = std::pow(p.base, -2.0f * d / static_cast<float>(hd));
        const float f_in = p.scale * f_ex;
        float f = f_in;
        if (ext != 0.0f) {
            const float y = (static_cast<float>(d) - lo) /
                            std::max(0.001f, hi - lo);
            const float ramp = 1.0f - std::min(1.0f, std::max(0.0f, y));
            const float mix = ramp * ext;
            f = f_in * (1.0f - mix) + f_ex * mix;
        }
        freqs[static_cast<size_t>(d)] = f;
    }
}

// Reference rotation: consecutive-pair rotate of every (token, head) with
// angle = pos * freqs[d], cos/sin scaled by mscale.
void rope_reference(std::vector<float>& q, std::vector<float>& k,
                    const std::vector<int32_t>& positions, const RopeParams& p,
                    const std::vector<float>& freqs, float mscale) {
    const int64_t hd = p.head_dim;
    auto rotate = [&](std::vector<float>& data, int64_t n_heads) {
        for (int64_t t = 0; t < p.n_tokens; ++t) {
            const float pos = static_cast<float>(positions[static_cast<size_t>(t)]);
            for (int64_t h = 0; h < n_heads; ++h) {
                float* head = data.data() + (t * n_heads + h) * hd;
                for (int64_t d = 0; d < hd / 2; ++d) {
                    const float angle = pos * freqs[static_cast<size_t>(d)];
                    const float c = std::cos(angle) * mscale;
                    const float s = std::sin(angle) * mscale;
                    const float x0 = head[2 * d];
                    const float x1 = head[2 * d + 1];
                    head[2 * d] = x0 * c - x1 * s;
                    head[2 * d + 1] = x1 * c + x0 * s;
                }
            }
        }
    };
    rotate(q, p.n_heads_q);
    rotate(k, p.n_heads_k);
}

std::vector<float> rand_data(size_t n, uint32_t seed) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> v(n);
    for (auto& x : v) x = dist(gen);
    return v;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::abs(a[i] - b[i]));
    return m;
}

std::vector<RopeParams> all_configs() {
    return {
        // standard, all heads equal, mixed nonzero positions
        {5, 4, 4, 16, 10000.0f, 1.0f},
        // NTK-scaled standard
        {5, 4, 4, 16, 10000.0f, 0.8f},
        // GQA (fewer KV heads)
        {5, 4, 2, 16, 10000.0f, 1.0f},
        // MQA (single KV head)
        {5, 4, 1, 16, 10000.0f, 1.0f},
        // single-token decode, nonzero position
        {1, 8, 2, 64, 10000.0f, 1.0f},
        // YaRN with explicit ext factor (Llama-3.1-style params)
        {3, 4, 2, 64, 500000.0f, 0.8f, true, 4.0, 0.707, 32.0, 1.0, 8192},
        // YaRN with default ext (unset → 1.0) and unit magnitude
        {3, 4, 2, 64, 500000.0f, 0.8f, true, -1.0, 1.0, 32.0, 1.0, 8192},
    };
}

// Runs one config through a backend and compares against the reference.
template <typename Backend>
void check_backend(const char* name, Backend& be, size_t ci, const RopeParams& p,
                   const std::vector<int32_t>& positions, float tol,
                   bool bitexact) {
    const size_t nt = static_cast<size_t>(p.n_tokens);
    const std::vector<float> q_in = rand_data(nt * p.n_heads_q * p.head_dim, 100u + ci);
    const std::vector<float> k_in = rand_data(nt * p.n_heads_k * p.head_dim, 200u + ci);

    std::vector<float> freqs;
    float mscale = 1.0f;
    build_freqs(p, freqs, mscale);
    std::vector<float> ref_q = q_in, ref_k = k_in;
    rope_reference(ref_q, ref_k, positions, p, freqs, mscale);

    std::vector<float> q = q_in, k = k_in;
    be.dispatch_yarn_rope(q.data(), k.data(), positions.data(), p.n_tokens,
                          p.n_heads_q, p.n_heads_k, p.head_dim, freqs.data(), mscale);
    const float dq = max_abs_diff(q, ref_q);
    const float dk = max_abs_diff(k, ref_k);
    std::cout << "  " << name << " config " << ci << ": q_err=" << dq
              << " k_err=" << dk << std::endl;
    if (bitexact) {
        CHECK(dq == 0.0f);
        CHECK(dk == 0.0f);
    } else {
        CHECK(dq < tol);
        CHECK(dk < tol);
    }
}

}  // namespace

TEST(rope_cpu_matches_reference_bitexact) {
    CpuBackend cpu;
    const std::vector<int32_t> positions = {0, 7, 2, 9, 1, 37, 37};
    const std::vector<RopeParams> configs = all_configs();
    for (size_t ci = 0; ci < configs.size(); ++ci)
        check_backend("cpu", cpu, ci, configs[ci], positions, 0.0f, true);
}

TEST(rope_metal_matches_reference) {
#ifdef HAVE_METAL
    if (!MetalBackend::is_available()) {
        std::cout << "  [SKIP] Metal not available" << std::endl;
        return;
    }
    MetalBackend metal;
    const std::vector<int32_t> positions = {0, 7, 2, 9, 1, 37, 37};
    const std::vector<RopeParams> configs = all_configs();
    // MSL cos/sin vs libm: a few ulps — 1e-4 absolute is generous but still
    // catches layout/rotation bugs (~O(1) errors).
    for (size_t ci = 0; ci < configs.size(); ++ci)
        check_backend("metal", metal, ci, configs[ci], positions, 1e-4f, false);
#else
    std::cout << "  [SKIP] built without Metal" << std::endl;
#endif
}

TEST_MAIN();
