#include "tekom/core/turbo_quant.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "tekom/core/quant_block.h"  // float_to_f16 / f16_to_float

namespace tekom {

namespace {

constexpr int kBits = 3;             // codebook width
constexpr int kCentroids = 1 << kBits;  // 8 Lloyd-Max levels

// d must be a power of two (the Walsh-Hadamard butterfly only closes for it).
void check_pow2(int d) {
    if (d <= 0 || (d & (d - 1)) != 0)
        throw std::runtime_error("turbo_quant: row length d must be a power of two, got " +
                                 std::to_string(d));
}

// Unnormalized Fast Walsh-Hadamard Transform, in-place. Computes H*x for the
// (symmetric) Hadamard matrix H; H*H == d*I, so the inverse is fwht(x)/d.
void fwht(float* x, int n) {
    for (int h = 1; h < n; h <<= 1) {
        for (int i = 0; i < n; i += (h << 1)) {
            for (int j = i; j < i + h; ++j) {
                const float u = x[j];
                const float v = x[j + h];
                x[j] = u + v;
                x[j + h] = u - v;
            }
        }
    }
}

// Standard-normal pdf/cdf.
float gauss_pdf(float x) { return 0.3989422804014327f * std::exp(-0.5f * x * x); }
float gauss_cdf(float x) { return 0.5f * (1.0f + std::erf(x * 0.70710678118654752f)); }

// Lloyd-Max (Lloyd's algorithm) quantizer for N(0,1) at the fixed codebook
// width (kCentroids). Minimizes E[(X - Q(X))^2] by iterating: each cell's
// centroid is the conditional mean E[X | a < X < b] = (pdf(a) - pdf(b)) /
// (cdf(b) - cdf(a)) (since d/dx pdf(x) = -x pdf(x)). Deterministic from a
// symmetric init — no data, no calibration. Verified the global optimum: Lloyd
// from 45 different inits (5 symmetric scales + 40 random) all converge here.
std::vector<float> lloyd_max_gauss() {
    float c[kCentroids];
    for (int i = 0; i < kCentroids; ++i)
        c[i] = -2.0f + 4.0f * (static_cast<float>(i) + 0.5f) / static_cast<float>(kCentroids);
    for (int it = 0; it < 1000; ++it) {
        float maxd = 0.0f;
        for (int j = 0; j < kCentroids; ++j) {
            const bool loInf = (j == 0);
            const bool hiInf = (j == kCentroids - 1);
            const float a = loInf ? 0.0f : 0.5f * (c[j - 1] + c[j]);
            const float b = hiInf ? 0.0f : 0.5f * (c[j] + c[j + 1]);
            const float pa = loInf ? 0.0f : gauss_pdf(a);
            const float pb = hiInf ? 0.0f : gauss_pdf(b);
            const float Fa = loInf ? 0.0f : gauss_cdf(a);
            const float Fb = hiInf ? 1.0f : gauss_cdf(b);
            const float P = Fb - Fa;
            const float nc = (P > 1e-12f) ? (pa - pb) / P : 0.0f;
            maxd = std::max(maxd, std::fabs(nc - c[j]));
            c[j] = nc;
        }
        if (maxd < 1e-7f) break;
    }
    return std::vector<float>(c, c + kCentroids);
}

}  // namespace

int turbo_bits() { return kBits; }
int turbo_num_centroids() { return kCentroids; }

int turbo_row_bytes(int d) {
    check_pow2(d);
    return 2 + (kBits * d + 7) / 8;  // f16 scale + packed b-bit indices
}

const float* turbo_codebook() {
    static const std::vector<float> cb = lloyd_max_gauss();
    return cb.data();
}

void turbo_encode(const float* x, int d, uint8_t* row) {
    check_pow2(d);
    const size_t n = static_cast<size_t>(d);
    float ss = 0.0f;
    for (size_t i = 0; i < n; ++i) ss += x[i] * x[i];
    const float s = std::sqrt(ss);
    uint16_t s16 = float_to_f16(s);
    std::memcpy(row, &s16, 2);

    uint8_t* out = row + 2;
    if (s == 0.0f) {  // all-zero row: s=0 already written, zero the indices
        std::memset(out, 0, static_cast<size_t>(turbo_row_bytes(d) - 2));
        return;
    }

    const float* cb = turbo_codebook();
    const float inv = 1.0f / s;
    std::vector<float> y(n);  // ponytail: per-row heap buf; pass a scratch out-param if profiling shows the alloc
    for (size_t i = 0; i < n; ++i) y[i] = x[i] * inv;
    fwht(y.data(), d);

    uint32_t acc = 0;
    int nbits = 0;
    for (size_t i = 0; i < n; ++i) {
        // nearest centroid (codebook is sorted, but 8-way linear min is cheap)
        int best = 0;
        float bd = INFINITY;
        for (int c = 0; c < kCentroids; ++c) {
            const float dd = std::fabs(y[i] - cb[c]);
            if (dd < bd) { bd = dd; best = c; }
        }
        acc |= static_cast<uint32_t>(best) << nbits;
        nbits += kBits;
        while (nbits >= 8) { *out++ = static_cast<uint8_t>(acc & 0xFFu); acc >>= 8; nbits -= 8; }
    }
    if (nbits > 0) *out++ = static_cast<uint8_t>(acc & 0xFFu);
}

void turbo_decode(const uint8_t* row, int d, float* x) {
    check_pow2(d);
    const size_t n = static_cast<size_t>(d);
    uint16_t s16;
    std::memcpy(&s16, row, 2);
    const float s = f16_to_float(s16);
    if (s == 0.0f) {
        std::memset(x, 0, static_cast<size_t>(d) * sizeof(float));
        return;
    }

    const float* cb = turbo_codebook();
    const uint8_t* in = row + 2;
    std::vector<float> y(n);
    uint32_t acc = 0;
    int nbits = 0;
    size_t bi = 0;
    const uint32_t mask = (1u << kBits) - 1u;
    for (size_t i = 0; i < n; ++i) {
        while (nbits < kBits) { acc |= static_cast<uint32_t>(in[bi++]) << nbits; nbits += 8; }
        const int c = acc & mask;
        acc >>= kBits;
        nbits -= kBits;
        y[i] = cb[c];
    }
    fwht(y.data(), d);
    const float scale = s / static_cast<float>(d);
    for (size_t i = 0; i < n; ++i) x[i] = y[i] * scale;
}

}  // namespace tekom
