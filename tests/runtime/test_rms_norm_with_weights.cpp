// Coverage:
//   cpu_backend dispatch_rms_norm_with_weights: learned-weight RMSNorm across batch sizes, dims, weight shapes
// Run: ctest --output-on-failure
#include "tekom/backend/cpu/cpu_backend.h"

#include <iostream>
#include <iomanip>
#include <vector>
#include <cmath>
#include <cstring>
#include <random>
#include <memory>
#include <algorithm>

#include "tekom/test/test_common.h"

using namespace tekom;

// CPU reference of learned-weight RMSNorm (independent implementation for cross-check).
static void cpu_reference_rms_norm_with_weights(
    const float* x, const float* weights, float* y,
    int64_t n_tokens, int64_t hidden_dim, float eps)
{
    for (int64_t t = 0; t < n_tokens; ++t) {
        const float* row = x + t * hidden_dim;
        float* out_row = y + t * hidden_dim;
        float sum_sq = 0.0f;
        for (int64_t i = 0; i < hidden_dim; ++i)
            sum_sq += row[i] * row[i];
        float rms = 1.0f / std::sqrt(sum_sq / hidden_dim + eps);
        for (int64_t i = 0; i < hidden_dim; ++i)
            out_row[i] = row[i] * rms * weights[i];
    }
}

static void print_stats(const char* name, const float* ref, const float* out, int64_t n) {
    float max_err = 0.0f, mean_err = 0.0f;
    for (int64_t i = 0; i < n; ++i) {
        float err = std::abs(ref[i] - out[i]);
        max_err = std::max(max_err, err);
        mean_err += err;
    }
    mean_err /= n;
    std::cout << std::fixed << std::setprecision(6);
    std::cout << "  " << name << ": max_err=" << max_err << ", mean_err=" << mean_err << std::endl;
}

TEST(rms_norm_with_weights_basic) {
    const int64_t n_tokens = 1, hidden_dim = 64;
    const float eps = 1e-6f;
    std::vector<float> x(n_tokens * hidden_dim), weights(hidden_dim), ref(n_tokens * hidden_dim), out(n_tokens * hidden_dim);
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (int64_t i = 0; i < n_tokens * hidden_dim; ++i) x[i] = dist(gen);
    for (int64_t i = 0; i < hidden_dim; ++i) weights[i] = 0.5f + 0.5f * dist(gen);
    cpu_reference_rms_norm_with_weights(x.data(), weights.data(), ref.data(), n_tokens, hidden_dim, eps);
    CpuBackend backend;
    backend.dispatch_rms_norm_with_weights(x.data(), weights.data(), out.data(), n_tokens, hidden_dim, eps);
    float max_err = 0.0f;
    for (int64_t i = 0; i < n_tokens * hidden_dim; ++i)
        max_err = std::max(max_err, std::abs(ref[i] - out[i]));
    EXPECT_NEAR(max_err, 0.0f, 1e-5f);
    print_stats("Test A", ref.data(), out.data(), n_tokens * hidden_dim);
}

TEST(rms_norm_with_weights_batch) {
    const int64_t n_tokens = 4, hidden_dim = 64;
    const float eps = 1e-6f;
    std::vector<float> x(n_tokens * hidden_dim), weights(hidden_dim), ref(n_tokens * hidden_dim), out(n_tokens * hidden_dim);
    std::mt19937 gen(123);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (int64_t i = 0; i < n_tokens * hidden_dim; ++i) x[i] = dist(gen);
    for (int64_t i = 0; i < hidden_dim; ++i) weights[i] = 0.5f + 0.5f * dist(gen);
    cpu_reference_rms_norm_with_weights(x.data(), weights.data(), ref.data(), n_tokens, hidden_dim, eps);
    CpuBackend backend;
    backend.dispatch_rms_norm_with_weights(x.data(), weights.data(), out.data(), n_tokens, hidden_dim, eps);
    float max_err = 0.0f;
    for (int64_t i = 0; i < n_tokens * hidden_dim; ++i)
        max_err = std::max(max_err, std::abs(ref[i] - out[i]));
    EXPECT_NEAR(max_err, 0.0f, 1e-5f);
    print_stats("Test B", ref.data(), out.data(), n_tokens * hidden_dim);
}

TEST(rms_norm_with_weights_large_dim) {
    const int64_t n_tokens = 7, hidden_dim = 128;
    const float eps = 1e-6f;
    std::vector<float> x(n_tokens * hidden_dim), weights(hidden_dim), ref(n_tokens * hidden_dim), out(n_tokens * hidden_dim);
    std::mt19937 gen(456);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (int64_t i = 0; i < n_tokens * hidden_dim; ++i) x[i] = dist(gen);
    for (int64_t i = 0; i < hidden_dim; ++i) weights[i] = 0.5f + 0.5f * dist(gen);
    cpu_reference_rms_norm_with_weights(x.data(), weights.data(), ref.data(), n_tokens, hidden_dim, eps);
    CpuBackend backend;
    backend.dispatch_rms_norm_with_weights(x.data(), weights.data(), out.data(), n_tokens, hidden_dim, eps);
    float max_err = 0.0f;
    for (int64_t i = 0; i < n_tokens * hidden_dim; ++i)
        max_err = std::max(max_err, std::abs(ref[i] - out[i]));
    EXPECT_NEAR(max_err, 0.0f, 1e-5f);
    print_stats("Test C", ref.data(), out.data(), n_tokens * hidden_dim);
}

TEST(rms_norm_with_weights_prime_dim) {
    const int64_t n_tokens = 3, hidden_dim = 127;  // Prime number
    const float eps = 1e-6f;
    std::vector<float> x(n_tokens * hidden_dim), weights(hidden_dim), ref(n_tokens * hidden_dim), out(n_tokens * hidden_dim);
    std::mt19937 gen(789);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (int64_t i = 0; i < n_tokens * hidden_dim; ++i) x[i] = dist(gen);
    for (int64_t i = 0; i < hidden_dim; ++i) weights[i] = 0.5f + 0.5f * dist(gen);
    cpu_reference_rms_norm_with_weights(x.data(), weights.data(), ref.data(), n_tokens, hidden_dim, eps);
    CpuBackend backend;
    backend.dispatch_rms_norm_with_weights(x.data(), weights.data(), out.data(), n_tokens, hidden_dim, eps);
    float max_err = 0.0f;
    for (int64_t i = 0; i < n_tokens * hidden_dim; ++i)
        max_err = std::max(max_err, std::abs(ref[i] - out[i]));
    EXPECT_NEAR(max_err, 0.0f, 1e-5f);
    print_stats("Test D", ref.data(), out.data(), n_tokens * hidden_dim);
}

TEST(rms_norm_with_weights_nonuniform) {
    const int64_t n_tokens = 2, hidden_dim = 64;
    const float eps = 1e-6f;
    std::vector<float> x(n_tokens * hidden_dim), weights(hidden_dim), ref(n_tokens * hidden_dim), out(n_tokens * hidden_dim);
    std::mt19937 gen(999);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    for (int64_t i = 0; i < hidden_dim; ++i)
        weights[i] = (i % 10 == 0) ? 2.0f : 0.1f;  // Non-uniform weights: some large, some small
    for (int64_t i = 0; i < n_tokens * hidden_dim; ++i) x[i] = dist(gen);
    cpu_reference_rms_norm_with_weights(x.data(), weights.data(), ref.data(), n_tokens, hidden_dim, eps);
    CpuBackend backend;
    backend.dispatch_rms_norm_with_weights(x.data(), weights.data(), out.data(), n_tokens, hidden_dim, eps);
    float max_err = 0.0f;
    for (int64_t i = 0; i < n_tokens * hidden_dim; ++i)
        max_err = std::max(max_err, std::abs(ref[i] - out[i]));
    EXPECT_NEAR(max_err, 0.0f, 1e-5f);
    print_stats("Test E", ref.data(), out.data(), n_tokens * hidden_dim);
}

TEST(rms_norm_with_weights_zero_input) {
    const int64_t n_tokens = 1, hidden_dim = 64;
    const float eps = 1e-6f;
    std::vector<float> x(n_tokens * hidden_dim, 0.0f), weights(hidden_dim, 1.0f), ref(n_tokens * hidden_dim, 0.0f), out(n_tokens * hidden_dim);
    cpu_reference_rms_norm_with_weights(x.data(), weights.data(), ref.data(), n_tokens, hidden_dim, eps);
    CpuBackend backend;
    backend.dispatch_rms_norm_with_weights(x.data(), weights.data(), out.data(), n_tokens, hidden_dim, eps);
    float max_err = 0.0f;
    for (int64_t i = 0; i < n_tokens * hidden_dim; ++i)
        max_err = std::max(max_err, std::abs(ref[i] - out[i]));
    EXPECT_NEAR(max_err, 0.0f, 1e-6f);
    print_stats("Test F", ref.data(), out.data(), n_tokens * hidden_dim);
}

TEST(rms_norm_with_weights_uniform_weights) {
    const int64_t n_tokens = 1, hidden_dim = 64;
    const float eps = 1e-6f;
    std::vector<float> x(n_tokens * hidden_dim), weights(hidden_dim, 1.0f), ref(n_tokens * hidden_dim), out(n_tokens * hidden_dim);
    std::mt19937 gen(111);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (int64_t i = 0; i < n_tokens * hidden_dim; ++i) x[i] = dist(gen);
    cpu_reference_rms_norm_with_weights(x.data(), weights.data(), ref.data(), n_tokens, hidden_dim, eps);
    CpuBackend backend;
    backend.dispatch_rms_norm_with_weights(x.data(), weights.data(), out.data(), n_tokens, hidden_dim, eps);
    float max_err = 0.0f;
    for (int64_t i = 0; i < n_tokens * hidden_dim; ++i)
        max_err = std::max(max_err, std::abs(ref[i] - out[i]));
    EXPECT_NEAR(max_err, 0.0f, 1e-5f);
    print_stats("Test G", ref.data(), out.data(), n_tokens * hidden_dim);
}

TEST_MAIN()
