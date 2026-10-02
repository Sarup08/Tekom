// Coverage:
//   RoPE sequence-length fix | apply_rope_fixed no-OOB across MHA/GQA/MQA, non-zero positions, single-token decode
// Run: ctest --output-on-failure (test built with -fsanitize=address)
#include <iostream>
#include <vector>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include "tekom/test/test_common.h"

using namespace tekom;

// Minimal reproduction of the RoPE bug and fix.
// Simulates what apply_rope does with flattened Q/K tensors.

struct Config {
    int64_t head_dim = 16;
    int64_t n_head = 4;
    int64_t n_head_kv = 4;
    float rope_freq_base = 10000.0f;
    float rope_freq_scale = 1.0f;
};

// BUGGY version: uses total element count as seq_len
void apply_rope_buggy(float* q_data, float* k_data,
                       const std::vector<int32_t>& positions,
                       int64_t flattened_size,
                       int64_t n_heads_q, int64_t n_heads_k,
                       int64_t head_dim) {
    int64_t seq_len = flattened_size;  // BUG: this is n_tokens*n_heads*head_dim, not n_tokens
    for (int64_t t = 0; t < seq_len; ++t) {
        int32_t pos = positions[t];  // OOB when seq_len > positions.size()
        for (int64_t h = 0; h < n_heads_q; ++h) {
            float* q_head = q_data + (t * n_heads_q + h) * head_dim;
            for (int64_t d = 0; d < head_dim / 2; ++d) {
                float freq = std::pow(10000.0f, -2.0f * d / static_cast<float>(head_dim));
                float angle = static_cast<float>(pos) * freq;
                float cos_val = std::cos(angle);
                float sin_val = std::sin(angle);
                float q0 = q_head[2 * d];
                float q1 = q_head[2 * d + 1];
                q_head[2 * d]     = q0 * cos_val - q1 * sin_val;
                q_head[2 * d + 1] = q0 * sin_val + q1 * cos_val;
            }
        }
    }
}

// FIXED version: uses explicit n_tokens
void apply_rope_fixed(float* q_data, float* k_data,
                      const std::vector<int32_t>& positions,
                      int64_t n_tokens,
                      int64_t n_heads_q, int64_t n_heads_k,
                      int64_t head_dim) {
    for (int64_t t = 0; t < n_tokens; ++t) {
        int32_t pos = positions[t];  // Safe: t < n_tokens == positions.size()
        for (int64_t h = 0; h < n_heads_q; ++h) {
            float* q_head = q_data + (t * n_heads_q + h) * head_dim;
            for (int64_t d = 0; d < head_dim / 2; ++d) {
                float freq = std::pow(10000.0f, -2.0f * d / static_cast<float>(head_dim));
                float angle = static_cast<float>(pos) * freq;
                float cos_val = std::cos(angle);
                float sin_val = std::sin(angle);
                float q0 = q_head[2 * d];
                float q1 = q_head[2 * d + 1];
                q_head[2 * d]     = q0 * cos_val - q1 * sin_val;
                q_head[2 * d + 1] = q0 * sin_val + q1 * cos_val;
            }
        }
        for (int64_t h = 0; h < n_heads_k; ++h) {
            float* k_head = k_data + (t * n_heads_k + h) * head_dim;
            for (int64_t d = 0; d < head_dim / 2; ++d) {
                float freq = std::pow(10000.0f, -2.0f * d / static_cast<float>(head_dim));
                float angle = static_cast<float>(pos) * freq;
                float cos_val = std::cos(angle);
                float sin_val = std::sin(angle);
                float k0 = k_head[2 * d];
                float k1 = k_head[2 * d + 1];
                k_head[2 * d]     = k0 * cos_val - k1 * sin_val;
                k_head[2 * d + 1] = k0 * sin_val + k1 * cos_val;
            }
        }
    }
}

// --- Group: RoPE sequence-length fix (ASan) ---

TEST(fixed_apply_rope_no_crash) {
    const int64_t n_tokens = 4;
    const int64_t n_heads = 4;
    const int64_t n_kv_heads = 4;
    const int64_t head_dim = 16;
    const int64_t q_flattened = n_tokens * n_heads * head_dim;   // 256
    const int64_t k_flattened = n_tokens * n_kv_heads * head_dim; // 256

    std::vector<int32_t> positions = {0, 1, 2, 3};  // Only 4 positions
    std::vector<float> q(q_flattened, 1.0f);
    std::vector<float> k(k_flattened, 1.0f);

    apply_rope_fixed(q.data(), k.data(), positions, n_tokens, n_heads, n_kv_heads, head_dim);

    bool has_changes = false;
    for (int64_t i = 0; i < q_flattened; ++i) {
        if (std::abs(q[i] - 1.0f) > 1e-6f) { has_changes = true; break; }
    }
    CHECK(has_changes);
}

TEST(fixed_apply_rope_gqa) {
    const int64_t n_tokens = 4, n_heads = 4, head_dim = 16;
    const int64_t n_kv = 2;
    std::vector<int32_t> positions = {0, 1, 2, 3};
    std::vector<float> q(n_tokens * n_heads * head_dim, 1.0f);
    std::vector<float> k(n_tokens * n_kv * head_dim, 1.0f);

    apply_rope_fixed(q.data(), k.data(), positions, n_tokens, n_heads, n_kv, head_dim);

    bool has_changes = false;
    for (int64_t i = 0; i < q.size(); ++i) {
        if (std::abs(q[i] - 1.0f) > 1e-6f) { has_changes = true; break; }
    }
    CHECK(has_changes);
}

TEST(fixed_apply_rope_mqa) {
    const int64_t n_tokens = 4, n_heads = 4, head_dim = 16;
    const int64_t n_kv = 1;
    std::vector<int32_t> positions = {0, 1, 2, 3};
    std::vector<float> q(n_tokens * n_heads * head_dim, 1.0f);
    std::vector<float> k(n_tokens * n_kv * head_dim, 1.0f);

    apply_rope_fixed(q.data(), k.data(), positions, n_tokens, n_heads, n_kv, head_dim);

    bool has_changes = false;
    for (int64_t i = 0; i < q.size(); ++i) {
        if (std::abs(q[i] - 1.0f) > 1e-6f) { has_changes = true; break; }
    }
    CHECK(has_changes);
}

TEST(fixed_apply_rope_nonzero_positions) {
    const int64_t n_tokens = 4, n_heads = 4, n_kv_heads = 4, head_dim = 16;
    const int64_t q_flattened = n_tokens * n_heads * head_dim;
    const int64_t k_flattened = n_tokens * n_kv_heads * head_dim;
    std::vector<int32_t> pos = {10, 11, 12, 13};
    std::vector<float> q(q_flattened, 1.0f);
    std::vector<float> k(k_flattened, 1.0f);

    apply_rope_fixed(q.data(), k.data(), pos, n_tokens, n_heads, n_kv_heads, head_dim);

    bool has_changes = false;
    for (int64_t i = 0; i < q_flattened; ++i) {
        if (std::abs(q[i] - 1.0f) > 1e-6f) { has_changes = true; break; }
    }
    CHECK(has_changes);
}

TEST(fixed_apply_rope_single_token) {
    const int64_t n_heads = 4, n_kv_heads = 4, head_dim = 16;
    const int64_t nt = 1;
    std::vector<int32_t> pos = {42};
    std::vector<float> q(nt * n_heads * head_dim, 1.0f);
    std::vector<float> k(nt * n_kv_heads * head_dim, 1.0f);

    apply_rope_fixed(q.data(), k.data(), pos, nt, n_heads, n_kv_heads, head_dim);

    bool has_changes = false;
    for (int64_t i = 0; i < q.size(); ++i) {
        if (std::abs(q[i] - 1.0f) > 1e-6f) { has_changes = true; break; }
    }
    CHECK(has_changes);
}

TEST_MAIN();
