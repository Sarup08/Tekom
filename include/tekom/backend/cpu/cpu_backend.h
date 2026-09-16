#pragma once
#include <string>
#include <iostream>
#include "tekom/backend/backend.h"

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
        caps.gemv_q4_0 = true;
        caps.gemv_q8_0 = true;
        caps.gemv_fp8_e5m2 = true;
        caps.flash_attention = true;   // naive O(N^2) CPU fallback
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
        Backend::dispatch_matmul(A, B, C, M, K, N);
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
    void dispatch_yarn_rope(float* q, float* k, const int32_t* positions,
                            int64_t seq_len, int64_t head_dim,
                            float base, float scale,
                            float low_freq_factor, float high_freq_factor) override {
        // CPU RoPE fallback: rotate consecutive dimension pairs (q[2d],q[2d+1])
        // and (k[2d],k[2d+1]) per token/head, matching the Metal shader.
        for (int64_t i = 0; i < seq_len * head_dim; i += 2) {
            int64_t pos_idx = i / head_dim;
            int64_t dim_idx = i % head_dim;
            int32_t pos = positions[pos_idx];
            float dim_float = static_cast<float>(dim_idx);
            float freq = std::pow(base, -2.0f * dim_float / head_dim);
            if (freq < low_freq_factor) freq *= scale;
            else if (freq > high_freq_factor) freq /= scale;
            float angle = static_cast<float>(pos) * freq;
            float cos_val = std::cos(angle);
            float sin_val = std::sin(angle);
            float q0 = q[i];
            float q1 = q[i + 1];
            float k0 = k[i];
            float k1 = k[i + 1];
            q[i]     = q0 * cos_val - q1 * sin_val;
            q[i + 1] = q0 * sin_val + q1 * cos_val;
            k[i]     = k0 * cos_val - k1 * sin_val;
            k[i + 1] = k0 * sin_val + k1 * cos_val;
        }
    }

    // ── Phase 2: Quantized GEMV Kernels (CPU fallbacks) ───────────────
    void dispatch_gemv_q4_0(const uint8_t* A, const float* scales,
                            const float* x, float* y,
                            int64_t n_rows, int64_t n_cols) override {
        // Phase 6.16 bug fix: ggml Q4_0 packs qs[j] low nibble -> element j,
        // high nibble -> element j + n_cols/2 (split layout, requires
        // n_cols % 32 == 0). The old code paired nibbles sequentially
        // (x[i*2], x[i*2+1]), which is wrong for real Q4_0 data.
        for (int64_t r = 0; r < n_rows; ++r) {
            const uint8_t* row = A + r * (n_cols / 2);
            float sum = 0.0f;
            for (int64_t i = 0; i < n_cols / 2; ++i) {
                uint8_t nibbles = row[i];
                int a0 = static_cast<int>(nibbles & 0x0F) - 8;
                int a1 = static_cast<int>((nibbles >> 4) & 0x0F) - 8;
                sum += static_cast<float>(a0) * x[i];
                sum += static_cast<float>(a1) * x[i + n_cols / 2];
            }
            y[r] = sum * scales[r];
        }
    }
    void dispatch_gemv_q8_0(const int8_t* A, const float* scales,
                            const float* x, float* y,
                            int64_t n_rows, int64_t n_cols) override {
        for (int64_t r = 0; r < n_rows; ++r) {
            const int8_t* row = A + r * n_cols;
            float sum = 0.0f;
            for (int64_t i = 0; i < n_cols; ++i) {
                sum += static_cast<float>(row[i]) * x[i];
            }
            y[r] = sum * scales[r];
        }
    }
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

    // ── Phase 3: FlashAttention (CPU fallback — naive) ─────────────────
    void dispatch_flash_attention(
        const float* q, const float* k, const float* v, float* out,
        int64_t batch_size, int64_t n_heads, int64_t n_kv_heads,
        int64_t seq_q, int64_t seq_k, int64_t head_dim,
        float scale, bool is_causal,
        const int32_t* positions = nullptr) override
    {
        // Naive O(N^2) attention as CPU fallback
        for (int64_t b = 0; b < batch_size; ++b) {
            for (int64_t h = 0; h < n_heads; ++h) {
                const float* q_ptr = q + (b * n_heads + h) * seq_q * head_dim;
                const float* k_ptr = k + (b * n_kv_heads + (h * n_kv_heads / n_heads)) * seq_k * head_dim;
                const float* v_ptr = v + (b * n_kv_heads + (h * n_kv_heads / n_heads)) * seq_k * head_dim;
                float* out_ptr = out + (b * n_heads + h) * seq_q * head_dim;

                for (int64_t i = 0; i < seq_q; ++i) {
                    float max_val = -1e30f;
                    for (int64_t j = 0; j < seq_k; ++j) {
                        float score = 0.0f;
                        for (int64_t d = 0; d < head_dim; ++d) {
                            score += q_ptr[i * head_dim + d] * k_ptr[j * head_dim + d];
                        }
                        score *= scale;
                        // Use logical positions for causal masking if provided
                        int32_t q_pos = positions ? positions[i] : i;
                        int32_t k_pos = positions ? positions[j] : j;
                        if (is_causal && k_pos > q_pos) continue;
                        max_val = std::max(max_val, score);
                    }
                    float sum = 0.0f;
                    for (int64_t j = 0; j < seq_k; ++j) {
                        float score = 0.0f;
                        for (int64_t d = 0; d < head_dim; ++d) {
                            score += q_ptr[i * head_dim + d] * k_ptr[j * head_dim + d];
                        }
                        score *= scale;
                        int32_t q_pos = positions ? positions[i] : i;
                        int32_t k_pos = positions ? positions[j] : j;
                        if (is_causal && k_pos > q_pos) continue;
                        float exp_score = std::exp(score - max_val);
                        sum += exp_score;
                    }
                    for (int64_t j = 0; j < seq_k; ++j) {
                        float score = 0.0f;
                        for (int64_t d = 0; d < head_dim; ++d) {
                            score += q_ptr[i * head_dim + d] * k_ptr[j * head_dim + d];
                        }
                        score *= scale;
                        int32_t q_pos = positions ? positions[i] : i;
                        int32_t k_pos = positions ? positions[j] : j;
                        if (is_causal && k_pos > q_pos) continue;
                        float exp_score = std::exp(score - max_val) / sum;
                        for (int64_t d = 0; d < head_dim; ++d) {
                            out_ptr[i * head_dim + d] += exp_score * v_ptr[j * head_dim + d];
                        }
                    }
                }
            }
        }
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
};

} // namespace tekom
