// Split from transformer_executor.cpp (QSA task #8, .plan.md 2026-12-05) —
// shared helpers (norms, gelu, scratch, weight/bias access) concern of the executor. Mechanical move, no behavior change;
// every function here is a member declared in transformer_executor.h.
#include "tekom/runtime/transformer_executor.h"
#include "tekom/core/ops.h"
#include "tekom/core/log.h"
#include <iostream>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <cstring>

namespace tekom {

bool TransformerExecutor::is_shortconv_layer(int32_t layer_idx) const {
    // The builder set this from weight presence (a shortconv block stores
    // shortconv.in_proj); the executor no longer probes the dispatcher itself.
    return layer_spec(layer_idx).attn.kind == AttentionSpec::Kind::Shortconv;
}

const float* TransformerExecutor::weight_bias_data(const std::string& name) {
    const auto* w = weight_dispatcher_->get_weight(name);
    if (!w) return nullptr;  // absent -> no bias for this arch
    // Bias/norm vectors are F32 in real GGUFs; a quantized one has no FP32
    // view — fail loudly rather than read a null pointer.
    if (w->gpu_tensor.device_type() == DeviceType::UNKNOWN) {
        throw std::runtime_error(name + " has no FP32 view (quantized bias not supported)");
    }
    return static_cast<const float*>(w->gpu_tensor.data_ptr());
}

void TransformerExecutor::set_borrowed_weights(const TransformerExecutor& donor) {
    // Same class → private access is fine. Non-owning: the donor (target
    // executor) outlives the borrower (drafter) by construction.
    borrowed_dispatcher_ = donor.weight_dispatcher_.get();
}

void TransformerExecutor::apply_stage_norm(const NormSpec& spec, const float* in,
                                           const float* gamma, const float* beta,
                                           float* out, int64_t n_tokens, int64_t n_embd) {
    if (spec.kind == NormKind::LayerNorm) {
        // Host loop (RoPE/pos-emb precedent: data_ptr is host-visible on all
        // backends, incl. Metal unified memory). No backend LN kernel exists.
        for (int64_t t = 0; t < n_tokens; ++t) {
            layer_norm_row(in + t * n_embd, gamma, beta, out + t * n_embd, n_embd,
                           graph_.norm_eps);
        }
        return;
    }
    // RMS (default for every current RMS arch) — backend kernel with weights.
    // The model's GGUF epsilon (granitehybrid/llama store 1e-5; the kernel
    // default 1e-6 only applies when the GGUF omits the key).
    backend_->dispatch_rms_norm_with_weights(in, gamma, out, n_tokens, n_embd,
                                             graph_.norm_eps);
}

void TransformerExecutor::layer_norm_row(const float* x, const float* gamma,
                                         const float* beta, float* out, int64_t n,
                                         float eps)
{
    // ggml_norm convention (ggml-cpu/ops.cpp): mean then population variance
    // (no Bessel correction), scale = 1/sqrt(var + eps). The affine gamma*+beta
    // is applied separately here (llama.cpp's build_norm keeps it as its own
    // mul/add ops); beta is optional (nullptr for bias-less archs).
    float sum = 0.0f;
    for (int64_t d = 0; d < n; ++d) sum += x[d];
    const float mean = sum / static_cast<float>(n);
    float var = 0.0f;
    for (int64_t d = 0; d < n; ++d) {
        const float v = x[d] - mean;
        var += v * v;
    }
    var /= static_cast<float>(n);
    const float scale = 1.0f / std::sqrt(var + eps);
    for (int64_t d = 0; d < n; ++d) {
        float y = (x[d] - mean) * scale * gamma[d];
        if (beta) y += beta[d];
        out[d] = y;
    }
}

float TransformerExecutor::gelu(float x) {
    // ggml_gelu_f32 (ggml-cpu/vec.h): the HF tanh GELU approximation. GPT-2's
    // FFN uses this plain activation (its build_ffn call passes gate=NULL +
    // LLM_FFN_GELU) — NOT the gated SwiGLU the Llama family uses.
    return 0.5f * x * (1.0f + std::tanhf(0.79788456080286535587989211986876f * x *
                                        (1.0f + 0.044715f * x * x)));
}

// ── Helper Methods ───────────────────────────────────────────────────────

Tensor TransformerExecutor::allocate_scratch(const Shape& shape, DType dtype) {
    return make_tensor(shape, dtype, allocator_);
}

DeviceType TransformerExecutor::device_type() const {
    std::string id = backend_->backend_id();
    if (id.find("cuda") != std::string::npos) return DeviceType::CUDA;
    if (id.find("metal") != std::string::npos) return DeviceType::METAL;
    return DeviceType::CPU;
}

} // namespace tekom
