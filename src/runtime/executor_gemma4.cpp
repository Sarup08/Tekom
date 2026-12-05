// Split from transformer_executor.cpp (QSA task #8, .plan.md 2026-12-05) —
// Gemma-4 PLE (per-layer embeddings) concern of the executor. Mechanical move, no behavior change;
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

void TransformerExecutor::compute_gemma4_ple(const llama_batch& batch, const Tensor& embeddings) {
    if (!graph_.gemma4.active || graph_.gemma4.ple_dim <= 0) return;
    const int32_t n_layer = n_layers();
    const int32_t ple_dim = graph_.gemma4.ple_dim;
    const int32_t ple_width = ple_dim * n_layer;
    const int64_t n_tokens = static_cast<int64_t>(batch.tokens.size());
    const int64_t n_embd = embeddings.shape().dims.size() >= 2 ? embeddings.shape().dims[1] : 0;
    if (n_tokens <= 0 || n_embd <= 0) return;

    // The raw PLE embedding table ([ple_dim * n_layer, n_vocab], e.g. 8960 x 262144
    // in E2B) cannot be materialized FP32 (35x the token_embd); dequantize only
    // the rows of the tokens in this batch. Host-readable raw bytes only —
    // throws loudly on CUDA.
    if (device_type() == DeviceType::CUDA) {
        throw std::runtime_error("gemma4 PLE: per-layer embeddings are not supported "
            "on CUDA (raw bytes are device-resident)");
    }
    const auto* q = weight_dispatcher_->get_weight("per_layer_token_embd");
    if (!q) {
        throw std::runtime_error("gemma4: per_layer_token_embd not loaded");
    }
    std::vector<float> gathered(static_cast<size_t>(n_tokens) * ple_width);
    if (q->raw_gpu_tensor) {
        std::vector<int64_t> rows(static_cast<size_t>(n_tokens));
        for (int64_t t = 0; t < n_tokens; ++t) rows[static_cast<size_t>(t)] = batch.tokens[static_cast<size_t>(t)];
        gathered = weight_dispatcher_->dequant_rows("per_layer_token_embd", rows);
    } else if (q->gpu_tensor.device_type() != DeviceType::UNKNOWN) {
        // FP32-resident (synthetic/test-hook path): full table in memory — gather
        // the rows directly.
        const float* table = static_cast<const float*>(q->gpu_tensor.data_ptr());
        const int64_t n_vocab = q->shape.dims.size() >= 2 ? q->shape.dims[1] : 0;
        for (int64_t t = 0; t < n_tokens; ++t) {
            const uint32_t token_id = batch.tokens[static_cast<size_t>(t)];
            if (token_id >= static_cast<uint32_t>(n_vocab)) {
                throw std::runtime_error("gemma4 PLE: token " + std::to_string(token_id) +
                    " out of range (vocab " + std::to_string(n_vocab) + ")");
            }
            std::memcpy(gathered.data() + static_cast<size_t>(t) * ple_width,
                        table + static_cast<size_t>(token_id) * ple_width,
                        static_cast<size_t>(ple_width) * sizeof(float));
        }
    } else {
        throw std::runtime_error("gemma4 PLE: per_layer_token_embd has no FP32 view "
            "and no device-resident raw bytes");
    }

    // sqrt(ple_dim) scale on the gathered rows.
    const float ple_scale = std::sqrt(static_cast<float>(ple_dim));
    Tensor ple = allocate_scratch({n_tokens, ple_width});
    float* ple_ptr = static_cast<float*>(ple.data_ptr());
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t j = 0; j < ple_width; ++j)
            ple_ptr[t * ple_width + j] = gathered[static_cast<size_t>(t) * ple_width + j] * ple_scale;
    }

    // per_layer_model_proj @ scaled embeddings (the embed-scaled input).
    Tensor per_proj = allocate_scratch({n_tokens, ple_width});
    float* per_proj_ptr = static_cast<float*>(per_proj.data_ptr());
    backend_->begin_gpu_scope();
    weight_dispatcher_->dispatch_gemm("per_layer_model_proj",
                                      static_cast<const float*>(embeddings.data_ptr()),
                                      per_proj_ptr, n_tokens, n_embd, ple_width);
    backend_->end_gpu_scope();
    backend_->synchronize();
    const float proj_scale = 1.0f / std::sqrt(static_cast<float>(n_embd));
    for (int64_t i = 0; i < n_tokens * ple_width; ++i) per_proj_ptr[i] *= proj_scale;

    // RMS-norm each (token, layer) row (ple_dim wide) with per_layer_proj_norm.
    const auto* proj_norm_w = weight_dispatcher_->get_weight("per_layer_proj_norm");
    if (!proj_norm_w || proj_norm_w->gpu_tensor.device_type() == DeviceType::UNKNOWN) {
        throw std::runtime_error("gemma4: per_layer_proj_norm not loaded");
    }
    const float* proj_norm_w_ptr = static_cast<const float*>(proj_norm_w->gpu_tensor.data_ptr());
    backend_->begin_gpu_scope();
    backend_->dispatch_rms_norm_with_weights(per_proj_ptr, proj_norm_w_ptr, per_proj_ptr,
                                             n_tokens * n_layer, ple_dim, graph_.norm_eps);
    backend_->end_gpu_scope();
    backend_->synchronize();

    const float input_scale = 1.0f / std::sqrt(2.0f);
    for (int64_t t = 0; t < n_tokens; ++t) {
        float* ple_row = ple_ptr + t * ple_width;
        float* proj_row = per_proj_ptr + t * ple_width;
        for (int64_t j = 0; j < ple_width; ++j) ple_row[j] = (ple_row[j] + proj_row[j]) * input_scale;
    }
    ple_inputs_ = ple;
}

void TransformerExecutor::execute_gemma4_ple_layer(int32_t layer_idx, Tensor& hidden_states) {
    if (!graph_.gemma4.active || ple_inputs_.shape().dims.empty()) return;
    const int32_t ple_dim = graph_.gemma4.ple_dim;
    const int32_t n_layer = n_layers();
    const int64_t n_tokens = hidden_states.shape().dims[0];
    const int64_t n_embd = hidden_states.shape().dims[1];
    const int64_t ple_width = ple_dim * static_cast<int64_t>(n_layer);
    const std::string prefix = layer_weight_prefix(layer_idx);

    const auto* gate_w = weight_dispatcher_->get_weight(prefix + "per_layer_inp_gate");
    const auto* proj_w = weight_dispatcher_->get_weight(prefix + "per_layer_proj");
    const auto* post_norm_w = weight_dispatcher_->get_weight(prefix + "per_layer_post_norm");
    if (!gate_w || !proj_w || !post_norm_w) {
        throw std::runtime_error("gemma4: per_layer_inp_gate/proj/post_norm not loaded for layer " +
            std::to_string(layer_idx));
    }

    // (1) cur = gelu(per_layer_inp_gate @ pe_in)  [pe_in = layer output]
    Tensor cur = allocate_scratch({n_tokens, ple_dim});
    float* cur_ptr = static_cast<float*>(cur.data_ptr());
    backend_->begin_gpu_scope();
    weight_dispatcher_->dispatch_gemm(prefix + "per_layer_inp_gate",
                                      static_cast<const float*>(hidden_states.data_ptr()),
                                      cur_ptr, n_tokens, n_embd, ple_dim);
    backend_->end_gpu_scope();
    backend_->synchronize();
    for (int64_t i = 0; i < n_tokens * ple_dim; ++i) cur_ptr[i] = gelu(cur_ptr[i]);

    // (2) cur ⊙ ple_inputs slice for this layer
    const float* ple_ptr = static_cast<const float*>(ple_inputs_.data_ptr());
    const size_t layer_offset = static_cast<size_t>(layer_idx) * ple_dim;
    for (int64_t t = 0; t < n_tokens; ++t) {
        const float* slice = ple_ptr + t * ple_width + layer_offset;
        for (int64_t j = 0; j < ple_dim; ++j) cur_ptr[t * ple_dim + j] *= slice[j];
    }

    // (3) cur = per_layer_proj @ cur  → [n_tokens, n_embd]
    Tensor proj_out = allocate_scratch({n_tokens, n_embd});
    float* proj_ptr = static_cast<float*>(proj_out.data_ptr());
    backend_->begin_gpu_scope();
    weight_dispatcher_->dispatch_gemm(prefix + "per_layer_proj", cur_ptr, proj_ptr,
                                      n_tokens, ple_dim, n_embd);
    backend_->end_gpu_scope();
    backend_->synchronize();

    // (4) per_layer_post_norm (RMS with weight)
    const float* norm_w = static_cast<const float*>(post_norm_w->gpu_tensor.data_ptr());
    backend_->begin_gpu_scope();
    backend_->dispatch_rms_norm_with_weights(proj_ptr, norm_w, proj_ptr,
                                             n_tokens, n_embd, graph_.norm_eps);
    backend_->end_gpu_scope();

    // (5) residual add (pe_in = layer output)
    float* h_ptr = static_cast<float*>(hidden_states.data_ptr());
    backend_->begin_gpu_scope();
    backend_->dispatch_add(h_ptr, proj_ptr, h_ptr, n_tokens * n_embd);
    backend_->end_gpu_scope();

    // (6) layer_scalar (layer_output_scale, optional)
    const auto* out_scale_w = weight_dispatcher_->get_weight(prefix + "out_scale");
    if (out_scale_w && out_scale_w->gpu_tensor.device_type() != DeviceType::UNKNOWN) {
        const float* out_scale_ptr = static_cast<const float*>(out_scale_w->gpu_tensor.data_ptr());
        const float s = out_scale_ptr[0];
        if (s != 1.0f) {
            backend_->synchronize();
            for (int64_t i = 0; i < n_tokens * n_embd; ++i) h_ptr[i] *= s;
        }
    }
}

} // namespace tekom
