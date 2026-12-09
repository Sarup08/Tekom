// Split from transformer_executor.cpp (QSA task #8, .plan.md 2026-12-05) —
// embeddings + final norm + LM head concern of the executor. Mechanical move, no behavior change;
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

// ── Embedding pipeline ────────────────────────────────────────────────────

void TransformerExecutor::interleave_image_embeddings(Tensor& embeddings,
                                                      const llama_batch& batch) {
    if (batch.image_patches.empty()) return;
    const int64_t n_embd = graph_.embed.n_embd;
    const int64_t n_tokens = static_cast<int64_t>(batch.tokens.size());
    if (n_tokens <= 0 || embeddings.shape().dims.size() < 2 ||
        embeddings.shape().dims[0] != n_tokens || embeddings.shape().dims[1] != n_embd) {
        throw std::runtime_error("interleave_image_embeddings: embedding shape mismatch");
    }
    float* emb_ptr = static_cast<float*>(embeddings.data_ptr());
    for (const auto& patch : batch.image_patches) {
        const size_t n_slots = patch.placeholder_indices.size();
        if (patch.rows.size() != n_slots * static_cast<size_t>(n_embd)) {
            throw std::runtime_error("interleave_image_embeddings: rows/indices mismatch "
                                     "(got " + std::to_string(patch.rows.size()) + " floats for "
                                     + std::to_string(n_slots) + " slots)");
        }
        for (size_t i = 0; i < n_slots; ++i) {
            const int32_t slot = patch.placeholder_indices[i];
            if (slot < 0 || slot >= n_tokens) {
                throw std::runtime_error("interleave_image_embeddings: placeholder slot out of "
                                         "range: " + std::to_string(slot));
            }
            std::memcpy(emb_ptr + static_cast<int64_t>(slot) * n_embd,
                        patch.rows.data() + i * static_cast<size_t>(n_embd),
                        static_cast<size_t>(n_embd) * sizeof(float));
        }
    }
}

Tensor TransformerExecutor::compute_embeddings(const llama_batch& batch) {
    if (batch.n_tokens <= 0 || batch.tokens.size() != static_cast<size_t>(batch.n_tokens)) {
        throw std::runtime_error("compute_embeddings: invalid batch (n_tokens must match tokens.size())");
    }
    Tensor embeddings;
    lookup_token_embeddings(batch.tokens, embeddings);
    interleave_image_embeddings(embeddings, batch);
    if (graph_.embed.add_positional_embeddings) {
        add_positional_embeddings(embeddings, batch.positions);
    }
    apply_embedding_post_stage(embeddings);
    return embeddings;
}

// ── Token Embedding Lookup ─────────────────────────────────────────────

void TransformerExecutor::lookup_token_embeddings(
    const std::vector<uint32_t>& tokens,
    Tensor& output)
{
    // DFlash2 drafter: the GGUF ships no token_embd — fall back to the
    // borrowed (target) dispatcher (set_borrowed_weights, ADR 0013).
    const auto* embed_weights = weight_dispatcher_->get_weight("token_embd");
    if (!embed_weights && borrowed_dispatcher_) {
        embed_weights = borrowed_dispatcher_->get_weight("token_embd");
    }
    if (!embed_weights) throw std::runtime_error("Token embedding weights not loaded");

    // The embedding table is always FP32-resident (row-gathered on every
    // token; there is no quantized gather kernel) — see the WeightDispatcher
    // placement rule. Dims come from the weight metadata, which is always
    // populated (the gpu_tensor itself is the FP32 view).
    const auto& embed_tensor = embed_weights->gpu_tensor;
    if (embed_tensor.device_type() == DeviceType::UNKNOWN) {
        throw std::runtime_error("Token embedding has no FP32 view");
    }
    const float* W = static_cast<const float*>(embed_tensor.data_ptr());

    // GGUF shapes are innermost-first: token_embd is [n_embd, n_vocab], so
    // dims[0] = embedding dimension, dims[1] = vocabulary size.  A token's
    // embedding (row = token_id) is the n_embd floats at offset
    // token_id * n_embd, which matches the contiguous (embd, vocab) layout.
    int64_t n_embd = embed_weights->shape.dims[0];
    int64_t n_vocab = embed_weights->shape.dims[1];
    int64_t n_tokens = static_cast<int64_t>(tokens.size());

    if (n_embd != graph_.embed.n_embd) {
        throw std::runtime_error(
            "Embedding dim mismatch: weight has " + std::to_string(n_embd) +
            " but graph expects " + std::to_string(graph_.embed.n_embd));
    }

    Shape output_shape = {n_tokens, n_embd};
    output = allocate_scratch(output_shape);
    float* out_ptr = static_cast<float*>(output.data_ptr());

    // Initialize output to zero
    backend_->dispatch_fill(0.0f, out_ptr, n_tokens * n_embd);

    // Scatter each token's embedding row to the output
    for (int64_t i = 0; i < n_tokens; ++i) {
        uint32_t token_id = tokens[static_cast<size_t>(i)];
        if (token_id >= static_cast<uint32_t>(n_vocab)) {
            throw std::runtime_error("Token ID out of vocabulary range: " +
                std::to_string(token_id) + " >= " + std::to_string(n_vocab));
        }
        const float* token_embed = W + token_id * n_embd;
        float* out_row = out_ptr + i * n_embd;
        // Use backend dispatch for GPU-aware copy
        backend_->dispatch_add(token_embed, out_row, out_row, n_embd);
    }

    // granitehybrid scales the token embeddings by embedding_multiplier (12).
    // Host loop, skipped for every other arch (scale stays 1.0).
    if (graph_.embed.scale != 1.0f) {
        backend_->synchronize();
        for (int64_t i = 0; i < n_tokens * n_embd; ++i)
            out_ptr[i] *= graph_.embed.scale;
    }

    LOG_DEBUG("Token embeddings: %d tokens, vocab=%d, embd=%d",
             n_tokens, n_vocab, n_embd);
}

// ── Positional Embedding Preparation ───────────────────────────────────

void TransformerExecutor::add_positional_embeddings(Tensor& embeddings,
                                                     const std::vector<int32_t>& positions)
{
    int64_t n_tokens = embeddings.shape().dims[0];
    int64_t n_embd = embeddings.shape().dims[1];

    // Learned position table (GPT-2 "position_embeddings" [n_embd, max_pos]
    // innermost-first): row-gather by position, same pattern as the token
    // lookup above.
    const auto* pos_weights = weight_dispatcher_->get_weight("position_embeddings");
    if (pos_weights) {
        if (pos_weights->gpu_tensor.device_type() == DeviceType::UNKNOWN) {
            throw std::runtime_error("position_embeddings has no FP32 view "
                "(quantized position tables are not supported)");
        }
        if (pos_weights->shape.dims.size() < 2 || pos_weights->shape.dims[0] != n_embd) {
            throw std::runtime_error("position_embeddings shape mismatch: expected "
                "[n_embd=" + std::to_string(n_embd) + ", max_pos]");
        }
        const int64_t max_pos = pos_weights->shape.dims[1];
        const float* W = static_cast<const float*>(pos_weights->gpu_tensor.data_ptr());
        float* embed_ptr = static_cast<float*>(embeddings.data_ptr());
        for (int64_t t = 0; t < n_tokens; ++t) {
            const int32_t pos = positions[static_cast<size_t>(t)];
            if (pos < 0 || pos >= max_pos) {
                throw std::runtime_error("Position out of range: " + std::to_string(pos) +
                    " >= max_pos " + std::to_string(max_pos));
            }
            backend_->dispatch_add(W + pos * n_embd, embed_ptr + t * n_embd,
                                   embed_ptr + t * n_embd, n_embd);
        }
        LOG_DEBUG("Positional embeddings (learned): %d tokens", static_cast<int>(n_tokens));
        return;
    }

    // Sinusoidal fallback for synthetic models without a learned table
    // (complementary to RoPE).
    Tensor pos_embed = allocate_scratch(embeddings.shape());
    float* pos_ptr = static_cast<float*>(pos_embed.data_ptr());

    for (int64_t t = 0; t < n_tokens; ++t) {
        int32_t pos = positions[static_cast<size_t>(t)];
        for (int64_t d = 0; d < n_embd; ++d) {
            float freq = static_cast<float>(std::pow(
                10000.0, 2.0 * static_cast<double>(d / 2) / static_cast<double>(n_embd)));
            float angle = static_cast<float>(pos) * freq;
            pos_ptr[t * n_embd + d] = (d % 2 == 0) ? std::sin(angle) : std::cos(angle);
        }
    }

    float* embed_ptr = static_cast<float*>(embeddings.data_ptr());
    backend_->dispatch_add(embed_ptr, pos_ptr, embed_ptr, n_tokens * n_embd);

    LOG_DEBUG("Positional embeddings: %d tokens", n_tokens);
}

// ── BERT embedding post-stage (M7) ─────────────────────────────────────
// After the token+position adds: add the segment-embedding row 0 (single-
// segment inputs) and apply the embedding LayerNorm (token_embd_norm,
// BGE/XLM-R). Both graph-gated — a no-op for every decoder arch.
void TransformerExecutor::apply_embedding_post_stage(Tensor& embeddings)
{
    if (!graph_.embed.add_segment_embeddings &&
        graph_.embed.embed_norm == NormKind::None) {
        return;
    }
    int64_t n_tokens = embeddings.shape().dims[0];
    int64_t n_embd = embeddings.shape().dims[1];
    float* embed_ptr = static_cast<float*>(embeddings.data_ptr());

    if (graph_.embed.add_segment_embeddings) {
        const auto* types = weight_dispatcher_->get_weight("token_types");
        if (!types || types->gpu_tensor.device_type() == DeviceType::UNKNOWN ||
            types->shape.dims.size() < 1 || types->shape.dims[0] != n_embd) {
            throw std::runtime_error("token_types weight not loaded "
                "(BERT segment embeddings)");
        }
        const float* W = static_cast<const float*>(types->gpu_tensor.data_ptr());
        for (int64_t t = 0; t < n_tokens; ++t) {
            backend_->dispatch_add(W, embed_ptr + t * n_embd,
                                   embed_ptr + t * n_embd, n_embd);
        }
    }

    if (graph_.embed.embed_norm == NormKind::RMS) {
        // RMS norm on the raw embedding (Inkling-2: token_embd_norm). Learned
        // gamma only (no bias), host loop like the LayerNorm branch.
        const auto* norm = weight_dispatcher_->get_weight("token_embd_norm");
        if (!norm || norm->gpu_tensor.device_type() == DeviceType::UNKNOWN) {
            throw std::runtime_error("token_embd_norm not loaded "
                "(embedding RMS norm)");
        }
        const float* gamma = static_cast<const float*>(norm->gpu_tensor.data_ptr());
        const float eps = graph_.norm_eps;
        for (int64_t t = 0; t < n_tokens; ++t) {
            float* row = embed_ptr + t * n_embd;
            double ss = 0.0;
            for (int64_t i = 0; i < n_embd; ++i)
                ss += static_cast<double>(row[i]) * row[i];
            const float inv = 1.0f /
                std::sqrt(static_cast<float>(ss / static_cast<double>(n_embd)) + eps);
            for (int64_t i = 0; i < n_embd; ++i) row[i] = row[i] * inv * gamma[i];
        }
    }

    if (graph_.embed.embed_norm == NormKind::LayerNorm) {
        const auto* norm = weight_dispatcher_->get_weight("token_embd_norm");
        if (!norm || norm->gpu_tensor.device_type() == DeviceType::UNKNOWN) {
            throw std::runtime_error("token_embd_norm not loaded "
                "(BERT embedding LayerNorm)");
        }
        const float* gamma = static_cast<const float*>(norm->gpu_tensor.data_ptr());
        const float* beta = weight_bias_data("token_embd_norm.bias");
        for (int64_t t = 0; t < n_tokens; ++t) {
            layer_norm_row(embed_ptr + t * n_embd, gamma, beta,
                           embed_ptr + t * n_embd, n_embd, graph_.norm_eps);
        }
    }
}

// ── Final RMSNorm ──────────────────────────────────────────────────────

Tensor TransformerExecutor::apply_final_rms_norm(const Tensor& hidden_states)
{
    int64_t n_tokens = hidden_states.shape().dims[0];
    int64_t n_embd = hidden_states.shape().dims[1];

    const float* data_ptr = static_cast<const float*>(hidden_states.data_ptr());

    // Learned final-norm weight. GGUF names it "output_norm"; some formats use
    // "rms_norm" — try both. (The old code only looked for "rms_norm", so real
    // Llama GGUFs silently skipped the learned final-norm scale -> distorted
    // final hidden state -> wrong logits.) LFM2's converter names the POST-
    // stack RMSNorm "token_embd_norm" (HF: Lfm2Model.embedding_norm); try it
    // third — it is only reached when the two usual names are absent, and
    // BERT (where "token_embd_norm" is the embedding PRE-norm) never calls
    // this function at all (its final_norm kind is None).
    const auto* norm_weight = weight_dispatcher_->get_weight("output_norm");
    if (!norm_weight) norm_weight = weight_dispatcher_->get_weight("rms_norm");
    if (!norm_weight) norm_weight = weight_dispatcher_->get_weight("token_embd_norm");
    const float* gamma = nullptr;
    if (norm_weight) {
        // Norm vectors are F32 in real GGUFs; fail loudly on a quantized norm
        // instead of reading a null pointer.
        if (norm_weight->gpu_tensor.device_type() == DeviceType::UNKNOWN) {
            throw std::runtime_error("final norm has no FP32 view "
                "(quantized norm weights are not supported)");
        }
        gamma = static_cast<const float*>(norm_weight->gpu_tensor.data_ptr());
    }
    // GPT-2 (LayerNorm) also stores an output bias (output_norm_b); RMS archs
    // have none.
    const float* beta = weight_bias_data("output_norm_b");

    // OUT-OF-PLACE on purpose: the rms_norm kernel reads x in the `constant`
    // address space (immutable for the whole dispatch) while writing through a
    // `device` binding. Normalizing in place would alias the two, so one
    // thread's sum-of-squares could read an element another thread had already
    // overwritten — intermittent, load-dependent row corruption seen in the
    // M5 Metal parity smoke. A scratch output keeps x immutable. (The
    // elementwise kernels — add/scale/swiglu — and rms_norm_with_weights are
    // safe in place: each thread only reads and then writes its own
    // disjoint range.)
    Tensor normed = allocate_scratch({n_tokens, n_embd});
    float* out_ptr = static_cast<float*>(normed.data_ptr());

    if (graph_.final_norm.kind == NormKind::LayerNorm) {
        if (!gamma) {
            throw std::runtime_error("final LayerNorm requires output_norm weights");
        }
        for (int64_t t = 0; t < n_tokens; ++t) {
            layer_norm_row(data_ptr + t * n_embd, gamma, beta, out_ptr + t * n_embd,
                           n_embd, graph_.norm_eps);
        }
    } else if (gamma) {
        // RMS with learned scale in one dispatch (same math as normalize
        // then row *= gamma): x·rms·gamma.
        backend_->dispatch_rms_norm_with_weights(data_ptr, gamma, out_ptr,
                                                 n_tokens, n_embd, graph_.norm_eps);
    } else {
        for (int64_t t = 0; t < n_tokens; ++t) {
            backend_->dispatch_rms_norm(data_ptr + t * n_embd, out_ptr + t * n_embd,
                                        n_embd, graph_.norm_eps);
        }
    }

    LOG_DEBUG("Final norm: %d tokens, embd=%d", n_tokens, n_embd);
    return normed;
}

// ── LM Head Projection ─────────────────────────────────────────────────

Tensor TransformerExecutor::project_lm_head(const Tensor& normalized_states)
{
    // BERT/encoder track (M7): no LM head. The output is the CLS embedding —
    // row 0 of the final hidden state, pooler-projected when the model stores
    // a pooler (tanh(pooler @ h0 + pooler_b)); otherwise the row itself.
    if (!graph_.head.use_lm_head) {
        int64_t n_embd = normalized_states.shape().dims[1];
        const float* h0 = static_cast<const float*>(normalized_states.data_ptr());
        const auto* pw = weight_dispatcher_->get_weight("pooler");
        if (!pw) {
            Tensor out = allocate_scratch({1, n_embd});
            float* out_ptr = static_cast<float*>(out.data_ptr());
            for (int64_t d = 0; d < n_embd; ++d) out_ptr[d] = h0[d];
            return out;
        }
        if (pw->gpu_tensor.device_type() == DeviceType::UNKNOWN) {
            throw std::runtime_error("pooler has no FP32 view "
                "(quantized pooler weights are not supported)");
        }
        if (pw->shape.dims.size() < 2 || pw->shape.dims[0] != n_embd) {
            throw std::runtime_error("pooler shape mismatch: expected "
                "[n_embd=" + std::to_string(n_embd) + ", out_dim]");
        }
        int64_t out_dim = pw->shape.dims[1];
        Tensor out = allocate_scratch({1, out_dim});
        float* out_ptr = static_cast<float*>(out.data_ptr());
        weight_dispatcher_->dispatch_gemm("pooler", h0, out_ptr, 1, n_embd, out_dim);
        const float* pb = weight_bias_data("pooler.bias");
        for (int64_t d = 0; d < out_dim; ++d) {
            out_ptr[d] = std::tanh(out_ptr[d] + (pb ? pb[d] : 0.0f));
        }
        return out;
    }

    // Weight-tied models (e.g. LFM2) have no separate "output" tensor — the
    // LM head reuses the token embedding table. DFlash2 drafter: neither is
    // local — the borrowed (target) dispatcher supplies them (ADR 0013).
    // Local weights always win; only missing names fall through.
    WeightDispatcher* head_disp = weight_dispatcher_.get();
    const char* lm_head_name = nullptr;
    if (weight_dispatcher_->has_weight("output")) {
        lm_head_name = "output";
    } else if (weight_dispatcher_->has_weight("token_embd")) {
        lm_head_name = "token_embd";
    } else if (borrowed_dispatcher_) {
        if (borrowed_dispatcher_->has_weight("output")) {
            lm_head_name = "output";
            head_disp = borrowed_dispatcher_;
        } else if (borrowed_dispatcher_->has_weight("token_embd")) {
            lm_head_name = "token_embd";
            head_disp = borrowed_dispatcher_;
        }
    }
    const auto* lm_head_weights =
        lm_head_name ? head_disp->get_weight(lm_head_name) : nullptr;
    if (!lm_head_weights) throw std::runtime_error("LM head weights not loaded");

    int64_t n_tokens = normalized_states.shape().dims[0];
    int64_t n_embd = normalized_states.shape().dims[1];
    // Dims come from the weight metadata (always populated); the gpu_tensor
    // is empty for raw-only quantized weights.
    // GGUF shapes are innermost-first: output.weight is [n_embd, n_vocab],
    // so dims[0] = embedding dimension, dims[1] = vocabulary size (F8c).
    int64_t n_vocab = lm_head_weights->shape.dims[1];

    if (n_embd != graph_.embed.n_embd) {
        throw std::runtime_error(
            "LM head input dim mismatch: got " + std::to_string(n_embd) +
            " expected " + std::to_string(graph_.embed.n_embd));
    }

    Shape logits_shape = {n_tokens, n_vocab};
    Tensor logits = allocate_scratch(logits_shape);
    float* logits_ptr = static_cast<float*>(logits.data_ptr());

    // dispatch_gemm computes y = x @ W^T with W [n_vocab, n_embd]:
    //   - M == 1 (decode): native GEMV kernel on the raw quant bytes
    //   - M > 1 (prefill): shared-scratch dequant + matmul
    // (Replaces the old single-threaded CPU triple loop, which was
    // O(n_vocab * n_embd) per token on the host.) The borrowed path runs on
    // the donor's dispatcher (its raw bytes + dequant scratch live there).
    head_disp->dispatch_gemm(lm_head_name,
        static_cast<const float*>(normalized_states.data_ptr()),
        logits_ptr, n_tokens, n_embd, n_vocab);

    // granitehybrid divides the logits by logits_scaling (6). Skipped for
    // every other arch (logit_scale stays 1.0).
    if (graph_.head.logit_scale != 1.0f) {
        backend_->synchronize();
        for (int64_t i = 0; i < n_tokens * n_vocab; ++i)
            logits_ptr[i] /= graph_.head.logit_scale;
    }

    // Soft-cap (gemma4 final_logit_softcapping = 30, Inkling-2 30): logits
    // = c*tanh(l/c). Skipped for every other arch (softcap stays 0.0).
    const float cap = graph_.head.logit_softcap;
    if (cap != 0.0f) {
        backend_->synchronize();
        for (int64_t i = 0; i < n_tokens * n_vocab; ++i)
            logits_ptr[i] = cap * std::tanh(logits_ptr[i] / cap);
    }

    LOG_DEBUG("LM head: %d tokens, vocab=%d, embd=%d", n_tokens, n_vocab, n_embd);

    return logits;
}

} // namespace tekom
