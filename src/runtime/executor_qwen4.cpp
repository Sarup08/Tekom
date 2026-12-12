// Split from transformer_executor.cpp (QSA task #8, .plan.md 2026-12-05) —
// Qwen4 layer (hyper-connections, SSM gate, MoE+shared, PLE engram) concern of the executor. Mechanical move, no behavior change;
// every function here is a member declared in transformer_executor.h.
#include "tekom/runtime/transformer_executor.h"
#include "tekom/runtime/qsa_selection.h"
#include "tekom/core/ops.h"
#include "tekom/core/log.h"
#include <iostream>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <cstring>

namespace tekom {

// ── Qwen4 HC helpers ─────────────────────────────────────────────────────
// Extracted verbatim from execute_qwen4_layer's local lambdas / inline
// full-attn branch and the prefill/decode output collapse so the MTP block
// (execute_mtp) shares ONE implementation of each (ADR 0012). Bodies are
// unchanged; the prefill/decode collapse and the layer call these members.

TransformerExecutor::HcMixResult TransformerExecutor::qwen4_hc_mix(
    int32_t layer_idx, const float* hc_data, int64_t n_tokens, const std::string& tag)
{
    const std::string prefix = layer_weight_prefix(layer_idx);
    const int64_t n_embd = graph_.embed.n_embd;
    const int64_t hc = graph_.qwen4.hc_count;
    const int64_t hc_dim = hc * n_embd;
    const int64_t hc_lr = graph_.qwen4.hc_low_rank;
    const float eps = graph_.norm_eps;
    const float inv_hc = 1.0f / static_cast<float>(hc);
    auto sigmoid = [](float x) { return 1.0f / (1.0f + std::expf(-x)); };
    auto silu = [](float x) { return x / (1.0f + std::expf(-x)); };

    const auto* norm_w = weight_dispatcher_->get_weight(prefix + "hc_" + tag + "_norm");
    const auto* down_inj_w = weight_dispatcher_->get_weight(prefix + "hc_" + tag + "_down_inject");
    const auto* up_w = weight_dispatcher_->get_weight(prefix + "hc_" + tag + "_up");
    if (!norm_w || !down_inj_w || !up_w)
        throw std::runtime_error("qwen4 hc_mix: hc_" + tag +
            "_{norm,down_inject,up} not loaded for layer " + std::to_string(layer_idx));

    const float* nw = static_cast<const float*>(norm_w->gpu_tensor.data_ptr());

    // Grouped RMSNorm: per (token, stream) row of n_embd, scale by gamma[s*n_embd+d].
    Tensor xn = allocate_scratch({n_tokens, hc_dim});
    float* xn_ptr = static_cast<float*>(xn.data_ptr());
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t s = 0; s < hc; ++s) {
            const float* ri = hc_data + (s * n_tokens + t) * n_embd;
            float* ro = xn_ptr + t * hc_dim + s * n_embd;
            double ss = 0.0;
            for (int64_t d = 0; d < n_embd; ++d)
                ss += static_cast<double>(ri[d]) * ri[d];
            const float rms = 1.0f / std::sqrt(static_cast<float>(ss / n_embd) + eps);
            for (int64_t d = 0; d < n_embd; ++d)
                ro[d] = ri[d] * rms * nw[s * n_embd + d];
        }
    }

    // Fused down+inject GEMM: [n_tokens, hc_dim] @ [hc_dim, hc_lr+hc] →
    // [n_tokens, hc_lr+hc]. Split: down = first hc_lr, inject = last hc.
    const int64_t di_dim = hc_lr + hc;  // 260 for the real model
    Tensor di = allocate_scratch({n_tokens, di_dim});
    float* di_ptr = static_cast<float*>(di.data_ptr());
    backend_->begin_gpu_scope();
    weight_dispatcher_->dispatch_gemm(prefix + "hc_" + tag + "_down_inject",
                                      xn_ptr, di_ptr, n_tokens, hc_dim, di_dim);
    backend_->end_gpu_scope();
    backend_->synchronize();

    // down = di[:, 0:hc_lr], SiLU(down / hc)
    Tensor lo = allocate_scratch({n_tokens, hc_lr});
    float* lo_ptr = static_cast<float*>(lo.data_ptr());
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t j = 0; j < hc_lr; ++j) {
            const float v = di_ptr[t * di_dim + j] * inv_hc;
            lo_ptr[t * hc_lr + j] = silu(v);
        }
    }
    // inject = di[:, hc_lr:hc_lr+hc]
    Tensor inj = allocate_scratch({n_tokens, hc});
    float* inj_ptr = static_cast<float*>(inj.data_ptr());
    for (int64_t t = 0; t < n_tokens; ++t)
        for (int64_t j = 0; j < hc; ++j)
            inj_ptr[t * hc + j] = di_ptr[t * di_dim + hc_lr + j];

    // up GEMM: [n_tokens, hc_lr] @ [hc_lr, hc_dim] → gate [n_tokens, hc_dim]
    Tensor gate_buf = allocate_scratch({n_tokens, hc_dim});
    float* gate_ptr = static_cast<float*>(gate_buf.data_ptr());
    backend_->begin_gpu_scope();
    weight_dispatcher_->dispatch_gemm(prefix + "hc_" + tag + "_up",
                                      lo_ptr, gate_ptr, n_tokens, hc_lr, hc_dim);
    backend_->end_gpu_scope();
    backend_->synchronize();

    // gated = xn * sigmoid(gate), mean over streams → mixed
    Tensor mixed = allocate_scratch({n_tokens, n_embd});
    float* mix_ptr = static_cast<float*>(mixed.data_ptr());
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t d = 0; d < n_embd; ++d) {
            float acc = 0.0f;
            for (int64_t s = 0; s < hc; ++s) {
                const float xv = xn_ptr[t * hc_dim + s * n_embd + d];
                const float g = gate_ptr[t * hc_dim + s * n_embd + d];
                acc += xv * sigmoid(g);
            }
            mix_ptr[t * n_embd + d] = acc * inv_hc;
        }
    }
    return {std::move(mixed), std::move(inj)};
}

void TransformerExecutor::qwen4_hc_combine(
    float* hc_io, const float* block_out, const float* inject, int64_t n_tokens)
{
    const int64_t n_embd = graph_.embed.n_embd;
    const int64_t hc = graph_.qwen4.hc_count;
    const float inv_hc = 1.0f / static_cast<float>(hc);
    auto sigmoid = [](float x) { return 1.0f / (1.0f + std::expf(-x)); };
    // res_hc += block_out * 2*sigmoid(inject/hc), broadcast over streams.
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t s = 0; s < hc; ++s) {
            const float w = 2.0f * sigmoid(inject[t * hc + s] * inv_hc);
            float* stream = hc_io + (s * n_tokens + t) * n_embd;
            const float* blk = block_out + t * n_embd;
            for (int64_t d = 0; d < n_embd; ++d)
                stream[d] += blk[d] * w;
        }
    }
}

void TransformerExecutor::qwen4_full_attn(
    int32_t layer_idx, const float* cur_ptr, int64_t n_tokens,
    int32_t min_pos, float* block_ptr)
{
    const std::string prefix = layer_weight_prefix(layer_idx);
    const LayerSpec& layer = layer_spec(layer_idx);
    const int64_t n_embd = graph_.embed.n_embd;
    auto sigmoid = [](float x) { return 1.0f / (1.0f + std::expf(-x)); };

    // Full attention: fused Q+gate, QK norm, MRoPE, output gate, O proj.
    // QSA layers (attn.qsa_compress > 0): the indexer scores the pooled
    // blocks and the selection builds the keep mask that replaces dense
    // causal selection (run_flash_with_cache's mask param). Other full
    // layers: dense causal as before.
    Tensor qsa_mask;
    const float* mask_ptr = nullptr;
    std::vector<int32_t> qsa_sel;  // decode gather selection (empty for prefill)
    const int32_t* sel_ptr = nullptr;
    int64_t n_sel = 0;
    if (layer.attn.qsa_compress > 0) {
        qsa_mask = qsa_select(layer_idx, cur_ptr, n_tokens, min_pos,
                              n_tokens == 1 ? &qsa_sel : nullptr);
        mask_ptr = static_cast<const float*>(qsa_mask.data_ptr());
        sel_ptr = qsa_sel.data();
        n_sel = static_cast<int64_t>(qsa_sel.size());
    }
    const int64_t n_head = layer.attn.n_head;
    const int64_t n_head_kv = layer.attn.n_head_kv;
    const int64_t head_dim = layer.attn.head_dim;
    const int64_t q_dim = n_head * head_dim * 2;  // fused Q+gate
    const int64_t kv_dim = n_head_kv * head_dim;

    const auto* wq = weight_dispatcher_->get_weight(prefix + "attn_q");
    const auto* wk = weight_dispatcher_->get_weight(prefix + "attn_k");
    const auto* wv = weight_dispatcher_->get_weight(prefix + "attn_v");
    const auto* wo = weight_dispatcher_->get_weight(prefix + "attn_output");
    if (!wq || !wk || !wv || !wo)
        throw std::runtime_error("qwen4 full-attn weights not loaded for layer " +
            std::to_string(layer_idx));

    // Q (fused Q+gate) + K + V projections.
    Tensor q_buf = allocate_scratch({n_tokens, q_dim});
    Tensor k_buf = allocate_scratch({n_tokens, kv_dim});
    Tensor v_buf = allocate_scratch({n_tokens, kv_dim});
    float* q_ptr = static_cast<float*>(q_buf.data_ptr());
    float* k_ptr = static_cast<float*>(k_buf.data_ptr());
    float* v_ptr = static_cast<float*>(v_buf.data_ptr());
    backend_->begin_gpu_scope();
    weight_dispatcher_->dispatch_gemm(prefix + "attn_q", cur_ptr, q_ptr, n_tokens, n_embd, q_dim);
    weight_dispatcher_->dispatch_gemm(prefix + "attn_k", cur_ptr, k_ptr, n_tokens, n_embd, kv_dim);
    weight_dispatcher_->dispatch_gemm(prefix + "attn_v", cur_ptr, v_ptr, n_tokens, n_embd, kv_dim);
    backend_->end_gpu_scope();
    backend_->synchronize();

    // Split Q into Q_actual + gate: per head [Q(head_dim) | gate(head_dim)].
    Tensor q_actual = allocate_scratch({n_tokens, n_head * head_dim});
    Tensor q_gate = allocate_scratch({n_tokens, n_head * head_dim});
    float* qa_ptr = static_cast<float*>(q_actual.data_ptr());
    float* qg_ptr = static_cast<float*>(q_gate.data_ptr());
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t h = 0; h < n_head; ++h) {
            for (int64_t d = 0; d < head_dim; ++d) {
                qa_ptr[t * n_head * head_dim + h * head_dim + d] =
                    q_ptr[t * q_dim + h * 2 * head_dim + d];
                qg_ptr[t * n_head * head_dim + h * head_dim + d] =
                    q_ptr[t * q_dim + h * 2 * head_dim + head_dim + d];
            }
        }
    }

    // QK norm (RMS per head).
    apply_qk_norm(layer_idx, q_actual, k_buf, n_tokens);

    // MRoPE (NeoX pairing over first n_rot dims) — same as qwen35.
    apply_rope(q_actual, k_buf, current_positions_, n_tokens, layer);

    // Reshape to attention layout [n_tokens, n_heads, head_dim] for flash.
    // Q is already [n_tokens, n_head*head_dim] = attention layout.
    // K/V are [n_tokens, n_kv_heads*head_dim] = attention layout.
    Tensor attn_out_reshaped = allocate_scratch({n_tokens, n_head * head_dim});
    run_flash_with_cache(layer_idx, n_tokens, n_head, n_head_kv, head_dim,
                         static_cast<const float*>(q_actual.data_ptr()),
                         static_cast<const float*>(k_buf.data_ptr()),
                         static_cast<const float*>(v_buf.data_ptr()),
                         static_cast<float*>(attn_out_reshaped.data_ptr()),
                         mask_ptr, sel_ptr, n_sel);

    // Output gate: attn_out * sigmoid(gate) (fused from attn_q).
    float* ao_ptr2 = static_cast<float*>(attn_out_reshaped.data_ptr());
    for (int64_t i = 0; i < n_tokens * n_head * head_dim; ++i)
        ao_ptr2[i] *= sigmoid(qg_ptr[i]);

    // O projection: [n_tokens, n_head*head_dim] → [n_tokens, n_embd].
    backend_->begin_gpu_scope();
    weight_dispatcher_->dispatch_gemm(prefix + "attn_output",
                                      static_cast<const float*>(attn_out_reshaped.data_ptr()),
                                      block_ptr, n_tokens, n_head * head_dim, n_embd);
    backend_->end_gpu_scope();
    backend_->synchronize();
}

Tensor TransformerExecutor::qwen4_hc_collapse(
    const float* hc_data, int64_t n_tokens,
    const std::string& norm_w_name, const std::string& down_w_name,
    const std::string& up_w_name)
{
    const int64_t n_embd = graph_.embed.n_embd;
    const int64_t hc = graph_.qwen4.hc_count;
    const int64_t hc_dim = hc * n_embd;
    const int64_t hc_lr = graph_.qwen4.hc_low_rank;
    const float eps = graph_.norm_eps;
    const float inv_hc = 1.0f / static_cast<float>(hc);
    auto sigmoid = [](float x) { return 1.0f / (1.0f + std::expf(-x)); };
    auto silu = [](float x) { return x / (1.0f + std::expf(-x)); };

    const auto* norm_w = weight_dispatcher_->get_weight(norm_w_name);
    const auto* down_w = weight_dispatcher_->get_weight(down_w_name);
    const auto* up_w = weight_dispatcher_->get_weight(up_w_name);
    if (!norm_w || !down_w || !up_w)
        throw std::runtime_error("qwen4: " + norm_w_name + ", " + down_w_name +
            ", " + up_w_name + " not loaded");
    const float* nw = static_cast<const float*>(norm_w->gpu_tensor.data_ptr());

    // Grouped RMSNorm.
    Tensor xn = allocate_scratch({n_tokens, hc_dim});
    float* xn_ptr = static_cast<float*>(xn.data_ptr());
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t s = 0; s < hc; ++s) {
            const float* ri = hc_data + (s * n_tokens + t) * n_embd;
            float* ro = xn_ptr + t * hc_dim + s * n_embd;
            double ss = 0.0;
            for (int64_t d = 0; d < n_embd; ++d) ss += static_cast<double>(ri[d]) * ri[d];
            const float rms = 1.0f / std::sqrt(static_cast<float>(ss / n_embd) + eps);
            for (int64_t d = 0; d < n_embd; ++d) ro[d] = ri[d] * rms * nw[s * n_embd + d];
        }
    }
    // down → SiLU(/hc) → up → sigmoid gate → mean.
    Tensor lo = allocate_scratch({n_tokens, hc_lr});
    float* lo_ptr = static_cast<float*>(lo.data_ptr());
    backend_->begin_gpu_scope();
    weight_dispatcher_->dispatch_gemm(down_w_name, xn_ptr, lo_ptr, n_tokens, hc_dim, hc_lr);
    backend_->end_gpu_scope();
    backend_->synchronize();
    for (int64_t i = 0; i < n_tokens * hc_lr; ++i) lo_ptr[i] = silu(lo_ptr[i] * inv_hc);

    Tensor gate_buf = allocate_scratch({n_tokens, hc_dim});
    float* gate_ptr = static_cast<float*>(gate_buf.data_ptr());
    backend_->begin_gpu_scope();
    weight_dispatcher_->dispatch_gemm(up_w_name, lo_ptr, gate_ptr, n_tokens, hc_lr, hc_dim);
    backend_->end_gpu_scope();
    backend_->synchronize();

    Tensor mixed = allocate_scratch({n_tokens, n_embd});
    float* mix_ptr = static_cast<float*>(mixed.data_ptr());
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t d = 0; d < n_embd; ++d) {
            float acc = 0.0f;
            for (int64_t s = 0; s < hc; ++s)
                acc += xn_ptr[t * hc_dim + s * n_embd + d] *
                       sigmoid(gate_ptr[t * hc_dim + s * n_embd + d]);
            mix_ptr[t * n_embd + d] = acc * inv_hc;
        }
    }
    return mixed;
}

Tensor TransformerExecutor::qwen4_hc_flatten(const float* hc_data, int64_t n_tokens) {
    // [hc, n_tokens, n_embd] → [n_tokens, hc*n_embd] (row t = s*n_embd + d —
    // the reference's t_h_nextn reshape_2d layout).
    const int64_t n_embd = graph_.embed.n_embd;
    const int64_t hc = graph_.qwen4.hc_count;
    const int64_t hc_dim = hc * n_embd;
    Tensor out = allocate_scratch({n_tokens, hc_dim});
    float* o = static_cast<float*>(out.data_ptr());
    for (int64_t t = 0; t < n_tokens; ++t)
        for (int64_t s = 0; s < hc; ++s)
            std::memcpy(o + t * hc_dim + s * n_embd,
                        hc_data + (s * n_tokens + t) * n_embd,
                        static_cast<size_t>(n_embd) * sizeof(float));
    return out;
}

void TransformerExecutor::set_mtp_h_pending(int32_t slot, const std::vector<float>& h) {
    mtp_h_pending_[slot] = h;
}

const std::vector<float>& TransformerExecutor::mtp_h_pending(int32_t slot) const {
    static const std::vector<float> kEmpty;
    auto it = mtp_h_pending_.find(slot);
    return it == mtp_h_pending_.end() ? kEmpty : it->second;
}

// ── Qwen4 MTP (nextn) block — speculative-decode forward (ADR 0012) ──────
// Reference: qwen4exp.cpp graph_mtp (L582-671). The block is a FULL extra
// layer over the trunk's final wide residual: hnorm(res_hc) + enorm(tok_embd
// of the token at this position) → per-stream [e | h_s] → eh_proj → new
// res_hc → the block's OWN HC attention (full-attn + QSA, its KV slot and
// kpool cell range) + MoE FFN → HC combine → flat res_hc = t_h_nextn →
// nextn hc_head_mix → the SHARED output head → draft logits.
void TransformerExecutor::execute_mtp(const llama_batch& batch, const Tensor& h_in,
                                      Tensor& logits_out, Tensor& h_out)
{
    if (!graph_.qwen4.mtp)
        throw std::runtime_error("execute_mtp: graph has no MTP block");
    if (batch.n_tokens <= 0 || batch.n_tokens != static_cast<int32_t>(batch.tokens.size()))
        throw std::runtime_error("execute_mtp: invalid batch");

    const int32_t layer_idx = mtp_layer_idx();
    const std::string prefix = layer_weight_prefix(layer_idx);  // "blk.<n>."
    const Qwen4Spec& q4 = graph_.qwen4;
    const int64_t n_embd = graph_.embed.n_embd;
    const int64_t hc = q4.hc_count;
    const int64_t hc_dim = hc * n_embd;
    const int64_t n_tokens = batch.n_tokens;
    const float eps = graph_.norm_eps;

    // Batch context for the flash/QSA path (same contract as decode()).
    current_positions_ = batch.positions;
    current_seq_ids_ = batch.seq_ids;
    if (static_cast<int32_t>(current_seq_ids_.size()) != batch.n_tokens) {
        current_seq_ids_.assign(static_cast<size_t>(batch.n_tokens), 0);  // legacy: single stream
    }
    int32_t min_pos = current_positions_.empty() ? 0 : current_positions_[0];
    for (int32_t p : current_positions_) min_pos = std::min(min_pos, p);

    // ── Prologue: hnorm(h) + enorm(tok_embd) → per-stream eh_proj ────────
    const auto* hnorm_w = weight_dispatcher_->get_weight(prefix + "nextn.hnorm");
    const auto* enorm_w = weight_dispatcher_->get_weight(prefix + "nextn.enorm");
    const auto* ehproj_w = weight_dispatcher_->get_weight(prefix + "nextn.eh_proj");
    if (!hnorm_w || !enorm_w || !ehproj_w)
        throw std::runtime_error("qwen4 MTP: " + prefix +
            "nextn.{hnorm,enorm,eh_proj} not loaded");
    if (h_in.shape().dims.size() != 2 || h_in.shape().dims[0] != n_tokens ||
        h_in.shape().dims[1] != hc_dim)
        throw std::runtime_error("qwen4 MTP: h_in must be [n_tokens, hc*n_embd]");

    const float* hnw = static_cast<const float*>(hnorm_w->gpu_tensor.data_ptr());
    const float* h_data = static_cast<const float*>(h_in.data_ptr());

    // Grouped RMSNorm over the wide residual (per (token, stream) over
    // n_embd, gamma stream-major) — the same math as the hc_mix stage norm.
    Tensor h_norm = allocate_scratch({n_tokens, hc_dim});
    float* hn_ptr = static_cast<float*>(h_norm.data_ptr());
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t s = 0; s < hc; ++s) {
            const float* ri = h_data + t * hc_dim + s * n_embd;
            float* ro = hn_ptr + t * hc_dim + s * n_embd;
            double ss = 0.0;
            for (int64_t d = 0; d < n_embd; ++d) ss += static_cast<double>(ri[d]) * ri[d];
            const float rms = 1.0f / std::sqrt(static_cast<float>(ss / n_embd) + eps);
            for (int64_t d = 0; d < n_embd; ++d) ro[d] = ri[d] * rms * hnw[s * n_embd + d];
        }
    }

    // Token embeddings (RAW rows — the reference's get_rows; qwen4's embedding
    // scale is 1.0, so lookup_token_embeddings is the same source the trunk's
    // hc_init sees) + enorm.
    Tensor tok_embd;
    lookup_token_embeddings(batch.tokens, tok_embd);
    Tensor e_norm = allocate_scratch({n_tokens, n_embd});
    const float* eg = static_cast<const float*>(enorm_w->gpu_tensor.data_ptr());
    backend_->dispatch_rms_norm_with_weights(
        static_cast<const float*>(tok_embd.data_ptr()), eg,
        static_cast<float*>(e_norm.data_ptr()), n_tokens, n_embd, eps);

    // Per-stream eh_proj: res_hc[s] = eh_proj @ [e_norm | h_norm_s] (the
    // reference: concat(e_norm, h_norm) → one mul_mat, shared weight, output
    // [n_embd, hc, n_tokens]). One GEMM per stream, written straight into the
    // [hc, n_tokens, n_embd] residual layout.
    Tensor res_hc = allocate_scratch({static_cast<int64_t>(hc) * n_tokens * n_embd});
    float* res_ptr = static_cast<float*>(res_hc.data_ptr());
    Tensor eh_in = allocate_scratch({n_tokens, 2 * n_embd});
    float* ein_ptr = static_cast<float*>(eh_in.data_ptr());
    const float* en_ptr = static_cast<const float*>(e_norm.data_ptr());
    for (int64_t s = 0; s < hc; ++s) {
        for (int64_t t = 0; t < n_tokens; ++t) {
            std::memcpy(ein_ptr + t * 2 * n_embd, en_ptr + t * n_embd,
                        static_cast<size_t>(n_embd) * sizeof(float));
            std::memcpy(ein_ptr + t * 2 * n_embd + n_embd,
                        hn_ptr + t * hc_dim + s * n_embd,
                        static_cast<size_t>(n_embd) * sizeof(float));
        }
        backend_->begin_gpu_scope();
        weight_dispatcher_->dispatch_gemm(prefix + "nextn.eh_proj", ein_ptr,
            res_ptr + static_cast<size_t>(s) * static_cast<size_t>(n_tokens) * n_embd,
            n_tokens, 2 * n_embd, n_embd);
        backend_->end_gpu_scope();
    }
    backend_->synchronize();

    // ── The block itself: HC attn → combine → HC ffn (MoE) → combine ─────
    float* hc_ptr = res_ptr;
    HcMixResult attn_mix = qwen4_hc_mix(layer_idx, hc_ptr, n_tokens, "attn");
    Tensor block_out = allocate_scratch({n_tokens, n_embd});
    qwen4_full_attn(layer_idx, static_cast<const float*>(attn_mix.mixed.data_ptr()),
                    n_tokens, min_pos, static_cast<float*>(block_out.data_ptr()));
    qwen4_hc_combine(hc_ptr, static_cast<const float*>(block_out.data_ptr()),
                     static_cast<const float*>(attn_mix.inject.data_ptr()), n_tokens);

    HcMixResult ffn_mix = qwen4_hc_mix(layer_idx, hc_ptr, n_tokens, "ffn");
    Tensor moe_out = allocate_scratch({n_tokens, n_embd});
    execute_ffn_moe(layer_idx, ffn_mix.mixed, moe_out, /*do_residual=*/false);
    qwen4_hc_combine(hc_ptr, static_cast<const float*>(moe_out.data_ptr()),
                     static_cast<const float*>(ffn_mix.inject.data_ptr()), n_tokens);

    // ── t_h_nextn → nextn head mix → the shared LM head ──────────────────
    h_out = qwen4_hc_flatten(hc_ptr, n_tokens);
    Tensor head_in = qwen4_hc_collapse(hc_ptr, n_tokens,
                                       prefix + "nextn.hc_head_norm",
                                       prefix + "nextn.hc_head_down",
                                       prefix + "nextn.hc_head_up");
    logits_out = project_lm_head(head_in);

    current_positions_.clear();
    current_seq_ids_.clear();
}

Tensor TransformerExecutor::mtp_h_input(const float* rows, int64_t n_rows) {
    const int64_t hc_dim = static_cast<int64_t>(graph_.qwen4.hc_count) *
                           graph_.embed.n_embd;
    if (n_rows <= 0) return allocate_scratch({0, hc_dim});
    Tensor out = allocate_scratch({n_rows, hc_dim});
    float* o = static_cast<float*>(out.data_ptr());
    std::memset(o, 0, static_cast<size_t>(n_rows) * static_cast<size_t>(hc_dim) *
                      sizeof(float));
    if (rows)
        std::memcpy(o, rows, static_cast<size_t>(n_rows) * static_cast<size_t>(hc_dim) *
                                 sizeof(float));
    return out;
}

TransformerExecutor::SpecStateSnapshot TransformerExecutor::snapshot_spec_state(int32_t slot) {
    SpecStateSnapshot s;
    s.slot = slot;
    // Slot-scoped (ADR 0018): copy only the captured slot's column per layer
    // — the verify pass rolls back its own request's state, never another
    // slot's, and the copy stays at one slot's cost (~60 MB, not ×n_slots).
    const size_t n_l = std::max(qwen35_states_.size(), qwen35_conv_tails_.size());
    s.ssm_states.resize(n_l);
    s.ssm_conv_tails.resize(n_l);
    for (size_t l = 0; l < n_l; ++l) {
        if (static_cast<size_t>(slot) < qwen35_states_[l].size())
            s.ssm_states[l] = qwen35_states_[l][static_cast<size_t>(slot)];
        if (static_cast<size_t>(slot) < qwen35_conv_tails_[l].size())
            s.ssm_conv_tails[l] = qwen35_conv_tails_[l][static_cast<size_t>(slot)];
    }
    s.ple_conv_states = qwen4_ple_conv_state_;  // batch-global (single-stream)
    return s;
}

void TransformerExecutor::restore_spec_state(const SpecStateSnapshot& s) {
    const size_t slot = static_cast<size_t>(s.slot);
    for (size_t l = 0; l < s.ssm_states.size(); ++l) {
        if (s.ssm_states[l].empty()) continue;  // the slot had no column yet
        if (qwen35_states_.size() <= l) qwen35_states_.resize(l + 1);
        if (qwen35_states_[l].size() <= slot)
            qwen35_states_[l].resize(slot + 1);
        qwen35_states_[l][slot] = s.ssm_states[l];
    }
    for (size_t l = 0; l < s.ssm_conv_tails.size(); ++l) {
        if (s.ssm_conv_tails[l].empty()) continue;
        if (qwen35_conv_tails_.size() <= l) qwen35_conv_tails_.resize(l + 1);
        if (qwen35_conv_tails_[l].size() <= slot)
            qwen35_conv_tails_[l].resize(slot + 1);
        qwen35_conv_tails_[l][slot] = s.ssm_conv_tails[l];
    }
    qwen4_ple_conv_state_ = s.ple_conv_states;
}

void TransformerExecutor::spec_kpool_rollback(int64_t trunk_cells, int64_t mtp_cells) {
    const int64_t mtp_idx = mtp_layer_idx();
    for (size_t l = 0; l < qwen4_kpool_.size(); ++l) {
        if (!qwen4_kpool_[l]) continue;
        qwen4_kpool_[l]->truncate(static_cast<int64_t>(l) == mtp_idx ? mtp_cells
                                                                     : trunk_cells);
    }
}

// ── Qwen4 (qwen4exp) full layer ─────────────────────────────────────────
void TransformerExecutor::execute_qwen4_layer(
    int32_t layer_idx,
    const Tensor& input,
    Tensor& output)
{
    LOG_DEBUG("Qwen4 layer %d start", layer_idx);
    const std::string prefix = layer_weight_prefix(layer_idx);
    const LayerSpec& layer = layer_spec(layer_idx);
    const Qwen4Spec& q4 = graph_.qwen4;

    const int64_t n_embd = graph_.embed.n_embd;
    const int64_t hc = q4.hc_count;
    const int64_t hc_dim = hc * n_embd;
    const int64_t n_tokens = input.shape().dims[0];
    const float eps = graph_.norm_eps;

    auto sigmoid = [](float x) { return 1.0f / (1.0f + std::expf(-x)); };
    auto silu = [](float x) { return x / (1.0f + std::expf(-x)); };

    // ── HC residual state ───────────────────────────────────────────────
    // Layout: [hc, n_tokens, n_embd] row-major (stream s, token t, dim d
    // at (s*n_tokens + t)*n_embd + d). Layer 0 initializes from the input
    // embedding; each layer reads the PREVIOUS layer's state.
    if (static_cast<int32_t>(qwen4_hc_.size()) < static_cast<int32_t>(n_layers()))
        qwen4_hc_.resize(static_cast<size_t>(n_layers()));

    const std::vector<int32_t>& positions = current_positions_;
    int32_t min_pos = positions.empty() ? 0 : positions[0];
    for (int32_t p : positions) min_pos = std::min(min_pos, p);

    const size_t hc_sz = static_cast<size_t>(hc) * static_cast<size_t>(n_tokens) *
                         static_cast<size_t>(n_embd);
    std::vector<float>& hc_state = qwen4_hc_[static_cast<size_t>(layer_idx)];

    if (layer_idx == 0) {
        // The HC residual is PER-TOKEN and starts fresh on every call: layer 0
        // seeds it from this call's input embeddings (reference: hc_init =
        // repeat(inpL) — each token's streams are copies of its own embedding;
        // nothing persists across calls). The driver frees qwen4_hc_ after every
        // call, so a continuing sequence (decode) MUST re-seed too — the old
        // min_pos==0-only seeding left every decode call running on zeroed
        // state (the token's embedding never entered the residual; only layer
        // 1's PLE injection made it nonzero). Teacher-forced pos-4 logits
        // diverged from the single-shot prefill by max|d|=12.2 because of this.
        hc_state.assign(hc_sz, 0.0f);
        const float* emb = static_cast<const float*>(input.data_ptr());
        for (int64_t s = 0; s < hc; ++s)
            std::memcpy(hc_state.data() + static_cast<size_t>(s) * n_tokens * n_embd,
                        emb, static_cast<size_t>(n_tokens) * n_embd * sizeof(float));
    } else if (hc_state.empty()) {
        hc_state.resize(hc_sz);  // defensive; the prev-layer copy below overwrites
    }
    // For layer > 0 on a continuing sequence: copy from the previous layer's
    // state (which was updated in-place by the previous layer's call).
    const float* hc_in = hc_state.data();
    if (layer_idx > 0) {
        // This layer's HC state starts as a copy of the previous layer's output.
        const auto& prev = qwen4_hc_[static_cast<size_t>(layer_idx - 1)];
        if (prev.size() == hc_sz && !prev.empty()) {
            hc_state = prev;  // copy the previous layer's updated state
        }
        hc_in = hc_state.data();
    }

    // hc_mix / hc_combine are the qwen4_hc_mix / qwen4_hc_combine members
    // (extracted for sharing with execute_mtp — ADR 0012); call sites below.

    // ── PLE (per-layer n-gram hash embeddings) ──────────────────────────
    // For layers in q4.ple_layers: gather engram rows via an n-gram hash,
    // project + gate + dilated conv, add to the HC residual. Runs BEFORE
    // the attention/SSM hc_mix (the reference: res_hc = build_ple(...)).
    const bool is_ple_layer = std::find(q4.ple_layers.begin(), q4.ple_layers.end(),
                                         layer_idx) != q4.ple_layers.end();
    if (is_ple_layer && q4.ple_n_heads > 0) {
        const auto* ple_key_w = weight_dispatcher_->get_weight(prefix + "ple_key");
        const auto* ple_val_w = weight_dispatcher_->get_weight(prefix + "ple_value");
        const auto* ple_nk_w = weight_dispatcher_->get_weight(prefix + "ple_norm_key");
        const auto* ple_nq_w = weight_dispatcher_->get_weight(prefix + "ple_norm_query");
        const auto* ple_nc_w = weight_dispatcher_->get_weight(prefix + "ple_norm_conv");
        const auto* ple_conv_w = weight_dispatcher_->get_weight(prefix + "ple_conv1d");
        if (ple_key_w && ple_val_w && ple_nk_w && ple_nq_w && ple_nc_w && ple_conv_w) {
            // Gather engram rows: hash the n-gram context → row indices →
            // gather from per_layer_token_embd [ple_head_dim, n_rows].
            const auto* engram = weight_dispatcher_->get_weight("per_layer_token_embd");
            if (engram) {
                const int64_t ple_head_dim = q4.ple_head_dim;
                const int64_t n_heads = q4.ple_n_heads;
                const int64_t emb_width = ple_head_dim * n_heads;
                const int64_t per_gram = q4.ple_heads_per_ngram;
                // N-gram hash → engram row indices. mixed = XOR_j(ctx[j]*m[j])
                // over the n-gram window; row = mixed % vocab[h] + offset[h].
                // Heads [0, per_gram) hash the 2-gram, [per_gram, 2*per_gram)
                // the 3-gram, … A missing/EOS predecessor cuts the window
                // (everything at/after it reads EOS); ctx[0] is the token itself.
                std::vector<int32_t> rows(static_cast<size_t>(n_tokens) * static_cast<size_t>(n_heads));
                const int64_t n_gram = q4.ple_ngram_size;
                const int32_t eos = q4.ple_eos_token_id;
                for (int64_t i = 0; i < n_tokens; ++i) {
                    const int32_t seq = (i < static_cast<int64_t>(current_seq_ids_.size()))
                        ? current_seq_ids_[static_cast<size_t>(i)] : 0;
                    const int32_t p = (i < static_cast<int64_t>(positions.size()))
                        ? positions[static_cast<size_t>(i)] : 0;
                    const auto& hist = qwen4_token_hist_[seq];
                    auto tok_at = [&](int64_t pos) -> int64_t {
                        return (pos >= 0 && pos < static_cast<int64_t>(hist.size()))
                            ? static_cast<int64_t>(hist[static_cast<size_t>(pos)]) : -1;
                    };
                    std::vector<int64_t> ctx(static_cast<size_t>(n_gram), eos);
                    ctx[0] = (i < static_cast<int64_t>(current_tokens_.size()))
                        ? static_cast<int64_t>(current_tokens_[static_cast<size_t>(i)]) : 0;
                    bool cut = false;
                    for (int64_t s = 1; s < n_gram; ++s) {
                        const int64_t t = tok_at(p - s);
                        cut = cut || t < 0 || t == eos;
                        ctx[static_cast<size_t>(s)] = cut ? eos : t;
                    }
                    for (int64_t n = 2; n <= n_gram; ++n) {
                        uint64_t mixed = static_cast<uint64_t>(ctx[0]) *
                            static_cast<uint64_t>(q4.ple_layer_multipliers[0]);
                        for (int64_t j = 1; j < n; ++j)
                            mixed ^= static_cast<uint64_t>(ctx[static_cast<size_t>(j)]) *
                                     static_cast<uint64_t>(
                                         q4.ple_layer_multipliers[static_cast<size_t>(j)]);
                        const int64_t base = (n - 2) * per_gram;
                        for (int64_t g = 0; g < per_gram; ++g) {
                            const int64_t h = base + g;
                            if (h >= n_heads) break;
                            rows[static_cast<size_t>(i) * n_heads + h] = static_cast<int32_t>(
                                mixed % static_cast<uint64_t>(
                                    q4.ple_head_vocab_sizes[static_cast<size_t>(h)]) +
                                static_cast<uint64_t>(
                                    q4.ple_head_offsets[static_cast<size_t>(h)]));
                        }
                    }
                }
                // Gather: emb [n_tokens, emb_width].
                Tensor emb_t = allocate_scratch({n_tokens, emb_width});
                float* emb_ptr = static_cast<float*>(emb_t.data_ptr());
                // Owns the raw-bytes gather below (a temporary's .data() would
                // dangle the moment the statement ended).
                std::vector<float> engram_rows;
                if (engram->gpu_tensor.device_type() != DeviceType::UNKNOWN) {
                    // FP32-resident (synthetic/test path).
                    const float* table = static_cast<const float*>(engram->gpu_tensor.data_ptr());
                    const int64_t n_rows = engram->shape.dims.size() >= 2 ? engram->shape.dims[1] : 0;
                    for (int64_t t = 0; t < n_tokens; ++t) {
                        for (int64_t h = 0; h < n_heads; ++h) {
                            const int32_t row = rows[static_cast<size_t>(t) * n_heads + h];
                            if (row >= 0 && row < n_rows) {
                                std::memcpy(emb_ptr + t * emb_width + h * ple_head_dim,
                                            table + static_cast<size_t>(row) * ple_head_dim,
                                            static_cast<size_t>(ple_head_dim) * sizeof(float));
                            }
                        }
                    }
                } else if (engram->raw_gpu_tensor) {
                    // Raw-bytes (real model): dequant ONLY this batch's gathered
                    // rows — the disk-resident engram policy (plan/ADR: the
                    // 11 GiB table stays mmap'd, never materialized; the
                    // gather reads rows on demand from the page cache). The
                    // result is bound to engram_rows, which outlives every
                    // emb_ptr use below (the old `.data()` on the returned
                    // temporary dangled — use-after-free).
                    std::vector<int64_t> rows64(rows.begin(), rows.end());
                    engram_rows = weight_dispatcher_->dequant_rows(
                        "per_layer_token_embd", rows64);
                    emb_ptr = engram_rows.data();
                } else {
                    throw std::runtime_error(
                        "qwen4 PLE: per_layer_token_embd is neither FP32-resident "
                        "nor raw-bytes — cannot gather");
                }

                // key = ple_key @ emb → [n_tokens, hc_dim]
                Tensor key_t = allocate_scratch({n_tokens, hc_dim});
                float* key_ptr = static_cast<float*>(key_t.data_ptr());
                backend_->begin_gpu_scope();
                weight_dispatcher_->dispatch_gemm(prefix + "ple_key",
                                                  emb_ptr, key_ptr, n_tokens, emb_width, hc_dim);
                backend_->end_gpu_scope();
                backend_->synchronize();

                // value = ple_value @ emb → [n_tokens, n_embd]
                Tensor val_t = allocate_scratch({n_tokens, n_embd});
                float* val_ptr = static_cast<float*>(val_t.data_ptr());
                backend_->begin_gpu_scope();
                weight_dispatcher_->dispatch_gemm(prefix + "ple_value",
                                                  emb_ptr, val_ptr, n_tokens, emb_width, n_embd);
                backend_->end_gpu_scope();
                backend_->synchronize();

                // Grouped RMSNorm on key (per stream, [n_embd] wide, gamma [hc_dim]).
                const float* nk_w = static_cast<const float*>(ple_nk_w->gpu_tensor.data_ptr());
                Tensor key_n = allocate_scratch({n_tokens, hc_dim});
                float* kn_ptr = static_cast<float*>(key_n.data_ptr());
                for (int64_t t = 0; t < n_tokens; ++t)
                    for (int64_t s = 0; s < hc; ++s) {
                        const float* ri = key_ptr + t * hc_dim + s * n_embd;
                        float* ro = kn_ptr + t * hc_dim + s * n_embd;
                        double ss = 0.0;
                        for (int64_t d = 0; d < n_embd; ++d) ss += static_cast<double>(ri[d]) * ri[d];
                        const float rms = 1.0f / std::sqrt(static_cast<float>(ss / n_embd) + eps);
                        for (int64_t d = 0; d < n_embd; ++d) ro[d] = ri[d] * rms * nk_w[s * n_embd + d];
                    }

                // query = grouped_norm(hidden, ple_norm_query); hidden = the HC
                // residual (per-stream). Reshape hc_in [hc, n_tokens, n_embd] to
                // the [n_tokens, hc_dim] layout the grouped norm reads.
                const int64_t ple_idx = static_cast<int64_t>(
                    std::find(q4.ple_layers.begin(), q4.ple_layers.end(), layer_idx) -
                    q4.ple_layers.begin());
                auto grouped_norm = [&](const float* in, const float* gamma, float* out) {
                    for (int64_t t = 0; t < n_tokens; ++t)
                        for (int64_t s = 0; s < hc; ++s) {
                            const float* ri = in + t * hc_dim + s * n_embd;
                            float* ro = out + t * hc_dim + s * n_embd;
                            double ss = 0.0;
                            for (int64_t d = 0; d < n_embd; ++d)
                                ss += static_cast<double>(ri[d]) * ri[d];
                            const float rms = 1.0f / std::sqrt(static_cast<float>(ss / n_embd) + eps);
                            for (int64_t d = 0; d < n_embd; ++d)
                                ro[d] = ri[d] * rms * gamma[s * n_embd + d];
                        }
                };
                Tensor hidden_t = allocate_scratch({n_tokens, hc_dim});
                float* hid_ptr = static_cast<float*>(hidden_t.data_ptr());
                for (int64_t t = 0; t < n_tokens; ++t)
                    for (int64_t s = 0; s < hc; ++s)
                        std::memcpy(hid_ptr + t * hc_dim + s * n_embd,
                                    hc_in + (s * n_tokens + t) * n_embd,
                                    static_cast<size_t>(n_embd) * sizeof(float));
                Tensor query_t = allocate_scratch({n_tokens, hc_dim});
                float* q_ptr2 = static_cast<float*>(query_t.data_ptr());
                grouped_norm(hid_ptr,
                             static_cast<const float*>(ple_nq_w->gpu_tensor.data_ptr()),
                             q_ptr2);

                // Per-stream signed-sqrt sigmoid gate: s[s,t] = sum_d
                // key[s,t,d]*query[s,t,d] / sqrt(n_embd); gate = sigmoid(sgn(s)
                // * sqrt(|s|)). gated[d,s,t] = value[t,d] * gate[s,t] (the value
                // broadcasts across the hc streams).
                const float inv_sqrt_embd = 1.0f / std::sqrt(static_cast<float>(n_embd));
                Tensor gated_t = allocate_scratch({n_tokens, hc_dim});
                float* gated_ptr = static_cast<float*>(gated_t.data_ptr());
                for (int64_t t = 0; t < n_tokens; ++t)
                    for (int64_t s = 0; s < hc; ++s) {
                        double dot = 0.0;
                        for (int64_t d = 0; d < n_embd; ++d)
                            dot += static_cast<double>(kn_ptr[t * hc_dim + s * n_embd + d]) *
                                   q_ptr2[t * hc_dim + s * n_embd + d];
                        const float sv = static_cast<float>(dot) * inv_sqrt_embd;
                        const float mag = std::sqrt(std::max(std::abs(sv), 1e-6f));
                        const float g = sigmoid(std::signbit(sv) ? -mag : mag);
                        for (int64_t d = 0; d < n_embd; ++d)
                            gated_ptr[t * hc_dim + s * n_embd + d] = val_ptr[t * n_embd + d] * g;
                    }

                // Dilated depthwise causal conv + SiLU over the grouped-normed
                // gated value: out[t] = sum_k w[k] * normed[t-(K-1-k)*dilation]
                // (dilation = ngram_size), read from a rolling history of
                // (K-1)*dilation rows (qwen4_ple_conv_state_, reset on new seq).
                const int64_t kern = q4.ple_conv_kernel;
                const int64_t dil = n_gram;
                const int64_t hist_rows = (kern - 1) * dil;
                if (static_cast<int32_t>(qwen4_ple_conv_state_.size()) <
                    static_cast<int32_t>(q4.ple_layers.size()))
                    qwen4_ple_conv_state_.resize(q4.ple_layers.size());
                std::vector<float>& cstate =
                    qwen4_ple_conv_state_[static_cast<size_t>(ple_idx)];
                const size_t cstate_sz =
                    static_cast<size_t>(hist_rows) * static_cast<size_t>(hc_dim);
                if (min_pos == 0 || cstate.empty()) cstate.assign(cstate_sz, 0.0f);

                Tensor normed_t = allocate_scratch({n_tokens, hc_dim});
                float* normed_ptr = static_cast<float*>(normed_t.data_ptr());
                grouped_norm(gated_ptr,
                             static_cast<const float*>(ple_nc_w->gpu_tensor.data_ptr()),
                             normed_ptr);

                // ple_conv1d is [kern, hc_dim] innermost-first: tap k, channel c
                // at cw[k + c*kern].
                const float* cw = static_cast<const float*>(ple_conv_w->gpu_tensor.data_ptr());
                Tensor conv_out_t = allocate_scratch({n_tokens, hc_dim});
                float* conv_out_ptr = static_cast<float*>(conv_out_t.data_ptr());
                for (int64_t t = 0; t < n_tokens; ++t) {
                    const float* nrow = normed_ptr + t * hc_dim;
                    float* crow = conv_out_ptr + t * hc_dim;
                    for (int64_t c = 0; c < hc_dim; ++c) {
                        float acc = 0.0f;
                        for (int64_t k = 0; k < kern; ++k) {
                            // Tap k reads (K-1-k)*dil back. The state holds
                            // positions [t-hist_rows, t-1]; position
                            // t-(K-1-k)*dil sits at state row k*dil (k=K-1 is the
                            // current row, read from nrow). Early tokens read the
                            // zero-padded state.
                            const float src = (k == kern - 1)
                                ? nrow[c]
                                : cstate[static_cast<size_t>(k * dil) * hc_dim + c];
                            acc += cw[k + c * kern] * src;
                        }
                        crow[c] = silu(acc);
                    }
                    // Shift the rolling history: drop the oldest row, append nrow.
                    if (hist_rows > 0) {
                        std::memmove(cstate.data(), cstate.data() + hc_dim,
                                     static_cast<size_t>(hist_rows - 1) * hc_dim * sizeof(float));
                        std::memcpy(cstate.data() + static_cast<size_t>(hist_rows - 1) * hc_dim,
                                    nrow, static_cast<size_t>(hc_dim) * sizeof(float));
                    }
                }

                // Add (gated + conv_out) to the HC residual (the reference
                // returns hidden + gated + conv_out).
                for (int64_t t = 0; t < n_tokens; ++t)
                    for (int64_t s = 0; s < hc; ++s) {
                        float* stream = hc_state.data() + (s * n_tokens + t) * n_embd;
                        const float* g_row = gated_ptr + t * hc_dim + s * n_embd;
                        const float* c_row = conv_out_ptr + t * hc_dim + s * n_embd;
                        for (int64_t d = 0; d < n_embd; ++d)
                            stream[d] += g_row[d] + c_row[d];
                    }
            }
        }
    }

    // ── Attention / SSM sublayer ────────────────────────────────────────
    HcMixResult attn_mix = qwen4_hc_mix(layer_idx, hc_in, n_tokens, "attn");
    const float* cur_ptr = static_cast<const float*>(attn_mix.mixed.data_ptr());
    const float* attn_inject = static_cast<const float*>(attn_mix.inject.data_ptr());

    Tensor block_out = allocate_scratch({n_tokens, n_embd});
    float* block_ptr = static_cast<float*>(block_out.data_ptr());

    if (layer.attn.kind == AttentionSpec::Kind::Qwen4Recr) {
        // SSM: gated delta-net with SIGMOID output gate (vs qwen35's silu).
        // Tensor names from the real GGUF: attn_qkv_gate [n_embd, 12288]
        // (fused qkv 8192 + z 4096), ssm_beta_alpha [n_embd, 64] (fused
        // beta 32 + alpha 32), ssm_conv1d [4, 8192], ssm_a [32],
        // ssm_dt.bias [32], ssm_norm [128], ssm_out [4096, 2048].
        const int64_t n_k_heads = layer.attn.recr_k_heads;   // ssm_group_count
        const int64_t n_v_heads = layer.attn.recr_v_heads;   // ssm_time_step_rank
        const int64_t hd = layer.attn.recr_head_dim;          // ssm_state_size
        const int64_t conv_k = layer.attn.recr_conv_k;        // ssm_conv_kernel
        const int64_t key_dim = n_k_heads * hd;
        const int64_t value_dim = n_v_heads * hd;
        const int64_t conv_channels = key_dim * 2 + value_dim;

        const auto* wqkvz = weight_dispatcher_->get_weight(prefix + "attn_qkv_gate");
        const auto* wba = weight_dispatcher_->get_weight(prefix + "ssm_beta_alpha");
        const auto* wconv = weight_dispatcher_->get_weight(prefix + "ssm_conv1d");
        const auto* wdt = weight_dispatcher_->get_weight(prefix + "ssm_dt.bias");
        const auto* wa = weight_dispatcher_->get_weight(prefix + "ssm_a");
        const auto* wonrm = weight_dispatcher_->get_weight(prefix + "ssm_norm");
        const auto* wo = weight_dispatcher_->get_weight(prefix + "ssm_out");
        if (!wqkvz || !wba || !wconv || !wdt || !wa || !wonrm || !wo)
            throw std::runtime_error("qwen4 SSM weights not loaded for layer " +
                std::to_string(layer_idx));

        // Fused qkv+z GEMM: [n_tokens, n_embd] @ [n_embd, 12288] → [n_tokens, 12288]
        // Split: qkv = first conv_channels(8192), z = last value_dim(4096).
        const int64_t qkvz_dim = conv_channels + value_dim;  // 12288
        Tensor qkvz = allocate_scratch({n_tokens, qkvz_dim});
        float* qkvz_ptr = static_cast<float*>(qkvz.data_ptr());
        // Fused beta+alpha GEMM: [n_tokens, n_embd] @ [n_embd, 2*n_v_heads] → split
        Tensor ba = allocate_scratch({n_tokens, 2 * n_v_heads});
        float* ba_ptr = static_cast<float*>(ba.data_ptr());
        backend_->begin_gpu_scope();
        weight_dispatcher_->dispatch_gemm(prefix + "attn_qkv_gate", cur_ptr,
                                          qkvz_ptr, n_tokens, n_embd, qkvz_dim);
        weight_dispatcher_->dispatch_gemm(prefix + "ssm_beta_alpha", cur_ptr,
                                          ba_ptr, n_tokens, n_embd, 2 * n_v_heads);
        backend_->end_gpu_scope();
        backend_->synchronize();

        // gate = softplus(alpha + dt_bias) * ssm_a; beta = sigmoid(raw_beta).
        const float* A_w = static_cast<const float*>(wa->gpu_tensor.data_ptr());
        const float* dtb = static_cast<const float*>(wdt->gpu_tensor.data_ptr());
        auto softplus = [](float x) { return x > 20.0f ? x : std::log1pf(std::expf(x)); };
        std::vector<float> gates_tok(static_cast<size_t>(n_tokens) * static_cast<size_t>(n_v_heads));
        std::vector<float> betas_tok(static_cast<size_t>(n_tokens) * static_cast<size_t>(n_v_heads));
        for (int64_t t = 0; t < n_tokens; ++t) {
            for (int64_t h = 0; h < n_v_heads; ++h) {
                // ba layout: [beta(0..n_v-1) | alpha(n_v..2n_v-1)] per row
                const float alpha_raw = ba_ptr[t * 2 * n_v_heads + n_v_heads + h];
                const float beta_raw = ba_ptr[t * 2 * n_v_heads + h];
                gates_tok[t * n_v_heads + h] = A_w[h] * softplus(alpha_raw + dtb[h]);
                betas_tok[t * n_v_heads + h] = sigmoid(beta_raw);
            }
        }

        // Causal depthwise conv1d + SiLU over the qkv buffer.
        const float* conv_w = static_cast<const float*>(wconv->gpu_tensor.data_ptr());
        // Persistent conv tail state (qwen35_conv_tails_ is [layer][slot] —
        // ADR 0018). qwen4 stays single-stream (the QSA path throws loudly on
        // multi-slot batches), so index the state by the batch's seq — the
        // active request's slot, which spec rounds also run at (possibly
        // non-zero); every row of a single-stream batch carries the same seq.
        if (static_cast<int32_t>(qwen35_conv_tails_.size()) < static_cast<int32_t>(n_layers()))
            qwen35_conv_tails_.resize(static_cast<size_t>(n_layers()));
        std::vector<std::vector<float>>& tail_slots =
            qwen35_conv_tails_[static_cast<size_t>(layer_idx)];
        const size_t tail_sz = static_cast<size_t>(conv_k - 1) * static_cast<size_t>(conv_channels);
        const int32_t state_seq =
            (!current_seq_ids_.empty() && current_seq_ids_[0] >= 0)
                ? current_seq_ids_[0] : 0;
        if (tail_slots.size() <= static_cast<size_t>(state_seq))
            tail_slots.resize(static_cast<size_t>(state_seq) + 1);
        if (min_pos == 0 || tail_slots[static_cast<size_t>(state_seq)].empty())
            tail_slots[static_cast<size_t>(state_seq)].assign(tail_sz, 0.0f);
        float* tail = tail_slots[static_cast<size_t>(state_seq)].data();

        Tensor qconv = allocate_scratch({n_tokens * key_dim});
        Tensor kconv = allocate_scratch({n_tokens * key_dim});
        Tensor vconv = allocate_scratch({n_tokens * value_dim});
        float* qconv_ptr = static_cast<float*>(qconv.data_ptr());
        float* kconv_ptr = static_cast<float*>(kconv.data_ptr());
        float* vconv_ptr = static_cast<float*>(vconv.data_ptr());
        for (int64_t t = 0; t < n_tokens; ++t) {
            const float* pre = qkvz_ptr + t * qkvz_dim;
            float* q_dst = qconv_ptr + t * key_dim;
            float* k_dst = kconv_ptr + t * key_dim;
            float* v_dst = vconv_ptr + t * value_dim;
            for (int64_t c = 0; c < conv_channels; ++c) {
                float acc = 0.0f;
                for (int64_t j = 0; j < conv_k; ++j) {
                    const float rowj = (j < conv_k - 1) ? tail[j * conv_channels + c] : pre[c];
                    acc += conv_w[j + c * conv_k] * rowj;
                }
                acc = silu(acc);
                if (c < key_dim) q_dst[c] = acc;
                else if (c < 2 * key_dim) k_dst[c - key_dim] = acc;
                else v_dst[c - 2 * key_dim] = acc;
            }
            // Shift tail.
            for (int64_t j = 0; j < conv_k - 2; ++j)
                for (int64_t c = 0; c < conv_channels; ++c)
                    tail[j * conv_channels + c] = tail[(j + 1) * conv_channels + c];
            for (int64_t c = 0; c < conv_channels; ++c)
                tail[(conv_k - 2) * conv_channels + c] = pre[c];
        }

        // L2-norm q/k per head.
        auto l2_norm_rows = [eps, hd](float* buf, int64_t n_heads, int64_t nt) {
            for (int64_t r = 0; r < nt * n_heads; ++r) {
                float* row = buf + r * hd;
                double s = 0.0;
                for (int64_t i = 0; i < hd; ++i) s += static_cast<double>(row[i]) * row[i];
                const float norm = std::sqrt(static_cast<float>(s) + eps);
                for (int64_t i = 0; i < hd; ++i) row[i] /= norm;
            }
        };
        l2_norm_rows(qconv_ptr, n_k_heads, n_tokens);
        l2_norm_rows(kconv_ptr, n_k_heads, n_tokens);

        const float q_scale = 1.0f / std::sqrt(static_cast<float>(hd));
        // Persistent SSM state (qwen35_states_ is [layer][slot] — ADR 0018;
        // same single-stream seq indexing as the conv tails above).
        if (static_cast<int32_t>(qwen35_states_.size()) < static_cast<int32_t>(n_layers()))
            qwen35_states_.resize(static_cast<size_t>(n_layers()));
        std::vector<std::vector<float>>& ssm_slots =
            qwen35_states_[static_cast<size_t>(layer_idx)];
        const size_t s_sz = static_cast<size_t>(n_v_heads) * hd * hd;
        if (ssm_slots.size() <= static_cast<size_t>(state_seq))
            ssm_slots.resize(static_cast<size_t>(state_seq) + 1);
        if (min_pos == 0 || ssm_slots[static_cast<size_t>(state_seq)].empty())
            ssm_slots[static_cast<size_t>(state_seq)].assign(s_sz, 0.0f);
        std::vector<float>& S = ssm_slots[static_cast<size_t>(state_seq)];

        Tensor attn_out = allocate_scratch({n_tokens, value_dim});
        float* ao_ptr = static_cast<float*>(attn_out.data_ptr());
        std::vector<float> q_tmp(static_cast<size_t>(hd));
        std::vector<float> k_tmp(static_cast<size_t>(hd));
        std::vector<double> sk_acc(static_cast<size_t>(hd));

        for (int64_t t = 0; t < n_tokens; ++t) {
            const float* q_t = qconv_ptr + t * key_dim;
            const float* k_t = kconv_ptr + t * key_dim;
            const float* v_t = vconv_ptr + t * value_dim;
            float* orow = ao_ptr + t * value_dim;
            const float* beta_t = betas_tok.data() + t * n_v_heads;
            const float* gate_t = gates_tok.data() + t * n_v_heads;
            for (int64_t h = 0; h < n_v_heads; ++h) {
                // v-head h reads k-head h % n_k_heads — the MODULO sharing the
                // reference's gated-delta-net op uses (ggml ops.cpp:
                // iq1 = iv1 % neq1; verified against upstream d4adfb478, whose
                // real-model output is coherent and tekom's division mapping
                // (h / k_rep) was not — the qwen35 smoke pin masked it).
                const int64_t kh = h % n_k_heads;
                for (int64_t i = 0; i < hd; ++i) {
                    q_tmp[i] = q_t[kh * hd + i] * q_scale;
                    k_tmp[i] = k_t[kh * hd + i];
                }
                const float b = beta_t[h], g = gate_t[h];
                const float decay = std::exp(g);
                float* Sh = S.data() + static_cast<size_t>(h) * hd * hd;
                for (int64_t i = 0; i < hd; ++i)
                    for (int64_t j = 0; j < hd; ++j) Sh[i * hd + j] *= decay;
                for (int64_t j = 0; j < hd; ++j) {
                    double acc = 0.0;
                    for (int64_t i = 0; i < hd; ++i)
                        acc += static_cast<double>(Sh[i * hd + j]) * k_tmp[i];
                    sk_acc[j] = acc;
                }
                for (int64_t j = 0; j < hd; ++j) {
                    const float d_j = (v_t[h * hd + j] - static_cast<float>(sk_acc[j])) * b;
                    for (int64_t i = 0; i < hd; ++i) Sh[i * hd + j] += k_tmp[i] * d_j;
                }
                for (int64_t j = 0; j < hd; ++j) {
                    double acc = 0.0;
                    for (int64_t i = 0; i < hd; ++i)
                        acc += static_cast<double>(Sh[i * hd + j]) * q_tmp[i];
                    orow[h * hd + j] = static_cast<float>(acc);
                }
            }
            // SSM output gate: RMS-norm + SIGMOID gate (the one difference
            // from qwen35's silu). z comes from the fused qkv+z buffer.
            const float* onrm = static_cast<const float*>(wonrm->gpu_tensor.data_ptr());
            const float* z_t = qkvz_ptr + t * qkvz_dim + conv_channels;  // z = last value_dim
            for (int64_t h = 0; h < n_v_heads; ++h) {
                double ss = 0.0;
                for (int64_t i = 0; i < hd; ++i) {
                    const float o = orow[h * hd + i];
                    ss += static_cast<double>(o) * o;
                }
                const float rms = 1.0f / std::sqrt(static_cast<float>(ss / hd) + eps);
                for (int64_t i = 0; i < hd; ++i) {
                    const float o = orow[h * hd + i] * rms * onrm[i];
                    orow[h * hd + i] = o * sigmoid(z_t[h * hd + i]);  // SIGMOID, not silu
                }
            }
        }

        // O projection.
        backend_->begin_gpu_scope();
        weight_dispatcher_->dispatch_gemm(prefix + "ssm_out",
                                          static_cast<const float*>(attn_out.data_ptr()),
                                          block_ptr, n_tokens, value_dim, n_embd);
        backend_->end_gpu_scope();
        backend_->synchronize();
    } else {
        // Full attention: fused Q+gate, QK norm, MRoPE, output gate, O proj —
        // the qwen4_full_attn member (shared with execute_mtp, ADR 0012).
        qwen4_full_attn(layer_idx, cur_ptr, n_tokens, min_pos, block_ptr);
    }

    // hc_combine for the attention/SSM output.
    qwen4_hc_combine(hc_state.data(), block_ptr, attn_inject, n_tokens);

    // ── MoE sublayer ────────────────────────────────────────────────────
    HcMixResult ffn_mix = qwen4_hc_mix(layer_idx, hc_state.data(), n_tokens, "ffn");
    const float* ffn_cur = static_cast<const float*>(ffn_mix.mixed.data_ptr());
    const float* ffn_inject = static_cast<const float*>(ffn_mix.inject.data_ptr());

    // MoE: reuse execute_ffn_moe (routed experts + shared). Qwen4's shared
    // expert sigmoid gate (ffn_gate_inp_shexp) IS applied — inside
    // execute_ffn_moe's graph_.qwen4.active branch.
    Tensor moe_out = allocate_scratch({n_tokens, n_embd});
    execute_ffn_moe(layer_idx, ffn_mix.mixed, moe_out, /*do_residual=*/false);

    qwen4_hc_combine(hc_state.data(),
                     static_cast<const float*>(moe_out.data_ptr()), ffn_inject, n_tokens);

    // Write the HC-mixed result (stream 0 mean) to output for the next layer.
    // The final hc_mix (output norm) + LM head is done by the driver.
    float* out_ptr = static_cast<float*>(output.data_ptr());
    // The "output" of the layer for the driver is the HC state. But output is
    // [n_tokens, n_embd]. Write the mean of all streams as a proxy (the driver
    // will use qwen4_hc_ for the final norm). For now, write stream 0.
    std::memcpy(out_ptr, hc_state.data(),
                static_cast<size_t>(n_tokens) * n_embd * sizeof(float));

    LOG_DEBUG("Qwen4 layer %d complete", layer_idx);
}

// ── QSA (qwen4 sparse attention): indexer + selection ────────────────────
// Reference: qwen4exp.cpp build_qsa_sel + ggml_lightning_indexer (semantics
// confirmed in .plan.md step 0; the selection math lives in qsa_selection.cpp,
// ADR 0009 for the cache). Single stream: one cell pushed per token, in
// sequence order; the mask covers the staged kv range [0, first_cell + n_tokens).

Tensor TransformerExecutor::qsa_select(int32_t layer_idx, const float* cur_ptr,
                                       int64_t n_tokens, int32_t min_pos,
                                       std::vector<int32_t>* sel_out) {
    const LayerSpec& layer = layer_spec(layer_idx);
    const Qwen4Spec& q4 = graph_.qwen4;
    const std::string prefix = layer_weight_prefix(layer_idx);
    const int64_t n_embd = graph_.embed.n_embd;
    const int64_t n_idx_h = q4.indexer_head_count;
    const int64_t idx_dim = q4.indexer_key_length;
    const int64_t kpool = layer.attn.qsa_compress;
    const int64_t n_rot = layer.rope.n_rot;

    if (n_idx_h <= 0 || idx_dim <= 0 || kpool <= 0) {
        throw std::runtime_error("qwen4 QSA layer " + std::to_string(layer_idx) +
            ": indexer/kpool spec incomplete (head_count=" + std::to_string(n_idx_h) +
            ", key_length=" + std::to_string(idx_dim) + ", compress=" +
            std::to_string(kpool) + ")");
    }

    if (sel_out && n_tokens != 1) {
        throw std::runtime_error("qsa_select: sel_out requires a single query token"
            " (the gather path is decode-only)");
    }

    // Per-layer k-pool state (ADR 0009); a new sequence resets it, like the
    // HC/SSM states.
    // The MTP block (layer_idx == n_layers()) gets its own kpool slot.
    const size_t kpool_need = std::max<size_t>(
        static_cast<size_t>(n_layers()), static_cast<size_t>(layer_idx) + 1);
    if (qwen4_kpool_.size() < kpool_need) qwen4_kpool_.resize(kpool_need);
    if (!qwen4_kpool_[static_cast<size_t>(layer_idx)])
        qwen4_kpool_[static_cast<size_t>(layer_idx)] = std::make_unique<KpoolCache>(
            static_cast<int32_t>(kpool), static_cast<int32_t>(idx_dim));
    KpoolCache& cache = *qwen4_kpool_[static_cast<size_t>(layer_idx)];
    if (min_pos == 0) cache.reset();

    const auto* k_proj = weight_dispatcher_->get_weight(prefix + "indexer.k_proj");
    const auto* q_proj = weight_dispatcher_->get_weight(prefix + "indexer.q_proj");
    const auto* k_norm_w = weight_dispatcher_->get_weight(prefix + "indexer.k_norm");
    const auto* q_norm_w = weight_dispatcher_->get_weight(prefix + "indexer.q_norm");
    if (!k_proj || !q_proj || !k_norm_w || !q_norm_w) {
        throw std::runtime_error("qwen4 QSA indexer weights not loaded for layer " +
            std::to_string(layer_idx));
    }
    const float* k_gamma = static_cast<const float*>(k_norm_w->gpu_tensor.data_ptr());
    const float* q_gamma = static_cast<const float*>(q_norm_w->gpu_tensor.data_ptr());

    // Raw indexer keys + indexer queries from the block input (the same `cur`
    // the attention q/k/v project from). One island, then the host-side norm/
    // rotation/pooling below reads both buffers.
    Tensor k_raw = allocate_scratch({n_tokens, idx_dim});
    Tensor q_idx = allocate_scratch({n_tokens, n_idx_h * idx_dim});
    float* k_raw_ptr = static_cast<float*>(k_raw.data_ptr());
    float* q_idx_ptr = static_cast<float*>(q_idx.data_ptr());
    backend_->begin_gpu_scope();
    weight_dispatcher_->dispatch_gemm(prefix + "indexer.k_proj", cur_ptr, k_raw_ptr,
                                      n_tokens, n_embd, idx_dim);
    weight_dispatcher_->dispatch_gemm(prefix + "indexer.q_proj", cur_ptr, q_idx_ptr,
                                      n_tokens, n_embd, n_idx_h * idx_dim);
    // Indexer-query RMS norm: per (token, head) row over idx_dim with the
    // shared gamma — the same batched kernel apply_qk_norm runs for attn q/k.
    backend_->dispatch_rms_norm_with_weights(q_idx_ptr, q_gamma, q_idx_ptr,
                                             n_tokens * n_idx_h, idx_dim);
    backend_->end_gpu_scope();
    backend_->synchronize();

    // NeoX-paired MRoPE over the first n_rot dims — the same text collapse
    // apply_rope runs for the attention q/k (freqs from the layer's rope spec).
    if (n_rot % 2 != 0 || n_rot > idx_dim) {
        throw std::runtime_error("qwen4 QSA layer " + std::to_string(layer_idx) +
            ": rope.n_rot (" + std::to_string(n_rot) + ") must be even and <= indexer_key_length");
    }
    std::vector<float> freqs(static_cast<size_t>(n_rot / 2));
    for (int64_t d = 0; d < n_rot / 2; ++d) {
        freqs[static_cast<size_t>(d)] =
            std::pow(layer.rope.base,
                     -2.0f * static_cast<float>(d) / static_cast<float>(n_rot)) *
            layer.rope.scale;
    }
    auto rotate_row = [&freqs, n_rot](float* row, float pos) {
        for (int64_t d = 0; d < n_rot / 2; ++d) {
            const float angle = pos * freqs[static_cast<size_t>(d)];
            const float cos_val = std::cos(angle);
            const float sin_val = std::sin(angle);
            const float x0 = row[d];
            const float x1 = row[d + n_rot / 2];
            row[d] = x0 * cos_val - x1 * sin_val;
            row[d + n_rot / 2] = x1 * cos_val + x0 * sin_val;
        }
    };

    const std::vector<int32_t>& positions = current_positions_;
    // Rotate the indexer queries at their own token positions.
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t h = 0; h < n_idx_h; ++h) {
            rotate_row(q_idx_ptr + static_cast<size_t>(t) * static_cast<size_t>(n_idx_h) *
                                       static_cast<size_t>(idx_dim) +
                           static_cast<size_t>(h) * static_cast<size_t>(idx_dim),
                       static_cast<float>(positions[static_cast<size_t>(t)]));
        }
    }

    // Push the raw keys (unrotated — pooling precedes norm and rotation, the
    // reference's order); collect each completed block's mean for one batched
    // RMS dispatch, then rotate + store. The head position comes from the
    // cache's staging, so a block completing across a ubatch boundary still
    // rotates to its FIRST member's position.
    const int64_t first_cell = cache.n_cells();
    std::vector<float> mean_buf(static_cast<size_t>(idx_dim));
    std::vector<float> done_means;
    std::vector<int32_t> done_heads;
    std::vector<int64_t> done_ids;
    for (int64_t t = 0; t < n_tokens; ++t) {
        int32_t head_pos = 0;
        const int64_t done = cache.push_raw_key(
            k_raw_ptr + static_cast<size_t>(t) * static_cast<size_t>(idx_dim),
            positions[static_cast<size_t>(t)], mean_buf.data(), &head_pos);
        if (done < 0) continue;
        done_means.insert(done_means.end(), mean_buf.begin(), mean_buf.end());
        done_heads.push_back(head_pos);
        done_ids.push_back(done);
    }
    if (!done_means.empty()) {
        const int64_t n_done = static_cast<int64_t>(done_ids.size());
        backend_->dispatch_rms_norm_with_weights(done_means.data(), k_gamma,
                                                 done_means.data(), n_done, idx_dim);
        for (int64_t i = 0; i < n_done; ++i) {
            float* row = done_means.data() + static_cast<size_t>(i) * static_cast<size_t>(idx_dim);
            rotate_row(row, static_cast<float>(done_heads[static_cast<size_t>(i)]));
            cache.set_pooled(done_ids[static_cast<size_t>(i)], row);
        }
    }

    // Gather the pooled keys contiguously, score, and build the keep mask.
    const int64_t n_pool = cache.n_pooled();
    const int64_t n_kv = first_cell + n_tokens;
    Tensor mask_t = allocate_scratch({n_tokens, n_kv});
    float* mask_ptr = static_cast<float*>(mask_t.data_ptr());
    if (n_pool > 0) {
        Tensor pooled_t = allocate_scratch({n_pool, idx_dim});
        float* pooled_ptr = static_cast<float*>(pooled_t.data_ptr());
        for (int64_t pp = 0; pp < n_pool; ++pp) {
            const float* row = cache.pooled_key(pp);
            std::memcpy(pooled_ptr + static_cast<size_t>(pp) * static_cast<size_t>(idx_dim),
                        row, static_cast<size_t>(idx_dim) * sizeof(float));
        }
        Tensor scores_t = allocate_scratch({n_pool, n_tokens});
        float* scores_ptr = static_cast<float*>(scores_t.data_ptr());
        qsa_lightning_scores(q_idx_ptr, pooled_ptr, n_tokens, n_idx_h, idx_dim,
                             n_pool, scores_ptr);
        qsa_build_mask(first_cell, n_tokens, n_kv, kpool, q4.indexer_top_k, n_pool,
                       scores_ptr, mask_ptr);
        if (sel_out)
            qsa_build_sel(first_cell, n_kv, kpool, q4.indexer_top_k, n_pool,
                          scores_ptr, sel_out);
    } else {
        // No complete block yet (first tokens of a sequence): tail-only mask.
        qsa_build_mask(first_cell, n_tokens, n_kv, kpool, q4.indexer_top_k, 0,
                       nullptr, mask_ptr);
        if (sel_out)
            qsa_build_sel(first_cell, n_kv, kpool, q4.indexer_top_k, 0, nullptr,
                          sel_out);
    }
    return mask_t;
}

} // namespace tekom
