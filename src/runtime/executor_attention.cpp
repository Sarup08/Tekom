// Split from transformer_executor.cpp (QSA task #8, .plan.md 2026-12-05) —
// attention (Q/K/V projection, rope, flash/MLA attention) concern of the executor. Mechanical move, no behavior change;
// every function here is a member declared in transformer_executor.h.
#include "tekom/runtime/transformer_executor.h"
#include "tekom/core/ops.h"
#include "tekom/core/log.h"
#include <iostream>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace tekom {

// ── Helper: Reshape tensors for attention ────────────────────────────────

void TransformerExecutor::embd_to_attention(
    const float* in, float* out,
    int64_t n_tokens, int64_t n_heads, int64_t head_dim, int64_t stride)
{
    // `stride` is the row width of the flat [n_tokens, stride] source (n_embd for
    // Q, n_kv_heads*head_dim for GQA K/V). It must be >= n_heads*head_dim. Using
    // n_embd unconditionally over-reads K/V when n_kv_heads*head_dim < n_embd
    // (GQA), corrupting adjacent memory and segfaulting. (F12)
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t h = 0; h < n_heads; ++h) {
            const float* src = in + t * stride + h * head_dim;
            float* dst = out + (t * n_heads + h) * head_dim;
            std::memcpy(dst, src, static_cast<size_t>(head_dim) * sizeof(float));
        }
    }
}

void TransformerExecutor::attention_to_embd(
    const float* in, float* out,
    int64_t n_tokens, int64_t n_heads, int64_t head_dim, int64_t stride)
{
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t h = 0; h < n_heads; ++h) {
            const float* src = in + (t * n_heads + h) * head_dim;
            float* dst = out + t * stride + h * head_dim;
            std::memcpy(dst, src, static_cast<size_t>(head_dim) * sizeof(float));
        }
    }
}

// Hoists the per-pair RoPE frequency table + magnitude scale out of the token
// loop (the same values the host apply_rope used to compute inline — identical
// float ops, bit-identical results). freqs[d] = rotation frequency for the
// (2d, 2d+1) pair; mscale multiplies cos/sin (1.0 on the standard path, the
// attn_factor magnitude on the YaRN path).
//
// Standard: freqs[d] = base^(-2d/head_dim) * scale (NTK-style global scale).
// YaRN (arXiv:2309.00071), mirroring ggml's rope_yarn /
// ggml_rope_yarn_corr_dims (reference: jquesnelle/yarn): per-pair the
// frequency blends the freq_scale-interpolated frequency (high-dim region)
// with the unscaled "extrapolation" frequency (low-dim region) through a
// linear ramp between the corr_low and corr_high pair indices.
static void build_rope_freqs(const RopeSpec& rope, int64_t head_dim,
                             std::vector<float>& freqs, float& mscale)
{
    freqs.assign(static_cast<size_t>(head_dim / 2), 1.0f);
    mscale = 1.0f;
    const bool yarn = rope.scaling == RopeScaling::YaRN;
    if (!yarn) {
        for (int64_t d = 0; d < head_dim / 2; ++d) {
            freqs[static_cast<size_t>(d)] = std::pow(rope.base,
                -2.0f * static_cast<float>(d) / static_cast<float>(head_dim)) * rope.scale;
        }
        return;
    }
    // ext_factor < 0 means unset (llama.cpp defaults it to 1.0 for yarn
    // models); orig_ctx 0 means unset (llama.cpp defaults to 1024).
    const float ext_factor =
        rope.ext_factor < 0.0 ? 1.0f : static_cast<float>(rope.ext_factor);
    const int32_t orig_ctx = rope.orig_ctx > 0 ? rope.orig_ctx : 1024;
    // corr_dim(beta) = n_dims * log(n_ctx_orig / (beta * 2*pi)) / (2*log(base))
    const double log_base = std::log(static_cast<double>(rope.base));
    const auto corr_dim = [head_dim, orig_ctx, log_base](double beta) {
        return static_cast<float>(
            static_cast<double>(head_dim) *
            std::log(static_cast<double>(orig_ctx) / (beta * 2.0 * M_PI)) /
            (2.0 * log_base));
    };
    float corr_low = std::floor(corr_dim(rope.beta_fast));
    float corr_high = std::ceil(corr_dim(rope.beta_slow));
    corr_low = std::max(0.0f, corr_low);
    corr_high = std::min(static_cast<float>(head_dim - 1), corr_high);
    mscale = static_cast<float>(rope.attn_factor);
    if (ext_factor != 0.0f) {
        mscale *= 1.0f + 0.1f * std::log(1.0f / rope.scale);
    }
    for (int64_t d = 0; d < head_dim / 2; ++d) {
        const float freq_extrap = std::pow(rope.base,
            -2.0f * static_cast<float>(d) / static_cast<float>(head_dim));
        const float freq_interp = rope.scale * freq_extrap;
        float freq = freq_interp;
        if (ext_factor != 0.0f) {
            const float y = (static_cast<float>(d) - corr_low) /
                            std::max(0.001f, corr_high - corr_low);
            const float ramp = 1.0f - std::min(1.0f, std::max(0.0f, y));
            const float ramp_mix = ramp * ext_factor;
            freq = freq_interp * (1.0f - ramp_mix) + freq_extrap * ramp_mix;
        }
        freqs[static_cast<size_t>(d)] = freq;
    }
}

void TransformerExecutor::execute_attention(
    int32_t layer_idx,
    const Tensor& input,
    Tensor& output)
{
    // Pipeline:
    // 1. RMSNorm + Q/K/V projection (fused)
    // 2. Reshape Q/K/V → [n_tokens, n_heads/kv_heads, head_dim]
    // 3. Apply RoPE to Q and K
    // 4. Store K/V in KV cache
    // 5. FlashAttention (reads KV cache)
    // 6. Reshape attention output → [n_tokens, n_embd]
    // 7. O_proj
    // 8. Residual add

    std::string prefix = layer_weight_prefix(layer_idx);

    const LayerSpec& layer = layer_spec(layer_idx);
    const bool qkv_fused = layer.attn.kind == AttentionSpec::Kind::Softmax &&
                            layer.attn.qkv_fused;

    const auto* attn_norm = weight_dispatcher_->get_weight(prefix + "attn_norm");
    const auto* o_proj = weight_dispatcher_->get_weight(prefix + "attn_output");
    // Fused (GPT-2): one attn_qkv weight. Split (Llama family): attn_q/k/v.
    const auto* qkv_proj = qkv_fused ? weight_dispatcher_->get_weight(prefix + "attn_qkv") : nullptr;
    const auto* q_proj = qkv_fused ? nullptr : weight_dispatcher_->get_weight(prefix + "attn_q");
    const auto* k_proj = qkv_fused ? nullptr : weight_dispatcher_->get_weight(prefix + "attn_k");
    const auto* v_proj = qkv_fused ? nullptr : weight_dispatcher_->get_weight(prefix + "attn_v");

    if (!attn_norm || !o_proj || (qkv_fused ? !qkv_proj : (!q_proj || !k_proj || !v_proj))) {
        throw std::runtime_error("Attention weights not loaded for layer " + std::to_string(layer_idx));
    }

    int64_t n_embd = graph_.embed.n_embd;
    int64_t n_heads = layer.attn.n_head;
    int64_t n_kv_heads = layer.attn.n_head_kv;
    int64_t head_dim = layer.attn.head_dim;
    int64_t n_tokens = input.shape().dims[0];

    // The attention projection space (q_dim = n_heads*head_dim) may be WIDER than
    // n_embd: some archs (e.g. MiniCPM) use a head_dim with n_heads*head_dim !=
    // n_embd, so Q projects to q_dim and the O projection maps q_dim -> n_embd.
    // head_dim comes from the ModelGraph (the builder derives it from the O
    // projection's input dim, not n_embd/n_head).
    int64_t q_dim = n_heads * head_dim;      // Q / attention-output width
    int64_t kv_dim = n_kv_heads * head_dim;  // K/V width (GQA: narrower than q_dim)
    if (n_kv_heads == 0 || head_dim <= 0) {
        throw std::runtime_error("Invalid attention dims: n_kv_heads=" +
            std::to_string(n_kv_heads) + " head_dim=" + std::to_string(head_dim));
    }
    // Qwen3.5 full-attention layers (fused_q_gate): attn_q is ONE weight
    // [n_embd, 2*head_dim*n_head] holding per-head [Q(head_dim)|gate(head_dim)]
    // — its width is 2*q_dim, not q_dim.
    if (!layer.attn.fused_q_gate && q_proj &&
        q_proj->shape.dims.size() >= 2 && q_proj->shape.dims[1] != q_dim) {
        throw std::runtime_error("Q projection width mismatch: weight=" +
            std::to_string(q_proj->shape.dims[1]) + " != n_heads*head_dim=" + std::to_string(q_dim));
    }
    // Fused GPT-2 weight is [n_embd, q_dim + 2*kv_dim] (each row Q|K|V).
    if (qkv_fused && qkv_proj->shape.dims.size() >= 2 &&
        qkv_proj->shape.dims[1] != q_dim + 2 * kv_dim) {
        throw std::runtime_error("Fused QKV width mismatch: weight=" +
            std::to_string(qkv_proj->shape.dims[1]) +
            " != q_dim+2*kv_dim=" + std::to_string(q_dim + 2 * kv_dim));
    }

    // Step 1: RMSNorm + QKV projection
    Tensor q_out = allocate_scratch({n_tokens, q_dim});
    Tensor k_out = allocate_scratch({n_tokens, kv_dim});
    Tensor v_out = allocate_scratch({n_tokens, kv_dim});
    // Qwen3.5 fused Q+gate: the fused attn_q weight yields a per-head
    // [Q(head_dim)|gate(head_dim)] block; the Q part lands in q_out and the
    // gate part in gate_out (applied to the attention output at step 6.5).
    const bool fused_qg = layer.attn.fused_q_gate;
    Tensor gate_out;
    float* gate_ptr = nullptr;
    if (fused_qg) {
        gate_out = allocate_scratch({n_tokens, q_dim});
        gate_ptr = static_cast<float*>(gate_out.data_ptr());
    }

    const float* input_ptr = static_cast<const float*>(input.data_ptr());
    float* q_ptr = static_cast<float*>(q_out.data_ptr());
    float* k_ptr = static_cast<float*>(k_out.data_ptr());
    float* v_ptr = static_cast<float*>(v_out.data_ptr());

    // FP32-resident weights: fused RMSNorm+GEMV kernel per token.
    // Quantized weights (raw bytes only — no per-tensor FP32 copy) split the
    // work: per-token RMSNorm + one batched dispatch_gemm per projection,
    // which routes M==1 to the native GEMV kernel and M>1 to a shared-scratch
    // dequant + matmul.
    struct QkvProj {
        const QuantizedWeight* w;
        const char* name;
        float* out;
    };
    QkvProj projs[3] = {
        {q_proj, "attn_q", q_ptr},
        {k_proj, "attn_k", k_ptr},
        {v_proj, "attn_v", v_ptr},
    };
    // Per-layer attention RMSNorm must be scaled by the learned attn_norm weight
    // (Llama: h -> rms_norm(h) * attn_norm -> QKV projection). The old code
    // normalized without the weight (dispatch_rms_norm / the fused no-weight
    // kernel), silently dropping attn_norm -> distorted Q/K/V -> garbage logits.
    // The weight is F32-resident in real GGUFs; fail loudly on a quantized norm.
    if (attn_norm->gpu_tensor.device_type() == DeviceType::UNKNOWN) {
        throw std::runtime_error("attn_norm for layer " + std::to_string(layer_idx) +
            " has no FP32 view (quantized norm weights are not supported)");
    }
    const float* attn_norm_w = static_cast<const float*>(attn_norm->gpu_tensor.data_ptr());
    // LayerNorm archs (GPT-2) also store a norm bias (attn_norm_b); RMS archs
    // have none. The normed input is identical for all three QKV projections
    // (same input_ptr and norm weights), so normalize ONCE; the old code re-ran
    // the full n_tokens*n_embd norm per projection (3x the work, 3x scratch).
    const float* attn_norm_b = weight_bias_data(prefix + "attn_norm_b");
    Tensor normed = allocate_scratch({n_tokens, n_embd});
    float* normed_ptr = static_cast<float*>(normed.data_ptr());
    apply_stage_norm(layer.pre_norm, input_ptr, attn_norm_w, attn_norm_b, normed_ptr,
                     n_tokens, n_embd);
    // Per-projection output width: Q is n_embd; K/V are n_kv_heads*head_dim for
    // GQA (e.g. Llama-2-7B: 16 q heads, 2 kv heads -> K/V width 256, not n_embd).
    // Passing n_embd for K/V over-reads the (n_embd, n_kv_heads*head_dim) weight
    // and produces NaN/out-of-bounds dequant. (F10: GQA K/V projection width.)
    if (qkv_fused) {
        // GPT-2: one [n_embd, q_dim+2*kv_dim] weight, each row [Q|K|V]; the bias
        // spans the whole row. One GEMV, then split each row into the separate
        // q/k/v buffers the rest of the pipeline already expects.
        const int64_t row = q_dim + 2 * kv_dim;
        Tensor qkv = allocate_scratch({n_tokens, row});
        float* qkv_ptr = static_cast<float*>(qkv.data_ptr());
        backend_->begin_gpu_scope();
        weight_dispatcher_->dispatch_gemm(prefix + "attn_qkv", normed_ptr, qkv_ptr,
                                          n_tokens, n_embd, row);
        backend_->end_gpu_scope();
        const float* qkv_b = weight_bias_data(prefix + "attn_qkv.bias");
        for (int64_t t = 0; t < n_tokens; ++t) {
            float* r = qkv_ptr + t * row;
            for (int64_t c = 0; c < row; ++c) {
                if (qkv_b) r[c] += qkv_b[c];
            }
            std::memcpy(q_ptr + t * q_dim, r, static_cast<size_t>(q_dim) * sizeof(float));
            std::memcpy(k_ptr + t * kv_dim, r + q_dim, static_cast<size_t>(kv_dim) * sizeof(float));
            std::memcpy(v_ptr + t * kv_dim, r + q_dim + kv_dim,
                        static_cast<size_t>(kv_dim) * sizeof(float));
        }
    } else {
        // dispatch_gemm routes M==1 to the native GEMV kernel on raw bytes and
        // M>1 to dequant+matmul, and works for both FP32-resident and
        // quantized projection weights. The three projections are a GPU island
        // (no host read of an in-scope output in between), so they share one
        // device sync — no-op on backends without scope batching.
        backend_->begin_gpu_scope();
        if (fused_qg) {
            // Qwen3.5: one fused attn_q weight [n_embd, 2*q_dim] with per-head
            // [Q(head_dim)|gate(head_dim)] blocks. Project the full width,
            // then split into q_out + gate_out (the gate is consumed at step
            // 6.5, well after this scope).
            const int64_t qg_dim = 2 * q_dim;
            Tensor qg = allocate_scratch({n_tokens, qg_dim});
            float* qg_ptr = static_cast<float*>(qg.data_ptr());
            weight_dispatcher_->dispatch_gemm(prefix + "attn_q", normed_ptr, qg_ptr,
                                              n_tokens, n_embd, qg_dim);
            // K/V projections share the scope (no host read in between).
            for (const QkvProj& p : projs) {
                if (p.name == std::string("attn_q")) continue;
                weight_dispatcher_->dispatch_gemm(prefix + p.name, normed_ptr, p.out,
                                                  n_tokens, n_embd, kv_dim);
            }
            backend_->end_gpu_scope();
            for (int64_t t = 0; t < n_tokens; ++t) {
                const float* row = qg_ptr + t * qg_dim;
                float* q_row = q_ptr + t * q_dim;
                float* gate_row = gate_ptr + t * q_dim;
                for (int64_t h = 0; h < n_heads; ++h) {
                    const float* head = row + (h * 2 * head_dim);
                    std::memcpy(q_row + h * head_dim, head,
                                static_cast<size_t>(head_dim) * sizeof(float));
                    std::memcpy(gate_row + h * head_dim, head + head_dim,
                                static_cast<size_t>(head_dim) * sizeof(float));
                }
            }
        } else {
            for (const QkvProj& p : projs) {
                int64_t out_dim = (p.name == std::string("attn_q")) ? q_dim : kv_dim;
                weight_dispatcher_->dispatch_gemm(prefix + p.name, normed_ptr, p.out,
                                                  n_tokens, n_embd, out_dim);
            }
            backend_->end_gpu_scope();
        }
        // BERT (M7): the split Q/K/V projections carry biases (attn_q.bias
        // etc.) — the fused GPT-2 path above handles its own. Host add, same
        // pattern; null for every bias-less arch.
        const float* qkv_biases[3] = {
            weight_bias_data(prefix + "attn_q.bias"),
            weight_bias_data(prefix + "attn_k.bias"),
            weight_bias_data(prefix + "attn_v.bias"),
        };
        for (int64_t t = 0; t < n_tokens; ++t) {
            for (int j = 0; j < 3; ++j) {
                if (!qkv_biases[j]) continue;
                const QkvProj& p = projs[j];
                int64_t w = (p.name == std::string("attn_q")) ? q_dim : kv_dim;
                float* row = p.out + t * w;
                for (int64_t c = 0; c < w; ++c) row[c] += qkv_biases[j][c];
            }
        }
    }
    // Step 2: Reshape Q/K/V to attention layout [n_tokens, n_heads, head_dim]
    int64_t q_attn_elems = n_tokens * n_heads * head_dim;
    int64_t kv_attn_elems = n_tokens * n_kv_heads * head_dim;

    Tensor q_attn = allocate_scratch({q_attn_elems});
    Tensor k_attn = allocate_scratch({kv_attn_elems});
    Tensor v_attn = allocate_scratch({kv_attn_elems});

    // gemma4 (Track 3): the shared KV cache is typed by the MAX head_dim across
    // layers (512 in E2B) but SWA layers compute 256-dim heads. Zero-pad Q/K/V
    // to the cache head_dim for the flash pass (zero rows contribute nothing),
    // then slice the O-projection input back to the layer's real width —
    // mathematically exact, and keeps the paged/staged kernels' uniform layout.
    int64_t cache_head_dim = head_dim;
    if (graph_.gemma4.active) {
        cache_head_dim = head_dim;
        for (const LayerSpec& l : graph_.layers) {
            cache_head_dim = std::max(cache_head_dim, static_cast<int64_t>(l.attn.head_dim));
        }
    }
    const bool gemma4_pad = graph_.gemma4.active && cache_head_dim > head_dim;

    embd_to_attention(q_ptr, static_cast<float*>(q_attn.data_ptr()), n_tokens, n_heads, head_dim, q_dim);
    embd_to_attention(k_ptr, static_cast<float*>(k_attn.data_ptr()), n_tokens, n_kv_heads, head_dim, kv_dim);
    embd_to_attention(v_ptr, static_cast<float*>(v_attn.data_ptr()), n_tokens, n_kv_heads, head_dim, kv_dim);
    // gemma4: weightless V RMS-norm (per-head, eps only — no learned weight),
    // applied post-reshape and pre-RoPE (V never gets RoPE).
    if (layer.v_norm) {
        float* v_data = static_cast<float*>(v_attn.data_ptr());
        const int64_t rows = n_tokens * n_kv_heads;
        backend_->begin_gpu_scope();
        for (int64_t r = 0; r < rows; ++r) {
            float* row = v_data + r * head_dim;
            backend_->dispatch_rms_norm(row, row, head_dim, graph_.norm_eps);
        }
        backend_->end_gpu_scope();
    }
    // Step 2.5: Per-head QK RMSNorm (LFM2). Applied after the QKV projection and
    // before RoPE, over each 64-dim head. No-op for archs without attn_q_norm /
    // attn_k_norm weights (the standard transformer path).
    apply_qk_norm(layer_idx, q_attn, k_attn, n_tokens);
    // Step 3: Apply RoPE to Q and K in attention layout.
    // D4: when the backend advertises the capability the rotation runs on
    // the backend (Metal kernel; the CPU backend runs the reference loop);
    // otherwise the host path below (NoPE archs are a no-op on both).
    // gemma4 proportional rope (full layers) always uses the host path — the
    // backend yarn-rope kernel applies the standard base^(-2d/dim) table and
    // not the shared rope_freqs tensor.
    const std::vector<int32_t>& positions = current_positions_;
    if (layer.proportional_rope ||
        layer.rope.kind == RopeSpec::Kind::None ||
        layer.rope.n_rot > 0 ||
        !backend_->capabilities().yarn_rope) {
        apply_rope(q_attn, k_attn, positions, n_tokens, layer);
    } else {
        std::vector<float> freqs;
        float mscale = 1.0f;
        build_rope_freqs(layer.rope, head_dim, freqs, mscale);
        backend_->dispatch_yarn_rope(static_cast<float*>(q_attn.data_ptr()),
                                     static_cast<float*>(k_attn.data_ptr()),
                                     positions.data(), n_tokens, n_heads,
                                     n_kv_heads, head_dim, freqs.data(), mscale);
    }
    // gemma4: zero-pad Q/K/V rows to the cache head_dim for the flash pass.
    const float* q_flash_ptr = static_cast<const float*>(q_attn.data_ptr());
    const float* k_flash_ptr = static_cast<const float*>(k_attn.data_ptr());
    const float* v_flash_ptr = static_cast<const float*>(v_attn.data_ptr());
    Tensor q_flash, k_flash, v_flash;
    if (gemma4_pad) {
        const int64_t q_dim_pad = n_tokens * n_heads * cache_head_dim;
        const int64_t kv_dim_pad = n_tokens * n_kv_heads * cache_head_dim;
        q_flash = allocate_scratch({q_dim_pad});
        k_flash = allocate_scratch({kv_dim_pad});
        v_flash = allocate_scratch({kv_dim_pad});
        float* q_dst = static_cast<float*>(q_flash.data_ptr());
        float* k_dst = static_cast<float*>(k_flash.data_ptr());
        float* v_dst = static_cast<float*>(v_flash.data_ptr());
        std::fill(q_dst, q_dst + q_dim_pad, 0.0f);
        std::fill(k_dst, k_dst + kv_dim_pad, 0.0f);
        std::fill(v_dst, v_dst + kv_dim_pad, 0.0f);
        const float* q_src = static_cast<const float*>(q_attn.data_ptr());
        const float* k_src = static_cast<const float*>(k_attn.data_ptr());
        const float* v_src = static_cast<const float*>(v_attn.data_ptr());
        for (int64_t t = 0; t < n_tokens; ++t) {
            for (int64_t h = 0; h < n_heads; ++h) {
                std::memcpy(q_dst + (t * n_heads + h) * cache_head_dim,
                            q_src + (t * n_heads + h) * head_dim,
                            static_cast<size_t>(head_dim) * sizeof(float));
            }
            for (int64_t h = 0; h < n_kv_heads; ++h) {
                std::memcpy(k_dst + (t * n_kv_heads + h) * cache_head_dim,
                            k_src + (t * n_kv_heads + h) * head_dim,
                            static_cast<size_t>(head_dim) * sizeof(float));
                std::memcpy(v_dst + (t * n_kv_heads + h) * cache_head_dim,
                            v_src + (t * n_kv_heads + h) * head_dim,
                            static_cast<size_t>(head_dim) * sizeof(float));
            }
        }
        q_flash_ptr = static_cast<const float*>(q_flash.data_ptr());
        k_flash_ptr = static_cast<const float*>(k_flash.data_ptr());
        v_flash_ptr = static_cast<const float*>(v_flash.data_ptr());
    }
    // Steps 4-5: store K/V in the per-slot KV cache, then flash attention
    // grouped by slot (D6 continuous batching) — shared with execute_mla.
    // gemma4 (Track 3): shared-KV layers (>= n_layer_kv_from_start) do NOT
    // store — the flash reads the reused layer's cached rows (13 for SWA,
    // 14 for full — see run_flash_with_cache).
    Tensor attn_output_reshaped = allocate_scratch({n_tokens, n_heads * cache_head_dim});
    run_flash_with_cache(layer_idx, n_tokens, n_heads, n_kv_heads, cache_head_dim,
                         q_flash_ptr, k_flash_ptr, v_flash_ptr,
                         static_cast<float*>(attn_output_reshaped.data_ptr()));
    // Step 6: Reshape attention output to [n_tokens, q_dim] (the projection
    // space; q_dim may be wider than n_embd for non-standard head_dim).
    // gemma4-padded layers slice the cache_head_dim-wide tails back to the
    // layer's real width (zero-padded dims contribute nothing to the math).
    Tensor attn_output = allocate_scratch({n_tokens, q_dim});
    if (gemma4_pad) {
        const float* src = static_cast<const float*>(attn_output_reshaped.data_ptr());
        float* dst = static_cast<float*>(attn_output.data_ptr());
        for (int64_t t = 0; t < n_tokens; ++t) {
            for (int64_t h = 0; h < n_heads; ++h) {
                std::memcpy(dst + t * q_dim + h * head_dim,
                            src + (t * n_heads + h) * cache_head_dim,
                            static_cast<size_t>(head_dim) * sizeof(float));
            }
        }
    } else {
        attention_to_embd(
            static_cast<const float*>(attn_output_reshaped.data_ptr()),
            static_cast<float*>(attn_output.data_ptr()),
            n_tokens, n_heads, head_dim, q_dim);
    }
    // Step 6.5: Gated attention (optional, arch-gated by LayerSpec::attn.gate).
    // attn_out = attn_out * sigmoid(W_gate @ x_normed), where x_normed is the
    // attention input (post-attn_norm, `normed` from step 1) and W_gate projects
    // n_embd -> q_dim. Applied elementwise to the pre-O-proj attention output.
    // Reference: llama.cpp gated-attention archs (muse-spark, qwen35 dense
    // blocks) — the gate is a linear projection of the attention INPUT, not of
    // the attention output. No-op for archs without an attn_gate weight.
    //
    // Qwen3.5 full layers (fused_q_gate): the gate comes from the fused attn_q
    // projection (already split into gate_out at step 1) — per-head
    // [Q(head_dim)|gate(head_dim)] blocks. Same elementwise rule.
    if (fused_qg) {
        float* attn_out = static_cast<float*>(attn_output.data_ptr());
        for (int64_t i = 0; i < n_tokens * q_dim; ++i) {
            attn_out[i] *= 1.0f / (1.0f + std::exp(-gate_ptr[i]));
        }
    } else if (layer.attn.gate) {
        const auto* gate_w = weight_dispatcher_->get_weight(prefix + "attn_gate");
        if (!gate_w) {
            throw std::runtime_error("attn_gate weight not loaded for layer " +
                std::to_string(layer_idx));
        }
        Tensor gate_out = allocate_scratch({n_tokens, q_dim});  // shadows the split buffer (unused here)
        float* gate_ptr2 = static_cast<float*>(gate_out.data_ptr());
        weight_dispatcher_->dispatch_gemm(prefix + "attn_gate", normed_ptr, gate_ptr2,
                                          n_tokens, n_embd, q_dim);
        float* attn_out = static_cast<float*>(attn_output.data_ptr());
        for (int64_t i = 0; i < n_tokens * q_dim; ++i) {
            attn_out[i] *= 1.0f / (1.0f + std::exp(-gate_ptr2[i]));
        }
    }
    // Step 7: Output projection — attn_output weight maps q_dim -> n_embd.
    Tensor attn_proj = allocate_scratch({n_tokens, n_embd});
    const float* attn_ptr = static_cast<const float*>(attn_output.data_ptr());
    float* proj_ptr = static_cast<float*>(attn_proj.data_ptr());
    // gemma4 (Track 3): attn_post_norm — RMS with learned weight applied to
    // the O-projection output, before the residual add (the reference gemma4
    // block: attn_out = add(rms_norm(O(attn)), inpL)). No-op for every other
    // arch (kind defaults to None).
    auto apply_attn_post_norm = [this, &prefix, &layer_idx, n_tokens, n_embd, &attn_proj]() {
        if (layer_spec(layer_idx).attn_post_norm.kind != NormKind::RMS) return;
        const auto* w = weight_dispatcher_->get_weight(prefix + "attn_post_norm");
        if (!w || w->gpu_tensor.device_type() == DeviceType::UNKNOWN) {
            throw std::runtime_error("attn_post_norm not loaded for layer " +
                std::to_string(layer_idx));
        }
        const float* pw = static_cast<const float*>(w->gpu_tensor.data_ptr());
        backend_->dispatch_rms_norm_with_weights(
            static_cast<const float*>(attn_proj.data_ptr()), pw,
            static_cast<float*>(attn_proj.data_ptr()), n_tokens, n_embd, graph_.norm_eps);
    };
    // GPT-2's O projection has a bias (h = ln1 + o @ W_o + b_o); the QKV and
    // FFN biases are added at their sites, this one was missing, shifting the
    // attention residual of every layer by a constant vector.
    const float* o_b = weight_bias_data(prefix + "attn_output.bias");
    const float* input_ptr2 = static_cast<const float*>(input.data_ptr());
    float* output_ptr = static_cast<float*>(output.data_ptr());
    if (o_b) {
        // The host bias add breaks the GPU island: the projection and the
        // residual add sync separately. (M7: the residual add was missing
        // here — every arch with an O bias (GPT-2, BERT) silently dropped
        // its entire attention sublayer, the output staying at the input.)
        weight_dispatcher_->dispatch_gemm(prefix + "attn_output", attn_ptr, proj_ptr, n_tokens, q_dim, n_embd);
        apply_attn_post_norm();
        for (int64_t t = 0; t < n_tokens; ++t)
            for (int64_t i = 0; i < n_embd; ++i) proj_ptr[t * n_embd + i] += o_b[i];
        backend_->dispatch_add(input_ptr2, proj_ptr, output_ptr, n_tokens * n_embd);
    } else {
        if (graph_.residual_is_normed) {
            // MiniMax-01 norm-residual: out = sublayer(n) + s*n, where n = the
            // stage-normed input (`normed`, step 1) and s = residual_scale. The
            // raw input is NOT in the residual (minimax-01.cpp carries RMS(x),
            // not x, as the residual stream).
            weight_dispatcher_->dispatch_gemm(prefix + "attn_output", attn_ptr, proj_ptr, n_tokens, q_dim, n_embd);
            apply_attn_post_norm();
            backend_->synchronize();
            for (int64_t i = 0; i < n_tokens * n_embd; ++i)
                output_ptr[i] = proj_ptr[i] + graph_.residual_scale * normed_ptr[i];
        } else if (graph_.residual_scale == 1.0f) {
            // No O bias: the projection and the residual add are consecutive GPU
            // dispatches — one device sync for both (no-op on CPU/CUDA).
            backend_->begin_gpu_scope();
            weight_dispatcher_->dispatch_gemm(prefix + "attn_output", attn_ptr, proj_ptr, n_tokens, q_dim, n_embd);
            apply_attn_post_norm();
            backend_->dispatch_add(input_ptr2, proj_ptr, output_ptr, n_tokens * n_embd);
            backend_->end_gpu_scope();
        } else {
            // granitehybrid: out = in + s*sublayer — scale the sublayer
            // output (residual_multiplier) before the residual add.
            weight_dispatcher_->dispatch_gemm(prefix + "attn_output", attn_ptr, proj_ptr, n_tokens, q_dim, n_embd);
            apply_attn_post_norm();
            backend_->synchronize();
            for (int64_t i = 0; i < n_tokens * n_embd; ++i)
                proj_ptr[i] *= graph_.residual_scale;
            backend_->begin_gpu_scope();
            backend_->dispatch_add(input_ptr2, proj_ptr, output_ptr, n_tokens * n_embd);
            backend_->end_gpu_scope();
        }
    }


    LOG_DEBUG("Attention layer %d complete", layer_idx);
}
void TransformerExecutor::run_flash_with_cache(
    int32_t layer_idx,
    int64_t n_tokens,
    int64_t n_heads,
    int64_t n_kv_heads,
    int64_t head_dim,
    const float* q,
    const float* k,
    const float* v,
    float* out,
    const float* mask,
    const int32_t* sel_idxs,
    int64_t n_sel)
{
    // Token t's slot: its seq_id from the batch (0 = the historical
    // single-stream path; out-of-range falls back to 0, matching the
    // prefill/decode seq_ids fallback).
    auto batch_slot = [this](size_t t) -> int32_t {
        return t < current_seq_ids_.size() ? current_seq_ids_[t] : 0;
    };
    const std::vector<int32_t>& positions = current_positions_;
    if (kv_cache_) {
        int32_t n_slots_view = kv_cache_->n_slots();
        for (int64_t t = 0; t < n_tokens; ++t) {
            if (batch_slot(static_cast<size_t>(t)) >= n_slots_view) {
                throw std::runtime_error("Batch seq_id out of range: " +
                    std::to_string(batch_slot(static_cast<size_t>(t))) +
                    " (KV cache has " + std::to_string(n_slots_view) + " slots)");
            }
        }
    }
    // gemma4 (Track 3): shared-KV layers reuse the owning layer's cache rows
    // (n_layer_kv_from_start - 2 for SWA, -1 for full — layer 13/14 in E2B):
    // layers at/above n_layer_kv_from_start store NOTHING and read the reused
    // layer. Only owning layers (0..n_layer_kv_from_start-1) store KV.
    int32_t cache_layer = layer_idx;
    bool store_kv = true;
    if (graph_.qwen35.active || graph_.qwen4.active) {
        // Qwen3.5/Qwen4: full-attention layers get a dense 0..N-1 KV slot.
        cache_layer = layer_spec(layer_idx).attn.kv_slot;
        if (cache_layer < 0) {
            throw std::runtime_error("qwen35/qwen4 full-attention layer " +
                std::to_string(layer_idx) + " has no kv_slot");
        }
    }
    if (graph_.gemma4.active && graph_.gemma4.n_layer_kv_from_start > 0 &&
        layer_idx >= graph_.gemma4.n_layer_kv_from_start) {
        store_kv = false;
        const bool swa = !layer_spec(layer_idx).attn.full_attn;
        cache_layer = graph_.gemma4.n_layer_kv_from_start - (swa ? 2 : 1);
    }
    // Store K/V in KV cache (per slot — D6 continuous batching).
    // Each token's KV goes to the block table of ITS slot (seq_id), so
    // concurrent sequences never share cached rows.
    if (kv_cache_ && store_kv) {
        for (int64_t t = 0; t < n_tokens; ++t) {
            int32_t slot = batch_slot(static_cast<size_t>(t));
            int32_t pos = positions[static_cast<size_t>(t)];
            int32_t first_in_block = (pos / kv_cache_->block_size()) * kv_cache_->block_size();

            // Allocate the physical block when entering a new 16-token block;
            // share it across all tokens in that block (of this slot).
            if (kv_cache_->block_table_entry(slot, first_in_block) < 0) {
                int32_t new_block = kv_cache_->alloc_block();
                if (new_block < 0) {
                    throw std::runtime_error("KV cache full: cannot allocate block for slot " +
                        std::to_string(slot) + " position " + std::to_string(pos));
                }
                kv_cache_->set_block_table_entry(slot, first_in_block, new_block);
                kv_cache_->set_block_offset(slot, first_in_block, 0);
            }
            if (kv_cache_->block_table_entry(slot, pos) < 0) {
                kv_cache_->set_block_table_entry(slot, pos, kv_cache_->block_table_entry(slot, first_in_block));
                kv_cache_->set_block_offset(slot, pos, pos % kv_cache_->block_size());
            }

            // Write K and V for this token into THIS layer's cache row,
            // quantized to the cache type. The caller runs once per layer,
            // so only layer_idx's rows are valid here. (The old inline code
            // looped over all layers and wrote this layer's K/V into every
            // layer; after a layer sweep every layer held the last layer's
            // K/V, so during decode each layer attended to the wrong layer's
            // cached K/V -> incoherent output.)
            // K/V are in attention layout: [n_tokens, n_kv_heads, head_dim]
            const float* k_row = k + t * n_kv_heads * head_dim;
            const float* v_row = v + t * n_kv_heads * head_dim;
            kv_cache_->store_key(slot, pos, cache_layer, k_row);
            kv_cache_->store_value(slot, pos, cache_layer, v_row);
        }
    }
    // FlashAttention
    // D6 continuous batching: group the batch's tokens by slot and run the
    // EXISTING single-stream dispatch once per group. Each group stages only
    // its own slot's KV rows (cached prefix + the group's current tokens), so
    // no sequence attends across another's. The kernel's causal mask is
    // position-based and takes its query positions from the TRAILING
    // seq_q entries of the positions array — the group's current tokens are
    // exactly those, in batch order. One group (every single-stream
    // prefill/decode) takes the byte-identical path: no staging copies, the
    // same one dispatch as before.
    // ponytail: B x KV staging memcpys per layer for B concurrent slots.
    // Upgrade path: one varlen flash-attention kernel (per-query slot/length
    // descriptors) — not needed until concurrent slots exceed ~4 or the
    // staging memcpy shows up in a profile.
    const bool causal = layer_spec(layer_idx).attn.causal;
    // Sliding window + attention sinks (gpt-oss): per-layer window size and the
    // per-head sink logits (attn_sinks, shape n_head). FP32-build flash path only
    // — the paged (Q2) and quant (D3) fast paths below are gated off for these.
    const int64_t attn_window = layer_spec(layer_idx).attn.window;
    const bool attn_sinks_on = layer_spec(layer_idx).attn.has_sinks;
    const float* attn_sinks = nullptr;
    if (attn_sinks_on) {
        const auto* sinks_w = weight_dispatcher_->get_weight(
            layer_weight_prefix(layer_idx) + "attn_sinks");
        if (!sinks_w || sinks_w->gpu_tensor.device_type() == DeviceType::UNKNOWN) {
            throw std::runtime_error("attn_sinks not loaded (or is quantized) for layer " +
                std::to_string(layer_idx));
        }
        attn_sinks = static_cast<const float*>(sinks_w->gpu_tensor.data_ptr());
    }

    // Flash attention kernels accumulate (+=), so the caller must hand them a
    // zeroed output buffer. The Metal kernel also zeros its own output, but the
    // CPU kernel relies on this being zero, and allocate_scratch returns fresh
    // (std::malloc) memory that is not zero-initialized.

    if (kv_cache_) {
        // slot -> batch token indices (in batch order)
        int32_t n_slots = kv_cache_->n_slots();
        std::vector<std::vector<int64_t>> tokens_by_slot(static_cast<size_t>(n_slots));
        for (int64_t t = 0; t < n_tokens; ++t) {
            tokens_by_slot[static_cast<size_t>(batch_slot(static_cast<size_t>(t)))].push_back(t);
        }
        int32_t n_groups = 0;
        for (int32_t s = 0; s < n_slots; ++s) {
            if (!tokens_by_slot[static_cast<size_t>(s)].empty()) n_groups++;
        }
        if (mask && n_groups > 1) {
            throw std::runtime_error(
                "QSA mask: multi-slot batches are not supported (single-stream "
                "shared-state ceiling — see ADR 0009)");
        }
        // Single group: the fill and the attention dispatch form a GPU island
        // (one device sync) — the KV staging between them touches only
        // host-resident cache rows and fresh scratch. Multi-group runs stay
        // unscoped: their per-group KV scratch is freed and re-allocated inside
        // the loop, and a pending in-scope kernel could still be reading it.
        if (n_groups <= 1) backend_->begin_gpu_scope();
        backend_->dispatch_fill(0.0f, out, n_tokens * n_heads * head_dim);

        const size_t q_row_bytes = static_cast<size_t>(n_heads * head_dim) * sizeof(float);
        const size_t q_row_elems = static_cast<size_t>(n_heads) * static_cast<size_t>(head_dim);
        // Multi-slot groups need contiguous Q/output staging (their rows are
        // interleaved in the batch buffers); a single group uses them directly.
        Tensor q_stage;
        Tensor out_stage;
        if (n_groups > 1) {
            q_stage = allocate_scratch({n_tokens * n_heads * head_dim});
            out_stage = allocate_scratch({n_tokens * n_heads * head_dim});
        }

        // Per-group row lists live PAST the loop: in a single-group gpu scope
        // the flash-attention kernel is still pending when the loop ends, and
        // it reads all_positions_s (the per-position causal mask) at execution
        // time — a loop-local vector would be freed under it.
        std::vector<uint8_t> is_current;
        std::vector<int32_t> all_positions_s;
        for (int32_t slot = 0; slot < n_slots; ++slot) {
            const std::vector<int64_t>& tok = tokens_by_slot[static_cast<size_t>(slot)];
            if (tok.empty()) continue;
            int64_t n_s = static_cast<int64_t>(tok.size());

            // This slot's cached scan bound: highest position with an entry.
            int64_t seq_k_s = n_s;
            for (int64_t p = 0; p < ctx_size_; ++p) {
                if (kv_cache_->block_table_entry(slot, static_cast<int32_t>(p)) >= 0) {
                    seq_k_s = p + 1;
                }
            }
            if (seq_k_s > ctx_size_) seq_k_s = ctx_size_;

            // Row list for this slot's KV tensor: every cached position with
            // an entry (the prefix, in position order), then this slot's
            // current positions in batch order. Positions with NO entry are
            // skipped — a cache whose first entry starts at a non-zero
            // position has no phantom prefix to attend to. Current positions
            // are marked so they appear exactly once.
            is_current.assign(static_cast<size_t>(seq_k_s), 0);
            for (int64_t i = 0; i < n_s; ++i) {
                int32_t p = positions[static_cast<size_t>(tok[static_cast<size_t>(i)])];
                if (p >= 0 && p < seq_k_s) is_current[static_cast<size_t>(p)] = 1;
            }
            all_positions_s.clear();
            all_positions_s.reserve(static_cast<size_t>(seq_k_s) + static_cast<size_t>(n_s));
            for (int64_t p = 0; p < seq_k_s; ++p) {
                if (kv_cache_->block_table_entry(slot, static_cast<int32_t>(p)) >= 0 &&
                    !is_current[static_cast<size_t>(p)]) {
                    all_positions_s.push_back(static_cast<int32_t>(p));
                }
            }
            for (int64_t i = 0; i < n_s; ++i) {
                all_positions_s.push_back(positions[static_cast<size_t>(tok[static_cast<size_t>(i)])]);
            }
            int64_t seq_k_group = static_cast<int64_t>(all_positions_s.size());

            // Q/output for this group: the full buffers when it is the only
            // group (single-stream path), else gather/scatter around staging.
            const float* q_group;
            float* out_group;
            bool scatter = false;
            if (n_groups == 1) {
                q_group = q;
                out_group = out;
            } else {
                float* qs = static_cast<float*>(q_stage.data_ptr());
                for (int64_t i = 0; i < n_s; ++i) {
                    std::memcpy(qs + static_cast<size_t>(i) * q_row_elems,
                                q + static_cast<size_t>(tok[static_cast<size_t>(i)]) * q_row_elems,
                                q_row_bytes);
                }
                q_group = qs;
                out_group = static_cast<float*>(out_stage.data_ptr());
                scatter = true;
            }
            if (scatter) {
                // The flash kernel ACCUMULATES (+=) into out_group (CPU
                // contract: the caller hands it a zeroed buffer), and
                // out_stage is reused across groups — so zero this group's
                // slice before every dispatch. Without this, group N's
                // output accumulates on group N-1's stale staged rows
                // (the full-`out` zero-fill above covers the single-group
                // direct path only; the Metal kernel zeros its own output).
                backend_->dispatch_fill(0.0f, out_group, n_s * q_row_elems);
            }

            if (n_s == 1 && n_groups == 1 && mask == nullptr &&
                backend_->capabilities().paged_attention_cache &&
                kv_cache_->cache_quant_type() == QuantType::FP32 &&
                head_dim <= 128 &&
                attn_window == 0 && !attn_sinks_on &&
                positions[tok[0]] >= 0 &&
                kv_cache_->block_table_entry(slot, 0) >= 0 &&
                seq_k_s == static_cast<int64_t>(all_positions_s.size()) &&
                seq_k_s == positions[tok[0]] + 1) {
                // Q2 decode fast path: one query token sitting exactly at the
                // tail of a dense cached prefix — the cache holds 0..pos, so
                // attending to every cached token IS the causal attention and
                // the paged kernel reads the FP32 pool directly (no staging,
                // no dequant copy), following the block tables. Any condition
                // missing (prefill, gaps, quant cache, multi-group) falls
                // through to the staged paths byte-identically.
                int32_t ctx = static_cast<int32_t>(seq_k_s);
                backend_->dispatch_paged_attention_cache(
                    q_group,
                    kv_cache_->key_pool(), kv_cache_->value_pool(),
                    out_group,
                    kv_cache_->block_table(slot), kv_cache_->block_offset_table(slot),
                    &ctx,
                    1, n_heads, n_kv_heads,
                    head_dim, kv_cache_->block_size(), kv_cache_->table_tokens(),
                    kv_cache_->n_layer(), cache_layer, kv_cache_->pool_blocks(),
                    attention_scale(layer_idx));
                continue;
            }

            // QSA gather (decode, single-stream): when selection indices are
            // provided, stage ONLY the kept cells and run the unmasked kernel
            // over the compact set — pruning then skips the dequant +
            // attention work of the dropped cells (the masked-dense path
            // computed every cell; ADR 0009's recorded ceiling). Every kept
            // cell is ≤ the query's position (the mask is causal by
            // construction), so the uncausal kernel over the compact set is
            // the masked-dense result up to softmax block partitioning —
            // fp-drift class, not semantics. Any condition missing (prefill's
            // ragged selection, multi-slot, window/sinks, rows not
            // cell-aligned, TEKOM_QSA_GATHER=0) falls through to the paths
            // below, byte-identical to before.
            if (sel_idxs != nullptr && n_sel > 0 && n_s == 1 && n_groups == 1 &&
                attn_window == 0 && !attn_sinks_on) {
                const char* gather_env = std::getenv("TEKOM_QSA_GATHER");
                const bool gather_on =
                    !(gather_env != nullptr && std::strcmp(gather_env, "0") == 0);
                bool aligned = false;
                if (gather_on) {
                    // The gather indices are cell indices; they address staged
                    // rows only when the row list is dense from cell 0
                    // (single-stream, no gaps). Verify at the selected rows —
                    // O(n_sel), negligible next to the skipped dequant.
                    aligned = true;
                    for (int64_t i = 0; i < n_sel; ++i) {
                        const int64_t c = sel_idxs[i];
                        if (c < 0 || c >= seq_k_group ||
                            all_positions_s[static_cast<size_t>(c)] != c) {
                            aligned = false;
                            break;
                        }
                    }
                }
                if (aligned) {
                    // Phase-2 hot tier: steer the page cache around the
                    // selection window (advisory; no-op unless
                    // TEKOM_KV_HOT_BUDGET is set and the pools are file-backed).
                    kv_cache_->mark_fetched(slot, sel_idxs, n_sel);
                    const int64_t gathered_elems = n_sel * n_kv_heads * head_dim;
                    Tensor k_gather = allocate_scratch({gathered_elems});
                    Tensor v_gather = allocate_scratch({gathered_elems});
                    float* k_g = static_cast<float*>(k_gather.data_ptr());
                    float* v_g = static_cast<float*>(v_gather.data_ptr());
                    for (int64_t i = 0; i < n_sel; ++i) {
                        const int32_t p = sel_idxs[i];
                        const int64_t off = i * n_kv_heads * head_dim;
                        if (!kv_cache_->load_key(slot, p, cache_layer, k_g + off) ||
                            !kv_cache_->load_value(slot, p, cache_layer, v_g + off)) {
                            throw std::runtime_error("KV cache readback failed: slot " +
                                std::to_string(slot) + " position " +
                                std::to_string(p) + " has no entry (layer " +
                                std::to_string(layer_idx) + ")");
                        }
                    }
                    backend_->dispatch_flash_attention(
                        q_group, k_g, v_g, out_group,
                        1, n_heads, n_kv_heads,
                        1, n_sel, head_dim,
                        attention_scale(layer_idx), /*is_causal=*/false,
                        nullptr, /*window=*/0, nullptr, /*mask=*/nullptr);
                    LOG_DEBUG("QSA gather: staged %lld/%lld cells (layer %d)",
                              static_cast<long long>(n_sel),
                              static_cast<long long>(seq_k_group), layer_idx);
                    continue;  // single group → nothing to scatter
                }
            }

            if (backend_->capabilities().flash_attention_quant &&
                kv_cache_->cache_quant_type() != QuantType::TURBO &&
                kv_cache_->cache_quant_type() != QuantType::NVFP4_KV &&
                attn_window == 0 && !attn_sinks_on && mask == nullptr) {
                // D3: keep K/V in cache-type storage through the attention
                // kernel. Stage ONE compact raw buffer — [seq_k, n_kv_heads,
                // head_dim] in the cache-type encoding — one memcpy per row
                // from the paged blocks, and let the backend kernel dequant
                // on the fly. Bit-exact with the FP32-build path below (same
                // dequant values, same op order), and for quantized cache
                // types the staging buffer is up to 7x smaller (q4_0:
                // 0.5625 B/elem vs 4 B/elem).
                // TurboQuant (TURBO) and NVFP4 KV (NVFP4_KV) are excluded: the
                // on-the-fly kernel has no dequant case for either (dequant_element
                // throws for TURBO; NVFP4_KV is not in the kernel's quant switch),
                // so they fall through to the FP32-build path (cache readback ->
                // FP32 -> the shared flash kernel, identical on CPU+Metal). Storage
                // compression is still fully realized — the pool holds the
                // compact rows; only the D3 dequant-in-kernel win is
                // deferred (follow-up: in-kernel NVFP4 dequant).
                const size_t row_bytes = kv_cache_->kv_bytes_per_token_layer();
                Tensor k_raw = allocate_scratch({seq_k_group * static_cast<int64_t>(row_bytes)}, DType::UINT8);
                Tensor v_raw = allocate_scratch({seq_k_group * static_cast<int64_t>(row_bytes)}, DType::UINT8);
                uint8_t* k_raw_ptr = static_cast<uint8_t*>(k_raw.data_ptr());
                uint8_t* v_raw_ptr = static_cast<uint8_t*>(v_raw.data_ptr());
                for (int64_t i = 0; i < seq_k_group; ++i) {
                    int32_t p = all_positions_s[static_cast<size_t>(i)];
                    const uint8_t* kr = kv_cache_->raw_key_row(slot, p, cache_layer);
                    const uint8_t* vr = kv_cache_->raw_value_row(slot, p, cache_layer);
                    if (!kr || !vr) {
                        throw std::runtime_error("KV cache readback failed: slot " +
                            std::to_string(slot) + " position " +
                            std::to_string(p) + " has no entry (layer " +
                            std::to_string(layer_idx) + ", seq_k=" + std::to_string(seq_k_group) + ")");
                    }
                    memcpy(k_raw_ptr + static_cast<size_t>(i) * row_bytes, kr, row_bytes);
                    memcpy(v_raw_ptr + static_cast<size_t>(i) * row_bytes, vr, row_bytes);
                }
                backend_->dispatch_flash_attention_quant(
                    q_group,
                    k_raw_ptr, v_raw_ptr,
                    out_group,
                    kv_cache_->cache_quant_type(),
                    1, n_heads, n_kv_heads,
                    n_s, seq_k_group, head_dim,
                    attention_scale(layer_idx), causal,
                    all_positions_s.data());
            } else {
                // Backends without a quantized-KV kernel (CUDA), or any masked
                // QSA call (the quant kernel has no mask input), keep the old
                // path: build full FP32 K/V tensors by reading from the KV
                // cache.
                int64_t full_kv_elems = seq_k_group * n_kv_heads * head_dim;
                Tensor k_full = allocate_scratch({full_kv_elems});
                Tensor v_full = allocate_scratch({full_kv_elems});

                float* k_full_ptr = static_cast<float*>(k_full.data_ptr());
                float* v_full_ptr = static_cast<float*>(v_full.data_ptr());

                // Dequantize cached K/V for all rows into the FP32 tensors
                // the flash-attention kernels consume. Every row — prefix and
                // current — is read back from the cache, where step 4 just
                // quantized the current chunk, so the cache type is what
                // prefill attends with (D3 turbo-quant). A failed readback
                // throws — every row above was verified to have an entry.
                for (int64_t i = 0; i < seq_k_group; ++i) {
                    int32_t p = all_positions_s[static_cast<size_t>(i)];
                    float* k_row = k_full_ptr + i * n_kv_heads * head_dim;
                    float* v_row = v_full_ptr + i * n_kv_heads * head_dim;
                    if (!kv_cache_->load_key(slot, p, cache_layer, k_row) ||
                        !kv_cache_->load_value(slot, p, cache_layer, v_row)) {
                        throw std::runtime_error("KV cache readback failed: slot " +
                            std::to_string(slot) + " position " +
                            std::to_string(p) + " has no entry (layer " +
                            std::to_string(layer_idx) + ", seq_k=" + std::to_string(seq_k_group) + ")");
                    }
                }

                backend_->dispatch_flash_attention(
                    q_group,
                    static_cast<const float*>(k_full.data_ptr()),
                    static_cast<const float*>(v_full.data_ptr()),
                    out_group,
                    1, n_heads, n_kv_heads,
                    n_s, seq_k_group, head_dim,
                    attention_scale(layer_idx), causal,
                    all_positions_s.data(), attn_window, attn_sinks, mask);
            }
            if (scatter) {
                for (int64_t i = 0; i < n_s; ++i) {
                    std::memcpy(out + static_cast<size_t>(tok[static_cast<size_t>(i)]) * q_row_elems,
                                out_group + static_cast<size_t>(i) * q_row_elems,
                                q_row_bytes);
                }
            }
        }
        if (n_groups <= 1) backend_->end_gpu_scope();
    } else {
        // No KV cache (demo mode): use current K/V directly. The output still
        // needs the zero fill (fresh scratch is not zero-initialized and the
        // flash kernels rely on it) — it just isn't part of a gpu island here.
        backend_->dispatch_fill(0.0f, out, n_tokens * n_heads * head_dim);
        backend_->dispatch_flash_attention(
            q,
            k,
            v,
            out,
            1, n_heads, n_kv_heads,
            n_tokens, n_tokens, head_dim,
            attention_scale(layer_idx), causal,
            nullptr, attn_window, attn_sinks, mask);
    }
}

void TransformerExecutor::execute_mla(
    int32_t layer_idx,
    const Tensor& input,
    Tensor& output)
{
    // DeepSeek-V2 latent attention (M6). The rest of the block (MoE FFN) is
    // standard; only the attention sublayer differs. See the header doc for
    // the pipeline; the math follows the reference DeepSeek-V2 attention
    // (q/kv_a projections, latent RMSNorm, kv_b expansion, RoPE on the 64-dim
    // rope tails only, shared k-rope, d_qk = head_dim scoring).
    std::string prefix = layer_weight_prefix(layer_idx);
    const LayerSpec& layer = layer_spec(layer_idx);

    const auto* attn_norm = weight_dispatcher_->get_weight(prefix + "attn_norm");
    const auto* q_proj = weight_dispatcher_->get_weight(prefix + "attn_q");
    const auto* kva_proj = weight_dispatcher_->get_weight(prefix + "attn_kv_a_mqa");
    const auto* kva_norm = weight_dispatcher_->get_weight(prefix + "attn_kv_a_norm");
    const auto* kvb_proj = weight_dispatcher_->get_weight(prefix + "attn_kv_b");
    const auto* o_proj = weight_dispatcher_->get_weight(prefix + "attn_output");
    if (!attn_norm || !q_proj || !kva_proj || !kva_norm || !kvb_proj || !o_proj) {
        throw std::runtime_error("MLA weights not loaded for layer " + std::to_string(layer_idx));
    }
    if (attn_norm->gpu_tensor.device_type() == DeviceType::UNKNOWN ||
        kva_norm->gpu_tensor.device_type() == DeviceType::UNKNOWN) {
        throw std::runtime_error("MLA norm weights for layer " + std::to_string(layer_idx) +
            " have no FP32 view (quantized norm weights are not supported)");
    }
    // DeepSeek-V2 stores no biases in the attention block; a variant that does
    // would otherwise lose them silently (dispatch_gemm adds no bias).
    if (weight_bias_data(prefix + "attn_q.bias") ||
        weight_bias_data(prefix + "attn_kv_a_mqa.bias") ||
        weight_bias_data(prefix + "attn_kv_b.bias") ||
        weight_bias_data(prefix + "attn_output.bias")) {
        throw std::runtime_error("MLA attention biases are not supported (layer " +
            std::to_string(layer_idx) + ")");
    }

    int64_t n_embd = graph_.embed.n_embd;
    int64_t n_heads = layer.attn.n_head;
    int64_t head_dim = layer.attn.head_dim;  // qk_nope_dim + qk_rope_dim
    int64_t nope = layer.attn.qk_nope_dim;
    int64_t rope_dim = layer.attn.qk_rope_dim;
    int64_t v_dim = layer.attn.v_dim;
    int64_t kv_lora = layer.attn.kv_lora_rank;
    int64_t n_tokens = input.shape().dims[0];
    if (n_heads <= 0 || head_dim <= 0 || nope <= 0 || rope_dim <= 0 || v_dim <= 0 ||
        kv_lora <= 0 || nope + rope_dim != head_dim) {
        throw std::runtime_error("Invalid MLA dims for layer " + std::to_string(layer_idx) +
            ": head_dim=" + std::to_string(head_dim) + " nope=" + std::to_string(nope) +
            " rope=" + std::to_string(rope_dim) + " v=" + std::to_string(v_dim) +
            " kv_lora=" + std::to_string(kv_lora));
    }

    const float* input_ptr = static_cast<const float*>(input.data_ptr());
    const float* attn_norm_w = static_cast<const float*>(attn_norm->gpu_tensor.data_ptr());
    const float* attn_norm_b = weight_bias_data(prefix + "attn_norm_b");

    // 1. Stage norm (same path as execute_attention).
    Tensor normed = allocate_scratch({n_tokens, n_embd});
    float* normed_ptr = static_cast<float*>(normed.data_ptr());
    apply_stage_norm(layer.pre_norm, input_ptr, attn_norm_w, attn_norm_b, normed_ptr,
                     n_tokens, n_embd);

    // 2-3. q = W_q@h [M, n_heads*head_dim] and kv_a = W_kv_a@h
    // [M, kv_lora + rope_dim] (latent ‖ shared k-rope). The GEMM outputs are
    // already attention layout (head-major rows), so no reshape.
    const int64_t q_dim = n_heads * head_dim;
    const int64_t kva_dim = kv_lora + rope_dim;
    Tensor q_buf = allocate_scratch({n_tokens, q_dim});
    Tensor kva_buf = allocate_scratch({n_tokens, kva_dim});
    float* q_ptr = static_cast<float*>(q_buf.data_ptr());
    float* kva_ptr = static_cast<float*>(kva_buf.data_ptr());
    backend_->begin_gpu_scope();
    weight_dispatcher_->dispatch_gemm(prefix + "attn_q", normed_ptr, q_ptr,
                                      n_tokens, n_embd, q_dim);
    weight_dispatcher_->dispatch_gemm(prefix + "attn_kv_a_mqa", normed_ptr, kva_ptr,
                                      n_tokens, n_embd, kva_dim);
    backend_->end_gpu_scope();

    // 4. RMSNorm the latent with the learned attn_kv_a_norm weights. The
    // latent is a STRIDED leading block of each kv_a row, so this runs on the
    // host (host-visible unified memory on every backend; the per-token work
    // is O(kv_lora) against O(n_embd*kv_lora) GEMM neighbors) and writes the
    // contiguous scratch the kv_b GEMM consumes. The row's trailing rope_dim
    // is the shared k-rope — copied out for RoPE below.
    Tensor latent = allocate_scratch({n_tokens, kv_lora});
    float* latent_ptr = static_cast<float*>(latent.data_ptr());
    Tensor k_rope = allocate_scratch({n_tokens, rope_dim});
    float* k_rope_ptr = static_cast<float*>(k_rope.data_ptr());
    const float* kva_norm_w = static_cast<const float*>(kva_norm->gpu_tensor.data_ptr());
    for (int64_t t = 0; t < n_tokens; ++t) {
        const float* src = kva_ptr + t * kva_dim;
        double ss = 0.0;
        for (int64_t i = 0; i < kv_lora; ++i)
            ss += static_cast<double>(src[i]) * static_cast<double>(src[i]);
        const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(kv_lora)) + graph_.norm_eps);
        float* dst = latent_ptr + t * kv_lora;
        for (int64_t i = 0; i < kv_lora; ++i)
            dst[i] = src[i] * inv * kva_norm_w[i];
        std::memcpy(k_rope_ptr + t * rope_dim, src + kv_lora,
                    static_cast<size_t>(rope_dim) * sizeof(float));
    }

    // 5. kv_b = W_kv_b @ latent [M, n_heads*(nope+v_dim)]: per-head k_nope
    // (first n_heads*nope) then v (last n_heads*v_dim).
    const int64_t kvb_dim = n_heads * (nope + v_dim);
    Tensor kvb_buf = allocate_scratch({n_tokens, kvb_dim});
    float* kvb_ptr = static_cast<float*>(kvb_buf.data_ptr());
    backend_->begin_gpu_scope();
    weight_dispatcher_->dispatch_gemm(prefix + "attn_kv_b", latent_ptr, kvb_ptr,
                                      n_tokens, kv_lora, kvb_dim);
    backend_->end_gpu_scope();

    // 6. RoPE over the rope tails — the apply_rope convention (consecutive
    // pairs, angle = pos*freqs[d], cos/sin * mscale) but with freqs built for
    // the rope_dim space (64 in DeepSeek-V2), not head_dim. The shared
    // k-rope rotates once per token (all heads use it, MQA-style).
    if (layer.rope.kind != RopeSpec::Kind::None) {
        std::vector<float> freqs;
        float mscale = 1.0f;
        build_rope_freqs(layer.rope, rope_dim, freqs, mscale);
        const std::vector<int32_t>& positions = current_positions_;
        std::vector<float> cos_v, sin_v;
        for (int64_t t = 0; t < n_tokens; ++t) {
            const float pos = static_cast<float>(positions[static_cast<size_t>(t)]);
            cos_v.resize(static_cast<size_t>(rope_dim / 2));
            sin_v.resize(static_cast<size_t>(rope_dim / 2));
            for (int64_t d = 0; d < rope_dim / 2; ++d) {
                const float angle = pos * freqs[static_cast<size_t>(d)];
                cos_v[static_cast<size_t>(d)] = std::cos(angle) * mscale;
                sin_v[static_cast<size_t>(d)] = std::sin(angle) * mscale;
            }
            float* kr = k_rope_ptr + t * rope_dim;
            for (int64_t d = 0; d < rope_dim / 2; ++d) {
                float k0 = kr[2 * d];
                float k1 = kr[2 * d + 1];
                kr[2 * d]     = k0 * cos_v[static_cast<size_t>(d)] -
                                k1 * sin_v[static_cast<size_t>(d)];
                kr[2 * d + 1] = k1 * cos_v[static_cast<size_t>(d)] +
                                k0 * sin_v[static_cast<size_t>(d)];
            }
            for (int64_t h = 0; h < n_heads; ++h) {
                float* qt = q_ptr + (t * n_heads + h) * head_dim + nope;
                for (int64_t d = 0; d < rope_dim / 2; ++d) {
                    float q0 = qt[2 * d];
                    float q1 = qt[2 * d + 1];
                    qt[2 * d]     = q0 * cos_v[static_cast<size_t>(d)] -
                                    q1 * sin_v[static_cast<size_t>(d)];
                    qt[2 * d + 1] = q1 * cos_v[static_cast<size_t>(d)] +
                                    q0 * sin_v[static_cast<size_t>(d)];
                }
            }
        }
    }

    // 7. Assemble K = [k_nope | k_rope] and V = [v | 0] per head: V is padded
    // to head_dim so the KV cache rows and the flash kernel see a uniform
    // width. The padding scores zero (q·k over head_dim) and is dropped by
    // the step-9 slice.
    Tensor k_full = allocate_scratch({n_tokens * n_heads * head_dim});
    Tensor v_full = allocate_scratch({n_tokens * n_heads * head_dim});
    float* k_out = static_cast<float*>(k_full.data_ptr());
    float* v_out = static_cast<float*>(v_full.data_ptr());
    for (int64_t t = 0; t < n_tokens; ++t) {
        const float* k_nope = kvb_ptr + t * kvb_dim;
        const float* v_src = k_nope + n_heads * nope;
        for (int64_t h = 0; h < n_heads; ++h) {
            float* kd = k_out + (t * n_heads + h) * head_dim;
            std::memcpy(kd, k_nope + h * nope, static_cast<size_t>(nope) * sizeof(float));
            std::memcpy(kd + nope, k_rope_ptr + t * rope_dim,
                        static_cast<size_t>(rope_dim) * sizeof(float));
            float* vd = v_out + (t * n_heads + h) * head_dim;
            std::memcpy(vd, v_src + h * v_dim, static_cast<size_t>(v_dim) * sizeof(float));
            std::memset(vd + v_dim, 0, static_cast<size_t>(head_dim - v_dim) * sizeof(float));
        }
    }

    // 8. Flash attention through the KV cache — the shared D6 grouped path
    // (scale 1/sqrt(head_dim); head_dim is the q/k width, so this is the
    // reference's d_qk scaling).
    Tensor attn_full = allocate_scratch({n_tokens, q_dim});
    run_flash_with_cache(layer_idx, n_tokens, n_heads, n_heads, head_dim,
                         q_ptr, k_out, v_out,
                         static_cast<float*>(attn_full.data_ptr()));

    // 9. Slice each head to its first v_dim (drop the V padding), O projection
    // (n_heads*v_dim -> n_embd), residual add.
    Tensor attn_out = allocate_scratch({n_tokens, n_heads * v_dim});
    float* attn_out_ptr = static_cast<float*>(attn_out.data_ptr());
    const float* attn_full_ptr = static_cast<const float*>(attn_full.data_ptr());
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t h = 0; h < n_heads; ++h) {
            std::memcpy(attn_out_ptr + (t * n_heads + h) * v_dim,
                        attn_full_ptr + (t * n_heads + h) * head_dim,
                        static_cast<size_t>(v_dim) * sizeof(float));
        }
    }
    Tensor attn_proj = allocate_scratch({n_tokens, n_embd});
    float* proj_ptr = static_cast<float*>(attn_proj.data_ptr());
    const float* input_ptr2 = static_cast<const float*>(input.data_ptr());
    float* output_ptr = static_cast<float*>(output.data_ptr());
    backend_->begin_gpu_scope();
    weight_dispatcher_->dispatch_gemm(prefix + "attn_output", attn_out_ptr, proj_ptr,
                                      n_tokens, n_heads * v_dim, n_embd);
    backend_->dispatch_add(input_ptr2, proj_ptr, output_ptr, n_tokens * n_embd);
    backend_->end_gpu_scope();

    LOG_DEBUG("MLA layer %d complete", layer_idx);
}

void TransformerExecutor::apply_qk_norm(int32_t layer_idx, Tensor& q, Tensor& k, int64_t n_tokens) {
    std::string prefix = layer_weight_prefix(layer_idx);
    const auto* q_norm = weight_dispatcher_->get_weight(prefix + "attn_q_norm");
    const auto* k_norm = weight_dispatcher_->get_weight(prefix + "attn_k_norm");
    if (!q_norm && !k_norm) return;  // standard arch — no QK norm
    if (!q_norm || !k_norm) {
        throw std::runtime_error(
            "Layer " + std::to_string(layer_idx) +
            " has only one of attn_q_norm / attn_k_norm (expected both or neither)");
    }

    const LayerSpec& layer = layer_spec(layer_idx);
    int64_t head_dim = layer.attn.head_dim;
    // QK norm is per-head RMSNorm over head_dim dims with the learned scale.
    // The norm weights are stored once (length head_dim) and shared across heads.
    float* qd = static_cast<float*>(q.data_ptr());
    float* kd = static_cast<float*>(k.data_ptr());
    const float* qw = static_cast<const float*>(q_norm->gpu_tensor.data_ptr());
    const float* kw = static_cast<const float*>(k_norm->gpu_tensor.data_ptr());

    int64_t n_heads_q = layer.attn.n_head;
    int64_t n_heads_kv = layer.attn.n_head_kv;
    // One GPU island. Each (token, head) row is an independent RMSNorm over
    // head_dim with a shared scale, so the whole Q (resp. K) tensor is
    // n_tokens*n_heads rows of head_dim — TWO dispatches instead of one per
    // head. The per-head loop was ~243 of the ~438 GPU dispatches/token on
    // LFM2, so the batched form is the biggest single cut in the per-token
    // launch count (each dispatch is a command-buffer commit on Metal).
    // Math is identical: the kernel normalizes each row independently.
    backend_->begin_gpu_scope();
    backend_->dispatch_rms_norm_with_weights(qd, qw, qd, n_tokens * n_heads_q, head_dim);
    backend_->dispatch_rms_norm_with_weights(kd, kw, kd, n_tokens * n_heads_kv, head_dim);
    backend_->end_gpu_scope();
}

void TransformerExecutor::apply_rope(
    Tensor& q,
    Tensor& k,
    const std::vector<int32_t>& positions,
    int64_t n_tokens,
    const LayerSpec& layer)
{
    // NoPE archs (GPT-2): position comes from the learned position table,
    // not from rotating Q/K — nothing to do here.
    if (layer.rope.kind == RopeSpec::Kind::None) return;

    int64_t head_dim = layer.attn.head_dim;
    int64_t n_heads_q = layer.attn.n_head;
    int64_t n_heads_k = layer.attn.n_head_kv;

    // Validate dimensions
    if (n_tokens <= 0) {
        throw std::runtime_error("apply_rope: n_tokens must be > 0");
    }
    if (n_heads_q <= 0) {
        throw std::runtime_error("apply_rope: n_heads must be > 0");
    }
    if (n_heads_k <= 0) {
        throw std::runtime_error("apply_rope: n_kv_heads must be > 0");
    }
    if (head_dim <= 0 || head_dim % 2 != 0) {
        throw std::runtime_error("apply_rope: head_dim must be positive and even");
    }
    if (positions.size() != static_cast<size_t>(n_tokens)) {
        throw std::runtime_error("apply_rope: positions.size() must equal n_tokens");
    }

    // Validate tensor sizes
    int64_t q_expected = n_tokens * n_heads_q * head_dim;
    int64_t k_expected = n_tokens * n_heads_k * head_dim;
    int64_t q_actual = q.shape().size();
    int64_t k_actual = k.shape().size();
    if (q_actual != q_expected) {
        throw std::runtime_error("apply_rope: Q tensor size mismatch: expected " +
            std::to_string(q_expected) + " got " + std::to_string(q_actual));
    }
    if (k_actual != k_expected) {
        throw std::runtime_error("apply_rope: K tensor size mismatch: expected " +
            std::to_string(k_expected) + " got " + std::to_string(k_actual));
    }

    float* q_data = static_cast<float*>(q.data_ptr());
    float* k_data = static_cast<float*>(k.data_ptr());

    // Qwen3.5 (IMROPE): rotate only the first rope.n_rot dims with NeoX pairing
    // (pair j = dims (j, j + n_rot/2)), angle = pos * base^(-2j/n_rot). The text
    // collapse of the reference's IMROPE — t/h/w all use the shared position and
    // the e section is absent (sections[3] == 0), so the interleaved sections
    // reduce to standard NeoX rotation. The remaining head_dim dims are untouched.
    if (layer.rope.n_rot > 0 && layer.rope.neox_pairs) {
        const int64_t n_rot = layer.rope.n_rot;
        if (n_rot % 2 != 0 || n_rot > head_dim) {
            throw std::runtime_error("apply_rope: n_rot must be even and <= head_dim");
        }
        std::vector<float> freqs(static_cast<size_t>(n_rot / 2), 0.0f);
        for (int64_t d = 0; d < n_rot / 2; ++d) {
            freqs[static_cast<size_t>(d)] = std::pow(layer.rope.base,
                                                     -2.0f * static_cast<float>(d) /
                                                         static_cast<float>(n_rot)) *
                                                 layer.rope.scale;
        }
        // The magnitude scale is the YaRN mscale when YaRN is in play (the
        // standard path multiplies cos/sin by mscale; qwen3.5 uses standard).
        float mscale = 1.0f;
        for (int64_t t = 0; t < n_tokens; ++t) {
            const float pos = static_cast<float>(positions[static_cast<size_t>(t)]);
            // Q heads
            for (int64_t h = 0; h < n_heads_q; ++h) {
                float* q_head = q_data + (t * n_heads_q + h) * head_dim;
                for (int64_t d = 0; d < n_rot / 2; ++d) {
                    const float angle = pos * freqs[static_cast<size_t>(d)];
                    const float cos_val = std::cos(angle) * mscale;
                    const float sin_val = std::sin(angle) * mscale;
                    float q0 = q_head[d];
                    float q1 = q_head[d + n_rot / 2];
                    q_head[d] = q0 * cos_val - q1 * sin_val;
                    q_head[d + n_rot / 2] = q1 * cos_val + q0 * sin_val;
                }
            }
            // K heads
            for (int64_t h = 0; h < n_heads_k; ++h) {
                float* k_head = k_data + (t * n_heads_k + h) * head_dim;
                for (int64_t d = 0; d < n_rot / 2; ++d) {
                    const float angle = pos * freqs[static_cast<size_t>(d)];
                    const float cos_val = std::cos(angle) * mscale;
                    const float sin_val = std::sin(angle) * mscale;
                    float k0 = k_head[d];
                    float k1 = k_head[d + n_rot / 2];
                    k_head[d] = k0 * cos_val - k1 * sin_val;
                    k_head[d + n_rot / 2] = k1 * cos_val + k0 * sin_val;
                }
            }
        }
        return;
    }

    // Q and K are in attention layout: [n_tokens, n_heads, head_dim]
    // RoPE uses the convention llama.cpp applies to LLM_ARCH_LLAMA and
    // LLM_ARCH_MINICPM ("normal RoPE, operating on pairs of consecutive
    // head values"): dimension 2d pairs with 2d+1, rotated by angle =
    // pos * freqs[d]. This is NOT the HF-style rotate_half pairing
    // (d, d+head_dim/2): with that pairing the pos-0 (single-key) row
    // stays exact — a single-key softmax is RoPE-blind — while every
    // multi-key score is corrupted (on MiniCPM5-1B " Paris" dropped to
    // rank ~28k). Consecutive pairing matches llama.cpp v0.4.1 top-20
    // logprobs on all 5 prefill rows within 0.003 (verified 2026-11-02).

    // Per-pair frequency table + magnitude scale (standard / NTK / YaRN —
    // see build_rope_freqs). Host fallback for backends that don't
    // advertise the yarn_rope capability; the CPU backend dispatch runs
    // this exact loop.
    std::vector<float> freqs;
    float mscale = 1.0f;
    build_rope_freqs(layer.rope, head_dim, freqs, mscale);
    // gemma4 proportional rope: the frequencies are derived from the shared
    // rope_freqs tensor (one factor per pair) — freqs[d] = theta^d / factors[d]
    // where theta^d is the standard table. The full-layer rope_freqs tensor
    // is [head_dim/2] (8 heads share it).
    if (layer.proportional_rope) {
        const auto* rf = weight_dispatcher_->get_weight("rope_freqs");
        if (!rf || rf->gpu_tensor.device_type() == DeviceType::UNKNOWN) {
            throw std::runtime_error("proportional rope: rope_freqs weight not loaded "
                "(gemma4 full layers)");
        }
        const float* factors = static_cast<const float*>(rf->gpu_tensor.data_ptr());
        const int64_t n_ff = rf->shape.dims.empty() ? 0 : rf->shape.dims[0];
        if (n_ff < head_dim / 2) {
            throw std::runtime_error("proportional rope: rope_freqs width " +
                std::to_string(n_ff) + " < head_dim/2 " + std::to_string(head_dim / 2));
        }
        for (int64_t d = 0; d < head_dim / 2; ++d) {
            freqs[static_cast<size_t>(d)] /= factors[static_cast<size_t>(d)];
        }
    }

    for (int64_t t = 0; t < n_tokens; ++t) {
        const float pos = static_cast<float>(positions[static_cast<size_t>(t)]);

        // Apply to Q heads
        for (int64_t h = 0; h < n_heads_q; ++h) {
            float* q_head = q_data + (t * n_heads_q + h) * head_dim;
            for (int64_t d = 0; d < head_dim / 2; ++d) {
                const float angle = pos * freqs[static_cast<size_t>(d)];
                const float cos_val = std::cos(angle) * mscale;
                const float sin_val = std::sin(angle) * mscale;

                float q0 = q_head[2 * d];
                float q1 = q_head[2 * d + 1];
                q_head[2 * d]     = q0 * cos_val - q1 * sin_val;
                q_head[2 * d + 1] = q1 * cos_val + q0 * sin_val;
            }
        }

        // Apply to K heads
        for (int64_t h = 0; h < n_heads_k; ++h) {
            float* k_head = k_data + (t * n_heads_k + h) * head_dim;
            for (int64_t d = 0; d < head_dim / 2; ++d) {
                const float angle = pos * freqs[static_cast<size_t>(d)];
                const float cos_val = std::cos(angle) * mscale;
                const float sin_val = std::sin(angle) * mscale;

                float k0 = k_head[2 * d];
                float k1 = k_head[2 * d + 1];
                k_head[2 * d]     = k0 * cos_val - k1 * sin_val;
                k_head[2 * d + 1] = k1 * cos_val + k0 * sin_val;
            }
        }
    }
}

Tensor TransformerExecutor::compute_attention(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    int64_t n_tokens,
    int64_t n_heads,
    int64_t n_kv_heads,
    int64_t head_dim)
{
    // Standalone attention computation (used when KV cache is unavailable).
    int64_t seq_k = n_tokens;
    float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    Tensor output = allocate_scratch({n_tokens, n_heads * head_dim});

    // Flash attention kernels accumulate (+=); provide a zeroed output buffer
    // as the Metal kernel also does for its output but the CPU kernel requires.
    float* out_ptr = static_cast<float*>(output.data_ptr());
    backend_->dispatch_fill(0.0f, out_ptr, n_tokens * n_heads * head_dim);

    if (!backend_->capabilities().flash_attention) {
        throw std::runtime_error("compute_attention: no attention kernel available");
    }

    backend_->dispatch_flash_attention(
        static_cast<const float*>(q.data_ptr()),
        static_cast<const float*>(k.data_ptr()),
        static_cast<const float*>(v.data_ptr()),
        static_cast<float*>(output.data_ptr()),
        1, n_heads, n_kv_heads,
        n_tokens, seq_k, head_dim,
        scale, true);

    return output;
}

} // namespace tekom
