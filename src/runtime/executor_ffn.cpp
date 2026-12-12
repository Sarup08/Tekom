// Split from transformer_executor.cpp (QSA task #8, .plan.md 2026-12-05) —
// FFN (dense SwiGLU + MoE) concern of the executor. Mechanical move, no behavior change;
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

void TransformerExecutor::execute_ffn(
    int32_t layer_idx,
    const Tensor& input,
    Tensor& output)
{
    LOG_DEBUG("FFN layer %d start", layer_idx);

    // Pipeline (three variants):
    //   MoE:    execute_ffn_moe (routed experts + shared, M5/M6)
    //   SwiGLU: stage-norm → gate+up GEMV → swiglu → down GEMV → residual
    //   GELU:   stage-norm → up GEMV + up_b → GELU → down GEMV + down_b → residual
    // (GPT-2's plain FFN has no gate projection and uses biases.)

    if (layer_spec(layer_idx).ffn.kind == FFNSpec::Kind::MoE) {
        execute_ffn_moe(layer_idx, input, output);
        return;
    }
    // The norm-residual (MiniMax-01) is only wired for the attention / SSM /
    // MoE paths (every arch that enables it is all-MoE or uses attention). A
    // dense-FFN arch must not set it — fail loud rather than silently use the
    // wrong residual base.
    if (graph_.residual_is_normed) {
        throw std::runtime_error("residual_is_normed is not supported on the "
            "dense FFN path (layer " + std::to_string(layer_idx) + ")");
    }

    std::string prefix = layer_weight_prefix(layer_idx);

    const auto* ffn_norm = weight_dispatcher_->get_weight(prefix + "ffn_norm");
    const auto* gate_proj = weight_dispatcher_->get_weight(prefix + "ffn_gate");
    const auto* up_proj = weight_dispatcher_->get_weight(prefix + "ffn_up");
    const auto* down_proj = weight_dispatcher_->get_weight(prefix + "ffn_down");

    const LayerSpec& layer = layer_spec(layer_idx);
    const bool use_gelu = layer.ffn.act == FFNSpec::Act::GELU;
    const bool use_geglu = layer.ffn.act == FFNSpec::Act::GeGlu;
    // GELU (GPT-2) has no gate projection; SwiGLU/GeGlu needs all four.
    if (!ffn_norm || !up_proj || !down_proj || (!use_gelu && !use_geglu && !gate_proj)) {
        throw std::runtime_error("FFN weights not loaded for layer " + std::to_string(layer_idx));
    }

    int64_t n_embd = graph_.embed.n_embd;
    int64_t n_ff = layer.ffn.n_ff;
    int64_t n_tokens = input.shape().dims[0];

    if (n_ff == 0) {
        throw std::runtime_error("n_ff must be > 0 for FFN");
    }

    LOG_DEBUG("FFN: stage norm");
    // Step 1: stage norm (RMS via backend kernel, or host LayerNorm for GPT-2)
    // with learned weights.
    Tensor normed = allocate_scratch(input.shape());
    const float* input_ptr = static_cast<const float*>(input.data_ptr());
    float* normed_ptr = static_cast<float*>(normed.data_ptr());
    // Norm vectors are F32 in real GGUFs; a quantized norm has no FP32 view
    // and no elementwise path — fail loudly rather than read a null pointer.
    if (ffn_norm->gpu_tensor.device_type() == DeviceType::UNKNOWN) {
        throw std::runtime_error("ffn_norm for layer " + std::to_string(layer_idx) +
            " has no FP32 view (quantized norm weights are not supported)");
    }
    const float* norm_w = static_cast<const float*>(ffn_norm->gpu_tensor.data_ptr());
    const float* norm_b = weight_bias_data(prefix + "ffn_norm_b");
    apply_stage_norm(layer.pre_norm, input_ptr, norm_w, norm_b, normed_ptr, n_tokens, n_embd);

    Tensor ffn_hidden = allocate_scratch({n_tokens, n_ff});
    float* hidden_ptr = static_cast<float*>(ffn_hidden.data_ptr());
    if (use_gelu) {
        // GPT-2 plain FFN: up GEMV → +up_b → GELU (host). No gate tensor.
        LOG_DEBUG("FFN: up proj + GELU");
        weight_dispatcher_->dispatch_gemm(prefix + "ffn_up", normed_ptr, hidden_ptr,
                                          n_tokens, n_embd, n_ff);
        if (const float* up_b = weight_bias_data(prefix + "ffn_up.bias")) {
            for (int64_t t = 0; t < n_tokens; ++t)
                for (int64_t i = 0; i < n_ff; ++i) hidden_ptr[t * n_ff + i] += up_b[i];
        }
        for (int64_t i = 0; i < n_tokens * n_ff; ++i) hidden_ptr[i] = gelu(hidden_ptr[i]);
    } else if (use_geglu) {
        // gemma4 GEGLU (LLM_FFN_GELU + LLM_FFN_PAR): gate + up GEMV, then
        // gelu(gate) ⊙ up (the reference ggml_geglu_split: GLU_GEGLU with the
        // split form, applied to the full gate/up tensors).
        LOG_DEBUG("FFN: gate/up proj (geglu)");
        Tensor gate_out = allocate_scratch({n_tokens, n_ff});
        Tensor up_out = allocate_scratch({n_tokens, n_ff});
        float* gate_ptr = static_cast<float*>(gate_out.data_ptr());
        float* up_ptr = static_cast<float*>(up_out.data_ptr());
        backend_->begin_gpu_scope();
        weight_dispatcher_->dispatch_gemm(prefix + "ffn_gate", normed_ptr, gate_ptr,
                                          n_tokens, n_embd, n_ff);
        weight_dispatcher_->dispatch_gemm(prefix + "ffn_up", normed_ptr, up_ptr,
                                          n_tokens, n_embd, n_ff);
        backend_->end_gpu_scope();
        backend_->synchronize();
        for (int64_t i = 0; i < n_tokens * n_ff; ++i) {
            hidden_ptr[i] = gelu(gate_ptr[i]) * up_ptr[i];
        }
    } else {
        // SwiGLU (Llama/Qwen): gate + up GEMV → swiglu.
        LOG_DEBUG("FFN: gate/up proj");
        Tensor gate_out = allocate_scratch({n_tokens, n_ff});
        Tensor up_out = allocate_scratch({n_tokens, n_ff});
        float* gate_ptr = static_cast<float*>(gate_out.data_ptr());
        float* up_ptr = static_cast<float*>(up_out.data_ptr());
        // GPU island: gate and up are consecutive projections with no host
        // read in between — one device sync for both (no-op on CPU/CUDA).
        backend_->begin_gpu_scope();
        weight_dispatcher_->dispatch_gemm(prefix + "ffn_gate", normed_ptr, gate_ptr,
                                          n_tokens, n_embd, n_ff);
        weight_dispatcher_->dispatch_gemm(prefix + "ffn_up", normed_ptr, up_ptr,
                                          n_tokens, n_embd, n_ff);
        backend_->end_gpu_scope();
        LOG_DEBUG("FFN: SwiGLU");
        // dispatch_swiglu is a single-row elementwise op over hidden_dim floats
        // (see IBackend::dispatch_swiglu and the reference impl), so a 2D
        // [n_tokens, n_ff] buffer must be processed row by row. Passing the whole
        // buffer as one flat vector silently computes only the first row and
        // leaves the rest of `ffn_hidden` uninitialized — which is why 1-token
        // runs looked correct while any multi-token prefill diverged.
        // Rows must NOT be one in-scope island: dispatch_swiglu wraps each
        // row as a sub-range of the gate/up/hidden buffers, and a fresh
        // noCopy sub-range wrap created while an in-scope command buffer is
        // still in flight detaches from the live memory on this OS — the row's
        // write lands in a driver snapshot that is only merged back later, so
        // an in-scope consumer (the down GEMM below) reads a mix of stale and
        // fresh bytes (see MetalBackend::wrap_buffer). Out-of-scope dispatches
        // wait per row, so every wrap is created with the queue idle.
        // ponytail: one round trip per row; replace with a batched multi-row
        // kernel if dispatch count dominates prefill in a profile.
        for (int64_t t = 0; t < n_tokens; ++t) {
            backend_->dispatch_swiglu(gate_ptr + t * n_ff, up_ptr + t * n_ff,
                                      hidden_ptr + t * n_ff, n_ff);
        }
    }

    LOG_DEBUG("FFN: down_proj");
    Tensor ffn_output = allocate_scratch({n_tokens, n_embd});
    float* down_ptr = static_cast<float*>(ffn_output.data_ptr());
    // GELU (GPT-2) adds the down bias on the host, which breaks the GPU
    // island; SwiGLU has no down bias.
    const float* down_b = use_gelu ? weight_bias_data(prefix + "ffn_down.bias") : nullptr;
    const float* input_ptr2 = static_cast<const float*>(input.data_ptr());
    float* output_ptr = static_cast<float*>(output.data_ptr());
    if (down_b) {
        weight_dispatcher_->dispatch_gemm(prefix + "ffn_down", hidden_ptr, down_ptr,
                                          n_tokens, n_ff, n_embd);
        for (int64_t t = 0; t < n_tokens; ++t)
            for (int64_t i = 0; i < n_embd; ++i) down_ptr[t * n_embd + i] += down_b[i];
        // (M7: the residual add was missing here, too — the GELU/FFN sublayer
        // of every biased arch was a silent no-op.)
    } else {
        // Down projection (and, below, the residual add) are GPU dispatches.
        backend_->begin_gpu_scope();
        weight_dispatcher_->dispatch_gemm(prefix + "ffn_down", hidden_ptr, down_ptr,
                                          n_tokens, n_ff, n_embd);
        backend_->end_gpu_scope();
    }
    // gemma4 (Track 3): ffn_post_norm — RMS with learned weight applied to
    // the down-projection output, before the residual add.
    if (layer.ffn_post_norm.kind == NormKind::RMS) {
        const auto* w = weight_dispatcher_->get_weight(prefix + "ffn_post_norm");
        if (!w || w->gpu_tensor.device_type() == DeviceType::UNKNOWN) {
            throw std::runtime_error("ffn_post_norm not loaded for layer " +
                std::to_string(layer_idx));
        }
        const float* pw = static_cast<const float*>(w->gpu_tensor.data_ptr());
        backend_->begin_gpu_scope();
        backend_->dispatch_rms_norm_with_weights(down_ptr, pw, down_ptr, n_tokens, n_embd, graph_.norm_eps);
        backend_->end_gpu_scope();
    }
    // Residual add. granitehybrid scales the sublayer output first
    // (residual_multiplier applies to every sublayer, not just attention/SSM).
    if (graph_.residual_scale != 1.0f) {
        if (backend_->gpu_scope_active()) backend_->synchronize();
        for (int64_t i = 0; i < n_tokens * n_embd; ++i)
            down_ptr[i] *= graph_.residual_scale;
    }
    backend_->begin_gpu_scope();
    backend_->dispatch_add(input_ptr2, down_ptr, output_ptr, n_tokens * n_embd);
    backend_->end_gpu_scope();

    LOG_DEBUG("FFN layer %d complete", layer_idx);
}

void TransformerExecutor::execute_ffn_moe(
    int32_t layer_idx,
    const Tensor& input,
    Tensor& output,
    bool do_residual)
{
    LOG_DEBUG("MoE FFN layer %d start", layer_idx);
    std::string prefix = layer_weight_prefix(layer_idx);
    const FFNSpec& ffn = layer_spec(layer_idx).ffn;

    if (ffn.n_experts <= 0 || ffn.top_k <= 0 || ffn.top_k > ffn.n_experts) {
        throw std::runtime_error("MoE layer " + std::to_string(layer_idx) +
            " has invalid n_experts/top_k (" + std::to_string(ffn.n_experts) +
            "/" + std::to_string(ffn.top_k) + ")");
    }

    const auto* ffn_norm = weight_dispatcher_->get_weight(prefix + "ffn_norm");
    const auto* router_w = weight_dispatcher_->get_weight(prefix + "ffn_gate_inp");
    // Fused gate_up (Inkling): one [·, 2·n_ff] weight; separate (every other
    // arch): distinct gate/up weights.
    const auto* gate_up_exps = weight_dispatcher_->get_weight(prefix + "ffn_gate_up_exps");
    const auto* gate_exps = weight_dispatcher_->get_weight(prefix + "ffn_gate_exps");
    const auto* up_exps = weight_dispatcher_->get_weight(prefix + "ffn_up_exps");
    const auto* down_exps = weight_dispatcher_->get_weight(prefix + "ffn_down_exps");
    const bool missing_up = ffn.gate_up_fused ? !gate_up_exps
                                              : (!gate_exps || !up_exps);
    // qwen4 is the one arch with NO per-layer ffn_norm tensor: its HC mix
    // applies hc_ffn_norm (grouped RMS) and hands the FFN the normed mix
    // (reference: build_hc_mix(..., hc_ffn_norm, ...) feeds
    // build_layer_ffn directly). Every other MoE arch carries ffn_norm.
    const bool pre_normed = graph_.qwen4.active;
    if ((!ffn_norm && !pre_normed) || !router_w || !down_exps || missing_up) {
        throw std::runtime_error("MoE FFN weights not loaded for layer " +
            std::to_string(layer_idx));
    }

    // Biases (gpt-oss: all present; every other arch has none -> nullptr, no-op).
    // F32 in the GGUF; weight_bias_data throws if present-but-quantized.
    const float* router_b = weight_bias_data(prefix + "ffn_gate_inp_b");
    const float* gate_exp_b = weight_bias_data(prefix + "ffn_gate_exps_b");
    const float* up_exp_b = weight_bias_data(prefix + "ffn_up_exps_b");
    const float* down_exp_b = weight_bias_data(prefix + "ffn_down_exps_b");

    const int64_t n_embd = graph_.embed.n_embd;
    const int64_t n_ff = ffn.n_ff;            // per-expert width
    const int64_t n_experts = ffn.n_experts;
    const int64_t top_k = ffn.top_k;
    const int64_t n_tokens = input.shape().dims[0];

    // Step 1: stage norm (same as the dense FFN). qwen4: the HC mix already
    // applied hc_ffn_norm — pass the mix through untouched.
    Tensor normed = allocate_scratch(input.shape());
    const float* input_ptr = static_cast<const float*>(input.data_ptr());
    float* normed_ptr = static_cast<float*>(normed.data_ptr());
    if (pre_normed) {
        std::memcpy(normed_ptr, input_ptr, sizeof(float) *
                    static_cast<size_t>(n_tokens) * static_cast<size_t>(n_embd));
    } else {
        if (ffn_norm->gpu_tensor.device_type() == DeviceType::UNKNOWN) {
            throw std::runtime_error("ffn_norm for layer " + std::to_string(layer_idx) +
                " has no FP32 view (quantized norm weights are not supported)");
        }
        const float* norm_w = static_cast<const float*>(ffn_norm->gpu_tensor.data_ptr());
        const float* norm_b = weight_bias_data(prefix + "ffn_norm_b");
        apply_stage_norm(layer_spec(layer_idx).pre_norm, input_ptr, norm_w, norm_b,
                         normed_ptr, n_tokens, n_embd);
    }

    // Step 2: router logits [M, E].
    Tensor router_logits = allocate_scratch({n_tokens, n_experts});
    float* logits_ptr = static_cast<float*>(router_logits.data_ptr());
    weight_dispatcher_->dispatch_gemm(prefix + "ffn_gate_inp", normed_ptr,
                                      logits_ptr, n_tokens, n_embd, n_experts);

    // Step 3: per-token routing. Three flavors:
    //   DeepSeek-V2 (route_softmax=false, not Situ): sigmoid on ALL logits →
    //       top-k → normalize the k weights.
    //   Granite (route_softmax=true, not Situ): top-k by RAW logits (tie → lower
    //       index) → softmax over just the k selected logits.
    //   Situ (Inkling): sigmoid over all → top-k by (sigmoid + exp_probs_b)
    //       (the bias shifts SELECTION only) → weight = the UNBIASED sigmoid of
    //       the selected, normalized by (Σ + 1e-20). (llama build_moe_ffn,
    //       LLM_FFN_SITU / SIGMOID gating.)
    // Host-side; sync first so a GPU-computed router is drained.
    const bool route_softmax = ffn.route_softmax;
    const bool situ = ffn.act == FFNSpec::Act::Situ;
    const float* situ_sel_b =
        situ ? weight_bias_data(prefix + "ffn_exp_probs_b") : nullptr;
    backend_->synchronize();
    std::vector<std::vector<std::pair<int64_t, float>>> per_expert(
        static_cast<size_t>(n_experts));
    std::vector<std::pair<float, int64_t>> scores(static_cast<size_t>(n_experts));
    std::vector<float> sig(static_cast<size_t>(n_experts));  // unbiased sigmoid
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t e = 0; e < n_experts; ++e) {
            const float logit =
                logits_ptr[t * n_experts + e] + (router_b ? router_b[e] : 0.0f);
            const float s = 1.0f / (1.0f + std::exp(-logit));
            sig[static_cast<size_t>(e)] = s;
            scores[static_cast<size_t>(e)] =
                {situ ? s + (situ_sel_b ? situ_sel_b[e] : 0.0f)
                      : (route_softmax ? logit : s),
                 e};
        }
        std::partial_sort(scores.begin(), scores.begin() + static_cast<long>(top_k),
                          scores.end(), [](const auto& a, const auto& b) {
                              if (a.first != b.first) return a.first > b.first;
                              return a.second < b.second;
                          });
        // Softmax over the selected logits (Granite); the selected max is
        // scores[0] (the sort is descending) — subtract it for stability.
        const float max_l = scores[static_cast<size_t>(0)].first;
        float sum = 0.0f;
        for (int64_t i = 0; i < top_k; ++i) {
            sum += situ
                ? sig[static_cast<size_t>(scores[static_cast<size_t>(i)].second)]
                : (route_softmax
                       ? std::exp(scores[static_cast<size_t>(i)].first - max_l)
                       : scores[static_cast<size_t>(i)].first);
        }
        for (int64_t i = 0; i < top_k; ++i) {
            const float w =
                situ
                    ? sig[static_cast<size_t>(
                            scores[static_cast<size_t>(i)].second)] /
                          (sum + 1e-20f)
                    : (route_softmax
                           ? std::exp(scores[static_cast<size_t>(i)].first - max_l) / sum
                           : scores[static_cast<size_t>(i)].first / sum);
            per_expert[static_cast<size_t>(
                scores[static_cast<size_t>(i)].second)]
                .push_back({t, w});
        }
    }

    // Per-expert work buffers, sized to the worst case (every token routed to
    // one expert) and reused across experts — allocate_scratch is a fresh
    // allocation, so per-expert allocation would be a malloc storm.
    Tensor x_e = allocate_scratch({n_tokens, n_embd});
    Tensor gate_e = allocate_scratch({n_tokens, n_ff});
    Tensor up_e = allocate_scratch({n_tokens, n_ff});
    Tensor h_e = allocate_scratch({n_tokens, n_ff});
    Tensor out_e = allocate_scratch({n_tokens, n_embd});
    // Fused gate_up (Inkling): one [·, 2·n_ff] GEMM holds gate (first n_ff)
    // and up (next n_ff) per row. Only used when ffn.gate_up_fused.
    Tensor gu_e = allocate_scratch({n_tokens, 2 * n_ff});
    float* x_e_ptr = static_cast<float*>(x_e.data_ptr());
    float* gate_e_ptr = static_cast<float*>(gate_e.data_ptr());
    float* up_e_ptr = static_cast<float*>(up_e.data_ptr());
    float* h_e_ptr = static_cast<float*>(h_e.data_ptr());
    float* out_e_ptr = static_cast<float*>(out_e.data_ptr());
    float* gu_e_ptr = static_cast<float*>(gu_e.data_ptr());
    const bool gate_up_fused = ffn.gate_up_fused;
    const int64_t gu_stride = gate_up_fused ? 2 * n_ff : n_ff;

    // gpt-oss uses SwiGLU-OAI; Inkling uses Situ; every other arch uses plain
    // SwiGLU (the dense GELU path never reaches MoE). Selected once per layer.
    auto apply_act = [this, &ffn](const float* g, const float* u, float* h, int64_t n) {
        if (ffn.act == FFNSpec::Act::SwiGLU_OAI) {
            backend_->dispatch_swiglu_oai(g, u, h, n);
        } else if (ffn.act == FFNSpec::Act::Situ) {
            // situ(g,u) = [β·tanh(g/β)·σ(g)] · [lb·tanh(u/lb)] (llama LLM_FFN_SITU).
            const float beta = graph_.inkling.situ_beta;
            const float lb = graph_.inkling.situ_linear_beta;
            for (int64_t i = 0; i < n; ++i) {
                const float gate = g[i];
                const float a = beta * std::tanh(gate / beta) *
                                (1.0f / (1.0f + std::exp(-gate)));
                const float b = (lb > 0.0f) ? lb * std::tanh(u[i] / lb) : u[i];
                h[i] = a * b;
            }
        } else {
            backend_->dispatch_swiglu(g, u, h, n);
        }
    };

    // Step 4: accumulate into moe_out. Shared expert(s) — fused into one
    // width-`shared_width` tensor, which is mathematically one plain SwiGLU
    // (stacked-row down = the sum of the per-expert downs) — write the result
    // over moe_out; with no shared experts, zero it first.
    Tensor moe_out = allocate_scratch(input.shape());
    float* moe_ptr = static_cast<float*>(moe_out.data_ptr());
    if (ffn.shared_width > 0) {
        const auto* gate_sh = weight_dispatcher_->get_weight(prefix + "ffn_gate_shexp");
        const auto* up_sh = weight_dispatcher_->get_weight(prefix + "ffn_up_shexp");
        const auto* down_sh = weight_dispatcher_->get_weight(prefix + "ffn_down_shexp");
        if (!gate_sh || !up_sh || !down_sh) {
            throw std::runtime_error("MoE shared-expert weights not loaded for layer " +
                std::to_string(layer_idx));
        }
        const int64_t sw = ffn.shared_width;
        Tensor gate_sh_t = allocate_scratch({n_tokens, sw});
        Tensor up_sh_t = allocate_scratch({n_tokens, sw});
        Tensor h_sh_t = allocate_scratch({n_tokens, sw});
        float* gate_sh_ptr = static_cast<float*>(gate_sh_t.data_ptr());
        float* up_sh_ptr = static_cast<float*>(up_sh_t.data_ptr());
        float* h_sh_ptr = static_cast<float*>(h_sh_t.data_ptr());
        backend_->begin_gpu_scope();
        weight_dispatcher_->dispatch_gemm(prefix + "ffn_gate_shexp", normed_ptr,
                                          gate_sh_ptr, n_tokens, n_embd, sw);
        weight_dispatcher_->dispatch_gemm(prefix + "ffn_up_shexp", normed_ptr,
                                          up_sh_ptr, n_tokens, n_embd, sw);
        backend_->end_gpu_scope();
        // SwiGLU wraps per-row sub-ranges of the gate/up buffers; a fresh
        // noCopy mapping of an address a same-scope dispatch is still writing
        // snapshots stale bytes on this OS (see MetalBackend::wrap_buffer).
        // Drain the gate/up GEMMs first — same pattern as execute_ffn.
        // Row loop out-of-scope: same noCopy sub-range hazard as
        // execute_ffn — each swiglu waits, so the down GEMM's wraps see
        // drained memory.
        for (int64_t t = 0; t < n_tokens; ++t) {
            apply_act(gate_sh_ptr + t * sw, up_sh_ptr + t * sw,
                      h_sh_ptr + t * sw, sw);
        }
        backend_->begin_gpu_scope();
        weight_dispatcher_->dispatch_gemm(prefix + "ffn_down_shexp", h_sh_ptr,
                                          moe_ptr, n_tokens, sw, n_embd);
        backend_->end_gpu_scope();
        backend_->synchronize();
        // Qwen4: the shared expert has a sigmoid gate (ffn_gate_inp_shexp @
        // input → one scalar per token → multiply). Other archs leave the
        // shared expert unweighted.
        if (graph_.qwen4.active) {
            const auto* sh_gate_w = weight_dispatcher_->get_weight(
                prefix + "ffn_gate_inp_shexp");
            if (sh_gate_w) {
                Tensor sh_gate = allocate_scratch({n_tokens, 1});
                float* sh_gate_ptr = static_cast<float*>(sh_gate.data_ptr());
                backend_->begin_gpu_scope();
                weight_dispatcher_->dispatch_gemm(prefix + "ffn_gate_inp_shexp",
                                                  normed_ptr, sh_gate_ptr,
                                                  n_tokens, n_embd, 1);
                backend_->end_gpu_scope();
                backend_->synchronize();
                auto sigmoid = [](float x) { return 1.0f / (1.0f + std::expf(-x)); };
                for (int64_t t = 0; t < n_tokens; ++t) {
                    const float g = sigmoid(sh_gate_ptr[t]);
                    for (int64_t i = 0; i < n_embd; ++i)
                        moe_ptr[t * n_embd + i] *= g;
                }
            }
        }
    } else {
        std::memset(moe_ptr, 0,
                    static_cast<size_t>(n_tokens) * static_cast<size_t>(n_embd) *
                        sizeof(float));
    }

    // Per-expert weight scales (Inkling-2). The GGUF stores ffn_gate_up_exps.scale
    // and ffn_down_exps.scale ([n_experts] FP32); upstream applies them as the
    // expert GEMM weight scale (ggml_mul_mat_id_ext w_s). The raw dequant of the
    // IQ1_S / Q2_0 experts is ~20000x too large without them — they must be
    // applied or the situ saturates and the MoE output blows up. Optional: absent
    // for archs without per-expert scales (the FP32 synthetic test never has one).
    const auto* gu_scale_w =
        weight_dispatcher_->get_weight(prefix + "ffn_gate_up_exps.scale");
    const auto* dn_scale_w =
        weight_dispatcher_->get_weight(prefix + "ffn_down_exps.scale");
    const float* gu_scale =
        (gu_scale_w && gu_scale_w->gpu_tensor.device_type() != DeviceType::UNKNOWN)
            ? static_cast<const float*>(gu_scale_w->gpu_tensor.data_ptr())
            : nullptr;
    const float* dn_scale =
        (dn_scale_w && dn_scale_w->gpu_tensor.device_type() != DeviceType::UNKNOWN)
            ? static_cast<const float*>(dn_scale_w->gpu_tensor.data_ptr())
            : nullptr;

    // Step 5: routed experts, expert-major. Each expert sees exactly the
    // tokens that routed to it (one batched GEMM set per expert); its output
    // is scaled per token and added to moe_out.
    for (int64_t e = 0; e < n_experts; ++e) {
        const auto& sel = per_expert[static_cast<size_t>(e)];
        if (sel.empty()) continue;
        const int64_t m_e = static_cast<int64_t>(sel.size());
        // Gather into COMPACTED rows 0..m_e-1 (the expert GEMM reads the
        // first m_e rows; the scatter below maps row j back to token
        // sel[j].first). Writing to sel[j].first instead leaves rows >= m_e
        // unwritten when a selected token's index exceeds its expert's batch
        // size — its expert contribution would silently come out zero.
        for (int64_t j = 0; j < m_e; ++j) {
            std::memcpy(x_e_ptr + j * n_embd,
                        normed_ptr + sel[static_cast<size_t>(j)].first * n_embd,
                        static_cast<size_t>(n_embd) * sizeof(float));
        }
        // Fused gate_up (Inkling): one [·, 2·n_ff] GEMM; gate = first n_ff of
        // each row, up = the next n_ff. Otherwise the two separate expert GEMMs.
        float* gate_row0 = gate_e_ptr;
        float* up_row0 = up_e_ptr;
        backend_->begin_gpu_scope();
        if (gate_up_fused) {
            weight_dispatcher_->dispatch_gemm_expert(prefix + "ffn_gate_up_exps", e,
                                                     x_e_ptr, gu_e_ptr, m_e, n_embd, 2 * n_ff);
            gate_row0 = gu_e_ptr;
            up_row0 = gu_e_ptr + n_ff;
        } else {
            weight_dispatcher_->dispatch_gemm_expert(prefix + "ffn_gate_exps", e,
                                                     x_e_ptr, gate_e_ptr, m_e, n_embd, n_ff);
            weight_dispatcher_->dispatch_gemm_expert(prefix + "ffn_up_exps", e,
                                                     x_e_ptr, up_e_ptr, m_e, n_embd, n_ff);
        }
        backend_->end_gpu_scope();
        // Per-expert weight scale on the gate_up output, applied BEFORE the
        // (nonlinear) situ — upstream folds it into the expert GEMM (w_s).
        if (gu_scale) {
            const float s = gu_scale[static_cast<size_t>(e)];
            if (gate_up_fused) {
                for (int64_t i = 0; i < m_e * 2 * n_ff; ++i) gu_e_ptr[i] *= s;
            } else {
                for (int64_t i = 0; i < m_e * n_ff; ++i) {
                    gate_e_ptr[i] *= s;
                    up_e_ptr[i] *= s;
                }
            }
        }
        // Per-expert gate/up bias (gpt-oss): host-side add to the drained GEMM
        // output (the scope above completed, so gate/up are final in unified
        // memory — same pattern as the out_e scatter-add below).
        if (gate_exp_b || up_exp_b) {
            const float* gb = gate_exp_b + e * n_ff;
            const float* ub = up_exp_b + e * n_ff;
            for (int64_t j = 0; j < m_e; ++j) {
                float* gr = gate_row0 + j * gu_stride;
                float* ur = up_row0 + j * gu_stride;
                for (int64_t i = 0; i < n_ff; ++i) {
                    if (gb) gr[i] += gb[i];
                    if (ub) ur[i] += ub[i];
                }
            }
        }
        // Row sub-ranges: out-of-scope (see execute_ffn) — each swiglu wraps
        // its row as a fresh noCopy sub-range, which must not be created while
        // an in-scope command buffer is in flight (stale-snapshot hazard), and
        // the down GEMM reads the parent buffer in its own scope below.
        for (int64_t j = 0; j < m_e; ++j) {
            apply_act(gate_row0 + j * gu_stride, up_row0 + j * gu_stride,
                      h_e_ptr + j * n_ff, n_ff);
        }
        backend_->begin_gpu_scope();
        weight_dispatcher_->dispatch_gemm_expert(prefix + "ffn_down_exps", e,
                                                 h_e_ptr, out_e_ptr, m_e, n_ff, n_embd);
        backend_->end_gpu_scope();
        backend_->synchronize();  // host scatter-add reads out_e
        // Per-expert weight scale on the down output (upstream w_s on the expert GEMM).
        if (dn_scale) {
            const float s = dn_scale[static_cast<size_t>(e)];
            for (int64_t i = 0; i < m_e * n_embd; ++i) out_e_ptr[i] *= s;
        }
        const float* db = down_exp_b ? down_exp_b + e * n_embd : nullptr;
        for (int64_t j = 0; j < m_e; ++j) {
            const auto& tok = sel[static_cast<size_t>(j)];
            float* dst = moe_ptr + tok.first * n_embd;
            const float* src = out_e_ptr + j * n_embd;
            // routed_scaling_factor (Kimi-Linear 2.446): scales the routed
            // experts' weighted sum only — the shared expert(s) are unscaled.
            const float w = tok.second * ffn.expert_weights_scale;
            for (int64_t i = 0; i < n_embd; ++i)
                dst[i] += w * (src[i] + (db ? db[i] : 0.0f));
        }
    }

    // Step 6: residual add. MiniMax-01 norm-residual: out = sublayer(n) + s*n,
    // where n = the stage-normed input (`normed`, step 1) and s = residual_scale
    // — the raw input is NOT in the residual. Otherwise in + [s·]sublayer
    // (granitehybrid scales the sublayer output first). Skipped when
    // do_residual=false (the caller owns the residual — Inkling applies its
    // ffn_post_conv + ffn_inp add on the bare MoE sublayer).
    float* output_ptr = static_cast<float*>(output.data_ptr());
    if (!do_residual) {
        std::memcpy(output_ptr, moe_ptr,
                    static_cast<size_t>(n_tokens) * static_cast<size_t>(n_embd) *
                        sizeof(float));
    } else if (graph_.residual_is_normed) {
        for (int64_t i = 0; i < n_tokens * n_embd; ++i)
            output_ptr[i] = moe_ptr[i] + graph_.residual_scale * normed_ptr[i];
    } else {
        if (graph_.residual_scale != 1.0f) {
            for (int64_t i = 0; i < n_tokens * n_embd; ++i)
                moe_ptr[i] *= graph_.residual_scale;
        }
        backend_->dispatch_add(input_ptr, moe_ptr, output_ptr, n_tokens * n_embd);
    }

    LOG_DEBUG("MoE FFN layer %d complete", layer_idx);
}

} // namespace tekom
