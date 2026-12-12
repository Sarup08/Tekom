// Split from transformer_executor.cpp (QSA task #8, .plan.md 2026-12-05) —
// Inkling-2 looped layer (depth-mix, control, looped forward) concern of the executor. Mechanical move, no behavior change;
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

// ── Inkling-2 (inkling2_loop) ─────────────────────────────────────────────

// Depth-mix (attention/FFN residual mixing): soft-attention over the
// RMS-normed block-checkpoint stack (the blocks, LAST-FIRST) plus the current
// stream, with `n_queries` learned query rows. states[s] = norm(blocks.back())
// for s=0, …, norm(blocks.front()) for s=n_blocks-1, norm(cur) for s=n_blocks.
// out[q,t] = Σ_s softmax_s( (states_s·query_q)/√n_embd ) · states_s. Returns
// [n_queries, n_tokens, n_embd]. (Reference mix / mix_stack.)
Tensor TransformerExecutor::inkling_mix(
    const std::vector<Tensor>& blocks, const Tensor& cur,
    const float* query, int64_t n_queries,
    int64_t n_tokens, int64_t n_embd)
{
    const float eps = 1e-6f;
    Tensor out = allocate_scratch({n_queries * n_tokens, n_embd});
    const int64_t n_blocks = static_cast<int64_t>(blocks.size());
    const int64_t n_states = n_blocks + 1;
    const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(n_embd));

    std::vector<float> normed(static_cast<size_t>(n_states) * static_cast<size_t>(n_embd));
    std::vector<float> w(static_cast<size_t>(n_states));
    for (int64_t t = 0; t < n_tokens; ++t) {
        // RMS-normalize each state once (reused for the score and the sum).
        for (int64_t s = 0; s < n_states; ++s) {
            const Tensor& st =
                (s < n_blocks) ? blocks[static_cast<size_t>(n_blocks - 1 - s)] : cur;
            const float* sp = static_cast<const float*>(st.data_ptr()) + t * n_embd;
            double ss = 0.0;
            for (int64_t i = 0; i < n_embd; ++i) ss += static_cast<double>(sp[i]) * sp[i];
            const float inv = 1.0f /
                std::sqrt(static_cast<float>(ss / static_cast<double>(n_embd)) + eps);
            float* nr = normed.data() + s * n_embd;
            for (int64_t i = 0; i < n_embd; ++i) nr[i] = sp[i] * inv;
        }
        for (int64_t q = 0; q < n_queries; ++q) {
            const float* qv = query + q * n_embd;
            float max_s = -1e30f;
            for (int64_t s = 0; s < n_states; ++s) {
                const float* nr = normed.data() + s * n_embd;
                float dot = 0.0f;
                for (int64_t i = 0; i < n_embd; ++i) dot += nr[i] * qv[i];
                w[static_cast<size_t>(s)] = dot * inv_sqrt;
                if (w[static_cast<size_t>(s)] > max_s) max_s = w[static_cast<size_t>(s)];
            }
            double sum = 0.0;
            for (int64_t s = 0; s < n_states; ++s) {
                w[static_cast<size_t>(s)] = std::exp(w[static_cast<size_t>(s)] - max_s);
                sum += w[static_cast<size_t>(s)];
            }
            float* orow = static_cast<float*>(out.data_ptr()) +
                          (q * n_tokens + t) * n_embd;
            std::fill(orow, orow + n_embd, 0.0f);
            for (int64_t s = 0; s < n_states; ++s) {
                const float ws = w[static_cast<size_t>(s)] / static_cast<float>(sum);
                const float* nr = normed.data() + s * n_embd;
                for (int64_t i = 0; i < n_embd; ++i) orow[i] += ws * nr[i];
            }
        }
    }
    return out;
}

// Cross-pass control (passes 2+): (1-forget)·cur + gain·message, where
// gate = rms_norm([cur; message]) (2·n_embd), gate = ctrl_down @ gate (rank),
// gain = tanh(ctrl_gain @ gate), forget = tanh(ctrl_forget @ gate). The LoRA
// matrices are the physical layer's loop_<c>_ctrl_{down,gain,forget}. In-place
// on cur; message is [4, n_tokens, n_embd]. (Reference control.)
void TransformerExecutor::inkling_control(
    float* cur, const float* message, int32_t physical,
    int32_t ctrl, int64_t n_tokens, int64_t n_embd)
{
    const float eps = 1e-6f;
    std::string prefix = layer_weight_prefix(physical);
    const char* names[4] = {"q", "k", "v", "ffn"};
    const std::string cn = names[ctrl];
    const auto* down = weight_dispatcher_->get_weight(prefix + "loop_" + cn + "_ctrl_down");
    const auto* gain_w = weight_dispatcher_->get_weight(prefix + "loop_" + cn + "_ctrl_gain");
    const auto* forget_w = weight_dispatcher_->get_weight(prefix + "loop_" + cn + "_ctrl_forget");
    if (!down || !gain_w || !forget_w)
        throw std::runtime_error("Inkling control weights not loaded for layer " +
                                 std::to_string(physical));
    const int64_t rank = down->shape.dims.size() >= 2 ? down->shape.dims[1] : 0;
    if (rank <= 0)
        throw std::runtime_error("Inkling control down rank is invalid for layer " +
                                 std::to_string(physical));
    const float* msg = message + ctrl * n_tokens * n_embd;

    // gate = rms_norm([cur; msg]) over 2·n_embd.
    Tensor gate = allocate_scratch({n_tokens, 2 * n_embd});
    float* gate_ptr = static_cast<float*>(gate.data_ptr());
    for (int64_t t = 0; t < n_tokens; ++t) {
        const float* cp = cur + t * n_embd;
        const float* mp = msg + t * n_embd;
        double ss = 0.0;
        for (int64_t i = 0; i < n_embd; ++i)
            ss += static_cast<double>(cp[i]) * cp[i] +
                  static_cast<double>(mp[i]) * mp[i];
        const float inv = 1.0f /
            std::sqrt(static_cast<float>(ss / static_cast<double>(2 * n_embd)) + eps);
        float* gr = gate_ptr + t * 2 * n_embd;
        for (int64_t i = 0; i < n_embd; ++i) {
            gr[i] = cp[i] * inv;
            gr[n_embd + i] = mp[i] * inv;
        }
    }
    Tensor g = allocate_scratch({n_tokens, rank});
    Tensor gain_t = allocate_scratch({n_tokens, n_embd});
    Tensor forget_t = allocate_scratch({n_tokens, n_embd});
    {
        backend_->begin_gpu_scope();
        weight_dispatcher_->dispatch_gemm(prefix + "loop_" + cn + "_ctrl_down", gate_ptr,
                                          static_cast<float*>(g.data_ptr()), n_tokens, 2 * n_embd, rank);
        weight_dispatcher_->dispatch_gemm(prefix + "loop_" + cn + "_ctrl_gain",
                                          static_cast<float*>(g.data_ptr()),
                                          static_cast<float*>(gain_t.data_ptr()), n_tokens, rank, n_embd);
        weight_dispatcher_->dispatch_gemm(prefix + "loop_" + cn + "_ctrl_forget",
                                          static_cast<float*>(g.data_ptr()),
                                          static_cast<float*>(forget_t.data_ptr()), n_tokens, rank, n_embd);
        backend_->end_gpu_scope();
        backend_->synchronize();
    }
    const float* gain_ptr = static_cast<const float*>(gain_t.data_ptr());
    const float* forget_ptr = static_cast<const float*>(forget_t.data_ptr());
    for (int64_t t = 0; t < n_tokens; ++t) {
        float* cp = cur + t * n_embd;
        const float* mp = msg + t * n_embd;
        for (int64_t i = 0; i < n_embd; ++i) {
            const float gn = std::tanh(gain_ptr[t * n_embd + i]);
            const float ft = std::tanh(forget_ptr[t * n_embd + i]);
            cp[i] = (1.0f - ft) * cp[i] + gn * mp[i];
        }
    }
}

// One Inkling-2 layer (reference llama_model_inkling2::graph::build_layer). The
// batched stages (depth-mix, control, stage norm, the Q/K/V/R/sink/gate/dyn
// projections, the qk/rel clips, the relative-bias table) run over all tokens;
// the causal short convs, the K/V clips + rms, and the causal attention run as
// a per-token scan (each token attends to every earlier token in the batch),
// updating the per-slot conv state and appending the conv'd K/V to the per-slot
// KV buffer. All weights are the PHYSICAL layer's; the KV/conv state is the
// cache SLOT's.
Tensor TransformerExecutor::execute_inkling_layer(
    int32_t visit, int32_t physical, int32_t ip,
    const Tensor& cur_in, std::vector<Tensor>& blocks,
    const Tensor* message)
{
    const InklingSpec& ink = graph_.inkling;
    const AttentionSpec& a = layer_spec(physical).attn;
    const int64_t n_embd = graph_.embed.n_embd;
    const int64_t n_head = a.n_head;
    const int64_t n_kv = a.n_head_kv;
    const int64_t head = a.head_dim;
    const int64_t n_embd_k_gqa = n_kv * head;
    const int64_t n_conv = ink.attn_conv_k;
    const int64_t ntail = n_conv - 1;
    const int64_t n_rel = ink.relative_length;
    const int64_t n_tokens = cur_in.shape().dims[0];
    const bool is_swa = !a.full_attn;
    const int64_t n_swa = a.window;                 // SWA width (0 for full)
    const float eps = graph_.norm_eps;
    const float inv_sqrt_head = 1.0f / std::sqrt(static_cast<float>(head));
    std::string prefix = layer_weight_prefix(physical);

    // Per-(visit, seq) persistent state (sized + zeroed in run_inkling_forward;
    // ADR 0018): row t reads/appends ITS sequence's column. Rows of one
    // sequence stay sequential within it (batch order = position order), so
    // interleaved sequences never share a conv state or KV buffer.
    const SlotGroups sg = batch_rows_by_slot(n_tokens);
    std::vector<std::vector<float>>& conv_by_seq =
        inkling_conv_[static_cast<size_t>(visit)];
    std::vector<std::vector<float>>& kv_k_by_seq =
        inkling_k_[static_cast<size_t>(visit)];
    std::vector<std::vector<float>>& kv_v_by_seq =
        inkling_v_[static_cast<size_t>(visit)];
    std::vector<int64_t>& nkv_by_seq = inkling_nkv_[static_cast<size_t>(visit)];
    // Per-row sequence + absolute KV position: P = nkv (rows before this
    // batch) + the row's within-sequence index.
    std::vector<int32_t> row_seq(static_cast<size_t>(n_tokens), 0);
    std::vector<int64_t> row_P(static_cast<size_t>(n_tokens), 0);
    for (int32_t s : sg.slots) {
        const std::vector<int64_t>& rows = sg.rows[static_cast<size_t>(s)];
        const size_t us = static_cast<size_t>(s);
        if (us >= conv_by_seq.size() || conv_by_seq[us].empty() ||
            us >= kv_k_by_seq.size() || us >= nkv_by_seq.size())
            throw std::runtime_error("inkling: visit " + std::to_string(visit) +
                " has no state column for seq " + std::to_string(s) +
                " (run_inkling_forward sizes the per-seq state)");
        for (size_t j = 0; j < rows.size(); ++j) {
            row_seq[static_cast<size_t>(rows[j])] = s;
            row_P[static_cast<size_t>(rows[j])] =
                nkv_by_seq[us] + static_cast<int64_t>(j);
        }
    }

    // Small per-channel weights (FP32 views; float-typed in the GGUF).
    const float* attn_res_q = weight_bias_data(prefix + "attn_res_query");
    const float* ffn_res_q = weight_bias_data(prefix + "ffn_res_query");
    const float* q_clip = weight_bias_data(prefix + "attn_q_clip");
    const float* rel_clip = weight_bias_data(prefix + "attn_rel_clip");
    const float* rel_bias_w = weight_bias_data(prefix + "attn_rel_bias");
    const float* k_conv_w = weight_bias_data(prefix + "attn_k_conv");
    const float* v_conv_w = weight_bias_data(prefix + "attn_v_conv");
    const float* ao_conv_w = weight_bias_data(prefix + "attn_post_conv");
    const float* fo_conv_w = weight_bias_data(prefix + "ffn_post_conv");
    const float* norm_q = is_swa ? weight_bias_data(prefix + "attn_norm")
                                 : weight_bias_data(prefix + "attn_q_inp_norm");
    const float* norm_k = is_swa ? weight_bias_data(prefix + "attn_norm")
                                 : weight_bias_data(prefix + "attn_k_inp_norm");
    const float* norm_v = is_swa ? weight_bias_data(prefix + "attn_norm")
                                 : weight_bias_data(prefix + "attn_v_inp_norm");
    const int64_t n_extent = weight_dispatcher_->get_weight(prefix + "attn_rel_bias")
                                 ->shape.dims[1];  // [n_rel, n_extent]

    // RMS norm (gamma only, the model eps) — host loop (matches the reference's
    // 1e-6 rms; graph_.norm_eps is set to the GGUF value by the builder).
    auto rms_row = [&](const float* x, const float* gamma, float* y) {
        double ss = 0.0;
        for (int64_t i = 0; i < n_embd; ++i) ss += static_cast<double>(x[i]) * x[i];
        const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(n_embd)) + eps);
        for (int64_t i = 0; i < n_embd; ++i) y[i] = x[i] * inv * gamma[i];
    };
    auto rms_rows = [&](const float* x, const float* gamma, float* y, int64_t n) {
        for (int64_t t = 0; t < n; ++t) rms_row(x + t * n_embd, gamma, y + t * n_embd);
    };
    // Causal short conv over the ntail most-recent past inputs (conv_state,
    // index 0 = oldest … ntail-1 = most recent) + the current token, + the
    // residual, + optional per-kv-head dynamic taps, scaled by
    // 1/sqrt((dyn?2:1)*n_conv+1). ggml_ssm_conv convention: base weight[j] taps
    // j positions back from the current (weight[0] oldest, weight[n_conv-1]
    // current); dynamic[lag] taps lag back (dynamic[0] current).
    auto convolve = [&](float* cstate, const float* cur, const float* cw,
                        const float* dyn, int64_t n_ch, int64_t off_ch,
                        float* out) {
        const float scale = 1.0f /
            std::sqrt(static_cast<float>((dyn ? 2 : 1) * n_conv + 1));
        for (int64_t c = 0; c < n_ch; ++c) {
            // base: cw[off+c*nc + j] * (j==nc-1 ? current : state[off+c*ntail + j-...])
            float acc = cw[static_cast<size_t>(n_conv - 1) + c * n_conv] * cur[c];
            for (int64_t j = 0; j < ntail; ++j)
                acc += cw[static_cast<size_t>(j) + c * n_conv] *
                       cstate[static_cast<size_t>((off_ch + c) * ntail + j)];
            if (dyn) {
                const int64_t h = c / head;
                acc += dyn[static_cast<size_t>(h) * n_conv] * cur[c];  // lag 0 (current)
                for (int64_t lag = 1; lag < n_conv; ++lag)
                    acc += dyn[static_cast<size_t>(lag + h * n_conv)] *
                           cstate[static_cast<size_t>((off_ch + c) * ntail + (ntail - lag))];
            }
            out[c] = (cur[c] + acc) * scale;
        }
        // push the current token into the state (shift oldest -> most-recent)
        for (int64_t c = 0; c < n_ch; ++c) {
            float* st = cstate + static_cast<size_t>((off_ch + c) * ntail);
            for (int64_t k = 0; k + 1 < ntail; ++k) st[k] = st[k + 1];
            st[ntail - 1] = cur[c];
        }
    };
    // L2-clip a length-L row down to at most `thr`, after the optional per-elt
    // scale (reference clip: y=v*scale; out=y*thr/max(|y|,thr)).
    auto clip_vec = [](const float* v, const float* scale, float* out,
                       int64_t L, float thr) {
        double ss = 0.0;
        for (int64_t i = 0; i < L; ++i) {
            out[i] = scale ? v[i] * scale[i] : v[i];
            ss += static_cast<double>(out[i]) * out[i];
        }
        const float f = thr / std::max(std::sqrt(static_cast<float>(ss)), thr);
        for (int64_t i = 0; i < L; ++i) out[i] *= f;
    };
    auto rms_vec = [](const float* v, float* out, int64_t L, float e) {
        double ss = 0.0;
        for (int64_t i = 0; i < L; ++i) ss += static_cast<double>(v[i]) * v[i];
        const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(L)) + e);
        for (int64_t i = 0; i < L; ++i) out[i] = v[i] * inv;
    };

    // ── Phase A: attention inputs = mix [+control] + stage norm ────────────
    // Layer 0 has no attn_res_query (reference: only i>0 do): the inputs are
    // the raw stream, not a depth-mix.
    const int64_t n_attn_q = is_swa ? 1 : 3;
    Tensor mixed;
    const float* mixed_p = nullptr;
    if (attn_res_q) {
        mixed = inkling_mix(blocks, cur_in, attn_res_q, n_attn_q, n_tokens, n_embd);
        mixed_p = static_cast<const float*>(mixed.data_ptr());
    }
    Tensor in0 = allocate_scratch({n_tokens, n_embd});
    Tensor in1 = allocate_scratch({n_tokens, n_embd});
    Tensor in2 = allocate_scratch({n_tokens, n_embd});
    float* i0 = static_cast<float*>(in0.data_ptr());
    float* i1 = static_cast<float*>(in1.data_ptr());
    float* i2 = static_cast<float*>(in2.data_ptr());
    const float* cin = static_cast<const float*>(cur_in.data_ptr());
    const float* msg_p = message ? static_cast<const float*>(message->data_ptr()) : nullptr;
    for (int64_t j = 0; j < 3; ++j) {
        float* dst = (j == 0) ? i0 : (j == 1) ? i1 : i2;
        const float* src = mixed_p ? mixed_p + (is_swa ? 0 : j) * n_tokens * n_embd : cin;
        std::memcpy(dst, src, static_cast<size_t>(n_tokens) * n_embd * sizeof(float));
        if (msg_p) inkling_control(dst, msg_p, physical, static_cast<int32_t>(j), n_tokens, n_embd);
        rms_rows(dst, (is_swa ? norm_q : (j == 0 ? norm_q : (j == 1 ? norm_k : norm_v))), dst, n_tokens);
    }
    // ── Phase B: batched projections (Q/K/V/R/sink/gate[/dyn]) ─────────────
    Tensor qraw = allocate_scratch({n_tokens, n_head * head});
    Tensor kraw = allocate_scratch({n_tokens, n_embd_k_gqa});
    Tensor vraw = allocate_scratch({n_tokens, n_embd_k_gqa});
    Tensor rraw = allocate_scratch({n_tokens, n_rel * n_head});
    Tensor sinkst = allocate_scratch({n_tokens, n_head});
    Tensor gatet = allocate_scratch({n_tokens, n_head * head});
    Tensor dynk, dynv;
    {
        backend_->begin_gpu_scope();
        weight_dispatcher_->dispatch_gemm(prefix + "attn_q", i0, static_cast<float*>(qraw.data_ptr()),
                                          n_tokens, n_embd, n_head * head);
        weight_dispatcher_->dispatch_gemm(prefix + "attn_k", i1, static_cast<float*>(kraw.data_ptr()),
                                          n_tokens, n_embd, n_embd_k_gqa);
        weight_dispatcher_->dispatch_gemm(prefix + "attn_v", i2, static_cast<float*>(vraw.data_ptr()),
                                          n_tokens, n_embd, n_embd_k_gqa);
        weight_dispatcher_->dispatch_gemm(prefix + "attn_rel", i0, static_cast<float*>(rraw.data_ptr()),
                                          n_tokens, n_embd, n_rel * n_head);
        weight_dispatcher_->dispatch_gemm(prefix + "attn_sink_proj", i0, static_cast<float*>(sinkst.data_ptr()),
                                          n_tokens, n_embd, n_head);
        weight_dispatcher_->dispatch_gemm(prefix + "attn_gate", i0, static_cast<float*>(gatet.data_ptr()),
                                          n_tokens, n_embd, n_head * head);
        if (!is_swa) {
            dynk = allocate_scratch({n_tokens, n_conv * n_kv});
            dynv = allocate_scratch({n_tokens, n_conv * n_kv});
            weight_dispatcher_->dispatch_gemm(prefix + "attn_k_conv_proj", i1, static_cast<float*>(dynk.data_ptr()),
                                              n_tokens, n_embd, n_conv * n_kv);
            weight_dispatcher_->dispatch_gemm(prefix + "attn_v_conv_proj", i2, static_cast<float*>(dynv.data_ptr()),
                                              n_tokens, n_embd, n_conv * n_kv);
        }
        backend_->end_gpu_scope();
        backend_->synchronize();
    }
    const float* kr = static_cast<const float*>(kraw.data_ptr());
    const float* vr = static_cast<const float*>(vraw.data_ptr());
    const float* dynk_p = !is_swa ? static_cast<const float*>(dynk.data_ptr()) : nullptr;
    const float* dynv_p = !is_swa ? static_cast<const float*>(dynv.data_ptr()) : nullptr;
    float* gate_p = static_cast<float*>(gatet.data_ptr());
    for (size_t n2 = 0; n2 < static_cast<size_t>(n_tokens) * n_head * head; ++n2)
        gate_p[n2] = 1.0f / (1.0f + std::exp(-gate_p[n2]));

    // ── Phase C: clip Q/R (+log-scale tau for full), precompute the bias ───
    Tensor qcur = allocate_scratch({n_tokens, n_head * head});
    Tensor rcrt = allocate_scratch({n_tokens, n_rel * n_head});
    float* Q = static_cast<float*>(qcur.data_ptr());
    float* R = static_cast<float*>(rcrt.data_ptr());
    const float* qraw_p = static_cast<const float*>(qraw.data_ptr());
    const float* rraw_p = static_cast<const float*>(rraw.data_ptr());
    const float* sink_p = static_cast<const float*>(sinkst.data_ptr());
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t h = 0; h < n_head; ++h) {
            clip_vec(qraw_p + (t * n_head + h) * head, q_clip + h * head,
                     Q + (t * n_head + h) * head, head, ink.qk_clip);
            clip_vec(rraw_p + (t * n_head + h) * n_rel, rel_clip + h * n_rel,
                     R + (t * n_head + h) * n_rel, n_rel, ink.relative_clip);
        }
        if (!is_swa) {
            const int64_t P = row_P[static_cast<size_t>(t)];
            const float tau = 1.0f + ink.log_scale_alpha *
                std::log(std::max(1.0f, static_cast<float>(P + 1) / static_cast<float>(ink.log_scale_floor)));
            for (int64_t h = 0; h < n_head; ++h) {
                float* q = Q + (t * n_head + h) * head;
                float* r = R + (t * n_head + h) * n_rel;
                for (int64_t d = 0; d < head; ++d) q[d] *= tau;
                for (int64_t d = 0; d < n_rel; ++d) r[d] *= tau;
            }
        }
    }
    // bias_table[t,h,idx] = Σ_i rel_bias[i][idx]*R[t,h,i] - sinks[t,h]; idx ==
    // n_extent (beyond the relative-bias extent, full-attn far keys) is -sinks.
    Tensor bias_t = allocate_scratch({n_tokens, n_head * (n_extent + 1)});
    float* BT = static_cast<float*>(bias_t.data_ptr());
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t h = 0; h < n_head; ++h) {
            float* bt = BT + (t * n_head + h) * (n_extent + 1);
            const float* r = R + (t * n_head + h) * n_rel;
            const float s = sink_p[t * n_head + h];
            for (int64_t idx = 0; idx < n_extent; ++idx) {
                float acc = 0.0f;
                for (int64_t i = 0; i < n_rel; ++i)
                    acc += rel_bias_w[static_cast<size_t>(i + idx * n_rel)] * r[i];
                bt[idx] = acc - s;
            }
            bt[n_extent] = -s;
        }
    }

    // ── Phase D: per-token scan — conv K/V, clip/rms, append KV, attention ─
    Tensor out_t = allocate_scratch({n_tokens, n_head * head});
    float* Out = static_cast<float*>(out_t.data_ptr());
    std::vector<float> kbuf(static_cast<size_t>(n_embd_k_gqa));
    std::vector<float> vbuf(static_cast<size_t>(n_embd_k_gqa));
    std::vector<float> logits;
    std::vector<float> numv(static_cast<size_t>(head));
    for (int64_t t = 0; t < n_tokens; ++t) {
        const int64_t P = row_P[static_cast<size_t>(t)];
        const size_t sq = static_cast<size_t>(row_seq[static_cast<size_t>(t)]);
        std::vector<float>& kv_k = kv_k_by_seq[sq];
        std::vector<float>& kv_v = kv_v_by_seq[sq];
        // conv K (offset 0), clip over head per kv, append to THIS seq's KV
        convolve(conv_by_seq[sq].data(), kr + t * n_embd_k_gqa, k_conv_w,
                 !is_swa ? dynk_p + t * n_conv * n_kv : nullptr,
                 n_embd_k_gqa, 0, kbuf.data());
        for (int64_t kv = 0; kv < n_kv; ++kv)
            clip_vec(kbuf.data() + kv * head, nullptr, kbuf.data() + kv * head, head, ink.qk_clip);
        kv_k.insert(kv_k.end(), kbuf.begin(), kbuf.end());
        // conv V (offset n_embd_k_gqa), rms over head per kv, append
        convolve(conv_by_seq[sq].data(), vr + t * n_embd_k_gqa, v_conv_w,
                 !is_swa ? dynv_p + t * n_conv * n_kv : nullptr,
                 n_embd_k_gqa, n_embd_k_gqa, vbuf.data());
        for (int64_t kv = 0; kv < n_kv; ++kv)
            rms_vec(vbuf.data() + kv * head, vbuf.data() + kv * head, head, eps);
        kv_v.insert(kv_v.end(), vbuf.begin(), vbuf.end());
        // causal attention with the zero sink (denominator 1 + Σ exp)
        for (int64_t h = 0; h < n_head; ++h) {
            const int64_t h_kv = h * n_kv / n_head;
            const float* q = Q + (t * n_head + h) * head;
            const float* bt = BT + (t * n_head + h) * (n_extent + 1);
            const int64_t lo = is_swa ? std::max<int64_t>(0, P - (n_swa - 1)) : 0;
            const int64_t n_keys = P - lo + 1;
            logits.resize(static_cast<size_t>(n_keys));
            float maxv = 0.0f;  // the zero sink
            for (int64_t Qrow = lo, j = 0; Qrow <= P; ++Qrow, ++j) {
                const int64_t idx = std::min(P - Qrow, n_extent);
                const float* k = &kv_k[static_cast<size_t>(Qrow) * n_kv * head + h_kv * head];
                float dot = 0.0f;
                for (int64_t d = 0; d < head; ++d) dot += q[d] * k[d];
                const float lt = dot * inv_sqrt_head + bt[idx];
                logits[static_cast<size_t>(j)] = lt;
                if (lt > maxv) maxv = lt;
            }
            double denom = std::exp(-maxv);
            std::fill(numv.begin(), numv.end(), 0.0f);
            for (int64_t Qrow = lo, j = 0; Qrow <= P; ++Qrow, ++j) {
                const float el = std::exp(logits[static_cast<size_t>(j)] - maxv);
                denom += el;
                const float* v = &kv_v[static_cast<size_t>(Qrow) * n_kv * head + h_kv * head];
                for (int64_t d = 0; d < head; ++d)
                    numv[static_cast<size_t>(d)] += el * v[d];
            }
            float* orow = Out + (t * n_head + h) * head;
            const float scale = 1.0f / static_cast<float>(denom);
            for (int64_t d = 0; d < head; ++d) orow[d] = numv[static_cast<size_t>(d)] * scale;
        }
        // sigmoid output gate
        const float* g = gate_p + t * n_head * head;
        float* o = Out + t * n_head * head;
        for (size_t d = 0; d < static_cast<size_t>(n_head * head); ++d) o[d] *= g[d];
    }

    // ── Phase E: output projection + post conv + block residual ────────────
    Tensor aoraw = allocate_scratch({n_tokens, n_embd});
    {
        backend_->begin_gpu_scope();
        weight_dispatcher_->dispatch_gemm(prefix + "attn_output", Out,
                                          static_cast<float*>(aoraw.data_ptr()),
                                          n_tokens, n_head * head, n_embd);
        backend_->end_gpu_scope();
        backend_->synchronize();
    }
    Tensor cur_after = allocate_scratch({n_tokens, n_embd});
    const bool new_block = (ip % ink.attn_res_block_size) == 0;
    if (new_block) {
        Tensor block = allocate_scratch({n_tokens, n_embd});
        std::memcpy(block.data_ptr(), cur_in.data_ptr(),
                    static_cast<size_t>(n_tokens) * n_embd * sizeof(float));
        blocks.push_back(std::move(block));
    }
    const float* ao_in = static_cast<const float*>(aoraw.data_ptr());
    float* ca = static_cast<float*>(cur_after.data_ptr());
    std::vector<float> aobuf(static_cast<size_t>(n_embd));
    for (int64_t t = 0; t < n_tokens; ++t) {
        convolve(conv_by_seq[static_cast<size_t>(row_seq[static_cast<size_t>(t)])].data(),
                 ao_in + t * n_embd, ao_conv_w, nullptr, n_embd,
                 2 * n_embd_k_gqa, aobuf.data());
        float* dst = ca + t * n_embd;
        if (new_block) {
            std::memcpy(dst, aobuf.data(), static_cast<size_t>(n_embd) * sizeof(float));
        } else {
            for (int64_t i = 0; i < n_embd; ++i) dst[i] = cin[t * n_embd + i] + aobuf[i];
        }
    }

    // ── Phase F: MoE FFN (mix [+control] + norm + situ-MoE + post conv) ────
    Tensor ffn_mixed = inkling_mix(blocks, cur_after, ffn_res_q, 1, n_tokens, n_embd);
    float* fm = static_cast<float*>(ffn_mixed.data_ptr());
    if (msg_p) inkling_control(fm, msg_p, physical, 3, n_tokens, n_embd);
    Tensor moe_out = allocate_scratch({n_tokens, n_embd});
    execute_ffn_moe(physical, ffn_mixed, moe_out, /*do_residual=*/false);
    Tensor cur_out = allocate_scratch({n_tokens, n_embd});
    const float* moe_p = static_cast<const float*>(moe_out.data_ptr());
    const float* ffn_in = static_cast<const float*>(cur_after.data_ptr());
    float* co = static_cast<float*>(cur_out.data_ptr());
    std::vector<float> fobuf(static_cast<size_t>(n_embd));
    for (int64_t t = 0; t < n_tokens; ++t) {
        convolve(conv_by_seq[static_cast<size_t>(row_seq[static_cast<size_t>(t)])].data(),
                 moe_p + t * n_embd, fo_conv_w, nullptr, n_embd,
                 2 * n_embd_k_gqa + n_embd, fobuf.data());
        float* dst = co + t * n_embd;
        for (int64_t i = 0; i < n_embd; ++i) dst[i] = ffn_in[t * n_embd + i] + fobuf[i];
    }
    return cur_out;
}

void TransformerExecutor::set_dflash2_capture(const std::vector<int32_t>& layer_ids) {
    // Sorted + deduped: rows land in ascending id order (upstream's device
    // path requires ascending); empty = capture off, drop any stale rows.
    dflash2_capture_ids_ = layer_ids;
    std::sort(dflash2_capture_ids_.begin(), dflash2_capture_ids_.end());
    dflash2_capture_ids_.erase(
        std::unique(dflash2_capture_ids_.begin(), dflash2_capture_ids_.end()),
        dflash2_capture_ids_.end());
    if (dflash2_capture_ids_.empty()) dflash2_h_rows_ = Tensor();
}

TransformerExecutor::InklingRollbackState
TransformerExecutor::snapshot_inkling_rollback(int32_t seq) const {
    InklingRollbackState s;
    s.seq = seq;
    // Conv tails + row counts only — the KV rows themselves are truncated
    // (never copied): the driver replays the committed rows to rebuild them.
    // Slot-scoped (ADR 0018): only this seq's column per visit.
    const size_t us = static_cast<size_t>(seq);
    s.conv.assign(inkling_conv_.size(), {});
    for (size_t v = 0; v < inkling_conv_.size(); ++v) {
        if (us < inkling_conv_[v].size()) s.conv[v] = inkling_conv_[v][us];
    }
    // Derive the row counts from the KV vectors, NOT from inkling_nkv_: that
    // member is only (re)set at the START of a forward — zeroed by the pos-0
    // reset and never refreshed afterwards — so a snapshot taken after a
    // pure-prefill history would read 0 and truncate the entire prefill away
    // (the real-model run-4 divergence).
    const int64_t row_dim = layer_spec(0).attn.n_head_kv *
                            static_cast<int64_t>(layer_spec(0).attn.head_dim);
    s.nkv.assign(inkling_k_.size(), 0);
    for (size_t v = 0; v < inkling_k_.size(); ++v) {
        if (us < inkling_k_[v].size() && row_dim > 0)
            s.nkv[v] = static_cast<int64_t>(inkling_k_[v][us].size()) / row_dim;
    }
    return s;
}

void TransformerExecutor::rollback_inkling_to(const InklingRollbackState& s) {
    const size_t us = static_cast<size_t>(s.seq);
    if (s.conv.size() != inkling_conv_.size() || s.nkv.size() != inkling_nkv_.size() ||
        s.seq < 0 || (!inkling_conv_.empty() && us >= inkling_conv_[0].size())) {
        throw std::runtime_error(
            "rollback_inkling_to: state generation mismatch (no inkling forward "
            "ran between snapshot and rollback?)");
    }
    // KV row width: n_head_kv × head_dim (uniform across visits — layer_spec(0)).
    const int64_t row_dim = layer_spec(0).attn.n_head_kv *
                            static_cast<int64_t>(layer_spec(0).attn.head_dim);
    for (size_t v = 0; v < inkling_k_.size(); ++v) {
        inkling_conv_[v][us] = s.conv[v];
        const int64_t rows = s.nkv[v];
        inkling_k_[v][us].resize(static_cast<size_t>(rows) * static_cast<size_t>(row_dim));
        inkling_v_[v][us].resize(static_cast<size_t>(rows) * static_cast<size_t>(row_dim));
        // The row count follows the KV vector: run_inkling_forward re-derives
        // inkling_nkv_ from k.size() at the start of every continued forward,
        // but keep it consistent for anything reading it before the next one.
        inkling_nkv_[v][us] = rows;
    }
}

// Inkling-2 looped forward (reference llama_model_inkling2_loop::graph::graph):
// prelude [0, loop_start) -> loop_count x core [loop_start, loop_end) with the
// cross-pass bank/message control -> postlude [loop_end, n_phys) -> the output
// stage (depth-mix on output_res_query + output_norm + LM head + logit soft-cap
// + drop the padded vocabulary). Weights are keyed by the physical layer
// (layer_weight_prefix); the KV/conv state is keyed by layer visit AND
// sequence (KV slot) — ADR 0018. A sequence whose first row is at position 0
// is new: reset ITS conv + KV state across all visits.
void TransformerExecutor::run_inkling_forward(Tensor& hidden_states, const llama_batch& batch) {
    const InklingSpec& ink = graph_.inkling;
    const int32_t n_phys = static_cast<int32_t>(graph_.layers.size());
    const int32_t start = ink.loop_start;
    const int32_t end = ink.loop_end;
    const int32_t n_passes = ink.n_passes;
    const int64_t n_visit = n_phys + static_cast<int64_t>(n_passes - 1) * (end - start);
    const int64_t n_embd = graph_.embed.n_embd;
    const int64_t n_embd_k_gqa =
        layer_spec(0).attn.n_head_kv * static_cast<int64_t>(layer_spec(0).attn.head_dim);
    const int64_t n_sconv = 2 * n_embd_k_gqa + 2 * n_embd;
    const int64_t ntail = ink.attn_conv_k - 1;
    const int64_t n_tokens = hidden_states.shape().dims[0];

    // Per-seq state (ADR 0018): group the batch rows by seq_id (the helper's
    // OOB throw fires before any mutation); size one column per KV slot.
    const SlotGroups sg = batch_rows_by_slot(n_tokens);
    if (static_cast<int32_t>(inkling_conv_.size()) < n_visit) {
        inkling_conv_.resize(static_cast<size_t>(n_visit));
        inkling_k_.resize(static_cast<size_t>(n_visit));
        inkling_v_.resize(static_cast<size_t>(n_visit));
        inkling_nkv_.resize(static_cast<size_t>(n_visit));
    }
    for (int32_t v = 0; v < n_visit; ++v) {
        const size_t nv = static_cast<size_t>(v);
        if (inkling_conv_[nv].size() < static_cast<size_t>(sg.n_slots))
            inkling_conv_[nv].resize(static_cast<size_t>(sg.n_slots));
        if (inkling_k_[nv].size() < static_cast<size_t>(sg.n_slots))
            inkling_k_[nv].resize(static_cast<size_t>(sg.n_slots));
        if (inkling_v_[nv].size() < static_cast<size_t>(sg.n_slots))
            inkling_v_[nv].resize(static_cast<size_t>(sg.n_slots));
        if (inkling_nkv_[nv].size() < static_cast<size_t>(sg.n_slots))
            inkling_nkv_[nv].resize(static_cast<size_t>(sg.n_slots), 0);
    }
    // Per-seq reset: a sequence whose group contains position 0 starts fresh —
    // only ITS conv + KV are cleared, across ALL visits (chunked prefill:
    // only a sequence's first chunk has pos 0). Continuing sequences keep
    // their state; nkv = the rows already buffered (without it, every decode
    // step would treat the batch as starting at position 0 — the cause of
    // the historical garbled generation).
    for (int32_t s : sg.slots) {
        const size_t us = static_cast<size_t>(s);
        bool reset = current_positions_.empty();
        for (int64_t t : sg.rows[us]) {
            if (static_cast<size_t>(t) < current_positions_.size() &&
                current_positions_[static_cast<size_t>(t)] == 0) {
                reset = true;
                break;
            }
        }
        for (int32_t v = 0; v < n_visit; ++v) {
            const size_t nv = static_cast<size_t>(v);
            if (reset) {
                inkling_conv_[nv][us].assign(
                    static_cast<size_t>(n_sconv) * static_cast<size_t>(ntail), 0.0f);
                inkling_k_[nv][us].clear();
                inkling_v_[nv][us].clear();
                inkling_nkv_[nv][us] = 0;
            } else {
                inkling_nkv_[nv][us] =
                    static_cast<int64_t>(inkling_k_[nv][us].size()) / n_embd_k_gqa;
            }
        }
    }
    Tensor cur = hidden_states;
    std::vector<Tensor> blocks;

    // DFlash2 target export: capture the hidden ENTERING the enabled logical
    // layer visits (pre-norm) + the output-normed post-loop final. Upstream
    // indexes captures by layer VISIT, not cache slot (inkling2-loop.cpp:85);
    // `visit` below mirrors that walk exactly. Valid ids: [0, n_logical].
    // Total layer visits = upstream's n_layer for the loop model: n_visit =
    // n_phys + (n_passes-1)*(core_end-core_start) (inkling2-loop.cpp:24), and
    // GGML_ASSERT(visit == n_layer) holds there (inkling2-loop.cpp:121). The
    // first core pass is already inside n_phys — only passes 2..n add visits.
    const int64_t n_logical =
        n_phys + static_cast<int64_t>(n_passes - 1) * static_cast<int64_t>(end - start);
    bool capturing = false;
    if (!dflash2_capture_ids_.empty()) {
        for (int32_t id : dflash2_capture_ids_) {
            if (id < 0 || id > n_logical) {
                throw std::runtime_error("DFlash2 capture: layer id " + std::to_string(id) +
                                         " out of range [0, " + std::to_string(n_logical) + "]");
            }
        }
        bool single_slot = true;
        for (size_t i = 1; i < current_seq_ids_.size(); ++i) {
            if (current_seq_ids_[i] != current_seq_ids_[0]) { single_slot = false; break; }
        }
        if (single_slot) {
            dflash2_h_rows_ = allocate_scratch(
                {n_tokens, static_cast<int64_t>(dflash2_capture_ids_.size()), n_embd});
            capturing = true;
        } else {
            LOG_WARN("DFlash2 capture skipped: multi-slot batch (single-stream only)");
            dflash2_h_rows_ = Tensor();
        }
    }
    const int64_t n_cap = static_cast<int64_t>(dflash2_capture_ids_.size());
    int32_t visit = 0;
    auto capture_visit = [&](int64_t id, const Tensor& src) {
        if (!capturing) return;
        const auto it = std::lower_bound(dflash2_capture_ids_.begin(),
                                         dflash2_capture_ids_.end(),
                                         static_cast<int32_t>(id));
        if (it == dflash2_capture_ids_.end() || *it != id) return;
        const int64_t slot = static_cast<int64_t>(it - dflash2_capture_ids_.begin());
        const float* sp = static_cast<const float*>(src.data_ptr());
        float* dp = static_cast<float*>(dflash2_h_rows_.data_ptr());
        for (int64_t t = 0; t < n_tokens; ++t) {
            std::memcpy(dp + (t * n_cap + slot) * n_embd, sp + t * n_embd,
                        static_cast<size_t>(n_embd) * sizeof(float));
        }
    };

    // prelude
    for (int32_t il = 0; il < start; ++il) {
        capture_visit(visit++, cur);
        cur = execute_inkling_layer(il, il, il, cur, blocks, nullptr);
    }
    Tensor prelude = cur;
    std::vector<Tensor> prelude_blocks = blocks;
    for (int32_t pass = 0; pass < n_passes; ++pass) {
        std::vector<Tensor> bank;
        Tensor bank_out;
        Tensor message_t;
        const Tensor* message = nullptr;
        if (pass > 0) {
            // the previous pass's blocks after its first core block boundary
            bank.assign(blocks.begin() + static_cast<int32_t>(prelude_blocks.size()) + 1, blocks.end());
            bank_out = cur;
            cur = prelude;
            blocks = prelude_blocks;
        }
        for (int32_t ip = start; ip < end; ++ip) {
            const int32_t visit_id = (pass == 0)
                                         ? ip
                                         : n_phys + (pass - 1) * (end - start) + (ip - start);
            capture_visit(visit++, cur);
            if (pass == 0) {
                cur = execute_inkling_layer(visit_id, ip, ip, cur, blocks, nullptr);
            } else {
                const float* msg_q = weight_bias_data(layer_weight_prefix(ip) + "loop_msg_query");
                message_t = inkling_mix(bank, bank_out, msg_q, 4, n_tokens, n_embd);
                message = &message_t;
                cur = execute_inkling_layer(visit_id, ip, ip, cur, blocks, message);
            }
        }
    }
    // postlude
    for (int32_t il = end; il < n_phys; ++il) {
        capture_visit(visit++, cur);
        cur = execute_inkling_layer(il, il, il, cur, blocks, nullptr);
    }

    // output stage: depth-mix on output_res_query + output_norm (RMS) + LM head
    // + logit soft-cap, then drop the padded vocabulary (sample over the
    // unpadded / tokenizer size).
    const float* output_res_q = weight_bias_data("output_res_query");
    Tensor omixed = inkling_mix(blocks, cur, output_res_q, 1, n_tokens, n_embd);
    const float* output_norm = weight_bias_data("output_norm");
    Tensor onormed = allocate_scratch({n_tokens, n_embd});
    {
        const float eps = graph_.norm_eps;
        const float* om = static_cast<const float*>(omixed.data_ptr());
        float* on = static_cast<float*>(onormed.data_ptr());
        for (int64_t t = 0; t < n_tokens; ++t) {
            double ss = 0.0;
            for (int64_t i = 0; i < n_embd; ++i)
                ss += static_cast<double>(om[t * n_embd + i]) * om[t * n_embd + i];
            const float inv = 1.0f /
                std::sqrt(static_cast<float>(ss / static_cast<double>(n_embd)) + eps);
            for (int64_t i = 0; i < n_embd; ++i)
                on[t * n_embd + i] = om[t * n_embd + i] * inv * output_norm[i];
        }
    }
    // id n_logical = the output-normed post-loop final hidden (upstream
    // build_output registers t_layer_inp[n_layer] AFTER mix + output_norm —
    // inkling2.cpp:441-445), i.e. `onormed`, not the raw postlude `cur`.
    capture_visit(n_logical, onormed);
    // Flagged-row compaction (the ADR 0011 batch.logits contract; ADR 0017
    // follow-up): the dflash2 captures above need EVERY position's hidden
    // state, but the LM head only needs the flagged rows — one per chunk for
    // prefill, the single row for decode. Projecting every position cost an
    // O(T*n_vocab) head GEMM + T x vocab buffers; this is the same win
    // ADR 0011 gave the generic path. Legacy batches without a full flag
    // vector keep all rows; zero flagged rows skips the head.
    const int64_t n_vocab_out =
        graph_.embed.n_vocab_unpadded > 0 ? graph_.embed.n_vocab_unpadded : graph_.embed.n_vocab;
    int64_t n_rows = n_tokens;
    if (static_cast<int32_t>(batch.logits.size()) == batch.n_tokens) {
        n_rows = 0;
        for (int32_t t = 0; t < batch.n_tokens; ++t) {
            if (batch.logits[static_cast<size_t>(t)]) ++n_rows;
        }
        if (n_rows < n_tokens) {
            Tensor sel = allocate_scratch({n_rows, n_embd});
            float* sel_ptr = static_cast<float*>(sel.data_ptr());
            const float* on = static_cast<const float*>(onormed.data_ptr());
            int64_t r = 0;
            for (int32_t t = 0; t < batch.n_tokens; ++t) {
                if (batch.logits[static_cast<size_t>(t)]) {
                    std::memcpy(sel_ptr + r * n_embd, on + t * n_embd,
                                static_cast<size_t>(n_embd) * sizeof(float));
                    ++r;
                }
            }
            onormed = std::move(sel);
        }
    }
    if (n_rows == 0) {
        LOG_DEBUG("Inkling forward: no logits requested.");
        hidden_states = allocate_scratch({0, n_vocab_out});
        return;
    }
    Tensor logits_full = allocate_scratch({n_rows, graph_.embed.n_vocab});
    {
        backend_->begin_gpu_scope();
        weight_dispatcher_->dispatch_gemm("output",
                                          static_cast<const float*>(onormed.data_ptr()),
                                          static_cast<float*>(logits_full.data_ptr()),
                                          n_rows, n_embd, graph_.embed.n_vocab);
        backend_->end_gpu_scope();
        backend_->synchronize();
    }
    const float cap = graph_.head.logit_softcap;
    if (cap != 0.0f) {
        float* lp = static_cast<float*>(logits_full.data_ptr());
        const int64_t nv = graph_.embed.n_vocab;
        for (size_t i2 = 0; i2 < static_cast<size_t>(n_rows) * nv; ++i2)
            lp[i2] = cap * std::tanh(lp[i2] / cap);
    }
    if (n_vocab_out != graph_.embed.n_vocab) {
        Tensor logits = allocate_scratch({n_rows, n_vocab_out});
        const float* lp = static_cast<const float*>(logits_full.data_ptr());
        float* lo = static_cast<float*>(logits.data_ptr());
        for (int64_t t = 0; t < n_rows; ++t)
            std::memcpy(lo + t * n_vocab_out, lp + t * graph_.embed.n_vocab,
                        static_cast<size_t>(n_vocab_out) * sizeof(float));
        hidden_states = logits;
    } else {
        hidden_states = logits_full;
    }
}

} // namespace tekom
