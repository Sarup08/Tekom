// Split from transformer_executor.cpp (QSA task #8, .plan.md 2026-12-05) —
// recurrent layers (SSM / linear attention / KDA / Qwen3.5 GDN / shortconv) concern of the executor. Mechanical move, no behavior change;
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

void TransformerExecutor::execute_ssm(
    int32_t layer_idx,
    const Tensor& input,
    Tensor& output)
{
    LOG_DEBUG("SSM layer %d start", layer_idx);
    std::string prefix = layer_weight_prefix(layer_idx);
    const AttentionSpec& spec = layer_spec(layer_idx).attn;

    const int64_t n_embd = graph_.embed.n_embd;
    const int64_t inner = spec.ssm_inner;      // d_inner (gate/x width)
    const int64_t state = spec.ssm_state;      // d_state
    const int64_t groups = spec.ssm_groups;    // 1 for granite
    const int64_t conv_k = spec.ssm_conv_k;    // conv kernel width
    const int64_t n_heads = spec.ssm_dt_rank;  // mamba_n_heads (dt width)
    if (inner <= 0 || state <= 0 || conv_k <= 1 || n_heads <= 0 || groups <= 0 ||
        inner % n_heads != 0 || state % groups != 0) {
        throw std::runtime_error("SSM layer " + std::to_string(layer_idx) +
            " has invalid dims (inner/state/groups/conv_k/dt_rank = " +
            std::to_string(inner) + "/" + std::to_string(state) + "/" +
            std::to_string(groups) + "/" + std::to_string(conv_k) + "/" +
            std::to_string(n_heads) + ")");
    }
    const int64_t d_head = inner / n_heads;
    const int64_t state_per_group = state / groups;
    const int64_t conv_dim = inner + 2 * groups * state;
    const int64_t in_width = inner + conv_dim + n_heads;  // gate | B_C | dt
    const int64_t n_tokens = input.shape().dims[0];

    const auto* attn_norm = weight_dispatcher_->get_weight(prefix + "attn_norm");
    const auto* in_proj = weight_dispatcher_->get_weight(prefix + "ssm_in");
    const auto* conv_w_t = weight_dispatcher_->get_weight(prefix + "ssm_conv1d");
    const auto* ssm_a = weight_dispatcher_->get_weight(prefix + "ssm_a");
    const auto* ssm_d = weight_dispatcher_->get_weight(prefix + "ssm_d");
    const auto* ssm_norm = weight_dispatcher_->get_weight(prefix + "ssm_norm");
    const auto* out_proj = weight_dispatcher_->get_weight(prefix + "ssm_out");
    if (!attn_norm || !in_proj || !conv_w_t || !ssm_a || !ssm_d ||
        !ssm_norm || !out_proj) {
        throw std::runtime_error("SSM weights not loaded for layer " +
            std::to_string(layer_idx));
    }
    for (const auto& w :
         {std::pair<const char*, const QuantizedWeight*>{"attn_norm", attn_norm},
          {"ssm_conv1d", conv_w_t}, {"ssm_a", ssm_a},
          {"ssm_d", ssm_d}, {"ssm_norm", ssm_norm}}) {
        if (w.second->gpu_tensor.device_type() == DeviceType::UNKNOWN) {
            throw std::runtime_error(std::string(w.first) + " for layer " +
                std::to_string(layer_idx) +
                " has no FP32 view (quantized SSM weights are not supported)");
        }
    }
    // Optional biases: null = zeros (the GGUF stores both for granite).
    const float* conv_bias = weight_bias_data(prefix + "ssm_conv1d.bias");
    const float* dt_bias = weight_bias_data(prefix + "ssm_dt.bias");

    // ── Persistent state (per-slot, per SSM layer — ADR 0018) ────────────
    // Scan state [n_heads, state, d_head] + conv tail: the last (conv_k-1)
    // pre-activation conv-input rows (oldest first, each conv_dim floats).
    // Batch rows are grouped by seq_id (the KV slot); each group's scan runs
    // against ITS slot's state (lazily allocated), and a group containing
    // position 0 resets only that slot — concurrent streams are independent.
    // The grouping call doubles as the batch guard: it throws on an
    // out-of-range seq_id BEFORE any state mutation.
    const SlotGroups slot_groups = batch_rows_by_slot(n_tokens);
    const int32_t n_steps = n_layers();
    if (static_cast<int32_t>(ssm_states_.size()) < n_steps) {
        ssm_states_.resize(static_cast<size_t>(n_steps));
        ssm_conv_tails_.resize(static_cast<size_t>(n_steps));
    }
    std::vector<std::vector<float>>& slot_states =
        ssm_states_[static_cast<size_t>(layer_idx)];
    std::vector<std::vector<float>>& slot_tails =
        ssm_conv_tails_[static_cast<size_t>(layer_idx)];
    if (slot_states.size() < static_cast<size_t>(slot_groups.n_slots)) {
        slot_states.resize(static_cast<size_t>(slot_groups.n_slots));
        slot_tails.resize(static_cast<size_t>(slot_groups.n_slots));
    }

    // 1. Stage norm (the SSM block's attn_norm, like the attention blocks).
    const float* input_ptr = static_cast<const float*>(input.data_ptr());
    const float* attn_norm_w =
        static_cast<const float*>(attn_norm->gpu_tensor.data_ptr());
    const float* attn_norm_b = weight_bias_data(prefix + "attn_norm_b");
    Tensor normed = allocate_scratch({n_tokens, n_embd});
    float* normed_ptr = static_cast<float*>(normed.data_ptr());
    apply_stage_norm(layer_spec(layer_idx).pre_norm, input_ptr, attn_norm_w,
                     attn_norm_b, normed_ptr, n_tokens, n_embd);

    // 2. in_proj: [M, in_width] = gate | B_C | dt.
    Tensor proj = allocate_scratch({n_tokens, in_width});
    float* proj_ptr = static_cast<float*>(proj.data_ptr());
    backend_->begin_gpu_scope();
    weight_dispatcher_->dispatch_gemm(prefix + "ssm_in", normed_ptr, proj_ptr,
                                      n_tokens, n_embd, in_width);
    backend_->end_gpu_scope();
    backend_->synchronize();  // the conv/scan below runs on the host.

    // Per-head A and D. The GGUF stores A already as the negative decay
    // (A = -exp(A_log) in the HF convention), so it is used raw — matching
    // llama.cpp's `dA = exp(softplus(dt) * A)` with no extra transform.
    const float* a_ptr = static_cast<const float*>(ssm_a->gpu_tensor.data_ptr());
    const float* d_ptr = static_cast<const float*>(ssm_d->gpu_tensor.data_ptr());
    const float* conv_w = static_cast<const float*>(conv_w_t->gpu_tensor.data_ptr());

    // torch softplus (beta=1, threshold=20).
    const auto softplus = [](float x) {
        return x > 20.0f ? x : std::log1p(std::exp(x));
    };
    const auto silu = [](float x) { return x / (1.0f + std::exp(-x)); };

    Tensor gate_buf = allocate_scratch({n_tokens, inner});
    Tensor x_buf = allocate_scratch({n_tokens, inner});
    Tensor y_buf = allocate_scratch({n_tokens, inner});
    Tensor bc_buf = allocate_scratch({n_tokens, 2 * groups * state});
    Tensor conv_row = allocate_scratch({conv_dim});
    float* gate_ptr = static_cast<float*>(gate_buf.data_ptr());
    float* x_ptr = static_cast<float*>(x_buf.data_ptr());
    float* y_ptr = static_cast<float*>(y_buf.data_ptr());
    float* bc_ptr = static_cast<float*>(bc_buf.data_ptr());
    float* crow = static_cast<float*>(conv_row.data_ptr());

    // 3-6. Sequential conv + selective scan, per slot group (token t depends
    // on t-1 within its group: the conv tail and the scan state both carry
    // across tokens, so each stream is a sequential pass — the chunked SSD
    // scan is the same recurrence parallelized, not a different math).
    // Groups are independent and rows keep their batch positions (every
    // row-local buffer is indexed by t), so outputs stay 1:1 with the batch.
    for (int32_t slot : slot_groups.slots) {
        const std::vector<int64_t>& rows =
            slot_groups.rows[static_cast<size_t>(slot)];
        std::vector<float>& sstate = slot_states[static_cast<size_t>(slot)];
        std::vector<float>& tail = slot_tails[static_cast<size_t>(slot)];
        if (sstate.empty()) {
            sstate.assign(static_cast<size_t>(n_heads * state * d_head), 0.0f);
            tail.assign(static_cast<size_t>((conv_k - 1) * conv_dim), 0.0f);
        }
        // Per-slot reset: a group containing position 0 starts fresh
        // (chunked prefill — only a slot's first chunk has pos 0; the old
        // batch-global min_pos==0 wipe would erase other streams).
        bool reset = current_positions_.empty();
        for (int64_t t : rows) {
            if (static_cast<size_t>(t) < current_positions_.size() &&
                current_positions_[static_cast<size_t>(t)] == 0) {
                reset = true;
                break;
            }
        }
        if (reset) {
            std::fill(sstate.begin(), sstate.end(), 0.0f);
            std::fill(tail.begin(), tail.end(), 0.0f);
        }
        for (int64_t t : rows) {
            const float* prow = proj_ptr + t * in_width;
            float* grow = gate_ptr + t * inner;
            float* xrow = x_ptr + t * inner;
            float* brow = bc_ptr + t * groups * state;
            float* crow2 = bc_ptr + t * groups * state + groups * state;
            const float* dtrow = prow + inner + conv_dim;
            float* yrow = y_ptr + t * inner;

            std::memcpy(grow, prow, static_cast<size_t>(inner) * sizeof(float));
            float* bcrew = const_cast<float*>(prow + inner);  // activated in place

            // Depthwise causal conv (bias + conv + silu) over the B_C row.
            // `tail` holds the (conv_k-1) previous pre-activation rows with
            // tail[0] = oldest. Causal: out[t] = sum_{j<conv_k-1} W[j]*tail[j]
            // + W[conv_k-1]*current (W[0] oldest tap, W[conv_k-1] the current one
            // — matches causal_conv1d and the llama.cpp ssm_conv kernel). The
            // current row is pushed into tail only AFTER the conv, so this token
            // sees strictly the past.
            std::memcpy(crow, bcrew, static_cast<size_t>(conv_dim) * sizeof(float));
            for (int64_t c = 0; c < conv_dim; ++c) {
                float acc = conv_bias ? conv_bias[c] : 0.0f;
                const float* wc = conv_w + c * conv_k;
                for (int64_t j = 0; j < conv_k - 1; ++j)
                    acc += wc[j] * tail[static_cast<size_t>(j * conv_dim + c)];
                acc += wc[conv_k - 1] * crow[c];
                bcrew[c] = silu(acc);
            }
            if (conv_k > 1) {
                std::memmove(tail.data(), tail.data() + conv_dim,
                             static_cast<size_t>((conv_k - 2) * conv_dim) *
                                 sizeof(float));
                std::memcpy(tail.data() + (conv_k - 2) * conv_dim, crow,
                            static_cast<size_t>(conv_dim) * sizeof(float));
            }
            // x | B | C split of the activated row.
            std::memcpy(xrow, bcrew, static_cast<size_t>(inner) * sizeof(float));
            std::memcpy(brow, bcrew + inner,
                        static_cast<size_t>(groups * state) * sizeof(float));
            std::memcpy(crow2, bcrew + inner + groups * state,
                        static_cast<size_t>(groups * state) * sizeof(float));

            // Per-head selective scan: state[h] = [state, d_head].
            //   d  = softplus(dt[t,h] + dt_bias[h])          (no clamp: the
            //        time_step_limit default (0,inf) is absent from the GGUF)
            //   dA = exp(d * A_h);  A_h = raw ssm_a (already the negative decay)
            //   state = dA*state + (d*B[t,s])*x[t,h,d]      (update ...)
            //   y[t,h,d] = sum_s C[t,s]*state[h,s,d] + D_h*x[t,h,d]  (... read)
            for (int64_t h = 0; h < n_heads; ++h) {
                const float delta =
                    softplus(dtrow[h] + (dt_bias ? dt_bias[h] : 0.0f));
                const float dA = std::exp(delta * a_ptr[static_cast<size_t>(h)]);
                const float* xh = xrow + h * d_head;
                float* sh = sstate.data() + (h * state) * d_head;
                float* yh = yrow + h * d_head;
                for (int64_t s = 0; s < state; ++s) {
                    const float db = delta *
                        brow[(s / state_per_group) * state_per_group +
                             (s % state_per_group)];
                    float* sd = sh + s * d_head;
                    for (int64_t d = 0; d < d_head; ++d) {
                        sd[d] = dA * sd[d] + db * xh[d];
                    }
                }
                for (int64_t d = 0; d < d_head; ++d) {
                    float acc = d_ptr[h] * xh[d];
                    for (int64_t s = 0; s < state; ++s) {
                        acc += crow2[s] * sh[s * d_head + d];
                    }
                    yh[d] = acc;
                }
            }
        }
    }

    // 7. Gated RMSNorm (granite: y*silu(gate) FIRST, then the global RMS
    //    over d_inner, then the learned ssm_norm scale).
    const float* ssm_norm_w =
        static_cast<const float*>(ssm_norm->gpu_tensor.data_ptr());
    Tensor normed2 = allocate_scratch({n_tokens, inner});
    float* n2 = static_cast<float*>(normed2.data_ptr());
    const float eps = graph_.norm_eps;
    for (int64_t t = 0; t < n_tokens; ++t) {
        const float* yrow = y_ptr + t * inner;
        const float* grow = gate_ptr + t * inner;
        float* orow = n2 + t * inner;
        double sum = 0.0;
        for (int64_t i = 0; i < inner; ++i) {
            const float z = yrow[i] * silu(grow[i]);
            orow[i] = z;
            sum += static_cast<double>(z) * static_cast<double>(z);
        }
        const float rms =
            1.0f / std::sqrt(static_cast<float>(sum / static_cast<double>(inner)) + eps);
        for (int64_t i = 0; i < inner; ++i) orow[i] *= rms * ssm_norm_w[i];
    }

    // 8-10. out_proj (inner -> n_embd), × residual_scale, residual add.
    Tensor outp = allocate_scratch({n_tokens, n_embd});
    float* op = static_cast<float*>(outp.data_ptr());
    const float* input_ptr2 = static_cast<const float*>(input.data_ptr());
    float* output_ptr = static_cast<float*>(output.data_ptr());
    if (graph_.residual_scale == 1.0f) {
        backend_->begin_gpu_scope();
        weight_dispatcher_->dispatch_gemm(prefix + "ssm_out", n2, op,
                                          n_tokens, inner, n_embd);
        backend_->dispatch_add(input_ptr2, op, output_ptr, n_tokens * n_embd);
        backend_->end_gpu_scope();
    } else {
        weight_dispatcher_->dispatch_gemm(prefix + "ssm_out", n2, op,
                                          n_tokens, inner, n_embd);
        backend_->synchronize();
        for (int64_t i = 0; i < n_tokens * n_embd; ++i)
            op[i] *= graph_.residual_scale;
        backend_->begin_gpu_scope();
        backend_->dispatch_add(input_ptr2, op, output_ptr, n_tokens * n_embd);
        backend_->end_gpu_scope();
    }

    LOG_DEBUG("SSM layer %d complete", layer_idx);
}

void TransformerExecutor::execute_linear_la(
    int32_t layer_idx,
    const Tensor& input,
    Tensor& output)
{
    LOG_DEBUG("LinearLa layer %d start", layer_idx);
    std::string prefix = layer_weight_prefix(layer_idx);
    const AttentionSpec& spec = layer_spec(layer_idx).attn;

    const int64_t n_embd = graph_.embed.n_embd;
    const int64_t n_head = spec.n_head;
    const int64_t d = spec.la_head_dim;
    if (n_head <= 0 || d <= 0) {
        throw std::runtime_error("LinearLa layer " + std::to_string(layer_idx) +
            " has invalid dims (n_head/d = " + std::to_string(n_head) +
            "/" + std::to_string(d) + ")");
    }
    const int64_t hd = n_head * d;        // flattened [n_head*d] width per token
    const int64_t qkv_out = 3 * hd;       // fused QKV output (3*n_head*d)
    const int64_t n_tokens = input.shape().dims[0];
    const int64_t n_layer = n_layers();

    const auto* attn_norm = weight_dispatcher_->get_weight(prefix + "attn_norm");
    const auto* wqkv = weight_dispatcher_->get_weight(prefix + "attn_qkv");
    const auto* wg = weight_dispatcher_->get_weight(prefix + "attn_gate");
    const auto* attn_norm_2 = weight_dispatcher_->get_weight(prefix + "attn_norm_2");
    const auto* wo = weight_dispatcher_->get_weight(prefix + "attn_output");
    if (!attn_norm || !wqkv || !wg || !attn_norm_2 || !wo) {
        throw std::runtime_error("LinearLa weights not loaded for layer " +
            std::to_string(layer_idx));
    }
    for (const auto& w :
         {std::pair<const char*, const QuantizedWeight*>{"attn_norm", attn_norm},
          {"attn_qkv", wqkv}, {"attn_gate", wg},
          {"attn_norm_2", attn_norm_2}, {"attn_output", wo}}) {
        if (w.second->gpu_tensor.device_type() == DeviceType::UNKNOWN) {
            throw std::runtime_error(std::string(w.first) + " for layer " +
                std::to_string(layer_idx) +
                " has no FP32 view (quantized LinearLa weights are not supported)");
        }
    }

    // Per-head decay (no stored tensor — derived from n_head + the layer index,
    // matching minimax-01.cpp's set_input): slopes[h] = start^(h+1) with
    // start = 2^(-2^(-(log2(n_head)-3))); decay_h = exp(-slopes[h]*slope_scale)
    // is BOTH the cross-chunk q scale and the state decay at chunk size 1 (the
    // single-token k_decay and diag_decay are both 1).
    const float slope_scale =
        1.0f - (n_layer > 1
                    ? static_cast<float>(layer_idx) / static_cast<float>(n_layer - 1)
                    : 0.0f) + 1e-5f;
    const float start =
        std::exp2f(-std::exp2f(-(std::log2f(static_cast<float>(n_head)) - 3.0f)));
    std::vector<float> decay(static_cast<size_t>(n_head));
    for (int64_t h = 0; h < n_head; ++h) {
        const float slope = std::powf(start, static_cast<float>(h + 1));
        decay[static_cast<size_t>(h)] = std::expf(-slope * slope_scale);
    }

    // ── Persistent state (per LinearLa layer, per KV slot — ADR 0018) ─────
    // Per-head S_h [d, d], head-major: state[h][i][j] at (h*d+i)*d+j. Zero at
    // start; a group of rows whose minimum position is 0 resets ONLY that
    // slot (chunked prefill — only a slot's first chunk has pos 0).
    const SlotGroups slot_groups = batch_rows_by_slot(n_tokens);
    if (static_cast<int32_t>(la_states_.size()) < static_cast<int32_t>(n_layer)) {
        la_states_.resize(static_cast<size_t>(n_layer));
    }
    std::vector<std::vector<float>>& slot_states =
        la_states_[static_cast<size_t>(layer_idx)];
    if (slot_states.size() < static_cast<size_t>(slot_groups.n_slots)) {
        slot_states.resize(static_cast<size_t>(slot_groups.n_slots));
    }

    // 1. Stage norm (attn_norm) — also the norm-residual base.
    const float* input_ptr = static_cast<const float*>(input.data_ptr());
    const float* attn_norm_w =
        static_cast<const float*>(attn_norm->gpu_tensor.data_ptr());
    const float* attn_norm_b = weight_bias_data(prefix + "attn_norm_b");
    Tensor normed = allocate_scratch({n_tokens, n_embd});
    float* normed_ptr = static_cast<float*>(normed.data_ptr());
    apply_stage_norm(layer_spec(layer_idx).pre_norm, input_ptr, attn_norm_w,
                     attn_norm_b, normed_ptr, n_tokens, n_embd);

    // 2. QKV + gate GEMMs (both read the normed input; one GPU scope).
    Tensor qkv_proj = allocate_scratch({n_tokens, qkv_out});
    Tensor g_raw = allocate_scratch({n_tokens, hd});
    Tensor out_buf = allocate_scratch({n_tokens, hd});
    float* qkv_ptr = static_cast<float*>(qkv_proj.data_ptr());
    float* g_ptr = static_cast<float*>(g_raw.data_ptr());
    float* out_ptr = static_cast<float*>(out_buf.data_ptr());
    const float* attn_norm_2_w =
        static_cast<const float*>(attn_norm_2->gpu_tensor.data_ptr());
    backend_->begin_gpu_scope();
    weight_dispatcher_->dispatch_gemm(prefix + "attn_qkv", normed_ptr, qkv_ptr,
                                      n_tokens, n_embd, qkv_out);
    weight_dispatcher_->dispatch_gemm(prefix + "attn_gate", normed_ptr, g_ptr,
                                      n_tokens, n_embd, hd);
    backend_->end_gpu_scope();
    backend_->synchronize();  // the recurrence below runs on the host.

    // silu (the reference activates the whole fused QKV before splitting Q/K/V).
    const auto silu = [](float x) { return x / (1.0f + std::exp(-x)); };
    for (int64_t i = 0; i < n_tokens * qkv_out; ++i)
        qkv_ptr[i] = silu(qkv_ptr[i]);

    // 3-5. Sequential per-token, per-head Lightning-attention recurrence.
    //   out_h = S_h @ (Q_h*decay_h) + V_h*(K_h.Q_h)      (read S_h)
    //   RMS over the full [n_head*d] + attn_norm_2 + sigmoid gate -> out
    //   S_h   = S_h*decay_h + K_h outer V_h               (update after read)
    // Prefill is a sequential per-token pass (token t reads token t-1's state),
    // exactly like execute_ssm — the chunked form is the same recurrence
    // parallelized.
    const float eps = graph_.norm_eps;
    for (int32_t slot : slot_groups.slots) {
        const std::vector<int64_t>& rows =
            slot_groups.rows[static_cast<size_t>(slot)];
        std::vector<float>& la = slot_states[static_cast<size_t>(slot)];
        if (la.empty()) {
            la.assign(static_cast<size_t>(n_head) * static_cast<size_t>(d) *
                          static_cast<size_t>(d),
                      0.0f);
        }
        // Per-slot reset: a group containing position 0 starts fresh
        // (chunked prefill — only a slot's first chunk has pos 0).
        bool reset = current_positions_.empty();
        for (int64_t t : rows) {
            if (static_cast<size_t>(t) < current_positions_.size() &&
                current_positions_[static_cast<size_t>(t)] == 0) {
                reset = true;
                break;
            }
        }
        if (reset) {
            std::fill(la.begin(), la.end(), 0.0f);
        }
        for (int64_t t : rows) {
            float* out_row = out_ptr + t * hd;
            double rms_sum = 0.0;
            for (int64_t h = 0; h < n_head; ++h) {
                // Q_h[i] = qkv[h*3d+i], K_h[i] = qkv[h*3d+d+i], V_h[i] = qkv[h*3d+2d+i]
                // (head-major, [Q|K|V] within each head — the W_qkv output layout).
                const float* qrow = qkv_ptr + t * qkv_out + h * (3 * d);
                const float* krow = qrow + d;
                const float* vrow = qrow + 2 * d;
                float* S = la.data() + (h * d) * d;  // S_h [d,d], row-major
                const float dec = decay[static_cast<size_t>(h)];
                float* orow = out_row + h * d;
                float kq = 0.0f;
                for (int64_t i = 0; i < d; ++i) kq += krow[i] * qrow[i];
                for (int64_t i = 0; i < d; ++i) {
                    float acc = 0.0f;
                    const float* Srow = S + i * d;
                    for (int64_t j = 0; j < d; ++j)
                        acc += Srow[j] * (qrow[j] * dec);
                    orow[i] = acc + vrow[i] * kq;
                }
                for (int64_t i = 0; i < d; ++i)
                    rms_sum += static_cast<double>(orow[i]) * static_cast<double>(orow[i]);
                // State update (after the read): S_h = S_h*dec + K_h outer V_h.
                for (int64_t i = 0; i < d; ++i) {
                    float* Srow = S + i * d;
                    for (int64_t j = 0; j < d; ++j)
                        Srow[j] = Srow[j] * dec + krow[i] * vrow[j];
                }
            }
            // RMS over the full [n_head*d], then attn_norm_2, then the sigmoid gate.
            const float rms =
                1.0f / std::sqrt(static_cast<float>(rms_sum / static_cast<double>(hd)) + eps);
            const float* grow = g_ptr + t * hd;
            for (int64_t i = 0; i < hd; ++i)
                out_row[i] = (1.0f / (1.0f + std::exp(-grow[i]))) *
                             (out_row[i] * rms * attn_norm_2_w[i]);
        }
    }

    // 6. O projection ([n_head*d] -> n_embd), then the norm-residual add:
    //    out = W_o@gated + residual_scale*normed (the raw input is NOT in the
    //    residual — MiniMax-01 carries the scaled stage-normed input).
    Tensor outp = allocate_scratch({n_tokens, n_embd});
    float* op = static_cast<float*>(outp.data_ptr());
    float* output_ptr = static_cast<float*>(output.data_ptr());
    backend_->begin_gpu_scope();
    weight_dispatcher_->dispatch_gemm(prefix + "attn_output", out_ptr, op,
                                      n_tokens, hd, n_embd);
    backend_->end_gpu_scope();
    backend_->synchronize();
    for (int64_t i = 0; i < n_tokens * n_embd; ++i)
        output_ptr[i] = op[i] + graph_.residual_scale * normed_ptr[i];

    LOG_DEBUG("LinearLa layer %d complete", layer_idx);
}

void TransformerExecutor::execute_kda(
    int32_t layer_idx,
    const Tensor& input,
    Tensor& output)
{
    LOG_DEBUG("Kda layer %d start", layer_idx);
    std::string prefix = layer_weight_prefix(layer_idx);
    const AttentionSpec& spec = layer_spec(layer_idx).attn;

    const int64_t n_embd = graph_.embed.n_embd;
    const int64_t n_head = spec.n_head;
    const int64_t d = spec.kda_head_dim;          // per-head dim
    const int64_t d_inner = n_head * d;           // Q/K/V width
    const int64_t d_conv = spec.kda_conv_k;       // causal conv kernel (4 in Kimi)
    if (n_head <= 0 || d <= 0 || d_conv <= 1) {
        throw std::runtime_error("Kda layer " + std::to_string(layer_idx) +
            " has invalid dims (n_head/d/conv_k = " + std::to_string(n_head) +
            "/" + std::to_string(d) + "/" + std::to_string(d_conv) + ")");
    }
    const int64_t n_tokens = input.shape().dims[0];
    const float eps = graph_.norm_eps;

    const auto* attn_norm = weight_dispatcher_->get_weight(prefix + "attn_norm");
    const auto* wqkv = weight_dispatcher_->get_weight(prefix + "attn_qkv");
    const auto* wq = weight_dispatcher_->get_weight(prefix + "attn_q");
    const auto* wk = weight_dispatcher_->get_weight(prefix + "attn_k");
    const auto* wv = weight_dispatcher_->get_weight(prefix + "attn_v");
    const auto* wf_a = weight_dispatcher_->get_weight(prefix + "ssm_f_a");
    const auto* wf_b = weight_dispatcher_->get_weight(prefix + "ssm_f_b");
    const auto* wg_a = weight_dispatcher_->get_weight(prefix + "ssm_g_a");
    const auto* wg_b = weight_dispatcher_->get_weight(prefix + "ssm_g_b");
    const auto* wbeta = weight_dispatcher_->get_weight(prefix + "ssm_beta");
    const auto* wA = weight_dispatcher_->get_weight(prefix + "ssm_a");
    const auto* wdt = weight_dispatcher_->get_weight(prefix + "ssm_dt");
    const auto* wonrm = weight_dispatcher_->get_weight(prefix + "ssm_norm");
    const auto* wcq = weight_dispatcher_->get_weight(prefix + "ssm_conv1d_q");
    const auto* wck = weight_dispatcher_->get_weight(prefix + "ssm_conv1d_k");
    const auto* wcv = weight_dispatcher_->get_weight(prefix + "ssm_conv1d_v");
    const auto* wo = weight_dispatcher_->get_weight(prefix + "attn_output");
    if (!attn_norm || !wf_a || !wf_b || !wg_a || !wg_b || !wbeta || !wA ||
        !wdt || !wonrm || !wcq || !wck || !wcv || !wo ||
        (!wqkv && (!wq || !wk || !wv))) {
        throw std::runtime_error("Kda weights not loaded for layer " +
            std::to_string(layer_idx));
    }
    auto require_fp32 = [](const char* nm, const QuantizedWeight* w) {
        if (w->gpu_tensor.device_type() == DeviceType::UNKNOWN) {
            throw std::runtime_error(std::string(nm) +
                " has no FP32 view (quantized KDA weights are not supported)");
        }
    };
    require_fp32("attn_qkv", wqkv ? wqkv : wq);
    require_fp32("ssm_f_b", wf_b);
    require_fp32("ssm_g_b", wg_b);
    require_fp32("ssm_a", wA);
    require_fp32("ssm_dt", wdt);
    require_fp32("ssm_norm", wonrm);
    require_fp32("ssm_conv1d_q", wcq);

    // The decay rate (g1) and output gate (g2) are each a two-matrix factor
    // (f_a/f_b and g_a/g_b). Their intermediate width is read from the f_b/g_b
    // input dim (the chain's source of truth), so this is correct for any
    // factorization — not just head_dim. Validate the output width is d_inner.
    const int64_t r_f = wf_b->shape.dims.size() >= 2 ? wf_b->shape.dims[0] : d;
    const int64_t r_g = wg_b->shape.dims.size() >= 2 ? wg_b->shape.dims[0] : d;
    if (wf_b->shape.dims.size() >= 2 && wf_b->shape.dims[1] != d_inner)
        throw std::runtime_error("Kda layer " + std::to_string(layer_idx) +
            ": ssm_f_b output " + std::to_string(wf_b->shape.dims[1]) +
            " != d_inner " + std::to_string(d_inner));
    if (wg_b->shape.dims.size() >= 2 && wg_b->shape.dims[1] != d_inner)
        throw std::runtime_error("Kda layer " + std::to_string(layer_idx) +
            ": ssm_g_b output " + std::to_string(wg_b->shape.dims[1]) +
            " != d_inner " + std::to_string(d_inner));

    // Persistent per-layer state (delta-rule S_h + conv tails), per KV slot
    // (ADR 0018): a group of rows whose minimum position is 0 resets ONLY
    // that slot's state. Slots allocate lazily on first use.
    const SlotGroups slot_groups = batch_rows_by_slot(n_tokens);
    if (static_cast<int32_t>(kda_states_.size()) < static_cast<int32_t>(n_layers()))
        kda_states_.resize(static_cast<size_t>(n_layers()));
    if (static_cast<int32_t>(kda_conv_tails_.size()) < static_cast<int32_t>(n_layers()))
        kda_conv_tails_.resize(static_cast<size_t>(n_layers()));
    std::vector<std::vector<float>>& slot_states =
        kda_states_[static_cast<size_t>(layer_idx)];
    std::vector<std::vector<float>>& slot_tails =
        kda_conv_tails_[static_cast<size_t>(layer_idx)];
    if (slot_states.size() < static_cast<size_t>(slot_groups.n_slots))
        slot_states.resize(static_cast<size_t>(slot_groups.n_slots));
    if (slot_tails.size() < static_cast<size_t>(slot_groups.n_slots))
        slot_tails.resize(static_cast<size_t>(slot_groups.n_slots));
    const size_t tail_sz = static_cast<size_t>(d_conv - 1) * static_cast<size_t>(d_inner);

    // 1. Stage norm (attn_norm).
    const float* input_ptr = static_cast<const float*>(input.data_ptr());
    Tensor normed = allocate_scratch({n_tokens, n_embd});
    float* normed_ptr = static_cast<float*>(normed.data_ptr());
    apply_stage_norm(layer_spec(layer_idx).pre_norm, input_ptr,
                     static_cast<const float*>(attn_norm->gpu_tensor.data_ptr()),
                     nullptr, normed_ptr, n_tokens, n_embd);

    // 2. GEMMs (all on the normed input; g1_pre = f_b@f_a, g2 = g_b@g_a).
    Tensor qkv_pre = allocate_scratch({n_tokens, 3 * d_inner});
    Tensor fa = allocate_scratch({n_tokens, r_f});
    Tensor ga = allocate_scratch({n_tokens, r_g});
    Tensor beta_raw = allocate_scratch({n_tokens, n_head});
    Tensor g1_pre = allocate_scratch({n_tokens, d_inner});
    Tensor g2 = allocate_scratch({n_tokens, d_inner});
    Tensor out_buf = allocate_scratch({n_tokens, d_inner});
    // The per-token conv working set (qconv/kconv/vconv, 3 rows) is consumed within the
    // same iteration of the sequential scan. Give it its own scratch: it must not share
    // out_buf, which only holds the persisted per-token output (orow) for every token.
    Tensor conv_scratch = allocate_scratch({3 * d_inner});
    float* qkv_ptr = static_cast<float*>(qkv_pre.data_ptr());
    float* fa_ptr = static_cast<float*>(fa.data_ptr());
    float* ga_ptr = static_cast<float*>(ga.data_ptr());
    float* beta_ptr = static_cast<float*>(beta_raw.data_ptr());
    float* g1_ptr = static_cast<float*>(g1_pre.data_ptr());
    float* g2_ptr = static_cast<float*>(g2.data_ptr());
    float* out_ptr = static_cast<float*>(out_buf.data_ptr());
    float* conv_scratch_ptr = static_cast<float*>(conv_scratch.data_ptr());
    {
        backend_->begin_gpu_scope();
        if (wqkv) {
            weight_dispatcher_->dispatch_gemm(prefix + "attn_qkv", normed_ptr,
                qkv_ptr, n_tokens, n_embd, 3 * d_inner);
        } else {
            weight_dispatcher_->dispatch_gemm(prefix + "attn_q", normed_ptr,
                qkv_ptr, n_tokens, n_embd, d_inner);
            weight_dispatcher_->dispatch_gemm(prefix + "attn_k", normed_ptr,
                qkv_ptr + d_inner, n_tokens, n_embd, d_inner);
            weight_dispatcher_->dispatch_gemm(prefix + "attn_v", normed_ptr,
                qkv_ptr + 2 * d_inner, n_tokens, n_embd, d_inner);
        }
        weight_dispatcher_->dispatch_gemm(prefix + "ssm_f_a", normed_ptr, fa_ptr,
            n_tokens, n_embd, r_f);
        weight_dispatcher_->dispatch_gemm(prefix + "ssm_g_a", normed_ptr, ga_ptr,
            n_tokens, n_embd, r_g);
        weight_dispatcher_->dispatch_gemm(prefix + "ssm_beta", normed_ptr, beta_ptr,
            n_tokens, n_embd, n_head);
        weight_dispatcher_->dispatch_gemm(prefix + "ssm_f_b", fa_ptr, g1_ptr,
            n_tokens, r_f, d_inner);
        weight_dispatcher_->dispatch_gemm(prefix + "ssm_g_b", ga_ptr, g2_ptr,
            n_tokens, r_g, d_inner);
        backend_->end_gpu_scope();
        backend_->synchronize();  // the recurrence + conv run on the host.
    }

    // Host-read weights (FP32 views).
    const float* A_w = static_cast<const float*>(wA->gpu_tensor.data_ptr());
    const float* dtb = static_cast<const float*>(wdt->gpu_tensor.data_ptr());
    const float* onrm = static_cast<const float*>(wonrm->gpu_tensor.data_ptr());
    const float* cwq = static_cast<const float*>(wcq->gpu_tensor.data_ptr());
    const float* cwk = static_cast<const float*>(wck->gpu_tensor.data_ptr());
    const float* cwv = static_cast<const float*>(wcv->gpu_tensor.data_ptr());

    // Finalize g1 = A · softplus(f_b(f_a(x)) + dt_b) in place (per channel c,
    // A scales by head c/d; ssm_a is already -exp(A_log) from the converter).
    for (int64_t t = 0; t < n_tokens; ++t) {
        float* g1_t = g1_ptr + t * d_inner;
        for (int64_t c = 0; c < d_inner; ++c) {
            const float a = g1_t[c] + dtb[c];
            const float sp = (a > 20.0f) ? a : std::log1pf(std::expf(a));
            g1_t[c] = A_w[c / d] * sp;
        }
    }

    // Causal depthwise conv1d over a per-(d_conv-1) pre-conv tail, then siLU,
    // then push the (pre-conv) current row into the tail (LFM2/llama rule).
    // conv_w is [d_conv, 1, d_inner] innermost-first: tap j, channel c at
    // conv_w[j + c*d_conv].
    const int64_t T = d_conv - 1;
    auto conv1d = [d_inner, d_conv, T](float* tail, const float* conv_w,
                                       const float* pre_row, float* out_row) {
        for (int64_t c = 0; c < d_inner; ++c) {
            float acc = 0.0f;
            for (int64_t j = 0; j < d_conv; ++j) {
                const float rowj = (j < T) ? tail[j * d_inner + c] : pre_row[c];
                acc += conv_w[j + c * d_conv] * rowj;
            }
            out_row[c] = acc / (1.0f + std::exp(-acc));  // siLU
        }
        for (int64_t r = 0; r < T - 1; ++r)
            for (int64_t c = 0; c < d_inner; ++c)
                tail[r * d_inner + c] = tail[(r + 1) * d_inner + c];
        for (int64_t c = 0; c < d_inner; ++c)
            tail[(T - 1) * d_inner + c] = pre_row[c];
    };

    // 3-9. Sequential per-token scan (token t reads token t-1's S_h + conv
    // tails — the chunked kernel is the same recurrence parallelized). Runs
    // per slot group; the q/k/v tail pointers point into the slot's tails.
    const size_t dsize = static_cast<size_t>(d);
    std::vector<float> qh_b(dsize), kh_b(dsize), vh_b(dsize), stk_b(dsize), delta_b(dsize);
    float* qh = qh_b.data();
    float* kh = kh_b.data();
    float* vh = vh_b.data();
    float* stk = stk_b.data();
    float* delta = delta_b.data();
    for (int32_t slot : slot_groups.slots) {
        const std::vector<int64_t>& rows =
            slot_groups.rows[static_cast<size_t>(slot)];
        std::vector<float>& S = slot_states[static_cast<size_t>(slot)];
        if (S.empty())
            S.assign(static_cast<size_t>(n_head) * static_cast<size_t>(d) *
                         static_cast<size_t>(d),
                     0.0f);
        std::vector<float>& tails = slot_tails[static_cast<size_t>(slot)];
        if (tails.empty())
            tails.assign(3 * tail_sz, 0.0f);
        const float* q_tail = tails.data();
        const float* k_tail = tails.data() + tail_sz;
        const float* v_tail = tails.data() + 2 * tail_sz;
        // Per-slot reset: a group containing position 0 starts fresh
        // (chunked prefill — only a slot's first chunk has pos 0).
        bool reset = current_positions_.empty();
        for (int64_t t : rows) {
            if (static_cast<size_t>(t) < current_positions_.size() &&
                current_positions_[static_cast<size_t>(t)] == 0) {
                reset = true;
                break;
            }
        }
        if (reset) {
            std::fill(S.begin(), S.end(), 0.0f);
            std::fill(tails.begin(), tails.end(), 0.0f);
        }
        for (int64_t t : rows) {
            const float* q_pre = qkv_ptr + t * (3 * d_inner);
            const float* k_pre = q_pre + d_inner;
            const float* v_pre = q_pre + 2 * d_inner;
            float* qconv = conv_scratch_ptr;                   // per-token 3-row conv working set
            float* kconv = qconv + d_inner;
            float* vconv = qconv + 2 * d_inner;
            conv1d(const_cast<float*>(q_tail), cwq, q_pre, qconv);
            conv1d(const_cast<float*>(k_tail), cwk, k_pre, kconv);
            conv1d(const_cast<float*>(v_tail), cwv, v_pre, vconv);

            const float* g1_t = g1_ptr + t * d_inner;
            const float* g2_t = g2_ptr + t * d_inner;
            const float* beta_t = beta_ptr + t * n_head;

            float* orow = out_ptr + t * d_inner;  // final per-token output [d_inner]
            for (int64_t h = 0; h < n_head; ++h) {
                double qs = 0.0, ks = 0.0;
                for (int64_t i = 0; i < d; ++i) {
                    qh[i] = qconv[h * d + i];
                    kh[i] = kconv[h * d + i];
                    vh[i] = vconv[h * d + i];
                    qs += static_cast<double>(qh[i]) * static_cast<double>(qh[i]);
                    ks += static_cast<double>(kh[i]) * static_cast<double>(kh[i]);
                }
                // L2-normalize q/k over the head dim (x/sqrt(Σx²+eps)); the query
                // also folds in the 1/sqrt(d) scale before the recurrence.
                const float qnorm =
                    std::sqrt(static_cast<float>(qs + static_cast<double>(eps))) *
                    std::sqrt(static_cast<float>(d));
                const float knorm =
                    std::sqrt(static_cast<float>(ks + static_cast<double>(eps)));
                for (int64_t i = 0; i < d; ++i) {
                    qh[i] /= qnorm;
                    kh[i] /= knorm;
                }
                float* S_h = S.data() + (h * d) * d;
                for (int64_t i = 0; i < d; ++i)
                    for (int64_t j = 0; j < d; ++j)
                        S_h[i * d + j] *= std::exp(g1_t[h * d + j]);  // decay columns
                for (int64_t j = 0; j < d; ++j) {
                    float acc = 0.0f;
                    for (int64_t i = 0; i < d; ++i)
                        acc += S_h[i * d + j] * kh[i];
                    stk[j] = acc;
                }
                const float beta_h = 1.0f / (1.0f + std::exp(-beta_t[h]));
                for (int64_t j = 0; j < d; ++j)
                    delta[j] = (vh[j] - stk[j]) * beta_h;
                for (int64_t i = 0; i < d; ++i)
                    for (int64_t j = 0; j < d; ++j)
                        S_h[i * d + j] += kh[i] * delta[j];
                // o = Sᵀ · q_scaled: orow[h*d+j] = Σ_i S_h[i*d+j] * qh[i]
                for (int64_t j = 0; j < d; ++j) {
                    float acc = 0.0f;
                    for (int64_t i = 0; i < d; ++i)
                        acc += S_h[i * d + j] * qh[i];
                    orow[h * d + j] = acc;
                }
            }
            // o_norm (RMS over d per head, ssm_norm) · sigmoid(gate g2).
            for (int64_t h = 0; h < n_head; ++h) {
                double ss = 0.0;
                for (int64_t i = 0; i < d; ++i)
                    ss += static_cast<double>(orow[h * d + i]) *
                          static_cast<double>(orow[h * d + i]);
                const float rms =
                    1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(d)) + eps);
                for (int64_t i = 0; i < d; ++i)
                    orow[h * d + i] =
                        (orow[h * d + i] * rms * onrm[i]) / (1.0f + std::exp(-g2_t[h * d + i]));
            }
        }
    }

    // 10. O projection + standard residual add.
    Tensor outp = allocate_scratch({n_tokens, n_embd});
    float* op = static_cast<float*>(outp.data_ptr());
    float* output_ptr = static_cast<float*>(output.data_ptr());
    {
        backend_->begin_gpu_scope();
        weight_dispatcher_->dispatch_gemm(prefix + "attn_output", out_ptr, op,
            n_tokens, d_inner, n_embd);
        backend_->end_gpu_scope();
        backend_->synchronize();
    }
    for (int64_t i = 0; i < n_tokens * n_embd; ++i)
        output_ptr[i] = op[i] + input_ptr[i];

    LOG_DEBUG("Kda layer %d complete", layer_idx);
}

void TransformerExecutor::execute_qwen35_recr(
    int32_t layer_idx,
    const Tensor& input,
    Tensor& output)
{
    LOG_DEBUG("Qwen35Recr layer %d start", layer_idx);
    std::string prefix = layer_weight_prefix(layer_idx);
    const AttentionSpec& spec = layer_spec(layer_idx).attn;

    const int64_t n_embd = graph_.embed.n_embd;
    const int64_t n_k_heads = spec.recr_k_heads;    // ssm_group_count (16)
    const int64_t n_v_heads = spec.recr_v_heads;   // ssm_time_step_rank (32)
    const int64_t hd = spec.recr_head_dim;          // ssm_state_size (128)
    const int64_t conv_k = spec.recr_conv_k;        // ssm_conv_kernel (4)
    if (n_k_heads <= 0 || n_v_heads <= 0 || hd <= 0 || conv_k <= 1) {
        throw std::runtime_error("Qwen35Recr layer " + std::to_string(layer_idx) +
            " has invalid dims (k_heads/v_heads/head_dim/conv_k = " +
            std::to_string(n_k_heads) + "/" + std::to_string(n_v_heads) + "/" +
            std::to_string(hd) + "/" + std::to_string(conv_k) + ")");
    }
    const int64_t key_dim = n_k_heads * hd;         // 2048
    const int64_t value_dim = n_v_heads * hd;       // 4096
    const int64_t conv_channels = key_dim * 2 + value_dim;  // 8192
    const int64_t n_tokens = input.shape().dims[0];
    const float eps = graph_.norm_eps;

    const auto* attn_norm = weight_dispatcher_->get_weight(prefix + "attn_norm");
    const auto* wqkv = weight_dispatcher_->get_weight(prefix + "attn_qkv");
    const auto* wz = weight_dispatcher_->get_weight(prefix + "attn_gate");
    const auto* wbeta = weight_dispatcher_->get_weight(prefix + "ssm_beta");
    const auto* walpha = weight_dispatcher_->get_weight(prefix + "ssm_alpha");
    const auto* wconv = weight_dispatcher_->get_weight(prefix + "ssm_conv1d");
    const auto* wdt = weight_dispatcher_->get_weight(prefix + "ssm_dt.bias");
    const auto* wa = weight_dispatcher_->get_weight(prefix + "ssm_a");
    const auto* wonrm = weight_dispatcher_->get_weight(prefix + "ssm_norm");
    const auto* wo = weight_dispatcher_->get_weight(prefix + "ssm_out");
    if (!attn_norm || !wqkv || !wz || !wbeta || !walpha || !wconv || !wdt || !wa ||
        !wonrm || !wo) {
        throw std::runtime_error("Qwen35Recr weights not loaded for layer " +
            std::to_string(layer_idx));
    }
    auto require_fp32 = [](const char* nm, const QuantizedWeight* w) {
        if (w->gpu_tensor.device_type() == DeviceType::UNKNOWN) {
            throw std::runtime_error(std::string(nm) +
                " has no FP32 view (quantized qwen3.5 conv/norm weights are not supported)");
        }
    };
    require_fp32("ssm_conv1d", wconv);
    require_fp32("ssm_dt.bias", wdt);
    require_fp32("ssm_a", wa);
    require_fp32("ssm_norm", wonrm);

    // Persistent per-layer state (delta-rule S_h + conv tail), per KV slot
    // (ADR 0018): a group of rows whose minimum position is 0 resets ONLY
    // that slot's state. Slots allocate lazily on first use. Shared with
    // qwen4's SSM branch (single-stream) and the MTP spec snapshot.
    const SlotGroups slot_groups = batch_rows_by_slot(n_tokens);
    if (static_cast<int32_t>(qwen35_states_.size()) < static_cast<int32_t>(n_layers()))
        qwen35_states_.resize(static_cast<size_t>(n_layers()));
    if (static_cast<int32_t>(qwen35_conv_tails_.size()) < static_cast<int32_t>(n_layers()))
        qwen35_conv_tails_.resize(static_cast<size_t>(n_layers()));
    std::vector<std::vector<float>>& slot_states =
        qwen35_states_[static_cast<size_t>(layer_idx)];
    std::vector<std::vector<float>>& slot_tails =
        qwen35_conv_tails_[static_cast<size_t>(layer_idx)];
    if (slot_states.size() < static_cast<size_t>(slot_groups.n_slots))
        slot_states.resize(static_cast<size_t>(slot_groups.n_slots));
    if (slot_tails.size() < static_cast<size_t>(slot_groups.n_slots))
        slot_tails.resize(static_cast<size_t>(slot_groups.n_slots));
    const size_t s_sz = static_cast<size_t>(n_v_heads) * static_cast<size_t>(hd) *
                        static_cast<size_t>(hd);
    const size_t tail_sz = static_cast<size_t>(conv_k - 1) * static_cast<size_t>(conv_channels);

    // 1. Stage norm (attn_norm).
    const float* input_ptr = static_cast<const float*>(input.data_ptr());
    Tensor normed = allocate_scratch({n_tokens, n_embd});
    float* normed_ptr = static_cast<float*>(normed.data_ptr());
    apply_stage_norm(layer_spec(layer_idx).pre_norm, input_ptr,
                     static_cast<const float*>(attn_norm->gpu_tensor.data_ptr()),
                     nullptr, normed_ptr, n_tokens, n_embd);

    // 2. Projections (all on the normed input).
    Tensor qkv_pre = allocate_scratch({n_tokens, conv_channels});
    Tensor z_buf = allocate_scratch({n_tokens, value_dim});
    Tensor beta_raw = allocate_scratch({n_tokens, n_v_heads});
    Tensor alpha_raw = allocate_scratch({n_tokens, n_v_heads});
    float* qkv_ptr = static_cast<float*>(qkv_pre.data_ptr());
    float* z_ptr = static_cast<float*>(z_buf.data_ptr());
    float* beta_ptr = static_cast<float*>(beta_raw.data_ptr());
    float* alpha_ptr = static_cast<float*>(alpha_raw.data_ptr());
    {
        backend_->begin_gpu_scope();
        weight_dispatcher_->dispatch_gemm(prefix + "attn_qkv", normed_ptr, qkv_ptr,
            n_tokens, n_embd, conv_channels);
        weight_dispatcher_->dispatch_gemm(prefix + "attn_gate", normed_ptr, z_ptr,
            n_tokens, n_embd, value_dim);
        weight_dispatcher_->dispatch_gemm(prefix + "ssm_beta", normed_ptr, beta_ptr,
            n_tokens, n_embd, n_v_heads);
        weight_dispatcher_->dispatch_gemm(prefix + "ssm_alpha", normed_ptr, alpha_ptr,
            n_tokens, n_embd, n_v_heads);
        backend_->end_gpu_scope();
        backend_->synchronize();
    }

    // 3. gate = softplus(alpha + dt_bias) * ssm_a (per v-head scalar);
    //    beta = sigmoid(raw). Host read of the (already dequantized) alpha/beta
    //    rows on the freshly-synced output is safe.
    const float* A_w = static_cast<const float*>(wa->gpu_tensor.data_ptr());
    const float* dtb = static_cast<const float*>(wdt->gpu_tensor.data_ptr());
    auto softplus = [](float x) { return x > 20.0f ? x : std::log1pf(std::expf(x)); };
    auto sigmoid = [](float x) { return 1.0f / (1.0f + std::expf(-x)); };
    std::vector<float> gates_tok(static_cast<size_t>(n_tokens) * static_cast<size_t>(n_v_heads));
    std::vector<float> betas_tok(static_cast<size_t>(n_tokens) * static_cast<size_t>(n_v_heads));
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t h = 0; h < n_v_heads; ++h) {
            const float g = A_w[h] * softplus(alpha_ptr[t * n_v_heads + h] + dtb[h]);
            const float b = sigmoid(beta_ptr[t * n_v_heads + h]);
            gates_tok[t * n_v_heads + h] = g;
            betas_tok[t * n_v_heads + h] = b;
        }
    }

    // 4. Causal depthwise conv1d over the fused [Q|K|V] buffer + siLU.
    //    conv kernel is [conv_k, 1, conv_channels] innermost-first: tap j,
    //    channel c at conv_w[j + c * conv_k].
    const float* conv_w = static_cast<const float*>(wconv->gpu_tensor.data_ptr());
    const int64_t pre_conv = conv_channels;
    Tensor qconv = allocate_scratch({n_tokens * key_dim});
    Tensor kconv = allocate_scratch({n_tokens * key_dim});
    Tensor vconv = allocate_scratch({n_tokens * value_dim});
    float* qconv_ptr = static_cast<float*>(qconv.data_ptr());
    float* kconv_ptr = static_cast<float*>(kconv.data_ptr());
    float* vconv_ptr = static_cast<float*>(vconv.data_ptr());
    const auto silu = [](float x) { return x / (1.0f + std::expf(-x)); };
    for (int32_t slot : slot_groups.slots) {
        const std::vector<int64_t>& rows =
            slot_groups.rows[static_cast<size_t>(slot)];
        std::vector<float>& tails = slot_tails[static_cast<size_t>(slot)];
        if (tails.empty()) tails.assign(tail_sz, 0.0f);
        float* tail = tails.data();
        // Per-slot reset: a group containing position 0 starts fresh
        // (chunked prefill — only a slot's first chunk has pos 0).
        bool reset = current_positions_.empty();
        for (int64_t t : rows) {
            if (static_cast<size_t>(t) < current_positions_.size() &&
                current_positions_[static_cast<size_t>(t)] == 0) {
                reset = true;
                break;
            }
        }
        if (reset) {
            std::fill(tails.begin(), tails.end(), 0.0f);
        }
        for (int64_t t : rows) {
            const float* pre = qkv_ptr + t * pre_conv;
            // conv → per-channel accumulator, silu → split into q/k/v
            // (q: channels [0, key_dim), k: [key_dim, 2*key_dim), v: [2*key_dim, conv_channels))
            float* q_dst = qconv_ptr + t * key_dim;
            float* k_dst = kconv_ptr + t * key_dim;
            float* v_dst = vconv_ptr + t * value_dim;
            for (int64_t c = 0; c < conv_channels; ++c) {
                float acc = 0.0f;
                for (int64_t j = 0; j < conv_k; ++j) {
                    const float rowj = (j < conv_k - 1) ? tail[j * pre_conv + c] : pre[c];
                    acc += conv_w[j + c * conv_k] * rowj;
                }
                acc = silu(acc);
                // split
                if (c < key_dim) q_dst[c] = acc;
                else if (c < 2 * key_dim) k_dst[c - key_dim] = acc;
                else v_dst[c - 2 * key_dim] = acc;
            }
            // push the pre-conv row into the tail (oldest first): shift the oldest
            // (conv_k - 2) rows, then append the current row at the last slot.
            for (int64_t j = 0; j < conv_k - 2; ++j) {
                for (int64_t c = 0; c < conv_channels; ++c)
                    tail[j * pre_conv + c] = tail[(j + 1) * pre_conv + c];
            }
            for (int64_t c = 0; c < conv_channels; ++c)
                tail[(conv_k - 2) * pre_conv + c] = pre[c];
        }
    }

    // 5. Per (token, v-head): L2-norm q/k (over the head dim), the 1/sqrt(hd)
    //    query scale folded into the recurrence (q = l2n(x)/sqrt(hd)), then the
    //    gated delta-rule scan.
    // L2-norm each head row (q over key_dim → k_heads, k over key_dim → k_heads).
    // The reference's build_gdn_l2_norm is x / sqrt(Σx² + eps) (the 1/sqrt(n)
    // scale from rms_norm(x, eps/n)·1/sqrt(n) cancels).
    auto l2_norm_rows = [eps, hd](float* buf, int64_t n_heads, int64_t n_tokens) {
        for (int64_t r = 0; r < n_tokens * n_heads; ++r) {
            float* row = buf + r * hd;
            double s = 0.0;
            for (int64_t i = 0; i < hd; ++i)
                s += static_cast<double>(row[i]) * static_cast<double>(row[i]);
            const float norm = std::sqrt(static_cast<float>(s) + eps);
            for (int64_t i = 0; i < hd; ++i) row[i] /= norm;
        }
    };
    l2_norm_rows(qconv_ptr, n_k_heads, n_tokens);
    l2_norm_rows(kconv_ptr, n_k_heads, n_tokens);

    const float q_scale = 1.0f / std::sqrt(static_cast<float>(hd));
    // The attention-side result [n_tokens, value_dim] lives in a scratch —
    // the output buffer is [n_tokens, n_embd] and only ever holds the final
    // post-O-projection residual.
    Tensor attn_out = allocate_scratch({n_tokens, value_dim});
    float* out_ptr = static_cast<float*>(attn_out.data_ptr());

    // per-head scratch (q/k repeated from k-heads to v-heads)
    std::vector<float> q_tmp(static_cast<size_t>(hd));
    std::vector<float> k_tmp(static_cast<size_t>(hd));
    std::vector<double> sk_acc(static_cast<size_t>(hd));

    for (int32_t slot : slot_groups.slots) {
        const std::vector<int64_t>& rows =
            slot_groups.rows[static_cast<size_t>(slot)];
        std::vector<float>& S = slot_states[static_cast<size_t>(slot)];
        if (S.empty()) S.assign(s_sz, 0.0f);
        // Per-slot reset: a group containing position 0 starts fresh
        // (chunked prefill — only a slot's first chunk has pos 0).
        bool reset = current_positions_.empty();
        for (int64_t t : rows) {
            if (static_cast<size_t>(t) < current_positions_.size() &&
                current_positions_[static_cast<size_t>(t)] == 0) {
                reset = true;
                break;
            }
        }
        if (reset) {
            std::fill(S.begin(), S.end(), 0.0f);
        }
        for (int64_t t : rows) {
            const float* q_t = qconv_ptr + t * key_dim;
            const float* k_t = kconv_ptr + t * key_dim;
            const float* v_t = vconv_ptr + t * value_dim;
            float* orow = out_ptr + t * value_dim;
            const float* beta_t = betas_tok.data() + t * n_v_heads;
            const float* gate_t = gates_tok.data() + t * n_v_heads;

            for (int64_t h = 0; h < n_v_heads; ++h) {
                // MODULO head sharing, as the reference's gated-delta-net op
                // (ggml ops.cpp: iq1 = iv1 % neq1) — NOT contiguous replication.
                const int64_t k_head = h % n_k_heads;
                float* q_tmp_ptr = q_tmp.data();
                float* k_tmp_ptr = k_tmp.data();
                for (int64_t i = 0; i < hd; ++i) {
                    q_tmp_ptr[i] = q_t[k_head * hd + i] * q_scale;
                    k_tmp_ptr[i] = k_t[k_head * hd + i];
                }
                const float b = beta_t[h];
                const float g = gate_t[h];
                const float decay = std::exp(g);
                float* S_h = S.data() + static_cast<size_t>(h) * hd * hd;
                // exp decay
                for (int64_t i = 0; i < hd; ++i)
                    for (int64_t j = 0; j < hd; ++j)
                        S_h[i * hd + j] *= decay;
                // sk = s^T k  (sk[j] = sum_i s[i,j] k[i])
                for (int64_t j = 0; j < hd; ++j) {
                    double acc = 0.0;
                    for (int64_t i = 0; i < hd; ++i)
                        acc += static_cast<double>(S_h[i * hd + j]) * static_cast<double>(k_tmp_ptr[i]);
                    sk_acc[j] = acc;
                }
                // d = (v - sk) * beta
                for (int64_t j = 0; j < hd; ++j) {
                    const float v_j = v_t[h * hd + j];
                    const float d_j = (v_j - static_cast<float>(sk_acc[j])) * b;
                    for (int64_t i = 0; i < hd; ++i)
                        S_h[i * hd + j] += k_tmp_ptr[i] * d_j;
                }
                // o = s^T q  (o[j] = sum_i s[i,j] q[i])
                for (int64_t j = 0; j < hd; ++j) {
                    double acc = 0.0;
                    for (int64_t i = 0; i < hd; ++i)
                        acc += static_cast<double>(S_h[i * hd + j]) * static_cast<double>(q_tmp_ptr[i]);
                    orow[h * hd + j] = static_cast<float>(acc);
                }
            }

            // z-gated output: rms_norm(o, ssm_norm) * silu(z).
            const float* onrm = static_cast<const float*>(wonrm->gpu_tensor.data_ptr());
            const float* z_t = z_ptr + t * value_dim;
            for (int64_t h = 0; h < n_v_heads; ++h) {
                double ss = 0.0;
                for (int64_t i = 0; i < hd; ++i) {
                    const float o = orow[h * hd + i];
                    ss += static_cast<double>(o) * static_cast<double>(o);
                }
                const float rms = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(hd)) + eps);
                for (int64_t i = 0; i < hd; ++i) {
                    const float o = orow[h * hd + i] * rms * onrm[i];
                    const float z = z_t[h * hd + i];
                    orow[h * hd + i] = o * (z / (1.0f + std::expf(-z)));
                }
            }
        }
    }

    // 6. O projection + standard residual add.
    Tensor outp = allocate_scratch({n_tokens, n_embd});
    float* op = static_cast<float*>(outp.data_ptr());
    float* output_ptr = static_cast<float*>(output.data_ptr());
    {
        backend_->begin_gpu_scope();
        weight_dispatcher_->dispatch_gemm(prefix + "ssm_out", out_ptr, op,
            n_tokens, value_dim, n_embd);
        backend_->end_gpu_scope();
        backend_->synchronize();
    }
    const float* input_ptr2 = static_cast<const float*>(input.data_ptr());
    for (int64_t i = 0; i < n_tokens * n_embd; ++i)
        output_ptr[i] = op[i] + input_ptr2[i];

    LOG_DEBUG("Qwen35Recr layer %d complete", layer_idx);
}

void TransformerExecutor::execute_shortconv(int32_t layer_idx, const Tensor& input, Tensor& output) {
    std::string prefix = layer_weight_prefix(layer_idx);
    const auto* attn_norm = weight_dispatcher_->get_weight(prefix + "attn_norm");
    const auto* in_proj = weight_dispatcher_->get_weight(prefix + "shortconv.in_proj");
    const auto* out_proj = weight_dispatcher_->get_weight(prefix + "shortconv.out_proj");
    const auto* conv_w = weight_dispatcher_->get_weight(prefix + "shortconv.conv");
    if (!attn_norm || !in_proj || !out_proj || !conv_w) {
        throw std::runtime_error(
            "Shortconv weights not loaded for layer " + std::to_string(layer_idx));
    }

    int64_t n_embd = graph_.embed.n_embd;
    int64_t n_tokens = input.shape().dims[0];

    // Conv kernel: l_cache taps of width n_embd (FP32). For LFM2.5 l_cache=3.
    // The GGUF tensor is [l_cache, n_embd] with dims[0] (the l_cache taps)
    // innermost — the channel-major innermost-first layout every GGUF tensor
    // uses — so element (tap j, channel d) is at offset j + d*l_cache (NOT
    // j*n_embd+d; the taps are strided by l_cache, not contiguous rows).
    // taps[0] is the oldest, taps[l_cache-1] the current token (causal).
    int64_t l_cache = conv_w->shape.dims[0];  // number of taps
    if (conv_w->shape.dims.size() != 2 || conv_w->shape.dims[1] != n_embd ||
        l_cache < 2) {
        throw std::runtime_error("shortconv layer " + std::to_string(layer_idx) +
            " has unexpected conv shape (expected [l_cache>=2, n_embd=" +
            std::to_string(n_embd) + "])");
    }

    const float* conv_taps = static_cast<const float*>(conv_w->gpu_tensor.data_ptr());

    // Step 1: RMSNorm of the layer input (operator norm), then in_proj [n_tokens, 3*n_embd].
    Tensor normed = allocate_scratch({n_tokens, n_embd});
    const float* input_ptr = static_cast<const float*>(input.data_ptr());
    float* normed_ptr = static_cast<float*>(normed.data_ptr());
    const float* attn_norm_w = static_cast<const float*>(attn_norm->gpu_tensor.data_ptr());
    Tensor bcx = allocate_scratch({n_tokens, 3 * n_embd});
    float* bcx_ptr = static_cast<float*>(bcx.data_ptr());
    // The b*x / conv / gating below run on the host: one GPU island around
    // the norm + in_proj, then a device sync (no-op on CPU).
    backend_->begin_gpu_scope();
    backend_->dispatch_rms_norm_with_weights(input_ptr, attn_norm_w, normed_ptr,
                                             n_tokens, n_embd);
    weight_dispatcher_->dispatch_gemm(prefix + "shortconv.in_proj", normed_ptr,
                                      bcx_ptr, n_tokens, n_embd, 3 * n_embd);
    backend_->end_gpu_scope();
    backend_->synchronize();

    // Step 2: split bcx into b (first n_embd), c (middle), x (last).
    // bx[t][d] = b[t][d] * x[t][d]
    Tensor bx = allocate_scratch({n_tokens, n_embd});
    float* bx_ptr = static_cast<float*>(bx.data_ptr());
    for (int64_t t = 0; t < n_tokens; ++t) {
        const float* b_row = bcx_ptr + t * 3 * n_embd;
        const float* c_row = b_row + n_embd;
        const float* x_row = b_row + 2 * n_embd;
        for (int64_t d = 0; d < n_embd; ++d) {
            bx_ptr[t * n_embd + d] = b_row[d] * x_row[d];
        }
    }

    // Step 3: causal (right-aligned) conv, matching the LFM2 reference
    // (transformers causal_conv1d_fn / causal_conv1d_update):
    // conv_out[t][d] = sum_{j=0}^{l_cache-2} taps[j][d] * state[j][d]
    //                  + taps[l_cache-1][d] * bx[t][d],
    // i.e. taps[0] hits the oldest row and taps[l_cache-1] the current one.
    // The state holds the (l_cache-1) previous bx rows (oldest first) and
    // persists ACROSS batches — HF LFM2 keeps this conv_state in the cache,
    // so a 1-token decode still sees its l_cache-1 predecessors. Per-slot
    // (ADR 0018): each group's conv below runs against ITS slot's tail, and
    // a group containing position 0 resets only that slot. Mirrors the SSM
    // conv-tail machinery.
    const SlotGroups slot_groups = batch_rows_by_slot(n_tokens);
    const int32_t n_steps = n_layers();
    if (static_cast<int32_t>(shortconv_states_.size()) < n_steps) {
        shortconv_states_.resize(static_cast<size_t>(n_steps));
    }
    std::vector<std::vector<float>>& slot_states =
        shortconv_states_[static_cast<size_t>(layer_idx)];
    if (slot_states.size() < static_cast<size_t>(slot_groups.n_slots)) {
        slot_states.resize(static_cast<size_t>(slot_groups.n_slots));
    }

    Tensor conv_out = allocate_scratch({n_tokens, n_embd});
    float* conv_ptr = static_cast<float*>(conv_out.data_ptr());
    const int64_t last_tap = l_cache - 1;
    for (int32_t slot : slot_groups.slots) {
        const std::vector<int64_t>& rows =
            slot_groups.rows[static_cast<size_t>(slot)];
        std::vector<float>& cstate = slot_states[static_cast<size_t>(slot)];
        if (cstate.empty()) {
            cstate.assign(static_cast<size_t>((l_cache - 1) * n_embd), 0.0f);
        }
        // Per-slot reset: a group containing position 0 starts fresh
        // (chunked prefill — only a slot's first chunk has pos 0).
        bool reset = current_positions_.empty();
        for (int64_t t : rows) {
            if (static_cast<size_t>(t) < current_positions_.size() &&
                current_positions_[static_cast<size_t>(t)] == 0) {
                reset = true;
                break;
            }
        }
        if (reset) {
            std::fill(cstate.begin(), cstate.end(), 0.0f);
        }
        for (int64_t t : rows) {
            const float* bxrow = bx_ptr + t * n_embd;
            float* crow = conv_ptr + t * n_embd;
            for (int64_t d = 0; d < n_embd; ++d) {
                // conv_taps is channel-major: element (tap j, channel d) lives at
                // d*l_cache + j (dims[0]=l_cache is innermost). cstate is tekom's
                // own [l_cache-1, n_embd] row-major state, unchanged.
                const float* tap = conv_taps + d * l_cache;
                float acc = 0.0f;
                for (int64_t j = 0; j < last_tap; ++j)
                    acc += tap[j] * cstate[static_cast<size_t>(j * n_embd + d)];
                acc += tap[last_tap] * bxrow[d];
                crow[d] = acc;
            }
            // Push this row in AFTER the conv: this token sees strictly the past.
            if (l_cache > 1) {
                std::memmove(cstate.data(), cstate.data() + n_embd,
                             static_cast<size_t>((l_cache - 2) * n_embd) *
                                 sizeof(float));
                std::memcpy(cstate.data() + (last_tap - 1) * n_embd, bxrow,
                            static_cast<size_t>(n_embd) * sizeof(float));
            }
        }
    }

    // Step 4: gate: y = c * conv_out, then out_proj.
    Tensor gated = allocate_scratch({n_tokens, n_embd});
    float* gated_ptr = static_cast<float*>(gated.data_ptr());
    for (int64_t t = 0; t < n_tokens; ++t) {
        const float* c_row = bcx_ptr + t * 3 * n_embd + n_embd;
        for (int64_t d = 0; d < n_embd; ++d) {
            gated_ptr[t * n_embd + d] = c_row[d] * conv_ptr[t * n_embd + d];
        }
    }

    Tensor shortconv_out = allocate_scratch({n_tokens, n_embd});
    float* out_ptr = static_cast<float*>(shortconv_out.data_ptr());

    // Step 5: out_proj + residual add — one GPU island (no host read between
    // the two dispatches).
    float* output_ptr = static_cast<float*>(output.data_ptr());
    backend_->begin_gpu_scope();
    weight_dispatcher_->dispatch_gemm(prefix + "shortconv.out_proj", gated_ptr,
                                      out_ptr, n_tokens, n_embd, n_embd);
    backend_->dispatch_add(input_ptr, out_ptr, output_ptr, n_tokens * n_embd);
    backend_->end_gpu_scope();

    LOG_DEBUG("Shortconv layer %d complete (l_cache=%ld)", layer_idx, (long)l_cache);
}

} // namespace tekom
