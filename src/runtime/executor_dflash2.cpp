// DFlash2 block-diffusion draft model executor (two-model speculative decoding).
// Reference: llama.cpp src/models/dflash.cpp (graph dispatch, build_inject,
// build_layers, build_dflash2_conv), dflash2.cpp (build_dflash2_selector),
// common/speculative.cpp (the draft-dflash2 driver). The draft GGUF carries no
// token_embd/output — upstream borrows the target's via ctx_other; here both
// resolve from this executor's dispatcher (the two-model wiring hands the
// target's tables over — phase 3).
#include "tekom/runtime/transformer_executor.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace tekom {

namespace {

// Per-token dynamic grouped depthwise conv (upstream build_dflash2_conv).
// out[t][c] = Σ_tap w[t][c][tap] · x[t-tap][c], with the per-token weight the
// SUM of a per-group dynamic coefficient (conv_proj output) and a per-channel
// shared base (conv_base):
//   dyn row layout (projected = 2·kernel·n_groups, conv_proj output-feature
//                  order, innermost-first): j = g + n_groups·(tap + kernel·side)
//   base flat layout ([n_embd, kernel, 2]): c + n_embd·(tap + kernel·side)
// `side` picks the pre- (0) or post- (1) application of one conv pair — both
// sides share the token's coefficient projection. Taps read LEFT only and stay
// inside the token's block (t-tap before the block start contributes 0).
void dflash2_conv(const float* x, const float* dyn, const float* base, float* out,
                  int64_t n_tokens, int64_t n_blocks, int64_t n_embd,
                  int64_t kernel, int64_t group, int32_t side) {
    const int64_t n_groups = n_embd / group;
    const int64_t block_size = n_tokens / n_blocks;
    const int64_t n_taps = std::min(kernel, block_size);
    const int64_t projected = 2 * kernel * n_groups;
    for (int64_t t = 0; t < n_tokens; ++t) {
        const int64_t p = t % block_size;  // position within the block
        const float* dyn_row = dyn + t * projected;
        float* out_row = out + t * n_embd;
        for (int64_t c = 0; c < n_embd; ++c) {
            const int64_t g = c / group;
            float acc = 0.0f;
            for (int64_t tap = 0; tap < n_taps && tap <= p; ++tap) {
                const float w = dyn_row[g + n_groups * (tap + kernel * side)] +
                                base[c + n_embd * (tap + kernel * side)];
                acc += w * x[(t - tap) * n_embd + c];
            }
            out_row[c] = acc;
        }
    }
}

// FP32-view check for a weight the host loop reads directly (the Metal backend
// keeps tensors in shared/unified memory — the inkling conv precedent — so a
// data_ptr() read is valid; a quantized weight has no FP32 view).
const float* host_weight(const QuantizedWeight* w, const char* what) {
    if (!w) throw std::runtime_error(std::string(what) + " not loaded");
    if (w->gpu_tensor.device_type() == DeviceType::UNKNOWN) {
        throw std::runtime_error(std::string(what) +
            " has no FP32 view (host-read weights must be FP32-resident)");
    }
    return static_cast<const float*>(w->gpu_tensor.data_ptr());
}

} // namespace

// ── Injection decode (upstream build_inject + store_inject_kv) ──────────

void TransformerExecutor::execute_dflash2_inject(const float* features, int64_t n_rows,
                                                 int32_t slot, const int32_t* positions) {
    if (!graph_.dflash2.active) {
        throw std::runtime_error("execute_dflash2_inject: graph is not DFlash2");
    }
    if (!kv_cache_) {
        throw std::runtime_error("execute_dflash2_inject requires a KV cache");
    }
    const int64_t n_embd = graph_.embed.n_embd;

    // fc → enc norm: the fused target features become the draft's layer input.
    Tensor fused = allocate_scratch({n_rows, n_embd});
    float* fused_ptr = static_cast<float*>(fused.data_ptr());
    weight_dispatcher_->dispatch_gemm("fc", features, fused_ptr,
                                      n_rows, graph_.dflash2.n_embd_inp, n_embd);
    const auto* enc_norm = weight_dispatcher_->get_weight("enc.output_norm");
    backend_->begin_gpu_scope();
    backend_->dispatch_rms_norm_with_weights(
        fused_ptr, host_weight(enc_norm, "enc.output_norm"),
        fused_ptr, n_rows, n_embd, graph_.norm_eps);
    backend_->end_gpu_scope();

    // Per layer: K/V from the fused input, stored into the cache at the target
    // positions. NO attention and NO FFN run here — the injected K/V *is* the
    // draft's context memory. (No hadamard rotation: that is the ISWA cache's
    // rotated space; tekom's paged cache stores plain rows.)
    std::vector<int32_t> pos_vec(positions, positions + static_cast<size_t>(n_rows));
    for (int32_t il = 0; il < static_cast<int32_t>(graph_.layers.size()); ++il) {
        const LayerSpec& layer = layer_spec(il);
        const std::string prefix = layer_weight_prefix(il);
        const int64_t n_kv_heads = layer.attn.n_head_kv;
        const int64_t head_dim = layer.attn.head_dim;
        const int64_t kv_dim = n_kv_heads * head_dim;

        Tensor k_out = allocate_scratch({n_rows, kv_dim});
        Tensor v_out = allocate_scratch({n_rows, kv_dim});
        backend_->begin_gpu_scope();
        weight_dispatcher_->dispatch_gemm(prefix + "attn_k", fused_ptr,
                                          static_cast<float*>(k_out.data_ptr()),
                                          n_rows, n_embd, kv_dim);
        weight_dispatcher_->dispatch_gemm(prefix + "attn_v", fused_ptr,
                                          static_cast<float*>(v_out.data_ptr()),
                                          n_rows, n_embd, kv_dim);
        backend_->end_gpu_scope();

        Tensor k_attn = allocate_scratch({n_rows, kv_dim});
        Tensor v_attn = allocate_scratch({n_rows, kv_dim});
        embd_to_attention(static_cast<const float*>(k_out.data_ptr()),
                          static_cast<float*>(k_attn.data_ptr()),
                          n_rows, n_kv_heads, head_dim, kv_dim);
        embd_to_attention(static_cast<const float*>(v_out.data_ptr()),
                          static_cast<float*>(v_attn.data_ptr()),
                          n_rows, n_kv_heads, head_dim, kv_dim);

        // K norm: per (token, kv-head) row over head_dim (upstream build_norm).
        const auto* k_norm = weight_dispatcher_->get_weight(prefix + "attn_k_norm");
        backend_->begin_gpu_scope();
        backend_->dispatch_rms_norm_with_weights(
            static_cast<float*>(k_attn.data_ptr()),
            host_weight(k_norm, (prefix + "attn_k_norm").c_str()),
            static_cast<float*>(k_attn.data_ptr()),
            n_rows * n_kv_heads, head_dim, graph_.norm_eps);
        backend_->end_gpu_scope();

        // RoPE on K at the target positions. apply_rope rotates q AND k; the
        // injection only keeps K, so a zeroed q of the right shape absorbs the
        // rotation (discarded).
        Tensor q_dummy = allocate_scratch({n_rows, layer.attn.n_head * head_dim});
        backend_->dispatch_fill(0.0f, static_cast<float*>(q_dummy.data_ptr()),
                                n_rows * layer.attn.n_head * head_dim);
        apply_rope(q_dummy, k_attn, pos_vec, n_rows, layer);

        // Store (mirrors run_flash_with_cache's block-table + store loop;
        // cache_layer = layer_idx — DFlash2 layers own their cache rows).
        for (int64_t t = 0; t < n_rows; ++t) {
            const int32_t pos = positions[static_cast<size_t>(t)];
            const int32_t first_in_block =
                (pos / kv_cache_->block_size()) * kv_cache_->block_size();
            if (kv_cache_->block_table_entry(slot, first_in_block) < 0) {
                const int32_t new_block = kv_cache_->alloc_block();
                if (new_block < 0) {
                    throw std::runtime_error("KV cache full: cannot allocate block for slot " +
                        std::to_string(slot) + " position " + std::to_string(pos));
                }
                kv_cache_->set_block_table_entry(slot, first_in_block, new_block);
                kv_cache_->set_block_offset(slot, first_in_block, 0);
            }
            if (kv_cache_->block_table_entry(slot, pos) < 0) {
                kv_cache_->set_block_table_entry(slot, pos,
                    kv_cache_->block_table_entry(slot, first_in_block));
                kv_cache_->set_block_offset(slot, pos, pos % kv_cache_->block_size());
            }
            const float* k_row = static_cast<const float*>(k_attn.data_ptr()) + t * kv_dim;
            const float* v_row = static_cast<const float*>(v_attn.data_ptr()) + t * kv_dim;
            kv_cache_->store_key(slot, pos, il, k_row);
            kv_cache_->store_value(slot, pos, il, v_row);
        }
    }
}

// ── One conv-augmented layer (upstream build_layers body) ───────────────

void TransformerExecutor::execute_dflash2_layer(int32_t layer_idx,
                                                const Tensor& input, Tensor& output) {
    const LayerSpec& layer = layer_spec(layer_idx);
    const std::string prefix = layer_weight_prefix(layer_idx);
    const DFlash2Spec& s2 = graph_.dflash2;
    const int64_t n_embd = graph_.embed.n_embd;
    const int64_t n_tokens = input.shape().dims[0];
    const int64_t n_heads = layer.attn.n_head;
    const int64_t n_kv_heads = layer.attn.n_head_kv;
    const int64_t head_dim = layer.attn.head_dim;
    const int64_t q_dim = n_heads * head_dim;
    const int64_t kv_dim = n_kv_heads * head_dim;
    const bool conv = layer.dflash_conv;
    const int64_t projected = 2 * s2.conv_kernel * (n_embd / s2.conv_group);

    const auto* attn_norm = weight_dispatcher_->get_weight(prefix + "attn_norm");
    const float* attn_norm_w = host_weight(attn_norm, (prefix + "attn_norm").c_str());
    const float* ffn_norm_w = host_weight(
        weight_dispatcher_->get_weight(prefix + "ffn_norm"),
        (prefix + "ffn_norm").c_str());
    const float* conv_base = nullptr;
    const float* ffn_conv_base = nullptr;
    if (conv) {
        conv_base = host_weight(weight_dispatcher_->get_weight(prefix + "attn_conv_base"),
                                (prefix + "attn_conv_base").c_str());
        ffn_conv_base = host_weight(weight_dispatcher_->get_weight(prefix + "ffn_conv_base"),
                                    (prefix + "ffn_conv_base").c_str());
    }

    // ── attention branch ──
    Tensor normed = allocate_scratch({n_tokens, n_embd});
    float* normed_ptr = static_cast<float*>(normed.data_ptr());
    apply_stage_norm(layer.pre_norm, static_cast<const float*>(input.data_ptr()),
                     attn_norm_w, nullptr, normed_ptr, n_tokens, n_embd);

    // attn conv (side 0): one coefficient projection per pair, shared by both
    // sides. The host conv loop reads the projection output → sync first.
    // Both buffers stay function-scoped: qkv_in points INTO attn_conved, which
    // must outlive the projections below (a block-scoped Tensor frees the
    // scratch and dangles the pointer — ASan caught exactly that).
    Tensor attn_dyn, attn_conved;
    const float* qkv_in = normed_ptr;
    if (conv) {
        attn_dyn = allocate_scratch({n_tokens, projected});
        float* dyn_ptr = static_cast<float*>(attn_dyn.data_ptr());
        backend_->begin_gpu_scope();
        weight_dispatcher_->dispatch_gemm(prefix + "attn_conv_proj", normed_ptr, dyn_ptr,
                                          n_tokens, n_embd, projected);
        backend_->end_gpu_scope();
        backend_->synchronize();
        attn_conved = allocate_scratch({n_tokens, n_embd});
        float* conved_ptr = static_cast<float*>(attn_conved.data_ptr());
        dflash2_conv(normed_ptr, dyn_ptr, conv_base, conved_ptr,
                     n_tokens, /*n_blocks=*/1, n_embd, s2.conv_kernel, s2.conv_group, 0);
        qkv_in = conved_ptr;
    }

    Tensor q_out = allocate_scratch({n_tokens, q_dim});
    Tensor k_out = allocate_scratch({n_tokens, kv_dim});
    Tensor v_out = allocate_scratch({n_tokens, kv_dim});
    backend_->begin_gpu_scope();
    weight_dispatcher_->dispatch_gemm(prefix + "attn_q", qkv_in,
                                      static_cast<float*>(q_out.data_ptr()),
                                      n_tokens, n_embd, q_dim);
    weight_dispatcher_->dispatch_gemm(prefix + "attn_k", qkv_in,
                                      static_cast<float*>(k_out.data_ptr()),
                                      n_tokens, n_embd, kv_dim);
    weight_dispatcher_->dispatch_gemm(prefix + "attn_v", qkv_in,
                                      static_cast<float*>(v_out.data_ptr()),
                                      n_tokens, n_embd, kv_dim);
    backend_->end_gpu_scope();

    Tensor q_attn = allocate_scratch({n_tokens, q_dim});
    Tensor k_attn = allocate_scratch({n_tokens, kv_dim});
    Tensor v_attn = allocate_scratch({n_tokens, kv_dim});
    embd_to_attention(static_cast<const float*>(q_out.data_ptr()),
                      static_cast<float*>(q_attn.data_ptr()), n_tokens, n_heads, head_dim, q_dim);
    embd_to_attention(static_cast<const float*>(k_out.data_ptr()),
                      static_cast<float*>(k_attn.data_ptr()), n_tokens, n_kv_heads, head_dim, kv_dim);
    embd_to_attention(static_cast<const float*>(v_out.data_ptr()),
                      static_cast<float*>(v_attn.data_ptr()), n_tokens, n_kv_heads, head_dim, kv_dim);
    apply_qk_norm(layer_idx, q_attn, k_attn, n_tokens);
    apply_rope(q_attn, k_attn, current_positions_, n_tokens, layer);

    // Non-causal windowed attention over [committed cache + this block]:
    // run_flash_with_cache reads causal/window from the LayerSpec (the builder
    // set causal=false, window=sliding_window) and stores this block's K/V.
    Tensor attn_reshaped = allocate_scratch({n_tokens, q_dim});
    run_flash_with_cache(layer_idx, n_tokens, n_heads, n_kv_heads, head_dim,
                         static_cast<const float*>(q_attn.data_ptr()),
                         static_cast<const float*>(k_attn.data_ptr()),
                         static_cast<const float*>(v_attn.data_ptr()),
                         static_cast<float*>(attn_reshaped.data_ptr()));

    Tensor attn_out = allocate_scratch({n_tokens, q_dim});
    attention_to_embd(static_cast<const float*>(attn_reshaped.data_ptr()),
                      static_cast<float*>(attn_out.data_ptr()),
                      n_tokens, n_heads, head_dim, q_dim);
    Tensor o_proj = allocate_scratch({n_tokens, n_embd});
    float* o_ptr = static_cast<float*>(o_proj.data_ptr());
    backend_->begin_gpu_scope();
    weight_dispatcher_->dispatch_gemm(prefix + "attn_output",
                                      static_cast<const float*>(attn_out.data_ptr()),
                                      o_ptr, n_tokens, q_dim, n_embd);
    backend_->end_gpu_scope();

    const float* attn_branch = o_ptr;
    Tensor o_conved;
    if (conv) {
        // attn conv (side 1) on the O-proj output, same dynamic coefficients.
        o_conved = allocate_scratch({n_tokens, n_embd});
        float* oc_ptr = static_cast<float*>(o_conved.data_ptr());
        backend_->synchronize();
        dflash2_conv(o_ptr, static_cast<const float*>(attn_dyn.data_ptr()), conv_base, oc_ptr,
                     n_tokens, 1, n_embd, s2.conv_kernel, s2.conv_group, 1);
        attn_branch = oc_ptr;
    }
    Tensor ffn_inp = allocate_scratch({n_tokens, n_embd});
    float* ffn_inp_ptr = static_cast<float*>(ffn_inp.data_ptr());
    backend_->begin_gpu_scope();
    backend_->dispatch_add(static_cast<const float*>(input.data_ptr()), attn_branch,
                           ffn_inp_ptr, n_tokens * n_embd);
    backend_->end_gpu_scope();

    // ── FFN branch ──
    Tensor ffn_normed = allocate_scratch({n_tokens, n_embd});
    float* ffn_normed_ptr = static_cast<float*>(ffn_normed.data_ptr());
    apply_stage_norm(layer.pre_norm, ffn_inp_ptr, ffn_norm_w, nullptr,
                     ffn_normed_ptr, n_tokens, n_embd);

    const float* ffn_in = ffn_normed_ptr;
    Tensor ffn_dyn, ffn_conved;  // function-scoped: ffn_in points into ffn_conved
    if (conv) {
        ffn_dyn = allocate_scratch({n_tokens, projected});
        float* dyn_ptr = static_cast<float*>(ffn_dyn.data_ptr());
        backend_->begin_gpu_scope();
        weight_dispatcher_->dispatch_gemm(prefix + "ffn_conv_proj", ffn_normed_ptr, dyn_ptr,
                                          n_tokens, n_embd, projected);
        backend_->end_gpu_scope();
        backend_->synchronize();
        ffn_conved = allocate_scratch({n_tokens, n_embd});
        float* conved_ptr = static_cast<float*>(ffn_conved.data_ptr());
        dflash2_conv(ffn_normed_ptr, dyn_ptr, ffn_conv_base, conved_ptr,
                     n_tokens, 1, n_embd, s2.conv_kernel, s2.conv_group, 0);
        ffn_in = conved_ptr;
    }

    const int64_t n_ff = layer.ffn.n_ff;
    Tensor gate_out = allocate_scratch({n_tokens, n_ff});
    Tensor up_out = allocate_scratch({n_tokens, n_ff});
    Tensor hidden = allocate_scratch({n_tokens, n_ff});
    float* hidden_ptr = static_cast<float*>(hidden.data_ptr());
    backend_->begin_gpu_scope();
    weight_dispatcher_->dispatch_gemm(prefix + "ffn_gate", ffn_in,
                                      static_cast<float*>(gate_out.data_ptr()),
                                      n_tokens, n_embd, n_ff);
    weight_dispatcher_->dispatch_gemm(prefix + "ffn_up", ffn_in,
                                      static_cast<float*>(up_out.data_ptr()),
                                      n_tokens, n_embd, n_ff);
    backend_->end_gpu_scope();
    // Per-row swiglu OUT of scope (the Metal wrap-in-flight hazard documented
    // at execute_ffn's swiglu loop applies here verbatim).
    for (int64_t t = 0; t < n_tokens; ++t) {
        backend_->dispatch_swiglu(
            static_cast<const float*>(gate_out.data_ptr()) + t * n_ff,
            static_cast<const float*>(up_out.data_ptr()) + t * n_ff,
            hidden_ptr + t * n_ff, n_ff);
    }
    Tensor down_out = allocate_scratch({n_tokens, n_embd});
    float* down_ptr = static_cast<float*>(down_out.data_ptr());
    backend_->begin_gpu_scope();
    weight_dispatcher_->dispatch_gemm(prefix + "ffn_down", hidden_ptr, down_ptr,
                                      n_tokens, n_ff, n_embd);
    backend_->end_gpu_scope();

    const float* ffn_branch = down_ptr;
    Tensor down_conved;
    if (conv) {
        // ffn conv (side 1) on the down output, same dynamic coefficients.
        down_conved = allocate_scratch({n_tokens, n_embd});
        float* dc_ptr = static_cast<float*>(down_conved.data_ptr());
        backend_->synchronize();
        dflash2_conv(down_ptr, static_cast<const float*>(ffn_dyn.data_ptr()), ffn_conv_base,
                     dc_ptr, n_tokens, 1, n_embd, s2.conv_kernel, s2.conv_group, 1);
        ffn_branch = dc_ptr;
    }
    backend_->begin_gpu_scope();
    backend_->dispatch_add(ffn_inp_ptr, ffn_branch,
                           static_cast<float*>(output.data_ptr()), n_tokens * n_embd);
    backend_->end_gpu_scope();
}

// ── Candidate-selector lattice (upstream build_dflash2_selector, host side) ──

void TransformerExecutor::dflash2_selector_lattice(const Tensor& t_embd,
                                                   const Tensor& logits,
                                                   const std::vector<uint32_t>& tokens,
                                                   float* out) {
    const DFlash2Spec& s2 = graph_.dflash2;
    const int64_t n = logits.shape().dims[0];
    const int64_t n_vocab = logits.shape().dims[1];  // trimmed to the draft vocab
    const int64_t K = s2.selector_top_k;
    const int64_t R = s2.selector_rank;
    const int64_t row_w = K + K * K;
    if (K <= 0 || R <= 0) {
        throw std::runtime_error("dflash2: selector rank/top_k not set");
    }

    // gate = selector_hiddenᵀ · t_embd (the final normalized hidden — upstream
    // reads res->t_embd, set to the post-output-norm state).
    Tensor gate = allocate_scratch({n, R});
    weight_dispatcher_->dispatch_gemm("selector_hidden",
                                      static_cast<const float*>(t_embd.data_ptr()),
                                      static_cast<float*>(gate.data_ptr()), n,
                                      graph_.embed.n_embd, R);

    const auto* prev_w = weight_dispatcher_->get_weight("selector_predecessor");
    const auto* next_w = weight_dispatcher_->get_weight("selector_successor");
    if (!prev_w || !next_w) {
        throw std::runtime_error("dflash2: selector codebooks not loaded");
    }
    // Codebook layout: [R, n_vocab_sel] innermost-first — token t's row is the
    // R contiguous floats at t*R (same shape as the embedding gather).
    const float* prev_p = host_weight(prev_w, "selector_predecessor");
    const float* next_p = host_weight(next_w, "selector_successor");
    if (prev_w->shape.dims.size() < 2 || prev_w->shape.dims[0] != R ||
        next_w->shape.dims[0] != R) {
        throw std::runtime_error("dflash2: selector codebook shape != [rank, vocab]");
    }

    backend_->synchronize();  // host reads of gate/logits below
    const float* gate_p = static_cast<const float*>(gate.data_ptr());
    const float* log_p = static_cast<const float*>(logits.data_ptr());
    const float cap = s2.selector_softcap_post ? s2.logit_softcap : 0.0f;

    std::vector<std::pair<float, int32_t>> scored;
    std::vector<float> unary(static_cast<size_t>(K));
    std::vector<int32_t> cands(static_cast<size_t>(K));
    std::vector<int32_t> pred(static_cast<size_t>(K));
    scored.reserve(static_cast<size_t>(n_vocab));
    const auto by_score = [](const std::pair<float, int32_t>& a,
                             const std::pair<float, int32_t>& b) {
        return a.first > b.first;  // descending; ties in unspecified (deterministic) order
    };

    for (int64_t t = 0; t < n; ++t) {
        float* row = out + static_cast<size_t>(t * row_w);
        if (t == 0) {
            // The anchor row: upstream packs zeros (position 1's predecessor is
            // the anchor TOKEN id, read from the block input, not this row).
            std::fill(row, row + static_cast<size_t>(row_w), 0.0f);
            continue;
        }
        // Top-K over this position's logits (the unary term).
        scored.clear();
        for (int64_t v = 0; v < n_vocab; ++v) {
            scored.emplace_back(log_p[static_cast<size_t>(t * n_vocab + v)],
                                static_cast<int32_t>(v));
        }
        const int64_t k = std::min<int64_t>(K, n_vocab);
        std::nth_element(scored.begin(), scored.begin() + k, scored.end(), by_score);
        std::sort(scored.begin(), scored.begin() + k, by_score);
        for (int64_t b = 0; b < k; ++b) {
            cands[static_cast<size_t>(b)] = scored[static_cast<size_t>(b)].second;
            unary[static_cast<size_t>(b)] = scored[static_cast<size_t>(b)].first;
        }

        // Predecessor ids: position 1 reads the anchor token (a single id, its
        // score repeated across every a); later positions read position t-1's
        // full candidate set.
        const int64_t n_pred = (t == 1) ? 1 : k;
        if (t == 1) {
            pred[0] = static_cast<int32_t>(tokens[0]);
        } else {
            pred.assign(cands.begin(), cands.begin() + k);  // previous row's candidates
        }

        const float* gate_row = gate_p + static_cast<size_t>(t * R);
        for (int64_t b = 0; b < k; ++b) {
            const float* succ = next_p +
                static_cast<size_t>(cands[static_cast<size_t>(b)]) * static_cast<size_t>(R);
            for (int64_t a = 0; a < n_pred; ++a) {
                const float* prd = prev_p +
                    static_cast<size_t>(pred[static_cast<size_t>(a)]) * static_cast<size_t>(R);
                float s = unary[static_cast<size_t>(b)];
                for (int64_t r = 0; r < R; ++r) {
                    s += succ[static_cast<size_t>(r)] *
                         (gate_row[static_cast<size_t>(r)] * prd[static_cast<size_t>(r)]);
                }
                if (cap > 0.0f) s = cap * std::tanh(s / cap);
                row[static_cast<size_t>(K + a * K + b)] = s;
            }
        }
        // The anchor position repeats its single score across every predecessor
        // slot (upstream's n_pred==1 repeat) — keep every read sane.
        if (n_pred == 1) {
            for (int64_t a = 1; a < k; ++a) {
                std::copy(row + static_cast<size_t>(K), row + static_cast<size_t>(2 * K),
                          row + static_cast<size_t>(K + a * K));
            }
        }
        for (int64_t b = 0; b < k; ++b) {
            row[static_cast<size_t>(b)] = static_cast<float>(cands[static_cast<size_t>(b)]);
        }
        if (k < K) std::fill(row + k, row + K, 0.0f);  // tiny-vocab synthetic guard
    }
}

// ── Block decode entry ───────────────────────────────────────────────────

Tensor TransformerExecutor::execute_dflash2_block(const std::vector<uint32_t>& tokens,
                                                  int32_t slot,
                                                  const std::vector<int32_t>& positions,
                                                  float* lattice_out) {
    if (!graph_.dflash2.active) {
        throw std::runtime_error("execute_dflash2_block: graph is not DFlash2");
    }
    const int64_t n = static_cast<int64_t>(tokens.size());
    if (n == 0 || n > graph_.dflash2.block_size) {
        throw std::runtime_error("execute_dflash2_block: single-block ceiling "
            "(n_rows must be 1..block_size)");
    }
    if (positions.size() != tokens.size()) {
        throw std::runtime_error("execute_dflash2_block: positions/tokens size mismatch");
    }
    current_positions_ = positions;
    current_seq_ids_.assign(static_cast<size_t>(n), slot);

    // Embeddings: the draft's own "token_embd" when present (synthetic tests),
    // else the borrowed target table (phase-3 wiring). token_embd_norm RMS is
    // the builder-enabled embed post-stage.
    Tensor inpL;
    lookup_token_embeddings(tokens, inpL);
    apply_embedding_post_stage(inpL);

    Tensor cur = std::move(inpL);
    for (int32_t il = 0; il < static_cast<int32_t>(graph_.layers.size()); ++il) {
        Tensor next = allocate_scratch({n, graph_.embed.n_embd});
        execute_dflash2_layer(il, cur, next);
        cur = std::move(next);
    }
    // output_norm (the selector's t_embd gate source) → LM head → trim padded
    // rows to the draft vocab (upstream build_logits) → lattice.
    Tensor normed = apply_final_rms_norm(cur);
    Tensor logits = project_lm_head(normed);
    const int64_t vocab = graph_.embed.n_vocab;
    if (logits.shape().dims[1] > vocab) {
        const int64_t w = logits.shape().dims[1];
        Tensor trimmed = allocate_scratch({n, vocab});
        for (int64_t t = 0; t < n; ++t) {
            std::memcpy(static_cast<float*>(trimmed.data_ptr()) + t * vocab,
                        static_cast<const float*>(logits.data_ptr()) + t * w,
                        static_cast<size_t>(vocab) * sizeof(float));
        }
        logits = std::move(trimmed);
    }
    dflash2_selector_lattice(normed, logits, tokens, lattice_out);

    current_positions_.clear();
    current_seq_ids_.clear();
    return logits;
}

} // namespace tekom