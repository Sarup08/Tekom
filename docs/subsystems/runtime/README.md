# Runtime Subsystem

The runtime subsystem is the actual inference engine. It owns the transformer
forward pass: loading weights onto the device, maintaining the KV cache, and
executing each layer's attention + FFN pipeline by dispatching kernels to the
active `IBackend` (CUDA, Metal, or the CPU fallback). It is what
`llama_context` calls to turn token IDs into logits.

## Where the code lives

| File | Role |
| --- | --- |
| `include/tekom/runtime/transformer_executor.h` + `src/runtime/transformer_executor.cpp` | `TransformerExecutor` — the forward-pass orchestrator (driver: prefill/decode/async, KV cache, layer dispatch). The concern implementations live in `src/runtime/executor_{attention,recurrent,qwen4,inkling,ffn,common,embeddings,gemma4}.cpp` — a mechanical split of the former monolith; every function is a member declared in the header. |
| `include/tekom/runtime/layer_scheduler.h` + `src/runtime/layer_scheduler.cpp` | `LayerExecutionScheduler` interface, `ExecutionPlan`/`LayerOp`, `create_layer_scheduler()` factory. |
| `include/tekom/runtime/cuda_layer_scheduler.h` | `CudaLayerScheduler` (CUDA streams + events). |
| `include/tekom/runtime/metal_layer_scheduler.h` + `src/runtime/metal_layer_scheduler.mm` | `MetalLayerScheduler` (synchronous in-order runner on the backend's queue). |
| `src/runtime/metal_layer_scheduler_factory.mm` | Metal scheduler construction. |
| `include/tekom/runtime/weight_dispatcher.h` + `src/runtime/weight_dispatcher.cpp` | `WeightDispatcher` — quantization-aware weight management. |
| `include/tekom/runtime/kpool_cache.h` + `src/runtime/kpool_cache.cpp` | `KpoolCache` — per-layer QSA indexer pool state (pooled keys + in-progress block staging + a per-cell raw-key mirror for speculative rollback; ADR 0009, ADR 0012). |
| `include/tekom/runtime/speculative_decode.h` + `src/runtime/speculative_decode.cpp` | `MtpSpecDecoder` — the qwen4 MTP draft→verify→accept→catch-up round driver (ADR 0012); `DFlash2Drafter` + `DFlash2SpecDecoder` — the two-model block-diffusion drafter and its round driver (ADR 0013); the shared acceptance math (`spec_accept_row`) and the lattice walk (`dflash2_walk`). |
| `include/tekom/runtime/qsa_selection.h` + `src/runtime/qsa_selection.cpp` | QSA lightning-indexer scores + top-k/tail selection — the keep mask (prefill) and kept-cell indices (decode gather); ONE shared copy of the selection math (executor-free, unit-tested). |

## Build

Part of the unified `tekom` library. The Metal files (`.mm`) require
`HAVE_METAL`; the CUDA scheduler compiles down to a no-op wrapper when
`HAVE_CUDA` is off, so the whole subsystem builds and runs on CPU-only hosts.

## Architecture

### 1. The orchestrator — `TransformerExecutor`

`TransformerExecutor` (driven by a `ModelGraph` — the typed layer stack, built by
`build_model_graph`, see model/README) ties three collaborators together:

- a `WeightDispatcher` (quantization-aware weights),
- a `LayerExecutionScheduler` (compute/transfer overlap),
- a `GpuTensorTracker` (device residency) + a paged KV cache.

Its public surface is the inference API:

- `prefill(batch)` — embeddings → positional embeddings → N layers → final RMSNorm
  → LM-head projection → logits.
- `decode(batch)` — single-token path reusing the KV cache.
- `compute_embeddings(batch)` — the embedding-pipeline half of prefill/decode,
  exposed publicly: token lookup → image-embedding interleave (`batch.image_patches`,
  see vision/README.md) → positional embeddings → embedding post-stage. Tests
  assert the interleave in isolation through this method.
- `complete(prompt, n_predict, params)` — prefill then autoregressive decode loop.
- `prefill_async` / `decode_async` — non-blocking variants returning an `AsyncHandle`
  with completion state and a callback; `wait()` blocks on a handle.

The scheduler is created in the constructor via `create_layer_scheduler(...)` and can
be rebuilt with `set_scheduler_config(...)`.

### 2. Layer execution — `execute_layer`

```
execute_layer(layer_idx, input, output):
  kind = attn spec kind of the layer   # Softmax / Shortconv / Mla / Ssm / LinearLa / Kda
  if CPU (or no scheduler):
      kind==Shortconv ? execute_shortconv() : kind==Mla ? execute_mla()
                      : kind==Ssm ? execute_ssm() : kind==LinearLa ? execute_linear_la()
                      : kind==Kda ? execute_kda() : execute_attention()
      execute_ffn();                                                   # direct dispatch
  else: plan = build_gpu_layer_plan(); scheduler_->execute(plan)
```

`build_gpu_layer_plan` wraps the layer's attention op — `execute_attention`,
or `execute_shortconv` for LFM2 hybrid shortconv blocks, `execute_mla` for
DeepSeek-V2 MLA blocks, `execute_ssm` for Mamba2 blocks (granitehybrid),
`execute_linear_la` for Lightning linear-attention blocks (MiniMax-01), or
`execute_kda` for KDA gated-delta-net blocks (Kimi-Linear) — all routed by the
builder's tensor-presence specs — plus `execute_ffn` in a
**single** `LayerOp.launch` lambda (no finer decomposition), so the scheduler
runs the whole layer as one op.

Inside `execute_attention`/`execute_ffn`, consecutive GPU dispatches with no host
read of an in-scope output in between ("GPU islands": QKV projections, fill +
flash attention, O-projection + residual add, qk-norm (2 batched dispatches —
the per-head loop was ~240 of the ~438 GPU dispatches/token, so the whole Q and
K tensor are normalized as `n_tokens*n_heads` rows each), gate + up, swiglu
loop, down-projection + residual add) are wrapped in
`IBackend::begin_gpu_scope()`/`end_gpu_scope()`. On Metal each scope ends with a
single device sync instead of one per dispatch (~13 syncs → ~7 per decode
layer, a measured ~20% decode speedup); on CPU/CUDA the calls are no-ops and
the paths stay bit-identical. See the gpu-scopes section of
`docs/subsystems/backend/metal/README.md`.

**`execute_attention`** (8-step pipeline):
1. Stage norm over the layer input, computed ONCE and scaled by the learned
   `attn_norm`: `dispatch_rms_norm_with_weights` for RMS archs, host
   LayerNorm `(x-mean)/sqrt(var+eps)·γ + β` for LayerNorm archs (GPT-2; β
   from `attn_norm_b` when present, `norm_eps` from GGUF metadata). Then the
   QKV projection: split archs run one batched `dispatch_gemm` per Q/K/V;
   fused archs (GPT-2) run one GEMM on `blk.<i>.attn_qkv`
   `[n_tokens, q_dim+2*kv_dim]` + the fused bias, then split each row into
   the q/k/v buffers. (M==1 → native GEMV kernel on raw bytes; M>1 → GPU
   fused dequant+transpose for Metal-covered quants, `matmul_nk` for
   FP32-resident weights, else CPU dequant + host transpose.)
2. Reshape Q/K/V to attention layout (`embd_to_attention`): Q
   `[n_tokens, n_heads, head_dim]`, K/V `[n_tokens, n_kv_heads, head_dim]`.
   GQA: the K/V projection width is `n_kv_heads*head_dim`, not `n_embd` —
   passing `n_embd` over-reads the weight and OOB-dequantizes (F10 fix).
3. RoPE on Q and K (see `apply_rope` below).

Steps 4–5 are the body of `run_flash_with_cache` — the per-slot KV store + D6
grouped flash dispatch, shared by `execute_attention` and `execute_mla` (both
pass K/V already in attention layout, so the cache/flash path is identical):

4. Write K/V into the paged KV cache (allocates cache blocks via the block
    table) — per (slot, pos): each token is stored into the block table of ITS
    slot (the batch's `seq_id`; 0 = the historical single-stream path), so
    concurrent sequences never share cached rows (D6-P3).
5. Group the batch's tokens by slot and run the existing single-stream
    dispatch once per group (D6-P3 continuous batching): each group stages
    only its own slot's KV rows (that slot's cached prefix + the group's
    current tokens, in batch order, via
    `raw_key_row`/`raw_value_row` — or `load_key`/`load_value` on the
    dequant-to-FP32 build) and dispatches with the group's positions. The
    causal mask is position-based and the kernel takes its query positions
    from the TRAILING `seq_q` entries of the group's position list — exactly
    the group's current tokens. One group — every single-stream
    prefill/decode — passes the full Q/output buffers to the dispatch with
    no staging (byte-identical to the pre-P3 path); multi-group batches
    gather/scatter Q and output rows around per-group staging.
    Backends that advertise the `flash_attention_quant` capability run
    `dispatch_flash_attention_quant` on the raw rows (CPU: dequant staging +
    the FP32 kernel; Metal: `flash_attention_quant` dequants in-kernel — no
    FP32 K/V build). Backends without the cap (CUDA) keep the old
    dequant-to-FP32 build + `dispatch_flash_attention`. The flash-attention output buffer is **zeroed before
    dispatch** (`execute_attention` / `compute_attention`) because the CPU flash kernel
    accumulates `+=` into scratch that `std::malloc` does not zero-initialize; the Metal
    kernel zeros its own output, so the pre-zero is required for CPU/GPU parity.
    **Layout contract (all backends): Q/Out are token-major
    `[batch, seq_q, n_heads, head_dim]`, K/V are token-major
    `[batch, seq_k, n_kv_heads, head_dim]`** — the CPU reference in
    `cpu_backend.h` is the normative implementation.
6. Reshape attention output back to `[n_tokens, n_embd]`
   (`attention_to_embd`).
7. O projection (`weight_dispatcher_->dispatch_gemm`) + `attn_output.bias`
   when present (GPT-2 — dropping it shifts every layer's residual by a
   constant; caught by the GPT-2-124M real-model reference check).
8. Residual add of the layer input (`dispatch_add`).

**`execute_ffn`** (three variants: MoE by `FFNSpec::kind`, then SwiGLU / SwiGLU-OAI / GELU by `FFNSpec::act`). Dense SwiGLU (Llama/Qwen):
stage norm with learned weights → gate/up projections (GEMV) → SwiGLU
(`dispatch_swiglu`) → down projection (GEMV) → residual add. GELU (GPT-2):
stage norm → up GEMM + `ffn_up.bias` → host tanh-approx GELU → down GEMM +
`ffn_down.bias` → residual add (no gate tensor). Biases are added at their
sites when the weight is present — a no-op for bias-less archs.
**`execute_ffn_moe`** (M5/M6): stage norm → router GEMM (`ffn_gate_inp`) → per-token routing (`route_softmax`: DeepSeek = **sigmoid** on all logits, Granite/gpt-oss = raw logits; both take top-k, ties toward the lower expert index — deterministic) → the k weights normalized to sum 1 (the sigmoid scores, or a softmax over the selected logits) → the shared experts (a fused width-`shared_width` tensor is mathematically **one** plain SwiGLU — stacked-row down = sum of the per-expert downs; written straight into the accumulator, which is zeroed first when no shared experts exist) → routed experts, **expert-major**: each expert sees exactly the tokens routed to it, gathered into compacted rows 0..m_e-1 (the GEMM reads the first m_e rows; the scatter maps row j back to token `sel[j]` — writing the gather at the token index instead zeroed an expert's contribution whenever a token's index exceeded its expert's batch size, caught by `tests/model/test_moe_ffn.cpp`) → per-token weighted scatter-add (each routed expert's contribution scaled by
`ffn.expert_weights_scale` when it is ≠ 1 — Kimi-Linear's `routed_scaling_factor`,
2.446; the shared experts stay unscaled) → residual. Routing/scatter run on the host (one `synchronize` after the router, one per expert for the scatter); the GEMMs and activation dispatches are GPU islands, so Metal runs the expert GEMMs on-device with no per-token round-trips. The gated act is `dispatch_swiglu` (DeepSeek/Granite) or `dispatch_swiglu_oai` (gpt-oss, `FFNSpec::act`), chosen once per layer; MoE biases — `ffn_gate_inp_b` (router) plus per-expert `ffn_gate_exps_b`/`ffn_up_exps_b`/`ffn_down_exps_b` — are added host-side where present (a no-op for bias-less archs).

**`execute_ssm`** (M5, Mamba2 block — granitehybrid; the block's FFN is the
standard `execute_ffn`/MoE path):
1. Stage norm (the SSM block's `attn_norm`, same `apply_stage_norm` path).
2. GPU island: `ssm_in` GEMM → `[M, in_width]` laid out `gate | B_C | dt`
   (`in_width = d_inner + conv_dim + dt_rank`, `conv_dim = d_inner + 2·d_state`),
   then `synchronize()` — the conv/scan below runs on the host.
3. Host **sequential** conv + selective scan: token t depends on t-1 through
   both the conv tail and the scan state, so prefill is a sequential pass (the
   chunked SSD scan is the same recurrence parallelized, not different math).
   Per token: depthwise causal conv (bias + conv + SiLU) over the B_C row
   against a persistent tail of the (conv_k-1) previous pre-activation rows
   (zero padding at position 0; the current row is pushed into the tail only
   AFTER the conv, so the token sees strictly the past — matches
   causal_conv1d / llama.cpp `ssm_conv`) → split `x | B | C` → per-head scan
   (`d = softplus(dt + dt_bias)`, `dA = exp(d·A)` with the raw negative-decay
   `ssm_a`, `state = dA·state + (d·B)·x`, `y = C·state + D·x`). The scan state
    `[n_heads, d_state, d_head]` + conv tail are per KV slot (`[layer][slot]`,
    ADR 0018): the token loop runs per slot group (`batch_rows_by_slot`, loud
    OOB throw before any mutation), slots allocate lazily, and a group whose
    minimum position is 0 resets ONLY that slot — concurrent streams never
    share state.
4. Host gated RMSNorm: `y·SiLU(gate)` → global RMS over d_inner → learned
   `ssm_norm` scale.
5. `ssm_out` GEMM (d_inner → n_embd); when `residual_scale ≠ 1`
   (granitehybrid 0.22): `synchronize()` + host scale, then a GPU-island
   residual add.

**`execute_linear_la`** (Q7, Lightning linear attention — MiniMax-01; the
block's FFN is the standard `execute_ffn`/MoE path):
1. Stage norm (`attn_norm`, same `apply_stage_norm` path) — this `normed`
   tensor is ALSO the norm-residual base (step 5).
2. GPU island: fused `attn_qkv` GEMM → `[M, 3·n_head·d]` (`[Q|K|V]` per head,
   head-major) + `attn_gate` GEMM → `[M, n_head·d]`, then `synchronize()` — the
   recurrence below runs on the host. silu is applied to the whole fused QKV
   before the Q/K/V split (the reference activates first).
3. Host **sequential** per-token, per-head Lightning recurrence (prefill is a
   sequential pass — token t reads token t-1's state, exactly like
   `execute_ssm`; the chunked form is the same recurrence parallelized). Per
   head h, with a persistent state `S_h [d,d]`: read
   `out_h = S_h@(Q_h·decay_h) + V_h·(K_h.Q_h)`, then update
   `S_h = S_h·decay_h + K_h⊗V_h` (after the read). `decay_h =
   exp(-slope_h·slope_scale)` is derived from `n_head` + the layer index (no
   stored tensor): `slope_h = start^(h+1)`, `start = 2^(-2^(-(log2(n_head)-3)))`,
   `slope_scale = 1 - il/(n_layer-1) + 1e-5`.
4. Global RMS over the full `[n_head·d]`, then the learned `attn_norm_2` scale,
   then the sigmoid gate (`g` from step 2).
5. `attn_output` GEMM (`n_head·d` → n_embd) + the norm-residual add:
   `out = proj + residual_scale·normed` — the raw input is NOT in the residual;
   MiniMax-01 carries the scaled stage-normed input (the `residual_is_normed`
   branch shared with `execute_attention`/`execute_ffn_moe`).
The per-head states (`la_states_`) are per KV slot (`[layer][slot]`, ADR 0018):
the recurrence runs per slot group (`batch_rows_by_slot`), slots allocate
lazily, and a group whose minimum position is 0 resets ONLY that slot.
Quantized LinearLa weights throw (an FP32 view is required) — the host
recurrence has no quantized kernel.

**`execute_kda`** (Q7, Kimi Delta Attention — a gated delta-net linear
attention; Kimi-Linear; the block's FFN is the standard `execute_ffn`/MoE path):
1. Stage norm (`attn_norm`, same `apply_stage_norm` path).
2. GPU island: fused `attn_qkv` GEMM → `[M, 3·n_head·d]` (`[Q|K|V]` per head) +
   the decay/output-gate factor chains `ssm_f_a`→`ssm_f_b` (→ `g1_pre`),
   `ssm_g_a`→`ssm_g_b` (→ `g2`) and `ssm_beta` (→ `beta`), then
   `synchronize()` — the conv + recurrence below run on the host. The decay
   rate is finalized per channel on the host:
   `g1[c] = A_w[c/d]·softplus(g1_pre[c] + ssm_dt[c])` (A is already −exp(A_log)
   from the converter; softplus threshold 20). The factor-chain intermediate
   width (`r_f`/`r_g`) is read from the `ssm_f_b`/`ssm_g_b` input dim, so any
   factorization works, with the output width validated to be `d_inner`.
3. Host causal depthwise conv1d over a persistent `(d_conv-1)·d_inner` tail per
   q/k/v (the current row is pushed into the tail only AFTER the conv, so the
   token sees strictly the past), then SiLU.
4. Host **sequential** per-token, per-head delta-rule recurrence (prefill is a
   sequential pass — token t reads token t-1's state, exactly like
   `execute_ssm`). Per head h, with a persistent state `S_h [d,d]`: L2-normalize
   q (folding in the 1/√d query scale) and k over the head dim; decay
   `S_h[:,j] *= exp(g1)`; `stk = S_hᵀ·k`; `delta = (v − stk)·β` (β = sigmoid);
   update `S_h += k⊗delta`; read `o = S_hᵀ·q` from the *updated* state (the
   delta-net reads-after-write).
5. Per-head RMSNorm over `d` (learned `ssm_norm`), then the sigmoid output gate
   `g2`.
6. `attn_output` GEMM (`d_inner` → n_embd) + **standard** residual add of the
   raw input.
The per-head states (`kda_states_`) + conv tails (`kda_conv_tails_`) are per
KV slot (`[layer][slot]`, ADR 0018): the scan runs per slot group
(`batch_rows_by_slot`), slots allocate lazily, and a group whose minimum
position is 0 resets ONLY that slot. Quantized KDA weights throw (an FP32
view is required) — the host recurrence has no quantized kernel.

**`run_inkling_forward` / `execute_inkling_layer`** (Inkling-2 — `inkling2_loop`;
the block's FFN is the `execute_ffn_moe` path with `do_residual=false`, its
`ffn_post_conv` + residual live in the layer):
- The Inkling forward is its own stack (not the generic `execute_layer` loop):
  prelude [0, loop_start) → loop_count × core [loop_start, loop_end) →
  postlude [loop_end, n_phys) → the output stage (depth-mix on
  `output_res_query` → RMS `output_norm` → LM head over the FLAGGED rows only
  — ADR 0011 compaction; the dflash2 captures still take every position's
  hidden state, they read hidden, not logits → logit soft-cap → drop the
  padded vocab). Weights are the PHYSICAL layer's (`blk.<ip>.*`); the KV/conv
   state is keyed by layer VISIT (`visit = ip` for pass 0, else
   `n_phys + (pass-1)·(end-start) + (ip-start)`) AND sequence.
- **Per-seq state (ADR 0018, superseding ADR 0016):** the state is
  `[visit][seq]` — `run_inkling_forward` groups the batch by seq_id
  (`batch_rows_by_slot`, loud OOB throw before any mutation), a sequence whose
  group contains position 0 resets ONLY its own columns across all visits, and
  each row's conv/KV/attention stay within its sequence (`P = nkv[visit][seq]
  + the row's within-sequence index`). Inkling runs concurrently like every
  other arch (the old `max_active=1` clamp is gone). The DFlash2 capture still
  SKIPS multi-slot batches (drafts go stale under concurrency; the verify pass
  is authoritative, tokens exact).
- `blocks` (residual checkpoints) push `cur_in` at `ip % attn_res_block_size ==
  0` (after attention, never before the mix — the reference pushes at the
  block-residual step) — new blocks START a fresh residual stream (no residual
  add); non-boundary layers add the attn-post-conv output back to the input.
  Pass>0: `bank` = blocks[prelude_blocks.size()+1 :] (previous pass's core
  blocks after the first), `bank_out` = pass-0 output, `blocks` =
  prelude_blocks, `cur` = prelude — the message is `mix(bank, bank_out,
  loop_msg_query)` (4 queries: Q/K/V/FFN) consumed by the control step.
- Per layer: depth-mix (`attn_res_query`: SWA 1 query, full 3 — softmax over
  the RMS-normed block stack (last-first) + cur, scale 1/√n_embd) →
  [passes 2+] cross-pass control (`loop_{q,k,v,ffn}_ctrl_{down,gain,forget}`,
  per {q,k,v,ffn}: gate = rms_norm([cur; message]) → down → tanh →
  (1−forget)·cur + gain·message) → per-input RMS norm (SWA: single `attn_norm`
  for Q/K/V; full: `attn_q/k/v_inp_norm`) → the projections (Q/K/V/rel/sink/gate
  from Q input; full also dynamic conv taps `attn_k/v_conv_proj` from K/V input)
  → clip (per-channel scale then L2 to ≤ `qk_clip`/`relative_clip`; full also
  multiplies Q and R by `tau = 1 + alpha·log(max(1,(pos+1)/floor))`) →
  relative-bias table `bt[idx] = Σ_i rel_bias[i][idx]·R[i,h] − sinks[t,h]`
  (`bt[n_extent] = −sink`) → per-token scan: conv K (offset 0, `attn_k_conv`,
  full also dynamic taps), clip-K over head, conv V (offset n_embd_k_gqa),
  rms-V over head, append to per-slot KV; the causal zero-sink attention over
  the same window as the reference (`lo = max(0, P-(window-1))` for SWA,
  else 0; `idx = min(P−Qrow, n_extent)`; denominator = `1 + Σ exp(logit − maxv)`)
  → sigmoid output gate (`attn_gate`) → O proj → attention post-conv (offset
  2·n_embd_k_gqa) → block residual → depth-mix on `ffn_res_query` →
  [passes 2+] control on the FFN input (message[3]) → RMS norm → situ MoE →
  FFN post-conv (offset 2·n_embd_k_gqa + n_embd) → residual.
- The conv state layout (per slot): `n_sconv = 2·n_embd_k_gqa + 2·n_embd`
  channels × (`attn_conv_k − 1`) floats, channel offsets K=0, V=n_embd_k_gqa,
  post-attn=2·n_embd_k_gqa, post-ffn=2·n_embd_k_gqa+n_embd; state[0] = oldest,
  state[ntail−1] = most recent (shift + push after the conv). Base weights:
  `cw[tap + c·n_conv]` (tap 0 = oldest); dynamic taps: `dyn[head·n_conv + lag]`
  (lag 0 = current), state index `ntail − lag`.
- ⚠️ **gotcha (fixed 2026-11-27):** the conv scale must be `const float` — a
  `const int64_t` truncates `1/sqrt(2·n_conv+1)` to **0**, silently zeroing
  every conv output in every layer (K/V convs, attention post-conv, FFN
  post-conv). This was the root cause of the garbage continuation.
- **DFlash2 target export** (`set_dflash2_capture(ids)` → `dflash2_h_rows()`):
  captures the hidden states the DFlash2 drafter's injection pass consumes —
  the PRE-norm `cur` at the enabled logical layer VISIT ids (upstream
  `llama_set_embeddings_layer_inp` semantics: inkling2-loop indexes captures by
  visit order, not cache slot) plus id `n_logical` = the output-NORMED post-loop
  final (`onormed`; upstream registers `t_layer_inp[n_layer]` after
  mix+output_norm — inkling2.cpp:441-445). Rows land `[n_rows, n_ids, n_embd]`
  in ascending-id order; `n_logical = n_phys + (n_passes-1)·(loop_end-
  loop_start)` (upstream's `n_slot`, inkling2-loop.cpp:24 — the first core pass
  is already inside `n_phys`). Single-stream only (multi-slot clears the rows +
  warns); ids validated `[0, n_logical]` with a loud throw. Verified against
  upstream dumps on the real Inkling-2-Mini target (ids {5,23,41,48}, prompt
  "The capital of France is"): per-id Pearson 0.983-0.99998 — the residual is
  cross-engine fp32 drift + MoE expert flips, growing with depth.

**`execute_shortconv`** (LFM2 — the shortconv block REPLACES attention in the
block's layers; the block's FFN is the standard `execute_ffn` path):
1. Stage norm (the block's `attn_norm`) in a GPU island with the
   `shortconv.in_proj` GEMM → `[M, 3·n_embd]` laid out `b | c | x`, then
   `synchronize()` — the elementwise + conv below run on the host.
2. Host: `bx = b·x` elementwise, then a causal width-`l_cache` conv (LFM2.5:
   3) with the GGUF's kernel. The GGUF tensor's dims are `[l_cache, n_embd]`
   but `l_cache` is INNERMOST (channel-major, like every GGUF tensor) — element
   (tap j, channel d) lives at offset `j + d*l_cache`, NOT `j*n_embd+d`. A
   transpose here (reading taps as contiguous rows) scrambles every tap across
   all shortconv layers and breaks the whole forward pass — this was the Q4
   LFM2 bug. taps[0] is oldest, taps[l_cache−1] the current token (the
   causal_conv1d convention), against a persistent state of the (l_cache−1)
   previous `bx` rows (zero at position 0; the current row is pushed AFTER the
   predecessors. The state is per KV slot (`[layer][slot]`, ADR 0018),
   persists ACROSS batches, and a group whose minimum position is 0 resets
   ONLY that slot — HF LFM2 keeps this conv_state in the cache
   (`causal_conv1d_update`), so a 1-token decode still sees its l_cache−1
   predecessors. Then the gate: `c·conv_out`.
3. GPU island: `shortconv.out_proj` GEMM + residual add.

**`execute_mla`** (M6, DeepSeek-V2 latent attention — the block's FFN is the
standard `execute_ffn`/MoE path):
1. Stage norm (same `apply_stage_norm` path as `execute_attention`).
2. GPU island: `attn_q` GEMM → `q` `[M, n_heads*head_dim]` and `attn_kv_a_mqa`
   GEMM → `kv_a` `[M, kv_lora + rope_dim]` (leading latent ‖ trailing shared
   k-rope). The GEMM outputs are already head-major attention layout — no
   reshape.
3. Host RMSNorm of the leading latent block with the learned `attn_kv_a_norm`
   weights (eps `norm_eps`): the latent is a strided leading block of each `kv_a`
   row, so this runs on host-visible unified memory (O(kv_lora) per token vs
   O(n_embd·kv_lora) GEMM neighbors) and writes the contiguous scratch the
   `attn_kv_b` GEMM consumes. The trailing `rope_dim` is copied out as the
   shared k-rope.
4. GPU island: `attn_kv_b` GEMM on the normalized latent → `[M,
   n_heads*(nope + v_dim)]` (per-head k_nope first, then per-head v).
5. RoPE on the rope tails only — the `apply_rope` pair convention
   (consecutive pairs, angle = pos·freqs[d], cos/sin × mscale) but with the
   frequencies built for the rope_dim space (64 in DeepSeek-V2), YaRN-aware via
   the layer spec. The shared k-rope rotates ONCE per token (every head uses it,
   MQA-style); each q head's `rope_dim` tail reuses the same per-token cos/sin.
6. Assemble full-width rows: K[t,h] = k_nope[h] ‖ k_rope[t], V[t,h] = v[h] ‖ 0.
   V is zero-padded to `head_dim` so the KV cache rows and the flash kernel see
   a uniform width; the padding scores zero under the 1/√head_dim (the
   reference's d_qk) scaling and is dropped by step 8.
7. `run_flash_with_cache` (n_kv_heads = n_heads) — the shared KV store + D6
   grouped flash path of `execute_attention`.
8. Slice each head back to its first `v_dim`, then `attn_output` GEMM
   (K = n_heads·v_dim → n_embd) + residual add (GPU island).

Fail-loud: missing MLA weights, quantized (no FP32 view) norm weights, and any
`attn_*.bias` in the attention block all throw. Pinned by `tests/model/test_mla.cpp`
(synthetic 2-head MLA vs an independent in-test reference: M=1 and M>1 to 1e-7,
paged-KV decode-after-prefill bit-identical to full prefill) and the real-model
smoke `tests/model/test_deepseek_mla_smoke.cpp` (CPU↔Metal parity; the Metal
parity holds because the host loops run on unified memory and every other step
is the standard backend dispatch).

Weights are looked up by executor name (`blk.<i>.attn_q`, `blk.<i>.ffn_gate`, …) and
the execution throws if any are missing.

**Real-model parity (GPT-2):** GPT-2-124M (real GGUF, CPU, watched run)
matches a torch reference on the original HF weights to F16 rounding —
prefill top-1 logit −100.252 vs −100.250, p(262) 0.0845 vs 0.0846, and
40-token greedy generation (chunked prefill + KV-cache decode) is
token-identical to the reference (2026-11-12).

### 3. RoPE — `apply_rope` / `dispatch_yarn_rope`

RoPE math is host-precomputed in `build_rope_freqs` (per-pair frequency table +
magnitude scale from the layer's `RopeSpec` — standard/NTK/YaRN), then
`execute_attention` dispatches `dispatch_yarn_rope` to the backend when it
advertises `yarn_rope` (CPU, Metal) — Q and K are rotated in attention layout
(`[n_tokens, n_heads, head_dim]` token-major) with separate Q/K launches for
GQA. Backends without the capability (CUDA) fall back to the host `apply_rope`
(in-place per-head pair rotation using `std::cos`/`std::sin`); the CPU dispatch
is bit-identical to it. The host path validates dimensions (`head_dim` even,
`positions.size() == n_tokens`, tensor sizes) before rotating Q and K. Frequency
uses `rope_freq_base`/`rope_freq_scale` from config. Pairing convention: llama.cpp
"normal RoPE" — consecutive dimension pairs `(2d, 2d+1)` — see the RoPE section
of `docs/subsystems/model/README.md` for the MiniCPM5-1B evidence and the
`rope_numerical` unit test that pins it. Backend dispatch is pinned by
`runtime_test_rope_backend` (CPU bit-exact, Metal ≤1e-4).

### 4. Compute/transfer overlap — `LayerExecutionScheduler`

A backend-agnostic interface plus two implementations:

- `ExecutionPlan` — a DAG of `LayerOp`s. Each `LayerOp` carries an `OpId`, a
  `std::function<void()> launch` closure, dependency edges (`deps_`), a memory
  footprint, and an `is_transfer` flag. The scheduler does **not** own the tensors
  (the `TransformerExecutor` retains residency).
- `CudaLayerScheduler` — RAII `CudaStream`/`CudaEvent` wrappers; assigns ops to
  streams by dependency, double-buffered scratch, per-stream in-flight tracking
  (the `max_in_flight` knob is not yet enforced).
- `MetalLayerScheduler` — synchronous in-order runner: it executes the plan's
  ops in order on the backend's own single command queue. A layer's ops form
  a serial data chain, so there is nothing to overlap at this level; the
  device-sync batching happens inside the Metal backend's gpu scopes (see
  `docs/subsystems/backend/metal/README.md`).
- `create_layer_scheduler()` factory — returns the right subclass or a CPU fallback.

`LayerSchedulerConfig` still carries its historical knobs, but only
`num_streams` (CUDA stream count) and `double_buffer_scratch` (the CUDA
standalone plan's scratch bookkeeping) are read — the overlap knobs are
reserved and not enforced: a layer's ops are a serial chain, so they could
not overlap. The base `build_plan` is a documented default returning an empty
plan (the engine builds its own per-layer plan,
`TransformerExecutor::build_gpu_layer_plan`, and never calls a scheduler's
`build_plan`).

### 5. Quantization-aware weights — `WeightDispatcher`

`WeightDispatcher::load_weights` renames GGUF tensor names to executor names
via the `ModelGraph::name_map` filled by the builder (base rule
`tok_embeddings` → `token_embd`; GPT-2: `position_embd` → `position_embeddings`
and the norm biases `X.bias` → `X_b`), strips `.weight`, and
places each tensor on the device per the **placement rule** (the 4x-FP32-memory
fix — no per-tensor FP32 copy of quantized weights):

- float types (F32/F16/BF16) → FP32 `gpu_tensor` (norms, residuals and the
  embedding row-gather are elementwise kernels that need an FP32 view);
- quantized + raw bytes present → **raw bytes only** (`raw_gpu_tensor`), no FP32
  copy — this is what keeps a 9 GB Q8_0 model at ~9 GB instead of ~45 GB;
- quantized + no raw bytes (test-hook injection) → FP32 fallback;
- `token_embd` (embedding table) → always FP32 (row-gathered on every token;
  a quantized embedding is dequantized once at load — the one deliberate
  exception, ~4 GB for a 248k-vocab model). The FP32 buffer is sized to the
  full product of the tensor's dims (3D MoE expert tensors keep every slice;
  the old 2D-only sizing silently truncated them);
- `per_layer_token_embd` (PLE engram) under a zero-copy parse → **disk-resident**:
  gather-only (read exclusively row-by-row via `dequant_rows`), so the borrowed
  mmap bytes are wrapped WITHOUT upload — a null-allocator `Buffer` (its dtor
  never frees) plus the file owner kept in `borrowed_owners_` (cleared in
  `unload_weights`). Eager parses fall back to the upload copy. Measured on
  qwen4-35B: peak RSS 6.3 GB vs ~20 GB footprint, swap 2.7 GB vs 19 GB,
  upload 16 s vs ~40 s, continuations bit-identical (ADR 0010).

`dispatch_gemm` computes `y = x @ W^T` (W stored `[N, K]`) and selects the kernel:
- M == 1 with a matching GEMV kernel and raw device bytes: native per-quant
  GEMV on the raw bytes (decode hot path — no dequant);
- M > 1, raw device bytes, and the backend supports fused dequant+transpose
  for that quant type (Metal: the 22 types with a raw-A GEMV kernel): one GPU
  pass writes the dequantized weight as `[K, N]` into the shared scratch buffer,
  then `dispatch_matmul` — no CPU dequant, no host transpose;
- M > 1 with an FP32-resident `gpu_tensor`: `dispatch_matmul_nk` when the
  backend advertises `matmul_nk` (Metal, CPU) — B is read as `[N, K]` directly;
  otherwise the host transposes into `transpose_scratch_` first;
- everything else (CPU backend, or a decodable type without a fused kernel):
  the raw bytes are CPU-dequantized into a **single shared scratch buffer**
  (lazily allocated, grown as needed, freed in `unload_weights`), host-
  transposed, then `dispatch_matmul`.
  transposed, then `dispatch_matmul`.

`dispatch_gemm_expert(name, e, x, y, M, K, N)` is the 3D expert-major variant
(M5/M6): the weight is `[K, N, E]` innermost-first, so expert `e` is a
contiguous `[N, K]` block at element offset `e·N·K` (raw bytes: `e·bytes/E` —
block-aligned because K is the innermost dim). Same kernel ladder as
dispatch_gemm, run on the offset pointer: M == 1 native GEMV on the slice, M > 1
the fused GPU dequant+transpose or FP32 view / CPU dequant of the slice.
`execute_ffn_moe` routes each expert's token batch through it; the router and
shared experts use the plain 2D `dispatch_gemm`.

`total_memory_bytes()` sums FP32 views + raw bytes + scratch (acceptance bound:
≤ 2.1× raw for a quantized model; enforced by `test_weight_memory`).

### 6. Tensor residency & KV cache

- `GpuTensorTracker` — maps tensor names to device tensors; `ensure_on_device`
  reports whether a tensor needed a transfer.
- KV cache is paged: `init_kv_cache` reserves a standalone view (tests / direct
  executor use); `attach_kv_cache` instead adopts an externally owned view
  (llama_context uses this, so context and executor share ONE block table).
  `block_table`/`block_offset` map positions to physical blocks; `reset_kv_cache`
  clears+frees an owned view, or merely detaches an attached one.

### 7. MTP speculative decoding — `MtpSpecDecoder` (qwen4, ADR 0012)

A qwen4 model whose GGUF carries the nextn block (`nextn_predict_layers=1`,
`blk.<n>.nextn.*` tensors) gets draft→verify decoding. The builder marks
`graph.qwen4.mtp` and fills `mtp_spec` (the block is always full-attn QSA +
MoE; its `kv_slot` continues the trunk's dense numbering);
`TEKOM_MTP=0` is the kill switch.

- **`TransformerExecutor::execute_mtp(batch, h_in, logits_out, h_out)`** runs
  the MTP block over the trunk's `t_h_nextn` rows (`h_in` [n, hc·n_embd]):
  grouped-RMS `hnorm(h)` + `enorm(tok_embd)` → per-stream `[e | h_s]` through
  the shared `eh_proj` → the block's own HC attention (KV slot n, k-pool slot
  n) + MoE → flat `t_h_nextn` (`h_out`) → `nextn.hc_head_*` head mix → the
  shared LM head. The HC mix/combine/full-attn/collapse math is shared with
  the trunk layer (extracted members — one implementation).
- **Trunk side:** prefill/decode capture `mtp_h_rows()` (the trunk's
  t_h_nextn rows); `prefill()` auto-runs the MTP catch-up (single-slot guard),
  and single-token `decode()` catch-ups itself, so the MTP block's KV/k-pool
  track every committed position.
- **The round** (`MtpSpecDecoder::run_round`, one slot): K recursive draft
  steps → ONE trunk verify decode of [t0, d_0..d_{K-1}] → acceptance (temp ≤ 0:
  sample-and-match; temp > 0: rejection min(1, p/q) + residual max(0, p−q),
  draft sampler = the target chain minus grammar/penalties) → k-pool truncate
  + catch-up on the committed rows → on partial acceptance, restore the
  pre-verify trunk state snapshot (`snapshot_spec_state`/`restore_spec_state`:
  SSM scan states + conv tails + PLE conv windows) and hole the rejected KV
  positions (`llama_kv_cache_view::rollback_from`: frees blocks only they
  referenced). The corrected/bonus token is carried into the next round
  (`carry_in`) — never re-sampled.
- **Drivers:** `llama_context::complete()` and `llama_scheduler::step()` run
  rounds when the graph has the MTP block; the scheduler only when exactly
  one request is pending (the k-pool's single-stream ceiling — multi-active
  qwen4 batched decode threw before this too, ADR 0009).

### 8. DFlash2 two-model speculative decoding — `DFlash2Drafter` + `DFlash2SpecDecoder` (inkling2, ADR 0013)

An inkling2 target plus its block-diffusion drafter GGUF (`--draft-model` on
the server, or `llama_context::enable_dflash2_draft(path)`) gets draft→verify
rounds where the DRAFT is a separate model: ONE block forward
`[t0 @ pos, mask×K @ pos+1..]` + a Markov walk over the packed selector
lattice (`dflash2_walk`) replaces MTP's K recursive steps.

- **`DFlash2Drafter`** owns the drafter's model/graph/executor/private KV view
  (mirroring the target's slot count) and BORROWS the target's `token_embd` /
  `output` (the drafter GGUF ships neither — upstream's `ctx_other`). Its
  constructor validates the pair loudly (inkling target, fusion width, capture
  ids spanning `[0, n_logical]` with the final id, effective-vocab parity).
- **The inject hook** (upstream's `process()`): after EVERY target forward
  (`llama_context::decode` + each prefill chunk), the captured hidden rows
  (`dflash2_h_rows()` — the inkling export in section 2) are injected into the draft
  KV at the batch's own positions — rejected rows included. There is NO
  draft-KV rollback (rejected rows are outside every later window; the next
  block overwrites its own positions before any read) and NO catch-up (the
  hook covers every committed row).
- **The round** (`DFlash2SpecDecoder::run_round`, one slot): t0/carry → ONE
  block forward + walk → ONE trunk verify decode of `[t0, d_0..d_{K-1}]` →
  the shared `spec_accept_row` (same math as MTP; q = the walk's per-position
  top-k; rejection draws from the target sampler's rng; the walk's own rng is
  per-request, seeded `seed ^ 0x85ebca6b`) → on partial acceptance, roll the
  inkling state back and replay: `snapshot_inkling_rollback` captures the conv
  tails + row counts (keyed by logical layer visit — the paged view is a
  placeholder for inkling, so MTP's kpool/SSM machinery does not apply);
  `rollback_inkling_to` restores the conv and truncates the KV, and the driver
  replays the committed rows `[t0, d_0..d_{j-1}]` through the trunk in ONE
  forward — the state plain decode would have produced (a full restore would
  erase the rows the round just committed; the real-model invariance gate
  caught exactly that, ADR 0013). Carry-not-resample, bonus from the last
  row, K == 0 or an empty walk → plain single-token step.
- **Drivers:** `complete()` runs rounds when a drafter is attached; the
  scheduler only when exactly one request is pending (single-stream ceiling,
  the MTP gate shape). Interleaved multi-active steps skip capture → the draft
  KV holes at those positions → windows skip unallocated positions → drafts
  go stale while acceptance keeps the output exact. Slot release clears target
  AND drafter (`llama_context::clear_slot`).

## How a computation flows

```
llama_context (ctor)
      │  builds ModelGraph via build_model_graph, wires factory backend + its allocator
      ▼
load_weights  →  WeightDispatcher (GGUF names → executor names,
                  float→FP32 / quantized→raw bytes on the backend device)
attach_kv_cache → shared paged block table (context owns the view)
      │  llama_context::decode / chunked_prefill
      ▼
TransformerExecutor::prefill|decode
      ▼
execute_layer → execute_attention (QKV + optional QK-norm + RoPE/YaRN + KV cache
               + flash attn + optional attn gate + o_proj + resid)
              → execute_ffn (rmsnorm + gate/up + SwiGLU + down + resid)
      ▼
project_lm_head (dispatch_gemm; prefill projects the FLAGGED rows only — ADR 0011;
               inkling's output stage compacts too, AFTER its dflash2 captures —
               ADR 0017 follow-up) → logits
```

## Gaps / caveats

- **M>1 dequant for uncovered types still runs on the host.** The 22 Metal-GEMV
  quant types dequant + transpose on the GPU in one pass
  (`dispatch_dequant_transpose`, 2026-11-14 — Q4_K LM-head shape, N=151936
  × K=4096: median 10,071 ms → 54.9 ms). The 8 decodable-but-unkernelled types
  (Q1_0..Q6_0 legacy, FP8_E4M3, IQ8_S) and every non-Metal backend still pay a
  CPU dequant (raw device bytes → shared scratch) + host transpose per M>1 GEMM.
  Decode (M==1) never dequantizes.
- **The embedding table stays FP32.** `token_embd` is the one quantized tensor that
  keeps an FP32 copy (row-gathered on every token; no quantized gather kernel) —
  ~4 GB for a 248k-vocab × 4096-dim model.
- **Norm weights are assumed F32.** `attn_norm`/`ffn_norm`/`rms_norm` are consumed
  by elementwise kernels; a quantized norm throws loudly (real GGUFs store them F32).
- **RoPE is a host computation.** `apply_rope` rotates in place on the CPU, serialized
  with the rest of the layer, so it does not overlap with attention.
- **QSA gather is decode-only (2026-12-06).** The decode step stages only the
  cells QSA selected and runs the unmasked flash kernel over the compact set
  (`qsa_build_sel` → `run_flash_with_cache`'s sel params; `TEKOM_QSA_GATHER=0`
  forces the masked-dense path — the A/B knob). Prefill stays masked-dense:
  per-query ragged selection would need a varlen gather kernel, and prefill is
  MoE-GEMM-dominated anyway. The gather path falls back to masked-dense
  whenever its conditions don't hold (multi-slot, window/sinks, non-dense row
  lists).
- **MTP speculative decoding is single-active-request and qwen4-only
  (2026-12-06, ADR 0012).** The scheduler runs draft→verify rounds only when
  exactly one request is pending — the QSA k-pool's cell↔position mapping is
  single-stream (ADR 0009), and multi-slot qwen4 batched decode threw before
  MTP anyway. The per-round trunk-state snapshot copies the SSM scan states
  (~60 MB for qwen4-35B) even on full acceptance. Real-model verification
  EXECUTED 2026-12-12 (upstream `llama-server --spec-type draft-mtp` oracle +
  the smoke pin): MTP-on first diverged from the pin — the partial-acceptance
  rollback erased the committed rows' SSM/PLE folds — and now reproduces the
  pin byte-identical (K=1/2/3, gather A/B) after the committed-prefix replay
  fix (ed36c0d; ADR 0012 addendum). The synthetic greedy-invariance test
  alone cannot catch that class: random-weight SSM contributions are too weak
  to flip any argmax. Remaining perf follow-up: draft acceptance is low
  (MTP-on 24.4s vs MTP-off 10.4s, 16 tokens).
- **DFlash2 two-model speculation is single-active-request, inkling2-only.**
  Real-model verification EXECUTED 2026-12-10 (ADR 0013 phase 4): draft-on ==
  draft-off token-for-token on Inkling-2-Mini (greedy, raw prompt, manual
  round loop == `complete()`); the gate caught two rollback bugs the synthetic
  lanes structurally cannot see (seq_id-vs-visit snapshot indexing, stale
  `inkling_nkv_` truncation). Upstream cross-check: shared " Paris." prefix
  then divergence at token 3 — the documented cross-engine drift class (the
  draft-OFF side diverges identically, so it is engine-wide, not
  speculation-caused). The scheduler runs rounds only when exactly one
  request is pending; interleaved multi-active steps skip capture, so the
  draft KV holes there (windows skip unallocated positions — drafts go stale,
  acceptance keeps the output exact). `p_min`/`n_min` are phase-3 constants
  (0/1); the drafter KV is paged+window, not upstream's ISWA ring. Both models
  are resident (~8 GB for the Inkling-2-Mini pair) — the box must be quiet for
  real-model runs.
- **Flash-attention kernels were pinned only by the contract, not by tests.** No test
  called `dispatch_flash_attention` directly, so a kernel that violates the token-major
  layout (step 5 of `execute_attention`) compiles clean and passes the suite while
  silently scrambling multi-token attention. The Metal `flash_attention_v2` kernel did
  exactly that — head-major `[b, H, seq, dim]` indexing that coincides with the
  contract only at `seq_q==1 && seq_k==1` — fixed 2026-11-01 during MiniCPM5-1B e2e.
  The quantized path now has direct coverage: `tests/runtime/test_quantized_flash_attention.cpp`
  calls `dispatch_flash_attention_quant` (and the Metal FP32 `dispatch_flash_attention`)
  directly, for all 8 cache types through the real paged view, bit-exact against the
  FP32 dispatch, with finite-output guards (an all-NaN kernel would otherwise pass —
  two NaNs compare bit-equal and NaN is skipped by max-error). The CUDA
  `dispatch_flash_attention` also indexes head-major, but its per-head
  slicing assumes contiguous per-head blocks, so it needs a different fix
  (per-head gather/transpose) — unverified on this machine (no CUDA device).
- **The GPU "plan" is a single op.** `build_gpu_layer_plan` wraps the whole layer in
  one `LayerOp`, so the scheduler's multi-stream double buffering does not yet
  decompose or overlap the internal kernel launches — execution is effectively
  synchronous (`execute` = launch + wait).
- **KV cache writes per token.** Each token's K/V is copied host-side, per KV
  head, into this layer's cache slot inside the attention loop; a physical block
  is allocated once per `block_size`-token block and shared across its tokens.
- **KV staging is rebuilt each attention — except the decode fast path (Q2).**
  The full KV set is read back from the paged cache into one compact staging
  buffer per attention call — O(ctx_size) work
  per attention — though the copy is now in cache-type bytes (4–7× smaller than FP32
  for the int types) and cap-advertising backends dequant only in-kernel (CPU still
  dequants the staging into an FP32 buffer before the kernel. EXCEPT: a
  single-group single-token step (decode) over a dense FP32 prefix (the query
  sits at position seq_k-1 of a gapless 0..pos context) routes to
  `dispatch_paged_attention_cache` on `paged_attention_cache`-capable
  backends (Metal): the kernel reads the view's contiguous FP32 pools
  directly, following the block tables — no staging copy, no dequant.
  Measured 2× on Metal decode (MiniCPM5-1B: 6.9 vs 3.5 tok/s). Any other
  shape (prefill, gaps, quantized cache, head_dim > 128, multi-group) keeps
  the staged path byte-identically. Since ADR 0020 the pools may be
  **file-backed** (SSD tier, `TEKOM_KV_STORAGE`): the no-copy wrap then
  binds mmap'd memory — verified on Apple Silicon (`newBufferWithBytesNoCopy`
  accepts a writable MAP_SHARED file mapping; GPU writes land in the mapping,
  so writeback is the kernel's) — meaning a decode read of evicted KV faults
  it back from SSD inline, on this fast path and on the staged path alike.
- **GEMM transposes on the host (residual path).** FP32-resident weights on
  `matmul_nk` backends (Metal, CPU) are read as `[N, K]` directly, and on Metal
  the quantized path's transpose is fused into the dequant kernel — but CUDA and
  the uncovered-type CPU path still host-transpose `W` to `[K, N]` in one
  reusable `transpose_scratch_` buffer (sized to the largest K×N ever seen — for
  a 1B model that is the ~800 MB LM head). A per-call local vector used to make
  malloc retain every freed chunk (multi-GiB arena growth during a 1B prefill);
  the member buffer bounds host retention. The CPU backend's `dispatch_matmul_nk`
  path (CPU advertises `matmul_nk`) likewise reuses a `thread_local` transpose
  buffer instead of a fresh `K×N` vector per call — the per-call malloc was
  8.4 MB × ~20k expert calls per qwen4 prefill (ADR 0011).
- **Executor init failure is fatal for a loaded model (A2).** If `TransformerExecutor`
  init throws while a real model is present (arch metadata or any tensor loaded),
  `llama_context` rethrows instead of continuing — the caller (the server start path)
  reports the cause and exits non-zero rather than serving placeholder logits. Only a
  degenerate context with no model content (n_layer 0 and no tensors) still falls back
  to placeholder logits.

 - **MLA K/V rows are full-width.** `execute_mla` stores K = [k_nope | k_rope]
   and V = [v | 0] at `head_dim` (192 in DeepSeek-V2) so the paged KV cache and
   the shared flash path see uniform rows — the V padding (64 of 192) costs ~33%
   extra KV-cache bytes and staging traffic. A latent-width (128) native MLA
   cache/kernel would cut it; the uniform-width path keeps one flash + one cache
   for both attention kinds.

## Integration

`llama_context` (`src/model/llama_context.cpp`) is the sole wiring point. On init it
selects the compute backend via `BackendFactory::instance().best_backend()` (CUDA >
Metal > CPU, logs the chosen `backend_id`; `TEKOM_BACKEND=cpu|metal|cuda` pins the
selection for reproducible oracle comparisons — unknown/unavailable values throw) and uses **the backend's own allocator**
for the executor (non-owning `shared_ptr` with a no-op deleter — the factory backend
is a process-lifetime singleton, so it outlives the executor and the weights it
allocates). Only when the backend reports no device allocator (e.g. Metal
unavailable) does it fall back to a local `CpuMemoryAllocator`. It then builds a `ModelGraph` from the model via `build_model_graph` (per-layer
attention/FFN/RoPE specs — QK-norm and gated attention by tensor presence, YaRN
params from GGUF `rope_scaling.*`), constructs the executor as
`(graph, ctx_size, block_size, backend)`, and calls `load_weights` +
`attach_kv_cache` (the context's own `llama_kv_cache_view`,
shared — one KV allocation, not two); `encode`/`decode`/`chunked_prefill`
route through the executor, which is device-agnostic through `IBackend`.
During upload, each raw-only (quantized) tensor's host bytes are released the
moment its device copy succeeds (`WeightDispatcher::load_weights` →
`llama_model::release_tensor`), so the growing device copy and the full host
file never co-reside (the 2×-file-size load peak); borrowed (zero-copy)
references are NEVER released. FP32-resident host data (norms, test-hook
models) is kept for the same reason: the model stays re-loadable and
inspectable. The context ctor no longer calls `model->free()` after init —
it used to (A5), but that made a shared model single-use and broke a second
`llama_context` on the same model (it loaded 0 tensors), so the model now
survives context teardown. The Metal
backend compiles with ARC so its per-dispatch throwaway MTLBuffers are
released on scope exit (pre-ARC a prefill leaked several GiB of GPU buffers);
see the flag comment in `CMakeLists.txt`. `meta_` (dims/vocab/rope) and the tokenizer stay on the model, and the
GGUF file was already unmapped by the parser's transient `mmap`; a failed
init rethrows before the release (A2).
