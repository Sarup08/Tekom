# ADR 0008: Qwen4 (qwen4exp) architecture support

**Status:** Accepted
**Date:** 2026-12-04
**Deciders:** tekom

## Context

Qwen4-35B-A3B (unsloth UD-IQ1_S, 2-shard GGUF, ~20 GiB) introduces several
novel subsystems not present in any existing tekom arch:

1. **HyperConnections (HC):** the residual is hc_count=4 parallel streams of
   n_embd (wide: 8192), replacing the standard [n_tokens, n_embd] residual.
   Each sublayer mixes the streams (grouped RMSNorm + low-rank gate + mean)
   and scatters back (2*sigmoid(inject) broadcast add). The final hc_mix IS
   the output norm (no separate output_norm).
2. **Gated delta-net SSM with sigmoid gate:** similar to Qwen3.5's GDN but
   the output gate is sigmoid (not silu). Fused tensor names differ
   (attn_qkv_gate, ssm_beta_alpha).
3. **QSA sparse attention (indexer):** full-attention layers score blocks of
   compress_ratio=4 cells via a pooled key; top_k=2048 selects blocks. The
   indexer mirrors the attn KV cache (k-pool). Deferred at the time (new
   cache structure); implemented 2026-12-05 — see ADR 0009.
4. **PLE n-gram engram embeddings:** layer 1 gathers rows from a 20.5B-element
   per_layer_token_embd table via a host-side int64 XOR hash of the n-gram
   context, then key/value project + grouped-norm + signed-sqrt sigmoid gate +
   dilated depthwise conv.
5. **MoE with sigmoid-gated shared expert:** 256 experts top-8 (softmax
   gating) + a shared expert gated by sigmoid(ffn_gate_inp_shexp @ input).
6. **Fused tensor layouts:** hc_down_inject [hc_dim, 260] (down+inject fused),
   ssm_beta_alpha [n_embd, 64] (beta+alpha fused), attn_qkv_gate [n_embd,
   12288] (qkv+z fused), attn_q [n_embd, 8192] (Q+gate fused per head).
   The reference checkout's tensor names DON'T match this GGUF.

## Decision

1. **Arch detection:** `llama_arch::QWEN4`, `detect_architecture("qwen4exp")`.
2. **Metadata:** all `qwen4exp.*` GGUF keys parsed into `llama_model_meta`
   (HC, indexer, compress_ratios, recurrent_layers, PLE, MoE shared). An
   int64 array helper handles `ple.layer_multipliers` (exceed int32).
3. **Builder:** `Qwen4Spec` (arch-wide HC/indexer/PLE/MRoPE knobs) +
   `AttentionSpec::Kind::Qwen4Recr` + `is_qwen4` routing by
   `recurrent_layers` metadata (interval fallback). Full-attn layers get
   fused_q_gate + MRoPE + dense KV slots. MoE: route_softmax=true.
4. **Executor:** `execute_qwen4_layer` owns the full layer (HC residual →
   hc_mix → attn/SSM → hc_combine → hc_mix → MoE → hc_combine). The HC state
   [hc, n_tokens, n_embd] persists across layers (qwen4_hc_). The fused
   down+inject is GEMM'd as one and the output split. SSM adapts
   execute_qwen35_recr with a sigmoid output gate. Full-attn: fused Q+gate
   split, QK norm, MRoPE, flash attention, output gate, O projection.
   MoE reuses execute_ffn_moe + a qwen4-gated shared expert.
5. **Driver:** prefill/decode apply the final hc_mix (output norm) using
   output_hc_{norm,down,up}, then skip the standard final RMSNorm.
6. **KV cache:** sparse routing (only full-attn layers with kv_slot >= 0),
   shared with qwen35's init path.
7. **PLE:** engram row gather (FP32 path for synthetic; raw-bytes path for
   real model) + key/value projection + grouped norm + signed-sqrt gate.
   Dilated conv + real n-gram hash: implemented post-ADR (e3cff50).
8. **Tokenizer:** `pre=qwen4` maps to the qwen35 pre-tokenizer regex (the
   reference has no separate QWEN4 pre-type; qwen4 uses the same
   `\p{L}\p{M}` pattern).
9. **QSA indexer:** IMPLEMENTED 2026-12-05 — executor-owned `KpoolCache`
   (ADR 0009) + `qsa_selection` (lightning scores + top-k/tail keep mask) +
   the additive-mask `dispatch_flash_attention` (separate Metal masked
   kernel). Supersedes the original deferral.
   GATHER PATH (2026-12-06): the decode step now stages ONLY the selected
   cells (`qsa_build_sel` emits the kept-cell indices from the same shared
   selection math as the mask) and runs the unmasked flash kernel over the
   compact set — pruning skips the dropped cells' dequant + attention work
   instead of being correctness-neutral. Decode-only by scope: prefill stays
   masked-dense (per-query ragged selection = recorded ceiling). The path
   falls back to masked-dense whenever its conditions don't hold (multi-slot,
   window/sinks, non-dense row lists) and `TEKOM_QSA_GATHER=0` forces the
   fallback (the A/B knob). Verified: gathered decode == masked-dense
   bit-identical on the synthetic pruned case + sel pinned against an
   independent brute-force reference.
10. **MTP (nextn_predict_layers=1):** DEFERRED (auxiliary). Scope recorded
    2026-12-06 (user decision: defer + scope doc, no code) — this is a
    track, not an increment:
    - **What upstream runs** (qwen4exp.cpp `graph_mtp`, L545-637): the MTP
      block (blk.40) is a FULL extra layer over the trunk's final wide
      residual res_hc [n_embd·hc, T]: `hnorm(res_hc)` + `enorm(tok_embd of
      the draft token)` → concat → `eh_proj` [2·n_embd → n_embd·hc] → new
      res_hc → its OWN HC attention (full-attn + QSA kpool inputs) and MoE
      FFN (blk.40's hc_attn_*/hc_ffn_*/expert weights) → HC combine → flat
      res_hc = `t_h_nextn` (the next draft step's h) → `hc_head_mix`
      (nextn.hc_head_*) → the shared output head → `t_logits` (draft logits).
    - **What tekom has today:** the metadata detects `nextn_predict_layers`
      and excludes the MTP block from `n_layer`; the dispatcher LOADS
      blk.40's weights (raw-only, never read — verified in the q4long run
      logs); no speculative-decode machinery exists (no draft loop, no
      verify/accept, no KV rollback).
    - **What implementing it needs:** (a) the MTP forward — every building
      block exists in the executor (HC mix/combine, full-attn + QSA gather,
      MoE, the output head), driven from the trunk's final res_hc; (b) a
      draft loop (recursive `t_h_nextn` steps); (c) speculative verification
      — run the trunk on context+drafts, accept the longest matching prefix,
      roll back rejected tokens' KV (block table/positions); (d) sampler
      integration (acceptance under temperature); (e) the scheduler's decode
      step becomes draft→verify.
    - **Why deferred:** at `nextn_predict_layers=1` the draft length is 1
      and the win rides entirely on the acceptance rate (unknown for this
      model); the verify pass + rollback is new scheduler/context machinery —
      days, with the highest regression risk of anything on this list. The
      oracle toolchain (neighboring llama.cpp checkout) can pin an MTP draft
      when the track starts.

## Consequences

- The qwen4 forward pass runs end-to-end (synthetic test: finite non-zero
  logits). The HC residual is a NEW structure (not the standard residual) —
  the executor manages its own persistent state.
- The reference checkout's tensor names differ from the actual GGUF (fused
  layouts). The executor uses the REAL GGUF names (dumped via gguf-py).
- The PLE engram (11 GiB) is disk-resident by design (borrowed mmap, no
  upload — ADR 0010: RSS ~6.3 GiB vs ~20 GiB, bit-identical); the synthetic
  test uses a small table.
- QSA sparse attention: implemented 2026-12-05 (ADR 0009) — full-attn layers
  with `compress_ratios[i] > 0` run the indexer + masked attention; ratio-0
  layers keep the dense causal path. Host-side selection ceiling noted in
  `qsa_selection.cpp`; the real-model smoke is verified (2026-12-05, upstream
  oracle: decode token-identical; re-passed 2026-12-12, pin byte-identical).

## Alternatives

- **Reuse Qwen35Recr kind for qwen4 SSM:** rejected — the sigmoid gate +
  fused tensor names are distinct enough to warrant a separate kind.
- **Per-layer HC state in the LayerSpec:** rejected — the HC state is
  persistent across layers (executor-global), like the SSM states.
- **Slice the fused down+inject weight at load time:** rejected — the
  output-split approach (GEMM the full [hc_dim, 260], split the result) is
  simpler and avoids a new weight-loading path.