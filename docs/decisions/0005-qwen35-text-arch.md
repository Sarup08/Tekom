# ADR 0005: qwen3_5 text arch — MRoPE, gated-delta-net recurrent layers, fused Q+gate full attention

**Status:** Accepted
**Date:** 2026-11-30
**Deciders:** tekom

## Context

Track 3 (vision track) started with gemma4 (ADR 0004) and left qwen3_5 as the
second half of the text-arch track. The qwen3_5 GGUF (Qwen3.5-4B-UD-Q4_K_XL: 33
layers, n_embd=2560, n_head=16, n_head_kv=4, head_dim=256, n_ff=9216, vocab
248320, context 262144) carries a hybrid architecture that tekom's generic path
does not model:

- **IMROPE** (`rope.dimension_sections = [11, 11, 10, 0]`,
  `rope.dimension_count = 64` — the reference's 4-section IMROPE). For text
  positions (t/h/w all at the same position, e absent) it collapses to
  standard NeoX rotation over the first 64 dims (pairs j / j+32, angle
  pos·base^(-2j/64)); the remaining head_dim dims are untouched.
- **Full-attention layers** (every 4th trunk layer — i∈{3,7,11,15,19,23,27,31})
  with a **single fused `attn_q` weight** [n_embd, 2·head_dim·n_head] holding
  per-head [Q(head_dim)|gate(head_dim)] blocks — the gate is applied to the
  attention output (sigmoid) before the O projection. Plus split attn_k/attn_v,
  per-head QK RMS norms, dense SwiGLU FFN and `post_attention_norm` as the FFN
  stage norm.
- **Recurrent layers** (the other 24 trunk layers): fused `attn_qkv`
  [n_embd, 8192] ([Q(2048)|K(2048)|V(4096)]), `attn_gate` (z projection)
  [n_embd, 4096], `ssm_conv1d` [4, 8192] (causal depthwise conv over the fused
  buffer + siLU), `ssm_beta`/`ssm_alpha` [n_embd, 32], `ssm_dt.bias` [32],
  `ssm_a` [32] (pre-exp'd), `ssm_norm` [128], `ssm_out` [4096, 2560]. A
  **gated delta-net** recurrence: per-v-head [128×128] state, gate =
  softplus(alpha + dt_bias)·ssm_a, beta = sigmoid(ssm_beta), s *= exp(gate);
  sk = sᵀk; d = (v−sk)·beta; s += k·dᵀ; o = sᵀq/sqrt(128); z-gated output
  (rms(o, ssm_norm)·silu(z)). L2-norm (weightless) on q/k head rows.
- A trunk/MTP split (block_count=33 = 32 trunk + 1 nextn block): only the
  trunk layers run; the MTP (nextn) block is detected but excluded (out of scope).

## Decision

1. **Dedicated attention kind** (`AttentionSpec::Kind::Qwen35Recr` +
   `execute_qwen35_recr`) for the recurrent layers — NOT tekom's KDA. The
   reference (llama.cpp `models/qwen35.cpp`) is structurally different (fused
   conv, per-v-head recurrence, z-gated output) and `qwen35_states_[l]` /
   `qwen35_conv_tails_[l]` carry host-side [v_heads, d, d] state and (conv_k−1)
   × conv_channels conv tail, reset on a batch with min position 0 (same
   pattern as KDA/SSM). Host sequential scan (like KDA/granitehybrid) — no
   chunked kernel (numerically equivalent, out of scope).
2. **Softmax attention path reused** for full layers via a new
   `fused_q_gate` flag (one fused attn_q weight; per-head [Q|gate] split; gate
   applied at the sigmoid-multiply step, NOT the separate `attn_gate` path). QK
   norms (RMS, per-head) and the NeoX rope are new but small deltas on the
   existing path.
3. **NeoX rope** via `rope.n_rot` (+`neox_pairs`) — rotate only the first
   n_rot dims with pairing (j, j+n_rot/2), angle pos·base^(−2j/n_rot), scale 1.0.
   `apply_rope` takes the host path for `n_rot > 0`.
4. **KV cache**: only full-attention layers allocate (dense 0..N−1 kv_slot);
   recurrent layers carry none and never touch it. `llama_context.cpp` +
   `init_kv_cache()` both size the cache from the full-layer specs.
5. **post_attention_norm → ffn_norm**: the FFN stage norm is the qwen35
   `post_attention_norm` weight (name_map rename, like gpt-oss's
   post_attention_norm → ffn_norm) — the FFN's residual base is the attn
   output (the reference carries RMS(attn-residual) into the FFN stage).
6. **MTP/nextn excluded**: `n_layer` is trimmed to trunk-only (block_count −
   nextn_predict_layers); the nextn block is detected but never run. The pinned
   smoke prefix was captured from the 32-layer trunk.

## Consequences

- Deterministic end-to-end: synthetic test (2-layer fixture) passes with max
  abs err 8.9e-08 across repeated runs; real Qwen3.5-4B smoke (CPU, self-captured
  16-token prefix) passes; the smoke-test prefix was re-captured AFTER a real
  bug fix (see below).
- **Critical fix found during verification**: the conv-tail shift/append in
  both `execute_qwen35_recr` and the in-test reference was out of bounds —
  the shift loop ran `[0, conv_k-1)` (reading the nonexistent 4th row) and the
  append wrote at `(conv_k-1) * conv_ch` (past the 3-row tail). This both
  corrupted adjacent heap (crash on a second load) and poisoned every token
  after the first in every recurrent layer. Fixed to the KDA-style pattern
  (shift `[0, conv_k-2)`, append at row `conv_k-2`). The synthetic reference
  had the same bug; both fixed and re-pinned.
- The greedy prefix was captured from the buggy code and is therefore stale;
  it was re-captured (2026-11-30, 271 248068 271 248069 271 760 3296 16561
  364 264 4434 15673 314 264 3565 13772) and pinned in
  `test_qwen35_smoke.cpp`.
- Metal (CPU<->Metal parity) is in the smoke test; prefix is self-captured on
  this machine (CPU, release-1) — same honesty posture as gemma4's pin.
- CUDA unsupported for the recurrent path (host sequential scan) — same as KDA.

## Alternatives

- **Dedicated recurrent kernel** (chunked delta-net): not needed for CPU
  verification; the host scan matches the current KDA/granite hybrid posture.
- **tekom's KDA** for qwen35 recurrent layers: wrong shapes everywhere (fused
  conv, per-v-head gates, z-gated output) — a separate kind is cleaner.
- **MTP layers**: out of scope; the prefix is trunk-only.
