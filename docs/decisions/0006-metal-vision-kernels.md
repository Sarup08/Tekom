# ADR 0006: Metal vision kernels — opt-in backend dispatch for all three encoders

**Status:** Accepted
**Date:** 2026-12-01
**Deciders:** tekom

## Context

The vision modality (ADR 0002) landed with CPU-only FP32 loops for all three
encoder families (gemma4v, qwen3vl, minicpmv) — no Metal path. The heavy loops
(patch-embed conv, Q/K/V + O projections, unmasked attention, FFN, projector)
run on CPU and dominated encode time: a gemma4v encode is ~26 s on this CPU.
ADR 0002 decision 2 chose Metal support for all three encoders, keeping the pure-CPU
path byte identical and making Metal opt-in / capability-gated.

## Decision

1. **One `Ops` dispatcher in `src/vision/vision.cpp`** routes every heavy op either
   to a MetalBackend kernel or to the exact CPU loop as today (byte-identical).
   Ops: `matmul` ([K,N] weights), `matmul_nk` ([N,K] weights — the patch-embed
   layout), `matmul_clamped` ([K,N], Gemma-4 clipping), `rms_norm_rows` (weighted),
   and `attention` (dispatched as one flash-attention call per layer). Host ops stay
   host: im2col build, rope/m-rope, per-head RMS, LayerNorm, elementwise
   GELU/GeGLU, pixel-shuffle, avg-pool, sinusoidal pos-embed.

2. **One new MSL kernel: `matmul_clamped_kernel`** (same one-output-element-per-thread
   scheme as `matmul_kernel`, with per-element input clamps and a final output
   clamp) + `dispatch_matmul_clamped`. Gemma-4's ClippableLinear semantics must run
   on GPU (every gemma4v weight is clamped).

3. **Attention = the existing `flash_attention_v2` kernel** (batch=1, non-causal,
   no positions/window/sinks) — the ViT and the minicpmv resampler both fit its
   [M, n_heads, K_dim] token-major layout. Weighted RMS norms use the existing
   `rms_norm_with_weights` kernel; the unweighted pre-projection RMS (16×768 rows)
   stays on CPU.

4. **Opt-in API:** `VisionEncoder(model, /*use_metal=*/true)`. When Metal is
   unavailable (or not compiled), the encoder falls back to the pure-CPU path with
   a stderr warning. `encode()` is non-const (running on the GPU is an effect);
   `VisionEncoder` has an out-of-line destructor (`unique_ptr<MetalBackend>` with an
   incomplete type in the header).

5. **CPU byte-identity is preserved** by construction: the CPU path keeps the
   exact pre-Metal loops. The only fork is the patch-embed conv (im2col+GEMM on the
   Metal path), which is inherently a different accumulation order — the CPU path
   keeps its original per-output-channel loop verbatim.

6. **Parity is tolerance-based, not bit-exact**, and pinned in tests
   (`gemma4v_metal_parity` — always on; `qwen3vl_metal_parity` — opt-in, memory-heavy,
   excluded from this machine's ctest gate). Observed on the gemma4v fixture:
   rms_diff ~9e-4, max_abs ~6e-3 (tolerance 1e-2), at ~20x faster than the CPU
   path. `gemma4v_mmproj_smoke` remains the CPU verification bar; both smoke and
   parity tests share the same fixture, so the CPU path is re-pinned on every run.

## Consequences

**Positive**
- Real Metal speedup for vision encoders (~20x on the gemma4v fixture: 26 s CPU →
  1.3 s Metal, one 128×128 image).
- One source of truth per heavy op (dispatch), no duplicated graphs.
- One new kernel (clamped matmul), no new dependency.

**Negative / accepted risks**
- ~1e-3-level fp32 drift between paths is pinned as a tolerance, not a bitwise
  match — a silent-regression alarm is weaker than the bitwise executor parity checks.
- The naive one-thread-per-output matmul kernel is O(M*N) threads; for qwen3vl's
  2304×1024 FFN it is fine on the GPU but not tuned. Not worth a dedicated tiled
  kernel here.
- MiniCPM-V: no local fixture — the Metal path is shared-primitive-backed but not
  fixture-verified (the CPU path is). qwen3vl: no fixture verification in this
  environment (memory-heavy; the watcher kills the run); parity test is wired and
  runs where memory allows.
- qwen3vl parity and minicpmv Metal path are therefore best-effort in this environment.

## Alternatives considered
- **Full dedicated conv kernel (im2col on GPU)** — rejected: reuses the proven
  matmul kernel; im2col on host is small (~7 MB for qwen3vl).
- **GPU scope (begin/end) around the whole encode** — rejected: host reads
  dispatch outputs between ops (residual adds, elementwise GELU), which the scope
  contract forbids; each dispatch commits+waits synchronously instead.
- **Bit-exact parity** — rejected: different accumulation orders make this unattainable;
  same bar as the executor's own Metal tests (tolerance).
- **LayerNorm on GPU** — rejected: no kernel exists and the ops are cheap; keep on host.
