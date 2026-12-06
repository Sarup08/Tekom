# ADR 0011: Flagged-row prefill logits + prefill/decode throughput fixes

**Status:** Accepted
**Date:** 2026-12-06
**Deciders:** tekom + user ("consider as a failure and we should work towards
fixing the performance" — after the QSA-at-scale run was killed at 6.5 h)

## Context

The first QSA-at-scale verification run (4,576-token prefill on qwen4-35B
UD-IQ1_S, 2026-12-05) never completed: >6.5 h in `prefill`, ~80% of samples
in the matmul kernel chain. Microbenchmarks of the same hot paths on the same
machine (`.tmp/bench_matmul.cpp`, `.tmp/bench_dequant.cpp`) predicted ~20 min:
the CPU matmul (per-call transpose + naive ikj) runs at **31–37 GFLOP/s** —
the compiler vectorizes the ikj loop fine — and `dequant_into` at **220–500
M elem/s** (the full ~3.4e10-element prefill dequant ≈ 2.5 min). A T=64 probe
(`.tmp/q4prof.cpp`, cold vs warm prefill: 173.5 s / 175.7 s, sampled) put
~80% of samples in the MoE FFN dequant/GEMV region — the per-call cost was
honest; the long run's tail was not.

Three compounding defects explain the gap:

1. **The LM head projected every position.** `project_lm_head` ignored the
   batch's per-token `logits` flag and computed `[T, n_vocab]` — at T=4576 a
   **4.5 GB** logits buffer, plus an ikj GEMM that re-streams the entire B
   matrix once per A row (the ~130 MB output weight table × 4,576 rows of
   streaming). The allocation and weight re-streaming drove the box into
   compression/swap collapse (8 GiB+ swap, an RSS spike to 5.1 GiB observed
   near the end), degrading every other compute term 10–30×. Generation only
   ever needs the last flagged row; upstream llama.cpp computes logits for
   flagged positions only.
2. **The scheduler indexed prefill logits by absolute position**
   (`(pos-1) * n_vocab`) while its own comment claimed flagged-row semantics —
   an out-of-bounds read for multi-chunk prompts (the tensor holds only
   `chunk_len` rows).
3. **Per-call transpose allocation.** `CpuBackend::dispatch_matmul_nk`
   malloc'd a fresh `K*N*4` vector per GEMM — 8.4 MB × ~20k expert calls per
   prefill, 100 MB per projection: pure allocation/first-touch/free churn.
   (The dispatcher's `transpose_scratch_` member had already applied this
   lesson to the `!matmul_nk` fallback; the CPU backend's nk path had not.)

Measured separately: `dequant_into` was single-threaded per-element — a
~145 s floor per prefill call regardless of T.

## Decision

1. **Prefill projects the FLAGGED rows only** — enforcing the `batch.logits`
   contract (upstream semantics). Flagged rows are gathered into a compact
   `[n_flagged, n_embd]` buffer; the head GEMM sees `M = n_flagged`. Zero
   flagged rows → an empty `[0, n_vocab]` tensor, head skipped. Batches whose
   flag vector does not match `n_tokens` (legacy construction) keep the old
   all-rows behavior. `decode()` is unchanged (all rows; the scheduler reads
   row j per request).
2. **The scheduler reads row 0** of the prefill logits — the only flagged row
   per chunk — instead of indexing by absolute position.
3. **`dispatch_matmul_nk` reuses a `thread_local` transpose buffer** (resize,
   not fresh allocation; `thread_local` keeps the async executor's worker
   threads safe).
4. **`dequant_into` splits rows across ≤8 threads** for slices ≥ 256K
   elements — rows are independent and no reduction crosses rows, so the
   result is bit-identical.
5. **Fused CPU GEMV kernels for BF16 and IQ4_NL** (the two GEMV-gate gaps).
   BF16 joins `has_gemv_kernel_for` (it was the only hot-decode type outside
   the gate); IQ4_NL was already gated but ran `dispatch_gemv`'s generic
   per-element branch. New `gemv_bf16` (inline `<<16` conversion) and
   `gemv_iq4_nl_hoisted` (f16 scale decoded once per 18-byte block instead of
   32×) mirror `dequant_element`'s math exactly. Metal needs no change: its
   dedicated `gemv_iq4nl` kernel was already reachable, and BF16 takes its
   safe default fallback.

The first four preserve the values of every row that exists: GEMM rows are
independent (same per-row products, same ascending-k accumulation order), the
dequant split does not touch per-element math, and scratch reuse does not
touch contents.

## Consequences

- At T=4576 the head drops from a `[4576 × 248320]` GEMM + 4.5 GB buffer to a
  single-row GEMV + ~1 MB — and the memory-pressure collapse that degraded
  the rest of the run disappears with it.
- The dequant floor drops from ~145 s to ~20–35 s per prefill (8 threads).
- T=64 probe prefill (real model, `.tmp/q4prof`): **173.5 s → 87.9 s (cold) /
  85.9 s (warm)** — the parallel dequant is the bulk of the win; the residual
  is expert-GEMM/projection compute + per-call thread-spawn overhead.
- Kernel measurements (`.tmp/bench_gemv_kernels`, head-like N=512×K=2048):
  IQ4_NL hoisted **3.2× faster** than the generic per-element branch — head
  decode extrapolates **~1.39 s → ~0.44 s per token**; BF16 dedicated
  **4.1× faster**. Bit-exactness: with `-ffp-contract=off` both kernels are
  BIT-EXACT vs the generic path on random data (incl. a block-tail K); at
  default `-O2` the BF16 kernel's FMA contraction introduces fp-reorder-class
  drift (max rel ~3e-4) — the same class the existing hoisted kernels
  (Q4_K/Q5_K, oracle-verified in production decode) already carry.
- Suite: **95/95** (`ctest -E smoke`, kernels included).
- Five test sites updated where they read unflagged rows (the old all-rows
  behavior): core `cpu_gpu_comparison`, runtime `test_transformer_executor`
  (×2), `test_memory_planner`, `test_qwen35` (reference compares all
  position rows → flag all); `test_kv_quant` / `test_kvcache` flag patterns
  adjusted to preserve their intent. Smoke tests were unaffected (they already
  read the last row via shape).
- The server path inherits the fix automatically: chunked prefill flags one
  token per chunk, and the scheduler's row-0 read removes the latent
  multi-chunk OOB.

Ceilings (recorded, not addressed here):

- Projection/attention/expert GEMMs remain single-threaded. Row-parallel
  matmul is the next lever (L3-resident expert GEMMs scale; bandwidth-bound
  large-B projections will not improve much).
- Decode GEMV dequants per element inside the remaining generic CPU kernels
  (the IQ1_S/IQ2_XXS/Q*_K families have hoisted or Metal-side kernels, but
  CPU IQ types still run the per-element default branch); table-driven
  dequant there is the next decode lever. The hoisted IQ4_NL head path still
  costs ~0.44 s/token on this box.
- No page-cache prefetch policy for zero-copy weights (ADR 0010 ceiling).

## Alternatives considered

- **Padded logits (zero-fill unflagged rows)** — preserves the `[T, n_vocab]`
  shape but keeps the 4.5 GB allocation and breaks the same tests; strictly
  worse.
- **Blocked GEMM kernel for the head** — would fix the B re-streaming but
  keeps the wasted compute and allocation; the contract fix makes it moot for
  generation. (Still valuable for large-M projections — a later increment.)
- **Caching dequantized experts across calls** — all 256 experts × 40 layers
  in FP32 is ~100+ GB; rejected.
- **Row-parallel matmul in the same increment** — deferred until re-measurement
  shows which terms dominate after these fixes.