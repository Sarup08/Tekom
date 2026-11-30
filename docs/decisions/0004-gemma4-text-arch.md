# ADR 0004: gemma4 text arch — builder branch, executor, KV cache, raw-UTF-8 BPE

**Status:** Accepted
**Date:** 2026-11-29
**Deciders:** tekom

## Context

The vision track's text-arch track (ADR 0002) left the gemma4 text graph with
`enum`+detect+metadata extraction filled in (step 2) but the builder branch,
executor support and KV-cache sizing not implemented. The E2B GGUF
(`gemma-4-E2B-it-UD-Q4_K_XL`: 35 layers, n_embd=1536, n_head=8, n_head_kv=1,
28 SWA layers + 7 full layers per `attention.sliding_window_pattern`, PLE dim
256, softcap 30, shared_kv_layers=20, sliding_window=512, key_length_swa=256,
rope.dimension_count=512/256, layer_ff=6144 (SWA)/12288 (full)) requires real
machinery that the existing executor did not have:

- SWA/full hybrid attention with a per-layer sliding window
- **Proportional RoPE** on full layers (freqs derived from the shared
  `rope_freqs` tensor: `freqs[d] = theta^d / rope_freqs[d]`)
- **V RMS-norm** (weightless, per (token, head) row)
- **attn/ffn post-norms** (RMS with learned weight, after the O-projection and
  the FFN down-projection, pre-residual)
- **PLE** (per-layer embeddings): a [ple_dim × n_layer, n_vocab] table
  (8960 × 262144 in E2B, ~1.3 GB raw) gathered per token, scaled by
  sqrt(ple_dim), projected through `per_layer_model_proj` (1/sqrt(n_embd)),
  RMS-normed per (token, layer) row, added to the embed stream scaled by
  1/sqrt(2); then each layer applies a per-layer PLE step (gelu(inp_gate @
  cur) ⊙ slice, per_layer_proj, per_layer_post_norm, residual add)
- **Shared-KV layers**: layers 15–34 (20 shared layers) store nothing; the
  owning layers (0–14) store K/V; shared layers reuse the owning layer's
  cache rows — SWA reuse slot 13, full reuse slot 14
- **layer_scalar** (`out_scale`, optional, multiplies the layer output)
- **Final logit softcap** (`cap * tanh(logit / cap)`)

## Decision

Implement gemma4 as a dedicated builder branch (`ModelGraph::gemma4`) plus a
dedicated executor path — not via parameter plumbing through the generic
llama path. Concretely:

1. **Builder** (`model_graph_builder.cpp`): arch-wide spec (embed scale sqrt(n_embd),
   softcap, PLE dim, `n_layer_kv_from_start = n_layer - shared_kv_layers`),
   per-layer spec (SWA vs full from the pattern, per-layer head_dim from
   `key_length_swa`/`rope_dimension_count`, per-layer rope base, `attn.scale = 1.0`,
   V-norm, proportional-rope flag, attn/ffn post-norm specs, per-layer FFN width,
   GeGlu activation, GEGLU combines gelu(gate) ⊙ up).
2. **Executor** (`transformer_executor.cpp`): gemma4 stays on the synchronous
   path (no scheduler); `compute_gemma4_ple()` builds `ple_inputs_` once per
   batch (host-readable rows of the PLE table only — the multi-GB table is never
   FP32-materialized); `execute_gemma4_ple_layer()` applies the per-layer step
   and `out_scale` post-FFN. New shared ops: `dequant_rows()` (per-row dequant of
   raw-only quantized weights, host-readable), V-norm (weightless per-head RMS),
   proportional rope (full layers, host path with `rope_freqs` factors), attn
   post-norm (after the O GEMM), FFN post-norm (after the FFN down GEMM),
   proportional-rope path, final logit softcap in `project_lm_head()`.
3. **KV cache**: only the owning layers allocate (15 for E2B); the cache is
   typed by the **max head_dim** (512) — SWA layers (256) zero-pad Q/K/V to the
   cache width and slice the O-projection input back to the real width (zero
   dims contribute exactly nothing to scores/outputs). This avoids reworking
   the shared `llama_kv_cache_view` pool geometry. `llama_context.cpp` and
   `init_kv_cache()` both use the owning-layer geometry.
4. **KV-cache reuse**: layers ≥ `n_layer_kv_from_start` store nothing and flash
   through the owning layer's rows (`n_layer_kv_from_start - 2` for SWA,
   `- 1` for full), matching `llama-model.cpp`'s `layer_reuse_cb`.
5. **Shared-KV math for the reference**: the synthetic test's in-test reference
   mirrors the real gemma4 semantics (owning layers compute and store K/V; shared
   layers attend to the owning layer's cached rows, using their own Q projection
   and own rope). An earlier in-test "reference" computed each layer's own K/V —
   that was wrong, and the executor's divergence from it was the test's loudest
   signal, not a bug in the executor.
6. **Tokenizer (track 3, tokenizer support)**: gemma4 is an SPM-style raw-UTF-8
   BPE (`tokenizer.ggml.model = gemma4`). tekom's inherited BPE path rejected it
   (`unsupported tokenizer model: 'gemma4'`). A new raw-UTF-8 mode was added to
   `BPEOptions` (pieces/merges run over raw UTF-8 — no GPT-2 byte encoding —
   with the newline-split pre-tokenizer `[^\n]+|[\n]+` and a space→U+2581
   escape-whitespaces normalizer upstream). `ignore_merges = false` (the reference
   always runs the merge loop for gemma4); the newline-only-whole-word fast path
   (llama.cpp PR/21343) is implemented for raw_utf8; decode re-escapes U+2581 to
   plain spaces. A placeholder `tokenizer.ggml.scores` array (all -1000.0) is
   ignored — the BPE merge loop uses merge ranks only.

## Consequences

- **Real-model verified (E2B, 2026-11-29)**: builder sanity (35 layers, 28 SWA /
  7 full, PLE=256, kv_from_start=15), CPU prefill finite + non-uniform
  (stddev 2.40), CPU↔Metal prefill max abs diff 0.00031, 16/16 greedy tokens
  identical across backends, all 16 tokens pinned in the smoke test.
  The synthetic test (`test_gemma4.cpp`) pins the math end-to-end against an
  independent in-test reference at 1e-7.
- KV cache is `owning_layers × ctx × n_head_kv × max_head_dim` — 15/35 of the
  naive size (~126 MB for E2B at ctx=2048); SWA layers' compute width
  (256) is below the cache width, trading ~2x wasted rows for unified 128/256/512
  kernel compatibility.
- PLE gather cost is `O(n_tokens × ple_width)` dequantled rows per batch —
  fine for interactive prefill/decode; a batched dequant kernel is the
  documented follow-up.
- CUDA remains unsupported for the PLE path (raw bytes are device-resident;
  `dequant_rows` is host-only) — throws loudly.
- The smoke pin is **self-captured** on this machine (CPU, release-1,
  2026-11-29), not independently verified against llama.cpp — same honesty
  posture as the other real-model smokes.
- Qwen3_5 text-arch is intentionally NOT covered by this ADR (it is a separate,
  untouched branch; no local Qwen3.5 model).

## Alternatives

- **Per-layer head_dim cache** (rework `llama_kv_cache_view` to typed-by-layer
  pools): exact but invasive (pool layout, paged kernels' uniform layout math).
  Zero-padding is exact (zero dims contribute 0 to scores/softmax/outputs) and
  keeps the paged/staged flash paths byte-identical to other archs.
- **FP32-resident PLE table** (full [8960, 262144] in memory): ~8.8 GB FP32 —
  exceeds the memory budget. Row-gather + dequant_rows keeps only the batch's
  tokens resident.
- **Host-side PLE projection on the FP32-resident per_layer_model_proj weight**
  (no GPU dequant path): correct but wasteful on GPU; the `dispatch_gemm` path
  already handles it (FP32-resident weights).
- **Full llama.cpp-style gemma4 port** (deferred): MoE shared-expert +
  router-on-attn_out is out of scope (E2B has none); the dedicated builder/
  executor branch already isolates the gemma4 pipeline for that later.
