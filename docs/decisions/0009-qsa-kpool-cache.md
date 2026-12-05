# ADR 0009: QSA k-pool cache — executor-owned pooled-key storage (design B)

**Status:** Accepted
**Date:** 2026-12-05
**Deciders:** tekom + user (design B approved over the plan's design-A preference)

## Context

Qwen4's QSA sparse attention needs a persistent per-layer indexer cache that
survives decode steps (QSA plan step 3; ADR 0008 deferred it). The upstream
reference (llama.cpp `llama_memory_hybrid_idx`) stores indexer keys in a
per-cell cache-row layout `[raw key | pooled slot]` with a multi-sequence
`kpool_layout` / `mem_idx_stale` machinery: raw keys are kept per cell so a
block can be **re-pooled** when a sequence edit regroups pools.

tekom's constraints differ in two ways:

1. Single-stream shared state is the established precedent (SSM/HC/PLE states;
   inkling is slot-indexed) — no multi-sequence layout engine is needed.
2. These caches have no sequence-edit support: pools regroup only on reset
   (new sequence), which clears everything anyway.

The QSA plan originally preferred design **A** — extend the shared paged
`llama_kv_cache_view` with a second indexer pool, mirroring the reference
cell-for-cell. The step-0 deep-read (reference: `qwen4exp.cpp` build_qsa_sel,
`llama-memory-hybrid-idx.cpp` kpool_access lifecycle) showed the per-cell raw
keys exist **only** for re-pooling after `mem_idx_stale` edits.

## Decision

Design **B**: an executor-owned `KpoolCache` — one instance per QSA layer:

- **Pooled keys (persistent):** flat FP32 `[n_pools, idx_dim]` per layer,
  grown on demand. Pool p holds the mean of its block's raw indexer keys,
  RMS-normed (`index_k_norm`) and MRoPE-rotated to the block's first member
  position. This is the only persistent indexer storage; selection reads it
  every decode step.
- **Raw keys (transient):** a `kpool`-row staging buffer for the block being
  accumulated. When the block completes, its raw keys are pooled immediately;
  after pooling a raw key is never read again, so no per-cell raw storage is
  kept.
- Reset on a new sequence (min_pos == 0), like the SSM/HC states.

## Why (rationale for deviating from the plan's preference)

The plan's design-A preference was justified by scale at 1M context. That
premise dissolves once raw keys stop being persistent:

- **Storage:** the mirror layout keeps 2·idx_dim floats per cell (raw + pooled
  slot); design B keeps idx_dim floats per **block** — 2·kpool = **8x smaller**
  at kpool=4 (~1.2 GB vs ~9.2 GB FP32 for 1M ctx across 9 QSA layers).
- **Isolation:** `llama_kv_cache_view` is shared by every arch (block pool,
  slots, block tables). A qwen4-only second pool inside it would ripple
  through all cache code paths; design B touches none of them.
- **Precedent:** inkling slot state and the SSM/HC/PLE states are already
  executor-owned arch-specific persistent state with the same reset rule.

## Consequences

**What it leads to:**

- New files: `include/tekom/runtime/kpool_cache.h` + `src/runtime/kpool_cache.cpp`
  + `tests/runtime/test_kpool_cache.cpp` (step 3).
- The executor owns one `KpoolCache` per QSA layer, reset on new sequence;
  the pooling math (mean → RMS-norm → MRoPE at the first member position)
  runs at block completion during prefill/decode.
- Selection (step 4) reads pooled keys and computes the lightning-indexer
  scores; nothing ever reads a raw key after its block is pooled.

**What it helps with in the engine:**

- The 1M-context qwen4 real-model smoke fits the indexer in ~1.2 GB instead
  of ~9.2 GB — on a workstation-class box that decides whether the smoke runs
  at all.
- The shared KV-cache machinery stays untouched for the other eight archs.
- Decode-step indexer reads are a contiguous gather over pooled keys (one
  cache line row per pool), not a per-cell walk.

**Ceilings (documented, deliberate):**

- Single-stream: multi-slot batched QSA would need per-slot pools (inkling's
  slot-indexed precedent if ever needed).
- Raw keys are not persisted → a sequence edit that regroups blocks would
  require re-running the sequence — the same ceiling tekom's other recurrent
  state already has.
- Pooled keys are FP32 (matching tekom's KV-pool precedent); f16 would halve
  the 1M figure if a smoke ever shows memory pressure.

## Alternatives

- **(A, plan's original preference) extend `llama_kv_cache_view`** with a
  second pool + block tables mirroring the reference cell-for-cell: rejected —
  invasive to the shared cache machinery, ~8x larger, and its raw-key
  persistence only pays off for sequence-edit re-pooling tekom does not do.
- **Mirror the reference exactly** (kpool_layout generations, mem_idx_stale
  rebuild, multi-seq streams): rejected — an order of magnitude more code
  than single-stream QSA needs.
- **Quantized pooled keys (f16):** deferred, not rejected — FP32 first for
  parity with the KV pools and the synthetic reference; revisit under memory
  pressure.