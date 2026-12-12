# 0016. Inkling-2 single-stream: scheduler serialization + mixed-seq batch guard

**Status:** Accepted — **superseded by 0018** (2026-12-12): the
[visit][seq] refactor this ADR recorded as the follow-up landed; inkling now
runs concurrently and the clamp + mixed-seq guard are gone. The Context's
corruption-mode analysis remains the historical record of why.
**Date:** 2026-12-10
**Deciders:** Sarup (request), Claude (implementation)
**Note:** numbered 0016 — 0013/0014/0015 are taken by ADRs on unmerged
branches (`feat/dflash2-speculative`, `feat/jinja-template-kwargs`,
`feat/post-phase4-followups`); this branch was cut from release-1 (which
reaches 0012) before those merges.

## Context

Inkling-2's executor keeps its recurrent state in per-**logical-layer-visit**
vectors — `inkling_k_/v_/conv_/nkv_`, sized
`n_phys + (n_passes-1)·(loop_end-loop_start)` (the 48 visits of the real
model; `run_inkling_forward` in `executor_inkling.cpp` calls these "slots",
not to be confused with server KV slots). **There is no sequence dimension:**
KV rows append in batch order into one buffer per visit, conv tails are a
single shared vector per visit, attention offsets derive from buffer length,
and any batch whose `min_pos == 0` resets EVERY visit's state.

The paged-KV architectures are multi-stream-safe (KV rows per (slot, pos),
attention grouped per slot — the scheduler's batched decode relies on this,
`llama_context.cpp` `step()`), but for inkling two corruption modes exist:

1. **Interleaving** — a decode batch mixing seq_ids appends both sequences'
   rows into the same per-visit buffers; each sequence then attends across the
   other's rows and shares conv state.
2. **Prefill wipe (worse, and silent)** — admitting a NEW request prefills at
   position 0 (`min_pos == 0`), which resets all visits' state, erasing any
   in-flight sequence's history. Its next decode derives `nkv` from the now-empty
   buffers and produces garbage with no error anywhere.

Both are pre-existing (the DFlash2 track's `n_pending_requests == 1` gate
masked mode 1 on that branch; the ordinary scheduler path has no gate). Found
during the post-phase-4 follow-up investigation of the recorded
"inkling multi-slot state has no seq dimension" observation.

## Decision

Inkling-2 is **single-stream**, enforced at two levels:

1. **Scheduler serialization** — `step()` clamps `max_active` to 1 when the
   executor reports `inkling_active()` (a new one-line predicate on
   `TransformerExecutor`, mirroring `mtp_available()`). Queued requests wait
   in the normal priority queue and are admitted as the active one finishes:
   every request still completes, just never concurrently. `--parallel`
   degrades to 1 for this arch — the sound semantics for a stateful
   single-stream model.
2. **Mixed-seq batch guard** — `run_inkling_forward` throws
   `std::runtime_error` when a batch carries two distinct seq_ids (mirrors the
   QSA mask guard's single-stream precedent in `executor_attention.cpp`). The
   guard fires before any state mutation, so a rejected batch leaves state
   intact; it is the backstop for direct `ctx_.decode` callers (the scheduler
   can no longer produce such a batch under (1)).

No sequence-dimension refactor in this change (see Alternatives).

## Consequences

**Positive**

- Both corruption modes are eliminated; failure is impossible-by-construction
  (serialization) or loud (guard).
- Tested on the existing synthetic inkling fixture (`tests/model/test_inkling.cpp`):
  the guard test (throws with the right message; single-seq decode still works
  afterwards) and the scheduler test (two concurrently submitted requests both
  complete, each token-for-token identical to its own solo run — the batched
  path would interleave state and change the tokens, or error both requests).
- Existing single-stream inkling tests are unaffected by construction (the
  guard passes single-seq batches; the gate only clamps concurrency).

**Costs / limits (accepted)**

- Inkling models get no `--parallel` speedup (requests serialize). Correct
  today; a real fix would need the state refactor below.
- A direct API caller batching multiple sequences into one inkling decode
  gets an exception instead of silent corruption — intended, documented in the
  throw message.

## Alternatives considered

- **Key state by [visit][seq] + grouped per-seq layer execution** — the real
  fix for parallel inkling. Rejected for now: a sizable refactor of the
  executor hot path (per-row seq grouping, per-seq attention offsets, per-seq
  reset), with no current consumer; recorded as the follow-up if parallel
  inkling is ever wanted.
- **Batch guard only** — rejected: it cannot see the prefill-wipe mode (a
  single-seq prefill from a newly admitted request carries no batch-level
  signal), leaving silent corruption.
- **Reject concurrent requests with an error** — rejected: serialization
  completes every request; rejecting degrades the API for no safety gain.

## Verification

- `tests/model/test_inkling.cpp`: `inkling_multi_seq_batch_throws`,
  `inkling_scheduler_serializes_concurrent_requests` (synthetic fixture, CPU,
  fast).
- Full suite + sanitizer lanes per the standing gate (post-phase-4 followups
  branch).