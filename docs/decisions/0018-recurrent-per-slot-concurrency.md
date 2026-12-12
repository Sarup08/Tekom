# 0018. Recurrent per-slot concurrency — true multi-stream for all six stateful families

**Status:** Accepted
**Date:** 2026-12-12
**Deciders:** Sarup (request: concurrent prefill+decode streams without
corruption, reversing ADR 0016's serialization trade), Claude (implementation)

## Context

ADR 0016 made Inkling-2 single-stream (scheduler `max_active=1` clamp + a
mixed-seq batch guard) because its per-visit state has no sequence dimension.
Its Alternatives section named the real fix — "[visit][seq] state + grouped
per-seq execution" — as the follow-up. The same state shape exists in five
more families (granite SSM/Mamba2, LFM2 shortconv, MiniMax-01 LinearLa,
Kimi-Linear KDA, qwen3.5 gated-delta-net), and those have **no clamp and no
guard**: with the server default `parallel = 4`, concurrent requests corrupt
silently via the two modes ADR 0016's Context documents:

1. **Interleaving** — a decode batch mixing seq_ids folds every sequence's
   tokens into one shared state buffer; each stream's output depends on the
   others' history.
2. **Prefill wipe (silent)** — admitting a new request prefills at position 0,
   and the batch-global `min_pos == 0` reset erases in-flight sequences'
   state; their next decode produces garbage with no error anywhere.

User directive 2026-12-12: make concurrent prefill+decode streams correct
instead of serializing them — "test a way to get no corruption but also
concurrency", with inkling included.

## Decision

**Per-slot recurrent state, grouped execution.** The KV slot id already rides
every batch row (`llama_batch.seq_ids`; the scheduler passes the slot as
seq_id), so the executor can key state by it with no new plumbing:

- **Containers:** every recurrent state vector grows a slot axis —
  `[layer][slot]` for the five families (`ssm_states_`, `ssm_conv_tails_`,
  `shortconv_states_`, `la_states_`, `kda_states_`, `kda_conv_tails_`,
  `qwen35_states_`, `qwen35_conv_tails_`), `[visit][seq]` for inkling
  (`inkling_conv_/k_/v_/nkv_`). Slots allocate **lazily** on first use —
  idle slots cost zero (no flag; on by default).
- **Grouping:** one shared helper, `batch_rows_by_slot(n_tokens)`
  (transformer_executor.cpp), mirrors attention's D6 `tokens_by_slot`:
  rows grouped per slot in batch order, ascending active slots, a loud F6-
  style OOB throw for seq_ids ≥ n_slots — called **before any state
  mutation** (the guard-then-mutate ordering the scheduler's error recovery
  depends on). Legacy batches without per-row seq_ids fall back to one group
  at slot 0 → iteration identical to today → single-stream is byte-stable.
- **Per-group reset:** a group whose minimum position is 0 zeroes ONLY that
  slot's state (replaces the batch-global wipe). Chunked prefill works
  naturally — only a slot's first chunk contains position 0.
- **Outputs stay 1:1 with batch rows** in batch order (the scheduler samples
  logits positionally); group loops write `output[t]` by original row index.
- **Whole-batch stages stay whole-batch:** every GEMM, norm, and projection
  runs on the full batch — the GEMM batching IS the concurrency payoff. Only
  the sequential scan/conv loops run per group, against the group's slot
  state. Scan bodies are untouched (already row-indexed).
- **qwen4** indexes the shared qwen35 containers by `[layer][seq]` with
  `seq = current_seq_ids_[0]` — NOT 0: spec rounds run at the request's
  slot, which can be non-zero even single-stream. **qwen4 stays
  single-stream**: its QSA kpool and PLE-conv state remain batch-global, and
  QSA layers throw loudly on multi-slot batches (executor_attention.cpp). A
  qwen4 variant WITHOUT QSA layers is unprotected under multi-slot (pre-
  existing; recorded as a follow-up candidate).
- **Slot-scoped snapshots:** `SpecStateSnapshot` (qwen4 MTP) and
  `InklingRollbackState` (DFlash2) gain a `slot`/`seq` and copy/restore only
  that column — a verify round can never clobber another slot's state, and
  the copy stays at one slot's cost (~60 MB for qwen4-35B, not ×n_slots).
- **Erase-on-release:** `clear_recurrent_state(slot)` (new; hooked into
  `llama_context::clear_slot`, the single choke point all three scheduler
  release paths route through) clears the slot's columns of every container
  and erases its `mtp_h_pending_` / `qwen4_token_hist_` entries (never
  erased before — they grew across slot reuses). Insurance, not correctness:
  the per-slot pos-0 reset already guarantees a reused slot starts clean.
- **Inkling:** the mixed-seq guard becomes the grouping helper; per-seq
  reset/nkv re-derivation; the scan threads each row's seq
  (`P = nkv[visit][seq] + within-seq index`); the `slot`→`visit` rename
  lands here (the naming collision ADR 0016 flagged). The scheduler clamp is
  **dropped** — inkling runs concurrently like every other arch. The
  DFlash2 multi-slot capture **SKIP stays** (drafts go stale under
  concurrency; the verify pass is authoritative, tokens exact). Both
  `n_pending_requests == 1` spec gates stay (the spec machinery is
  single-stream by construction).

### Found en route: multi-group flash-attention staging bug (CPU)

The first 2-stream test (MiniMax, whose layer 0 is full attention) failed:
the CPU flash kernel **accumulates** (`+=`) into its output — the caller
contract is "hand it a zeroed buffer" — but the D6 multi-group path stages
through `out_stage`, which was never zeroed and is reused across groups:
group N's attention accumulated on group N-1's stale rows
(`out[N] = attn(row 0) + … + attn(row N)`). Pre-existing (D6 era), invisible
to the token-level continuous-batching test, fixed in bdf7e8f: zero the
group's slice before every dispatch. Metal (zeros its own output) and
single-group runs unaffected.

## Consequences

**Positive**

- True multi-stream concurrency for all six stateful families: concurrent
  prefill+decode streams keep independent state; mixed batches are correct,
  not rejected.
- Single-stream behavior is byte-stable (legacy all-zero seq_ids → one group
  at slot 0 → today's iteration; n_slots=1 is a no-op).
- Idle slots cost zero memory (lazy per-slot allocation).
- Stale per-slot maps can no longer grow across slot reuses.

**Costs / limits (accepted)**

- Memory: resident recurrent state = bytes/stream × n_slots (once slots are
  used). Per-stream state (FP32, summed over layers):

  | Family | Formula | Notes |
  |--------|---------|-------|
  | granite SSM | `dt_rank·ssm_state·d_head + (conv_k−1)·(inner + 2·groups·ssm_state)` | real model available |
  | shortconv | `(l_cache−1)·n_embd` | small |
  | linear_la | `n_head·d·d` | no real file — formula only |
  | kda | `n_head·d·d + 3·(d_conv−1)·d_inner` | no real file — formula only |
  | qwen35/qwen4 SSM | `n_v_heads·hd·hd + (conv_k−1)·conv_channels` | qwen4-35B ≈ 60 MB/stream (marker) |
  | inkling | per visit: `n_sconv·ntail + 2·n_rows·n_head_kv·head_dim` | KV grows with context; 48 visits |

  (Real-model RSS deltas recorded in the track's verification notes; smoke
  runs behind `scripts/memory_watcher.sh`.)
- qwen4 remains single-stream (loud QSA throw; PLE-conv/kpool batch-global).
  Per-slot kpool is the follow-up if qwen4 concurrency is ever wanted.
- Inkling DFlash2 drafts go stale under concurrency (capture skipped for
  multi-slot batches); acceptance keeps tokens exact — a throughput cost,
  not a correctness one.
- Grouping overhead on the single-stream path: one O(n_tokens) pass per
  family-layer — negligible next to the GEMMs.

## Alternatives considered

- **Keep the serialization clamp for everything** (ADR 0016 generalized) —
  rejected by the user: trades away the concurrency the paged-KV archs
  already deliver; the recurrent state is host-resident and small enough to
  replicate per slot.
- **Flat `[layer·n_slots + slot]` containers** — rejected: breaks the lazy
  idle-zero property (every layer would carry n_slots copies) and complicates
  the per-layer resize pattern for no gain (n_slots ≤ 8 → dense nested
  vectors beat any hash).
- **Per-group FULL forward for inkling** (re-run the whole layer per seq) —
  rejected: multiplies the batched GEMMs by n_groups; the row-grouped scan
  keeps them whole-batch (the payoff).
- **Relaxing the graph-builder gate so any model can take the concurrent
  path** — rejected as a footgun: the existing synthetic-model seams already
  exercise every family without weakening production validation.

## Verification

- Executor-level 2-stream tests (interleaved timeline vs solo references;
  mixed-batch rows; OOB throw with state intact) per family:
  `ssm_concurrent_streams_keep_independent_state`,
  `shortconv_two_streams_keep_independent_state`,
  `minimax_two_streams_keep_independent_state`,
  `kimi_two_streams_keep_independent_state`,
  `qwen35_two_streams_keep_independent_state`,
  `inkling_multi_seq_batch_produces_per_seq_correct_tokens`.
- Scheduler-level gold tests (concurrent requests == serial generation,
  exact greedy token equality): `concurrent_ssm_requests_match_serial_generation`,
  `inkling_concurrent_requests_match_serial_generation`.
- `qwen35_decode_continues_prefill` added (the family had no state
  round-trip test).
- Equivalence bar: exact token equality at the scheduler level; logits
  max-abs 1e-5 single-row / 1e-4 mixed-batch at the executor level (M==1
  GEMV vs M>1 matmul accumulate differently). Observed: every comparison
  bit-identical (0.0) on the synthetic fixtures.
- Full suite `ctest -E smoke` + ASan/TSan/leaks lanes + real-model smokes
  under the memory watcher (track verification notes).

### Results (2026-12-12)

- Full suite 97/97; ASan+UBSan lane 96/96; TSan lane 94/94; leaks lane
  98/98 clean (lane exclusions per `scripts/sanitize_check.sh`).
- Real-model smokes, each behind `scripts/memory_watcher.sh` (48 GiB
  machine): **lfm2** (shortconv), **qwen35** (CPU↔Metal first-16-tokens
  identical), **granite_hybrid** (SSM), **inkling** — all PASS. The inkling
  eager load hit the watcher's available-memory floor (~4.8 GiB) and the
  watcher killed it; the zero-copy borrowed-mmap path
  (`TEKOM_ZERO_COPY_WEIGHTS=1`) passes under the watcher. **qwen4** (real
  UD-IQ1_S shards on disk; zero-copy with the engram table disk-resident):
  three watcher runs were killed mid-decode by system-wide available-memory
  pressure (the ~4.8 GiB floor; a co-tenant process spiked to ~15 GiB RSS
  during the runs — the load itself is ~9 GiB RSS and completes in seconds).
  An unwatched run (user-directed, passive sampling) then PASSED:
  continuation byte-identical to the pinned upstream-verified greedy text,
  CPU↔Metal first-16-tokens identical, max prefill diff 3.1e-05. The kills
  were environmental, not a regression: the track's diff does not touch the
  weight-load path, and the killed runs died minutes into decode.
- Every executor-level 2-stream comparison on the synthetic fixtures was
  bit-identical (0.0), well inside the 1e-5/1e-4 bar.