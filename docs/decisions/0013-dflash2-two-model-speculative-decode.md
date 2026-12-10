# ADR 0013: DFlash2 two-model speculative decoding (block-diffusion drafter)

**Status:** Accepted
**Date:** 2026-12-09
**Deciders:** tekom + user (four-phase DFlash2 plan approved; phase-3 GO)

## Context

Upstream llama.cpp ships DFlash2: a block-diffusion DRAFT model (incoai's
Inkling-2-Mini-DFlash2 for the Inkling-2-Mini target) that replaces MTP's
recursive single-token drafting with ONE block forward + a Markov walk over a
candidate lattice. Tracked mechanics (upstream `common/speculative.cpp`,
HEAD d4adfb478):

- **Target export**: the target registers the hidden states ENTERING its
  layers (`llama_set_embeddings_layer_inp`), captured visit-indexed
  (`t_layer_inp[visit++]`, inkling2-loop.cpp:88-121) plus id `n_layer` = the
  post-norm final (inkling2.cpp:441-445). `n_logical = n_phys +
  (n_passes-1)·(loop_end-loop_start)` (upstream `n_slot`) = 48 for
  Inkling-2-Mini; ids {5,23,41} are PRE-norm layer inputs, 48 the output-normed.
- **process() hook**: EVERY target batch's captured features are injected into
  the draft KV at the target's own positions (prefill + verify, rejected rows
  included) — `batch_inject.add_embd(features row, pos)`.
- **draft()**: block `[id_last @ pos0, mask×n_max @ pos0+1..]`
  (n_max = block_size-1), non-causal in-block + SWA window over the committed
  context; the in-graph selector emits a packed top-k lattice; the host walks
  it (predecessor-chain argmax greedy, or softmax draws with per-position q
  support; per-request rng seeded `seed ^ 0x85ebca6b`, 0 = random_device).
- **No draft-KV rollback**: rejected/injected rows are invisible to later
  windows (reads < pos0) and fully overwritten by the next block before any
  read. Acceptance = the same sample-and-match/rejection math MTP uses
  (ADR 0012), with the walk's per-position top-k as q.

tekom had the phases before this one: the drafter GGUF (converted without
`token_embd`/`output` — the drafter BORROWS the target's), the `llama_arch::DFLASH2`
arch track (builder + dual-mode executor + `dflash2_walk`), and the Inkling-2
target export (`set_dflash2_capture`, dump-verified vs upstream: per-id
Pearson 0.983-0.99998). This ADR is the two-model runtime: the round driver,
the injection hook, and the serving wiring.

## Decision

1. **`DFlash2Drafter` — a second `TransformerExecutor` owned by
   `llama_context`** (`enable_dflash2_draft(path)`). It loads the drafter GGUF,
   validates its geometry against the target LOUDLY at construction (inkling
   target only; `n_embd_inp == n_cap × n_embd`; capture ids span
   `[0, n_logical]` with the final id included; draft vocab == the target's
   EFFECTIVE sampling width — see 6), borrows the target's `token_embd`/`output`
   through the borrowed-dispatcher fallback (`set_borrowed_weights`; upstream's
   `ctx_other`), and runs on the process-lifetime `BackendFactory` backend —
   the same device as the target by construction (the borrowed FP32 views are
   device-local). Its private KV view mirrors the TARGET's slot count (lazy
   pool — unused slots cost nothing): injections and blocks arrive at the
   target's slot ids, including caller-pinned ones.

2. **The injection hook is the process() equivalent.** After EVERY target
   forward (`llama_context::decode` + each `forward_pass` prefill chunk), if a
   drafter is attached and the capture rows are non-empty, the rows
   `[n_tokens, n_cap, n_embd]` — already in the fusion input's layout (ids
   ascending == `target_layer_ids` order) — are injected at the batch's own
   positions into the batch's slot. The single-stream gate lives in the
   capture itself (multi-slot batches clear the rows). Rejected rows are
   injected too (upstream parity). **No draft-KV rollback exists**: rejected
   rows sit ≥ the next pos0 (outside every later window) and the next block
   overwrites its own positions before any read. **No catch-up step**: the
   hook covers every committed row.

3. **`DFlash2SpecDecoder::run_round`** mirrors `MtpSpecDecoder`'s contract
   (same carry-not-resample semantics): t0 = carry or fresh sample (EOG ends
   the round) → K = min(block_size-1, budget-2) → ONE block forward
   `[t0 @ pos, mask×K @ pos+1..]` + the Markov walk (p_min 0 / n_min 1, the
   upstream defaults; the walk rng is the caller's per-request stream) → ONE
   trunk verify decode of `[t0 @ pos, d_0..d_{K-1}]` (row i verifies d_i) →
   acceptance via the shared `spec_accept_row` (sample-and-match at temp ≤ 0;
   rejection min(1, p/q) + residual at temp > 0, q = the walk's per-position
   top-k, draws from the TARGET sampler's rng — upstream parity) → first
   mismatch commits the corrected token, all-accepted commits a bonus from the
   last row. K == 0 or an empty walk degenerates to a plain single-token step.

4. **Rollback = conv-tail snapshot + KV truncation + committed-row replay.**
   Inkling's persistent state IS the per-visit KV/conv vectors (the paged view
   is a PLACEHOLDER), keyed by logical layer visit 0..n_logical-1 — NOT by
   batch slot — so MTP's kpool/SSM/`rollback_from` machinery does not apply.
   The verify pass appends a K/V row and pushes the conv for EVERY row it
   processes, so a partial round cannot simply restore a pre-verify snapshot:
   that would discard the rows the round just committed. The shipped mechanism
   (`snapshot_inkling_rollback` / `rollback_inkling_to` + driver-side replay):
   snapshot the conv tails + row counts (fixed-size — never copies the
   context-growing KV); on partial acceptance restore the conv, truncate the
   KV to the pre-verify row count, and replay the committed rows
   `[t0, d_0..d_{j-1}]` through the trunk in ONE multi-row forward — ending
   in exactly the state plain decode would have produced.
   *Phase-4 correction (2026-12-10): the first implementation here snapshotted
   one vector by batch seq_id and fully restored it. The real-model run caught
   it two ways: the seq_id indexing touched 1 of 48 visits (the state is keyed
   by layer visit), and a full restore — even of all visits — erases the
   committed rows (greedy output diverged from the no-drafter baseline at the
   second round). The replay design is what the real-model invariance gate
   forced; the synthetic suite cannot see it (no inkling2 fixture exists).*

5. **Wiring + gates.** `llama_context::complete()` runs rounds when a drafter
   is attached; `llama_scheduler::step()` when `dflash2_available() &&
   n_pending_requests == 1` (single-stream, the MTP gate shape). `active_seq`
   carries `dflash2_carry` (the UINT32_MAX sentinel duplicated as a literal —
   the layering precedent from `mtp_carry`) and `dflash2_rng` (seeded at
   admission: request seed ^ 0x85ebca6b, 0 = OS entropy). Multi-active steps
   keep the batched path: their forwards skip capture, so the draft KV holes
   at those positions — windows SKIP unallocated positions (the row list
   admits only positions with block-table entries), so drafts merely go stale
   while acceptance keeps the output exact. Slot release clears target AND
   drafter (`llama_context::clear_slot`, the three scheduler sites): a reused
   slot must never draft over a previous occupant's injected rows.

6. **Latent bug fixed en route — the sampler width.** `complete()` and the
   scheduler initialized the sampler at `model_->n_vocab()` (the PADDED width,
   201024 for Inkling-2-Mini) while inkling's logits are trimmed to the
   unpadded tokenizer vocab (200058) — an out-of-bounds read on every inkling
   path through those entry points (never hit before: the inkling smokes
   generate manually at the graph width). Fixed at the root: one
   `llama_context::sampling_vocab()` accessor (effective width = unpadded when
   set, else `n_vocab`, else the 32000 demo default) used by all three sites.
   The drafter's vocab-parity check compares against the same effective width
   (the draft GGUF carries no `vocab_size`; its effective vocab is the
   selector-codebook width, in the unpadded space).

7. **Server**: `--draft-model <path>` attaches the drafter before the
   scheduler thread starts (capture/injection live from the first forward); a
   geometry violation throws out of `start()` (main reports + exits 1).

## Verification

- **Synthetic** (`tests/runtime/test_dflash2.cpp`, ASan lane): builder spec,
  lattice walk (greedy / p_min / sample determinism), inject+block smoke,
  borrowed embd/head BIT-IDENTICAL logits+lattice vs the donor executor,
  `spec_accept_row` (strict `<` boundary, residual picks, draw counts,
  degenerate q).
- **Real model (phase 2)**: the target export vs upstream dumps — per-id
  Pearson 0.983-0.99998 (ids {5,23,41,48}); the compare caught the
  `n_logical` formula bug (60 ≠ 48 → the final capture silently skipped).
- **Phase-3 ceiling**: no synthetic inkling2 fixture exists — the round driver
  and the inkling rollback are gated by build + suite + the sanitizer lanes
  (ASan/TSan/leaks) here. The real-model bar (phase 4): greedy output-
  invariance (draft-on == draft-off token-for-token) and the upstream oracle
  pin (`llama-cli --spec-type draft-dflash2 --temp 0 --seed 42`,
  "The capital of France is").
- **Real model (phase 4, 2026-12-10): invariance GREEN.** Inkling-2-Mini +
  DFlash2, raw prompt, greedy: draft-on == draft-off token-for-token (16/16;
  the manual round loop == `complete()` as well). The gate earned its keep:
  it caught TWO rollback bugs the synthetic lanes structurally cannot see —
  the seq_id-vs-visit snapshot indexing and the stale `inkling_nkv_`
  truncation (both corrected above). Drafter health on the real pair: 8 spec
  rounds / 5 accepted drafts per 16 tokens; upstream's own run reports
  15 drafts / 9 accepted (same ballpark).
- **Upstream pin status**: the phase-0 pin's input was the fork CLI's
  TEMPLATE rendering (`prompt_n=20`, chat template rendered with
  `thinking=1`); tekom's renderer exposes only
  `messages/add_generation_prompt/add_special_tokens`, so the pin's exact
  input cannot be reproduced yet (jinja-track follow-up: Inkling's thinking
  parameter). The pin itself reproduces bit-exactly on a CLI re-run. The raw-
  prompt ground-truth cross-check (upstream `llama-server /v1/completions`,
  target-only greedy) confirms identical 5-token input (`usage.prompt_tokens`
  parity), a shared " Paris." prefix, then divergence at token 3 — the
  documented cross-engine drift class (ggml-CPU vs tekom-Metal, MoE expert
  flips growing with depth; phase 2 measured exactly this). The OFF side
  shows the same divergence, so it is engine-wide, not speculation-caused.

## Consequences

- Inkling-2-Mini + its DFlash2 drafter gets two-model speculative decoding in
  both `complete()` and the server; the committed sequence is invariant to
  speculation under the same sampler state (the acceptance math is the one
  MTP already distribution-proves).
- Cost per round: ONE block forward (K+1 rows through the ~1 GB draft model) +
  ONE trunk verify (K+1 rows) + the injection GEMMs per forward (fc + per-layer
  K/V — the drafter's whole "context memory" is injected target features). The
  per-round inkling snapshot copies the slot's k/v/conv vectors (far smaller
  than qwen4's ~60 MB SSM states).
- Multi-active serving keeps the pre-DFlash2 batched path whenever >1 request
  is pending; interleaved steps stale the draft KV (holes), never the output.
- The inkling sampler-width fix also corrects a latent OOB on plain (non-
  speculative) inkling `complete()`/scheduler paths.
- Ceilings: p_min/n_min are phase-3 constants; the drafter KV is paged+window
  (not upstream's ISWA ring — that matters only at 1M-ctx draft lengths);
  inkling2 targets only (the export IS the inkling capture); DSpark/LiliCorr
  variants are later tracks on the same backbone.

## Alternatives

- **Server-owned drafter** (the plan's first note): rejected — the inject hook
  must fire inside `llama_context`'s forwards (every caller: complete(),
  scheduler, demos), and `set_model` recreates the context; context ownership
  keeps the lifetime simple (one member, out-of-line dtor).
- **Multi-slot capture + injection**: rejected for phase 3 (single-stream
  ceiling, the MTP precedent). Holes are provably safe (windows skip
  unallocated positions); extending capture to multi-slot batches is the
  upgrade path if concurrent speculative serving ever matters.
- **Draft-KV rollback**: unnecessary — upstream's accept() is a noop for the
  same reason (overwrite-before-read discipline, traced airtight).
- **MTP-style catch-up**: no-op here — the inject hook already covers every
  committed row (the verify pass's own features land in the draft KV during
  the verify decode).