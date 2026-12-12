# ADR 0012: Qwen4 MTP speculative decoding (draft→verify with exact rollback)

**Status:** Accepted
**Date:** 2026-12-06
**Deciders:** tekom + user ("lets do the complete mtp scheduler and all" — the
ADR 0008 item 10 track, deferred 2026-12-06 as "days, with the highest
regression risk of anything on this list")

## Context

The qwen4exp GGUF carries a 41st block (`blk.40`, `nextn_predict_layers=1`):
a full-attention QSA layer + MoE that predicts the NEXT token from the trunk's
final wide residual. tekom detected the metadata and loaded the weights but
never ran them (ADR 0008 item 10). Upstream llama.cpp runs the same block as
a draft context (`common/speculative.cpp` `common_speculative_impl_draft_mtp`,
graph `qwen4exp.cpp graph_mtp`) with sample-and-match (greedy) or rejection
(p/q) acceptance.

The track needed, per the ADR 0008 scope doc: (a) the MTP forward, (b) the
recursive draft loop, (c) trunk verify + KV rollback of rejected tokens,
(d) sampler acceptance under temperature, (e) the decode step becoming
draft→verify.

Two tekom facts shaped the design:

1. **The QSA k-pool is a cell-count state machine** (ADR 0009): cell `c` means
   position `c`, raw keys are read exactly once at block completion, and the
   flash staging scan reads every block-table entry above the current position
   — stale entries are a CORRECTNESS bug for QSA layers (the mask width is
   cell-count and must match the staged row count), not just waste.
2. **A verify pass pollutes per-position state irreversibly**: the trunk SSM
   scan states, PLE conv windows, k-pools, and KV rows all advance through the
   rejected draft positions. Whatever survives a partially-accepted round must
   be bit-identical to what the plain autoregressive loop would have left.

## Decision

1. **One executor, MTP = layer index `n_layers()`.** No separate draft context:
   the MTP block runs in the same executor — KV slot 10 (the next dense
   `kv_slot`), k-pool slot 40. `layer_spec`/`layer_weight_prefix` learn that
   index `n` means the MTP block (`graph_.qwen4.mtp_spec` / `blk.<n>.`), so
   every existing helper (`run_flash_with_cache`, `qsa_select`, `apply_qk_norm`,
   `execute_ffn_moe`) routes its weights and cache slot unchanged. The builder
   fills the spec through the same `fill_qwen4_layer` lambda as the trunk (the
   block is never recurrent — upstream's `is_recr` guard is `i < n_layer`).
   `TEKOM_MTP=0` is the kill switch (no MTP spec → every MTP path is a no-op).

2. **`execute_mtp`** mirrors `graph_mtp` exactly: grouped-RMS `hnorm` of the
   wide residual + `enorm` of the raw token embedding (qwen4's embed scale is
   1.0 — `lookup_token_embeddings` is upstream's `get_rows`), per-stream
   `[e | h_s]` concat through the shared `eh_proj` {2·n_embd, n_embd}, the
   block's own HC attention (full-attn + QSA gather/mask) and MoE FFN, flat
   `t_h_nextn` [n, hc·n_embd] (row t = s·n_embd+d), the `nextn.hc_head_*`
   head mix, and the SHARED output head. The HC mix/combine/full-attn/collapse
   math was extracted from `execute_qwen4_layer` and the prefill/decode output
   collapse into shared members — one implementation, no drift.

3. **Driver-controlled catch-up on committed rows only.** The trunk keeps its
   `t_h_nextn` rows (`mtp_h_rows_`); `prefill()` auto-runs the MTP catch-up
   (every prompt row is committed; single-slot guard — the k-pool mapping is
   single-stream), and single-token `decode()` catch-ups itself. A spec verify
   pass is multi-row and its acceptance is unknown at decode time, so the
   driver runs the catch-up AFTER acceptance on the committed rows only
   ([t0, d_0..d_{j-1}] paired with [pending, verify_h 0..j-1]) — less work
   than upstream's catch-up-then-checkpoint-restore, same persistent state.

4. **The round** (`MtpSpecDecoder::run_round`, single slot):
   snapshot trunk state → K recursive draft steps (`execute_mtp`, h recursion
   through the block's own `t_h_nextn`) → ONE trunk verify decode of
   [t0 @ P, d_0..d_{K-1}] → accept → k-pool truncate + catch-up → on partial
   acceptance restore the trunk snapshot and hole the KV. K = 3 default
   (upstream's `--spec-draft-n-max`), capped by the request budget.

5. **Acceptance** (upstream parity): temp ≤ 0 → sample-and-match through the
   target chain; temp > 0 → rejection sampling — accept d with prob
   min(1, p/q), else draw from norm(max(0, p−q)) over the target's post-filter
   candidates, draws from the target sampler's RNG (new `uniform01()`). The
   draft sampler is the target's stochastic chain minus grammar/penalties
   (upstream: top-k only); grammar violations in drafts get p=0 on the verify
   side and are rejected. An EOG commit ends the request (no drafts after EOG;
   a trailing EOG is itself accepted).

6. **Rollback, per state class** (the analysis that drove the design):
   - **KV rows**: `store_key` overwrites (slot,pos) in place — a retry needs
     no cleanup; but stale block-table entries above the current position ARE
     staged (and break the QSA mask stride), so
     `llama_kv_cache_view::rollback_from(slot, from)` holes the rejected
     positions and frees blocks only they referenced (straddling blocks that a
     committed position also references survive).
   - **QSA k-pools**: `KpoolCache` gains a per-cell raw-key mirror and
     `truncate(n_cells)` — the mirror re-pools the in-progress block exactly
     (upstream keeps the same mirror for re-pooling after sequence edits;
     tekom had dropped it as dead weight until speculation made it load-
     bearing). Trunk pools truncate to the committed count (verify's cells for
     committed positions are exact and stay); the MTP pool truncates to `pos`
     (its draft-h cells are wrong for every position) and the catch-up re-pushes.
   - **SSM scan states / PLE conv windows**: snapshot before the verify pass,
     restore on partial acceptance — the only mechanism that can undo them.
     (`qwen4_token_hist_` and the HC state need nothing: overwrite-on-write and
     per-call re-seed respectively.)

7. **Carry, not re-sample.** The corrected/residual/bonus token is committed
   and accepted in the round that samples it, and fed back as the next round's
   `t0` via `carry_in`. Re-sampling it (the first implementation) duplicated
   the token — the greedy output-invariance test caught it
   ([6,1,1,0] vs [6,1,0]).

8. **Wiring.** `llama_context::complete()` and `llama_scheduler::step()` run
   spec rounds when the graph has the MTP block. The scheduler runs them only
   when exactly ONE request is pending (per-slot rounds; the QSA k-pool's
   single-stream ceiling — multi-active qwen4 batched decode already threw
   before this work, ADR 0009). Verify decodes go through
   `llama_context::decode` (seq stats).

9. **Latent bug fixed en route:** the `llama_context` ctor computed qwen4 KV
   geometry from `layers[0]` — an SSM layer (head_dim 0 → zero-size pool →
   the server path silently broken for qwen4; the executor's `init_kv_cache`
   always had the full-layer branch, the ctor didn't). Both now size from the
   full-attention layers + the MTP slot.

## Verification

- **Synthetic** (tests/model/test_qwen4.cpp): builder spec (slot, QSA ratio,
  MoE), `execute_mtp` forward (finite non-zero draft logits + t_h_nextn),
  **greedy output-invariance** — `complete()` MTP-on == MTP-off token-for-
  token (with random weights the drafts rarely match, so most rounds exercise
  partial acceptance + the full rollback path), and a stochastic (rejection)
  smoke. Rollback units: k-pool mirror re-pool (positions ≠ cell indices),
  KV hole/free/survive/self-heal.
- **Real model (qwen4-35B UD-IQ1_S)**: the GGUF facts are probe-verified
  (compress_ratios[40]=4 → the MTP block is QSA; recurrent_layers[40]=0;
  six nextn tensors). The full smoke + the upstream oracle comparison
  (`llama-cli --spec-type draft-mtp`, token-for-token) are DEFERRED — the box
  is memory-blocked (the watcher killed the load at 3GiB available). Until it
  runs, the synthetic invariance is the bar; the recorded smoke pin must hold
  unchanged when it does (MTP does not alter trunk logits).

## Consequences

- qwen4 generation on a nextn-carrying GGUF gets draft→verify decoding in both
  driver paths; greedy output is bit-identical to the non-MTP path by
  construction (and by test).
- Cost per round: K+1 single-token MTP forwards (draft) + one K+1-row trunk
  verify + one committed-row MTP catch-up + a ~60MB/round trunk-state snapshot
  (qwen4-35B SSM states — the ceiling; per-layer lazy snapshots if it ever
  matters). The win rides entirely on the acceptance rate (unmeasured — the
  real-model run is deferred).
- Multi-active-request serving of qwen4 is unchanged (pre-MTP behavior: the
  batched QSA decode threw). MTP rounds are single-stream by necessity (the
  k-pool ceiling), not by choice.
- The k-pool mirror costs (idx_dim+1)·4B per cell per QSA layer (~5KB/position
  across qwen4-35B's 10 QSA layers + MTP) — host RAM, bounded by ctx.
- `KpoolCache::truncate` throws on extension — the driver only ever truncates
  to a committed prefix.

## Alternatives

- **Separate draft context (upstream's shape).** Cleanest isolation, but it
  doubles the weight-management surface (tekom's dispatcher is one set of
  tensors) and still needs the same rollback machinery for the shared KV.
- **Checkpoint/restore the whole KV slot per round (upstream's partial path).**
  Correct but pays a full-slot copy per round and discards the committed
  prefix's work; position-exact rollback (hole + truncate + snapshot) keeps
  the committed cells and is cheaper.
- **Sample-and-match at all temperatures.** Simpler, but biased under
  temperature sampling; upstream ships it as the default and offers rejection
  behind a flag — tekom implements the distribution-preserving rule directly
  (it subsumes match: at temp 0 both are argmax).
- **Catch-up on every row (upstream's process() hook), then roll back.** More
  MTP work per round (rejected rows caught up then discarded); committed-rows
  -only is strictly less work with the same persistent state.

---

## Addendum (2026-12-12): the partial-acceptance rollback erased committed folds

**Status:** the real-model verification this ADR deferred was executed
2026-12-12 (qwen4-35B UD-IQ1_S, unwatched under a user waiver with passive
memory monitors) — and immediately found a correctness bug. Fixed same day
(`ed36c0d`, branch `fix/mtp-realmodel-invariance`).

**Bug:** the partial-acceptance rollback restored the pre-verify SSM/PLE
snapshot wholesale — erasing the COMMITTED rows' folds (positions
pos..pos+j) along with the rejected ones. Later rounds then ran on state
missing committed positions. Greedy tokens diverged from the upstream-verified
pin from position 11 on (first wrong sample: round-3 row 0, K=3). The
synthetic greedy-invariance tests passed throughout: with random weights the
SSM contribution is too weak to flip any argmax, so the erasure was invisible
there. Upstream `llama-server --spec-type draft-mtp` (b12964) and the
`TEKOM_MTP=0` twin both reproduced the pin exactly on the same file+prompt →
isolated to tekom's round machinery.

**Diagnosis:** a public-API round driver (`.tmp/mtp_round_probe.cpp`,
per-round dumps of pos/commits/n_accepted/carry) swept n_draft_max K=1/2/3
plus a TEKOM_QSA_GATHER A/B: every divergence followed a partial-acceptance
rollback; QSA gather was exonerated (gather=0 identical); the K=1 run
pinpointed the mechanism (full-accept rounds all correct; the first divergence
came right after its first rollback, missing exactly one committed fold).
Code reading confirmed it: `restore_spec_state` puts back the pre-verify
snapshot — committed folds included.

**Fix:** the partial-acceptance rollback now replays the committed prefix
`[t0@pos .. d_{j-1}@pos+j]` through `ctx_.decode` after the restore — the
pools truncate to `pos` first so the replay re-pushes the committed cells
cleanly, and `vh` is re-fetched because the replay reassigns `mtp_h_rows_`.
This is exactly the committed-prefix replay `DFlash2SpecDecoder::run_round`
already performs for inkling state (its comment records the same
second-round-divergence symptom) — the MTP driver was missing its twin.
Determinism makes the replay idempotent: same tokens, positions, and entering
state → same hidden states → same KV/kpool/hist writes. Cost: one extra trunk
decode per partial round (j+1 rows) — a ceiling on the "Cost per round"
bullet above; a single-row replay also runs decode()'s internal MTP
catch-up, whose MTP cells the existing truncate discards before step 7
re-pushes.

**Verification:** regression test
`qwen4_mtp_partial_round_preserves_committed_state` (state-level,
deterministic, no argmax fragility): RED (2× CHECK failures) pre-fix, GREEN
after. Real model: MTP-on == pinned continuation byte-identical at K=1/2/3
and gather-off (pre-fix divergences at all three K values). Suite 97/97
(`ctest -E smoke`); targeted qwen4 11/11. An earlier token-level test idea
(amplify ssm_out ×30) was abandoned: the gain made the first argmax an EOG
token, so generation stopped before any rollback round — vacuous.

**Perf note (follow-up, not correctness):** MTP-on is slower than MTP-off on
this model (24.4s vs 10.4s for 16 tokens) — draft acceptance is low (mostly
j=0–1 of 3). Draft quality (the MTP block's quantized weights / h-input
chain) is the optimization target if MTP speed ever matters; the per-round
n_accepted counter exists but is never aggregated, so the acceptance rate
itself is unmeasured.
