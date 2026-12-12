# 0017. Scheduler admission samples the LAST row of prefill logits

**Status:** Accepted
**Date:** 2026-12-12
**Deciders:** Sarup (request), Claude (implementation)

## Context

ADR 0011 compacts prefill logits to the flagged rows: the generic `prefill()`
path projects only tokens whose `llama_batch.logits` flag is set, and chunked
prefill flags exactly the last token of each chunk — so `encode()` of a prompt
returns a single row, and `llama_scheduler::step()` admission sampled **row 0**
("the prediction row is row 0").

The inkling-2 branch of `prefill()` returns **before** that compaction: inkling
owns its output stage (depth-mix → output_norm → LM head → soft-cap →
padded-vocab drop) inside `run_inkling_forward`, so its prefill logits carry
**every row** (one per prompt position). That all-rows behavior is deliberate
for the dflash2 capture path — the drafter needs hidden states at every
position (ADR 0013). Row 0 of an all-rows tensor is the logits of the **first**
prompt position.

Result: every server-side (scheduler-path) inkling generation sampled its first
token from position-0 logits — the continuation was corrupted from token one,
degrading with length. `complete()` was unaffected: it reads the LAST row
(`last_logits_row`), the same invariant the C1-era fix established for
`complete()` itself (documented in `model/README.md`). Reproduction on the
real Inkling-2-Mini model: a local single-variable probe (scheduler vs
`complete()`, same context/prompt/params) showed the scheduler path diverging
from token one while `complete()` stayed coherent. (The character-level
garble also observed end-to-end through the server — "The ser sks:…" — had a
SECOND, independent cause: an SSE emit-loop stride typo (`++i += 4` advances
5) that dropped every 5th character of every streamed response, present since
the first commit. Fixed alongside this change; pinned by
`streaming_deltas_match_nonstreaming_text`.)

The same defect silently corrupted the first token in dflash2+scheduler mode
(admission precedes the spec rounds); the dflash2 invariance gate used
`complete()` and never exercised scheduler admission.

## Decision

`llama_scheduler::step()` admission samples from the **last** row of the
returned prefill logits (`data_ptr + (n_rows - 1) * n_vocab`, with
`n_rows = shape().size() / n_vocab`), mirroring `complete()`'s
`last_logits_row`. This is correct for both shapes: the compacted (generic)
path returns exactly one row → last == row 0 (no behavior change); the
all-rows (inkling) path → last row == the final prompt position.

Regression test: `inkling_scheduler_matches_complete_reference`
(`tests/model/test_inkling.cpp`) pins scheduler output == `complete()`
reference output, token-for-token, on the synthetic inkling fixture (fails
before the fix, passes after).

## Consequences

- Server/scheduler inkling generation is coherent again — verified end-to-end
  on the real model after BOTH fixes (this admission change + the SSE emit
  stride fix): coherent thinking + content through /v1/chat/completions,
  matching the `complete()` path's text.
- No behavior change for compacting archs (generic path returns one row).
- The dflash2+scheduler first token is fixed too (same admission path).
- Inkling's all-rows prefill logits keep ADR 0011's head cost
  (O(T·n_vocab) GEMM + T×vocab buffer) — compacting inside inkling's output
  stage is deferred as a throughput follow-up; it must run AFTER the dflash2
  capture (capture needs every position), i.e. inside `run_inkling_forward`,
  not as a branch-level hoist.
- Noted, not fixed (out of scope): `usage.prompt_tokens` is fake in server
  responses (completions hardcodes `1`; chat counts messages) — cosmetic, but
  wrong for any client that bills by tokens.

## Alternatives

- **Hoist flagged-row compaction into the inkling branch before
  `run_inkling_forward`:** rejected as the correctness fix — the dflash2
  capture needs hidden states at every position; compacting first starves the
  draft-KV injection (output would stay exact by acceptance math, but the
  speedup dies). Deferred to the output-stage throughput follow-up.
- **Compact inside `run_inkling_forward`'s output stage (after capture):**
  the right long-term shape, but it touches the loop arch's output stage and
  capture ordering — separate change, separate verification.
- **Flag-index-based row selection in the scheduler:** the compaction contract
  already reduces the generic case to one row; an index-based read re-derives
  what "last row" gives and stays wrong for any arch that returns all rows
  without flags.