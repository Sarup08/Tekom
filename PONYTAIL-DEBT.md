# PONYTAIL-DEBT.md — deliberate-shortcut ledger

Scanned 2026-12-12 (`/ponytail-debt`): 21 code markers + 3 doc references.
Convention: `ponytail: <ceiling>, <upgrade path>` — a marker with no trigger is
the rot risk. Resolution tracked in `.plan.md` (goal: resolve all markers).
Line format: `<file>:<line>, <what>. ceiling: <limit>. upgrade: <trigger>.`

Two assessment corrections from the orient pass (evidence in each row):
the Q6_0 marker is **not** a correctness debt (proprietary enum, unreachable
from real files), and the single-stream cluster **is** a default-reachable
latent bug (upgraded from doc debt).

## Runtime / executors

- `include/tekom/runtime/transformer_executor.h:376`, spec-rollback snapshot
  copies full SSM state (~60 MB/round for qwen4-35B) even on full acceptance.
  ceiling: O(full state)/round. upgrade: per-layer lazy snapshots.
  Status: **resolved 2026-12-12** (Phase 4 — vague trigger tightened to
  "if MTP-round profiling ever shows the snapshot copy hot").
- `include/tekom/runtime/transformer_executor.h:881`, SSM state is
  executor-global per layer (no sequence dimension). ceiling: single-stream —
  concurrent requests share state. upgrade: none named. **no-trigger**.
  **Upgraded to latent bug, default-reachable**: `parallel = 4` is the server
  default (`server.h:252`) and the `max_active = 1` clamp is inkling-only
  (`llama_context.cpp:1458`); ADR 0016's Context documents both corruption
  modes (interleaving; silent prefill-wipe) for exactly this state shape, and
  SSM/LinearLa/KDA/Qwen35Recr/shortconv have it with no clamp and no guard.
  Status: **resolved 2026-12-12** (ADR 0018 — the deferral was reversed the
  same day by user decision: per-slot state for all five families,
  `[layer][slot]` containers + `batch_rows_by_slot` grouping with a loud OOB
  throw + per-group pos-0 reset; concurrent streams no longer share state).
- `src/runtime/executor_recurrent.cpp:73`, same single-stream ceiling marked
  at the execute_ssm site (`:327` notes it again for LinearLa). ceiling:
  single-stream. upgrade: none. **no-trigger**. Status: **resolved 2026-12-12**
  (markers removed with the per-slot rewrite — ADR 0018).
- `src/runtime/executor_attention.cpp:653`, B×KV staging memcpys per layer.
  ceiling: per-slot staging copy. upgrade: one varlen flash-attention kernel.
  Status: **resolved 2026-12-12** (Phase 4 — trigger tightened to "concurrent
  slots exceed ~4 or the staging memcpy shows up in a profile").
- `src/runtime/executor_ffn.cpp:141`, one backend round-trip per row. ceiling:
  per-row dispatch. upgrade: batched multi-row kernel. Status: **resolved
  2026-12-12** (Phase 4 — trigger tightened to "dispatch count dominates
  prefill in a profile").
- `src/runtime/qsa_selection.cpp:83`, full per-token host sort of visible
  pools. ceiling: O(T·P log P) host-side, fine at smoke/decode scale. upgrade:
  fused top-k like the reference; trigger: "revisit if a long-context smoke
  ever runs QSA". Status: healthy — leave.

## Backends

- `src/backend/metal/metal_backend.mm:87`, linear scan over scope wraps.
  ceiling: O(few dozen) comparisons/dispatch — **structural bound, not
  deferred debt**; marker misapplied. Status: **resolved 2026-12-12**
  (Phase 3 — prefix dropped, prose kept).
- `src/backend/metal/metal_backend.mm:111`, wrap_buffer exact-base lookup
  only. ceiling: sub-range pointers alias the parent via noCopy. upgrade:
  offset-aware lookup; trigger: "add it if a dispatch ever passes sub-ranges"
  (none do today). Status: healthy — leave.
- `src/backend/metal/metal_shaders.mm:217`, kv_dequant re-reads block scale
  per element (3 passes). ceiling: redundant scale reads. upgrade: hoist per
  block; trigger: "if a profiler shows a KV-dequant regression". Status:
  healthy — leave.
- `include/tekom/backend/cpu/cpu_backend.h:926`, GEMV dequant re-reads block
  scale per element. ceiling: same redundant-read pattern, CPU side. upgrade:
  hoist per block; trigger: "if a profiler shows a GEMV regression". Status:
  healthy — leave.

## Quant

- `src/core/quantization.cpp:88`, 1-byte block scale. ceiling: block_max
  capped at 7.0, silently wrong for larger ranges. upgrade: f16 scale;
  trigger: weights whose range exceeds normalized. Status: healthy — leave.
- `src/core/quant_block.cpp:289`, Q6_0 dequant uses tekom's 4-bit packing
  (18B/32). **Reclassified — not a debt**: enum 105 is tekom-proprietary and
  isolated from real GGUF types ("never collide with real types",
  `gguf_parser.h:116-117`; `types.h:147`; core README:152-153; ADR 0001:80),
  so a real file can never reach this decoder. The comment is a naming
  clarification ("not the classic 6-bit Q6_0"). Initial "highest rot risk"
  rating retracted. Status: **resolved 2026-12-12** (Phase 3 — prefix
  dropped; prose now records the enum isolation so nobody "fixes" it
  into a real Q6_0 later).
- `src/core/turbo_quant.cpp:107`, per-row heap buffer in turbo_encode.
  ceiling: one alloc/row. upgrade: scratch out-param; trigger: "if profiling
  shows the alloc". Status: healthy — leave.

## Tests

- `tests/runtime/test_quant_e2e.cpp:77`, synthetic byte generator constrained
  to 0..62 so scale fields stay finite. Fixture rationale, not deferred debt;
  no upgrade path. Status: **resolved 2026-12-12** (Phase 3 — prefix dropped,
  rationale kept).
- `tests/model/test_{qwen4,lfm2,gemma4,inkling,real_gguf,granite_hybrid,qwen35}_smoke.cpp`
  (7 copies, bodies md5-identical), one-shot memory snapshot instead of a live
  watcher before model load. ceiling: snapshot only — no monitoring during the
  load. **no-trigger ×7**. Status: **resolved 2026-12-12** (Phase 2 — hoisted
  to `include/tekom/test/test_common.h` as one `inline` canonical copy with a
  real trigger; the 7 local defs and their now-orphaned Apple include blocks
  deleted, call sites unchanged).
  Observation (not markers, not acted on — outside the approved scope):
  `test_bert_encoder.cpp` (1 GiB flat threshold) and
  `test_deepseek_mla_smoke.cpp` (`enough_memory_to_load_m6()`, 12 GiB flat)
  carry deliberately per-model-sized variants of the same measurement body —
  3 copies of the measure code remain in total; a shared measurement helper
  is the optional follow-up if a fourth appears.

## Model

- `src/model/llama_context.cpp:52`, KV pool SSD tiering (ADR 0020) — the
  `fstatvfs` headroom guard is creation-time only. ceiling: a disk filling
  mid-run still SIGBUSes on writeback (uncatchable). upgrade: Phase-2
  Splash-style admission/quota + write budget (machinery list folded into
  the plan file). Status: **open** (Phase-1 by design — the marker names
  the ceiling and its upgrade path).
- `src/model/llama_context.cpp:308`, hot-tier enforcement (ADR 0022) — a
  full O(pool_blocks) candidate scan per enforcing call. ceiling: the scan
  runs only while over budget (self-limiting), so cost is bounded; a stable
  QSA selection never enforces at all. upgrade: a (stamp, block) heap if
  enforcement ever shows in a profile. Status: **open by design**.
- `src/model/llama_context.cpp:349`, hot-tier madvise ranges (ADR 0022) —
  page-align-outward bleeds across block boundaries (block strides aren't
  page multiples). ceiling: a demote can spuriously cold one hot neighbour
  (cost = one refault; hints are advisory). upgrade: page-aligned block
  layout (Splash's 4 KiB pages, MFlashKV) — not worth re-laying-out pools
  for hints. Status: **open by design**.

## Doc references (not separate debt)

- `docs/subsystems/runtime/README.md:173,205,237` — restate the single-stream
  ceiling for Mamba2 / LinearLa / KDA, no upgrade paths. **resolved
  2026-12-12** (ADR 0018 landed — all three restate the per-slot state; the
  shortconv + inkling sections updated in the same pass).

## Tally

21 markers → **10 remaining** after the 2026-12-12 cleanup pass + the
single-stream resolution (ADR 0018, same day): 6 healthy (unchanged),
3 with tightened measurable triggers (Phase 4), 1 canonical memory gate in
`test_common.h` (Phase 2 — now triggered, replacing the 7 untriggered
copies). 3 reclassified as non-debt (Phase 3, prefixes dropped). The 2
deferred single-stream markers + their 3 doc refs are RESOLVED by ADR 0018
(per-slot recurrent state — concurrent streams no longer share state).
+1 added 2026-12-13 (ADR 0020: the KV-pool creation-time statvfs ceiling,
open by design) +2 added 2026-12-13 (ADR 0022: the hot-tier enforcement
scan + the madvise page-boundary bleed, both open by design) → **13
remaining**.