# 0022. KV hot-tier residency (Phase 2, bounded)

**Status:** Accepted
**Date:** 2026-12-13
**Deciders:** Sarup (request — "do those 2 as well", the recorded gated
follow-up), Claude (implementation)

## Context

ADR 0020 Phase 1 made the KV pools file-backed and let the OS page cache be
the emergent hot/cold manager — measured: decode 1.004× hot, but 1024 major
faults under live co-tenant pressure (churn evicting hot KV pages costs a
fault-in each on re-read). The recorded Phase-2 upgrade was "explicit
budget + prefetch" — bounded here to what the fetch structure can actually
exploit, with the ~2,500-line Splash engine (F_NOCACHE explicit slots, 32
SSD readers, hot block cache, admission/quota) staying the north star.

The decisive structural fact: **dense decode's fetch set is everything** —
every block is read every step, so there is nothing selective to prefetch
or demote (the page cache is already optimal there; faking an LRU over a
uniformly-hot set is pure churn). The one place a fetch set is a strict
subset of the pool is **QSA sparse-gather decode** (qwen4): the selection
indices (`sel_idxs`) are known host-side before the gather loop runs.

## Decision

An opt-in, advisory-only hot tier for the QSA-gather path:

- **Knob** `TEKOM_KV_HOT_BUDGET` (bytes). Unset / 0 / unparseable = off =
  Phase-1 behavior (default). Parsed once per view construction. File-backed
  pools only — RAM mode is a no-op (no page cache to steer).
- **`llama_kv_cache_view::mark_fetched(slot, positions, n)`** — the single
  entry point. Per block: a uint32 fetch stamp (monotonic call counter) and
  a state (unknown / hot / cold):
  - *unknown|cold → hot*: `madvise(MADV_WILLNEED)` over the block's page
    range — prefetch before the kernel reads it — and account
    `hot_bytes_`/`hot_blocks_`.
  - *Enforcement* (only while `hot_bytes_ > budget`, so self-limiting):
    scan hot blocks stamped before the current call, `nth_element` by stamp,
    demote the oldest down to `budget / per_block`. Blocks fetched in the
    current call are never demoted — a live fetch set is protected; a budget
    below one fetch set is a misconfiguration and the excess simply stays
    resident.
- **Platform fork, resolved by evidence**: macOS has **no `MADV_COLD`** (and
  no `posix_fadvise` at all — zero SDK hits). Demote is therefore
  `#ifdef MADV_COLD` (Linux: write back + demote, mapping intact) `#else
  MADV_DONTNEED` (XNU: invalidate this mapping's pages after writeback).
  Spike-verified on XNU (`.tmp/kv_madvise_spike`, PASS): MADV_DONTNEED on a
  file-backed MAP_SHARED mapping is **data-safe** — mapping read-back, file
  on disk (separate fd), and untouched neighbours all intact after the
  advise; write-after-advise coherent in both views; stable across 8
  cycles; mincore residency actually drops (256→64 of 256 pages). This
  matters because the KV file is the ONLY copy of dirty data (no msync by
  design — ADR 0020); a hint that discarded without writeback would be
  catastrophic. Anonymous MADV_DONTNEED zero-fills, but this path only ever
  runs file-backed.
- **Executor hook**: the QSA-gather path only (inside the `aligned` branch,
  before the gather loop) — one gated call per layer-pass, O(n_sel). That
  path is single-stream by construction (QSA multi-slot throws loudly), so
  no synchronization is needed.
- **State upkeep**: `free_block` drops a freed block's hot state (recycled
  blocks must not carry accounting); `clear()`/`defrag()` reset all tracking
  (defrag MOVES blocks — every index goes stale).
- **Advisory invariant**: madvise never changes pool content or outputs —
  pinned by test (bit-identical store/load round-trips) and at harness
  scale (checksum identity, knob off vs on).

## Consequences

- Default off = zero behavior change; the suite passes identically both
  storage modes with the knob unset.
- QSA decode under co-tenant pressure: the fetch set is prefetched before
  the kernel reads it, and the stale tail is demoted (smaller footprint for
  the co-tenant to churn against, and re-selected blocks come back warm).
  Measured: see Verification.
- Dense decode/prefill: unchanged, by design — documented, not faked.
- macOS demote invalidates the mapping (heavier than Linux's COLD):
  re-access faults, which is the point of demotion. Block strides are not
  page multiples, so a hint can bleed into a neighbour's edge pages (a
  demote may spuriously cold one hot neighbour; cost = one refault). A
  page-aligned block layout (Splash's 4 KiB pages, MFlashKV's page-aligned
  KV) would remove the bleed — recorded, not worth re-laying-out pools for
  hints.
- Enforcement's candidate scan is O(pool_blocks) per enforcing call (a
  `ponytail:` marker names the (stamp, block) heap as the upgrade path);
  it runs only while over budget.
- Not built (recorded): Splash-style admission/quota; async batched
  prefetch (WILLNEED is kernel-side readahead behind a synchronous call);
  in-kernel NVFP4 dequant (ADR 0021); controlled multi-GiB eviction curves
  (deferred to the first real long-context run, per ADR 0020).

## Alternatives

- **Splash parity** (F_NOCACHE explicit slots + hot block cache + quotas +
  write budget): the production reference, ~2,500+ lines of explicit I/O +
  policy. North star; not this increment.
- **`posix_fadvise(POSIX_FADV_DONTNEED)`**: does not exist on macOS (SDK
  grep: zero hits for `posix_fadvise`/`POSIX_FADV_*`).
- **`MADV_DONTNEED` unconditionally** (no `#ifdef`): works on both
  platforms, but loses Linux's strictly lighter MADV_COLD (demote without
  invalidating the mapping — no refault when the page cache still holds the
  page).
- **Generic LRU marking at every fetch site** (staging scan + Metal fast
  path): dense fetch sets are uniform → stamps carry no signal, only
  syscall overhead and thrash risk. The QSA-gather path is the only site
  where marking means something.
- **Anonymous-buffer churn as the gate primitive**: dirty anonymous pages
  reclaim via swap (storm risk on a shared box), and self-inflicted churn
  only evicts file pages when the machine is ALREADY pressured — so the
  harness gate is checksum identity + overhead (deterministic) with majflt
  reported opportunistically, not as a hard pass criterion.

## Verification

- `tests/runtime/test_kv_hot_tier.cpp` 3/3: state machine (first fetch
  hot, idempotent re-fetch, over-budget demotion of the oldest, protected
  current fetch set, re-heat, out-of-range inputs skipped); advisory-only
  (store→mark→load bit-identical); default-off no-op. RAM lane skips the
  state machine (file-backed by design — printed SKIP, not a silent pass).
- Suite **101/101** file-backed default + **101/101** `TEKOM_KV_STORAGE=ram`.
- Spike `.tmp/kv_madvise_spike` PASS — XNU MADV_DONTNEED data-safety
  (the platform-fork evidence above).
- Harness `.tmp/kv_tier_ab` Phase 3 (2 GiB pool, 512-position selective
  fetch × 64 steps, 512 MiB churn/step, knob off vs on): **HARNESS OK** —
  checksum identical (`d2af4806…` both runs; the advisory invariant holds at
  scale). Mechanism overhead: fetch 0.160s → 0.254s (~1.5 ms/step in this
  adversarial pattern, which demotes 256 blocks AND re-heats a chunk of them
  every step; a stable QSA selection marks once and re-heats rarely). Fault
  signature: minflt 11,933 → 54,735 — the macOS DONTNEED demote invalidates
  the mapping, converting page-cache hits into (cheap) minor faults; this is
  the documented Linux-COLD tradeoff. majflt 0 → 0: no eviction pressure in
  this run window (the co-tenant was quiet) — the insulation BENEFIT
  (fewer major faults under churn) is therefore unproven here and stays with
  the deferred eviction-curve follow-up. Phases 1–2 re-confirmed on the same
  tree: decode 1.027× file-vs-ram hot, 2 GiB write 4.7× faster file-backed,
  RSS +1025 MiB evictable vs +4080 MiB sticky.
- Lanes on this tree: ASan+UBSan **100/100**, TSan **98/98** (the suite
  minus smokes, the codegen-sensitive rope_backend/IQ3-gemv pins, and the
  asan-named targets the TSan lane does not register), `leaks` lane
  **all clean**. The hot-tier test runs under both sanitizers with the knob
  ON — the state machine and the madvise path are sanitizer-exercised.