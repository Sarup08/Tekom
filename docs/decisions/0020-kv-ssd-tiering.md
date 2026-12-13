# 0020. SSD-backed tiered KV cache (Phase 1: file-backed pools)

**Status:** Accepted
**Date:** 2026-12-13
**Deciders:** Sarup (request + scope lock), Claude (implementation)

## Context

tekom runs on a 48 GiB workstation shared with a co-tenant serving the same
Qwen4-35B class models at huge contexts; long-context KV is the next memory
wall (the 11 GiB PLE engram already lives on disk via borrowed mmap, ADR
0010 — RSS 6.3 vs ~20 GiB, bit-identical). MiniMax's **MFlashKV** (arXiv
2612.09588, open-sourced 2026-12-07) validates the shape of the fix: page-
aligned KV blocks on SSD, an index kept hot in memory, one read per miss,
and HBM-level throughput at ~1% of HBM's $/GB. The co-tenant engine
(Splash, `reference/splash`) is the production-scale reference: its disk
tier (Full/Index pages, 32 SSD readers, hot block cache, per-request
admission, quota, write budget, CRC-32C persistent slots, F_NOCACHE) is
~2,500+ lines of explicit I/O + policy because 1M-context production needs
controlled quota and endurance.

**User-locked decisions (2026-12-12):**
1. **Scope: pressure-activated, all models.** The mechanism is on by default
   and activates when the KV working set exceeds RAM; short-context models
   see zero behavior change.
2. **I/O: phased.** Phase 1 = file-backed pool (mmap; the OS page cache IS
   the hot/cold manager — zero LRU code, zero I/O code). Phase 2 (explicit
   budget + batched async prefetch — the paper's window) is gated on
   Phase-1 measurements.

**What does not transfer:** the trained 2-layer lookahead (model-side
co-design; tekom runs off-the-shelf GGUFs) and RDMA-NVMe GPU-driven
transport (no macOS equivalent). **What does:** page-aligned block layout
(tekom already has 16-token blocks), hot/cold hierarchy, pressure-activated
tiering. MFlashKV keeps the compressed *index* in HBM and *KV* on SSD;
tekom Phase 1 mirrors that split exactly — the QSA kpool, SSM/PLE/HC states
and the engram stay memory-resident (or already disk); only the KV view
pools become file-backed.

**Correctness bar:** byte-identical outputs vs the RAM-pool path (same bits,
different storage location).

## Decision

Phase 1 swaps the KV view's pool backing at the allocation site, nothing
else:

1. **`kv_pool_storage`** (llama_context.h/.cpp) — a drop-in replacement for
   the two `std::vector<uint8_t>` pools with the same surface the view
   uses (`resize`/`assign`/`data`/`size`/`begin`/`end`). RAM mode keeps the
   vector byte-for-byte (the oracle); file mode is an
   `mmap(MAP_SHARED, PROT_READ|PROT_WRITE)` of an **unlink-at-open temp
   file** (`tekom-kv-<pid>-<n>.tmp` in the target dir, `O_CREAT|O_EXCL`,
   `0600`, unlinked immediately — no directory entry, no cleanup code, no
   stale files; macOS has no O_TMPFILE, so open+unlink is the equivalent;
   blocks are freed at the last close). The mapping mirrors the pool layout
   byte-for-byte, so **every consumer is unchanged**: staging copies
   (`raw_key_row`), the Metal `paged_attention_v2` no-copy wrap, rollback,
   defrag, snapshots.
2. **Pressure activation is emergent, zero code.** MAP_SHARED writes land
   in page-cache pages the kernel writes back to the file — that writeback
   *is* the cold tier; re-fault reads it back from SSD. The page cache keeps
   everything hot while RAM allows; under pressure it evicts cold pages.
   No threshold, no planner. MAP_PRIVATE would COW to anonymous pages
   (swap-only eviction) and defeat the tier — rejected.
3. **Lazy growth preserved (F4/F6 precedent).** The file is created at view
   construction (3 syscalls) but the mapping materializes on first growth;
   growth is geometric (`new_cap = max(page_round(n), 2×cap)`) by
   `ftruncate` + remap **on the same fd** — the page cache preserves the
   data, so growth is **copy-free** (no new-larger-mmap + copy as a fresh
   file would need). The mapping length never exceeds the file size
   (touching pages beyond EOF would SIGBUS). Exception-safe ordering:
   ftruncate → mmap new → munmap old (a failed mmap leaves the old mapping
   intact). Untouched slots cost zero RAM and zero disk blocks (sparse).
4. **Knob: `TEKOM_KV_STORAGE`** (read per view construction; precedent
   `is_zero_copy_enabled`): unset or `file` → file-backed in `$TMPDIR`;
   `<dir>` → file-backed there; `ram` → the historical RAM vector (the
   byte-identity oracle and the opt-out). No `--kv-storage` server flag in
   Phase 1 (the env var reaches the server via process env; TEKOM_QSA_GATHER
   precedent). `pool_file_backed()` exposes the mode (test seam + harness).
5. **SIGBUS guard (creation-time half):** `fstatvfs(target)` at file
   creation — below a 256 MiB "effectively full" floor, or any open/
   ftruncate/mmap failure → loud `std::runtime_error` with the numbers and
   the opt-out hint, thrown from view construction (the context ctor
   propagates; the server fails startup or the request 500s — not a
   mid-decode crash).
6. **No `msync`/`fsync`.** The file is ephemeral; the page cache is the
   only copy; KV dies with the process and is regenerable by re-prefill.
   Not a gap — a property.
7. **Scope limit:** the KV view's k/v pools only. QSA kpool, SSM/PLE/HC
   states, engram, weights: untouched.

### Ceilings (deliberate, Phase 2)

- The headroom guard is creation-time best-effort: a disk filling **mid-
  run** can still SIGBUS on writeback (uncatchable). The fix is Splash-
  style admission/quota + a write budget (its machinery list, folded into
  the Phase-2 design input in the plan file).
- Co-tenant page-cache churn can evict hot KV (the page cache is
  system-wide): fault-in latency, never corruption. Phase 2's explicit hot
  pool insulates against it.
- No explicit hot-tier budget or prefetch window — the paper's trained
  lookahead has no off-the-shelf-GGUF equivalent; Phase 2's prefetch hook
  is the executor's per-layer staging point (the fetch set for a token is
  known before the kernel launches, dense or sparse).
- Per-block strides are not forced to 4 KiB alignment: typical geometries
  (qwen4 GQA fp32: 4 KiB/token/layer) are page-aligned anyway; a straddle
  costs at most one partial page of read amplification at block boundaries.
- ASan cannot poison mmap'd memory (no redzones); the F6 host-side loud OOB
  setters remain the bounds guard in file mode.

## Consequences

- Long-context KV no longer competes head-on with RAM: cold KV lives on
  the boot NVMe and faults back on demand. Expected win: RSS drops under
  pressure (file pages are clean-after-writeback and evictable without
  swap); untouched pool capacity costs nothing.
- Outputs are byte-identical to the RAM path (pinned, below). The whole
  pre-existing suite now exercises the file-backed path by default; the
  `ram` lane reproduces the old behavior exactly.
- Short runs pay ~3 syscalls per view (open+unlink+statvfs) and nothing
  else; short-context behavior is unchanged (pages stay hot in the cache).
- New failure mode at the trust boundary: an unwritable/full `$TMPDIR`
  throws at context construction instead of silently degrading.
- Test-suite wall time: 99 tests, 62s file-backed vs 28s RAM (small pools;
  the delta is file creation + writeback of test-sized pools).

### Phase-2 gate (measured — `.tmp/kv_tier_ab/kv_tier_ab.cpp`, 2026-12-13)

48 GiB machine under a live co-tenant; two runs agree within noise; watcher
clean. Phase 1 = synthetic 4-layer CPU model, prefill 4096 + decode 2048
(~24 MiB hot pool). Phase 2 = 1 GiB/pool materialized through the view API
(2 GiB total KV).

| Metric | file-backed | RAM | Read |
|---|---|---|---|
| Decode tok/s (hot, ctx≈6K) | 26 (79.1s) | 26 (78.8s) | **1.004×** — no measurable inline-fault stall |
| Prefill tok/s | 512 (8.0s) | 532 (7.7s) | file ~4% slower (pool creation + faults on a small pool) |
| Decode major faults | **1024** (16 MiB SSD read-back) | 0 | the tier ACTIVATED under co-tenant pressure mid-run; ~0.9 ms/fault amortizes to <1% of decode |
| Decode minor faults | 43k | 101k | anonymous zero-fill double-faults cost more than file faults |
| 2 GiB write | **1.26s (1.58 GiB/s)** | 6.16s (0.32 GiB/s) | file 4.9× faster (no kernel anonymous zeroing, no vector-copy on growth) |
| 2 GiB read | 1.72s (1.16 GiB/s) | 1.74s (1.15 GiB/s) | equal (both cache-resident at read time) |
| RSS for 2 GiB KV | **1.0–2.0 GiB, evictable** (clean page cache) | **3.9 GiB, sticky** (anonymous) | the tiering win: file pages yield under pressure without swap |
| Suite wall time (99 tests) | 62s | 28s | file creation + writeback of test-sized pools |

**Gate verdict: Phase 1 stays the default; Phase 2 remains measurement-gated
and narrower than the paper's.** Hot-path decode shows no stall beyond noise,
and eviction + fault-in under real pressure is nearly free on this NVMe. What
remains unmeasured (and is Phase 2's real job): controlled multi-GiB eviction
curves on a quiet machine — the mechanism is proven here (live major faults +
the spike), but a deliberate over-RAM working set needs a dedicated machine
state, so it defers to the first real long-context run. Also deferred: the
4 KiB-aligned block layout and QSA-kpool tiering (only pay off at scales this
harness can't safely create).

## Alternatives

- **Splash-style explicit engine** (slot files, reader pool, hot block
  cache, admission, quota, CRC-32C): the Phase-2 north star, rejected for
  Phase 1 — ~2,500+ lines of I/O + policy before the first byte of value,
  and the page cache already implements 90% of it for free. Splash
  deliberately bypasses the OS cache (F_NOCACHE) because production needs
  write control; tekom Phase 1 wants the opposite (let the OS manage).
- **MAP_PRIVATE COW pool**: rejected — eviction becomes swap-only (dirty
  anonymous pages), which is the pressure this feature exists to remove.
- **Explicit LRU planner in Phase 1**: rejected by user decision #2 —
  measurements gate it.
- **Quantized KV formats (NVFP4/INT8, as Splash stores)**: flagged
  orthogonal and possibly the bigger lever (4–8× smaller pools than fp32);
  out of scope here, composes with either phase.
- **Tiering the engram/kpool too**: out of scope — the engram is already
  disk (ADR 0010); the QSA kpool is small and selection-critical (MFlashKV
  keeps the index hot exactly like this).

## Verification

(PENDING final lanes — see below for what is already pinned.)

- `tests/model/test_kv_tiering.cpp` (3 tests): pool-content byte-identity
  across the full mutation surface (growth, store/load, free zero-fill,
  rollback holes, refcounts, defrag, clear, q8_0 re-layout + quantized
  store); the pinned block behaviors (grown-freeable, exhaustion, refcount,
  rollback+self-heal, cache-type guards) on the file-backed path;
  SyntheticModel executor decode logits exact-equality. RED pre-implementation
  (single compile error: the `pool_file_backed` seam).
- Spike (`.tmp/kv_mmap_spike/`): `newBufferWithBytesNoCopy` accepts a
  writable MAP_SHARED temp-file mmap on Apple Silicon; CPU→GPU and
  GPU→mapping coherence; ftruncate+remap preserves data copy-free;
  160 GiB reservation works.
- Full suite 99/99 file-backed (default) AND 99/99 `TEKOM_KV_STORAGE=ram`.
- `runtime_test_metal_transformer` 2/2 (CPU parity 1.19e-07).
- Recurrent-family smokes (file-backed): lfm2/qwen35/granite PASS
  (watcher-clean); qwen4 PASS unwatched (standing waiver, pin holds);
  inkling PASS on re-run under the watcher (its first attempt was a
  watcher floor-kill from co-tenant pressure during weight load — the KV
  pools were near-empty at that point; not tiering).
- Sanitizer lanes (file-backed default): ASan+UBSan **98/98**, TSan
  **96/96**, leaks **clean** (`scripts/sanitize_check.sh`; the lanes'
  documented exclusions apply). ASan cannot poison mmap'd memory (no
  redzones) — the F6 host-side loud OOB setters remain the bounds guard
  in file mode.