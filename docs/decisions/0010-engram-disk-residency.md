# ADR 0010: Engram disk residency — borrowed mmap for gather-only tensors

**Status:** Accepted
**Date:** 2026-12-05
**Deciders:** tekom + user ("do engram true disk residency")

## Context

ADR 0007's zero-copy parse borrows the file's bytes (`RawBytes::borrowed` +
the `owner` mmap handle), but `WeightDispatcher::load_single_weight` still
memcpy'd EVERY raw tensor into a device buffer. On the CPU backend "device"
is a malloc'd host buffer, so qwen4's 11 GiB `per_layer_token_embd` (the PLE
engram) was materialized anyway: a real-model smoke run occupied ~20 GiB of
address space, drove 19 GiB of swap on a 48 GiB box that already hosts a
co-resident inference server (~36 GiB wired), and spent ~40 s uploading —
while the table's actual read pattern is a few random rows (16 heads × 128
values per token, one PLE layer) per forward.

The engram is **gather-only**: its sole consumers are `dequant_rows` calls
(qwen4 `execute_qwen4_layer` PLE, gemma4 `compute_gemma4_ple`), which dequant
the gathered rows host-side. It is never GEMM'd, never GEMV'd, never scanned.

## Decision

Name-based disk residency in `load_single_weight`: under a zero-copy parse
(`raw_data.borrowed != nullptr`), `per_layer_token_embd` skips
allocate+memcpy entirely. `raw_gpu_tensor` wraps the borrowed mmap bytes in
a `Buffer` with a **null allocator** (`~Buffer` frees only when an allocator
is set), and the dispatcher keeps the file's `owner` shared_ptr in
`borrowed_owners_` (cleared in `unload_weights`) so the mapping outlives
`release_tensor`. Eager parses (no borrowed bytes) fall back to the upload
copy — byte-identical behavior, documented in the placement rule.

Why name-based, not size-based: the qualifying property is "read only
row-by-row", which no metadata expresses. Hot weights are re-read densely
every step and must stay resident; a size threshold would misclassify them
(`token_embd` is 2 GiB and hot; a future large hot tensor would be too).
One name, one comment, explicit.

## Consequences

Measured on the qwen4-35B UD-IQ1_S real-model run (this box, co-resident
server, unwatched by user directive):

- Peak RSS **6.3 GiB** (vs a ~20 GiB footprint before); swap used **2.7 GiB**
  vs 19 GiB — the swap file itself shrank 20 GiB → 4 GiB.
- Weight upload **16 s** vs ~40 s; total run **420 s** vs ~490 s.
- **Continuations bit-identical** to the pinned, upstream-verified output
  (same bytes → same dequant): a pure residency change, zero numeric effect.
- Suite 95/95 (`ctest -E smoke`); the server's `--zero-copy`/env path and
  gemma4's engram gather inherit the behavior automatically (same name).

Ceilings:

- Decode throughput is unchanged on this box (~18 s/token): the ACTIVE 9 GiB
  weight set still swaps under the co-resident server. Residency removes the
  engram thrash, not the active set — a machine with ~10 GiB free runs it
  resident.
- Page-cache eviction puts disk latency on the gather path; there is no
  prefetch/readahead policy (fine at smoke scale — revisit for production
  long-context serving).
- `total_memory_bytes()` still counts the borrowed bytes (no callers today).
- A future gather-only tensor must be added to the name check (one line).

## Alternatives considered

- **Size-threshold auto-residency** — misclassifies densely re-read weights
  (kills decode perf); the criterion is access pattern, not size.
- **Per-tensor residency policy in graph/meta** — over-engineering for one
  tensor; revisit if a second gather-only tensor appears.
- **madvise/mmap tuning (MADV_COLD/WILLNEED, readahead)** — the OS page cache
  already provides the mechanism; tuning is a perf knob, not a residency
  design.
- **Borrowing for ALL CPU tensors** — hot weights are re-read across the full
  9 GiB every step; borrowing them would page-fault the whole model per token.