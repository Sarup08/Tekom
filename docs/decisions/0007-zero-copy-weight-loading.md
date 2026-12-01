# ADR 0007: zero-copy weight loading (opt-in) — borrowed slices into a live mmap

**Status:** Accepted
**Date:** 2026-12-01
**Deciders:** tekom

## Context

The eager path in `GgufParser::parse` copies every quantized tensor's raw bytes
into a fresh `std::vector<uint8_t>` at parse time — ~one file-size worth of
anonymous host RAM (7.5 GB for the Inkling-2 GGUF, 3.03 GB for the gemma-4-E2B
GGUF), plus the file-backed mmap itself. On a memory-constrained machine this
alone trips the 10%-available floor in `scripts/memory_watcher.sh` (and in the
smoke tests' own snapshot gates) — e.g. the Inkling-2 smoke (7.5 GB model,
~4 GiB available here) died during parse before any weights could be uploaded.

## Decision

1. **`RawBytes`** (`include/tekom/ir/raw_bytes.h`) — a small value type shared
   by the parser IR graph, `llama_tensor_info`, and the WeightDispatcher,
   with two backing modes:
   - *owned* (eager, default): bytes in a `std::vector<uint8_t>` — the
     pre-existing representation, kept byte-identical.
   - *borrowed* (zero-copy): a `const uint8_t*` into a live mmap +
     `shared_ptr<void> owner` keeping it alive.
   The parser, model, dispatcher, and tests all read `.data()`/`.size()` —
   consumers are unchanged.

2. **Opt-in, default stays eager.** `GgufParser::parse(path, zero_copy=false)` /
   `parse_shards(path, zero_copy=false)`; `llama_model_config.zero_copy`
   (default false), env `TEKOM_ZERO_COPY_WEIGHTS=1` (or `true`), and the server
   flag `--zero-copy` — all three reach the same `parse_shards` call and
   compose (config wins, env as fallback). The eager path produces bit-identical
   tensors to before (verified: default-mode ctest 91/91 non-smoke, identical
   `raw_bytes` sums eager vs zero-copy).

3. **FP32-resident tensors stay eager in both modes** (they are small — norms,
   biases — and are dequantized/materialized at parse time regardless of mode).
   Only the quantized raw bytes borrow.

4. **No tensor-by-tensor lazy streaming.** A device upload remains an explicit
   full copy (the executor dequantizes from the borrowed slice at upload time);
   zero-copy removes the *parse-time* host copy, not the device upload.

## Consequences

**Positive**
- Peak host RAM during parse drops ~17x on gemma-4-E2B-it (3.03 GB raw, 601
  tensors): ~6.4 GB eager → ~0.36 GB zero-copy (measured, `.tmp/rss_probe`).
- The Inkling-2 smoke's parse completes fully under zero-copy on this machine
  (was killed at parse); the remaining kill is in the upload stage, where the
  device-host copies still need ~4 GiB and the machine has ~3–4 GiB — reported
  honestly, not hidden by the change.

**Negative / accepted risks**
- Borrowed slices keep the mmap alive for the lifetime of the IR graph / model —
  the eager path frees the mapping when `parse` returns. `llama_model::free()`
  drops the references (the mmap is then unmapped).
- The `RawBytes` type touches the IR graph, the model, and the parser in one
  commit — a moderate refactor, but it is mechanical and the eager default keeps
  every existing behavior bit-identical.

## Alternatives considered
- **Lazy per-tensor streaming (device upload on demand)** — rejected for this
  pass: it is a real executor change (load-time vs run-time dequant) and the
  eager path already handles it; zero-copy only removes the parse-time copy.
- **Keep `std::vector<uint8_t>` everywhere and just skip the `assign`** — rejected:
  the copy is what makes the eager path safe (the mmap may be dropped before the
  tensor is consumed elsewhere); a borrowed pointer with no owner would be a
  dangling-pointer bug.
- **mmap-or-dequant at load, no sharing** — rejected: the parse-time copy of
  7.5 GB is exactly the bottleneck being removed.
