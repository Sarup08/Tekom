# Core Subsystem

The core subsystem holds the platform-independent building blocks that the rest
of tekom is built on: a memory-management layer, a reverse-mode autograd engine,
quantization utilities, an inference scheduler, and observability primitives. It
depends on `tekom/core` types (`Tensor`, `Buffer`, `Shape`, `DType`,
`DeviceType`, `IMemoryAllocator`) and on the backend interface, but it does not
know about any specific device.

## Where the code lives

| File | Role |
| --- | --- |
| `src/core/memory_planner.cpp` | `MemoryPlanner` — scratch buffers, lifetime-based buffer reuse, staging buffers. |
| `src/core/gradient_tape.cpp` | `GradientTape` — reverse-mode autograd for a fixed set of ops. |
| `src/core/quantization.cpp` | `quantize_tensor` / `dequantize_tensor` — BF16 / INT8 / INT4. |
| `src/core/quant_block.cpp` | `quant_layout` / `dequant_element` / `can_dequant` — per-block GGUF quant byte geometry + decode, shared by the parser and the CPU GEMV kernel (`bf16_to_float` / `f16_to_float` are inline in `quant_block.h`). |
| `src/core/batching.cpp` | `ContinuousBatchScheduler` — priority batch queue. |
| `src/core/observability.mm` | `Metrics`, `TraceSpan`/`TraceCollector`, `GPUProfiler` (Objective-C++, CUDA/Metal timing). |
| `src/core/log.cpp` | Link glue for the header-only logging macros in `log.h`. |
| `include/tekom/core/*.h` | Public declarations for the above. |

## Build

Core is part of the `tekom` static library and is always compiled. The only
platform-specific file is `observability.mm` (Objective-C++); it pulls in
`cuda_runtime.h` under `HAVE_CUDA` and `<Metal/Metal.h>` under `HAVE_METAL`, and
falls back to wall-clock timing otherwise. `log.cpp` exists purely so the header-
only `log.h` has a `.cpp` to link.

## Architecture

Core is a set of cooperating utilities rather than a pipeline. Its two "heavy"
components — `MemoryPlanner` and `GradientTape` — operate directly on `Buffer`s
and `Tensor`s allocated through the backend's `IMemoryAllocator`.

### 1. `MemoryPlanner`

Manages device memory in three ways:

- **Scratch buffers** — pre-allocated, reusable workspaces for common compute
  patterns (`ScratchType::GEMV`, `FLASH_ATTENTION`, `ROPE`, `CUSTOM`). GPU devices
  get 16 MiB default scratch; CPU gets 4 MiB. `allocate_scratch` returns an existing
  free buffer or allocates a new one; `free_scratch` returns it to the pool.
- **Lifetime-based buffer reuse** — register a `TensorLifetime` (creation step,
  last-use step, size, device) and `compute_schedule` produces an allocation map
  where tensors with non-overlapping lifetimes share a single buffer. This lowers
  peak memory by reusing slots whose owners have finished.
- **Staging buffers** — intermediate buffers for async host↔device transfers
  (pinned memory for CUDA, shared memory for Metal in production; currently backed
  by the regular allocator).

It tracks `total_allocated()` / `peak_allocated()` via atomics and guards all
state with a mutex.

### 2. `GradientTape`

A manual reverse-mode autodiff tape. During the forward pass you `record_*` each
op (`add`, `mul`, `fill`, `matmul`, `sum`, `relu`, `transpose`, `negate`); the tape
stores the operand pointers and shapes. `snapshot_mul_inputs()` (call after the
forward pass) copies mul inputs into scratch buffers because the backward pass for
`a*b` needs the *original* input values. `backward(output)` seeds the output
gradient with ones and walks the tape in reverse, applying each op's local
gradient (e.g. `mul` swaps in the snap partner, `matmul` builds the transposed
gradients, `relu` gates by the pre-activation sign). `gradient(tensor)` reads back
the accumulated gradient for a given tensor.

It is intentionally small — only the ops above, in FP32 — and is a teaching-grade
implementation rather than a general automatic-differentiation engine.

### 3. `Quantization`

`quantize_tensor` / `dequantize_tensor` convert between FP32 and:

- **BF16** — truncate FP32 to brain-float 16 (and back by re-expanding).
- **INT8** — per-tensor quantization with a computed scale and zero point.
- **INT4** — block-wise (32-element) quantization: one scale per block plus two
  nibbles packed into each byte.

Results are wrapped in a `QuantizedTensor` (`Tensor` + `QuantParams`) since
`Tensor` itself is immutable. `get_quant_params` infers params from a tensor's
`DType`.

### 4. `ContinuousBatchScheduler`

A priority queue of `InferenceRequest`s — a standalone generic batch utility, not
in the engine's inference path (the engine's request scheduler is `llama_scheduler`,
see `model/README.md`). `submit()` enqueues a request (with a `priority` and a
`std::function<Tensor()>` compute body); `process()`/`execute_batch`
sorts pending requests by priority, takes up to `max_batch_size`, runs each body,
and moves results to `completed_`; `collect()` waits on a predicate (optionally with
a timeout) until results complete — `execute_batch` notifies on completion as well
as `submit` (D6 deadlock fix) — and returns completed results. It also averages
per-request wait time. Covered by `core_test_batching`.

### 5. Observability (`observability.mm`)

Three cooperating pieces:

- `Metrics` — thread-safe counters, gauges, and histograms with Prometheus and JSON
  exporters.
- `TraceSpan` / `TraceCollector` — stack-based named timing spans with attributes.
- `GPUProfiler` — a singleton that records layer-level and kernel-level profiles
  using CUDA events or Metal GPU timestamps (wall-clock on CPU), computes
   bandwidth/throughput/occupancy, queries VRAM, and integrates with `Metrics` and
   `TraceCollector`. Toggle at runtime with `set_enabled()`; when disabled the
   `GPU_PROFILE_*` macros are a no-op.

### 6. Quant decode module (`quant_block`)

The one place that knows GGUF quant byte geometry and decode. Shared by the GGUF parser
(`ir/gguf_parser.cpp`) and the CPU GEMV kernel (`backend/cpu/cpu_backend.h`). See
ADR 0001 (`docs/decisions/0001-quant-decode-module.md`).

**API** (`include/tekom/core/quant_block.h`):

- `QuantLayout quant_layout(QuantType)` → `{qk, block_bytes}` (block size, bytes/block).
- `bool can_dequant(QuantType)` → whether the type has a decode path.
- `float dequant_element(QuantType, const uint8_t* block, int i)` → decode element `i`.
- `bf16_to_float` / `f16_to_float` — inline half-precision decoders.

**44 dequant-capable types**, grouped by scale format (`qk`, bytes/block):

| Scale | Types |
|-------|-------|
| none (qk=1) | FP32 (4B), F16 (2B), BF16 (2B), FP8_E4M3 (1B), FP8_E5M2 (1B), I8 (1B), I16 (2B), I32 (4B), I64 (8B), F64 (8B) |
| f16 | Q4_0 (32,18), Q8_0 (32,34), Q4_1 (32,20), Q5_0 (32,22), Q5_1 (32,24), Q8_1 (32,36), Q2_K (256,84), Q3_K (256,110), Q4_K (256,144), Q5_K (256,176), Q6_K (256,210), IQ2_XXS (256,66), IQ2_XS (256,74), IQ2_S (256,82), IQ3_XXS (256,98), IQ3_S (256,110), IQ1_S (256,50), IQ1_M (256,56), IQ4_NL (32,18), IQ4_XS (256,136), Q2_0 (64,18), Q1_0 (128,18), TQ1_0 (256,54), TQ2_0 (256,66) |
| f32 | Q8_K (256,292) |
| i8 | IQ8_S (256,385) |
| E8M0 | MXFP4 (32,17) — OCP MX FP4 (E2M1), one E8M0 scale per 32-elem block |
| UE4M3 | NVFP4 (64,36) — FP4 (E2M1), four UE4M3 scales per 64-elem block (16-elem sub-blocks) |
| bf16 | Q1_0_LEGACY (32,18), Q2_0_LEGACY (64,18), Q2_1 (32,20), Q3_0 (32,18), Q3_1 (32,20), Q6_0 (32,18) |

**Real reference vs tekom-specific:** 35 reference-range types (every real GGUF tensor
byte 0–42 except the removed 4, 5, 31–33, 36–38) use the canonical reference layout.
9 tekom-specific types sit in the 100+ enum range: Q1_0_LEGACY, Q2_0_LEGACY, Q2_1,
Q3_0, Q3_1, Q6_0 (bf16 scale), IQ8_S, FP8_E4M3, FP8_E5M2. There are no remaining real
reference gaps — the only unimplemented bytes are the ones the reference removed.

**Scale-format rule:** the 6 legacy types Q1_0_LEGACY, Q2_0_LEGACY, Q2_1, Q3_0, Q3_1, Q6_0 read
their scale as **bf16**; every other dequant-capable type reads **f16** (or i8/f32/E8M0/
UE4M3 for the special cases). Mixing the two is a silent bit-level error.

**Q8_1 / Q6_0 / Q2_0_LEGACY / Q2_0 specifics:**

- **Q8_1** (enum 9, real reference): `{f16 d; f16 s; i8 qs[32]}` = 36B/32. `s` is a
  precomputed sum (`d * sum(qs)`), unused by tekom's dequant (`qs*d`). The reference implementation provides no
  scalar `to_float` for q8_1 (only a vec_dot), so tekom's `qs*d` dequant is a tekom addition.
  Q8_1 **is** in the golden byte-exact test: the generator runs the reference *quantizer* to
  build a real block, then decodes `qs[i]*d` with an independent f16→f32 (no reference
  dequant to call).
- **Q6_0** (enum 105, tekom-specific): `{bf16 d; u8 qs[16]}` = 18B/32, 4-bit. The name
  predates the classic 6-bit Q6_0 (which the reference implementation removed; real byte 42 is Q2_0).
- **Q2_0_LEGACY** (enum 101, tekom-specific): `{bf16 d; u8 qs[16]}` = 18B/64, 2-bit.
  Same layout and code grid as the real reference q2_0 (byte 42) but a bf16 scale, so
  it is not byte-compatible with real reference q2_0 files.
- **Q2_0** (enum 42, real reference): `{f16 d; u8 qs[16]}` = 18B/64, 2-bit; code grid
  00=-1, 01=0, 10=+1, 11=+2 (`y = (q-1) * d`). Field-verified 2026-11-08 as the type of
  `blk.N.ffn_down_exps.weight` in every 4-shard Qwen3.8-Flash-Next GGUF build.

**GEMV:** the CPU GEMV runs hoisted per-type kernels for Q4_0, Q8_0, Q4_K, Q6_K, Q5_K,
Q8_K, Q5_1 (decode each element once per block); all other types use the uniform
`dequant_element` loop. Bit-identity to the dequant path is locked by
`tests/runtime/test_quant_gemv_kernel.cpp` (Q4_0/Q8_0/Q4_K/Q6_K),
`tests/runtime/test_quant_gemv_kernel_k.cpp` (Q5_K/Q8_K) and
`tests/runtime/test_quant_gemv_kernel_q51.cpp` (Q5_1).

### 7. TurboQuant codebook codec (`turbo_quant`)

The codec behind the `turbo` KV-cache type (see `subsystems/model/README.md`). It is a
codebook **vector** quant, not a scalar one, so it is deliberately *not* part of the
`quant_block` module: `quant_layout(QuantType::TURBO)` reports `{0,0}`, `can_dequant` is
false, and `quantize_block`/`dequant_element` throw for it. Its only caller is the KV
cache view (`model/llama_context.cpp`).

**Scheme** (per head_dim row, length `d`, a power of two): store an f16 scale
`s = ‖x‖₂` plus `b`-bit (b=3) indices of the rotated, norm-normalized row — `u = x/s`,
`y = FWHT(u)` (unnormalized in-place Walsh-Hadamard, `O(d log d)`), each `yᵢ` mapped to
the nearest of a **fixed N(0,1) Lloyd-Max codebook** of `2^b = 8` centroids computed once
at init (no per-dataset calibration: the rotation is a deterministic Hadamard and the
codebook is the Lloyd-Max optimum for the standard normal). Decode inverts it:
`x̂ = s · FWHT(codebook[idx]) / d`. Row = `2 + ceil(b·d/8)` bytes ≈ 3.125 bpw at `d=128`.

**API** (`include/tekom/core/turbo_quant.h`): `turbo_bits()`, `turbo_num_centroids()`,
`turbo_row_bytes(d)`, `turbo_codebook()`, `turbo_encode(x, d, row)`,
`turbo_decode(row, d, x)`. Pinned by `tests/runtime/test_turbo_kv.cpp` (codec round-trip
+ codebook sanity, zero-row, non-pow2 throws, and the KV-view integration).

## How a computation flows

Core is used *around* compute rather than *inside* it. A typical flow:

```
model / scheduler
      │  allocate workspace via IMemoryAllocator
      ▼
MemoryPlanner::allocate_scratch(FLASH_ATTENTION, size)   # reusable buffer
      │
      ▼  forward pass, recording each op
GradientTape::record_matmul(...) / record_relu(...) / …
      │  after forward:
      ▼
GradientTape::snapshot_mul_inputs()
      │  backprop:
      ▼
GradientTape::backward(loss)            # accumulate grads
Tensor g = GradientTape::gradient(w)    # read a grad
      │
      ▼  (optionally) quantize weights
quantize_tensor(w, INT8, allocator)     # → QuantizedTensor
      │
      ▼  run via a backend, profiled by GPUProfiler / traced by TraceCollector
```

## Gaps / caveats

- `GradientTape` is FP32-only and supports only a handful of ops; it is not a full
  autodiff engine.
- `MemoryPlanner` scratch sizes are hardcoded defaults (4/16 MiB); production would
  size them per model. **It stays standalone** (D6-P4 decision, PRD R-8): the pool is
  type-keyed and pre-allocated before any model loads, while the executor's scratch is
  transient per layer — wiring it in would pay a fixed 24/96 MiB cost without reducing
  peak memory. `allocate_scratch(type, size)` now **grows** the pool entry when the
  request exceeds the pre-allocated buffer (it previously returned the undersized pool
  buffer, ignoring `size`) — pinned by `memory_planner_scratch_grows_on_oversize` in
  `tests/runtime/test_memory_planner.cpp`. `try_reuse_buffer` remains a documented dead
  path (`buffer_slots_` is never populated; always nullptr).
- INT4 packing is a non-standard, self-consistent layout: one scale byte plus the
  32 nibbles packed two-per-byte (16 data bytes) per 32-element block = 17 bytes;
  quantize and dequantize agree on the layout. The 1-byte scale caps the block
  range at ±7.0 (scale*255 must fit a byte); roundtrip is covered by
  `tests/runtime/test_quantization.cpp` (`legacy_int4_roundtrip`, ASan).
- Staging buffers fall back to the regular allocator instead of real pinned/shared
  memory.
- GGUF size math is overflow-checked against hostile inputs: array element counts
  (`count * elem`), tensor element products (`nelem *= dim`), and the final
  byte-size product are validated before use — a crafted file fails the load with a
  clear error instead of reading OOB or wrapping into a multi-PB allocation
  (`GgufParser::parse_header`).
- `llama_model::parse_gguf` validates the declared vocabulary against the tensor
  geometry before the model is usable: `token_embd` dims are range-checked (untrusted
  i64s — out-of-range values would wrap in the int32 casts), and `vocab.size` metadata
  must not exceed the LM-head row count (`output.weight`, or the tied `token_embd`).
  Without this, a file claiming a 2-billion vocab against small tensors would pass load
  and crash the first request — the sampler indexes `logits[0..n_vocab)` on a row
  sized by the actual output projection (OOB read, or a multi-GB resize → terminate).
- `dequant_element` scale-header decode is **not uniform across types**: 24 types read
  their scale as f16 (what a half writes) — byte-exact vs the reference library
  (maxrel=0); Q8_K uses f32 and IQ8_S uses i8; MXFP4 uses an E8M0 block scale and NVFP4
  uses four UE4M3 sub-block scales per 64-element block. Only the 6 tekom-proprietary
  legacy types (Q1_0_LEGACY, Q2_0_LEGACY, Q2_1, Q3_0, Q3_1, Q6_0) still use `bf16_to_float`;
  they are self-consistent (roundtrip passes) and no real file maps to them. See §6 and
  ADR 0001.
- **Off-CPU quantized GEMV is partial.** `KernelCapability.gemv` defaults to `false`.
  Metal sets it: its `dispatch_gemv` runs dedicated kernels for Q4_0/Q8_0/FP8_E5M2, all
  K-quants, Q4_1/Q5_0/Q5_1/Q8_1, and the 9 IQ types, with a CPU-dequant + GPU-matmul
  fallback for the remaining decodable types. CUDA still does not set it and its
  `dispatch_gemv` throws, so all quant types fall back to the FP32 matmul there. The
  parser keeps raw quant bytes; the weight dispatcher dequantizes on demand.
  Quantized weights are memory-efficient where a GEMV kernel exists (CPU and Metal today).
- **Q8_1 has no reference dequant.** The reference implementation provides no scalar `to_float` for q8_1 (only a
  vec_dot), so tekom's `qs*d` dequant is a tekom addition. Q8_1 **is** covered by the
  golden byte-exact test: the generator builds a real block via the reference *quantizer*,
  then decodes `qs[i]*d` with an independent f16→f32 (no reference dequant to call).

## Integration

Core types are consumed across the engine: the runtime and model layers pass
weights through `quantize_tensor` before dispatch and profile dispatches through
`GPUProfiler`. `MemoryPlanner` and `ContinuousBatchScheduler` are standalone
utilities (wired into no engine path yet). It sits below the backend-facing layers
and has no knowledge of any single GPU.
