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

A priority queue of `InferenceRequest`s. `submit()` enqueues a request (with a
`priority` and a `std::function<Tensor()>` compute body); `process()`/`execute_batch`
sorts pending requests by priority, takes up to `max_batch_size`, runs each body,
and moves results to `completed_`; `collect()` waits (optionally with a timeout)
and returns completed results. It also averages per-request wait time.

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
  size them per model.
- INT4 packing is a non-standard, self-consistent layout: one scale byte plus the
  32 nibbles packed two-per-byte per 32-element block (quantize/dequantize agree on
  the layout). Note the allocation is `block_size/2 + 1` bytes per block while writes
  stride by 17 bytes, so the allocated size undershoots the touched footprint.
- Staging buffers fall back to the regular allocator instead of real pinned/shared
  memory.

## Integration

Core types are consumed across the engine: the runtime and model layers allocate
scratch and staging through `MemoryPlanner`, use `GradientTape` for training-style
passes, pass weights through `quantize_tensor` before dispatch, drive batching
through `ContinuousBatchScheduler`, and profile every dispatch through
`GPUProfiler`. It sits below the backend-facing layers and has no knowledge of any
single GPU.
