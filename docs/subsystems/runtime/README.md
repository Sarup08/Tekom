# Runtime Subsystem

The runtime subsystem is the actual inference engine. It owns the transformer
forward pass: loading weights onto the device, maintaining the KV cache, and
executing each layer's attention + FFN pipeline by dispatching kernels to the
active `IBackend` (CUDA, Metal, or the CPU fallback). It is what
`llama_context` calls to turn token IDs into logits.

## Where the code lives

| File | Role |
| --- | --- |
| `include/tekom/runtime/transformer_executor.h` + `src/runtime/transformer_executor.cpp` | `TransformerExecutor` — the forward-pass orchestrator. |
| `include/tekom/runtime/layer_scheduler.h` + `src/runtime/layer_scheduler.cpp` | `LayerExecutionScheduler` interface, `ExecutionPlan`/`LayerOp`, `create_layer_scheduler()` factory. |
| `include/tekom/runtime/cuda_layer_scheduler.h` | `CudaLayerScheduler` (CUDA streams + events). |
| `include/tekom/runtime/metal_layer_scheduler.h` + `src/runtime/metal_layer_scheduler.mm` | `MetalLayerScheduler` (Metal command queues). |
| `src/runtime/metal_layer_scheduler_factory.mm` | Metal scheduler construction. |
| `include/tekom/runtime/weight_dispatcher.h` + `src/runtime/weight_dispatcher.cpp` | `WeightDispatcher` — quantization-aware weight management. |

## Build

Part of the unified `tekom` library. The Metal files (`.mm`) require
`HAVE_METAL`; the CUDA scheduler compiles down to a no-op wrapper when
`HAVE_CUDA` is off, so the whole subsystem builds and runs on CPU-only hosts.

## Architecture

### 1. The orchestrator — `TransformerExecutor`

`TransformerExecutor` (config: `TransformerExecutorConfig`) ties three collaborators
together:

- a `WeightDispatcher` (quantization-aware weights),
- a `LayerExecutionScheduler` (compute/transfer overlap),
- a `GpuTensorTracker` (device residency) + a paged KV cache.

Its public surface is the inference API:

- `prefill(batch)` — embeddings → positional embeddings → N layers → final RMSNorm
  → LM-head projection → logits.
- `decode(batch)` — single-token path reusing the KV cache.
- `complete(prompt, n_predict, params)` — prefill then autoregressive decode loop.
- `prefill_async` / `decode_async` — non-blocking variants returning an `AsyncHandle`
  with completion state and a callback; `wait()` blocks on a handle.

The scheduler is created in the constructor via `create_layer_scheduler(...)` and can
be rebuilt with `set_scheduler_config(...)`.

### 2. Layer execution — `execute_layer`

```
execute_layer(layer_idx, input, output):
  if CPU:      execute_attention(); execute_ffn();            # direct dispatch
  else:       plan = build_gpu_layer_plan(); scheduler_->execute(plan)
```

`build_gpu_layer_plan` wraps `execute_attention` + `execute_ffn` in a **single**
`LayerOp.launch` lambda (no finer decomposition), so the scheduler runs the whole
layer as one op.

**`execute_attention`** (8-step pipeline):
1. Fused RMSNorm + Q/K/V projection per token
   (`dispatch_fused_rms_norm_gemv`).
2. Reshape Q/K/V `[n_tokens, n_embd]` → attention layout
   `[n_tokens, n_heads, head_dim]` (`embd_to_attention`).
3. RoPE on Q and K (see `apply_rope` below).
4. Write K/V into the paged KV cache (allocates cache blocks via the block table).
5. Build a full K/V tensor from cached + current KV and dispatch
    `dispatch_flash_attention`. The flash-attention output buffer is **zeroed before
    dispatch** (`execute_attention` / `compute_attention`) because the CPU flash kernel
    accumulates `+=` into scratch that `std::malloc` does not zero-initialize; the Metal
    kernel zeros its own output, so the pre-zero is required for CPU/GPU parity.
6. Reshape attention output back to `[n_tokens, n_embd]`
   (`attention_to_embd`).
7. O projection (`weight_dispatcher_->dispatch_gemm`).
8. Residual add of the layer input (`dispatch_add`).

**`execute_ffn`** (6-step pipeline): RMSNorm with learned weights
(`dispatch_rms_norm_with_weights`) → gate/up projections (GEMV) → SwiGLU
(`dispatch_swiglu`) → down projection (GEMV) → residual add.

Weights are looked up by executor name (`blk.<i>.attn_q`, `blk.<i>.ffn_gate`, …) and
the execution throws if any are missing.

### 3. RoPE — `apply_rope`

RoPE is computed **on the host** (in-place per-head pair rotation using
`std::cos`/`std::sin`), not offloaded as a GPU kernel. It validates dimensions
(`head_dim` even, `positions.size() == n_tokens`, tensor sizes) before rotating Q
and K. Frequency uses `rope_freq_base`/`rope_freq_scale` from config.

### 4. Compute/transfer overlap — `LayerExecutionScheduler`

A backend-agnostic interface plus two implementations:

- `ExecutionPlan` — a DAG of `LayerOp`s. Each `LayerOp` carries an `OpId`, a
  `std::function<void()> launch` closure, dependency edges (`deps_`), a memory
  footprint, and an `is_transfer` flag. The scheduler does **not** own the tensors
  (the `TransformerExecutor` retains residency).
- `CudaLayerScheduler` — RAII `CudaStream`/`CudaEvent` wrappers; assigns ops to
  streams by dependency, double-buffered scratch, `max_in_flight` backpressure.
- `MetalLayerScheduler` — one `id<MTLCommandQueue>` per stream, round-robin
  assignment, double-buffered scratch.
- `create_layer_scheduler()` factory — returns the right subclass or a CPU fallback.

`LayerSchedulerConfig` exposes the knobs: `num_streams`, `double_buffer_inputs`,
`double_buffer_scratch`, `max_in_flight`, `overlap_attention_ffn`,
`overlap_layer_transfer`.

### 5. Quantization-aware weights — `WeightDispatcher`

`WeightDispatcher::load_weights` maps GGUF tensor names to executor names
(`gguf_to_executor_name`: `tok_embeddings` → `token_embd`, strips `.weight`), copies
dequantized FP32 data to the device, and records quant metadata.
`dispatch_gemm` selects a kernel by `llama_quant_type` (F32/F16 → `dispatch_matmul`;
Q4_0/Q8_0/FP8 → the corresponding `dispatch_gemv_*` kernel). Non-square weights are
transposed into a scratch buffer first.

### 6. Tensor residency & KV cache

- `GpuTensorTracker` — maps tensor names to device tensors; `ensure_on_device`
  reports whether a tensor needed a transfer.
- KV cache is paged: `init_kv_cache` reserves blocks, `block_table`/`block_offset`
  map positions to physical blocks, `reset_kv_cache` frees them.

## How a computation flows

```
llama_context::forward_pass
      │  builds TransformerExecutorConfig, wires factory backend + CpuMemoryAllocator
      ▼
load_weights  →  WeightDispatcher (GGUF names → executor names, FP32 to device)
init_kv_cache → paged block table
      │  llama_context::decode / chunked_prefill
      ▼
TransformerExecutor::prefill|decode
      ▼
execute_layer → execute_attention (QKV + RoPE + KV cache + flash attn + o_proj + resid)
              → execute_ffn (rmsnorm + gate/up + SwiGLU + down + resid)
      ▼
project_lm_head (dispatch_gemm) → logits
```

## Gaps / caveats

- **Quantized GEMV paths are dead code for file-loaded models.** The source comments
  document this: the GGUF/Safetensors load path dequantizes every tensor to FP32 and
  records `llama_quant_type::F32`, so `dispatch_gemm` always takes the FP32 branch.
  The Q4_0/Q8_0/FP8 kernel branches exist and are exercised by unit tests via
  `set_weight_data`/`set_tensor_quant`, but production execution never reaches them.
  `raw_data`/`scales` are never populated by the loader.
- **RoPE is a host computation.** `apply_rope` rotates in place on the CPU, serialized
  with the rest of the layer, so it does not overlap with attention.
- **The GPU "plan" is a single op.** `build_gpu_layer_plan` wraps the whole layer in
  one `LayerOp`, so the scheduler's multi-stream double buffering does not yet
  decompose or overlap the internal kernel launches — execution is effectively
  synchronous (`execute` = launch + wait).
- **KV cache writes every layer per token.** The write loop copies K/V across all
  `n_layer` layers for each token inside the attention loop.
- **Full-KV tensor is rebuilt each attention.** Building the concatenated K/V scans
  the whole `ctx_size` position range each call — O(ctx_size) work per attention.
- **Non-square GEMV transposes on the host** into a scratch buffer on every
  `dispatch_gemm` call (a correctness fix for `dispatch_matmul`'s `[K,N]` layout, but
  host-side allocation each time).
- **Executor failure is non-fatal.** If `TransformerExecutor` init throws,
  `llama_context` continues with placeholder logits rather than propagating the error.

## Integration

`llama_context` (`src/model/llama_context.cpp`) is the sole wiring point. On init it
creates a `CpuMemoryAllocator`, selects the compute backend via
`BackendFactory::instance().best_backend()` (CUDA > Metal > CPU, logs the chosen
`backend_id`), fills a `TransformerExecutorConfig` from the model (dim sizes, RoPE
params, `block_size`), and constructs the executor with a raw pointer to that backend
(the factory is a process-wide singleton, so the backend outlives the executor). It
then calls `load_weights` + `init_kv_cache` and routes `encode`/`decode`/
`chunked_prefill` through the executor; the executor is device-agnostic through
`IBackend`.
