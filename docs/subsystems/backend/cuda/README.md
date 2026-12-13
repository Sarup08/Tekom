# CUDA Backend

The CUDA backend executes tekom's tensor operations on NVIDIA GPUs. It is one of
three backends (CUDA, Metal, CPU); the backend factory picks one at runtime and
falls back to CPU when neither GPU is available.

## Where the code lives

| File | Role |
| --- | --- |
| `src/backend/cuda/cuda_backend.cpp` | The `CudaBackend` class: device setup, memory allocation, host↔device transfers, and the dispatch methods that launch kernels. |
| `src/backend/cuda/cuda_kernels.cu` | The actual CUDA kernels (`.cu` = compiled by nvcc) and their thin launch wrappers. |
| `include/tekom/backend/cuda/cuda_backend.h` | Public class declarations (`CudaStream`, `CudaMemoryAllocator`, `CudaBackend`). |
| `include/tekom/backend/cuda/cuda_kernels.h` | Kernel wrapper signatures. |

## Build

CUDA is opt-in via CMake:

```
cmake -DENABLE_CUDA=ON ..
```

When `ENABLE_CUDA=ON` and the CUDA toolkit is found, `cmake/CUDA.cmake` enables the
CUDA language, adds `-DHAVE_CUDA`, and compiles `.cu` files with `nvcc`.
`HAVE_CUDA` is the compile-time switch: with it defined the backend is real; without
it, `CudaBackend` compiles to no-op stubs so demo code can call `is_available()`
on any platform.

## Architecture

The backend is a thin orchestration layer on top of the CUDA runtime. It contains
almost no math — most of it lives in `cuda_kernels.cu` (a few elementwise/matmul
kernels are inline lambdas in `cuda_backend.cpp`). Three components make it up:

### 1. `CudaStream` (header-only, RAII)

Wraps a single `cudaStream_t`. All kernel launches and transfers run on this
stream so work can overlap with the default stream. `CudaBackend`'s destructor
synchronizes the stream to drain pending work before destroying it.

### 2. `CudaMemoryAllocator` (implements `IMemoryAllocator`)

Allocates/free device memory:

- Default path: `cudaMalloc` / `cudaFree`.
- Async path: if the CUDA runtime is ≥ 11.2, `cudaMallocAsync` / `cudaFreeAsync`
  are used automatically (allocated on the backend's stream). Older runtimes fall
  back to the sync API.

`allocate()` / `free()` always use the classic API for deterministic behaviour;
`allocate_async()` / `free_async()` pick async when supported.

### 3. `CudaBackend` (implements `IBackend`)

The main entry point. Responsibilities:

- **Constructor** — verifies the device exists, queries and logs its properties,
  then creates the `CudaStream` and `CudaMemoryAllocator`.
- **Device transfers** — `copy_to_device` / `copy_from_device` use `cudaMemcpyAsync`
  on the backend stream and then `cudaStreamSynchronize` so the caller gets data
  that is guaranteed to be in place (a kernel may read the buffer immediately after
  return). `synchronize()` drains the stream.
- **`capabilities()`** — advertises every op for which a kernel exists (all of them
  today). The scheduler uses this to route ops to the right backend.
- **Dispatch methods** — see "How a computation flows" below.

## How a computation flows

Every operation follows the same pattern: the caller invokes a `dispatch_*` method
on `CudaBackend`, which launches the matching kernel from `cuda_kernels.cu` on the
stream and (optionally) records profiling data.

```
scheduler / model
      │  e.g. dispatch_rms_norm(q, y, dim, eps)
      ▼
CudaBackend::dispatch_*        # cuda_backend.cpp
      │  picks kernel by op
      ▼
*rms_norm_cuda(...)            # cuda_kernels.cu  — launch wrapper
      │  <<<grid, block, 0, stream>>>
      ▼
*rms_norm_kernel(...)          # cuda_kernels.cu  — the actual GPU code
```

Dispatch falls into two styles:

- **Delegate-only** — the wrapper is a one-liner that forwards to a kernel launch
  function, e.g. `dispatch_rms_norm`, `dispatch_swiglu`, `dispatch_gemv_*`,
  `dispatch_fused_*`. (`dispatch_yarn_rope` is no longer a delegate: see below.)
- **Custom grid launch** — elementwise ops (`dispatch_add` / `dispatch_mul` /
  `dispatch_fill`) and `dispatch_matmul` define their kernels inline as CUDA
  lambda `__global__` functions (CUDA 7.0+) and compute their own grid/threads.

## Kernels in `cuda_kernels.cu`

Each kernel has a `__global__` implementation and a matching `*_cuda` launch
wrapper. Implemented:

| Operation | Kernel |
| --- | --- |
| RMS norm | `rms_norm_kernel`, `rms_norm_with_weights_kernel` (warp-shuffle reduction) |
| SiLU / SwiGLU | `swiglu_kernel` |
| YaRN RoPE | `yarn_rope_kernel` |
| GEMV (FP8 E5M2) | `gemv_fp8_e5m2_kernel` |
| FlashAttention-2 | `flash_attn_v2_kernel` |
| FlashAttention (Split-K) | `flash_attn_split_k_kernel` + reduce kernel (long sequences) |
| Paged Attention FP8 | `paged_attention_fp8_kernel` |
| Paged Attention INT8 | `paged_attention_int8_kernel` |
| Fused RMS-Norm + GEMV | `fused_rms_norm_gemv_kernel` |
| Fused Add + SwiGLU | `fused_add_swiglu_kernel` |

Shared helpers include warp-level `warp_reduce_sum` / `warp_reduce_max` (shuffle
based) used by the reduction kernels.

## Profiling

`CUDA_PROFILE(stream, name, bytes)` / `CUDA_PROFILE_END` wrap kernel launches
with CUDA events and report timing/bytes to `GPUProfiler` when profiling is enabled.
It is a no-op otherwise.

## Gaps (not yet implemented)

- `dispatch_paged_attention_fp8` and `dispatch_paged_attention_int8` bodies are
  stubs that log "not yet implemented" — the kernels exist but are not wired through
  the dispatch layer yet — and the backend nevertheless **advertises** both
  capabilities, so the factory routes those ops here and gets a logged no-op
  (flagged in the parent [README](README.md) capability matrix).
- Quantized GEMV: `dispatch_gemv` (the fused entry the runtime dispatcher
  calls) is not implemented and `gemv` is not advertised — only the direct
  `gemv_fp8_e5m2` kernel is wired. (The legacy separate-scales
  `gemv_q4_0`/`gemv_q8_0` kernels were retired in Q3.)
- `dispatch_matmul` is a naive (unoptimized) matmul kernel; production would use cuBLAS or a tiled kernel.
- `dispatch_flash_attention` loops head-by-head rather than batching (each
  head's strided token-major rows are staged into contiguous temp buffers for
  the kernels), and the FlashAttention-2 / Split-K split at `seq_k > 2048` is
  a fixed heuristic. The kernels mask causally by logical position (`positions`
  array, same convention as the CPU kernel) instead of array index.

## Integration

`BackendFactory` constructs a backend, reads its `capabilities()`, and routes ops
there. When CUDA is unavailable (`HAVE_CUDA` undefined or no GPU),
`CudaBackend::is_available()` returns false — and `capabilities()` is empty when
compiled without `HAVE_CUDA` — so the factory falls back to the CPU backend.
