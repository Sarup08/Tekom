# Metal Backend

The Metal backend executes tekom's tensor operations on Apple GPUs (and Mac GPUs)
using the Metal compute API. It is one of three backends (CUDA, Metal, CPU); the
backend factory selects one at runtime and falls back to CPU when no GPU is
available.

## Where the code lives

| File | Role |
| --- | --- |
| `src/backend/metal/metal_backend.mm` | The `MetalBackend` class (Objective-C++): device setup, pipeline compilation, memory allocation, and the dispatch methods that launch compute kernels. |
| `src/backend/metal/metal_kernels.metal` | The Metal Shading Language (MSL) kernels. **Not** compiled into the build — see "Shader compilation" below. |
| `include/tekom/backend/metal/metal_backend.h` | Public `MetalBackend` declaration. |

## Build

Metal is opt-in and Apple-only via CMake:

```
cmake -DENABLE_METAL=ON ..   # ENABLE_METAL defaults to ON on Apple platforms
```

`cmake/Metal.cmake` / `CMakeLists.txt` locate the `Metal`, `MPS`
(MetalPerformanceShaders), and `Foundation` frameworks. If all are found they set
`HAVE_METAL` and link the frameworks plus `objc`. Only `metal_backend.mm` is
compiled. On non-Apple platforms the backend is stubbed out and the factory falls
back to CPU.

## Architecture

The backend is a thin orchestration layer over the Metal compute pipeline. The
math lives in the shaders; the `.mm` file only sets up pipelines, buffers, and
dispatch. Three components make it up:

### 1. `MetalCommandQueue` (RAII)

Wraps an `id<MTLDevice>` and creates one `id<MTLCommandQueue>` via
`newCommandQueue`. Throws if the command queue cannot be created.

### 2. `MetalMemoryAllocator` (implements `IMemoryAllocator`)

Allocates device memory with `newBufferWithLength:options:` using
`MTLResourceStorageModeShared` — Apple's **unified/shared memory**. Because CPU
and GPU share the same physical memory on Apple Silicon, allocations are plain
`MTLBuffer`s and no explicit copy is needed. `free()` tracks buffers in a mutex-
protected map so it can release them on teardown.

### 3. `MetalBackend` (implements `IBackend`)

The main entry point. Responsibilities:

- **Constructor** — gets the default Metal device via `TLCreateSystemDefaultDevice()`.
  If none exists it logs and returns (the factory then falls back to CPU); otherwise
  it creates the `MetalCommandQueue` and `MetalMemoryAllocator`.
- **`copy_to_device` / `copy_from_device` — no-ops.** With `StorageModeShared` the
  host and device pointers are already the same memory, so copying is unnecessary.
- **`synchronize()`** — drains pending work.
- **`capabilities()`** — advertises every op for which an MSL kernel exists.
- **Pipeline management** — see "Shader compilation" below.

## Shader compilation

The shaders are **embedded as C++ raw-string literals** (`R"METAL(...)"`) at the top
of `metal_backend.mm`, not loaded from `metal_kernels.metal`. Each is compiled at
runtime with `[device newLibraryWithSource:options:error:]` and the resulting
`MTLComputePipelineState` is cached in `pipeline_cache_`.

- `initialize_hardware()` compiles every pipeline once (add, mul, fill, matmul,
  rms_norm, rms_norm_with_weights, swiglu, yarn_rope, gemv_q4_0/q8_0/fp8,
  flash_attention_v2, paged_attention_v1, fused_rms_norm_gemv, fused_add_swiglu).
- `get_or_create_pipeline(name)` returns the cached pipeline or recreates it if the
  cache is empty.

> `metal_kernels.metal` holds the same kernels as a standalone file but is **not
> referenced by the build** — the compiled shaders come from the embedded strings.

## How a computation flows

Every operation follows the same pattern: the caller invokes a `dispatch_*` method
on `MetalBackend`, which builds a compute command buffer, binds buffers, sets
dispatch threads, commits, and waits.

```
scheduler / model
      │  e.g. dispatch_rms_norm(x, y, dim, eps)
      ▼
MetalBackend::dispatch_*
      │  guard init → get_or_create_pipeline → command buffer/encoder
      ▼
raw pointers → MTLBuffer (StorageModeShared)  # setBuffer:atIndex:
      │  scalars (n, dims) via setBytes:atIndex:
      ▼
dispatchThreads:grid:threadsPerThreadgroup:   # grid from threadgroup size
      │
      ▼
[commandBuffer commit]; [commandBuffer waitUntilCompleted];
      ▼
MSL kernel (e.g. `kernel void rms_norm_kernel(...)`)  # runs on GPU
```

All dispatch methods start with the same guard: if the command queue/allocator are
missing they log "Backend not initialized" and return; if the pipeline cache is
empty they call `initialize_hardware()`. Every kernel runs to completion before the
method returns (`waitUntilCompleted`), so callers get valid results immediately.

## Kernels in the shader source

Each shader is a `kernel void` entry point, indexed into Metal buffers
(`[[buffer(N)]]`), with the thread group in `[[threadgroup_position_in_grid]]` or
`[[gid]]`. Implemented:

| Operation | Kernel |
| --- | --- |
| RMS norm | `rms_norm_kernel` |
| RMS norm + weights | `rms_norm_with_weights_kernel` |
| SiLU / SwiGLU | `swiglu_kernel` |
| YaRN RoPE | `yarn_rope_kernel` |
| GEMV (4-bit) | `gemv_q4_0_kernel` |
| GEMV (int8) | `gemv_q8_0_kernel` |
| GEMV (FP8 E5M2) | `gemv_fp8_e5m2_kernel` |
| FlashAttention-2 | `flash_attention_v2` |
| Paged Attention | `paged_attention_v1` |
| Fused RMS-Norm + GEMV | `fused_rms_norm_gemv` |
| Fused Add + SwiGLU | `fused_add_swiglu` |
| Elementwise add / mul / fill | `add_kernel` / `mul_kernel` / `fill_kernel` |
| Matmul | `matmul_kernel` |

## Profiling

Not present in the Metal backend; dispatch methods only log a success message.

## Gaps (not yet implemented)

- `dispatch_paged_attention_fp8` and `dispatch_paged_attention_int8` bodies are
  stubs that log "not yet implemented".
- Memory allocation is unbounded per call: every dispatch wraps its raw pointers in
  fresh `MTLBuffer`s rather than reusing allocator-backed buffers, so small ops
  allocate on the hot path.
- `matmul_kernel` and the attention kernels are reference implementations; production
  would use `MPSMatrixMultiply` / MPS attention for performance.

## Integration

`BackendFactory` constructs a backend, reads its `capabilities()`, and routes ops
there. When Metal is unavailable (`HAVE_METAL` undefined, no Metal device, or
`MTLCreateSystemDefaultDevice()` returns nil), `is_available()` returns false and
the factory falls back to the CPU backend.
