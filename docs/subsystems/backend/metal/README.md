# Metal Backend

The Metal backend executes tekom's tensor operations on Apple GPUs (and Mac GPUs)
using the Metal compute API. It is one of three backends (CUDA, Metal, CPU); the
backend factory selects one at runtime and falls back to CPU when no GPU is
available.

## Where the code lives

| File | Role |
| --- | --- |
| `src/backend/metal/metal_backend.mm` | The `MetalBackend` class (Objective-C++): device setup, pipeline compilation, the zero-copy buffer wrap, GPU scopes, availability/sync. |
| `src/backend/metal/metal_shaders.mm` | All embedded MSL shader sources (raw-string literals) + `register_all_pipelines()` — the kernel table `initialize_hardware()` compiles. |
| `src/backend/metal/metal_dispatch_attn.mm` | Attention dispatch: flash attention (FP32 + quant-KV), paged attention. |
| `src/backend/metal/metal_dispatch_ops.mm` | Elementwise/matmul/norm/swiglu/rope dispatch (add, mul, fill, matmul, rms_norm, swiglu, yarn_rope, fused ops). |
| `src/backend/metal/metal_dispatch_gemv.mm` | Quantized GEMV dispatch + fused dequant+transpose. |
| `src/backend/metal/metal_internal.h` | Backend-internal shared decls: `MetalCommandQueue`, `MetalMemoryAllocator`, `wrap_buffer`, the IQ table-offset contract. Only the backend's own .mm files include it. |
| `include/tekom/backend/metal/metal_backend.h` | Public `MetalBackend` declaration. |

## Build

Metal is opt-in and Apple-only via CMake:

```
cmake -DENABLE_METAL=ON ..   # ENABLE_METAL defaults to ON on Apple platforms
```

`cmake/Metal.cmake` / `CMakeLists.txt` locate the `Metal`, `MPS`
(MetalPerformanceShaders), and `Foundation` frameworks. If all are found they set
`HAVE_METAL` and link the frameworks plus `objc`. All five backend `.mm` files
are compiled, each with `-fobjc-arc`. On non-Apple platforms the backend is
stubbed out and the factory falls back to CPU.

## Architecture

The backend is a thin orchestration layer over the Metal compute pipeline. The
math lives in the shaders; the backend `.mm` files only set up pipelines,
buffers, and dispatch. Three components make it up:

### 1. `MetalCommandQueue` (RAII)

Wraps an `id<MTLDevice>` and creates one `id<MTLCommandQueue>` via
`newCommandQueue`. Throws if the command queue cannot be created.

### 2. `MetalMemoryAllocator` (implements `IMemoryAllocator`)

Allocates device memory with `newBufferWithLength:options:` using
`MTLResourceStorageModeShared` — Apple's **unified/shared memory**. Because CPU
and GPU share the same physical memory on Apple Silicon, allocations are plain
`MTLBuffer`s and no explicit copy is needed.

**Free-list pool (scratch-buffer leak fix).** Each `MTLBuffer` that a GPU dispatch
writes and that is later released leaves a small (~25 KB) `IOAccelerator
(graphics)` region in the driver that is **not** reclaimed promptly — in the
unfixed build ~3.4 GB accumulated over 1000 LFM2 decode tokens and only ~2% of it
was freed after 60 s of idle. The executor allocates ~140–200 scratch buffers per
decode token, so the allocate-`newBufferWithLength`-free-per-call pattern grew
~3.4 MB/token (the growth tracks buffer count, *not* dispatch count — batching the
QK-norm dispatches cut dispatches ~50% but the leak ~6%). The allocator now
recycles: `free()` moves a released buffer onto a size-keyed `free_list_` (holding
its `id<MTLBuffer>` strong ref) instead of releasing it, and `allocate(size)` pops
a same-size buffer from that list before falling back to `newBufferWithLength`. A
popped buffer is `memset(0)` to restore the `newBufferWithLength` zero-fill
contract callers rely on (the flash kernel `+=`-accumulates into its output, so a
stale pooled buffer would corrupt). After the first token every same-size scratch
allocation is a pool hit, so the live-GPU-buffer count plateaus at the distinct
scratch sizes and the per-token growth is gone (verified: ~0.04 MB/token vs
~3.4 MB/token before). `allocate()` keeps each live buffer in the mutex-protected
`buffers_` map so `find_buffer` and teardown see it; the same mutex guards
`free_list_`. Persistent buffers (weights — allocated once, never freed) are
unaffected.

### 3. `MetalBackend` (implements `IBackend`)

The main entry point. Responsibilities:

- **Constructor** — gets the default Metal device via `MTLCreateSystemDefaultDevice()`.
  If none exists it logs and returns (the factory then falls back to CPU); otherwise
  it creates the `MetalCommandQueue` and `MetalMemoryAllocator`.
- **`copy_to_device` / `copy_from_device` — no-ops.** With `StorageModeShared` the
  host and device pointers are already the same memory, so copying is unnecessary.
- **`synchronize()`** — drains pending work.
- **`capabilities()`** — advertises every op for which an MSL kernel exists,
  including `gemv` (see "Quantized GEMV dispatch" below).
- **Zero-copy dispatch buffers** — every dispatch argument is wrapped as an
  `MTLBuffer` by `wrap_buffer` (defined in `metal_backend.mm`, declared in
  `metal_internal.h` for the dispatch TUs): a pointer that is exactly the base
  of an allocator-owned buffer reuses that buffer's `MTLBuffer` object (fast path,
  `MetalMemoryAllocator::find_buffer`); foreign CPU pointers (scratch
  `std::vector`s, test buffers) are wrapped with `newBufferWithBytesNoCopy` on
  unified memory, so the GPU reads/writes the caller's bytes directly; only a
  misaligned foreign pointer falls back to a copy buffer, in which case the
  dispatch memcpys the output back (guarded by `contents() != ptr`). Dispatches
  wait for completion before returning, so the transient buffers never outlive
  the caller's memory. Covered by `tests/runtime/test_metal_buffer_wrap.cpp`.
- **Pipeline management** — see "Shader compilation" below.

## Shader compilation

The shaders are **embedded as C++ raw-string literals** (`R"METAL(...)"`) in
`metal_shaders.mm` (the IQ-family sources prepend a shared `IQ_PROLOG`). Each is
compiled at runtime with `[device newLibraryWithSource:options:error:]` and the
resulting `MTLComputePipelineState` is cached in `pipeline_cache_`.

- `initialize_hardware()` calls `register_all_pipelines()` (`metal_shaders.mm`),
  which iterates a table of all kernels
  (add, mul, fill, matmul, rms_norm, rms_norm_with_weights, swiglu, swiglu_oai, yarn_rope,
  gemv_fp32, gemv_fp8_e5m2, gemv_q4_0_raw/gemv_q8_0_raw, gemv_q2_k/q3_k/q4_k/q5_k/q6_k/q8_k,
  gemv_q4_1/q5_0/q5_1/q8_1, gemv_iq2xxs/iq2xs/iq2s/iq3xxs/iq3s/iq1s/iq1m/iq4nl/iq4xs,
  flash_attention_v2, paged_attention_v1, paged_attention_v2, fused_rms_norm_gemv,
  fused_add_swiglu)
  and calls `compile_pipeline(source, function, key)` for each. Compilation is
  independent per kernel: a failure logs the MSL compiler message to stderr and
  leaves the key out of `pipeline_cache_`, so the affected dispatch warns per call
  and the remaining kernels still work (no throw, no early-terminate).
- `get_or_create_pipeline(name)` returns the cached pipeline, or logs an error and
  returns `nullptr` if the key is missing (dispatch guards call
  `initialize_hardware()` first when the cache is empty).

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
raw pointers → MTLBuffer via wrap_buffer (zero-copy, StorageModeShared)  # setBuffer:atIndex:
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
empty they call `initialize_hardware()`. Outside a gpu scope, every kernel runs to
completion before the method returns (`waitUntilCompleted`), so callers get valid
results immediately.

## GPU scopes (D6-P5)

The per-dispatch `waitUntilCompleted` is a CPU-GPU round trip on every op. Inside
a **gpu scope** (`begin_gpu_scope()`/`end_gpu_scope()`; no-ops on other backends),
each dispatch still commits its own command buffer on the single in-order queue,
but the blocking wait is deferred: committed buffers accumulate
(`pending_scope_buffers_`, `__bridge_retained`-retained) and `end_gpu_scope()`
waits for them in submission order. A run of dispatches with no host read of an
in-scope output in between (the executor's "GPU islands" — see
`docs/subsystems/runtime/README.md`) therefore costs **one** device sync instead
of one per dispatch: ~13 commit+waits → ~7 per decode layer, measured at a ~20%
decode speedup on MiniCPM5-1B (7.9 → 9.6 tokens/s, 40-token greedy A/B).

Caller contract (enforced by the executor, not the backend):

- The host must not read or write any buffer produced by an in-scope dispatch
  until `end_gpu_scope()` returns (static weights/biases and host-resident
  caches are fine).
- Scopes are not thread-safe and must not nest (a begin while scoped is a
  no-op; an unmatched end is a no-op).
- A dispatch that host-touches shared scratch before its next dispatch (the
  `WeightDispatcher` dequant/transpose scratch) drains first with
  `synchronize()` when a scope is open.

**In-scope wrap caching (`scope_wraps`):** a GPU kernel may freely read a prior
in-scope dispatch's output — but only because inside a scope each
`(host ptr, length)` is wrapped into a noCopy `MTLBuffer` **once** and the
mapping is reused for every later in-scope dispatch over the same memory. The
reason: on this OS, creating a fresh `newBufferWithBytesNoCopy` mapping of an
address whose in-scope command buffer is still in flight can observe stale
contents — the driver snapshots the memory at wrap time instead of mapping it
live. Repro (standalone, two deferred buffers on one in-order queue): the
second buffer wrapping the first's output address reads the pre-write value
~500/500; reusing the existing `MTLBuffer` object (or draining the queue first)
is always correct. The cache is cleared at `begin_gpu_scope` and its buffers
released at `end_gpu_scope` after the waits.

**In-place hazard — `constant`-bound inputs:** a kernel parameter declared
`constant float*` promises the data is immutable for the whole dispatch. If the
same memory is also bound as a `device` output (an in-place call, `x == y`),
the write violates that contract and reads through the `constant` binding may
observe stale values — undefined behavior, intermittent and load-dependent
(the corruption appears only when another thread's write lands between one
thread's `constant` reads). `rms_norm_kernel` is affected: every thread sums
**all** of x and then writes its own element, so any in-place call is a
cross-thread read-after-write. That is why `TransformerExecutor::
apply_final_rms_norm` normalizes **out-of-place** into a scratch tensor (its
gamma-scaled path uses one `dispatch_rms_norm_with_weights` dispatch). The
elementwise kernels (`add`, `mul`, `swiglu`) and `rms_norm_with_weights` are
safe in place: each thread reads and then writes only its own disjoint range,
so no thread ever reads what another thread wrote (this is why the ~160
residual adds per prefill never fired it).

## Quantized GEMV dispatch

`dispatch_gemv(quant, A, x, y, n_rows, n_cols)` is the generic entry the runtime
dispatcher calls for single-token decode (`M==1`). It is a real type switch:

| Type | Path |
| --- | --- |
| FP32 | `dispatch_matmul` (N=1), which routes to `gemv_fp32_kernel` — one 32-thread threadgroup per row, lanes stride K (Q3; the generic `matmul_kernel` is one output element per thread and degenerates to one thread per row at N=1) |
| FP8_E5M2 | `gemv_fp8_e5m2_kernel` (raw bytes, no per-block scale) |
| Q4_0 / Q8_0 | `gemv_q4_0_raw_kernel` / `gemv_q8_0_raw_kernel` — read the real GGUF block layouts (`{f16 d; u8 qs[16]}` / `{f16 d; i8 qs[32]}`) directly, f16 scale hoisted per 32-element block; 1:1 MSL port of the CPU `_hoisted` kernels |
| Q2_K / Q3_K / Q4_K / Q5_K / Q6_K / Q8_K | `gemv_q2_k_raw_kernel` etc. — 256-elem K super-blocks; Q2_K `{16 u8 scales; u8 qs; f16 d,dmin}`, Q3_K `{u8 hmask; u8 qs; 12B 6-bit scales; f16 d}`, Q4_K `{f16 d,dmin; scales; qs}`, Q5_K `{f16 d,dmin; scales; qh,qs}`, Q6_K `{ql; qh; i8 scales; f16 d}`, Q8_K `{f32 d; i8 qs[256]}`; 1:1 MSL port of the CPU K math (verified vs `dequant_element`) |
| Q4_1 / Q5_0 / Q5_1 / Q8_1 | `gemv_q4_1_raw_kernel` etc. — 32-elem simple blocks (`{f16 d[,m]; [u32 qh] u8 qs[16]}` / `{f16 d; f16 s; i8 qs[32]}`); Q5_0/Q5_1 decode the u32 `qh` high bit + 5-bit value; 1:1 MSL port of the CPU `dequant_element` cases |
| IQ4_XS / IQ4_NL / IQ3_S / IQ3_XXS / IQ2_XS / IQ2_XXS / IQ2_S / IQ1_S / IQ1_M | `gemv_iq4xs_raw_kernel` etc. — 256-elem IQ super-blocks (IQ4_NL is 32-elem); affine super-block scales + min, sign nibbles, and per-type value grids read from one shared lookup-tables buffer; 1:1 MSL port of the CPU `dequant_element` cases |
| anything else decodable (`can_dequant`) | CPU `dequant_element` loop into a cached FP32 buffer (per (A, quant, shape) — D5) + `dispatch_matmul` (N=1), with one warning per type |
| not decodable | throws |

`capabilities()` advertises `gemv = true`, so the `WeightDispatcher` routes
single-token quantized GEMV here instead of falling back to FP32 matmul.

**Split-K layout (D5):** every dedicated raw-A kernel above runs one threadgroup
of 32 threads per output row (grid = `n_rows × 32`) instead of one thread per
row — decode shapes (n_rows ~1.5–4.6K for 1B–8B models) underutilized the GPU
as one-thread-per-row. Threads stride the row: element-level for the 32-elem
block / blockless kernels (fp8_e5m2, q4_0/q8_0 raw, q4_1, q5_0, q5_1, q8_1 —
the cheap per-block scale is re-read per element), whole-256-elem-superblock-level
for the K-quant and IQ kernels (the hoisted 6-bit scales / IQ grids stay hoisted
per thread). Each thread's partial goes to threadgroup `partial[32]`; after a
`threadgroup_barrier` one thread reduces the 32 partials and stores the row.
The sum order changed, so results are tolerance-bound (pinned by
`runtime_test_metal_quant_gemv`), not bit-exact. The 2 legacy separate-scales
kernels (`gemv_q4_0_kernel` / `gemv_q8_0_kernel`) were retired in Q3 — they
served a non-GGUF split layout with no production callers; the fused
`dispatch_gemv` raw-A paths supersede them.

The dequant fallback's FP32 matrix is cached in `MetalBackend` keyed by
(A pointer, quant, `n_rows`, `n_cols`) — dequantized once per matrix, not per
call: weights are static (WeightDispatcher-owned, outliving all dispatches) and
dispatches are synchronous (each ends in `waitUntilCompleted`), so the cache is
unlocked by construction. Cost: one FP32 copy (4× the raw size) per
fallback-type matrix, held for the backend's lifetime.

Covered by `tests/runtime/test_metal_quant_gemv.cpp` (raw bytes of each layout vs
the CPU `dequant_element` reference, float tolerance; auto-skips without Metal).

## Quantized GEMM (M>1) dispatch — fused dequant + transpose

`dispatch_dequant_transpose(raw_nk, quant, out_kn, K, N)` produces an FP32 `[K,N]`
view of a raw-only quantized weight `[N,K]` in one GPU pass: one thread per weight
row walks the raw blocks and stores `Out[(b*qk+i)*N + n] = E`, where `E` is the
dequant value from the matching `gemv_*_raw` kernel (1:1 copy — bit-exact vs CPU
`dequant_element`). The IQ family additionally binds the shared lookup-tables
buffer (same tables, same offsets as the IQ GEMV kernels). `out_kn` is zero-copy
wrapped like every other dispatch; the host vector that owns any table/scratch
memory must outlive `waitUntilCompleted`.

The 24 types with a fused dequant+transpose kernel (the 22 raw-A GEMV
types — Q4_0, Q8_0, FP8_E5M2, the six K super-blocks, Q4_1/Q5_0/Q5_1/Q8_1, and
the 9 IQ types — plus Q2_0 and NVFP4, which have no raw-A GEMV kernel) advertise
`supports_dequant_transpose(quant) == true`; everything else returns false so the
`WeightDispatcher` keeps its CPU dequant + host-transpose path. `capabilities()`
adds `dequant_weight = true` and `matmul_nk = true`. The latter backs
`dispatch_matmul_nk(A, B_nk, C, M, K, N)`: `matmul_kernel` takes a `b_is_nk`
constant and reads B as `[N,K]` directly, so FP32-resident weights no longer pay
a host K×N transpose either.

Covered by `metal_dequant_transpose_all_types` (all 24 types bit-exact vs
`dequant_element` + host transpose), `metal_dequant_transpose_supports_caps`,
and `metal_matmul_nk_parity` in `tests/runtime/test_metal_quant_gemv.cpp`.

## Kernels in the shader source

Each shader is a `kernel void` entry point, indexed into Metal buffers
(`[[buffer(N)]]`), with the thread group in `[[threadgroup_position_in_grid]]` or
`[[gid]]`. Implemented:

| Operation | Kernel |
| --- | --- |
| RMS norm | `rms_norm_kernel` |
| RMS norm + weights | `rms_norm_with_weights_kernel` |
| SiLU / SwiGLU | `swiglu_kernel` |
| SwiGLU-OAI (gpt-oss: gate capped at 7, up clamped to ±7 then +1) | `swiglu_oai_kernel` |
| RoPE (standard/NTK/YaRN — host-precomputed freqs + mscale) | `yarn_rope_kernel` |
| GEMV (FP32, N=1 split-K — the decode shape, Q3) | `gemv_fp32_kernel` |
| GEMV (FP8 E5M2) | `gemv_fp8_e5m2_kernel` |
| GEMV Q4_0 raw-A | `gemv_q4_0_raw_kernel` |
| GEMV Q8_0 raw-A | `gemv_q8_0_raw_kernel` |
| GEMV Q2_K / Q3_K / Q4_K / Q5_K / Q6_K / Q8_K raw-A | `gemv_q2_k_raw_kernel` / `gemv_q3_k_raw_kernel` / `gemv_q4_k_raw_kernel` / `gemv_q5_k_raw_kernel` / `gemv_q6_k_raw_kernel` / `gemv_q8_k_raw_kernel` |
| GEMV Q4_1 / Q5_0 / Q5_1 / Q8_1 raw-A | `gemv_q4_1_raw_kernel` / `gemv_q5_0_raw_kernel` / `gemv_q5_1_raw_kernel` / `gemv_q8_1_raw_kernel` |
| GEMV IQ (9 types) raw-A | `gemv_iq4xs_raw_kernel` / `gemv_iq4nl_raw_kernel` / `gemv_iq3s_raw_kernel` / `gemv_iq3xxs_raw_kernel` / `gemv_iq2xs_raw_kernel` / `gemv_iq2xxs_raw_kernel` / `gemv_iq2s_raw_kernel` / `gemv_iq1s_raw_kernel` / `gemv_iq1m_raw_kernel` |
| Dequant+transpose (24 types, M>1) | `dequant_transpose_q4_0_kernel` / `..._q8_0` / `..._fp8_e5m2` / `..._q2_k` / `..._q3_k` / `..._q4_k` / `..._q5_k` / `..._q6_k` / `..._q8_k` / `..._q4_1` / `..._q5_0` / `..._q5_1` / `..._q8_1` / `..._q2_0` / `..._nvfp4` / `..._iq2xxs` / `..._iq2xs` / `..._iq2s` / `..._iq3xxs` / `..._iq3s` / `..._iq1s` / `..._iq1m` / `..._iq4nl` / `..._iq4xs` |
| FlashAttention-2 | `flash_attention_v2` |
| FlashAttention-2, quantized KV (D3) | `flash_attention_quant` |
| Paged Attention | `paged_attention_v1` |
| Paged Attention (decode over the KV view's pools, Q2) | `paged_attention_v2` |
| Fused RMS-Norm + GEMV | `fused_rms_norm_gemv` |
| Fused Add + SwiGLU | `fused_add_swiglu` |
| Elementwise add / mul / fill | `add_kernel` / `mul_kernel` / `fill_kernel` |
| Matmul | `matmul_kernel` |

## Profiling

Not present in the Metal backend; dispatch methods are silent (the only output
is one-shot `std::cerr` warnings for pipeline-compile failures and the GEMV
dequant fallback).

## Gaps (not yet implemented)

- `dispatch_paged_attention_fp8` and `dispatch_paged_attention_int8` bodies are
  stubs that log "not yet implemented".
- The `dispatch_gemv` dequant fallback (F16/BF16, Q1_0/Q1_0_LEGACY, Q2_0/
  Q2_0_LEGACY, Q2_1, Q3_0, Q3_1, Q6_0, IQ8_S, FP8_E4M3, MXFP4, NVFP4, TQ1_0,
  TQ2_0, I8/I16/I32/I64, F64) holds a full `n_rows × n_cols` FP32 copy per
  matrix — cached per (A, quant, shape) since D5 instead of a fresh temp per
  call, so the 4× raw-size memory persists for the backend's lifetime. A
  dedicated kernel (or a dequant-in-matmul pass) would remove it.
- `matmul_kernel` and the attention kernels are reference implementations; production
  would use `MPSMatrixMultiply` / MPS attention for performance.
- `flash_attention_v2` consumes the executor's token-major layout directly
  (Q/Out `[batch, seq_q, n_heads, head_dim]`, K/V `[batch, seq_k, n_kv_heads,
  head_dim]`) and masks causally by logical position — the same convention as
  the CPU kernel. `runtime_test_metal_transformer` checks Metal prefill/decode
  logits numerically against the CPU reference (max err < 1e-5).
- `flash_attention_quant` (D3) keeps K/V in KV-cache-type storage (all 8 cache
  types) and dequants on the fly — the block formulas are 1:1 copies of the D1
  `dequant_transpose_*` kernels — with the same token-major layout and
  logical-position causal mask. Pinned bit-exact against `flash_attention_v2`
  (and within 1e-6 of the CPU quantized dispatch) by
  `runtime_test_quantized_flash_attention`.
- `paged_attention_v2` (Q2) is the DECODE fast path: one query token per slot
  at the tail of its context, reading K/V directly from the
  `llama_kv_cache_view`'s contiguous FP32 pools (block b at
  `b * n_layers * n_kv_heads * head_dim * block_size`, (offset, layer) at
  `(offset * n_layers + layer) * n_kv_heads * head_dim`), following the
  per-token block/offset tables so it stays correct across defrag and shared
  blocks. The cache holds exactly the causal prefix, so it attends to every
  cached token with NO mask (a gap — table entry -1 — stops the scan). GQA by
  division, online softmax with both exponents relative to the running max
  (raw `exp(score)` overflows at score > ~88 and loses significance well
  before that in fp32). FP32 cache and `head_dim <= 128` only; 32 lanes per
  (slot, head) threadgroup, dispatched via `dispatchThreadgroups`
  (`dispatchThreads` would silently dispatch nothing when `n_slots < 32`).
  Advertised via `capabilities().paged_attention_cache`; the executor routes
  to it for single-group single-token steps with a dense FP32 prefix (see
  `runtime/README.md`). Pinned by `backend_test_paged_attention_cache`
  (GQA 8:2 multi-block, MHA partial block, empty ctx, gap semantics,
  realistic N(0,1) magnitudes, multi-slot) against a CPU reference.
  `paged_attention_v1` is dead (never routed, and its score loop reads
  uninitialized thread-local memory) — kept only for the CUDA interface
  mirror.

## Integration

`BackendFactory` constructs a backend, reads its `capabilities()`, and routes ops
there. When Metal is unavailable (`HAVE_METAL` undefined, no Metal device, or
`MTLCreateSystemDefaultDevice()` returns nil), `is_available()` returns false and
the factory falls back to the CPU backend.
