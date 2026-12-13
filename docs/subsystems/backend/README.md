# Backend Subsystem

The device-abstraction layer: one interface (`IBackend`), capability-based
registration and routing (`BackendFactory`), and three implementations —
**CPU** (always present; the universal fallback and the numeric reference),
**Metal** (Apple GPUs, MSL kernels), and **CUDA** (opt-in,
`-DENABLE_CUDA=ON`).

The engine's single dispatch point is `BackendFactory::best_backend()`
(used by `llama_context`); weights and KV land on the chosen backend's
allocator, and the runtime executor checks that backend's capabilities per
operation, falling back to host paths where a backend falls short.

## Where the code lives

| File | Responsibility |
|------|----------------|
| `include/tekom/backend/backend.h` | `KernelCapability`, `IBackend` (the interface), and the static `Backend` struct — the inline CPU kernels shared with the host-fallback paths |
| `include/tekom/backend/backend_factory.h` | `BackendFactory` singleton: detection, capability routing, `TEKOM_BACKEND` pin |
| `include/tekom/backend/cpu/cpu_backend.h` | `CpuBackend` — 17 hoisted GEMV kernels, uniform dequant fallback, fused kernels |
| `include/tekom/backend/cpu/cpu_allocator.h` + `src/backend/cpu/cpu_allocator.cpp` | `CpuMemoryAllocator` (malloc/free) |
| `include/tekom/backend/metal/metal_backend.h` + `src/backend/metal/` | Metal implementation — detailed in [metal/README.md](metal/README.md) |
| `include/tekom/backend/cuda/cuda_backend.h` + `src/backend/cuda/` | CUDA implementation — detailed in [cuda/README.md](cuda/README.md) |
| `include/tekom/backend/gpu_backend.h` + `src/backend/gpu_backend.cpp` | Early `GpuBackend` stub — not wired into `IBackend`, zero references (see Gaps) |

Every backend implements `IMemoryAllocator`
(`include/tekom/core/memory.h`); `IBackend::allocator()` exposes a backend's
own allocator (non-owning pointer; `nullptr` → callers fall back to their own
host allocator).

## Build

- **CPU** — always built.
- **Metal** — auto-detected on Apple hardware (`cmake/Metal.cmake`, APPLE
  gate; `HAVE_METAL`).
- **CUDA** — opt-in: `cmake -DENABLE_CUDA=ON ..` (needs the CUDA toolkit /
  nvcc; `HAVE_CUDA`). No NVIDIA device exists in the development environment —
  the CUDA path is unverified on real hardware.

## Architecture

### 1. `IBackend` — the dispatch surface (`backend.h`)

- **Identity**: `backend_id()` (`"cpu:simd"`, `"metal:gpu"`, `"cuda:0"`),
  `device_type()`.
- **Transfers**: `copy_cpu_to_cpu` (memcpy), `copy_to_device` /
  `copy_from_device` (GPU: allocate + copy + sync; CPU: no-op),
  `copy_device_to_device` (host-staging fallback), `synchronize()`.
- **GPU scopes**: `begin_gpu_scope()` / `end_gpu_scope()` — Metal defers each
  dispatch's blocking wait to the scope end, so a run of dispatches with no
  host read in between costs one sync instead of one per dispatch. Contract:
  while a scope is open, do not host-touch buffers produced by in-scope
  dispatches; scopes must not nest and are not thread-safe.
- **Capabilities**: `capabilities()` → `KernelCapability` — one bool per
  operation, `supports(op_name)` query, `operator|=` merge. Routing keys off
  these (see the matrix below).
- **Dispatch surface**: elementwise (`add`/`mul`/`fill`); matrix (`matmul`,
  `matmul_nk` — B stored `[N,K]`, no host transpose); fused elementwise
  (`rms_norm` ± learned weights, `swiglu`, `swiglu_oai` — the gpt-oss clamped
  variant, `yarn_rope` — standard/NTK/YaRN with host-precomputed freqs +
  mscale); quantized GEMV (`gemv_fp8_e5m2`, plus the generic
  `dispatch_gemv(QuantType, ...)` — the extensible type-switch surface); D1
  dequant+transpose (`dispatch_dequant_transpose` + per-type
  `supports_dequant_transpose(QuantType)`); flash attention (plain, plus
  `flash_attention_quant` — KV stays in cache-type storage, dequantized
  on the fly, bit-exact with the dequantized path); paged attention
  (`paged_attention_cache` — decode straight over the FP32 pools, Metal only;
  `paged_attention_fp8` / `_int8`); fused `rms_norm+gemv` and `add+swiglu`.
  Operations a backend does not implement throw from the base class by
  default; the capability flags keep the router away from them.

### 2. `BackendFactory` — detection and routing (`backend_factory.h`)

- **Registration** (once, at first `instance()`): CUDA (if `HAVE_CUDA` and
  `CudaBackend::is_available()`), Metal (if `MetalBackend::is_available()`),
  CPU (always — the fallback floor).
- **`best_backend()`**: CUDA > Metal > CPU, honoring the `TEKOM_BACKEND` pin.
  This is the engine's single dispatch point (`llama_context.cpp`); weights
  and KV land on that backend's allocator.
- **`select_backend(op, input_devices)`**: device-majority preference (ties:
  CUDA > Metal > CPU), capability-gated, fallback chain
  preferred → CUDA → Metal → CPU. Thread-safe. *No callers today* — the
  runtime routes through `best_backend()` + per-op capability checks instead
  (see Gaps).
- **`TEKOM_BACKEND=cpu|metal|cuda`** (case-insensitive): pins
  `best_backend()` for reproducible oracle comparisons. An unknown value —
  or one naming an unavailable backend — fails loudly at factory init: a knob
  that silently ignores its value would make comparison runs quietly
  untrustworthy.
- `summary()` prints the registered backends and their headline capabilities.

### 3. Capability matrix (as advertised in source)

| Capability | CPU | Metal | CUDA |
|---|---|---|---|
| add / mul / fill / matmul | ✓ | ✓ | ✓ |
| rms_norm / swiglu | ✓ | ✓ | ✓ |
| yarn_rope | ✓ reference per-pair math | ✓ | ✗ — the old kernel was layout-wrong and unverified; the executor uses the host RoPE path (D4) |
| gemv_fp8_e5m2 | ✓ | ✓ | ✓ |
| gemv (generic type-switch) | ✓ 17 hoisted + uniform fallback | ✓ Q8_0/Q4_0/FP8 dedicated, dequant+matmul fallback | ✗ not implemented |
| dequant_weight (D1) | ✗ — the dispatcher's CPU dequant path IS the reference | ✓ 24 fused types (22 GEMV-covered + Q2_0 + NVFP4) | ✗ |
| matmul_nk | ✓ host transpose, behavior-identical | ✓ native `[N,K]` | ✗ (host-transpose path) |
| flash_attention | ✓ naive O(N²) | ✓ MSL | ✓ head-by-head |
| flash_attention_quant (D3) | ✓ dequant rows → naive 3-pass | ✓ | ✗ |
| paged_attention_cache | ✗ | ✓ decode fast path over the FP32 pools | ✗ |
| paged_attention_fp8 / int8 | ✗ logging stub | ✗ stub | **advertised, but the bodies are unwired stubs** (see Gaps) |
| fused_rms_norm_gemv / fused_add_swiglu | ✓ | ✓ | ✓ |

### 4. CPU backend — the universal fallback (`cpu_backend.h`)

- Elementwise ops delegate to the static `Backend` struct (the inline kernels
  in `backend.h`, shared with the host-fallback paths).
- **matmul**: row-parallel — for `M*K*N ≥ 35M` the rows split across
  `min(hw, min(M, 8))` threads (ADR 0011 ceiling: the same kernel runs per
  row chunk and rows are disjoint, so results are bit-identical to the serial
  call by construction; below the threshold it stays serial — thread spawn
  costs ~50–100 µs).
- **matmul_nk**: host transpose into a `thread_local` scratch buffer (reused
  across calls — a fresh vector would malloc + first-touch K*N*4 bytes per
  GEMM), then matmul.
- **gemv**: FP32 → matmul; FP8_E5M2 → dedicated kernel; **17 hoisted
  dedicated kernels** (Q4_0, Q8_0, Q4_K, Q5_K, Q6_K, Q8_K, Q5_1, BF16, IQ4_NL,
  IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS — block scales
  decoded once per block for speed). Everything else `can_dequant` covers runs
  through the uniform per-element GEMV over `core/quant_block`'s
  `dequant_element` — the numeric reference. A type that cannot be dequantized
  throws `"unimplemented quantization type on CPU"`.
- **yarn_rope**: reference per-pair rotation — bit-identical to the executor's
  host `apply_rope`; serial; cos/sin computed per pair (no table).
- **flash_attention**: naive O(N²) fallback. **flash_attention_quant**:
  dequantize the K/V rows, then the naive 3-pass path.
- **paged_attention_fp8 / int8**: logging stubs (`caps` false — never routed).
- **allocator**: `CpuMemoryAllocator` = malloc/free.

### 5. Metal & CUDA

- **Metal** (`metal_backend.mm` + dispatch/shader TUs): MSL kernels compiled
  at runtime, command queue, `MetalMemoryAllocator` (with a scratch
  free-list), GPU scopes, quantized GEMV/GEMM dispatch, fused dequant+transpose
  (24 types), and the decode fast path over the FP32 pools
  (`paged_attention_cache`). Details, shader inventory, and gaps:
  [metal/README.md](metal/README.md).
- **CUDA** (`cuda_backend.cpp` + `cuda_kernels.cu`): streams,
  `CudaMemoryAllocator`, a naive matmul, head-by-head flash attention, and
  FP8/INT8 paged-attention kernels that exist but are not wired through the
  dispatch layer. Details and gaps: [cuda/README.md](cuda/README.md).

## How a computation flows

1. `llama_context` asks `BackendFactory::instance().best_backend()` (honoring
   `TEKOM_BACKEND`); that backend's `allocator()` hosts the weights and KV.
2. The runtime executor calls `dispatch_*` on it per operation, checking
   `capabilities()` where a fallback exists: host RoPE when `yarn_rope` is
   absent (CUDA), the dequant+matmul path when `gemv`/`dequant_weight` are
   absent, staged flash attention when `paged_attention_cache` is absent, and
   so on (`executor_attention.cpp`, `weight_dispatcher.cpp`).
3. GPU backends batch their dispatches inside a GPU scope — one sync per
   scope instead of one per dispatch.

## Gaps / caveats

- **CUDA advertises `paged_attention_fp8`/`int8` (caps true) but their
  dispatch bodies are unwired stubs** — the router would send those operations
  to CUDA and get a logged no-op. Fix by wiring the kernels or setting the
  caps false. (Unverifiable on this machine — no NVIDIA device.)
- **`--ngl` / `n_gpu_layers` is parsed and carried in the model config but
  never consumed**: backend selection is all-or-nothing via `best_backend()`.
  Per-layer offload counts are future work.
- **`select_backend(op, devices)` has no callers** — the device-majority
  routing it implements is exercised only by its own unit-level intent; the
  live path is `best_backend()` + executor capability checks. Kept as the
  future per-op routing seam.
- CPU `paged_attention_fp8`/`int8` are logging stubs (caps false — never
  routed); the base-class defaults for `dispatch_dequant_transpose`,
  `dispatch_matmul_nk`, `dispatch_flash_attention_quant`, and the paged
  dispatches throw, with capability gating keeping callers away.
- CPU matmul row-parallelism is the ADR 0011 ceiling; the static kernel
  itself (no SIMD tiling) is the next perf lever.
- `gpu_backend.h`/`.cpp`: the early `GpuBackend` stub — not wired into
  `IBackend`, zero references anywhere. Dead; remove when convenient.
- CUDA's naive matmul (production would use cuBLAS or a tiled kernel),
  head-by-head flash attention with the fixed `seq_k > 2048` split heuristic,
  and Metal's 4× FP32 dequant-fallback copy are each detailed in their
  subsystem READMEs.

## Integration

- `llama_context` (model subsystem): the single dispatch point + the
  allocator that hosts weights/KV.
- Runtime executor: per-op dispatch with capability-checked host fallbacks.
- Tests construct backends directly (`CpuBackend` / `MetalBackend`) for
  CPU↔Metal parity checks; `TEKOM_BACKEND` pins oracle-comparison runs.
- `examples/custom_backend` is a guided tour of the factory API (queries the
  registered backends, prints IDs/device types/`summary()`) — it does not
  register a new backend; registration lives in `BackendFactory`'s
  constructor.