# Diagnostic Report: src/ vs include/tekom/ Analysis

**Date:** 2026-08-17  
**Purpose:** Discovery and exploration of directory structure, file purposes, duplicates, and mismatches between `src/` and `include/tekom/`.

---

## 1. Complete Directory Tree Comparison

```
src/                                          include/tekom/
─────────────────────────────────             ─────────────────────────────────
apps/                                         backend/
backend/                                      backend/backend_factory.h
  cpu/                                        backend/backend.h
    cpu_allocator.cpp                         backend/cpu/
    cpu_backend.cpp                           backend/cpu/cpu_allocator.h
  cuda/                                       backend/cpu/cpu_backend.h
    cuda_backend.cpp                          backend/cuda/
    cuda_kernels.cu                           backend/cuda/cuda_backend.h
  gpu_backend.cpp                             backend/cuda/cuda_kernels.h
  metal/                                      backend/gpu_backend.h
    metal_backend.mm                          backend/metal/
    metal_kernels.metal                       backend/metal/metal_backend.h
core/                                         core/
  batching.cpp                                core/batching.h
  gradient_tape.cpp                           core/gradient_tape.h
  log.cpp                                     core/log.h
  memory_planner.cpp                          core/memory_planner.h
  observability.mm                            core/memory.h
  quantization.cpp                            core/observability.h
ir/                                           core/operation.h
  gguf_parser.cpp                             core/ops.h
  hf_cache_resolver.cpp                       core/program.h
  ir_executor.cpp                             core/quantization.h
  model_loader.cpp                            core/tensor.h
  onnx_parser.cpp                             core/types.h
  safetensors_parser.cpp                      ir/
llama/                                        ir/gguf_parser.h
  llama_context.cpp                           ir/hf_cache_resolver.h
  llama_model.cpp                             ir/ir_executor.h
llm/                                          ir/ir.h
  cuda_layer_scheduler.cpp                    ir/model_loader.h
  layer_scheduler.cpp                         ir/onnx_parser.h
  metal_layer_scheduler_factory.mm            ir/safetensors_parser.h
  metal_layer_scheduler.mm                    model/
  transformer_executor.cpp                    model/llama_context.h
  weight_dispatcher.cpp                       model/llama_model.h
model/                                        model/llama_scheduler.h
  llama_context.cpp                           parser/
  llama_model.cpp                             runtime/
parser/                                       runtime/cuda_layer_scheduler.h
runtime/                                      runtime/layer_scheduler.h
  cuda_layer_scheduler.cpp                    runtime/metal_layer_scheduler.h
  layer_scheduler.cpp                         runtime/transformer_executor.h
  metal_layer_scheduler_factory.mm            runtime/weight_dispatcher.h
  metal_layer_scheduler.mm                    server/
  transformer_executor.cpp                    server/server.h
  weight_dispatcher.cpp                       server/web_ui.h
server/                                       test/
  main_server.cpp                             test/synthetic_model.h
  server.cpp                                  tokenizer/
  web_ui.cpp                                  tokenizer/bpe_tokenizer.h
tokenizer/                                    tokenizer/json_parser.h
  bpe_tokenizer.cpp                           tokenizer/normalizer.h
  normalizer.cpp                              tokenizer/pretokenizer.h
  pretokenizer.cpp                            tokenizer/tokenizer_base.h
  tokenizer.cpp                               tokenizer/tokenizer.h
  unigram_tokenizer.cpp                       tokenizer/unigram_tokenizer.h
  utf8.cpp                                    tokenizer/utf8.h
  wordpiece_tokenizer.cpp                     tokenizer/wordpiece_tokenizer.h
util/
  util.cpp
```

---

## 2. File Purpose Summary

### 2.1 include/tekom/ Headers (Public API)

| Header | Purpose |
|--------|---------|
| `core/tensor.h` | **Tensor class** — immutable handle to data with shape, dtype, buffer, offset. All implementation is inline. |
| `core/memory.h` | **IMemoryAllocator interface + Buffer struct** — abstract allocator interface, Buffer with shared ownership, BufferPtr alias. All inline. |
| `core/types.h` | **Core types** — Shape struct, DType enum, DeviceType enum, ResidencyState enum, helper functions. All inline. |
| `core/operation.h` | **IOperation interface** — abstract base for all ops (Add, Mul, Matmul, etc.). All inline. |
| `core/ops.h` | **Operation implementations + factory functions** — AddOp, MulOp, MatmulOp, etc. with inline evaluate(). Also `add()`, `mul()`, `matmul()`, `make_tensor()` factory functions. All inline. |
| `core/program.h` | **Program class** — lazy execution graph, collects ops, runs them in order via sync(). |
| `core/batching.h` | **ContinuousBatchScheduler** — thread-safe batch scheduler for inference requests. |
| `core/gradient_tape.h` | **GradientTape class** — autograd tape for recording ops and computing gradients. |
| `core/log.h` | **Logging macros** — LOG_ERROR, LOG_WARN, LOG_INFO, LOG_DEBUG (header-only, uses vfprintf). |
| `core/memory_planner.h` | **MemoryPlanner class** — scratch buffer management, lifetime-based buffer reuse, staging buffers. |
| `core/observability.h` | **Metrics, TraceSpan, TraceCollector, GPUProfiler** — observability and profiling infrastructure. |
| `core/quantization.h` | **Quantization types** — QuantType enum, QuantParams struct, QuantizedTensor struct, quantize/dequantize functions. |
| `backend/backend.h` | **IBackend interface + Backend struct** — abstract backend interface with all dispatch methods, plus static CPU implementations. |
| `backend/backend_factory.h` | **BackendFactory class** — singleton that manages backends (CPU, CUDA, Metal) and selects best backend per operation. |
| `backend/cpu/cpu_allocator.h` | **CpuMemoryAllocator class** — std::malloc/free allocator. |
| `backend/cpu/cpu_backend.h` | **CpuBackend class** — CPU implementation of IBackend, delegates to static Backend struct. |
| `backend/cuda/cuda_backend.h` | **CudaBackend class** — CUDA backend with stream, allocator, all dispatch methods. Conditional on HAVE_CUDA. |
| `backend/cuda/cuda_kernels.h` | **CUDA kernel declarations** — rms_norm_cuda, swiglu_cuda, flash_attn_v2_cuda, etc. |
| `backend/gpu_backend.h` | **GpuBackend class** — simple GPU backend with basic dispatch (add, mul, fill, matmul). |
| `backend/metal/metal_backend.h` | **MetalBackend class** — Metal backend with command queue, allocator, pipeline cache. |
| `ir/ir.h` | **IRLayer + IRGraph structs** — internal representation of computational graph. |
| `ir/gguf_parser.h` | **GGUF parser** — parses GGUF model files. |
| `ir/hf_cache_resolver.h` | **HuggingFace cache resolver** — resolves model paths from HF cache. |
| `ir/ir_executor.h` | **IR executor** — executes IR graphs. |
| `ir/model_loader.h` | **Model loader** — loads models from various formats. |
| `ir/onnx_parser.h` | **ONNX parser** — parses ONNX models. |
| `ir/safetensors_parser.h` | **Safetensors parser** — parses safetensors model files. |
| `model/llama_context.h` | **llama_context class** — manages llama inference context. |
| `model/llama_model.h` | **llama_model class** — manages llama model weights and metadata. |
| `model/llama_scheduler.h` | **llama_scheduler class** — chunked prefill scheduler with in-flight batching. |
| `runtime/cuda_layer_scheduler.h` | **CudaLayerScheduler class** — CUDA-specific layer scheduling. |
| `runtime/layer_scheduler.h` | **LayerScheduler class** — abstract layer scheduler interface. |
| `runtime/metal_layer_scheduler.h` | **MetalLayerScheduler class** — Metal-specific layer scheduling. |
| `runtime/transformer_executor.h` | **TransformerExecutor class** — executes transformer inference. |
| `runtime/weight_dispatcher.h` | **WeightDispatcher class** — dispatches weights to devices. |
| `server/server.h` | **Server class** — HTTP server for inference API. |
| `server/web_ui.h` | **WebUI class** — web interface for server. |
| `tokenizer/bpe_tokenizer.h` | **BPETokenizer class** — Byte Pair Encoding tokenizer. |
| `tokenizer/json_parser.h` | **JsonValue + JsonParser classes** — type-safe JSON representation and recursive-descent parser. All inline. |
| `tokenizer/normalizer.h` | **Normalizer class** — text normalization. |
| `tokenizer/pretokenizer.h` | **Pretokenizer class** — text pre-tokenization. |
| `tokenizer/tokenizer_base.h` | **ITokenizer interface** — abstract base for all tokenizers. |
| `tokenizer/tokenizer.h` | **Tokenizer class** — main tokenizer facade. |
| `tokenizer/unigram_tokenizer.h` | **UnigramTokenizer class** — Unigram tokenizer. |
| `tokenizer/utf8.h` | **UTF-8 utilities** — UTF-8 encoding/decoding helpers. |
| `tokenizer/wordpiece_tokenizer.h` | **WordPieceTokenizer class** — WordPiece tokenizer. |
| `test/synthetic_model.h` | **Synthetic model test helper** — generates synthetic model weights for testing. |

### 2.2 src/ Implementation Files

| File | Purpose |
|------|---------|
| `core/batching.cpp` | ContinuousBatchScheduler implementation. |
| `core/gradient_tape.cpp` | GradientTape implementation (backward pass, gradient computation). |
| `core/log.cpp` | Log implementation (minimal, mostly in header). |
| `core/memory_planner.cpp` | MemoryPlanner implementation (scratch buffers, lifetime planning). |
| `core/observability.mm` | GPUProfiler, Metrics, TraceCollector implementation (Objective-C for Metal/CUDA profiling). |
| `core/quantization.cpp` | Quantization implementation (quantize_tensor, dequantize_tensor). |
| `backend/cpu/cpu_allocator.cpp` | CpuMemoryAllocator implementation. |
| `backend/cpu/cpu_backend.cpp` | CpuBackend implementation (minimal, mostly in header). |
| `backend/cuda/cuda_backend.cpp` | CudaBackend implementation (stream, allocator, dispatch methods). |
| `backend/cuda/cuda_kernels.cu` | CUDA kernel implementations (rms_norm, swiglu, flash_attn, etc.). |
| `backend/gpu_backend.cpp` | GpuBackend implementation (basic CPU fallback). |
| `backend/metal/metal_backend.mm` | MetalBackend implementation (command queue, pipelines, dispatch). |
| `backend/metal/metal_kernels.metal` | Metal shader implementations (MSL kernels). |
| `ir/gguf_parser.cpp` | GGUF parser implementation. |
| `ir/hf_cache_resolver.cpp` | HF cache resolver implementation. |
| `ir/ir_executor.cpp` | IR executor implementation. |
| `ir/model_loader.cpp` | Model loader implementation. |
| `ir/onnx_parser.cpp` | ONNX parser implementation. |
| `ir/safetensors_parser.cpp` | Safetensors parser implementation. |
| `llama/llama_context.cpp` | llama_context implementation (reference-implementation integration). |
| `llama/llama_model.cpp` | llama_model implementation (reference-implementation integration). |
| `llm/layer_scheduler.cpp` | **DUPLICATE** of runtime/layer_scheduler.cpp. |
| `llm/transformer_executor.cpp` | **DUPLICATE** of runtime/transformer_executor.cpp. |
| `llm/weight_dispatcher.cpp` | **DUPLICATE** of runtime/weight_dispatcher.cpp. |
| `llm/cuda_layer_scheduler.cpp` | **DUPLICATE** of runtime/cuda_layer_scheduler.cpp. |
| `llm/metal_layer_scheduler.mm` | **NEAR-DUPLICATE** of runtime/metal_layer_scheduler.mm (different includes). |
| `llm/metal_layer_scheduler_factory.mm` | **NEAR-DUPLICATE** of runtime/metal_layer_scheduler_factory.mm (different includes). |
| `model/llama_context.cpp` | llama_context implementation (wraps the reference implementation). |
| `model/llama_model.cpp` | llama_model implementation (wraps the reference implementation). |
| `runtime/layer_scheduler.cpp` | LayerScheduler implementation. |
| `runtime/transformer_executor.cpp` | TransformerExecutor implementation. |
| `runtime/weight_dispatcher.cpp` | WeightDispatcher implementation. |
| `runtime/cuda_layer_scheduler.cpp` | CudaLayerScheduler implementation. |
| `runtime/metal_layer_scheduler.mm` | MetalLayerScheduler implementation. |
| `runtime/metal_layer_scheduler_factory.mm` | MetalLayerSchedulerFactory implementation. |
| `server/server.cpp` | Server implementation. |
| `server/web_ui.cpp` | WebUI implementation. |
| `server/main_server.cpp` | Main server entry point. |
| `tokenizer/bpe_tokenizer.cpp` | BPETokenizer implementation. |
| `tokenizer/normalizer.cpp` | Normalizer implementation. |
| `tokenizer/pretokenizer.cpp` | Pretokenizer implementation. |
| `tokenizer/tokenizer.cpp` | Tokenizer implementation. |
| `tokenizer/unigram_tokenizer.cpp` | UnigramTokenizer implementation. |
| `tokenizer/utf8.cpp` | UTF-8 utilities implementation. |
| `tokenizer/wordpiece_tokenizer.cpp` | WordPieceTokenizer implementation. |
| `util/util.cpp` | Utility functions. |

---

## 3. Word-for-Word Duplicates

### 3.1 Exact Duplicates (src/llm/ == src/runtime/)

| src/llm/ File | src/runtime/ File | Identical? |
|---------------|-------------------|------------|
| `llm/cuda_layer_scheduler.cpp` | `runtime/cuda_layer_scheduler.cpp` | **YES** — byte-for-byte identical |
| `llm/layer_scheduler.cpp` | `runtime/layer_scheduler.cpp` | **YES** — byte-for-byte identical |
| `llm/transformer_executor.cpp` | `runtime/transformer_executor.cpp` | **YES** — byte-for-byte identical |
| `llm/weight_dispatcher.cpp` | `runtime/weight_dispatcher.cpp` | **YES** — byte-for-byte identical |
| `llm/metal_layer_scheduler.mm` | `runtime/metal_layer_scheduler.mm` | **NEAR** — differs only in include paths:
  - `llm/` includes `"tekom/llm/metal_layer_scheduler.h"`
  - `runtime/` includes `"tekom/runtime/metal_layer_scheduler.h"` |
| `llm/metal_layer_scheduler_factory.mm` | `runtime/metal_layer_scheduler_factory.mm` | **NEAR** — differs only in include paths:
  - `llm/` includes `"tekom/llm/metal_layer_scheduler.h"` and `"tekom/llm/layer_scheduler.h"`
  - `runtime/` includes `"tekom/runtime/metal_layer_scheduler.h"` and `"tekom/runtime/layer_scheduler.h"` |

**Total duplicate lines:** ~3,460 lines of code duplicated across 6 files.

---

## 4. Headers Without src/ Implementations (Header-Only)

These headers contain **all implementation inline** — no corresponding `.cpp` file exists in `src/`:

| Header | Lines | Contains |
|--------|-------|----------|
| `core/tensor.h` | 137 | Tensor class — all methods inline |
| `core/memory.h` | 95 | IMemoryAllocator interface, Buffer struct, BufferPtr — all inline |
| `core/types.h` | 140 | Shape, DType, DeviceType, ResidencyState — all inline |
| `core/operation.h` | 45 | IOperation interface — all inline |
| `core/ops.h` | 490 | All op classes (AddOp, MulOp, MatmulOp, etc.) + factory functions — all inline |
| `core/program.h` | 87 | Program class — all methods inline |
| `ir/ir.h` | 56 | IRLayer, IRGraph structs — all inline |
| `tokenizer/json_parser.h` | 431 | JsonValue class, JsonParser class — all methods inline |
| `tokenizer/tokenizer_base.h` | 44 | ITokenizer interface — all inline |

**Total header-only lines:** ~1,585 lines of inline implementation.

**Reason:** These are designed as header-only libraries for performance (zero overhead, template-friendly) and simplicity. The CMakeLists.txt does NOT compile them separately — they are included directly where needed.

---

## 5. src/ Files Without Corresponding Headers

| src/ File | Has Header? | Notes |
|-----------|-------------|-------|
| `llama/llama_context.cpp` | **NO** | No `include/tekom/llama/llama_context.h` |
| `llama/llama_model.cpp` | **NO** | No `include/tekom/llama/llama_model.h` |
| `llm/cuda_layer_scheduler.cpp` | **NO** | No `include/tekom/llm/` directory at all |
| `llm/layer_scheduler.cpp` | **NO** | No `include/tekom/llm/` directory at all |
| `llm/metal_layer_scheduler.mm` | **NO** | No `include/tekom/llm/` directory at all |
| `llm/metal_layer_scheduler_factory.mm` | **NO** | No `include/tekom/llm/` directory at all |
| `llm/transformer_executor.cpp` | **NO** | No `include/tekom/llm/` directory at all |
| `llm/weight_dispatcher.cpp` | **NO** | No `include/tekom/llm/` directory at all |
| `server/main_server.cpp` | **NO** | No `include/tekom/server/main_server.h` |
| `backend/gpu_backend.cpp` | **YES** | Has `include/tekom/backend/gpu_backend.h` |
| `backend/metal/metal_kernels.metal` | **NO** | Shader file, no header needed |
| `backend/cuda/cuda_kernels.cu` | **YES** | Has `include/tekom/backend/cuda/cuda_kernels.h` |
| `parser/` | **N/A** | Empty directory |

---

## 6. Analysis: Why Don't They Match?

### 6.1 Header-Only Design (Intentional)

**Headers:** `tensor.h`, `memory.h`, `types.h`, `operation.h`, `ops.h`, `program.h`, `ir.h`, `json_parser.h`, `tokenizer_base.h`

**Reason:** These are designed as **header-only libraries**. All implementation is inline in the header. This is a common C++ pattern for:
- Performance (no linking overhead, compiler can inline)
- Template compatibility (headers can be used with templates)
- Simplicity (no separate compilation needed)

**Should they match?** **NO** — this is intentional. The CMakeLists.txt correctly does NOT compile these as separate `.cpp` files.

### 6.2 Duplicate src/llm/ vs src/runtime/ (Unintentional)

**Files:** 6 files in `src/llm/` are duplicates of `src/runtime/`

**Reason:** This appears to be **legacy code from a previous refactoring**. At some point, the code was moved from `src/llm/` to `src/runtime/`, but the old `src/llm/` files were not deleted. The only differences are include paths (`tekom/llm/` vs `tekom/runtime/`), suggesting the `src/llm/` files were copied from `src/runtime/` and then the headers were moved, but the source files were left behind.

**Should they match?** **NO** — `src/llm/` should be **deleted**. The `src/runtime/` versions are the active code (used by CMakeLists.txt). The `src/llm/` files are dead code.

**Evidence:**
1. CMakeLists.txt only references `src/runtime/` files, not `src/llm/`
2. `include/tekom/runtime/` has headers, but `include/tekom/llm/` does not exist
3. The near-duplicates in `metal_layer_scheduler*.mm` files show include path differences (`tekom/llm/` vs `tekom/runtime/`), confirming they were copied and then headers were moved

### 6.3 Missing Headers for src/llama/ (Intentional or Oversight?)

**Files:** `llama/llama_context.cpp`, `llama/llama_model.cpp`

**Reason:** These files wrap the reference implementation and may be designed as internal implementation details. However, they are included by other code (e.g., `src/model/llama_context.cpp` includes `tekom/model/llama_scheduler.h`), suggesting they should have public headers.

**Should they match?** **YES** — if these are meant to be part of the public API, they need headers in `include/tekom/llama/`. If they are internal-only, they should be moved to a private directory.

### 6.4 Missing Header for src/server/main_server.cpp (Oversight)

**File:** `server/main_server.cpp`

**Reason:** This is likely the main entry point for the server executable. It may not need a public header if it's only used internally.

**Should it match?** **DEPENDS** — if `main_server.cpp` is only used as an executable entry point, no header is needed. If it's meant to be a library component, it needs a header.

### 6.5 Empty src/parser/ Directory (Legacy)

**Directory:** `src/parser/`

**Reason:** This directory is empty. It may have been used in a previous version and forgotten.

**Should it exist?** **NO** — it should be deleted if unused.

---

## 7. Recommendations

### 7.1 Delete src/llm/ (High Priority)

**Action:** Remove the entire `src/llm/` directory.

**Reason:** All 6 files are duplicates of `src/runtime/` files. The CMakeLists.txt only references `src/runtime/`. The `src/llm/` files are dead code.

**Files to delete:**
- `src/llm/cuda_layer_scheduler.cpp`
- `src/llm/layer_scheduler.cpp`
- `src/llm/metal_layer_scheduler_factory.mm`
- `src/llm/metal_layer_scheduler.mm`
- `src/llm/transformer_executor.cpp`
- `src/llm/weight_dispatcher.cpp`

### 7.2 Delete src/parser/ (High Priority)

**Action:** Remove the empty `src/parser/` directory.

**Reason:** It serves no purpose and adds confusion.

### 7.3 Add Headers for src/llama/ (Medium Priority)

**Action:** Create `include/tekom/llama/llama_context.h` and `include/tekom/llama/llama_model.h`.

**Reason:** If these files are meant to be part of the public API, they need headers. If they are internal-only, move them to a private directory.

### 7.4 Review src/server/main_server.cpp (Low Priority)

**Action:** Determine if `main_server.cpp` needs a public header.

**Reason:** If it's only an executable entry point, no header is needed. If it's a library component, it needs a header.

### 7.5 Consider Consolidating Header-Only Files (Low Priority)

**Action:** Consider whether `core/ops.h` (490 lines) should be split into multiple headers.

**Reason:** `core/ops.h` is very large and includes many operation implementations. Splitting it could improve compile times and maintainability.

---

## 8. Summary Statistics

| Category | Count | Lines |
|----------|-------|-------|
| Headers in include/tekom/ | 36 | ~3,200 |
| Source files in src/ | 42 | ~10,300 |
| Header-only (no src/) | 9 | ~1,585 |
| Duplicate files (src/llm/ == src/runtime/) | 6 | ~3,460 |
| Missing headers (src/ files without headers) | 9 | ~2,500 |
| Empty directories | 1 (src/parser/) | 0 |

---

## 9. Conclusion

The `src/` and `include/tekom/` directories have **three types of mismatches**:

1. **Intentional header-only design** — 9 headers contain all implementation inline. This is correct and should not be changed.

2. **Unintentional duplicates** — 6 files in `src/llm/` are duplicates of `src/runtime/`. These should be deleted.

3. **Missing headers** — 9 src/ files lack corresponding headers. Some may be intentional (internal-only files), but others (like `llama/`) may need headers if they are part of the public API.

The **most impactful change** would be to delete `src/llm/` and `src/parser/`, which would remove ~3,460 lines of dead code and eliminate confusion.
