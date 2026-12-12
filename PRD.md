# Product Requirements Document — tekom Engine

**Version:** 0.4.0
**Language:** C++17
**Build System:** CMake
**Status:** Current — derived from source code analysis (2026-09-12)

---

## Executive Summary

This PRD has been updated from v0.2.0 (2026-08-02) to v0.3.0 (2026-08-17). The most significant change is a **namespace and project rename** from `mlx_engine` to `tekom`, reflecting the engine's rebranding. The architecture has evolved substantially:

- **New inference pipeline**: A `TransformerExecutor` + `LayerScheduler` + `WeightDispatcher` stack now orchestrates actual GPU/CPU inference, replacing the previous synthetic-logits demo mode.
- **Backend factory**: A `BackendFactory` singleton provides intelligent device-aware dispatch with `KernelCapability` queries and transparent CPU fallback.
- **Memory planning**: A `MemoryPlanner` with scratch buffers and tensor lifetime analysis has been added.
- **GPU residency tracking**: `GpuTensorTracker` manages tensor residency across CPU/GPU boundaries.
- **Quantization-aware weights**: `WeightDispatcher` preserves GGUF quantization metadata (Q4_0, Q8_0, FP8) and dispatches to appropriate GEMV kernels.
- **Async execution**: `AsyncHandle` and async prefill/decode variants enable overlapping compute and transfers.
- **Expanded sampling**: DRY penalties, `penalty_range`, and `prev_tokens` tracking added to `llama_sampling_params`.
- **Server enhancements**: `chat_completion_request` now includes `response_format`, `grammar`, `frequency_penalty`, `presence_penalty`, `repeat_penalty`, and full Anthropic-compatible fields.
- **Server tokenizer integration**: `llama_server::tokenize()` / `detokenize()` now route through the model's real `Tokenizer` (BPE/WordPiece/Unigram) whenever a model is loaded — the previous identity/hash demo tokenizer is retained only as an explicit fallback for no-model / demo mode. `start_async()` now loads the model's tokenizer at startup (with a vocab-size warning on mismatch), and the chat/completions/messages handlers surface tokenization failures as `500` errors.
- **Bug fixes**: KV cache indexing, RoPE sequence length, FFN RMSNorm, and ASan heap buffer overflow fixes.

---

## Change Log

| Version | Date | Changes |
|---------|------|---------|
| 0.1.0 | Initial | Draft derived from source code analysis. |
| 0.2.0 | 2026-08-02 | Updated assumptions and gaps section based on full source review. Added tokenizer library integration status. Corrected YaRN RoPE scaling status. Added scheduler implementation status. Added server request size limit. Added A-9 through A-11 assumptions. Added R-7 review item. |
| 0.3.0 | 2026-08-17 | **Namespace rename**: `mlx_engine` → `tekom`. **Project rename**: CMake project `mlx_engine` → `tekom`. **New inference pipeline**: `TransformerExecutor`, `LayerScheduler`, `WeightDispatcher`, `GpuTensorTracker`. **New backend infrastructure**: `BackendFactory` singleton, `KernelCapability` struct, device transfer methods on `IBackend`. **New memory management**: `MemoryPlanner` with scratch buffers and tensor lifetime analysis. **New types**: `DeviceType`, `ResidencyState`, `ScratchType`, `ScratchBuffer`, `TensorLifetime`, `AsyncHandle`. **Expanded LLM sampling**: DRY penalties, `penalty_range`, `prev_tokens`, `llama_sampling_ctx`. **Server enhancements**: `response_format`, `grammar`, `frequency_penalty`, `presence_penalty`, `repeat_penalty`, `model_alias`, full Anthropic fields. **Bug fixes**: KV cache indexing, RoPE sequence length, FFN RMSNorm, ASan heap buffer overflow. **Removed executables**: `demo_gpu_transformer`, `demo_phase10`, `demo_phase6`. **New test**: `test_transformer_executor`. |
| 0.4.0 | 2026-09-12 | **Server tokenizer integration**: `llama_server::tokenize()`/`detokenize()` route through the model's real `Tokenizer` when a model is loaded; the identity/hash tokenizer is now a demo-mode-only fallback. Added `llama_server::real_tokenizer()` and `llama_server::set_model()`. `start_async()` loads the model's tokenizer at startup with a vocab-size warning; chat/completions/messages handlers return `500` on tokenization failure. **New test**: `test_server_tokenizer` (A–F). |

---

## 1. Project Overview

tekom Engine is a low-level, zero-dependency C++17 machine learning inference engine. It provides:

- An **immutable tensor** abstraction with lazy evaluation via a computation graph (`Program`).
- An **autograd** system (`GradientTape`) for automatic differentiation.
- **Quantization** support for BF16, INT8, and INT4.
- **Multi-backend** execution (CPU, CUDA, Metal) via a strategy-pattern interface with a `BackendFactory` singleton for intelligent dispatch.
- An **IR (Internal Representation)** layer with parsers for ONNX, GGUF, and Safetensors model formats.
- A **tokenizer library** supporting BPE, WordPiece, and Unigram algorithms with normalizer, pretokenizer, and JSON config loading.
- **LLM-specific** components: model loading, KV-cache management (PagedAttention), token sampling (with DRY penalties), weight dispatching, and chunked prefill scheduling.
- A **TransformerExecutor** + **LayerScheduler** pipeline for actual GPU/CPU inference (replacing the previous synthetic-logits demo mode).
- A **MemoryPlanner** for tensor lifetime analysis and scratch buffer management.
- A **GpuTensorTracker** for GPU residency management.
- A **standalone HTTP server** (`llama_server`, built as the `tekom_server` static library with CLI entry point `src/server/main_server.cpp`; no CMake executable target wires it into a binary yet) exposing OpenAI-compatible (`/v1/chat/completions`, `/v1/completions`, `/v1/models`) and Anthropic-compatible (`/v1/messages`) APIs, with SSE streaming and a web chat UI.

The project is organized in phases (Phase 5 through Phase 9), with each phase adding a layer of capability. There is no web framework dependency, no external ML library, and no test framework — verification is done via inline assertions in the six example executables (`hello_tensor`, `tokenize`, `load_model`, `chat_completion`, `streaming`, `custom_backend`) and in self-contained test binaries that CMake auto-generates from `tests/<area>/test_*.cpp|.mm` (47 CTest entries named `<area>_<test>`).

---

## 1.1 Change Log (Internal)

| Version | Date | Changes |
|---------|------|---------|
| 0.1.0 | Initial | Draft derived from source code analysis. |
| 0.2.0 | 2026-08-02 | Updated assumptions and gaps section based on full source review. |
| 0.3.0 | 2026-08-17 | Namespace rename `mlx_engine` → `tekom`. New inference pipeline (`TransformerExecutor`, `LayerScheduler`, `WeightDispatcher`). New backend factory and kernel capabilities. New memory planner. New device/residency types. Expanded sampling and server features. Bug fixes for KV cache, RoPE, RMSNorm, ASan. |
| 0.4.0 | 2026-09-12 | Server tokenizer integration: `tokenize()`/`detokenize()` route through the model's real `Tokenizer` when a model is loaded; simplified tokenizer retained only for demo mode. Added `real_tokenizer()`/`set_model()`. `start_async()` loads the tokenizer at startup (vocab-size warning). Tokenization errors surfaced as `500`. New test `test_server_tokenizer`. |

---

## 2. Feature List

| # | Feature / Module | Description |
|---|-----------------|-------------|
| 1 | **Core Tensors & Types** | Immutable `Tensor` objects with shape, dtype, and device metadata; `Shape`, `DType`, `Buffer`, `DeviceType`, `ResidencyState` types. |
| 2 | **Lazy Execution Graph (Program)** | Factory functions register operations into a `Program`; `sync()` executes them in topological order. |
| 3 | **Elementwise & Linear Ops** | `add`, `mul`, `matmul`, `sum`, `relu`, `transpose`, `negate`, `fill` — each with a tape-aware variant. |
| 4 | **Autograd (GradientTape)** | Records forward ops; `backward(output)` computes gradients via reverse-mode automatic differentiation. |
| 5 | **Quantization** | `quantize_tensor` / `dequantize_tensor` for BF16, INT8, and INT4 (block-wise, block_size=32). |
| 6 | **Multi-Backend Dispatch** | `IBackend` interface with CPU, CUDA, and Metal implementations; `BackendFactory` singleton for intelligent dispatch; `KernelCapability` queries. |
| 7 | **Memory Management** | `IMemoryAllocator` strategy interface; `Buffer` RAII struct with `shared_ptr` ownership; `MemoryPlanner` with scratch buffers and tensor lifetime analysis. |
| 8 | **GPU Residency Tracking** | `GpuTensorTracker` manages tensor residency across CPU/GPU boundaries with async transfer support. |
| 9 | **IR (Internal Representation)** | `IRGraph` / `IRLayer` decouples model format from execution; `IRExecutor` compiles IR to Programs. |
| 10 | **Model Parsers** | `GgufParser` (GGUF v2/v3), `SafetensorsParser`, `OnnxParser` — all produce `IRGraph`. |
| 11 | **Hugging Face Cache Resolver** | Discovers and resolves cached HF models on disk via `HF_HOME` / `~/.cache/huggingface/hub`. |
| 12 | **Unified Model Loader** | `ModelLoader` accepts local paths, HF repo IDs, or `hf://` scheme strings; auto-detects format. |
| 13 | **LLM Model (llama_model)** | Loads GGUF/safetensors into `llama_model_meta` (architecture, layers, heads, vocab, RoPE params). |
| 14 | **LLM Context (llama_context)** | KV-cache management, prompt encoding (`encode`), single-token decoding (`decode`), full sequence completion (`complete`). |
| 15 | **PagedAttention KV Cache** | `llama_kv_cache_view` with block allocation, reference counting, virtual-to-physical mapping, defragmentation. |
| 16 | **Token Sampling** | `llama_sampler` with temperature, top-k, top-p, min-p, repetition/dry penalties, and GBNF grammar constraints. |
| 17 | **Request Scheduler** | `llama_scheduler` — continuous batching: priority-ordered admission up to `parallel` KV slots, one batched decode per step (one token per active request), per-request persistent sampler, TTFT/ITL tracking. |
| 18 | **TransformerExecutor** | Orchestrates transformer layer execution on GPU/CPU with prefill, decode, and complete modes; supports async execution. |
| 19 | **LayerScheduler** | `LayerExecutionScheduler` executes the executor's per-layer plan (one op = the whole layer, `build_gpu_layer_plan`). `MetalLayerScheduler` is a synchronous in-order runner on the backend's own queue (a layer's ops are a serial chain — nothing to overlap there); `CudaLayerScheduler` uses streams/events. The base `build_plan` is a documented default returning an empty plan. |
| 20 | **WeightDispatcher** | Quantization-aware weight management; loads weights preserving GGUF quantization types; dispatches to appropriate GEMV kernels. |
| 21 | **HTTP API Server** | `llama_server` with OpenAI + Anthropic endpoints, SSE streaming, API-key auth, configurable parallelism. |
| 22 | **Web UI** | `WebUI` class serves a Tailwind-styled chat interface at `GET /`. |
| 23 | **Observability** | In-memory `Metrics` (counters, gauges, histograms) with Prometheus and JSON export; `TraceCollector` for span-based tracing; GPU profiling (layer/kernel latency, memory bandwidth, VRAM usage). |
| 24 | **Logging** | Structured `LogLevel` (OFF/ERROR/WARN/INFO/DEBUG) with `LOG_INFO`, `LOG_ERROR`, etc. macros. |
| 25 | **Continuous Batching** | TRUE continuous batching (D6, P3): `llama_scheduler` admits up to `parallel` requests, each owning a KV-cache slot, and decodes ALL in-flight requests in ONE executor pass per step (one token per slot, per-slot attention grouping). The server submits every inference request to it and `parallel` also sizes the KV slots. `ContinuousBatchScheduler` (`core/batching.h`) remains the standalone generic priority batch queue (submit/process/collect) — tested, not in the engine's inference path. |
| 26 | **Metal GPU Scopes** | D6 (P5): `IBackend::begin_gpu_scope()`/`end_gpu_scope()` (no-ops off-Metal) let the executor wrap GPU islands (QKV, fill+flash, O-proj+add, qk-norm, gate+up, swiglu, down-proj+add) so each island commits per dispatch but waits ONCE at the island end — ~13 device syncs → ~7 per decode layer, measured 7.9 → 9.6 tokens/s on MiniCPM5-1B (token-identical A/B). In-scope noCopy buffer mappings are cached per (ptr, length) because a fresh `newBufferWithBytesNoCopy` over an address with an in-flight command buffer can observe stale contents on this OS. |

---

## 3. Functional Requirements

### 3.1 Core Tensor System

- **FR-1.1:** The engine MUST represent all data as immutable `Tensor` objects. Operations MUST return new tensors; no in-place mutation of existing tensors.
- **FR-1.2:** Tensors MUST carry shape (`Shape`), dtype (`DType`), device ID, device type (`DeviceType`), residency state (`ResidencyState`), and a `Buffer` (RAII-managed memory).
- **FR-1.3:** Zero-copy views MUST be supported via an `offset_` field on `Tensor`, enabling slices without data duplication.
- **FR-1.4:** `Shape::size()` MUST include overflow protection that throws `std::runtime_error` on dimension product overflow.
- **FR-1.5:** Supported dtypes: `FLOAT32`, `FLOAT16`, `BFLOAT16`, `INT32`, `UINT8`, `INT8`, `INT4`. `INT4` is packed (2 elements per byte).
- **FR-1.6:** `Tensor` MUST expose `device_type()`, `residency()`, `is_pinned()`, `is_scratch()`, `is_staging()`, `num_elements()`, and `nbytes()` accessors.

### 3.2 Lazy Execution Graph

- **FR-2.1:** Factory functions (`add`, `mul`, `matmul`, etc.) MUST register `IOperation` instances into a `Program` without executing them.
- **FR-2.2:** `Program::sync()` MUST execute all registered operations in insertion order (guaranteed topologically valid).
- **FR-2.3:** `Program` MUST optionally accept a `GradientTape` for autograd recording.
- **FR-2.4:** `Program::clear()` MUST discard all registered operations.

### 3.3 Operations

- **FR-3.1:** Supported ops: `Add`, `Mul`, `Matmul`, `Sum`, `Relu`, `Transpose`, `Negate`, `Fill`, `RmsNorm`, `SwiGLU`.
- **FR-3.2:** Each op MUST implement `IOperation` with `inputs()`, `outputs()`, `evaluate()`, and `name()`.
- **FR-3.3:** Each op MUST have a tape-aware counterpart (e.g., `add_tape`, `mul_tape`) that records the operation on a `GradientTape`.
- **FR-3.4:** `Matmul` MUST compute C = A @ B where A is [M×K] and B is [K×N], producing C of shape [M×N].
- **FR-3.5:** `Transpose` MUST swap the last two dimensions.
- **FR-3.6:** `Sum` MUST reduce all elements to a scalar (output shape is empty / scalar).
- **FR-3.7:** Elementwise ops (`add`, `mul`, `fill`, `matmul`, `rms_norm`, `swiglu`) MUST dispatch through `BackendFactory::instance().select_backend()` for device-aware execution. Reduction / shape ops (`sum`, `relu`, `transpose`, `negate`) dispatch through the static `Backend::dispatch_*` entry points (not the factory).

### 3.4 Autograd

- **FR-4.1:** `GradientTape` MUST record forward operations (add, mul, matmul, sum, relu, transpose, negate, fill).
- **FR-4.2:** `tape.backward(output)` MUST compute gradients for all recorded inputs via reverse-mode AD.
- **FR-4.3:** `tape.gradient(x)` MUST return the gradient tensor for input `x`.
- **FR-4.4:** Mul backward MUST snapshot original input values after the forward pass (via `snapshot_mul_inputs()`).
- **FR-4.5:** ReLU backward MUST produce gradient 1 where input > 0, else 0.

### 3.5 Quantization

- **FR-5.1:** `quantize_tensor(input, type, allocator)` MUST return a `QuantizedTensor` wrapping a quantized tensor and its `QuantParams` (scale, zero_point, block_size).
- **FR-5.2:** Supported quantization types: `NONE` (FP32), `BF16`, `INT8` (per-tensor), `INT4` (block-wise, block_size=32). (The enum is `QuantScheme` in `tekom/core/quantization.h`, distinct from the GGUF-mirror `QuantType` in `tekom/core/types.h`.)
- **FR-5.3:** `dequantize_tensor(quantized, type, allocator)` MUST convert back to float32.
- **FR-5.4:** `QuantizedTensor` MUST be a separate struct (not a property of `Tensor`) because `Tensor` is immutable.

### 3.6 Backend Dispatch

- **FR-6.1:** All elementwise ops MUST dispatch through `BackendFactory::instance().select_backend()` with operation name and input device types.
- **FR-6.2:** `IBackend` MUST provide CPU implementations for: `add`, `mul`, `fill`, `matmul`, `sum`, `relu`, `transpose`, `negate`.
- **FR-6.3:** `CpuBackend`, `CudaBackend`, and `MetalBackend` MUST be swappable via constructor injection (strategy pattern).
- **FR-6.4:** CUDA and Metal backends MUST be detectable at runtime via `is_available()` static methods.
- **FR-6.5:** GPU backends MAY fall back to CPU for ops that lack native kernel implementations.
- **FR-6.6:** `IBackend` MUST expose `capabilities()` returning a `KernelCapability` struct describing supported operations.
- **FR-6.7:** `IBackend` MUST support device transfer methods: `copy_cpu_to_cpu()`, `copy_to_device()`, `copy_from_device()`.
- **FR-6.8:** The `BackendFactory` MUST prefer the backend where the majority of input tensors reside, with fallback chain: preferred → CUDA → Metal → CPU.

### 3.7 Memory Management

- **FR-7.1:** `IMemoryAllocator` MUST be an abstract interface with `allocate()`, `free()`, and `get_device_id()`.
- **FR-7.2:** `Buffer` MUST be an RAII struct that automatically calls `allocator->free(data)` on destruction.
- **FR-7.3:** `BufferPtr` MUST be `std::shared_ptr<Buffer>` for shared ownership across tensors.
- **FR-7.4:** `CpuMemoryAllocator` MUST use `std::malloc` / `std::free`.
- **FR-7.5:** `MemoryPlanner` MUST support offline tensor lifetime analysis and online scratch buffer management for GEMV, FlashAttention, and RoPE patterns.
- **FR-7.6:** Scratch buffers MUST be pre-allocated and tracked via `ScratchBuffer` with `ScratchType` enumeration.

### 3.8 GPU Residency

- **FR-8.0:** `GpuTensorTracker` MUST track which tensors reside on the GPU and manage their lifecycle.
- **FR-8.1:** `GpuTensorTracker::ensure_on_device()` currently returns `true` for tensors already on CUDA/METAL/CPU and does **not** perform an actual CPU→GPU transfer (stub at `transformer_executor.cpp:19`). Real device transfer is pending.
- **FR-8.2:** `GpuTensorTracker` MUST support named tensor registration and lookup.

### 3.9 IR & Model Loading

- **FR-8.1:** `IRGraph` MUST represent a complete computational graph with named layers, inputs, outputs, and symbolic shape bindings.
- **FR-8.2:** `IRLayer` MUST support op types: `ADD`, `MUL`, `MATMUL`, `RELU`, `LINEAR`, `CONV2D`, `RESHAPE`, `TRANSPOSE`, `CONCAT`, `IDENTITY`, `WEIGHT`.
- **FR-8.3:** `GgufParser::parse(filepath)` MUST read a GGUF file and produce an `IRGraph` with weight tensors pre-loaded.
- **FR-8.4:** `GgufParser` MUST support GGUF v2 and v3 magic bytes.
- **FR-8.5:** `SafetensorsParser` MUST parse safetensors format files into `IRGraph`.
- **FR-8.6:** `OnnxParser` MUST parse ONNX protobuf files into `IRGraph`.
- **FR-8.7:** `ModelLoader::load(spec, allocator)` MUST accept local paths, HF repo IDs (`org/repo`), HF repo with file (`org/repo:file.gguf`), and `hf://` scheme.
- **FR-8.8:** `HfCacheResolver` MUST resolve models from the local HF cache directory, supporting cross-platform paths (`HF_HOME`, `HUGGINGFACE_HUB_CACHE`, `~/.cache/huggingface/hub`).
- **FR-8.9:** `IRExecutor` MUST compile an `IRGraph` into a `Program` via `compile()`, with `bind_shape()` for symbolic dimension resolution.

### 3.10 LLM Components

- **FR-9.1:** `llama_model` MUST load GGUF or safetensors files and extract metadata (architecture, layers, heads, embedding dim, vocab size, RoPE params).
- **FR-9.2:** `llama_model` MUST support 44 quantization types (the 35 reference-compatible GGUF types: F32, F16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ4_NL, IQ3_S, IQ2_S, IQ4_XS, IQ1_M, BF16, MXFP4, NVFP4, Q2_0, I8, I16, I32, I64, F64, TQ1_0, TQ2_0, Q1_0 — plus the tekom-specific types isolated at 100+ so they never collide with a real GGUF type byte: Q1_0_LEGACY, Q2_0_LEGACY, Q2_1, Q3_0, Q3_1, Q6_0, IQ8_S, FP8_E4M3, FP8_E5M2). (The enum is `llama_quant_type`, mirroring `QuantType` in `tekom/core/types.h`.)
- **FR-9.3:** `llama_model` MUST apply the configured LoRA adapter at load time: `apply_lora()` (called at the end of `load()` when `lora_path` is set) parses the adapter GGUF and folds each `<base>.lora_a` / `<base>.lora_b` pair into the base weight in FP32 — `W' = W + s·(BᵀAᵀ)` (`W@x + s·B(Ax)` graph semantics, transposed form for embedding targets) — with `s = lora_scales[path]` (default 1.0) × `alpha/rank` when `adapter.lora.alpha` is present; quantized targets are dequantized on demand and re-quantized into `raw_data` (reference types only: F16/BF16/Q4_0/Q4_1/Q5_0/Q5_1/Q8_0). Unpaired A/B tensors, unknown base tensors, rank/shape mismatches, and non-LoRA `adapter.type` MUST fail loudly.
- **FR-9.4:** `llama_model` MUST expose `get_weight(name)` and `get_weight_data(name)` for accessing dequantized weight data.
- **FR-9.5:** `llama_model` MUST support `model_alias`, `tensor_split`, `defrag_threshold`, and `seed` configuration.
- **FR-9.6:** `llama_context` MUST manage a `llama_kv_cache_view` and support `encode()`, `decode()`, and `complete()` operations.
- **FR-9.7:** `llama_kv_cache_view` MUST implement PagedAttention: block allocation, reference counting, virtual-to-physical mapping, defragmentation, and memory tracking.
- **FR-9.8:** `llama_batch` MUST hold parallel arrays of tokens, positions, sequence IDs, and logit flags for a single forward pass.
- **FR-9.9:** `llama_sampler` MUST apply temperature scaling, top-k filtering, top-p (nucleus) filtering, min-p filtering, repetition/DRY penalties, and GBNF grammar constraints to select the next token.
- **FR-9.10:** `llama_sampler` MUST support `penalty_range`, `dry_multiplier`, `dry_base`, `dry_allowed_length`, `dry_penalty_last_n`, and `prev_tokens` tracking.
- **FR-9.11:** `llama_scheduler` MUST support continuous batching of up to `n_parallel` concurrent requests: priority-ordered admission, one KV slot per admitted request, and a single batched `decode()` per step (one token per active request, per-slot attention). Prefill of each admitted request's prompt is a single `encode()` (chunked 512-token prefill is NOT implemented — the `prefill_states_` scaffolding was removed in D6-P3).
- **FR-9.12:** `llama_scheduler` MUST track TTFT (time-to-first-token) and ITL (inter-token latency) statistics.
- **FR-9.13:** `llama_context` MUST support YaRN RoPE scaling (extension factor, attention factor, beta fast/slow, original context).
- **FR-9.14:** `TransformerExecutor` MUST orchestrate transformer layer execution with prefill, decode, and complete modes.
- **FR-9.15:** `TransformerExecutor` MUST support async execution via `AsyncHandle`.
- **FR-9.16:** `LayerScheduler` MUST manage DAG-based execution plans with dependency tracking and stream/queue management.
- **FR-9.17:** `WeightDispatcher` MUST preserve GGUF quantization metadata and dispatch to appropriate GEMV kernels (all 41 quantized types route through the backend-generic `dispatch_gemv`; F32/F16/BF16 use plain FP32 matmul).

### 3.11 HTTP Server

- **FR-10.1:** `llama_server` MUST listen on a configurable host:port (default `127.0.0.1:8080`).
- **FR-10.2:** The server MUST implement these endpoints:
  - `POST /v1/chat/completions` — OpenAI-compatible chat completions with SSE streaming support.
  - `POST /v1/completions` — OpenAI-compatible text completions.
  - `GET /v1/models` — List available models.
  - `POST /v1/messages` — Anthropic-compatible messages API.
  - `GET /health` — Health check.
  - `POST /` — Web UI chat interface.
- **FR-10.3:** The server MUST support API-key authentication via `Authorization: Bearer <key>` header.
- **FR-10.4:** Streaming responses MUST use Server-Sent Events (SSE) with `text/event-stream` content type.
- **FR-10.5:** The server MUST support configurable sampling parameters: temperature, top-k, top-p, min-p, repeat penalty, frequency penalty, presence penalty, and DRY penalties.
- **FR-10.6:** The server MUST support concurrent request slots (`--parallel`), HTTP worker threads (`--threads-http`), and request timeouts (`--timeout`).
- **FR-10.7:** The server MUST load a model from `--model` path (GGUF or safetensors) at startup.
- **FR-10.8:** The server MUST apply LoRA adapters via `--lora` and `--lora-scaled` flags.
- **FR-10.9:** The server MUST serve a custom web root via `--path` or the embedded `WebUI` HTML at root.
- **FR-10.10:** The server MUST handle SIGINT gracefully (clean shutdown).
- **FR-10.11:** The server MUST warn at startup if no API key is configured.
- **FR-10.12:** The server MUST support `--model-alias` for display name in API responses.
- **FR-10.13:** The server MUST support `response_format` and `grammar` fields in chat completion requests.
- **FR-10.14:** When a model is loaded, `tokenize()` and `detokenize()` MUST route through the model's real `Tokenizer` (BPE/WordPiece/Unigram obtained via `llama_model::tokenizer()`); the simplified identity/hash tokenizer MUST be used only when no model is loaded (demo mode).
- **FR-10.15:** If a model is loaded but its tokenizer is unavailable, the server MUST raise an explicit error (`std::runtime_error` / `500` response) rather than silently reverting to the simplified tokenizer.
- **FR-10.16:** The server MUST warn at startup if the model's tokenizer vocab size differs from the model `n_vocab`.

### 3.12 Web UI

- **FR-11.1:** `WebUI::get_html()` MUST return a complete HTML page with Tailwind CSS (via CDN) and vanilla JavaScript for chat functionality.
- **FR-11.2:** The web UI MUST be served at the root route (`GET /`).

### 3.13 Observability

- **FR-12.1:** `Metrics` MUST support counters (`increment`), gauges (`gauge`), and histograms (`observe`).
- **FR-12.2:** `Metrics` MUST export data in Prometheus text format (`export_prometheus()`) and JSON format (`export_json()`).
- **FR-12.3:** `TraceCollector` MUST support span-based tracing with `start_span()`, `end_span()`, and `add_attribute()`.
- **FR-12.4:** All observability components MUST be thread-safe (mutex-protected).
- **FR-12.5:** GPU profiling MUST support layer-level and kernel-level latency tracking, memory bandwidth measurement, VRAM usage reporting, and stream utilization metrics.

### 3.14 Logging

- **FR-13.1:** Logging MUST support 5 levels: OFF (0), ERROR (1), WARN (2), INFO (3), DEBUG (4).
- **FR-13.2:** Log output MUST go to stderr.
- **FR-13.3:** The global log level MUST be configurable at runtime via `g_log_level()`.

---

## 4. Data Structures

### 4.1 Core Types

| Type | Location | Description |
|------|----------|-------------|
| `Shape` | `tekom/core/types.h` | `std::vector<int64_t> dims` — dynamic tensor dimensions with overflow-protected `size()`. |
| `DType` | `tekom/core/types.h` | Enum: `FLOAT32`, `FLOAT16`, `BFLOAT16`, `INT32`, `UINT8`, `INT8`, `INT4`. |
| `DeviceType` | `tekom/core/types.h` | Enum: `CPU`, `CUDA`, `METAL`, `UNKNOWN`. |
| `ResidencyState` | `tekom/core/types.h` | Enum: `ON_DEVICE`, `STAGING`, `NEEDS_TRANSFER`, `HOST_ONLY`, `UNKNOWN`. |
| `Buffer` | `tekom/core/memory.h` | RAII struct: `void* data`, `size_t nbytes`, `std::string device_id`, `DeviceType device_type`, `ResidencyState residency`, `bool is_pinned`, `bool is_scratch`, `bool is_staging`, `shared_ptr<IMemoryAllocator> allocator`. |
| `BufferPtr` | `tekom/core/memory.h` | `std::shared_ptr<Buffer>` — shared ownership of device memory. |
| `Tensor` | `tekom/core/tensor.h` | Immutable handle: `Shape shape_`, `DType dtype_`, `BufferPtr buffer_`, `size_t offset_`. Methods: `device_type()`, `residency()`, `is_pinned()`, `is_scratch()`, `is_staging()`, `num_elements()`, `nbytes()`, `print_info()`. |

### 4.2 Operation Types

| Type | Location | Description |
|------|----------|-------------|
| `IOperation` | `tekom/core/operation.h` | Abstract base: `inputs()`, `outputs()`, `evaluate()`, `name()`. |
| `OpPtr` | `tekom/core/operation.h` | `std::shared_ptr<IOperation>`. |
| `AddOp`, `MulOp`, `MatmulOp`, `SumOp`, `ReluOp`, `TransposeOp`, `NegateOp`, `FillOp`, `RMSNormOp`, `SwiGLUOp` | `tekom/core/ops.h` | Concrete ops, each holding input/output `Tensor` vectors. Dispatch through `BackendFactory`. |

### 4.3 Execution Types

| Type | Location | Description |
|------|----------|-------------|
| `Program` | `tekom/core/program.h` | Lazy graph: `vector<OpPtr> ops_`, optional `GradientTape*`. Methods: `add_op()`, `sync()`, `clear()`. |
| `GradientTape` | `tekom/core/gradient_tape.h` | Records forward ops; `backward()`, `gradient()`, `snapshot_mul_inputs()`. |
| `TapeEntry` | `tekom/core/gradient_tape.h` | Private struct: `Kind` (ADD/MUL/FILL/MATMUL/SUM/RELU/TRANSPOSE/NEGATE), input/output pointers, shapes, snapshots. |

### 4.4 Quantization Types

| Type | Location | Description |
|------|----------|-------------|
| `QuantScheme` | `tekom/core/quantization.h` | Enum: `NONE`, `BF16`, `INT8`, `INT4`. (The canonical GGUF-mirror `QuantType` enum lives in `tekom/core/types.h`.) |
| `QuantParams` | `tekom/core/quantization.h` | `QuantScheme type`, `float scale`, `float zero_point`, `int32_t block_size`. |
| `QuantizedTensor` | `tekom/core/quantization.h` | Wraps `Tensor tensor` + `QuantParams params`. |

### 4.5 Backend Types

| Type | Location | Description |
|------|----------|-------------|
| `IMemoryAllocator` | `tekom/core/memory.h` | Abstract: `allocate()`, `free()`, `get_device_id()`. |
| `CpuMemoryAllocator` | `tekom/backend/cpu/cpu_allocator.h` | CPU malloc/free implementation. |
| `CpuBackend` | `tekom/backend/cpu/cpu_backend.h` | Backend ID: `"cpu:simd"`. |
| `CudaBackend` | `tekom/backend/cuda/cuda_backend.h` | Backend ID: `"cuda:0"`, `is_available()` check. |
| `MetalBackend` | `tekom/backend/metal/metal_backend.h` | Backend ID: `"metal:gpu"`, `is_available()` check. |
| `KernelCapability` | `tekom/backend/backend.h` | Struct describing supported operations: add, mul, fill, matmul, rms_norm, swiglu, yarn_rope, gemv (generic type-switched `dispatch_gemv`), gemv_q4_0, gemv_q8_0, gemv_fp8_e5m2, flash_attention, paged_attention, paged_attention_fp8, paged_attention_int8, fused kernels. |
| `IBackend` | `tekom/backend/backend.h` | Abstract interface with `backend_id()`, `device_type()`, `capabilities()`, device transfer methods, and dispatch methods. |
| `BackendFactory` | `tekom/backend/backend_factory.h` | Singleton for backend selection with device-aware routing and CPU fallback. |
| `GpuTensorTracker` | `tekom/runtime/transformer_executor.h` | Tracks GPU-resident tensors with named registration and `ensure_on_device()`. |

### 4.6 Memory Planning Types

| Type | Location | Description |
|------|----------|-------------|
| `ScratchType` | `tekom/core/memory_planner.h` | Enum: `GEMV`, `FLASH_ATTENTION`, `ROPE`, `CUSTOM`. |
| `ScratchBuffer` | `tekom/core/memory_planner.h` | `BufferPtr buffer`, `ScratchType type`, `size_t size_bytes`, `bool in_use`. |
| `TensorLifetime` | `tekom/core/memory_planner.h` | `tensor_name`, `creation_step`, `last_use_step`, `nbytes`, `device`. |
| `MemoryPlanner` | `tekom/core/memory_planner.h` | Offline planning and online scratch management. |

### 4.7 IR Types

| Type | Location | Description |
|------|----------|-------------|
| `IRLayer` | `tekom/ir/ir.h` | `name`, `OpType`, `input_names[]`, `output_names[]`, `attrs{}`, `output_shape_hints[]`, `weight_data{}`, `weight_shape{}`. |
| `IRGraph` | `tekom/ir/ir.h` | `name`, `layers[]`, `inputs[]`, `outputs[]`, `shape_bindings{}`. |
| `IRExecutor` | `tekom/ir/ir_executor.h` | Compiles `IRGraph` → `Program`; `bind_shape()`, `compile()`, `set_input()`, `get_output()`. |

### 4.8 Parser Types

| Type | Location | Description |
|------|----------|-------------|
| `GgufParser` | `tekom/ir/gguf_parser.h` | Static `parse()`, `get_metadata()`, `list_tensors()`. Internal: `ParsedGguf` (version, metadata, tensor infos), `GgufQuant` enum. |
| `SafetensorsParser` | `tekom/ir/safetensors_parser.h` | Static `parse()`, `parse_bytes()`, `list_tensors()`. |
| `OnnxParser` | `tekom/ir/onnx_parser.h` | Static `parse()`, `parse_bytes()`. |
| `ModelLoader` | `tekom/ir/model_loader.h` | Static `load()`, `resolve_path()`, `supported_extensions()`, `detect_format()`. |
| `HfCacheResolver` | `tekom/ir/hf_cache_resolver.h` | Static `get_cache_dir()`, `repo_to_cache_dir()`, `find_in_cache()`, `list_cached_models()`, `is_valid_model_file()`, `resolve()`. |

### 4.9 LLM Types

| Type | Location | Description |
|------|----------|-------------|
| `llama_quant_type` | `tekom/model/llama_model.h` | Enum: 44 quantization types (35 reference-compatible GGUF codes — every real byte 0–42 except the removed 4, 5, 31–33, 36–38 — and 9 tekom-specific at 100+; mirrors `QuantType` in `tekom/core/types.h`). |
| `llama_arch` | `tekom/model/llama_model.h` | Enum: OTHER, LLAMA, FALCON, BAICHUAN, GROK, GPT2, GPTJ, GPT_BIGCODE, MPT, BLOOM, STABLELM, PHI2, PHI3, QWEN2, QWEN2MOS, ERNIE4_5, PLATERO, MISTRAL, COSMO, COHERE, DEEPSEEK2, LFM2. |
| `llama_model_config` | `tekom/model/llama_model.h` | Model loading config: path, alias, LoRA, GPU layers, tensor_split, flash attention, KV cache type, RoPE params, context/batch size, seed, memory_f16, no_mmap, mlock, defrag_threshold. |
| `llama_model_meta` | `tekom/model/llama_model.h` | Model metadata: name, architecture, n_vocab, n_ctx_train, n_embd, n_layer, n_head, n_head_kv, n_ff, RoPE params. |
| `llama_tensor_info` | `tekom/model/llama_model.h` | Per-tensor: name, shape, quant type, dequantized dtype, offset, size. |
| `llama_model` | `tekom/model/llama_model.h` | Loads GGUF/safetensors; exposes `meta()`, `get_tensor_info()`, `get_weight()`, `get_weight_data()`, `tensor_names()`, `load()`, `free()`. |
| `llama_token_data` | `tekom/model/llama_context.h` | `uint32_t id`, `float logit`, `float p`. |
| `llama_sampling_params` | `tekom/model/llama_context.h` | Sampling config: temperature, top-k/p, min-p, penalty_range, penalties, DRY params, grammar, prev_tokens. |
| `llama_sampling_ctx` | `tekom/model/llama_context.h` | Sampling state: params, candidates, dry_candidates, prev_tokens, rng, n_prev, n_probs, min_keep, grammar_initialized. |
| `llama_sampler` | `tekom/model/llama_context.h` | Applies sampling: `init()`, `apply_top_k()`, `apply_top_p()`, `apply_min_p()`, `apply_temperature()`, `apply_grammar()`, `sample()`, `softmax()`, `reset()`, `accept()`. |
| `llama_kv_block` | `tekom/model/llama_context.h` | KV cache block metadata: `freed`, `ref_count`. Storage lives in the view's contiguous key/value pools (`k_pool_`/`v_pool_`, block b at `pool + b * kv_bytes_per_block()`), which the Metal paged-attention decode kernel binds directly. |
| `llama_kv_cache_view` | `tekom/model/llama_context.h` | PagedAttention manager: block alloc/free, ref counting, quantized K/V store/load (f32/f16/bf16/q8_0/q4_0/q5_0/q4_1/q5_1), defragmentation, block table management. |
| `llama_batch` | `tekom/model/llama_context.h` | Batch container: `tokens[]`, `positions[]`, `seq_ids[]`, `logits[]`, `n_tokens`. |
| `llama_context` | `tekom/model/llama_context.h` | KV cache + forward pass: `encode()`, `decode()`, `complete()`, `reset_sequence()`, `reset_all()`, `emergency_purge()`. |
| `llama_request` | `tekom/model/llama_scheduler.h` | Scheduler queue item: `id`, `type` (PREFILL/DECODE/COMPLETE), `prompt_tokens[]`, `sampling`, `n_predict`, `stream`, `seq_id`, `priority`, `callback`, `error_callback`, `submitted_at`, `completed`. |
| `llama_scheduler` | `tekom/model/llama_scheduler.h` | Continuous batching: priority-ordered admission into per-request KV slots, one batched decode per step, per-request persistent sampler; `submit()`, `start()`, `stop()`, `step()`, TTFT/ITL stats. |
| `TransformerExecutor` | `tekom/runtime/transformer_executor.h` | Orchestrates transformer execution: `prefill()`, `decode()`, `complete()`, async variants. |
| `ModelGraph` | `tekom/model/model_graph.h` | The typed layer stack the executor runs as: `EmbedSpec` (incl. learned positional-embedding flag), `vector<LayerSpec>` (per block: `AttentionSpec` — softmax/shortconv, GQA, fused QKV (GPT-2), Qwen3 gate, per-head QK-norm — stage `NormSpec` (RMS/LayerNorm γ+β) — `FFNSpec` (SwiGLU/GELU) — `RopeSpec` (standard/YaRN/off) — `qk_norm`, `attn_out_scale`), final `NormSpec`, `HeadSpec`, `loop_factor`, `norm_eps` (LayerNorm epsilon), and `name_map` (per-arch GGUF→executor tensor renames, e.g. GPT-2 `position_embd` / norm-bias `X.bias`). Built from GGUF metadata + tensor presence by `build_model_graph()` (`tekom/model/model_graph_builder.h`). |
| `AsyncHandle` | `tekom/runtime/transformer_executor.h` | Async execution handle: `completed`, `callback`, `stream`. |
| `LayerOp` | `tekom/runtime/layer_scheduler.h` | Scheduled operation: `id`, `name`, `launch` callable, `stream`, `completion_event`, `deps_`, `memory_bytes`, `is_transfer`. |
| `ExecutionPlan` | `tekom/runtime/layer_scheduler.h` | DAG of LayerOps with dependency tracking. |
| `LayerSchedulerConfig` | `tekom/runtime/layer_scheduler.h` | Scheduler config: n_layer, n_head, n_head_kv, head_dim, block_size, flash_attn, paged_attention. |
| `LayerExecutionScheduler` | `tekom/runtime/layer_scheduler.h` | Base scheduler with DAG execution; factory function `create_layer_scheduler()`. |
| `CudaLayerScheduler` | `tekom/runtime/cuda_layer_scheduler.h` | CUDA-specific layer scheduler. |
| `MetalLayerScheduler` | `tekom/runtime/metal_layer_scheduler.h` | Metal-specific layer scheduler. |
| `QuantizedWeight` | `tekom/runtime/weight_dispatcher.h` | Quantization-aware weight: name, shape, quant_type, raw_data, scales, fp32_data, gpu_tensor, gpu_scales. |
| `WeightDispatcher` | `tekom/runtime/weight_dispatcher.h` | Quantization-aware weight management: `load_weights()`, `dispatch_gemm()`. |
| `ContinuousBatchScheduler` | `tekom/core/batching.h` | Batch inference with priority queuing: `submit()`, `collect()`, `process()`. |

### 4.10 Server Types

| Type | Location | Description |
|------|----------|-------------|
| `http_request` | `tekom/server/server.h` | Parsed HTTP request: `method`, `path`, `path_params`, `headers{}`, `body`, `query_params`. |
| `http_response` | `tekom/server/server.h` | HTTP response: `status_code`, `status_text`, `headers{}`, `body`. Methods: `set_json()`, `set_text()`, `set_sse()`, `to_raw()`, `sse_line()`. |
| `chat_completion_request` | `tekom/server/server.h` | Parsed request body: `model`, `messages[]`, `temperature`, `top_p`, `top_k`, `max_tokens`, `stream`, `stop[]`, `response_format`, `grammar`, `frequency_penalty`, `presence_penalty`, `repeat_penalty`, plus Anthropic fields. |
| `sse_session` | `tekom/server/server.h` | Streaming session: `id`, `model`, `method`, `generated_tokens[]`, `text_chunks[]`, `n_predict`, `done`, `error`, `created_at`. |
| `llama_server::server_config` | `tekom/server/server.h` | Full server config: model path, alias, LoRA, GPU layers, host/port, API key, parallelism, sampling defaults, logging. |
| `llama_server` | `tekom/server/server.h` | HTTP server class: `start()`, `stop()`, `handle_request()`, route handlers, response builders, `tokenize()`, `detokenize()`, `real_tokenizer()`, `set_model()`. |
| `ITokenizer` | `tekom/tokenizer/tokenizer_base.h` | Abstract tokenizer interface: `encode()`, `decode()`, `type()`, `vocab_size()`. Implemented by `Tokenizer` (orchestrator). |
| `WebUI` | `tekom/server/web_ui.h` | Embedded HTML chat interface: `get_html()`, `content_type()`. |
| `json_util` | `tekom/server/server.h` | JSON helper namespace: `escape_json_string()`, `now_iso()`. |

### 4.11 Observability Types

| Type | Location | Description |
|------|----------|-------------|
| `Metrics` | `tekom/core/observability.h` | Thread-safe: counters, gauges, histograms. Export: Prometheus text + JSON. |
| `TraceSpan` | `tekom/core/observability.h` | Span: `name`, `attributes{}`, `start_`, `end_`, `duration_ms()`, `set_status()`. |
| `TraceCollector` | `tekom/core/observability.h` | Span collector: `start_span()`, `end_span()`, `add_attribute()`, `get_spans()`, `clear()`. |
| GPU profiling types | `tekom/core/observability.h` | Layer/kernel latency, memory bandwidth, VRAM usage, stream utilization metrics. |

---

## 5. API Interfaces

### 5.1 Core Tensor & Factory Functions

```cpp
// Tensor creation
Tensor make_tensor(Shape shape, DType dtype, shared_ptr<IMemoryAllocator> allocator);
Tensor make_filled_tensor(float value, Shape shape, DType dtype, shared_ptr<IMemoryAllocator> allocator);

// Operations (lazy — register on Program, dispatch through BackendFactory)
Tensor add(const Tensor& a, const Tensor& b, Program& prog, shared_ptr<IMemoryAllocator> alloc);
Tensor mul(const Tensor& a, const Tensor& b, Program& prog, shared_ptr<IMemoryAllocator> alloc);
Tensor matmul(const Tensor& a, const Tensor& b, Program& prog, shared_ptr<IMemoryAllocator> alloc);
Tensor sum(const Tensor& input, Program& prog, shared_ptr<IMemoryAllocator> alloc);
Tensor relu(const Tensor& input, Program& prog, shared_ptr<IMemoryAllocator> alloc);
Tensor transpose(const Tensor& input, Program& prog, shared_ptr<IMemoryAllocator> alloc);
Tensor negate(const Tensor& input, Program& prog, shared_ptr<IMemoryAllocator> alloc);
Tensor fill(float value, Shape shape, DType dtype, Program& prog, shared_ptr<IMemoryAllocator> alloc);

// Tape-aware operations (record on GradientTape)
Tensor add_tape(const Tensor& a, const Tensor& b, Program& prog, shared_ptr<IMemoryAllocator> alloc, GradientTape& tape);
Tensor mul_tape(const Tensor& a, const Tensor& b, Program& prog, shared_ptr<IMemoryAllocator> alloc, GradientTape& tape);
Tensor matmul_tape(const Tensor& a, const Tensor& b, Program& prog, shared_ptr<IMemoryAllocator> alloc, GradientTape& tape);
Tensor sum_tape(const Tensor& input, Program& prog, shared_ptr<IMemoryAllocator> alloc, GradientTape& tape);
Tensor relu_tape(const Tensor& input, Program& prog, shared_ptr<IMemoryAllocator> alloc, GradientTape& tape);
Tensor transpose_tape(const Tensor& input, Program& prog, shared_ptr<IMemoryAllocator> alloc, GradientTape& tape);
Tensor negate_tape(const Tensor& input, Program& prog, shared_ptr<IMemoryAllocator> alloc, GradientTape& tape);
```

### 5.2 Program

```cpp
class Program {
    Program();                                          // No autograd
    explicit Program(GradientTape& tape);                // With autograd
    void add_op(OpPtr op);                              // Register operation
    void sync();                                        // Execute all ops
    void clear();                                       // Discard ops
    void snapshot_mul_inputs();                         // Capture mul inputs for backward
    size_t op_count() const;
    GradientTape* tape() const;
};
```

### 5.3 GradientTape

```cpp
class GradientTape {
    explicit GradientTape(shared_ptr<IMemoryAllocator> allocator);
    void record_add(const Tensor& a, const Tensor& b, const Tensor& out);
    void record_mul(const Tensor& a, const Tensor& b, const Tensor& out);
    void record_fill(float value, const Tensor& out);
    void record_matmul(const Tensor& a, const Tensor& b, const Tensor& out);
    void record_sum(const Tensor& input, const Tensor& out);
    void record_relu(const Tensor& input, const Tensor& out);
    void record_transpose(const Tensor& input, const Tensor& out);
    void record_negate(const Tensor& input, const Tensor& out);
    void snapshot_mul_inputs();
    void backward(const Tensor& output);
    Tensor gradient(const Tensor& original);
    void clear();
};
```

### 5.4 Quantization

```cpp
QuantizedTensor quantize_tensor(const Tensor& input, QuantScheme type, shared_ptr<IMemoryAllocator> allocator);
Tensor dequantize_tensor(const QuantizedTensor& input, QuantScheme type, shared_ptr<IMemoryAllocator> allocator);
QuantParams get_quant_params(const Tensor& tensor);
```

### 5.5 Backend

```cpp
class IMemoryAllocator {
    virtual void* allocate(size_t size_bytes) = 0;
    virtual void free(void* ptr) = 0;
    virtual std::string get_device_id() const = 0;
};

class CpuMemoryAllocator : public IMemoryAllocator {
    void* allocate(size_t size_bytes) override;
    void free(void* ptr) override;
    std::string get_device_id() const override;
};

// Backend selection via factory
IBackend* BackendFactory::instance().select_backend(const std::string& op_name,
                                                     const std::vector<DeviceType>& input_devices = {});

// Backend detection
bool CudaBackend::is_available();
bool MetalBackend::is_available();

// Kernel capabilities
KernelCapability CpuBackend::capabilities();
KernelCapability CudaBackend::capabilities();
KernelCapability MetalBackend::capabilities();
```

### 5.6 Memory Planning

```cpp
// Scratch buffer management
enum class ScratchType : uint8_t { GEMV, FLASH_ATTENTION, ROPE, CUSTOM };
struct ScratchBuffer { BufferPtr buffer; ScratchType type; size_t size_bytes; bool in_use; };

// Tensor lifetime analysis
struct TensorLifetime {
    std::string tensor_name;
    size_t creation_step;
    size_t last_use_step;
    size_t nbytes;
    DeviceType device;
};

class MemoryPlanner {
    // Offline planning
    void add_tensor_lifetime(const TensorLifetime& lifetime);
    void plan();
    // Online scratch management
    ScratchBuffer* acquire_scratch(ScratchType type, size_t size_bytes);
    void release_scratch(ScratchBuffer* buffer);
};
```

### 5.7 GPU Residency

```cpp
class GpuTensorTracker {
    explicit GpuTensorTracker(shared_ptr<IMemoryAllocator> allocator);
    bool ensure_on_device(Tensor& tensor);
    void register_tensor(const std::string& name, Tensor tensor);
    Tensor get_tensor(const std::string& name) const;
    bool has_tensor(const std::string& name) const;
    void unregister_tensor(const std::string& name);
    void clear();
    size_t total_memory_bytes() const;
    size_t tensor_count() const;
};
```

### 5.8 IR & Model Loading

```cpp
// Parsers
IRGraph GgufParser::parse(const std::string& filepath);
std::map<std::string, std::string> GgufParser::get_metadata(const std::string& filepath);
std::vector<std::string> GgufParser::list_tensors(const std::string& filepath);

IRGraph SafetensorsParser::parse(const std::string& filepath);
IRGraph SafetensorsParser::parse_bytes(const void* data, size_t size);
std::vector<std::string> SafetensorsParser::list_tensors(const std::string& filepath);

IRGraph OnnxParser::parse(const std::string& filepath);
IRGraph OnnxParser::parse_bytes(const void* data, size_t size);

// Model loader
unique_ptr<IRGraph> ModelLoader::load(const std::string& filepath, shared_ptr<IMemoryAllocator> allocator = nullptr);
string ModelLoader::resolve_path(const std::string& spec);
vector<string> ModelLoader::supported_extensions();

// HF cache
string HfCacheResolver::get_cache_dir();
string HfCacheResolver::repo_to_cache_dir(const std::string& repo_id);
string HfCacheResolver::find_in_cache(const std::string& spec);
vector<string> HfCacheResolver::list_cached_models();
bool HfCacheResolver::is_valid_model_file(const std::string& filepath);
string HfCacheResolver::resolve(const std::string& spec);

// Executor
IRExecutor::IRExecutor(shared_ptr<IMemoryAllocator> allocator);
void IRExecutor::bind_shape(const string& name, int64_t value);
unique_ptr<Program> IRExecutor::compile(const IRGraph& graph);
void IRExecutor::clear();
Tensor IRExecutor::get_output(const string& name);
void IRExecutor::set_input(const string& name, const Tensor& tensor);
```

### 5.9 LLM Components

```cpp
// Model
llama_model::llama_model(const llama_model_config& config);
void llama_model::load();
const llama_model_meta& llama_model::meta() const;
const llama_tensor_info* llama_model::get_tensor_info(const string& name) const;
const std::vector<float>* llama_model::get_weight(const string& name) const;
const std::vector<float>* llama_model::get_weight_data(const string& name) const;
vector<string> llama_model::tensor_names() const;
int32_t llama_model::n_layer() const;
int32_t llama_model::n_embd() const;
int32_t llama_model::n_head() const;
int32_t llama_model::n_head_kv() const;
int32_t llama_model::n_ff() const;
int32_t llama_model::n_vocab() const;
float llama_model::rope_freq_base() const;
bool llama_model::flash_attn() const;
void llama_model::free();

// Context
llama_context::llama_context(shared_ptr<llama_model> model, int32_t ctx_size);
Tensor llama_context::encode(const llama_batch& batch);
Tensor llama_context::decode(const llama_batch& batch);
vector<uint32_t> llama_context::complete(const vector<uint32_t>& prompt_tokens, int32_t n_predict, const llama_sampling_params& params = {});
llama_kv_cache_view& llama_context::kv_cache();
const llama_seq_stats& llama_context::seq_stats(int32_t seq_id) const;
void llama_context::reset_sequence(int32_t seq_id);
void llama_context::reset_all();
void llama_context::emergency_purge();

// KV Cache
llama_kv_cache_view::llama_kv_cache_view(int32_t n_layer, int32_t n_head_kv, int32_t head_dim, int32_t max_tokens, int32_t block_size);
int32_t llama_kv_cache_view::alloc_block();
void llama_kv_cache_view::free_block(int32_t block_idx);
void llama_kv_cache_view::inc_ref(int32_t block_idx);
void llama_kv_cache_view::dec_ref(int32_t block_idx);
void llama_kv_cache_view::store_key(int32_t token_idx, int32_t layer, const float* src);
void llama_kv_cache_view::store_value(int32_t token_idx, int32_t layer, const float* src);
bool llama_kv_cache_view::load_key(int32_t token_idx, int32_t layer, float* dst) const;
bool llama_kv_cache_view::load_value(int32_t token_idx, int32_t layer, float* dst) const;
void llama_kv_cache_view::set_cache_type(const std::string& type);
QuantType llama_kv_cache_view::cache_quant_type() const;
int32_t llama_kv_cache_view::block_table_entry(int32_t token_idx) const;
void llama_kv_cache_view::set_block_table_entry(int32_t token_idx, int32_t block_idx);
void llama_kv_cache_view::set_block_offset(int32_t token_idx, int32_t offset);
bool llama_kv_cache_view::defrag(float threshold = 0.5f);
void llama_kv_cache_view::clear();

// Sampling
llama_sampler::llama_sampler(const llama_sampling_params& params = {});
~llama_sampler();
void llama_sampler::init(const float* logits, int32_t n_vocab);
void llama_sampler::apply_top_k();
void llama_sampler::apply_top_p();
void llama_sampler::apply_min_p();
void llama_sampler::apply_temperature();
void llama_sampler::apply_grammar();
uint32_t llama_sampler::sample();
void llama_sampler::softmax();
void llama_sampler::reset();
void llama_sampler::accept(uint32_t token_id);
bool llama_sampler::has_grammar() const;

// Batch
llama_batch llama_batch::init(int32_t n_tokens_max, int32_t n_seq_max);
void llama_batch::add_token(uint32_t token, int32_t pos, int32_t seq_id, bool logit);
void llama_batch::clear();

// Scheduler
llama_scheduler::llama_scheduler(shared_ptr<llama_context> ctx, int32_t n_parallel = 4);
void llama_scheduler::submit(llama_request req);
void llama_scheduler::start();
void llama_scheduler::stop();
void llama_scheduler::step();
int32_t llama_scheduler::active_requests() const;
int32_t llama_scheduler::queued_requests() const;
double llama_scheduler::avg_ttft_ms() const;
double llama_scheduler::avg_itl_ms() const;
void llama_scheduler::handle_sigint();

// TransformerExecutor
TransformerExecutor::TransformerExecutor(const ModelGraph& graph, int32_t ctx_size, int32_t block_size, IBackend* backend, shared_ptr<IMemoryAllocator> allocator);
Tensor TransformerExecutor::prefill(const llama_batch& batch);
Tensor TransformerExecutor::decode(const llama_batch& batch);
vector<uint32_t> TransformerExecutor::complete(const vector<uint32_t>& prompt_tokens, int32_t n_predict, const llama_sampling_params& params = {});
AsyncHandle TransformerExecutor::prefill_async(const llama_batch& batch);
AsyncHandle TransformerExecutor::decode_async(const llama_batch& batch);
void TransformerExecutor::wait(AsyncHandle& handle);

// LayerScheduler
using OpId = uint32_t;
using StreamHandle = void*;
using EventHandle = void*;
struct LayerOp { OpId id; string name; function<void()> launch; StreamHandle stream; EventHandle completion_event; vector<OpId> deps_; size_t memory_bytes; bool is_transfer; };
class ExecutionPlan { OpId add_op(LayerOp op); void add_dependency(OpId dep, OpId after); };
LayerExecutionScheduler::LayerExecutionScheduler(const LayerSchedulerConfig& config, IBackend* backend, shared_ptr<IMemoryAllocator> allocator);
unique_ptr<LayerExecutionScheduler> create_layer_scheduler(const LayerSchedulerConfig& config, IBackend* backend, shared_ptr<IMemoryAllocator> allocator);

// WeightDispatcher
WeightDispatcher::WeightDispatcher(IBackend* backend, shared_ptr<IMemoryAllocator> allocator);
void WeightDispatcher::load_weights(const llama_model& model);
```

### 5.10 HTTP Server

```cpp
class llama_server {
public:
    struct server_config { /* see §4.10 */ };

    explicit llama_server(const server_config& config);
    void start();                                    // Blocks until stop
    void start_async();                              // Runs in background thread (also loads the model's tokenizer)
    void stop();
    bool is_running() const;
    string url() const;
    // Build the runtime (llama_context + scheduler) around an already-loaded model.
    void set_model(const shared_ptr<llama_model>& model);
    // The model's real tokenizer, or null when no model / no tokenizer is loaded.
    const ITokenizer* real_tokenizer() const;
    http_response handle_request(const http_request& req);

    static chat_completion_request parse_chat_request(const string& body);
    static chat_completion_request parse_anthropic_request(const string& body);
    string build_chat_response(const chat_completion_request& req,
                                const vector<uint32_t>& tokens,
                                const string& model_name);
    string build_stream_chunk(const string& model_name,
                               const string& content, bool done);
    string build_completions_response(const vector<uint32_t>& tokens,
                                       const string& model_name);
    string build_anthropic_response(const vector<uint32_t>& tokens,
                                     const string& model_name);
    string build_models_response(const string& model_name);
    // Route through the model's real tokenizer when a model is loaded; fall back to
    // the simplified identity/hash tokenizer only in demo mode (no model). Throws
    // std::runtime_error if a model is loaded but its tokenizer is unavailable.
    vector<uint32_t> tokenize(const string& text);
    string detokenize(const vector<uint32_t>& tokens);
    string tokens_to_text(const vector<uint32_t>& tokens);
    static string error_response(int code, const string& message);
    bool check_auth(const http_request& req);
    http_request parse_http_request(const string& raw);
};

class WebUI {
public:
    static string get_html();
    static string content_type();
};
```

### 5.11 Observability

```cpp
class Metrics {
    void increment(const string& name);
    void increment(const string& name, int64_t amount);
    void gauge(const string& name, double value);
    void observe(const string& name, double value);
    int64_t get_counter(const string& name) const;
    double get_gauge(const string& name) const;
    vector<double> get_histogram(const string& name) const;
    string export_prometheus() const;
    void export_json(ostream& os) const;
};

class TraceSpan {
    TraceSpan(const string& name, const map<string, string>& attrs = {});
    void end();
    void set_status(bool ok, const string& message);
    void add_attribute(const string& key, const string& value);
    double duration_ms() const;
};

class TraceCollector {
    void start_span(const string& name, const map<string, string>& attrs = {});
    void end_span();
    void add_attribute(const string& key, const string& value);
    vector<TraceSpan> get_spans() const;
    void clear();
};
```

### 5.12 Logging

```cpp
// Global log level (set once at startup)
LogLevel& g_log_level();
const char* log_level_name(LogLevel lvl);
LogLevel log_level_from_str(const char* s);

// Macros (output to stderr)
LOG_ERROR(...)  // Level OFF/ERROR
LOG_WARN(...)   // Level OFF/ERROR/WARN
LOG_INFO(...)   // Level OFF/ERROR/WARN/INFO
LOG_DEBUG(...)  // Level OFF/ERROR/WARN/INFO/DEBUG
```

---

## 6. User Interface (UI) Outline

### 6.1 Web Chat Interface (GET /)

The embedded web UI (`WebUI::get_html()`) provides a browser-based chat interface:

```
┌─────────────────────────────────────────────────────┐
│  tekom Engine Chat                                   │
├─────────────────────────────────────────────────────┤
│                                                     │
│  ┌─ Messages Area ──────────────────────────────┐   │
│  │                                               │   │
│  │  User: Hello, how are you?                    │   │
│  │  Assistant: I'm doing well, thank you!        │   │
│  │                                               │   │
│  └───────────────────────────────────────────────┘   │
│                                                     │
│  ┌─ Input ───────────┐ [Send]                       │
│  │ Type your message…  │                             │
│  └─────────────────────┘                             │
└─────────────────────────────────────────────────────┘
```

- **Technology:** Vanilla HTML + Tailwind CSS (CDN) + vanilla JavaScript.
- **Communication:** POSTs to `/v1/chat/completions` with `stream: true` for SSE streaming.
- **Features:** Message display, streaming token-by-token, send button.

### 6.2 CLI Interface (main_server.cpp)

The server is a CLI application (entry point `src/server/main_server.cpp`, built into the `tekom_server` static library — no CMake executable target produces a standalone server binary yet) with extensive flags:

```
main_server [options]

Model:
  -m, --model <path>           GGUF/Safetensors model file
      --model-alias <name>     Display name in API responses
      --lora <path>            LoRA adapter
      --lora-scaled <p,s>      Scaled LoRA (path,scale)

Hardware:
  -c, --ctx-size <n>           Context size (default: 4096)
  -ngl, --n-gpu-layers <n>     GPU offload layers (default: 0)
  -b, --batch-size <n>         Logical batch size (default: 512)
  -ub, --ubatch-size <n>       Physical micro-batch size (default: 512)
  -t, --threads <n>            CPU threads (default: 4)
  -fa, --flash-attn            Enable FlashAttention
      --kv-cache-type <t>      f32, f16, bf16, q8_0, q4_0, q5_0, q4_1, q5_1, turbo (default: f32)
  --turbo-quant <t>        KV quant used during prefill: bf16, fp16, f16, int8, int4 (default: f32)
      --no-mmap                Disable memory-mapped model loading
      --mlock                  Lock model in RAM

Network & Security:
  --host <ip>                  Listen address (default: 127.0.0.1)
  -p, --port <port>            Listen port (default: 8080)
      --api-key <key>          Bearer token for auth
      --path <dir>             Custom static web root
      --timeout <s>            Request timeout (default: 300)
      --threads-http <n>       HTTP worker threads (default: 4)
  -P, --parallel <n>           Concurrent request slots (default: 4)

Sampling:
      --temp <f>               Temperature (default: 0.8)
      --top-k <n>              Top-k (default: 40)
      --top-p <f>              Top-p (default: 0.95)
      --min-p <f>              Min-p (default: 0.05)
      --repeat-penalty <f>     Repetition penalty (default: 1.1)
```

### 6.3 API Endpoints

| Method | Path | Description | Request Body | Response |
|--------|------|-------------|-------------|----------|
| POST | `/v1/chat/completions` | OpenAI chat completions | `chat_completion_request` JSON | OpenAI chat completion JSON or SSE stream |
| POST | `/v1/completions` | OpenAI text completions | Completion request JSON | OpenAI completion JSON |
| GET | `/v1/models` | List models | — | Models list JSON |
| POST | `/v1/messages` | Anthropic messages API | Anthropic-format JSON | Anthropic response JSON |
| GET | `/health` | Health check | — | `{"status": "ok"}` |
| POST | `/` | Web UI chat | HTML form | HTML response |

---

## 7. Non-Functional Requirements

### 7.1 Performance

- **NFR-1:** All backend dispatch MUST go through `BackendFactory::instance().select_backend()` with device-aware routing.
- **NFR-2:** The KV cache MUST use PagedAttention with block-based allocation to minimize memory fragmentation.
- **NFR-3:** The scheduler MUST interleave chunked prefill with decode to maintain low TTFT and flat ITL under concurrent load.
- **NFR-4:** GPU backends (CUDA/Metal) SHOULD fall back to CPU for ops without native kernels — correctness over speed.
- **NFR-5:** `MemoryPlanner` MUST minimize peak memory usage by reusing buffers whose lifetimes don't overlap.
- **NFR-6:** `GpuTensorTracker` MUST minimize unnecessary CPU-GPU transfers by tracking tensor residency.

### 7.2 Reliability

- **NFR-7:** All memory MUST be RAII-managed via `Buffer` / `shared_ptr` — no manual `free()` calls in library code.
- **NFR-8:** The server MUST handle SIGINT gracefully (clean shutdown of HTTP listener, scheduler, and model).
- **NFR-9:** The KV cache MUST support emergency purge (for OOM recovery).
- **NFR-10:** The server MUST enforce request timeouts (`--timeout`) to prevent hung connections.

### 7.3 Security

- **NFR-11:** API-key authentication MUST be enforced via `Authorization: Bearer <key>` when `--api-key` is configured.
- **NFR-12:** The server MUST warn at startup if no API key is configured (unauthenticated access).
- **NFR-13:** Input validation MUST occur at trust boundaries (HTTP request parsing, model path validation).
- **NFR-14:** Model file loading MUST NOT memory-map files when `--no-mmap` is set (for environments without mmap support).

### 7.4 Portability

- **NFR-15:** The engine MUST build on Linux, macOS, and Windows (CMake with platform-specific branches).
- **NFR-16:** Metal backend MUST be auto-detected on Apple via `find_library` and conditionally linked.
- **NFR-17:** CUDA backend MUST be opt-in via `cmake -DENABLE_CUDA=ON` and fall back to CPU if nvcc is unavailable.

### 7.5 Maintainability

- **NFR-18:** All code MUST be in the `tekom` namespace.
- **NFR-19:** Error handling MUST use exceptions (`throw std::runtime_error(...)`) — no return codes.
- **NFR-20:** Include guards MUST use `#pragma once`.
- **NFR-21:** The codebase MUST compile with `-Wall -Wextra -pedantic` warnings enabled.

### 7.6 Observability

- **NFR-22:** Metrics MUST be thread-safe (mutex-protected) for concurrent access from HTTP handlers and scheduler.
- **NFR-23:** Tracing MUST support span-based profiling of inference operations.
- **NFR-24:** Log output MUST go to stderr with configurable verbosity levels.
- **NFR-25:** GPU profiling MUST support layer-level and kernel-level latency tracking, memory bandwidth measurement, VRAM usage reporting, and stream utilization metrics.

---

## 8. Assumptions and Uncertainties

### 8.1 Sections with Missing or Incomplete Information

| Section | Issue | Details |
|---------|-------|---------|
| **Server Tokenizer** | Implemented | The full `Tokenizer` library (BPE/WordPiece/Unigram) is loaded by `llama_model::load_tokenizer()` and is now fully wired into the HTTP server's request/response path. `llama_server::tokenize()`/`detokenize()` route through the model's real tokenizer when a model is loaded; the simplified identity/hash tokenizer remains only as an explicit demo-mode fallback (no model loaded). `start_async()` loads the tokenizer at startup and warns on vocab-size mismatch; chat/completions/messages handlers surface tokenization errors as `500`. |
| **GPU Kernels** | Implemented (verified) | CUDA and Metal backends provide real GPU kernels for matmul, elementwise, RMSNorm, FlashAttention-2, and PagedAttention, dispatched via `BackendFactory` capability routing. FlashAttention-2 is implemented for both CUDA (`flash_attn_v2_kernel` + split-K for long sequences) and Metal (`flash_attention_v2` shader). **Verified:** `runtime_test_metal_transformer` compares transformer prefill/decode against a CPU reference across CPU + Metal + CUDA backends, and `runtime_test_gpu_validation` checks RMSNorm against the CPU reference. PagedAttention: the KV-cache manager (`llama_kv_cache_view`) is CPU-side C++; the native decode kernel is `paged_attention_v2` on Metal (`caps.paged_attention_cache`, the executor's decode fast path) — the old `paged_attention_v1` shader/CUDA kernel was removed 2026-12-12 as dead code (its score loop read uninitialized thread-local memory; only the IR placeholder path called it), while the CPU backend gathers attention through the KV view. RoPE (`dispatch_yarn_rope`): the host precomputes the per-pair frequency table + magnitude scale (`build_rope_freqs`, standard/NTK/YaRN) and the backends rotate — CPU is bit-exact to the host reference, Metal is verified to 1e-4 (`runtime_test_rope_backend`; MiniCPM5-1B-Q8_0 40-token-greedy real-model A/B is token-identical pre- and post-change — top-8 token sets agree at every step, max logit delta ≤6e-5, MSL-vs-libm ulp); the old CUDA kernel was broken and was removed (D4) — CUDA does not advertise the capability and the host `apply_rope` fallback is used. GGUF dequantization is complete for all 44 quantization types via `dequant_element`/`can_dequant` (`src/core/quant_block.cpp`). |
| **IR Executor** | Limited op coverage | The executor handles ADD, MUL, MATMUL, RELU, LINEAR, RESHAPE, TRANSPOSE, CONCAT, IDENTITY, WEIGHT, RMS_NORM, SWIGLU, ROPE, PAGED_ATTENTION, and the fused FUSED_RMSNORM_GEMV / FUSED_SWIGLU ops. Only CONV2D remains unexecuted (the `default:` case breaks silently). |
| **GGUF Dequantization** | Implemented | The GGUF parser loads tensor data via the IR layer. The `WeightDispatcher` preserves quantization metadata, and full dequantization is implemented for all 44 quantization types via `dequant_element`/`can_dequant` (`src/core/quant_block.cpp`). |
| **ONNX Parser** | Minimal implementation | Uses protobuf-lite parsing; full ONNX op coverage is not verified. |
| **Safetensors Parser** | Minimal implementation | Parsing logic exists but detailed format handling is not documented. |
| **Model Forward Pass** | Implemented | `llama_context::encode()`/`decode()` now use the `TransformerExecutor` for real weight-based inference. The previous synthetic-logits demo mode has been replaced. |
| **LoRA** | Implemented | When `lora_path` is set, `load()` ends with `apply_lora()`: it parses the adapter GGUF (`<base>.lora_a` / `<base>.lora_b`, llama.cpp convention; `general.type` = "adapter", `adapter.type` = "lora") and folds each pair into the base weight in FP32 — `W' = W + s·(BᵀAᵀ)` (`W@x + s·B(Ax)` graph semantics; transposed form for embedding targets), `s = lora_scales[path]` (default 1.0) × `alpha/rank` when `adapter.lora.alpha` is present. Quantized base tensors carry no FP32 copy (the device keeps raw bytes), so a folded quantized target is dequantized on demand and re-quantized into `raw_data` (reference types only: F16/BF16/Q4_0/Q4_1/Q5_0/Q5_1/Q8_0; other quant types throw). Unpaired A/B tensors, unknown base tensors, rank/shape mismatches, and non-LoRA `adapter.type` fail loudly. Pinned by `model_test_lora` (8 hand-computed tests: linear + embedding folds, per-adapter scale, absent alpha, four error paths, Q8_0 re-quantization round-trip). Verified on synthetic GGUFs; a real-model adapter run remains a future smoke item. |
| **GBNF Grammar** | Simplified | Grammar state machine is defined in `llama_sampler` but full GBNF parsing is not implemented. `build_grammar()` and `mask_grammar()` are no-ops that allow all tokens. |
| **YaRN RoPE Scaling** | Implemented | The executor's host `build_rope_freqs` builds the per-pair frequency table + magnitude scale when a layer's `RopeSpec::scaling == YaRN`: each pair's frequency blends the interpolated (`freq_scale`-scaled) and unscaled extrapolation frequencies through a linear ramp between `corr_low`/`corr_high` (from `beta_fast`/`beta_slow`/`orig_ctx`), and cos/sin are scaled by `mscale = attn_factor·(1 + 0.1·ln(1/scale))` — the llama.cpp `rope_yarn` reference. The rotation runs on the backend `dispatch_yarn_rope` kernel when the backend advertises `yarn_rope` (CPU, Metal) and falls back to the host `apply_rope` otherwise (the CPU dispatch is bit-identical to the host loop). Params come from GGUF `rope_scaling.*` via `build_model_graph`; standard scaling is bit-identical to pre-YaRN. Pinned by `rope_yarn_numerical` (tests/core), `runtime_test_rope_backend` (backend dispatch, CPU bit-exact / Metal ≤1e-4); the MiniCPM5-1B-Q8_0 40-token-greedy real-model A/B is token-identical pre- and post-change (top-8 token sets agree at every step, max logit delta ≤6e-5, MSL-vs-libm ulp). |
| **Observability Export** | In-memory only | Metrics and traces are collected in-memory; no HTTP endpoint for Prometheus scraping is exposed. |
| **Scheduler** | Implemented | `llama_scheduler` is fully implemented with TRUE continuous batching (D6-P3): priority-ordered admission into per-request KV slots, one batched `decode()` per step (one token per active request, per-slot attention grouping), per-request persistent sampler, TTFT/ITL tracking, and a background worker thread. (The earlier "chunked 512-token prefill" description was never in the code path — `step()` always ran each request to completion — and the `prefill_states_` scaffolding was removed in D6-P3.) |
| **MemoryPlanner** | Implemented (standalone by decision) | `MemoryPlanner` with scratch buffers and tensor lifetime analysis is implemented. D6-P4 decided it stays standalone (not wired into the `TransformerExecutor` scratch path) — see R-8 for the evidence (type-keyed pre-allocated pool vs per-layer transient scratch; fixed 24/96 MiB cost; no runtime lifetimes to plan). `allocate_scratch` now grows the pool on oversize instead of returning an undersized buffer. |
| **WeightDispatcher** | Implemented | `WeightDispatcher` loads weights with quantization awareness and routes single-token GEMV for all 41 quantized types via the backend-generic `dispatch_gemv` entry point (F32/F16/BF16 use FP32 matmul). Metal implements 22 dedicated raw-A GEMV kernels (Q4_0, Q8_0, FP8_E5M2, the six K-quant types, Q4_1, Q5_0, Q5_1, Q8_1, and the nine IQ types) with a dequant+matmul fallback for the remaining nineteen (Q1_0_LEGACY, Q2_0_LEGACY, Q2_1, Q3_0, Q3_1, Q6_0, IQ8_S, FP8_E4M3, MXFP4, NVFP4, Q2_0, Q1_0, TQ1_0, TQ2_0, I8, I16, I32, I64, F64); CPU's generic `dispatch_gemv` covers the full set (dedicated kernels plus a `dequant_element` loop); CUDA has dedicated Q4_0/Q8_0/FP8_E5M2 kernels but its generic `dispatch_gemv` is not implemented, so CUDA falls back to matmul. |

### 8.2 Explicit Assumptions

- **A-1:** The project is in active development across phases (5–9). Not all planned features are fully implemented.
- **A-2:** The server is designed for single-model deployment (one model loaded per server instance).
- **A-3:** The six example executables (`hello_tensor`, `tokenize`, `load_model`, `chat_completion`, `streaming`, `custom_backend`) and the 47 self-contained CTest test binaries (auto-generated from `tests/<area>/test_*.cpp|.mm`, named `<area>_<test>`) serve as the only tests — there is no test framework.
- **A-4:** The `static_cast<float*>` pattern used throughout the codebase bypasses type safety for non-FLOAT32 tensors. Consumers are expected to know the actual dtype.
- **A-5:** The project assumes a Unix-like environment for the HTTP server (uses `<sys/socket.h>`, `<netinet/in.h>`). Windows support uses `<winsock2.h>` conditionally.
- **A-6:** The KV cache block size defaults to 16 tokens. This is a tunable parameter exposed via the constructor.
- **A-7:** The scheduler's prefill chunk size is hardcoded to 512 tokens (`PREFILL_CHUNK_SIZE`).
- **A-8:** The server's simplified tokenizer (32,000-entry identity vocabulary with hash-based fallback for unknown words) is retained as an explicit **demo-mode fallback** — it is used only when no model is loaded, and is never mixed with the real tokenizer's output.
- **A-9:** The full `Tokenizer` library (BPE/WordPiece/Unigram with normalizer, pretokenizer, and JSON config loading) is implemented, loaded by `llama_model::load_tokenizer()`, and fully integrated into the HTTP server's request/response path.
- **A-10:** The server enforces a 10 MB maximum request size to prevent OOM/Slowloris attacks.
- **A-11:** `llama_context::forward_pass()` now uses the `TransformerExecutor` for real weight-based inference through loaded GGUF/safetensors tensors.
- **A-12:** The `BackendFactory` singleton is thread-safe for concurrent `select_backend()` calls. Backend registration happens once at construction.
- **A-13:** The `DeviceType` and `ResidencyState` enums are used throughout the tensor system to track data location and transfer state.

### 8.3 Items Requiring Review

- **R-1:** The relationship between `IRGraph`/`IRExecutor` and the `TransformerExecutor`/`llama_context` pipeline: the IR layer is used during GGUF/safetensors parsing, but the forward pass now goes through `TransformerExecutor` with `WeightDispatcher` for quantization-aware weight access. The IR executor is not yet used in the main inference path.
- **R-2 (resolved):** The server now wires `llama_scheduler` end-to-end (D6): inference handlers submit `llama_request`s and block on promise-backed callbacks; `submit()` rejects after `stop()`; `stop()` drains the queue via `error_callback` so no HTTP worker hangs; admission is priority-ordered (`llama_request::priority`, FIFO among ties). The scheduler runs TRUE continuous batching (D6-P3): per-request KV slots, one batched `decode()` per step. `ContinuousBatchScheduler` (`batching.cpp`) remains a standalone generic priority batch queue — its `collect()` deadlock (condition variable never notified on completion) is fixed and covered by `core_test_batching`.
- **R-3:** The `log.cpp` source file is compiled but `log.h` appears self-contained. The purpose of `log.cpp` is unclear.
- **R-4:** The `gpu_backend.cpp` source file exists but its API surface is limited. It serves as a thin wrapper around backend-specific implementations.
- **R-5:** The `kernel_tuner.cpp` source is compiled but has no header. Its purpose and API are unknown.
- **R-6:** The `metal_backend.mm` source uses Objective-C++ and has actual Metal API usage (not just stubs). The full capability set is defined in `KernelCapability`.
- **R-7 (resolved):** The server's `tokenize()`/`detokenize()` now route through the full `Tokenizer` loaded by `llama_model` when a model is present. Remaining item: the model's tokenizer vocab size is *warned* on mismatch with `n_vocab` but not hardened (e.g. no automatic vocab-size reconciliation in the sampler).
- **R-8 (decided, D6-P4):** The `MemoryPlanner` remains STANDALONE — deliberately not wired into the `TransformerExecutor` scratch path. Evidence: (1) its scratch pool is keyed by type (GEMV/FLASH_ATTENTION/ROPE) and pre-allocated at fixed sizes (24 MiB CPU / 96 MiB GPU) at construction — before any model is loaded, so it can't be sized from the model and wiring it in would pay that cost unconditionally; (2) the executor's scratch is transient per layer (allocated inside `execute_attention`/`execute_ffn`, freed at layer end), so a pool would save malloc calls, not peak memory — and the real pressure is weights + KV, not scratch; (3) `compute_schedule()`'s lifetime planning is an offline tool with no runtime lifetimes to plan (executor scratch lives within one layer call); (4) GPU scratch would need per-backend device-resident buffer handling the planner's Buffer factory doesn't do. D6-P4 fixed a latent bug (`allocate_scratch` returned the pool buffer even when smaller than requested — now it grows the entry) pinned by `memory_planner_scratch_grows_on_oversize`. Integration would become worthwhile if scratch peak (not just allocation count) ever shows up in a profile.

---

## 9. Non-Functional Requirements: Legal & Compliance Safeguards

### 9.1 GPL Contamination Defense
* **Boundary**: Code files must strictly remain clear of copy-pasted implementation blocks from GPL-licensed software (e.g., core reference-implementation helper utilities).
* **Implementation**: The architecture must wrap logic through completely custom, modular interfaces. AI code generation prompts must define logic using functional pseudocode descriptions rather than structural matching.

### 9.2 Zero-Liability Architecture
* **Boundary**: All memory offloading, RAM locking (--mlock), and asynchronous SSD layer-streaming functions must be wrapped in strict OS-level exception-handling scopes.
* **Text Requirement**: Every file header must reference an absolute "AS IS" liability waiver protecting the individual developer from claims involving consumer system crashes, data corruption, or hardware depletion.

---

## 10. Open Questions

1. **Tokenizer integration** (resolved): The full `Tokenizer` library is now wired into the HTTP server's request/response path — `tokenize()`/`detokenize()` route through the model's real tokenizer when a model is loaded. Open follow-ups: (a) vocab-size mismatch between tokenizer and `n_vocab` is only warned, not reconciled; (b) `llama_context::complete()` still hardcodes EOS as token 0, which is inconsistent with real tokenizer EOS ids.
2. **WeightDispatcher kernel coverage** (resolved): all 41 quantized types route through the backend-generic `dispatch_gemv` entry point (F32/F16/BF16 use FP32 matmul). Metal has 22 dedicated raw-A kernels (Q4_0, Q8_0, FP8_E5M2, the six K-quant types, Q4_1, Q5_0, Q5_1, Q8_1, the nine IQ types) and a dequant+matmul fallback for the remaining nineteen (Q1_0_LEGACY, Q2_0_LEGACY, Q2_1, Q3_0, Q3_1, Q6_0, IQ8_S, FP8_E4M3, MXFP4, NVFP4, Q2_0, Q1_0, TQ1_0, TQ2_0, I8, I16, I32, I64, F64); CPU's generic `dispatch_gemv` covers the full set; CUDA's generic entry is unimplemented (matmul fallback). Verified by `runtime_test_quant_gemv_kernel*`, `runtime_test_quant_golden`, `runtime_test_quant_e2e`, and `runtime_test_metal_quant_gemv`.
3. **FlashAttention status** (resolved): Implemented for both CUDA (`flash_attn_v2_kernel` + split-K for long sequences) and Metal (`flash_attention_v2` shader). Verified by `runtime_test_metal_transformer` (transformer prefill/decode vs CPU reference across CPU + Metal + CUDA backends). Split-K at `seq_k > 2048` is a fixed heuristic.
4. **PagedAttention kernels** (resolved): Metal has a native paged-attention decode kernel (`paged_attention_v2`, `caps.paged_attention_cache`); the CPU backend gathers through the KV view (the KV-cache manager is CPU-side C++). The old `paged_attention_v1` shader/CUDA kernel was removed 2026-12-12 as dead code. Block size defaults to 16 tokens and is configurable via the `llama_kv_cache_view` constructor.
5. **MemoryPlanner integration** (resolved, D6-P4): standalone by decision — see R-8 for the evidence. The type-keyed pool pre-allocates 24 MiB (CPU) / 96 MiB (GPU) before any model loads, while executor scratch is transient per layer, so wiring it in costs fixed memory without reducing peak. D6-P4 fixed the undersized-pool-buffer bug (`allocate_scratch` now grows on oversize) and pinned it with `memory_planner_scratch_grows_on_oversize`.
6. **ContinuousBatchScheduler** (resolved, D6): separate role, not an experimental path — `llama_scheduler` is the engine's request scheduler (server-wired; priority admission, TTFT/ITL stats), while `ContinuousBatchScheduler` is a standalone generic priority batch queue over user-supplied compute functions (used by `core_test_batching`). **True continuous batching (multiple requests in one forward pass) is now implemented** (D6-P3): per-request KV slots + one batched `decode()` per scheduler step + per-slot attention grouping in `execute_attention`. Pinned by `model_test_continuous_batching` (batched-vs-serial token identity, slot isolation, exhaustion) and the real-model A/B (single + 2-concurrent, token-identical to the serial path).
7. **Async execution**: What is the current test coverage for `AsyncHandle` and async prefill/decode? Are there known issues with stream synchronization?
8. **LoRA inference** (resolved): Implemented at load time — `llama_model::load()` ends with `apply_lora()`, which folds the adapter GGUF into the base weights (`W' = W + s·(BᵀAᵀ)`, `s = lora_scales[path]` × `alpha/rank`; quantized targets re-quantized, reference types only; see FR-9.3 and the 8.1 table). Verified against hand-computed expectations on synthetic GGUFs (`model_test_lora`, 8 tests); a real-model adapter run is a future smoke item under the acceptance-criteria #7 oracle.

---

## 11. Future Work

Deferred items, not on the current critical path.

- **CI / automated test workflow** (deferred 2026-10-03). No CI exists — the 47-test CTest suite plus a clean build is the gate, but it only runs manually. The build has **no external dependencies** for CPU+Metal (only `CUDAToolkit`, behind opt-in `ENABLE_CUDA`), so the gate is a single line: `cmake -S . -B build && cmake --build build -j && ctest --test-dir build --output-on-failure`. Two candidate approaches, neither adopted yet:
  - *Local gate:* a git `pre-push` hook running the gate (zero deps), and/or a file-watcher loop (`fswatch`/`swim`) for continuous feedback while coding.
  - *Hosted:* a GitHub Actions matrix — `macos-latest` (Metal+CPU) + `ubuntu-latest` (CPU), optional `cuda` runner — which requires the repo to live on a remote (there is currently **no git remote**).

  Blocked only by the absence of a remote; revisit when the project is hosted.

---

*End of PRD.*
