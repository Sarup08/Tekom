# Product Requirements Document — AIEF Engine (mlx_engine)

**Version:** 0.2.0
**Language:** C++17
**Build System:** CMake
**Status:** Current — derived from source code analysis (2026-08-02)

---

## 1. Project Overview

AIEF Engine (mlx_engine) is a low-level, zero-dependency C++17 machine learning inference engine. It provides:

- An **immutable tensor** abstraction with lazy evaluation via a computation graph (`Program`).
- An **autograd** system (`GradientTape`) for automatic differentiation.
- **Quantization** support for BF16, INT8, and INT4.
- **Multi-backend** execution (CPU, CUDA, Metal) via a strategy-pattern interface.
- An **IR (Internal Representation)** layer with parsers for ONNX, GGUF, and Safetensors model formats.
- A **tokenizer library** supporting BPE, WordPiece, and Unigram algorithms with normalizer, pretokenizer, and JSON config loading.
- **LLM-specific** components: model loading, KV-cache management (PagedAttention), token sampling, and chunked prefill scheduling.
- A **standalone HTTP server** (`aief_server`) exposing OpenAI-compatible (`/v1/chat/completions`, `/v1/completions`, `/v1/models`) and Anthropic-compatible (`/v1/messages`) APIs, with SSE streaming and a web chat UI.

The project is organized in phases (Phase 5 through Phase 9), with each phase adding a layer of capability. There is no web framework dependency, no external ML library, and no test framework — verification is done via inline assertions in demo executables and dedicated test binaries (`test_tokenizer`, `test_unigram`, `test_tokenizers`).

---

## 1.1 Change Log

| Version | Date | Changes |
|---------|------|---------|
| 0.1.0 | Initial | Draft derived from source code analysis. |
| 0.2.0 | 2026-08-02 | Updated assumptions and gaps section based on full source review. Added tokenizer library integration status. Corrected YaRN RoPE scaling status (implemented, not config-only). Added scheduler implementation status. Added server request size limit (10 MB). Added A-9 through A-11 assumptions. Added R-7 review item (tokenizer not wired into HTTP path). |

---

## 2. Feature List

| # | Feature / Module | Description |
|---|-----------------|-------------|
| 1 | **Core Tensors & Types** | Immutable `Tensor` objects with shape, dtype, and device metadata; `Shape`, `DType`, and `Buffer` types. |
| 2 | **Lazy Execution Graph (Program)** | Factory functions register operations into a `Program`; `sync()` executes them in topological order. |
| 3 | **Elementwise & Linear Ops** | `add`, `mul`, `matmul`, `sum`, `relu`, `transpose`, `negate`, `fill` — each with a tape-aware variant. |
| 4 | **Autograd (GradientTape)** | Records forward ops; `backward(output)` computes gradients via reverse-mode automatic differentiation. |
| 5 | **Quantization** | `quantize_tensor` / `dequantize_tensor` for BF16, INT8, and INT4 (block-wise, block_size=32). |
| 6 | **Multi-Backend Dispatch** | `IBackend` interface with CPU, CUDA, and Metal implementations; all ops fall back to CPU loops. |
| 7 | **Memory Management** | `IMemoryAllocator` strategy interface; `Buffer` RAII struct with `shared_ptr` ownership. |
| 8 | **IR (Internal Representation)** | `IRGraph` / `IRLayer` decouples model format from execution; `IRExecutor` compiles IR to Programs. |
| 9 | **Model Parsers** | `GgufParser` (GGUF v2/v3), `SafetensorsParser`, `OnnxParser` — all produce `IRGraph`. |
| 10 | **Hugging Face Cache Resolver** | Discovers and resolves cached HF models on disk via `HF_HOME` / `~/.cache/huggingface/hub`. |
| 11 | **Unified Model Loader** | `ModelLoader` accepts local paths, HF repo IDs, or `hf://` scheme strings; auto-detects format. |
| 12 | **LLM Model (llama_model)** | Loads GGUF/safetensors into `llama_model_meta` (architecture, layers, heads, vocab, RoPE params). |
| 13 | **LLM Context (llama_context)** | KV-cache management, prompt encoding (`encode`), single-token decoding (`decode`), full sequence completion (`complete`). |
| 14 | **PagedAttention KV Cache** | `llama_kv_cache_view` with block allocation, reference counting, virtual-to-physical mapping, defragmentation. |
| 15 | **Token Sampling** | `llama_sampler` with temperature, top-k, top-p, min-p, repetition/dry penalties, and GBNF grammar constraints. |
| 16 | **Chunked Prefill Scheduler** | `llama_scheduler` slices long prompts into 512-token chunks, interleaves with decode, supports continuous batching. |
| 17 | **HTTP API Server** | `llama_server` with OpenAI + Anthropic endpoints, SSE streaming, API-key auth, configurable parallelism. |
| 18 | **Web UI** | `WebUI` class serves a Tailwind-styled chat interface at `GET /`. |
| 19 | **Observability** | In-memory `Metrics` (counters, gauges, histograms) with Prometheus and JSON export; `TraceCollector` for span-based tracing. |
| 20 | **Logging** | Structured `LogLevel` (OFF/ERROR/WARN/INFO/DEBUG) with `LOG_INFO`, `LOG_ERROR`, etc. macros. |

---

## 3. Functional Requirements

### 3.1 Core Tensor System

- **FR-1.1:** The engine MUST represent all data as immutable `Tensor` objects. Operations MUST return new tensors; no in-place mutation of existing tensors.
- **FR-1.2:** Tensors MUST carry shape (`Shape`), dtype (`DType`), device ID, and a `Buffer` (RAII-managed memory).
- **FR-1.3:** Zero-copy views MUST be supported via an `offset_` field on `Tensor`, enabling slices without data duplication.
- **FR-1.4:** `Shape::size()` MUST include overflow protection that throws `std::runtime_error` on dimension product overflow.
- **FR-1.5:** Supported dtypes: `FLOAT32`, `FLOAT16`, `BFLOAT16`, `INT32`, `UINT8`, `INT8`, `INT4`. `INT4` is packed (2 elements per byte).

### 3.2 Lazy Execution Graph

- **FR-2.1:** Factory functions (`add`, `mul`, `matmul`, etc.) MUST register `IOperation` instances into a `Program` without executing them.
- **FR-2.2:** `Program::sync()` MUST execute all registered operations in insertion order (guaranteed topologically valid).
- **FR-2.3:** `Program` MUST optionally accept a `GradientTape` for autograd recording.
- **FR-2.4:** `Program::clear()` MUST discard all registered operations.

### 3.3 Operations

- **FR-3.1:** Supported ops: `Add`, `Mul`, `Matmul`, `Sum`, `Relu`, `Transpose`, `Negate`, `Fill`.
- **FR-3.2:** Each op MUST implement `IOperation` with `inputs()`, `outputs()`, `evaluate()`, and `name()`.
- **FR-3.3:** Each op MUST have a tape-aware counterpart (e.g., `add_tape`, `mul_tape`) that records the operation on a `GradientTape`.
- **FR-3.4:** `Matmul` MUST compute C = A @ B where A is [M×K] and B is [K×N], producing C of shape [M×N].
- **FR-3.5:** `Transpose` MUST swap the last two dimensions.
- **FR-3.6:** `Sum` MUST reduce all elements to a scalar (output shape is empty / scalar).

### 3.4 Autograd

- **FR-4.1:** `GradientTape` MUST record forward operations (add, mul, matmul, sum, relu, transpose, negate, fill).
- **FR-4.2:** `tape.backward(output)` MUST compute gradients for all recorded inputs via reverse-mode AD.
- **FR-4.3:** `tape.gradient(x)` MUST return the gradient tensor for input `x`.
- **FR-4.4:** Mul backward MUST snapshot original input values after the forward pass (via `snapshot_mul_inputs()`).
- **FR-4.5:** ReLU backward MUST produce gradient 1 where input > 0, else 0.

### 3.5 Quantization

- **FR-5.1:** `quantize_tensor(input, type, allocator)` MUST return a `QuantizedTensor` wrapping a quantized tensor and its `QuantParams` (scale, zero_point, block_size).
- **FR-5.2:** Supported quantization types: `NONE` (FP32), `BF16`, `INT8` (per-tensor), `INT4` (block-wise, block_size=32).
- **FR-5.3:** `dequantize_tensor(quantized, type, allocator)` MUST convert back to float32.
- **FR-5.4:** `QuantizedTensor` MUST be a separate struct (not a property of `Tensor`) because `Tensor` is immutable.

### 3.6 Backend Dispatch

- **FR-6.1:** All elementwise ops MUST dispatch through `Backend::dispatch_*` static methods.
- **FR-6.2:** `Backend` MUST provide CPU implementations for: `add`, `mul`, `fill`, `matmul`, `sum`, `relu`, `transpose`, `negate`.
- **FR-6.3:** `CpuBackend`, `CudaBackend`, and `MetalBackend` MUST be swappable via constructor injection (strategy pattern).
- **FR-6.4:** CUDA and Metal backends MUST be detectable at runtime via `is_available()` static methods.
- **FR-6.5:** GPU backends MAY fall back to CPU for ops that lack native kernel implementations.

### 3.7 Memory Management

- **FR-7.1:** `IMemoryAllocator` MUST be an abstract interface with `allocate()`, `free()`, and `get_device_id()`.
- **FR-7.2:** `Buffer` MUST be an RAII struct that automatically calls `allocator->free(data)` on destruction.
- **FR-7.3:** `BufferPtr` MUST be `std::shared_ptr<Buffer>` for shared ownership across tensors.
- **FR-7.4:** `CpuMemoryAllocator` MUST use `std::malloc` / `std::free`.

### 3.8 IR & Model Loading

- **FR-8.1:** `IRGraph` MUST represent a complete computational graph with named layers, inputs, outputs, and symbolic shape bindings.
- **FR-8.2:** `IRLayer` MUST support op types: `ADD`, `MUL`, `MATMUL`, `RELU`, `LINEAR`, `CONV2D`, `RESHAPE`, `TRANSPOSE`, `CONCAT`, `IDENTITY`, `WEIGHT`.
- **FR-8.3:** `GgufParser::parse(filepath)` MUST read a GGUF file and produce an `IRGraph` with weight tensors pre-loaded.
- **FR-8.4:** `GgufParser` MUST support GGUF v2 and v3 magic bytes.
- **FR-8.5:** `SafetensorsParser` MUST parse safetensors format files into `IRGraph`.
- **FR-8.6:** `OnnxParser` MUST parse ONNX protobuf files into `IRGraph`.
- **FR-8.7:** `ModelLoader::load(spec, allocator)` MUST accept local paths, HF repo IDs (`org/repo`), HF repo with file (`org/repo:file.gguf`), and `hf://` scheme.
- **FR-8.8:** `HfCacheResolver` MUST resolve models from the local HF cache directory, supporting cross-platform paths (`HF_HOME`, `HUGGINGFACE_HUB_CACHE`, `~/.cache/huggingface/hub`).
- **FR-8.9:** `IRExecutor` MUST compile an `IRGraph` into a `Program` via `compile()`, with `bind_shape()` for symbolic dimension resolution.

### 3.9 LLM Components

- **FR-9.1:** `llama_model` MUST load GGUF or safetensors files and extract metadata (architecture, layers, heads, embedding dim, vocab size, RoPE params).
- **FR-9.2:** `llama_model` MUST support 27 quantization types (F32, F16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ4_NL, IQ3_S, IQ2_S, IQ4_XS, IQ1_M, IQ8_S, FP8_E4M3, FP8_E5M2).
- **FR-9.3:** `llama_model` MUST support LoRA adapters (`lora_path`, `lora_scales`).
- **FR-9.4:** `llama_context` MUST manage a `llama_kv_cache_view` and support `encode()`, `decode()`, and `complete()` operations.
- **FR-9.5:** `llama_kv_cache_view` MUST implement PagedAttention: block allocation, reference counting, virtual-to-physical mapping, defragmentation, and memory tracking.
- **FR-9.6:** `llama_batch` MUST hold parallel arrays of tokens, positions, sequence IDs, and logit flags for a single forward pass.
- **FR-9.7:** `llama_sampler` MUST apply temperature scaling, top-k filtering, top-p (nucleus) filtering, min-p filtering, and GBNF grammar constraints to select the next token.
- **FR-9.8:** `llama_scheduler` MUST implement chunked prefill (512-token chunks) interleaved with autoregressive decode, supporting continuous batching of up to `n_parallel` concurrent requests.
- **FR-9.9:** `llama_scheduler` MUST track TTFT (time-to-first-token) and ITL (inter-token latency) statistics.
- **FR-9.10:** `llama_context` MUST support YaRN RoPE scaling (extension factor, attention factor, beta fast/slow, original context).

### 3.10 HTTP Server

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
- **FR-10.5:** The server MUST support configurable sampling parameters: temperature, top-k, top-p, min-p, repeat penalty, frequency penalty, presence penalty.
- **FR-10.6:** The server MUST support concurrent request slots (`--parallel`), HTTP worker threads (`--threads-http`), and request timeouts (`--timeout`).
- **FR-10.7:** The server MUST load a model from `--model` path (GGUF or safetensors) at startup.
- **FR-10.8:** The server MUST apply LoRA adapters via `--lora` and `--lora-scaled` flags.
- **FR-10.9:** The server MUST serve a custom web root via `--path` or the embedded `WebUI` HTML at root.
- **FR-10.10:** The server MUST handle SIGINT gracefully (clean shutdown).
- **FR-10.11:** The server MUST warn at startup if no API key is configured.

### 3.11 Web UI

- **FR-11.1:** `WebUI::get_html()` MUST return a complete HTML page with Tailwind CSS (via CDN) and vanilla JavaScript for chat functionality.
- **FR-11.2:** The web UI MUST be served at the root route (`GET /`).

### 3.12 Observability

- **FR-12.1:** `Metrics` MUST support counters (`increment`), gauges (`gauge`), and histograms (`observe`).
- **FR-12.2:** `Metrics` MUST export data in Prometheus text format (`export_prometheus()`) and JSON format (`export_json()`).
- **FR-12.3:** `TraceCollector` MUST support span-based tracing with `start_span()`, `end_span()`, and `add_attribute()`.
- **FR-12.4:** All observability components MUST be thread-safe (mutex-protected).

### 3.13 Logging

- **FR-13.1:** Logging MUST support 5 levels: OFF (0), ERROR (1), WARN (2), INFO (3), DEBUG (4).
- **FR-13.2:** Log output MUST go to stderr.
- **FR-13.3:** The global log level MUST be configurable at runtime via `g_log_level()`.

---

## 4. Data Structures

### 4.1 Core Types

| Type | Location | Description |
|------|----------|-------------|
| `Shape` | `types.h` | `std::vector<int64_t> dims` — dynamic tensor dimensions with overflow-protected `size()`. |
| `DType` | `types.h` | Enum: `FLOAT32`, `FLOAT16`, `BFLOAT16`, `INT32`, `UINT8`, `INT8`, `INT4`. |
| `Buffer` | `memory.h` | RAII struct: `void* data`, `size_t nbytes`, `std::string device_id`, `shared_ptr<IMemoryAllocator> allocator`. |
| `BufferPtr` | `memory.h` | `std::shared_ptr<Buffer>` — shared ownership of device memory. |
| `Tensor` | `tensor.h` | Immutable handle: `Shape shape_`, `DType dtype_`, `BufferPtr buffer_`, `size_t offset_`. |

### 4.2 Operation Types

| Type | Location | Description |
|------|----------|-------------|
| `IOperation` | `operation.h` | Abstract base: `inputs()`, `outputs()`, `evaluate()`, `name()`. |
| `OpPtr` | `operation.h` | `std::shared_ptr<IOperation>`. |
| `AddOp`, `MulOp`, `MatmulOp`, `SumOp`, `ReluOp`, `TransposeOp`, `NegateOp`, `FillOp` | `ops.h` | Concrete ops, each holding input/output `Tensor` vectors. |

### 4.3 Execution Types

| Type | Location | Description |
|------|----------|-------------|
| `Program` | `program.h` | Lazy graph: `vector<OpPtr> ops_`, optional `GradientTape*`. Methods: `add_op()`, `sync()`, `clear()`. |
| `GradientTape` | `gradient_tape.h` | Records forward ops; `backward()`, `gradient()`, `snapshot_mul_inputs()`. |
| `TapeEntry` | `gradient_tape.h` | Private struct: `Kind` (ADD/MUL/FILL/MATMUL/SUM/RELU/TRANSPOSE/NEGATE), input/output pointers, shapes, snapshots. |

### 4.4 Quantization Types

| Type | Location | Description |
|------|----------|-------------|
| `QuantType` | `quantization.h` | Enum: `NONE`, `BF16`, `INT8`, `INT4`. |
| `QuantParams` | `quantization.h` | `QuantType type`, `float scale`, `float zero_point`, `int32_t block_size`. |
| `QuantizedTensor` | `quantization.h` | Wraps `Tensor tensor` + `QuantParams params`. |

### 4.5 Backend Types

| Type | Location | Description |
|------|----------|-------------|
| `IMemoryAllocator` | `memory.h` | Abstract: `allocate()`, `free()`, `get_device_id()`. |
| `CpuMemoryAllocator` | `cpu_allocator.h` | CPU malloc/free implementation. |
| `CpuBackend` | `cpu_backend.h` | Backend ID: `"cpu:simd"`. |
| `CudaBackend` | `cuda_backend.h` | Backend ID: `"cuda:0"`, `is_available()` check. |
| `MetalBackend` | `metal_backend.h` | Backend ID: `"metal:gpu"`, `is_available()` check. |
| `Backend` | `backend.h` | Static dispatch struct with inline CPU implementations for all ops. |

### 4.6 IR Types

| Type | Location | Description |
|------|----------|-------------|
| `IRLayer` | `ir.h` | `name`, `OpType`, `input_names[]`, `output_names[]`, `attrs{}`, `output_shape_hints[]`, `weight_data{}`, `weight_shape{}`. |
| `IRGraph` | `ir.h` | `name`, `layers[]`, `inputs[]`, `outputs[]`, `shape_bindings{}`. |
| `IRExecutor` | `ir_executor.h` | Compiles `IRGraph` → `Program`; `bind_shape()`, `compile()`, `set_input()`, `get_output()`. |

### 4.7 Parser Types

| Type | Location | Description |
|------|----------|-------------|
| `GgufParser` | `gguf_parser.h` | Static `parse()`, `get_metadata()`, `list_tensors()`. Internal: `ParsedGguf` (version, metadata, tensor infos), `GgufQuant` enum. |
| `SafetensorsParser` | `safetensors_parser.h` | Static `parse()`, `parse_bytes()`, `list_tensors()`. |
| `OnnxParser` | `onnx_parser.h` | Static `parse()`, `parse_bytes()`. |
| `ModelLoader` | `model_loader.h` | Static `load()`, `resolve_path()`, `supported_extensions()`, `detect_format()`. |
| `HfCacheResolver` | `hf_cache_resolver.h` | Static `get_cache_dir()`, `repo_to_cache_dir()`, `find_in_cache()`, `list_cached_models()`, `is_valid_model_file()`, `resolve()`. |

### 4.8 LLM Types

| Type | Location | Description |
|------|----------|-------------|
| `llama_quant_type` | `llama_model.h` | Enum: 27 quantization types (F32 through FP8_E5M2). |
| `llama_arch` | `llama_model.h` | Enum: OTHER, LLAMA, FALCON, BAICHUAN, GROK, GPT2, GPTJ, MPT, BLOOM, etc. |
| `llama_model_config` | `llama_model.h` | Model loading config: path, LoRA, GPU layers, flash attention, KV cache type, RoPE params, context/batch size. |
| `llama_model_meta` | `llama_model.h` | Model metadata: name, architecture, n_vocab, n_ctx_train, n_embd, n_layer, n_head, n_head_kv, n_ff, RoPE params. |
| `llama_tensor_info` | `llama_model.h` | Per-tensor: name, shape, quant type, dequantized dtype, offset, size. |
| `llama_model` | `llama_model.h` | Loads GGUF/safetensors; exposes `meta()`, `get_tensor_info()`, `tensor_names()`, `load()`, `free()`. |
| `llama_token_data` | `llama_context.h` | `uint32_t id`, `float logit`, `float p`. |
| `llama_sampling_params` | `llama_context.h` | Sampling config: temperature, top-k/p, min-p, penalties, grammar, prev_tokens. |
| `llama_sampler` | `llama_context.h` | Applies sampling: `init()`, `apply_top_k()`, `apply_top_p()`, `apply_min_p()`, `apply_temperature()`, `apply_grammar()`, `sample()`, `softmax()`. |
| `llama_kv_block` | `llama_context.h` | KV cache block: `key[]`, `value[]`, `freed`, `ref_count`. |
| `llama_kv_cache_view` | `llama_context.h` | PagedAttention manager: block alloc/free, ref counting, key/value pointer access, defragmentation. |
| `llama_batch` | `llama_context.h` | Batch container: `tokens[]`, `positions[]`, `seq_ids[]`, `logits[]`, `n_tokens`. |
| `llama_context` | `llama_context.h` | KV cache + forward pass: `encode()`, `decode()`, `complete()`, `reset_sequence()`, `reset_all()`. |
| `llama_request` | `llama_scheduler.h` | Scheduler queue item: `id`, `type` (PREFILL/DECODE/COMPLETE), `prompt_tokens[]`, `sampling`, `n_predict`, `stream`, `callback`. |
| `llama_scheduler` | `llama_scheduler.h` | Chunked prefill + continuous batching: `submit()`, `start()`, `stop()`, `step()`, TTFT/ITL stats. |

### 4.9 Server Types

| Type | Location | Description |
|------|----------|-------------|
| `http_request` | `server.h` | Parsed HTTP request: `method`, `path`, `headers{}`, `body`, `query_params`. |
| `http_response` | `server.h` | HTTP response: `status_code`, `status_text`, `headers{}`, `body`. Methods: `set_json()`, `set_text()`, `set_sse()`, `to_raw()`, `sse_line()`. |
| `chat_completion_request` | `server.h` | Parsed request body: `model`, `messages[]`, `temperature`, `top_p`, `top_k`, `max_tokens`, `stream`, `stop[]`, plus Anthropic fields. |
| `sse_session` | `server.h` | Streaming session: `id`, `model`, `generated_tokens[]`, `text_chunks[]`, `done`, `error`. |
| `llama_server::server_config` | `server.h` | Full server config: model path, LoRA, GPU layers, host/port, API key, parallelism, sampling defaults, logging. |
| `llama_server` | `server.h` | HTTP server class: `start()`, `stop()`, `handle_request()`, route handlers, response builders. |
| `WebUI` | `web_ui.h` | Embedded HTML chat interface: `get_html()`, `content_type()`. |

### 4.10 Observability Types

| Type | Location | Description |
|------|----------|-------------|
| `Metrics` | `observability.h` | Thread-safe: counters, gauges, histograms. Export: Prometheus text + JSON. |
| `TraceSpan` | `observability.h` | Span: `name`, `attributes{}`, `start_`, `end_`, `duration_ms()`, `set_status()`. |
| `TraceCollector` | `observability.h` | Span collector: `start_span()`, `end_span()`, `add_attribute()`, `get_spans()`, `clear()`. |

---

## 5. API Interfaces

### 5.1 Core Tensor & Factory Functions

```cpp
// Tensor creation
Tensor make_tensor(Shape shape, DType dtype, shared_ptr<IMemoryAllocator> allocator);
Tensor make_filled_tensor(float value, Shape shape, DType dtype, shared_ptr<IMemoryAllocator> allocator);

// Operations (lazy — register on Program)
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
QuantizedTensor quantize_tensor(const Tensor& input, QuantType type, shared_ptr<IMemoryAllocator> allocator);
Tensor dequantize_tensor(const QuantizedTensor& input, QuantType type, shared_ptr<IMemoryAllocator> allocator);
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

// Backend detection
bool CudaBackend::is_available();
bool MetalBackend::is_available();
```

### 5.6 IR & Model Loading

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

### 5.7 LLM Components

```cpp
// Model
llama_model::llama_model(const llama_model_config& config);
void llama_model::load();
const llama_model_meta& llama_model::meta() const;
const llama_tensor_info* llama_model::get_tensor_info(const string& name) const;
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
float* llama_kv_cache_view::key_ptr(int32_t token_idx, int32_t layer);
float* llama_kv_cache_view::value_ptr(int32_t token_idx, int32_t layer);
bool llama_kv_cache_view::defrag(float threshold = 0.5f);
void llama_kv_cache_view::clear();

// Sampling
llama_sampler::llama_sampler(const llama_sampling_params& params = {});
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
```

### 5.8 HTTP Server

```cpp
class llama_server {
public:
    struct server_config { /* see §4.9 */ };

    explicit llama_server(const server_config& config);
    void start();                                    // Blocks until stop
    void start_async();                              // Runs in background thread
    void stop();
    bool is_running() const;
    string url() const;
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

### 5.9 Observability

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

### 5.10 Logging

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
│  AIEF Engine Chat                                   │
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

### 6.2 CLI Interface (aief_server)

The server is a CLI application with extensive flags:

```
aief_server [options]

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
      --kv-cache-type <t>      f16, q8_0, q4_0, fp8_e5m2 (default: f16)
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

- **NFR-1:** All backend dispatch MUST go through inline/static functions (no virtual dispatch overhead) for elementwise ops.
- **NFR-2:** The KV cache MUST use PagedAttention with block-based allocation to minimize memory fragmentation.
- **NFR-3:** The scheduler MUST interleave chunked prefill with decode to maintain low TTFT and flat ITL under concurrent load.
- **NFR-4:** GPU backends (CUDA/Metal) SHOULD fall back to CPU for ops without native kernels — correctness over speed.

### 7.2 Reliability

- **NFR-5:** All memory MUST be RAII-managed via `Buffer` / `shared_ptr` — no manual `free()` calls in library code.
- **NFR-6:** The server MUST handle SIGINT gracefully (clean shutdown of HTTP listener, scheduler, and model).
- **NFR-7:** The KV cache MUST support emergency purge (for OOM recovery).
- **NFR-8:** The server MUST enforce request timeouts (`--timeout`) to prevent hung connections.

### 7.3 Security

- **NFR-9:** API-key authentication MUST be enforced via `Authorization: Bearer <key>` when `--api-key` is configured.
- **NFR-10:** The server MUST warn at startup if no API key is configured (unauthenticated access).
- **NFR-11:** Input validation MUST occur at trust boundaries (HTTP request parsing, model path validation).
- **NFR-12:** Model file loading MUST NOT memory-map files when `--no-mmap` is set (for environments without mmap support).

### 7.4 Portability

- **NFR-13:** The engine MUST build on Linux, macOS, and Windows (CMake with platform-specific branches).
- **NFR-14:** Metal backend MUST be auto-detected on Apple via `find_library` and conditionally linked.
- **NFR-15:** CUDA backend MUST be opt-in via `cmake -DENABLE_CUDA=ON` and fall back to CPU if nvcc is unavailable.

### 7.5 Maintainability

- **NFR-16:** All code MUST be in the `mlx_engine` namespace.
- **NFR-17:** Error handling MUST use exceptions (`throw std::runtime_error(...)`) — no return codes.
- **NFR-18:** Include guards MUST use `#pragma once`.
- **NFR-19:** The codebase MUST compile with `-Wall -Wextra -pedantic` warnings enabled.

### 7.6 Observability

- **NFR-20:** Metrics MUST be thread-safe (mutex-protected) for concurrent access from HTTP handlers and scheduler.
- **NFR-21:** Tracing MUST support span-based profiling of inference operations.
- **NFR-22:** Log output MUST go to stderr with configurable verbosity levels.

---

## 8. Assumptions and Uncertainties

### 8.1 Sections with Missing or Incomplete Information

| Section | Issue | Details |
|---------|-------|---------|
| **Server Tokenizer** | Simplified fallback | `llama_server` uses a trivial identity-hash tokenizer (`init_vocab()` creates `[token:N]` entries) for its own tokenize/detokenize path. The full `Tokenizer` library (BPE/WordPiece/Unigram) exists and is loaded by `llama_model::load_tokenizer()` but is not yet wired into the HTTP server's request path. |
| **GPU Kernels** | Not implemented | CUDA and Metal backends are stubs that fall back to CPU for all ops. Real GPU kernels are a future phase. |
| **IR Executor** | Limited op coverage | The executor only handles ADD, MUL, MATMUL. Other IR op types (LINEAR, CONV2D, RESHAPE, etc.) are defined but not executed. |
| **GGUF Dequantization** | Simplified | The GGUF parser loads tensor data via the IR layer; `llama_model` currently marks all tensors as F32 regardless of actual GGUF quantization type. Full quantization type support (Q4_0, Q5_0, Q8_0, etc.) is not yet applied to weight data. |
| **ONNX Parser** | Minimal implementation | Uses protobuf-lite parsing; full ONNX op coverage is not verified. |
| **Safetensors Parser** | Minimal implementation | Parsing logic exists but detailed format handling is not documented. |
| **Model Forward Pass** | Demo mode | `llama_context::encode()`/`decode()` work in demo mode with synthetic logits when no model file is loaded. Real model inference through the loaded weights is not fully implemented. |
| **LoRA** | Config only | LoRA paths and scales are accepted as config but actual adapter application during inference is not verified in demos. |
| **GBNF Grammar** | Simplified | Grammar state machine is defined in `llama_sampler` but full GBNF parsing is not implemented. `build_grammar()` and `mask_grammar()` are no-ops that allow all tokens. |
| **YaRN RoPE Scaling** | Implemented | `apply_rope_yarn()` is fully implemented in `llama_context.cpp:755-803` with dynamic scale factor computation. Parameters are read from GGUF metadata. |
| **Observability Export** | In-memory only | Metrics and traces are collected in-memory; no HTTP endpoint for Prometheus scraping is exposed. |
| **Scheduler** | Implemented | `llama_scheduler` is fully implemented with chunked prefill (512-token chunks), continuous batching, TTFT/ITL tracking, and a background worker thread. |

### 8.2 Explicit Assumptions

- **A-1:** The project is in active development across phases (5–9). Not all planned features are fully implemented.
- **A-2:** The server is designed for single-model deployment (one model loaded per server instance).
- **A-3:** The demo executables (`mlx_demo`, `demo_phase7`, `demo_phase8`, `demo_phase9`) and tokenizer test executables (`test_tokenizer`, `test_unigram`, `test_tokenizers`) serve as the only tests — there is no test framework.
- **A-4:** The `static_cast<float*>` pattern used throughout the codebase bypasses type safety for non-FLOAT32 tensors. Consumers are expected to know the actual dtype.
- **A-5:** The project assumes a Unix-like environment for the HTTP server (uses `<sys/socket.h>`, `<netinet/in.h>`). Windows support uses `<winsock2.h>` conditionally.
- **A-6:** The KV cache block size defaults to 16 tokens. This is a tunable parameter exposed via the constructor.
- **A-7:** The scheduler's prefill chunk size is hardcoded to 512 tokens (`PREFILL_CHUNK_SIZE`).
- **A-8:** The server's simplified tokenizer uses a 32,000-entry identity vocabulary with hash-based fallback for unknown words.
- **A-9:** The full `Tokenizer` library (BPE/WordPiece/Unigram with normalizer, pretokenizer, and JSON config loading) is implemented and loaded by `llama_model::load_tokenizer()` but is not yet wired into the HTTP server's request/response path.
- **A-10:** The server enforces a 10 MB maximum request size to prevent OOM/Slowloris attacks.
- **A-11:** `llama_context::forward_pass()` generates synthetic random logits — real weight-based inference through the loaded GGUF/safetensors tensors is not yet connected.

### 8.3 Items Requiring Review

- **R-1:** The relationship between `IRGraph`/`IRExecutor` and the `llama_model`/`llama_context` pipeline: the IR layer is used as an intermediate representation during GGUF/safetensors parsing (via `GgufParser::parse()` and `ModelLoader::load()`), but the actual forward pass in `llama_context::forward_pass()` does not yet use loaded weight data — it generates synthetic logits. Connecting real weight-based inference is a known gap.
- **R-2:** The `batching.cpp` source file exists but has no corresponding public header among the examined files. Its API surface is unknown.
- **R-3:** The `log.cpp` source file is compiled but `log.h` appears self-contained. The purpose of `log.cpp` is unclear.
- **R-4:** The `gpu_backend.cpp` source file exists but no corresponding header was found. Its API is undocumented.
- **R-5:** The `kernel_tuner.cpp` source is compiled but has no header. Its purpose and API are unknown.
- **R-6:** The `metal_backend.mm` source uses Objective-C++ but the header shows it falls back to CPU. The actual Metal API usage is not visible from headers.
- **R-7:** The server's `tokenize()`/`detokenize()` methods use a simplified identity-hash approach. The full `Tokenizer` library is loaded by `llama_model` but not integrated into the HTTP request path. This means the server cannot properly tokenize arbitrary user input or detokenize generated tokens for real models.

---

## 9. Non-Functional Requirements: Legal & Compliance Safeguards

### 9.1 GPL Contamination Defense
* **Boundary**: Code files must strictly remain clear of copy-pasted implementation blocks from GPL-licensed software (e.g., core llama.cpp helper utilities).
* **Implementation**: The architecture must wrap logic through completely custom, modular interfaces. AI code generation prompts must define logic using functional pseudocode descriptions rather than structural matching.

### 9.2 Zero-Liability Architecture
* **Boundary**: All memory offloading, RAM locking (--mlock), and asynchronous SSD layer-streaming functions must be wrapped in strict OS-level exception-handling scopes.
* **Text Requirement**: Every file header must reference an absolute "AS IS" liability waiver protecting the individual developer from claims involving consumer system crashes, data corruption, or hardware depletion.

---

*End of PRD.*
