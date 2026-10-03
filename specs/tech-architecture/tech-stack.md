# Project Context

## Stack
- **Language**: C++17
- **Build System**: CMake 3.18+
- **Project**: mlx_engine v0.1.0 — a low-level ML inference engine
- **Dependencies**: None (pure C++ implementation using standard library only)
- **Runtime**: Standalone executable (no web server, no API endpoints)

## Architecture

### Pattern: Layered + Hexagonal (Ports & Adapters)
The codebase uses a layered architecture with hexagonal boundaries via pure virtual interfaces:

```
include/mlx_engine/
  core/          -- types, tensor, memory, program, ops, gradient_tape, quantization, batching, observability
  backend/       -- IBackend interface + CPU/CUDA/Metal/GPU implementations, kernel_tuner, cpu_allocator
  ir/            -- IRGraph/IRLayer, IRExecutor, OnnxParser, GgufParser

src/
  core/          -- batching.cpp, quantization.cpp, observability.cpp, gradient_tape.cpp
  backend/       -- cpu_backend.cpp, cpu_allocator.cpp, gpu_backend.cpp, metal_backend.cpp, cuda_backend.cpp, kernel_tuner.cpp
  ir/            -- onnx_parser.cpp, ir_executor.cpp, gguf_parser.cpp
```

### Core Design Patterns

1. **Immutable Tensors** — Once created, tensors cannot be modified; operations return new tensors
2. **Strategy Pattern** — Pluggable backends (CPU, GPU, Metal, CUDA) via `IBackend` interface
3. **Lazy Evaluation** — Operations are registered in a `Program` graph and executed on `sync()`
4. **Autograd System** — Gradient tape records operations for automatic differentiation

### Data Flow
- **Entry Point**: `main.cpp` (CLI demo application)
- **Secondary Demo**: `src/demo_phase6.cpp` (focused autograd testing)
- **No I/O Layer**: This is a library with demo executables, not a server

### Key Components

**Backend System**:
- `IBackend` interface with dispatch methods (dispatch_add, dispatch_mul, dispatch_matmul, etc.)
- Implementations: CPU (SIMD with `#pragma omp simd`), GPU (stub), Metal (Apple), CUDA (NVIDIA, planned)
- `KernelTuner` for optimizing kernel parameters with benchmarking and caching

**Core Engine**:
- **Tensor** — Immutable data handle with shape, dtype, and device metadata
- **Program** — Lazy execution graph that collects operations
- **IOperation** — Abstract base for all operations (Add, Mul, Matmul, ReLU, Transpose, etc.)
- **GradientTape** — Records forward operations, computes gradients via backward pass

**Data Types**:
- FLOAT32, FLOAT16, BFLOAT16
- INT32, UINT8, INT8, INT4

**Additional Features**:
- **Quantization** — Convert between precision formats (BF16, INT8, INT4)
- **Continuous Batching** — Scheduler for inference requests with priority
- **Observability** — Prometheus metrics export and distributed tracing

**IR/Parsers**:
- ONNX parser for importing models
- GGUF parser for loading quantized models (reference-implementation format)

## Conventions (Observed)

### Error Handling
- **Exceptions only** — No custom error types, Result/Option monads, or error codes
- **No try/catch in library code** — Exceptions propagate to caller (demo executables don't catch them)
- **Pattern**: `throw std::runtime_error("message")` or `throw std::bad_alloc()`
- **Notable gap**: Runtime errors crash the process (no graceful degradation)

### API Design
- **Factory functions with lazy graph registration** — Operations register in `Program` without executing
- **Tape-aware variants** — Parallel `*_tape` functions for autograd (e.g., `add()` vs `add_tape()`)
- **Immutable Tensors with shared ownership** — Multiple tensors can share a Buffer via shared_ptr
- **Zero-copy views** — `offset_` field allows slices/views pointing into same buffer

### Type Safety
- **Consistent `enum class` usage** — Scoped enums throughout (DType, QuantType, RequestPriority, OpType, Kind, GgufQuant)
- **Type-safety gap**: Frequent `static_cast` to raw pointers (e.g., `static_cast<float*>`) bypasses type system at runtime
- **Potential UB**: Wrong dtype passed to casts could cause undefined behavior

### Observability
- **Metrics** — `Metrics` class with counters, gauges, histograms; exports to Prometheus text format and JSON
- **Distributed Tracing** — `TraceCollector`/`TraceSpan` mirroring OpenTelemetry span semantics
- **Kernel Benchmarking** — `KernelTuner` with warmup, measurement, and caching
- **Notable gaps**:
  - No structured logging library (no spdlog, glog)
  - Logging via `std::cout` (no log levels, no file output)
  - Tracing is in-memory only (no Jaeger, Zipkin export)

### Testing
- **No test framework** — No gtest, Catch2, or similar
- **Ad-hoc assertions** in demo files:
  - `main.cpp` — Integration demo with inline assertions (quantization, batching, observability, GGUF parser, autograd)
  - `src/demo_phase6.cpp` — Autograd tests with PASS/FAIL pattern
- **No CI pipeline** — No automated test runner
- **No test fixtures** — GGUF parser demo requires real .gguf file (no test data)

## Signals / Active Considerations

### Consistency Gaps
- **Backend implementations**: CPU backend is functional with SIMD optimization; CUDA, Metal, GPU are stubs (TODO markers)
- **IR executor**: Only handles ADD, MUL, MATMUL operations; other IR ops (RELU, LINEAR, CONV2D, etc.) are skipped
- **Autograd**: Gradient tape works for basic ops (add, mul, sum, relu, transpose); may not cover all operations

### Debt Hotspots
- **KernelTuner**: Uses raw `new`/`delete` for test data (potential memory leaks if exceptions occur)
- **GGUF parser**: Simplified F16/BF16 conversion (bit-shift approach may not handle all edge cases correctly)
- **Type casting**: Frequent `static_cast<float*>` throughout codebase reduces type safety

### Integration Points
- **Hardware backends**: CUDA, Metal, Vulkan not yet implemented (stubs exist)
- **Model formats**: ONNX and GGUF parsers exist but may be incomplete
- **External services**: No integration with model registries, monitoring systems, or deployment platforms

### Conventions
- **Namespace**: All code in `mlx_engine` namespace
- **Include guards**: `#pragma once` used consistently
- **Memory management**: RAII via `Buffer` class with shared_ptr to IMemoryAllocator
- **Code style**: C++17 features (structured bindings, auto, make_shared, etc.)
