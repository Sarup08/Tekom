# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

mlx_engine v0.1.0 — a low-level ML inference engine in C++17 with zero external dependencies. Standalone CLI demos, no server or API layer.

## Build & Run

```bash
cd build && cmake .. && make
./mlx_demo          # main demo (quantization, batching, observability, autograd, GPU backends)
./demo_phase7       # GPU backend focused demo
```

To enable CUDA: `cmake -DENABLE_CUDA=ON ..` (requires CUDA toolkit).

Metal is auto-detected on Apple (linked via `find_library`).

## Architecture

**Layered + Hexagonal (Ports & Adapters)** via pure virtual interfaces:

```
include/mlx_engine/
  core/          types, tensor, memory, program, ops, gradient_tape, quantization, batching, observability
  backend/       IBackend interface + CPU/CUDA/Metal/GPU implementations, kernel_tuner, cpu_allocator
  ir/            IRGraph/IRLayer, IRExecutor, OnnxParser, GgufParser
src/
  core/          batching.cpp, quantization.cpp, observability.cpp, gradient_tape.cpp
  backend/       cpu_backend.cpp, cpu_allocator.cpp, gpu_backend.cpp, metal_backend.mm, cuda_backend.cpp, kernel_tuner.cpp
  ir/            onnx_parser.cpp, ir_executor.cpp, gguf_parser.cpp
```

**Core patterns:**

1. **Immutable Tensors** — once created, never modified; operations return new tensors.
2. **Lazy Evaluation** — factory functions (`add`, `mul`, `matmul`, etc.) register ops in a `Program` graph; `prog.sync()` executes them.
3. **Strategy Pattern** — `IBackend` interface with dispatch methods; swap CPU/CUDA/Metal without touching core.
4. **Autograd** — `GradientTape` records forward ops; `tape.backward(output)` computes gradients. Tape-aware factory functions (`*_tape` variants) exist alongside regular ones.

**Data flow:** Entry point is `main.cpp` → demo executables. No I/O layer, no web server.

## Conventions

- **Namespace**: `mlx_engine` throughout.
- **Include guards**: `#pragma once`.
- **Error handling**: exceptions only (`throw std::runtime_error(...)`). No try/catch in library code.
- **Memory**: RAII via `Buffer` struct with `shared_ptr<Buffer>` and automatic free via allocator.
- **Style**: C++17 (structured bindings, `auto`, `make_shared`).
- **Type casting**: frequent `static_cast<float*>` to raw pointers — this bypasses type safety at runtime. Be aware when working with non-FLOAT32 tensors.

## Testing

No test framework. Verification is via inline assertions in demo executables (`main.cpp`, `src/demo_phase6.cpp`, `src/demo_phase7.cpp`). Rebuild and run the relevant demo to verify changes.

## Key Files

- `CMakeLists.txt` — build config, Metal auto-detect, optional CUDA
- `main.cpp` — master demo (6 demos covering all subsystems)
- `src/demo_phase6.cpp` — autograd-focused tests
- `src/demo_phase7.cpp` — GPU backend tests
- `specs/tech-architecture/tech-stack.md` — full architecture doc
- `specs/tech-architecture/conv.txt` — development conversation log with context on past phases

## Known Gaps

- CUDA, Metal, and GPU backends are functional but use CPU fallback for most ops (real GPU kernels are the next step).
- IR executor only handles ADD, MUL, MATMUL.
- GGUF parser uses simplified F16/BF16 conversion.
- No structured logging (uses `std::cout`).
- Tracing is in-memory only.
