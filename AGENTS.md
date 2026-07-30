# AGENTS.md

## Build & Run

```bash
cd build && cmake .. && make
./mlx_demo          # main demo — quantization, batching, observability, autograd, GPU backends
./demo_phase7       # GPU backend focused
./demo_phase8       # IR model loading (safetensors/gguf)
```

Enable CUDA: `cmake -DENABLE_CUDA=ON ..` (requires CUDA toolkit, nvcc).
Metal is auto-detected on Apple via `find_library`.

## Verification

No test framework. No lint, typecheck, or CI. Verification = rebuild and run the relevant demo. Inline assertions in `main.cpp`, `src/demo_phase6.cpp`, `src/demo_phase7.cpp`, `src/demo_phase8.cpp` are the only tests.

## Architecture (quick reference)

Namespace: `mlx_engine`. See `CLAUDE.md` for full architecture doc.

Key patterns:
- Immutable tensors — operations return new tensors, never modify in place.
- Lazy evaluation — factory functions (`add`, `mul`, `matmul`, etc.) register ops into a `Program`; call `prog.sync()` to execute.
- Strategy pattern — `IBackend` interface; swap CPU/CUDA/Metal via constructor injection.
- Autograd — `GradientTape` records forward ops; `tape.backward(output)` computes gradients. Use `*_tape` factory variants (e.g. `mul_tape`, `sum_tape`) when gradient recording is needed.

## Gotchas

- **Type casting everywhere**: `static_cast<float*>` on `data_ptr()` is routine — this bypasses type safety for non-FLOAT32 tensors. Be careful when working with quantized data.
- **Exceptions only**: `throw std::runtime_error(...)`. No try/catch in library code.
- **Memory**: RAII via `shared_ptr<Buffer>`. Always pass allocator + backend to factory functions.
- **GPU backends fall back to CPU** for most ops — real GPU kernels are not yet implemented.
- **IR executor** only handles ADD, MUL, MATMUL.
- **No structured logging** — uses `std::cout`.
- **No README** — `CLAUDE.md` is the primary docs file.
