# Tekom

A high-performance C++ inference engine for LLMs with support for CPU, CUDA, and Metal backends.

## Purpose

Tekom is organized around a single principle:

> **Every directory has one responsibility.**

## Repository Layout

```text
tekom/
├── README.md
├── LICENSE
├── CHANGELOG.md
├── CONTRIBUTING.md
├── SECURITY.md
│
├── AI_GUIDE.md
├── repo_map.md
├── roadmap.md
├── implementation_plan.md
│
├── CMakeLists.txt
│
├── cmake/
│   ├── CompilerOptions.cmake
│   ├── Warnings.cmake
│   ├── Dependencies.cmake
│   ├── CUDA.cmake
│   ├── Metal.cmake
│   ├── Testing.cmake
│   ├── Packaging.cmake
│   └── Version.cmake
│
├── docs/
│   ├── architecture/
│   ├── subsystems/
│   ├── contracts/
│   ├── api/
│   ├── development/
│   ├── performance/
│   ├── decisions/
│   ├── glossary.md
│   ├── risks.md
│   └── future_work.md
│
├── include/
│   └── tekom/
│       ├── core/
│       ├── backend/
│       │   ├── cpu/
│       │   ├── cuda/
│       │   └── metal/
│       ├── ir/
│       ├── parser/
│       ├── model/
│       ├── tokenizer/
│       ├── runtime/
│       ├── server/
│       └── util/
│
├── src/
│   ├── CMakeLists.txt
│   ├── core/
│   ├── backend/
│   │   ├── cpu/
│   │   ├── cuda/
│   │   └── metal/
│   ├── ir/
│   ├── parser/
│   ├── model/
│   ├── tokenizer/
│   ├── runtime/
│   ├── server/
│   ├── util/
│   └── apps/
│
├── tests/
│   ├── core/
│   ├── backend/
│   ├── parser/
│   ├── tokenizer/
│   ├── runtime/
│   ├── server/
│   ├── integration/
│   └── test_data/
│
├── benchmarks/
│   ├── core/
│   ├── backend/
│   ├── runtime/
│   ├── tokenizer/
│   ├── model/
│   ├── end_to_end/
│   └── results/
│
├── examples/
│   ├── hello_tensor/
│   ├── load_model/
│   ├── tokenize/
│   ├── chat_completion/
│   ├── streaming/
│   └── custom_backend/
│
├── scripts/
│   ├── build.sh
│   ├── configure.sh
│   ├── clean.sh
│   ├── format.sh
│   ├── lint.sh
│   ├── clang_tidy.sh
│   ├── run_tests.sh
│   ├── run_benchmarks.sh
│   ├── profile_cpu.sh
│   ├── profile_cuda.sh
│   ├── generate_docs.py
│   ├── download_models.py
│   ├── download_test_data.py
│   └── package_release.py
│
├── standards/
│   ├── architecture.md
│   ├── coding.md
│   ├── naming.md
│   ├── formatting.md
│   ├── documentation.md
│   ├── testing.md
│   ├── benchmarking.md
│   ├── commits.md
│   ├── review.md
│   └── ai_usage.md
│
├── tasks/
│   ├── backlog/
│   ├── active/
│   ├── completed/
│   └── templates/
│
├── prompts/
│   ├── architecture/
│   ├── implementation/
│   ├── testing/
│   ├── documentation/
│   └── review/
│
├── templates/
│   ├── adr_template.md
│   ├── benchmark_template.cpp
│   ├── example_template.cpp
│   ├── subsystem_template.md
│   ├── task_template.md
│   ├── test_template.cpp
│   └── cmake_template.txt
│
├── progress/
│   ├── milestones.md
│   └── daily_log.md
│
└── third_party/
```

## Build & Run

```bash
cd build && cmake .. && make
./demo_phase7       # GPU backend focused
./demo_phase8       # IR model loading (safetensors/gguf)
./hello_tensor      # Main demo
```

Enable CUDA: `cmake -DENABLE_CUDA=ON ..` (requires CUDA toolkit, nvcc).
Metal is auto-detected on Apple via `find_library`.

## Verification

No test framework. No lint, typecheck, or CI. Verification = rebuild and run the relevant demo. Inline assertions in `main.cpp`, `src/demo_phase6.cpp`, `src/demo_phase7.cpp`, `src/demo_phase8.cpp` are the only tests.

## Architecture (quick reference)

Namespace: `tekom`. See `CLAUDE.md` for full architecture doc.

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
