# Tekom  Repository Map

## Purpose

This repository is organized around a single principle:

> **Every directory has one responsibility.**

Every feature follows the same lifecycle:

```
Idea
    ↓
Task
    ↓
Architecture
    ↓
Public Interface
    ↓
Implementation
    ↓
Tests
    ↓
Benchmarks
    ↓
Examples
    ↓
Documentation
```

If a file does not match the responsibility of a directory, it probably belongs somewhere else.

---

# Repository Layout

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
│   │   ├── overview.md
│   │   ├── design_philosophy.md
│   │   ├── execution_model.md
│   │   ├── inference_pipeline.md
│   │   ├── model_loading_pipeline.md
│   │   ├── dependency_graph.md
│   │   ├── ownership.md
│   │   ├── threading.md
│   │   ├── memory_model.md
│   │   └── diagrams/
│   │
│   ├── subsystems/
│   │   ├── core.md
│   │   ├── backend.md
│   │   ├── runtime.md
│   │   ├── tokenizer.md
│   │   ├── parser.md
│   │   ├── model.md
│   │   ├── server.md
│   │   └── utilities.md
│   │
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

---

# Directory Responsibilities

## docs/

**Purpose**

Explains **why** the engine is designed the way it is.

**Contains**

* Architecture
* Design decisions
* Contracts
* API documentation
* Development guides

**Does NOT contain**

* Source code
* Tests
* Benchmarks

**Related**

```
include/
src/
standards/
```

---

## include/

**Purpose**

Defines the engine's public interfaces.

**Contains**

* Public headers
* Abstract interfaces
* Public data structures

**Does NOT contain**

* Implementations
* Private helpers
* Build logic

**Mirrors**

```
src/
```

---

## src/

**Purpose**

Implements the engine.

**Contains**

* Production source code only

**Does NOT contain**

* Documentation
* Tests
* Benchmarks
* Scripts

Each subsystem should build as its own library.

Example:

```
tekom_core
tekom_backend
tekom_runtime
tekom_model
tekom_tokenizer
tekom_server
tekom_util
```

---

## tests/

**Purpose**

Verify correctness.

Every subsystem should have matching tests.

```
src/runtime/
↓

tests/runtime/
```

Tests answer:

> Is it correct?

They should never measure performance.

---

## benchmarks/

**Purpose**

Measure performance.

Benchmarks answer:

> Is it fast?

Benchmarks are **not** tests.

A benchmark should measure things such as:

* tensor operations
* scheduler throughput
* tokenizer speed
* model loading
* inference latency
* tokens/sec
* GPU utilization

Every performance-critical subsystem should have a benchmark.

---

## examples/

**Purpose**

Executable documentation.

Each example should demonstrate exactly one concept.

Examples should be simple enough to copy into another project.

Examples are written for users, not engine developers.

---

## scripts/

**Purpose**

Repository automation.

Contains:

* build scripts
* formatting
* linting
* profiling
* release packaging
* documentation generation

Should never contain production engine code.

---

## standards/

**Purpose**

Defines repository-wide conventions.

These are project rules, not suggestions.

Examples:

* coding style
* architecture rules
* naming
* documentation
* testing
* benchmarking
* commit conventions

---

## tasks/

**Purpose**

Track development work.

Structure:

```
backlog/
active/
completed/
templates/
```

Every significant feature should begin as a task.

---

## prompts/

**Purpose**

Reusable prompts for AI development.

Examples:

* implement subsystem
* review code
* generate tests
* write documentation
* refactor code

These are development prompts, **not inference prompts**.

---

## templates/

**Purpose**

Reusable starting points.

Examples:

* subsystem documentation
* ADRs
* tasks
* benchmarks
* tests
* examples

This keeps every new addition consistent.

---

## progress/

Development history.

Contains:

* milestones
* progress logs

Useful for tracking long-term evolution.

---

## third_party/

External dependencies.

Rules:

* Never modify directly.
* Prefer upstream updates.
* Keep local patches isolated and documented.

---

# Repository Relationships

Every major subsystem should exist across the repository like this:

```
Tensor

docs/subsystems/core.md
        ↓
include/tekom/core/tensor.h
        ↓
src/core/tensor.cpp
        ↓
tests/core/tensor_tests.cpp
        ↓
benchmarks/core/tensor_benchmark.cpp
        ↓
examples/hello_tensor/
```

The same pattern applies to every subsystem.

---

# Development Workflow

Every feature should follow the same path:

```
Task
    ↓
Architecture
    ↓
Public API
    ↓
Implementation
    ↓
Tests
    ↓
Benchmarks
    ↓
Examples
    ↓
Documentation
    ↓
Complete
```

No feature is considered complete until all relevant stages are complete.

---

# Reading Order

New contributors (human or AI) should read the repository in this order:

1. README.md
2. repo_map.md
3. AI_GUIDE.md
4. standards/
5. docs/architecture/
6. docs/subsystems/
7. tasks/active/<task>.md

Only then should implementation begin.

---

# Golden Rules

* Every directory has one responsibility.
* Every subsystem has a matching implementation, interface, documentation, and tests.
* Benchmarks measure performance, never correctness.
* Examples teach users, not developers.
* Documentation explains *why*.
* Source code implements *how*.
* Standards define the rules.
* Tasks define the work.
* AI_GUIDE defines how contributors and AI agents collaborate.

---

# Repository Dependency Graph

The repository is layered. Directories may only depend on layers below them unless explicitly stated.

```text
                         ┌────────────────────┐
                         │      README        │
                         └─────────┬──────────┘
                                   │
                                   ▼
                         ┌────────────────────┐
                         │     repo_map.md    │
                         └─────────┬──────────┘
                                   │
                                   ▼
                         ┌────────────────────┐
                         │     AI_GUIDE.md    │
                         └─────────┬──────────┘
                                   │
                                   ▼
                         ┌────────────────────┐
                         │    standards/      │
                         └─────────┬──────────┘
                                   │
                                   ▼
                         ┌────────────────────┐
                         │       docs/        │
                         └─────────┬──────────┘
                                   │
                         defines architecture
                                   │
                                   ▼
                         ┌────────────────────┐
                         │     include/       │
                         └─────────┬──────────┘
                                   │
                          public interfaces
                                   │
                                   ▼
                         ┌────────────────────┐
                         │       src/         │
                         └─────────┬──────────┘
                                   │
            ┌──────────────┬───────┼───────────────┐
            ▼              ▼       ▼               ▼
      tests/        benchmarks/  examples/     scripts/
```

---

# Allowed Dependencies

## Documentation Layer

```text
README
    ↓
repo_map
    ↓
AI_GUIDE
    ↓
standards
    ↓
docs
```

These define the project.

Nothing below them should modify them automatically.

---

## Public API Layer

```text
include/
```

May depend on:

* C++ Standard Library
* External public libraries

Must NOT depend on:

* src/
* tests/
* benchmarks/
* examples/

---

## Implementation Layer

```text
src/
```

May depend on:

```text
include/
```

Must NOT depend on:

```text
tests/
benchmarks/
examples/
docs/
```

---

## Validation Layer

```text
tests/
```

May depend on:

```text
include/
src/
test_data/
```

Must NOT be used by production code.

---

## Performance Layer

```text
benchmarks/
```

May depend on:

```text
include/
src/
```

Benchmarks should never verify correctness.

Their only responsibility is performance measurement.

---

## User Layer

```text
examples/
```

May depend on:

```text
include/
```

Should avoid internal headers whenever possible.

Examples demonstrate the public API.

---

## Automation Layer

```text
scripts/
```

May invoke:

```text
cmake
tests
benchmarks
documentation generators
packaging
```

Should never contain engine logic.

---

# Subsystem Mapping

Every subsystem should follow the same structure.

```text
Subsystem
│
├── docs/
│   └── subsystems/<subsystem>.md
│
├── include/
│   └── tekom/<subsystem>/
│
├── src/
│   └── <subsystem>/
│
├── tests/
│   └── <subsystem>/
│
├── benchmarks/
│   └── <subsystem>/
│
└── examples/
    └── <subsystem>/
```

Example:

```text
Runtime
│
├── docs/subsystems/runtime.md
├── include/tekom/runtime/
├── src/runtime/
├── tests/runtime/
├── benchmarks/runtime/
└── examples/runtime/
```

Every major subsystem should mirror this structure.

---

# Development Checklist

Every feature should complete the following checklist before it is considered finished.

```text
Planning
────────
☐ Task created
☐ Architecture documented
☐ Design reviewed

Implementation
──────────────
☐ Public interface added
☐ Source implementation completed
☐ CMake updated

Verification
────────────
☐ Unit tests written
☐ Integration tests added
☐ Performance benchmark added

Documentation
─────────────
☐ Subsystem documentation updated
☐ API documentation updated
☐ Example added
☐ ADR added (if architecture changed)

Completion
──────────
☐ Task moved to completed
☐ Progress log updated
☐ CHANGELOG updated (if applicable)
```

---

# Repository Rules

## One Responsibility

Every directory exists for exactly one reason.

If a file fits multiple directories, it is probably in the wrong place.

---

## Public Before Private

Every new public feature begins in:

```text
include/
```

before implementation begins.

---

## Documentation First

Architecture should be documented before large implementation work starts.

Implementation should never become the documentation.

---

## Test Everything

Every production subsystem should have:

```text
src/<subsystem>/

↓

tests/<subsystem>/
```

---

## Benchmark Performance-Critical Code

Whenever performance matters, add:

```text
benchmarks/<subsystem>/
```

Performance regressions should be detectable.

---

## Examples Are Documentation

Examples should:

* compile
* stay minimal
* demonstrate one concept
* avoid internal APIs

---

## Standards Are Law

Anything placed in:

```text
standards/
```

is considered a repository-wide convention.

If a rule changes, update the standard—not just the implementation.

---

## Tasks Drive Development

Large work should never begin without:

```text
tasks/active/<task>.md
```

The task becomes the source of truth for implementation.

---

## AI Workflow

Every AI agent should follow this order:

```text
README
    ↓
repo_map
    ↓
AI_GUIDE
    ↓
standards
    ↓
docs/architecture
    ↓
docs/subsystems
    ↓
tasks/active
    ↓
include
    ↓
src
    ↓
tests
    ↓
benchmarks
    ↓
examples
```

No implementation should begin before understanding the repository structure and architectural rules.

---

# Philosophy

The repository is intentionally symmetrical.

Every subsystem grows through the same lifecycle:

```text
Idea
    ↓
Task
    ↓
Architecture
    ↓
Public Interface
    ↓
Implementation
    ↓
Tests
    ↓
Benchmarks
    ↓
Examples
    ↓
Documentation
    ↓
Release
```

Following this structure keeps tekom scalable, discoverable, and consistent for both human contributors and AI-assisted development.

# Ownership Matrix

| Directory | Primary Owner | Responsibility |
|---|---|---|
| docs/ | Architecture | Design and architecture |
| include/ | API | Public interfaces |
| src/ | Engine | Production implementation |
| tests/ | Quality | Correctness verification |
| benchmarks/ | Performance | Performance validation |
| examples/ | Developer Experience | Usage demonstrations |
| scripts/ | DevOps | Automation |
| cmake/ | Build | Build system |
| standards/ | Architecture | Conventions |
| tasks/ | Planning | Development tracking |
| prompts/ | AI Workflow | AI prompts |
| templates/ | Repository | Reusable templates |
| progress/ | PM | History |
| third_party/ | Dependencies | External libraries |

# Engine Module Dependency Graph

```text
Applications
    ↓
Server
    ↓
Runtime
 ┌──┴──────┐
Tokenizer Model
      ↓
      IR
      ↓
   Backend
  CPU CUDA Metal
      ↓
     Core
      ↓
     Util
```

Higher layers may depend on lower layers. Lower layers must never depend on higher layers.

# Library Boundaries

- tekom_util → no internal deps.
- tekom_core → util
- tekom_backend → core, util
- tekom_ir → core, backend
- tekom_model → ir, backend, core
- tekom_tokenizer → core
- tekom_runtime → core, backend, model, tokenizer
- tekom_server → runtime

Every library builds independently. Circular dependencies are prohibited.

# Adding a New Subsystem

1. Create task
2. Add subsystem documentation
3. Add public interface
4. Add implementation
5. Register CMake target
6. Add tests
7. Add benchmarks
8. Add examples
9. Update documentation
10. Complete task

# Repository Invariants

1. Every public header has exactly one implementation.
2. Every subsystem has documentation.
3. Every subsystem has tests.
4. Performance-critical code has benchmarks.
5. Every library builds independently.
6. Production code never depends on tests.
7. Examples only use public APIs.
8. Benchmarks never verify correctness.
9. Architecture changes require an ADR.
10. Public API changes require documentation updates.
11. Repository structure remains symmetrical.
12. No subsystem bypasses public interfaces.

# Repository Growth Policy

Create a new top-level directory only if it has a unique responsibility, cannot fit an existing directory, will contain multiple related files, and is expected to exist for the lifetime of the project.

# What Not To Do

- Never include src/ directly.
- Never expose private headers.
- Never include tests in production.
- Never benchmark Debug builds.
- Never modify third_party directly.
- Never introduce circular dependencies.
- Never bypass public interfaces.

# Release Workflow

Task → Implementation → Tests → Benchmarks → Documentation → Examples → Version → CHANGELOG → Tag → Release
