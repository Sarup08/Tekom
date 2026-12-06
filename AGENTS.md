# AGENTS.md — Operating Instructions (tekom repo)

This file is the single source of truth for working in this repo. Read it first, then
follow the mandatory workflow for every task. It is self-contained — nothing it depends
on is gitignored — so a fresh checkout can use it to set up and work in the repo.

**tekom** is a C++17 inference engine for LLMs with CPU, CUDA, and Metal backends.
Namespace: `tekom`. Guiding principle: **every directory has one responsibility.**

---

## 1. Set up the repo

No test framework, no lint, no typecheck, no CI gate — verification is manual. CTest is
wired via `enable_testing()` + `add_test` in `CMakeLists.txt`.

```bash
# Configure + build (from the existing build/ dir)
cd build && cmake .. && make

# Enable CUDA (needs CUDA toolkit / nvcc); Metal is auto-detected on macOS
cmake -DENABLE_CUDA=ON ..

# Run demos (smoke verification)
./examples/hello_tensor      # main demo
./examples/load_model        # model loading
./examples/chat_completion   # chat completion
./bin/run_server             # HTTP server (health/models/chat)

# Run the CTest suite
ctest --output-on-failure
```

---

## 2. Mandatory workflow (before and during every task)

### 1. Orient (read-only)
1. Read `repo_map.md` — the directory → file → responsibility map. Start here.
2. Read `PRD.md` — product requirements and design intent.
3. Read the **relevant** `docs/subsystems/*/README.md` (+ `docs/decisions/` if
   architecture is touched). These list **gaps/caveats** — read them before modifying a
   subsystem; the gaps often explain current behavior and hidden risks.
4. Read the actual source files the task touches. Use `ctx_compose` first, then targeted
   `ctx_read`/`ctx_search`. Trace the full end-to-end flow of every file and line the
   change will touch.
If the task is ambiguous after orienting, **ask** rather than guess.

### 2. Plan
5. Create a concrete, ordered todo list (`todowrite`) derived from the task and the
   orientation. Do **not** start implementing until the todos exist and are ordered.
6. Write the ordered plan to `.plan.md` (repo root). It is the single source of truth
   for the current goal: the objective, each step with its status, and any open
   questions. Keep it current as work progresses.
7. After every compaction / context reset, **re-read `.plan.md` before resuming**. It
   restores where you left off and keeps you aligned with the current goal. If the goal
   changed, update `.plan.md` first, then continue.

### 3. Execute
6. Implement, reusing existing repo code / stdlib before writing new code. Follow
   one-responsibility-per-directory; match local style (naming, header/source split,
   existing patterns). Keep the build warning-clean.

### 4. Verify
7. **Self-review / reiterate:** re-read the change against the todos; confirm nothing
   else was affected and the intent matches what was shipped.
8. **Rebuild + test:** `cd build && cmake .. && make`, then run the relevant demo/test
   plus the full suite — `cd build && ctest --output-on-failure`. Confirm 100% pass.
9. **Memory watcher (MANDATORY for model runs):** before launching ANY program that
   loads a real model file through the engine (a demo, a custom `.tmp/*.cpp` runner,
   or a test that `llama_model::load()`s a multi-GB GGUF/safetensors), start a memory
   watcher that kills the run if memory gets unsafe — so a leak or swap storm can't
   take the machine down. The watcher is `scripts/memory_watcher.sh`:

   ```bash
   # launch the model run in the background, then watch it
   ./my_runner /path/to/model.gguf &
   RUNNER_PID=$!
   scripts/memory_watcher.sh "$RUNNER_PID"   # kills RUNNER_PID if available<10% or swap grows >3GiB
   wait "$RUNNER_PID"
   ```

   The watcher kills the process (TERM, then KILL) and exits non-zero if available
   system memory (free + purgeable + inactive pages) drops below **10%** of physical
   RAM, or if cumulative **swap activity grows more than 3 GB** since the run
   started. Always start it *before* the run; never launch a model load unwatched.
10. **Quality gate:** check for regressions, memory leaks, and fatal flaws. When memory
    is involved, run `scripts/sanitize_check.sh <asan|tsan|leaks> [filter]`: the ASan lane
    (ASan+UBSan) catches use-after-free/OOB/UB, the TSan lane catches data races, and the
    `leaks` lane runs `leaks --atExit` over the PLAIN-build test binaries — LeakSanitizer is
    silent on macOS and Valgrind does not support arm64 macOS, so those tools cannot be the
    gate here. `scripts/sanitize_check.sh canary` self-verifies that each detector actually
    reports on this machine (a blind gate is worse than none). Otherwise do a manual RAII /
    ownership review (unowned raw pointers, missing `free()`/destructors, use-after-free).
11. **Docs:** update `docs/` to match the change — the canonical subsystem READMEs first.
     Verify every documentation claim against the actual source before writing/updating.
     In the same commit, record every architectural decision in `docs/decisions/` —
     numbered sequentially (next free `NNNN-<slug>.md`) and dated — in the existing ADR
     format (Status / Date / Deciders / Context / Decision / Consequences / Alternatives),
     e.g. `0001-quant-decode-module.md`.

### 5. Report
12. Report back: what changed, how it was verified (exact test counts), and any gaps,
    caveats, and open follow-ups.

---

## 3. Code conventions

- **Language:** C++17, compiled with `-Wall -Wextra -Wpedantic`. Keep the build
  warning-clean.
- **Temporary files:** all temp files go in `.tmp/` (project root, gitignored) —
  never `/tmp` or `/private/tmp`.
- **Namespace:** everything lives in `tekom`.
- **One responsibility per directory/file.** Put new code where the subsystem map says it
  belongs; do not mix concerns.
- **Reuse before writing.** Look for an existing helper/util/type/pattern in the repo
  before implementing; prefer stdlib over custom. Never assume a library is available —
  check that it is already used.
- **Follow local style.** Match neighboring files: naming, header/source split
  (`include/tekom/<subsystem>/<name>.h` + `src/<subsystem>/<name>.cpp`), and existing
  patterns. New components: inspect comparable components first, then mirror them.
- **Security & safety:** do not expose or log secrets/keys; never commit secrets or keys;
  keep validation and error handling intact.
- **No unrequested deps.** Don't add dependencies for a few lines of logic.
- **Name tests by behavior, never by phase.** Test files, their `add_test(NAME ...)`
  entries, and identifiers must not mention "phase" (`test_kv_cache_paging`, not
  `test_phase6`).

### Solution quality

A good solution is:

- **Straightforward.** No unnecessary complexity, indirection, or cleverness — the boring, obvious approach wins.
- **Well documented.** Explain the *why*, not the *what*. Record assumptions and limitations where they are actually made, especially anything the code does not show on its own.
- **Modular.** Keep parts decoupled so one can be reused or changed without rippling into unrelated code — follow one-responsibility-per-directory.
- **Graceful.** Validate at trust boundaries, fail loudly with a useful message, and recover cleanly instead of leaving half-done state or crashing.

Spend a little time *before* coding on the best way to tackle the problem, what assumptions you are making, and how you might plan for the future — it pays off downstream.

**When in doubt, stop and ask.** If you hit a genuine fork in approach, an ambiguous requirement, or second-guess yourself, pause and ask the user rather than guessing or silently choosing a path.

---

## 4. Git discipline

- **Commit after every checkpoint / major implementation.** When a coherent,
  verified increment is complete (implementation done, build clean, tests
  passing), commit it — don't leave major finished work uncommitted.
- **Land finished work on the release branch; branch off for new work.** Merge a
  completed, verified increment into the release branch (`release-1`). Start any
  new major implementation or testing on a **new branch** cut from the release
  branch, and do that work there — don't pile unrelated new work onto the
  release branch or an already-landed feature branch.
- Keep changes scoped to the task; avoid tangential modifications.

---

## 5. Tooling note

This environment runs with `lean-ctx` shadow mode: native reads/greps/shell calls
auto-route to `ctx_*` tools. `ctx_compose` is the first step for understanding code; use
`ctx_read` (with `raw:true` to bypass cache) and `ctx_search` for targeted work. Native
edit tools handle file edits. Re-read with `raw:true` if a read returns stale content.

---

## 6. Team-only live notes

A gitignored `AGENTS_ref.md` may exist alongside this file with current-team live
conventions, local build shortcuts, and scratch notes that are **not** committed. Read it
if present for those extras — but everything you need to work in the repo is contained in
this file, so `AGENTS_ref.md` is optional.
