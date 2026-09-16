# Test Framework Unification Plan

## Goal

Replace the ad-hoc, inconsistent test setup (37 files, mixed `assert()`/hand-rolled
`check()` styles, 153 lines of repetitive CMake, release-stripped assertions) with a
single, zero-dependency test harness that:

- Provides release-safe assertions (`CHECK`/`REQUIRE`/`EXPECT_*`) with good failure output.
- Removes all per-file `main()`/counter boilerplate and all repetitive CMake wiring.
- Builds **one test executable per subsystem** (isolation for crash/leak detection).
- Gives a clear, repeatable baseline for writing detailed tests (see
  `standards/test_format.md` + `templates/test_template.cpp`).

**Hard constraints:** no external dependencies; small CMake (glob+loop, not per-test
boilerplate); tests must be detailed and push toward exhaustive scenario coverage.

---

## 1. Current state (audit summary)

- **37 test files** across 7 dirs: core 14, runtime 9, parser 6, tokenizer 4, model 2,
  server 1, integration 1. `backend` and `util` have no dedicated tests.
- **CMake** (lines ~238–391 of `CMakeLists.txt`): ~153 lines of near-identical 4-line
  blocks — 28 `add_executable` + 26 `add_test`. Two tests lack `add_test`:
  `test_gguf_debug` (missing) and `test_real_model` (intentionally skipped; needs a GGUF arg).
- **All 37 files define their own `main()`**; no shared runner.
- **Assertion styles split:** 27 use bare `assert()` (stripped in release/`NDEBUG` —
  silent no-ops in release builds!), 9 use a hand-rolled `check()` counter helper, 1 other.
  No shared assertion/reporter header.
- **Only shared test artifact:** `include/tekom/test/synthetic_model.h` (fixture).
- **Coverage is uneven:** deep in `transformer_executor`/`quantization`/`memory_planner`;
  sparse in `gpu_validation`/`metal_transformer`/`rope_asan`; the tokenizer/parser groups
  are assert()-based and thin.
- **ASan gap:** `test_rope_asan` documents sanitizer flags in a comment, but CMake never
  passes `-fsanitize=address`, so it is not actually sanitized.
- **Duplicate filenames** across dirs (`test_tokenizer`, `test_gguf_parser`,
  `test_normalizer_pretokenizer`, `test_gguf_stderr`) — possible abandoned coverage.

---

## 2. Design decisions

- **Option A: zero-dep harness + one binary per subsystem.**
- **Registration-based tests:** `TEST(name)` self-registers into a global registry;
  `TEST_MAIN()` runs everything. No per-file `main()`, no counters.
- **Per-subsystem executables** (not one mega-binary): a segfault or leak in one subsystem
  does not hide another, and each process gets a clean ASan/Valgrind pass.
- **CMake glob+loop:** build `tests_<subdir>` per subdir, one `add_test` each. ~10 lines
  replacing ~153.

---

## 3. Component 1 — `include/tekom/test/test_common.h`

The single shared header. Zero dependencies (only `<string>`, `<vector>`, `<iostream>`,
`<sstream>`). API contract (must match `standards/test_format.md`):

### 3.1 `TEST(name)` — register a named test
```cpp
#define TEST(name)                                                     \
    static void name##_impl();                                          \
    static void name##_reg() { tekom::test::TestRegistry::instance().add(#name, &name##_impl); } \
    static struct name##_registrar { name##_registrar() { name##_reg(); } } name##_registrar_obj; \
    static void name##_impl()
```
Each test becomes a real function, so `REQUIRE` can `return` from it.

### 3.2 `TestRegistry` — collect + run tests
```cpp
namespace tekom { namespace test {
struct TestRegistry {
    struct Entry { std::string name; void (*fn)(); };
    std::vector<Entry>& tests() { static std::vector<Entry> v; return v; }
    void add(const std::string& n, void (*f)()) { tests().push_back({n, f}); }
    static TestRegistry& instance() { static TestRegistry r; return r; }
};
}}
```

### 3.3 `REQUIRE` / `CHECK` — assertions with file:line + expression
```cpp
#define TEST_FAIL(file, line, expr)                                     \
    do {                                                                \
        std::cout << "  FAIL: " << (file) << ":" << (line)             \
                  << "  " << (expr) << std::endl;                      \
        ::tekom::test::detail::g_failed++;                             \
    } while (0)

#define CHECK(expr)                                                    \
    do {                                                                \
        if (!(expr)) TEST_FAIL(__FILE__, __LINE__, #expr);             \
    } while (0)

#define REQUIRE(expr)                                                  \
    do {                                                                \
        if (!(expr)) { TEST_FAIL(__FILE__, __LINE__, #expr); return; } \
    } while (0)
```
`g_failed` is a per-process counter (reset per test by `TEST_MAIN`) used only for the
exit code and summary.

### 3.4 `EXPECT_*` — value compares with expected/got
`EXPECT_EQ(a,b)` expands to a `CHECK` that stringifies both operands and appends
`==  (got) << a << "  expected << b`. Provide a `fmt()` helper:
```cpp
namespace detail {
template <typename T> std::string fmt(const T& v) {
    std::ostringstream os; os << v; return os.str();   // streamable types
}
inline std::string fmt(...) { return "?"; }            // fallback for non-streamable
}
```
Implement `EXPECT_EQ`, `EXPECT_NE`, `EXPECT_LT`, `EXPECT_GT`, `EXPECT_LE`,
`EXPECT_GE`, `EXPECT_TRUE`, `EXPECT_FALSE`, `EXPECT_NEAR`. Add `EXPECT_THROW(stmt, Err)`
only if an error-path test needs it (YAGNI).

### 3.5 `TEST_MAIN()` — run + report + exit
```cpp
#define TEST_MAIN()                                                       \
    int main() {                                                          \
        ::tekom::test::detail::g_failed = 0;                             \
        auto& tests = tekom::test::TestRegistry::instance().tests();     \
        int passed = 0;                                                   \
        std::cout << "=== " << tests.size() << " tests ===" << std::endl; \
        for (auto& e : tests) {                                          \
            int before = ::tekom::test::detail::g_failed;               \
            std::cout << "• " << e.name << std::endl;                   \
            e.fn();                                                      \
            if (::tekom::test::detail::g_failed == before) { passed++;   \
                std::cout << "  PASS: " << e.name << std::endl; }        \
        }                                                               \
        std::cout << passed << "/" << tests.size() << " passed"         \
                  << std::endl;                                         \
        return ::tekom::test::detail::g_failed ? 1 : 0;                  \
    }
```
`TEST_MAIN()` appears once per file (the macro generates `main()`).

---

## 4. Component 2 — CMake rework (`CMakeLists.txt` test section)

Delete lines ~238–391 and replace with a glob+loop that builds one executable per
subsystem directory and registers one test each. Link `tekom` for all; link
`tekom_server` only for the `server` subdir.

```cmake
enable_testing()
set(TEST_OUTPUT_DIR ${CMAKE_BINARY_DIR}/tests)

foreach(subdir backend core integration model parser runtime server tokenizer)
    file(GLOB _tests tests/${subdir}/test_*.cpp)
    if(_tests)
        add_executable(tests_${subdir} ${_tests})
        if(subdir STREQUAL "server")
            target_link_libraries(tests_${subdir} PRIVATE tekom tekom_server)
        else()
            target_link_libraries(tests_${subdir} PRIVATE tekom)
        endif()
        set_target_properties(tests_${subdir} PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY ${TEST_OUTPUT_DIR})
        add_test(NAME ${subdir} COMMAND tests_${subdir})
    endif()
endforeach()
```

Notes / gotchas:
- **`test_real_model`** (needs a GGUF arg, intentionally skipped): keep it as a target but
  **do not** `add_test` it automatically. Instead register it manually:
  `add_test(NAME integration_real_model COMMAND tests_integration --gtest-like "real_model")`
  with a note, OR leave it out of CTest entirely and document a manual run command.
  Recommend: leave out of CTest, document the manual invocation in the test file header.
- **`test_gguf_debug`**: fold it into the parser glob (it will build as part of
  `tests_parser`). No separate `add_test` needed.
- **Glob caveat:** `file(GLOB)` can miss new files after configure. Add
  `CONFIGURE_DEPENDS` to the `file(GLOB …)` call so CMake re-globs on source changes.
- The `foreach` iterates the known subsystem dirs. If a new subsystem dir is added, add it
  to the list. (Alternatively glob `tests/*/`, but the explicit list documents coverage.)

---

## 5. Component 3 — ASan fix (`test_rope_asan`)

`test_rope_asan.cpp` documents sanitizer flags in a comment but is built without them.
Wire them into CMake so the leak/crash gate actually runs:
```cmake
set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -fsanitize=address -fno-omit-frame-pointer")
target_compile_options(tests_runtime PRIVATE -fsanitize=address -fno-omit-frame-pointer)
```
Apply the sanitizer flags to the `tests_runtime` target specifically (not globally, to
avoid slowing every build). This also covers the other runtime tests under the same target.
Verify with `ctest -R runtime --output-on-failure`.

---

## 6. Migration strategy (per subsystem, verify after each)

Port existing files to the shared header **one subsystem at a time**, rebuilding and
running `ctest -R <subdir>` after each so nothing regresses. Prefer the
`templates/test_template.cpp` shape.

Order (gaps first, lowest risk last):
1. **tokenizer** — convert `assert()`→`REQUIRE`/`CHECK`; drop counters/`main()`, add
   `TEST_MAIN()`. Biggest coverage gap.
2. **parser** — same as tokenizer (gguf/json parsers).
3. **core** — thin assert-based files (`test_simple`, `test_bool`, `test_str`, `test_trunc`,
   `test_utf8`, etc.).
4. **model** — `test_sampling`, `test_inference_e2e`.
5. **server** — `test_server_tokenizer` (links `tekom_server`).
6. **integration** — `test_real_model` (keep skipped in CTest; manual run).
7. **runtime** — the largest group; migrate and confirm ASan target builds clean.
8. **(future)** **backend**, **util** — currently untested; add tests via the scenario
   matrix (§7) as a follow-up.

Per-file conversion checklist:
- Replace `#include <cassert>` and hand-rolled `check()`/counters with
  `#include "tekom/test/test_common.h"`.
- Turn each test body into a `TEST(<name>)` block (name = scenario).
- Convert `assert(x)` → `REQUIRE(x)` for preconditions, `CHECK(x)` for independent asserts.
- Remove the file's own `int main() {...}`; add a single `TEST_MAIN()` at the end.
- Add/update the mandatory header coverage block.

---

## 7. Coverage strategy (scenario matrix)

No framework covers scenarios by itself — coverage comes from a scenario matrix per
subsystem. For each subsystem, enumerate and add a `CHECK`/`REQUIRE` per row:

| Scenario type | Example |
|---|---|
| Valid / happy path | correct input produces correct output |
| Invalid / corrupt | malformed JSON GGUF, bad vocab, out-of-range IDs |
| Edge / boundary | empty strings, single token, max vocab id, 0 length |
| Error path | throw on error, return error sentinel |
| Round-trip | encode→decode, tokenize→detokenize |
| Concurrency/multithread | async executor, batched inference |

Use the header coverage block in each file as the living checklist: every row that has a
test is marked done. Target **exhaustive scenario coverage per subsystem** (report with
`ctest`; back a 99% claim later with a coverage tool if required).

---

## 8. Implementation sequence (ordered)

1. Create `include/tekom/test/test_common.h` per §3. Build a tiny self-check (one
   `TEST_MAIN` with a few `CHECK`s) to confirm the harness works before mass use.
2. Rework `CMakeLists.txt` per §4 (glob+loop). Add ASan flags to `tests_runtime` (§5).
3. Verify the harness on **one** existing file (e.g. `tokenizer/test_tokenizer.cpp`):
   port it, build, run `./tests_tokenizer`, confirm pass + summary + failure output.
4. Migrate remaining subsystems in the order §6, rebuilding + `ctest -R <subdir>` after
   each. Fix breakages immediately.
5. Run the full `ctest --output-on-failure` and confirm 100% pass.
6. Confirm the ASan target runs clean (`ctest -R runtime`).

---

## 9. Verification (satisfies "done")

- `cd build && cmake .. && make` builds clean, warning-clean.
- `ctest --output-on-failure` → **100% tests passed**.
- Every test binary prints a `N/N passed` summary and exits non-zero on failure (verified
  by intentionally breaking one `CHECK`).
- `tests_runtime` built with `-fsanitize=address`; `ctest -R runtime` runs clean.
- No file uses bare `assert()` or its own `main()`; all include `test_common.h`.
- CMake test section is the glob+loop (§4), not per-test boilerplate.

## 10. Risks / gotchas

- **Static-init ordering** across translation units for the registry — handled by the
  registrar object pattern (§3.1). Keep the registry header-only; no `.cpp`.
- **`file(GLOB)` staleness** — add `CONFIGURE_DEPENDS` (§4).
- **`REQUIRE` inside non-function context** — `TEST` always generates a function, so
  `return` is valid. Don't use `REQUIRE` in a plain lambda.
- **`fmt()` for non-streamable types** — falls back to `"?"` (§3.4); add overloads if a
  type needs a meaningful message.
- **`test_real_model` skip** — don't silently run it in CI; keep the manual-invocation
  note in its header.
