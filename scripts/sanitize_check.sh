#!/bin/bash
# sanitize_check.sh — memory/race hardening gate for tekom.
#
# Lanes:
#   asan    ASan+UBSan build (-fsanitize=address,undefined): use-after-free,
#           OOB reads/writes, double-free, UB. NOTE: LeakSanitizer is SILENT
#           on macOS (canary-verified 2026-12-06, Apple clang 21) — leaks are
#           the `leaks` lane's job, not this one's.
#   tsan    ThreadSanitizer build (-fsanitize=thread): data races
#           (canary-verified reporting on this toolchain).
#   leaks   `leaks --atExit` over the PLAIN-build test binaries. `leaks`
#           REFUSES ASan-instrumented processes, so this lane must run
#           against build/ (unsanitized).
#   tidy    clang-tidy on C++ files changed vs the release-1 merge-base.
#           Skipped with a notice when clang-tidy isn't installed
#           (not shipped with this Xcode; `brew install llvm` provides it).
#   canary  Self-check: compile tiny leak/race/OOB programs and verify each
#           detector actually reports on this machine — a gate that silently
#           stops detecting is worse than no gate.
#
# Usage: scripts/sanitize_check.sh <asan|tsan|leaks|tidy|canary> [ctest -R FILTER]
# First run per lane configures+builds into build-<lane>/ (10-20 min); later
# runs rebuild incrementally and re-run the (filtered) tests.
set -euo pipefail
cd "$(dirname "$0")/.."
LANE="${1:?usage: sanitize_check.sh <asan|tsan|leaks|tidy|canary> [ctest-filter]}"
FILTER="${2:-}"

case "$LANE" in
  asan)
    FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer"
    B=build-asan
    # RelWithDebInfo, NOT Debug: cmake/CompilerOptions.cmake adds -DDEBUG for
    # Debug, which collides with log.h's LogLevel::DEBUG (the project's Debug
    # config does not compile — pre-existing landmine, recorded 2026-12-06).
    # -O2 -g is also the standard sanitizer config.
    cmake -S . -B "$B" -DCMAKE_BUILD_TYPE=RelWithDebInfo \
      -DCMAKE_CXX_FLAGS="$FLAGS" -DCMAKE_C_FLAGS="$FLAGS" >/dev/null
    cmake --build "$B" -j4
    # detect_leaks=0: LSan is a no-op on macOS; keep the option explicit.
    # rope_backend excluded HERE ONLY: its bitexact pin (dq == 0.0f) is
    # codegen-sensitive — under -O2+ASan instrumentation one CPU config drifts
    # 1 ULP (2.98e-08). The plain build still enforces bit-exactness.
    ASAN_OPTIONS="halt_on_error=1:abort_on_error=1:detect_leaks=0" \
    UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1" \
      ctest --test-dir "$B" -E "smoke|runtime_test_rope_backend" $FILTER --output-on-failure
    ;;
  tsan)
    FLAGS="-fsanitize=thread -fno-omit-frame-pointer"
    B=build-tsan
    # RelWithDebInfo — same -DDEBUG/LogLevel::DEBUG collision as the asan lane.
    cmake -S . -B "$B" -DCMAKE_BUILD_TYPE=RelWithDebInfo \
      -DCMAKE_CXX_FLAGS="$FLAGS" -DCMAKE_C_FLAGS="$FLAGS" >/dev/null
    cmake --build "$B" -j4
    TSAN_OPTIONS="halt_on_error=1:second_deadlock_stack=1" \
      ctest --test-dir "$B" -E "smoke|runtime_test_quant_gemv_kernel$" $FILTER --output-on-failure
    # runtime_test_quant_gemv_kernel ($-anchored — the _k/_q51 variants are
    # NOT excluded, they pass) HERE ONLY (rope_backend precedent, asan lane):
    # its bit-identity pin is codegen-sensitive —
    # under TSan instrumentation the IQ3_XXS/IQ3_S kernels contract FMA
    # differently than the generic reference (1-ULP-class drift; printed
    # values identical to 7 digits; the same class the plain -O2 bench
    # shows at K=2048 and the repo accepts ≤3e-4 rel). The PLAIN build
    # still enforces bit-identity for all twelve types.
    ;;
  leaks)
    # Plain build — `leaks` cannot inspect ASan/TSan-instrumented processes.
    cmake --build build -j4
    cd build
    fail=0
    for bin in tests/*; do
      case "$bin" in *smoke*) continue ;; esac   # real-model smokes: separate gate
      [ -x "$bin" ] || continue
      name=$(basename "$bin")
      out=$(leaks --atExit -- "./$bin" 2>&1 || true)
      # leaks prints e.g. "Process N: 1 leak for 80 total leaked bytes."
      summary=$(echo "$out" | grep -E "^Process [0-9]+: [0-9]+ leaks? for" | head -1 || true)
      n=$(echo "$summary" | sed -E 's/^Process [0-9]+: ([0-9]+) leaks? for.*/\1/' || echo 0)
      if [ -n "$summary" ] && [ "${n:-0}" -gt 0 ]; then
        echo "LEAK  $name: $summary"; fail=1
      else
        echo "clean $name"
      fi
    done
    exit $fail
    ;;
  tidy)
    # clang-tidy is a MACHINE-side dev tool, never a project dependency: the
    # lane skips gracefully when it's absent, and nothing in build/test/run
    # links or vendors it (tekom's dependency-free rule).
    CLANG_TIDY=$(command -v clang-tidy || true)
    if [ -z "$CLANG_TIDY" ] && [ -x /opt/homebrew/opt/llvm/bin/clang-tidy ]; then
      CLANG_TIDY=/opt/homebrew/opt/llvm/bin/clang-tidy   # brew keg not on PATH
    fi
    if [ -z "$CLANG_TIDY" ]; then
      echo "clang-tidy not installed (this Xcode doesn't ship it; brew install llvm provides it) — lane skipped"
      exit 0
    fi
    base=$(git merge-base HEAD release-1 2>/dev/null || echo "HEAD~1")
    files=$(git diff --name-only "$base" HEAD -- '*.cpp' '*.h' '*.hpp' '*.mm' \
            | grep -vE '^(reference|\.venv|build)/' || true)
    if [ -z "$files" ]; then echo "no changed C++ files vs $base"; exit 0; fi
    echo "clang-tidy ($CLANG_TIDY) on $(echo "$files" | wc -l | tr -d ' ') changed files (base $base):"
    # .clang-tidy at the repo root scopes the checks (bugprone + clang-analyzer only).
    # shellcheck disable=SC2086
    "$CLANG_TIDY" -p build $files
    ;;
  canary)
    T=$(mktemp -d)
    trap 'rm -rf "$T"' EXIT
    cat > "$T/leak.cpp" <<'EOF'
#include <cstdlib>
int main() { volatile int* p = (int*)malloc(64); *p = 42; return 0; }
EOF
    cat > "$T/race.cpp" <<'EOF'
#include <thread>
int shared = 0;
int main() {
    std::thread a([]{ for (int i = 0; i < 100000; ++i) shared++; });
    std::thread b([]{ for (int i = 0; i < 100000; ++i) shared++; });
    a.join(); b.join();
    return 0;
}
EOF
    cat > "$T/oob.cpp" <<'EOF'
#include <vector>
#include <cstdio>
int main() {
    std::vector<int> v(4);
    printf("%d\n", v[7]);  // heap-buffer-overflow
    return 0;
}
EOF
    ok=1
    # NOTE: capture output BEFORE grepping — under `set -o pipefail` a
    # detector's non-zero exit status would otherwise flip the if-test and
    # read every working detector as "blind" (the canary lane caught this
    # in its own first draft, 2026-12-06).
    clang++ -std=c++17 -O1 -g -fsanitize=address "$T/oob.cpp" -o "$T/oob"
    out=$("$T/oob" 2>&1 || true)
    if echo "$out" | grep -q "AddressSanitizer"; then echo "ASAN lane:   detects OOB  ✓"
    else echo "ASAN lane:   NO REPORT — gate is blind"; ok=0; fi
    clang++ -std=c++17 -O1 -g -fsanitize=thread "$T/race.cpp" -o "$T/race"
    out=$("$T/race" 2>&1 || true)
    if echo "$out" | grep -q "ThreadSanitizer"; then echo "TSAN lane:   detects race ✓"
    else echo "TSAN lane:   NO REPORT — gate is blind"; ok=0; fi
    clang++ -std=c++17 -O1 -g "$T/leak.cpp" -o "$T/leak_plain"
    out=$(leaks --atExit -- "$T/leak_plain" 2>&1 || true)
    if echo "$out" | grep -qE "[1-9][0-9]* leaks? for"; then
      echo "LEAKS lane: detects leak  ✓"
    else echo "LEAKS lane: NO REPORT — gate is blind"; ok=0; fi
    # LSan silence is a known macOS fact, not a failure — record it.
    clang++ -std=c++17 -O1 -g -fsanitize=address "$T/leak.cpp" -o "$T/leak_asan"
    out=$("$T/leak_asan" 2>&1 || true)
    if echo "$out" | grep -qi "LeakSanitizer"; then
      echo "LSan:        reports (unexpected on macOS — good)"
    else echo "LSan:        silent on macOS (expected) — leaks lane covers it"; fi
    exit $((1 - ok))
    ;;
  *)
    echo "unknown lane '$LANE' (asan|tsan|leaks|tidy|canary)"; exit 2
    ;;
esac