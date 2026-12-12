#ifndef TEKOM_TEST_COMMON_H
#define TEKOM_TEST_COMMON_H

// Single shared test harness: zero dependencies (only <string>, <vector>,
// <iostream>, <sstream>, <type_traits>, <cstdio>, plus Apple-only
// <sys/sysctl.h>/<unistd.h> for the smoke memory gate). Registration-based
// tests via TEST(name); TEST_MAIN() runs everything and reports N/N passed
// + exits non-zero on failure.
// See standards/test_format.md for the required file/coverage format.

#include <string>
#include <vector>
#include <iostream>
#include <sstream>
#include <type_traits>
#include <cstdio>
#ifdef __APPLE__
#include <sys/sysctl.h>
#include <unistd.h>
#endif

namespace tekom { namespace test {

// Collects self-registered tests and runs them. Header-only; no .cpp, no external
// registry, so per-subsystem executables each get their own clean ASan/leak pass.
struct TestRegistry {
    struct Entry { std::string name; void (*fn)(); };
    std::vector<Entry>& tests() { static std::vector<Entry> v; return v; }
    void add(const std::string& n, void (*f)()) { tests().push_back({n, f}); }
    static TestRegistry& instance() { static TestRegistry r; return r; }
};

namespace detail {
// Per-process failure counter (reset per test by TEST_MAIN); only drives the exit
// code and the per-test PASS/FAIL summary.
inline int& g_failed() { static int g = 0; return g; }

template <typename T, typename = void>
struct is_streamable : std::false_type {};
template <typename T>
struct is_streamable<T, std::void_t<decltype(std::declval<std::ostringstream&>()
                                             << std::declval<T>())>> : std::true_type {};

// Streamable types print their value; non-streamable fall back to "?".
template <typename T>
std::string fmt(const T& v, std::enable_if_t<is_streamable<T>::value, int> = 0) {
    std::ostringstream os; os << v; return os.str();
}
template <typename T>
std::string fmt(const T&, std::enable_if_t<!is_streamable<T>::value, int> = 0) {
    return "?";
}
}  // namespace detail

}}  // namespace tekom::test

namespace tekom {

// AGENTS.md step 9: never load a multi-GB model when the machine is close to
// OOM. Mirrors scripts/memory_watcher.sh's kill condition (available < 10% of
// physical RAM); shared by the 7 GB-scale model smokes. The small-model smokes
// (bert, deepseek-mla) size their own thresholds locally on purpose.
// ponytail: ceiling — a single snapshot, not a live watcher; the model load
// is the risk window and it starts right after this check. Upgrade: spawn
// scripts/memory_watcher.sh from the test if load-time OOM/swap kills appear.
inline bool enough_memory_to_load_model() {
#ifdef __APPLE__
    long long physical = 0;
    size_t len = sizeof(physical);
    if (sysctlbyname("hw.memsize", &physical, &len, nullptr, 0) != 0) {
        return true; // can't measure — don't block the test on it
    }
    double free_p = 0, inactive_p = 0, purge_p = 0;
    FILE* fp = popen("vm_stat", "r");
    if (!fp) return true;
    char line[256];
    while (fgets(line, sizeof(line), fp)) {
        double v;
        if (sscanf(line, "Pages free: %lf", &v) == 1) {
            free_p = v;
        } else if (sscanf(line, "Pages inactive: %lf", &v) == 1) {
            inactive_p = v;
        } else if (sscanf(line, "Purgeable pages: %lf", &v) == 1) {
            purge_p = v;
        }
    }
    pclose(fp);
    double available = (free_p + inactive_p + purge_p) * static_cast<double>(getpagesize());
    return available > 0.10 * static_cast<double>(physical);
#else
    return true;
#endif
}

}  // namespace tekom

// Register a named test. Each TEST becomes a real function so REQUIRE can return
// from it; the anonymous registrar object self-registers at static-init time.
#define TEST(name)                                                         \
    static void name##_impl();                                             \
    static void name##_reg() {                                             \
        ::tekom::test::TestRegistry::instance().add(#name, &name##_impl); \
    }                                                                      \
    static struct name##_registrar {                                       \
        name##_registrar() { name##_reg(); }                              \
    } name##_registrar_obj;                                                \
    static void name##_impl()

// Report a failure at file:line with the expression.
#define TEST_FAIL(file, line, expr)                                        \
    do {                                                                   \
        std::cout << "  FAIL: " << (file) << ":" << (line)                 \
                  << "  " << (expr) << std::endl;                         \
        ::tekom::test::detail::g_failed()++;                             \
    } while (0)

// Non-fatal: records the failure and continues the test.
#define CHECK(expr)                                                        \
    do {                                                                   \
        if (!(expr)) TEST_FAIL(__FILE__, __LINE__, #expr);                \
    } while (0)

// Fatal for the current test: records the failure and returns from it.
#define REQUIRE(expr)                                                      \
    do {                                                                   \
        if (!(expr)) { TEST_FAIL(__FILE__, __LINE__, #expr); return; }    \
    } while (0)

// Value compare with expected/got stringification.
#define EXPECT_EQ(a, b)                                                    \
    do {                                                                   \
        auto&& _va = (a);                                                  \
        auto&& _vb = (b);                                                  \
        if (!(_va == _vb)) {                                               \
            std::cout << "  FAIL: " << __FILE__ << ":" << __LINE__         \
                      << "  " << #a << " == " << #b                        \
                      << "  (got) " << ::tekom::test::detail::fmt(_va)     \
                      << "  expected " << ::tekom::test::detail::fmt(_vb)  \
                      << std::endl;                                        \
            ::tekom::test::detail::g_failed()++;                          \
        }                                                                  \
    } while (0)

#define EXPECT_NE(a, b)                                                    \
    do {                                                                   \
        auto&& _va = (a);                                                  \
        auto&& _vb = (b);                                                  \
        if (!(_va != _vb)) {                                               \
            std::cout << "  FAIL: " << __FILE__ << ":" << __LINE__         \
                      << "  " << #a << " != " << #b                        \
                      << "  (got) " << ::tekom::test::detail::fmt(_va)     \
                      << "  expected " << ::tekom::test::detail::fmt(_vb)  \
                      << std::endl;                                        \
            ::tekom::test::detail::g_failed()++;                          \
        }                                                                  \
    } while (0)

#define EXPECT_LT(a, b)                                                    \
    do {                                                                   \
        auto&& _va = (a);                                                  \
        auto&& _vb = (b);                                                  \
        if (!(_va < _vb)) {                                                \
            std::cout << "  FAIL: " << __FILE__ << ":" << __LINE__         \
                      << "  " << #a << " < " << #b                         \
                      << "  (got) " << ::tekom::test::detail::fmt(_va)     \
                      << "  expected " << ::tekom::test::detail::fmt(_vb)  \
                      << std::endl;                                        \
            ::tekom::test::detail::g_failed()++;                          \
        }                                                                  \
    } while (0)

#define EXPECT_GT(a, b)                                                    \
    do {                                                                   \
        auto&& _va = (a);                                                  \
        auto&& _vb = (b);                                                  \
        if (!(_va > _vb)) {                                                \
            std::cout << "  FAIL: " << __FILE__ << ":" << __LINE__         \
                      << "  " << #a << " > " << #b                         \
                      << "  (got) " << ::tekom::test::detail::fmt(_va)     \
                      << "  expected " << ::tekom::test::detail::fmt(_vb)  \
                      << std::endl;                                        \
            ::tekom::test::detail::g_failed()++;                          \
        }                                                                  \
    } while (0)

#define EXPECT_LE(a, b)                                                    \
    do {                                                                   \
        auto&& _va = (a);                                                  \
        auto&& _vb = (b);                                                  \
        if (!(_va <= _vb)) {                                               \
            std::cout << "  FAIL: " << __FILE__ << ":" << __LINE__         \
                      << "  " << #a << " <= " << #b                        \
                      << "  (got) " << ::tekom::test::detail::fmt(_va)     \
                      << "  expected " << ::tekom::test::detail::fmt(_vb)  \
                      << std::endl;                                        \
            ::tekom::test::detail::g_failed()++;                          \
        }                                                                  \
    } while (0)

#define EXPECT_GE(a, b)                                                    \
    do {                                                                   \
        auto&& _va = (a);                                                  \
        auto&& _vb = (b);                                                  \
        if (!(_va >= _vb)) {                                               \
            std::cout << "  FAIL: " << __FILE__ << ":" << __LINE__         \
                      << "  " << #a << " >= " << #b                        \
                      << "  (got) " << ::tekom::test::detail::fmt(_va)     \
                      << "  expected " << ::tekom::test::detail::fmt(_vb)  \
                      << std::endl;                                        \
            ::tekom::test::detail::g_failed()++;                          \
        }                                                                  \
    } while (0)

#define EXPECT_TRUE(expr)                                                  \
    do {                                                                   \
        if (!(bool(expr))) {                                               \
            std::cout << "  FAIL: " << __FILE__ << ":" << __LINE__         \
                      << "  expected " << #expr << " to be true"           \
                      << std::endl;                                        \
            ::tekom::test::detail::g_failed()++;                          \
        }                                                                  \
    } while (0)

#define EXPECT_FALSE(expr)                                                 \
    do {                                                                   \
        if (bool(expr)) {                                                  \
            std::cout << "  FAIL: " << __FILE__ << ":" << __LINE__         \
                      << "  expected " << #expr << " to be false"          \
                      << std::endl;                                        \
            ::tekom::test::detail::g_failed()++;                          \
        }                                                                  \
    } while (0)

// Floating-point closeness.
#define EXPECT_NEAR(a, b, tol)                                             \
    do {                                                                   \
        double _va = (a);                                                  \
        double _vb = (b);                                                  \
        double _dt = (tol);                                                \
        if (std::fabs(_va - _vb) > _dt) {                                  \
            std::cout << "  FAIL: " << __FILE__ << ":" << __LINE__         \
                      << "  " << #a << " near " << #b << " (tol " << #tol  \
                      << ")  (got) " << _va                                \
                      << "  expected " << _vb << std::endl;               \
            ::tekom::test::detail::g_failed()++;                          \
        }                                                                  \
    } while (0)

// Error-path: passes only if stmt throws exactly Err (any exception type).
#define EXPECT_THROW(stmt, Err)                                            \
    do {                                                                   \
        bool _threw = false;                                               \
        try { stmt; } catch (const Err&) { _threw = true; } catch (...) {} \
        if (!_threw) {                                                     \
            std::cout << "  FAIL: " << __FILE__ << ":" << __LINE__         \
                      << "  " << #stmt << " should throw " << #Err         \
                      << std::endl;                                        \
            ::tekom::test::detail::g_failed()++;                          \
        }                                                                  \
    } while (0)

// Run every registered test in this TU, print N/N passed, exit non-zero on failure.
#define TEST_MAIN()                                                        \
    int main() {                                                           \
        ::tekom::test::detail::g_failed() = 0;                            \
        auto& tests = ::tekom::test::TestRegistry::instance().tests();    \
        int passed = 0;                                                    \
        std::cout << "=== " << tests.size() << " tests ===" << std::endl; \
        for (auto& e : tests) {                                            \
            int before = ::tekom::test::detail::g_failed();               \
            std::cout << "*" << e.name << std::endl;                       \
            e.fn();                                                        \
            if (::tekom::test::detail::g_failed() == before) { passed++;   \
                std::cout << "  PASS: " << e.name << std::endl; }          \
        }                                                                  \
        std::cout << passed << "/" << tests.size() << " passed"            \
                  << std::endl;                                            \
        return ::tekom::test::detail::g_failed() ? 1 : 0;                  \
    }

#endif  // TEKOM_TEST_COMMON_H
