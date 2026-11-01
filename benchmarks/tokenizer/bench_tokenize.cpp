// bench_tokenize.cpp — wall-time benchmark for the tokenizer pipeline.
//
// Standalone (own main, no test harness), mirroring bench_gemv: a
// deterministic corpus, 5 warmup + 50 timed runs, median. Loads a
// realistic HF BPE tokenizer from the committed test fixtures (first
// candidate that exists; prints a notice and exits 0 if none — the
// bench must not gate CI) and times:
//   - encode   (full pipeline: normalizer -> pre -> core -> post)
//   - decode   (whole decode of the encoded ids)
//   - stream   (decode_stream: begin + 8 appends + finish, the
//               incremental byte-chain path)
// and prints `op  n=..  median_ms=..` plus tokens/s for encode.
// A volatile sink accumulates output sizes so the optimizer cannot
// delete the work. Portable: <chrono> only, no external deps.
//
// Build: make bench   (CMake target; binary -> build/benchmarks/bench_tokenize)

#include "tekom/tokenizer/tokenizer.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

using namespace tekom;
using Clock = std::chrono::high_resolution_clock;

// ── Deterministic corpus ───────────────────────────────────────────────────
static uint64_t rng_state = 0x9E3779B97F4A7C15ull;
static uint64_t rng() {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return rng_state;
}

// English-like words plus a few multi-byte insertions (CJK char, emoji)
// so the byte-chain path sees real 2- and 4-byte sequences.
static const char* kWords[] = {
    "the",    "quick", "brown", "fox",  "jumps", "over", "the", "lazy",
    "dog",    "tekom", "inference", "engine", "tensor", "quant",
    "kernel", "tokenizer", "byte",  "level", "merge", "vocab",
    "unicode","stream", "decode",   "encode", "cache", "chunk",
};
static const char* kPunct[] = { " ", " ", " ", ". ", " ! ", "? ", ", " };
static const char* kExtra[] = { " ",  " \xe6\x96\x87 ",
                                " \xf0\x9f\x8e\x89 ", " " };  // 文, 🎉

static std::string make_corpus(size_t target_bytes) {
    const size_t nwords = sizeof(kWords) / sizeof(kWords[0]);
    const size_t npunct = sizeof(kPunct) / sizeof(kPunct[0]);
    const size_t nextra = sizeof(kExtra) / sizeof(kExtra[0]);
    std::string text;
    text.reserve(target_bytes);
    while (text.size() < target_bytes) {
        text += kWords[rng() % nwords];
        const uint64_t r = rng() % 10;
        if (r < 7) {
            text += kPunct[rng() % npunct];
        } else {
            text += kExtra[rng() % nextra];
        }
    }
    return text;
}

// ── Timing harness (bench_gemv pattern) ────────────────────────────────────
template <class F>
static double median_ms(F fn, int runs, int warmup) {
    for (int i = 0; i < warmup; ++i) fn();
    std::vector<double> t(static_cast<size_t>(runs));
    for (int i = 0; i < runs; ++i) {
        const auto t0 = Clock::now();
        fn();
        const auto t1 = Clock::now();
        t[static_cast<size_t>(i)] =
            std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    std::sort(t.begin(), t.end());
    return t[static_cast<size_t>(runs / 2)];
}

// Sink so the optimizer can't delete the work; also a checksum.
static volatile size_t g_sink = 0;

// Committed fixture, relative to the CWD (repo root or build/); "" = absent.
static std::string fixture_path(const std::string& name) {
    const char* candidates[] = {"tests/tokenizer/fixtures",
                                "../tests/tokenizer/fixtures"};
    for (const char* dir : candidates) {
        const std::string path = std::string(dir) + "/" + name;
        std::ifstream f(path, std::ios::binary);
        if (f.good()) return path;
    }
    return "";
}

int main() {
    // First realistic (large-vocab) HF BPE fixture that exists.
    const char* candidates[] = {"tk_b_tok.json", "tk_a_tok.json"};
    std::unique_ptr<Tokenizer> tok;
    std::string tok_path;
    for (const char* name : candidates) {
        const std::string p = fixture_path(name);
        if (p.empty()) continue;
        tok = Tokenizer::from_file(p);
        if (tok) {
            tok_path = p;
            break;
        }
    }
    if (!tok) {
        std::printf("bench_tokenize: no tokenizer fixture found "
                    "(tests/tokenizer/fixtures/tk_{a,b}_tok.json) — skipping\n");
        return 0;
    }

    const size_t target_bytes = 64 * 1024;
    const std::string text = make_corpus(target_bytes);
    const std::vector<uint32_t> ids = tok->encode(text);
    g_sink += ids.size();
    const int runs = 50, warmup = 5;
    // The encode loop feeds a FRESH corpus each iteration (the rng
    // advances), so the runs are LRU-cache MISSES — a repeated input
    // would measure the item-13 cache, not the pipeline.

    std::printf("bench_tokenize: %s vocab=%zu text_bytes=%zu ids=%zu  "
                "(%d runs, %d warmup, median ms)\n",
                tok_path.c_str(), tok->vocab_size(), text.size(),
                ids.size(), runs, warmup);
    std::printf("%-8s  %-14s  median_ms\n", "op", "n");
    std::printf("--------  --------------  ---------\n");

    {
        size_t n = 0;
        const double ms = median_ms([&] {
            const std::string t = make_corpus(target_bytes);
            const std::vector<uint32_t> out = tok->encode(t);
            g_sink += out.size();
            n = out.size();
        }, runs, warmup);
        std::printf("%-8s  %-14zu  %.3f  (tok/s=%.0f)\n", "encode", n, ms,
                    static_cast<double>(n) / (ms / 1000.0));
    }
    {
        size_t n = 0;
        const double ms = median_ms([&] {
            const std::string out = tok->decode(ids);
            g_sink += out.size();
            n = out.size();
        }, runs, warmup);
        std::printf("%-8s  %-14zu  %.3f\n", "decode", n, ms);
    }
    {
        // ~8 chunks: begin + ceil(n/k) appends + finish (the incremental
        // byte-chain path).
        size_t n = 0;
        const size_t k = std::max<size_t>(1, ids.size() / 8);
        const double ms = median_ms([&] {
            auto stream = tok->decode_stream();
            std::string out = stream->begin(std::vector<uint32_t>(
                ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(k)));
            for (size_t s = k; s < ids.size();) {
                const size_t e = std::min(s + k, ids.size());
                out += stream->append(std::vector<uint32_t>(
                    ids.begin() + static_cast<std::ptrdiff_t>(s),
                    ids.begin() + static_cast<std::ptrdiff_t>(e)));
                s = e;
            }
            out += stream->finish();
            g_sink += out.size();
            n = out.size();
        }, runs, warmup);
        std::printf("%-8s  %-14zu  %.3f\n", "stream", n, ms);
    }
    std::printf("(sink=%zu)\n", static_cast<size_t>(g_sink));
    return 0;
}
