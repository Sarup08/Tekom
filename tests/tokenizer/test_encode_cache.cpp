// LRU encode cache in Tokenizer::encode (item 13).
//
// Caches encode() output keyed by the NORMALIZED text (a hit skips the
// normalizer and the whole pipeline), stores the FINAL post-processed
// ids, is bounded by Tokenizer::kEncodeCacheMaxEntries (entry count) and
// is thread-safe. encode_pair deliberately does not use the cache (its
// pair template differs).
//
// Fixtures: b4_flags_tok.json (no normalizer — normalized == raw text)
// and b13_nfkC_tok.json (minimal 4-char BPE + NFKC normalizer: "a<NBSP>b"
// and "a b" normalize to the same text, exercising the normalized key).
//
// Self-skips (and passes) if a fixture is absent.

#include "tekom/test/test_common.h"
#include "tekom/tokenizer/tokenizer.h"

#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace tekom;

namespace {

std::string read_file(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) return "";
    std::ostringstream buffer;
    buffer << file.rdbuf();
    return buffer.str();
}

// Committed fixtures, relative to the CWD (repo root or build/).
std::string fixture_path(const std::string& name) {
    const char* candidates[] = {"tests/tokenizer/fixtures",
                                "../tests/tokenizer/fixtures"};
    for (const char* dir : candidates) {
        const std::string path = std::string(dir) + "/" + name;
        if (!read_file(path).empty()) return path;
    }
    return "";
}

}  // namespace

TEST(encode_cache_hit_and_miss) {
    const std::string tok_path = fixture_path("b4_flags_tok.json");
    if (tok_path.empty()) {
        std::cout << "[SKIP] encode_cache: b4_flags_tok.json missing"
                  << std::endl;
        return;
    }
    const std::unique_ptr<Tokenizer> tok = Tokenizer::from_file(tok_path);
    CHECK(tok != nullptr);
    if (!tok) return;

    Tokenizer::EncodeCacheStats s = tok->encode_cache_stats();
    CHECK(s.size == 0 && s.hits == 0 && s.misses == 0);

    const std::vector<uint32_t> a = tok->encode("hello world");
    s = tok->encode_cache_stats();
    CHECK(s.size == 1 && s.hits == 0 && s.misses == 1);

    const std::vector<uint32_t> b = tok->encode("hello world");
    CHECK(b == a);  // cached value is identical
    s = tok->encode_cache_stats();
    CHECK(s.size == 1 && s.hits == 1 && s.misses == 1);

    tok->encode("goodbye");
    s = tok->encode_cache_stats();
    CHECK(s.size == 2 && s.hits == 1 && s.misses == 2);

    std::cout << "[OK] encode_cache: hit/miss accounting" << std::endl;
}

TEST(encode_cache_lru_eviction) {
    const std::string tok_path = fixture_path("b4_flags_tok.json");
    if (tok_path.empty()) {
        std::cout << "[SKIP] encode_cache: b4_flags_tok.json missing"
                  << std::endl;
        return;
    }
    const std::unique_ptr<Tokenizer> tok = Tokenizer::from_file(tok_path);
    CHECK(tok != nullptr);
    if (!tok) return;

    const std::size_t kMax = Tokenizer::kEncodeCacheMaxEntries;
    // Fill the cache with kMax distinct texts.
    for (std::size_t i = 0; i < kMax; ++i) {
        tok->encode("cache fill " + std::to_string(i));
    }
    Tokenizer::EncodeCacheStats s = tok->encode_cache_stats();
    CHECK(s.size == kMax && s.hits == 0 && s.misses == kMax);

    // The most recent text is still cached.
    tok->encode("cache fill " + std::to_string(kMax - 1));
    s = tok->encode_cache_stats();
    CHECK(s.hits == 1 && s.misses == kMax);

    // A new text evicts the least recent one ("cache fill 0").
    tok->encode("cache overflow");
    s = tok->encode_cache_stats();
    CHECK(s.size == kMax && s.hits == 1 && s.misses == kMax + 1);

    // The evicted text is a miss again; the new one is a hit.
    tok->encode("cache fill 0");
    tok->encode("cache overflow");
    s = tok->encode_cache_stats();
    CHECK(s.size == kMax && s.hits == 2 && s.misses == kMax + 2);

    std::cout << "[OK] encode_cache: LRU eviction at " << kMax
              << " entries" << std::endl;
}

TEST(encode_cache_normalized_key) {
    const std::string tok_path = fixture_path("b13_nfkC_tok.json");
    if (tok_path.empty()) {
        std::cout << "[SKIP] encode_cache: b13_nfkC_tok.json missing"
                  << std::endl;
        return;
    }
    const std::unique_ptr<Tokenizer> tok = Tokenizer::from_file(tok_path);
    CHECK(tok != nullptr);
    if (!tok) return;

    // NFKC maps NBSP (U+00A0) to space: the two RAW texts differ, but
    // their normalized keys are identical, so the second call is a hit.
    // hex escapes are greedy: "b" would extend \xa0, so split literals
    const std::vector<uint32_t> a = tok->encode("a\xc2\xa0" "b");
    Tokenizer::EncodeCacheStats s = tok->encode_cache_stats();
    CHECK(s.size == 1 && s.hits == 0 && s.misses == 1);

    const std::vector<uint32_t> b = tok->encode("a b");
    CHECK(b == a);
    s = tok->encode_cache_stats();
    CHECK(s.size == 1 && s.hits == 1 && s.misses == 1);

    std::cout << "[OK] encode_cache: normalized-text key (NFKC)"
              << std::endl;
}

TEST(encode_cache_thread_safety) {
    const std::string tok_path = fixture_path("b4_flags_tok.json");
    if (tok_path.empty()) {
        std::cout << "[SKIP] encode_cache: b4_flags_tok.json missing"
                  << std::endl;
        return;
    }
    const std::unique_ptr<Tokenizer> tok = Tokenizer::from_file(tok_path);
    CHECK(tok != nullptr);
    if (!tok) return;

    // Concurrent encodes of a small shared key set: exercises the cache
    // mutex under contention (insert race included). The core encodes are
    // const reads, so no other synchronization is required.
    constexpr int kThreads = 8;
    constexpr int kIters = 200;
    std::vector<std::thread> workers;
    workers.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        workers.emplace_back([&tok, t]() {  // joined before tok is destroyed
            for (int i = 0; i < kIters; ++i) {
                tok->encode("thread key " + std::to_string((t + i) % 32));
            }
        });
    }
    for (auto& w : workers) w.join();

    const Tokenizer::EncodeCacheStats s = tok->encode_cache_stats();
    CHECK(s.hits + s.misses == static_cast<std::uint64_t>(kThreads) * kIters);
    CHECK(s.size <= 32);

    std::cout << "[OK] encode_cache: " << kThreads << " x " << kIters
              << " concurrent encodes (hits=" << s.hits << " misses="
              << s.misses << ")" << std::endl;
}

TEST_MAIN()
