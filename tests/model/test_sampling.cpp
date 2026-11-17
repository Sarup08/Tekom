// Coverage:
//   llama_context.h | llama_sampler | greedy argmax, top_k/top_p/min_p filters, temperature, RNG determinism, softmax
// Run: ctest --output-on-failure
#include "tekom/model/llama_context.h"

#include <iostream>
#include <cmath>
#include <vector>

#include "tekom/test/test_common.h"

using namespace tekom;

// --- Group: greedy argmax ---

TEST(greedy_argmax) {
    std::vector<float> logits;
    for (int i = 0; i < 10; ++i) logits.push_back(static_cast<float>(i));

    llama_sampling_params params;
    params.temperature = 0.0f;
    params.top_k = 3;
    params.top_p = 1.0f;
    params.min_p = 0.0f;

    llama_sampler sampler(params);
    sampler.init(logits.data(), 10);
    uint32_t chosen = sampler.sample();

    CHECK(chosen == 9);
}

// Greedy (temperature 0) is argmax REGARDLESS of candidate order: with no
// sorting filter active the candidate array is in vocab order, and the old
// code's random draw (r ~ 0) landed on the first entry — token 0 (C2).
TEST(greedy_disabled_filters_is_argmax) {
    std::vector<float> logits = {0.0f, 1.0f, 2.0f, 3.0f};

    llama_sampling_params params;
    params.temperature = 0.0f;
    params.top_k = 0;   // disabled -> no sort
    params.top_p = 1.0f; // disabled -> no sort
    params.min_p = 0.0f;

    llama_sampler sampler(params);
    sampler.init(logits.data(), 4);
    uint32_t chosen = sampler.sample();

    CHECK(chosen == 3);
}

// --- Group: filters ---

TEST(top_k_filtering) {
    std::vector<float> logits = {0.0f, 1.0f, 2.0f, 3.0f};

    llama_sampling_params params;
    params.temperature = 0.0f;
    params.top_k = 2;
    params.top_p = 1.0f;
    params.min_p = 0.0f;

    llama_sampler sampler(params);
    sampler.init(logits.data(), 4);
    uint32_t chosen = sampler.sample();
    const auto& cands = sampler.candidates();

    CHECK(chosen == 3);
    CHECK(cands[0].id == 3);
    CHECK(cands[1].id == 2);
    CHECK(cands[2].logit == -INFINITY);
    CHECK(cands[2].p == 0.0f);
}

TEST(top_p_nucleus) {
    // Stochastic (temperature 1): top_p keeps the smallest nucleus whose
    // cumulative probability exceeds 0.5 — here tokens 0 and 1 (0.5435).
    // The chosen token must be one of the two; the rest are masked.
    std::vector<float> logits = {5.0f, 4.9f, 4.8f, 4.7f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    llama_sampling_params params;
    params.temperature = 1.0f;
    params.top_k = 0;
    params.top_p = 0.5f;
    params.min_p = 0.0f;
    params.seed = 5;

    llama_sampler sampler(params);
    sampler.init(logits.data(), 10);
    uint32_t chosen = sampler.sample();
    const auto& cands = sampler.candidates();

    CHECK(chosen == 0 || chosen == 1);
    CHECK(cands[0].p > 0.0f);
    CHECK(cands[1].p > 0.0f);
    CHECK(cands[2].id == 2);
    CHECK(cands[2].p == 0.0f);
}

TEST(min_p_filtering) {
    // Only token 0 survives min_p (exp(1-10) < 0.3 for the rest), so the
    // sample is deterministically token 0; the rest are masked in place
    // (no compaction — C2).
    std::vector<float> logits(10, 1.0f);
    logits[0] = 10.0f;

    llama_sampling_params params;
    params.temperature = 1.0f;
    params.top_k = 0;
    params.top_p = 1.0f;
    params.min_p = 0.3f;
    params.seed = 3;

    llama_sampler sampler(params);
    sampler.init(logits.data(), 10);
    uint32_t chosen = sampler.sample();
    const auto& cands = sampler.candidates();

    CHECK(chosen == 0);
    CHECK(cands[0].p > 0.0f);
    CHECK(cands[1].id == 1);
    CHECK(cands[1].p == 0.0f);
}

// --- Group: temperature + RNG + softmax ---

TEST(temperature_scaling) {
    std::vector<float> logits = {2.0f, 4.0f};

    {
        llama_sampling_params params;
        params.temperature = 0.5f;
        llama_sampler sampler(params);
        sampler.init(logits.data(), 2);
        sampler.apply_temperature();
        CHECK(sampler.candidates()[0].logit == 4.0f);
        CHECK(sampler.candidates()[1].logit == 8.0f);
    }
    {
        llama_sampling_params params;
        params.temperature = 0.0f;
        llama_sampler sampler(params);
        sampler.init(logits.data(), 2);
        sampler.apply_temperature();
        CHECK(sampler.candidates()[0].logit == 2.0f);
        CHECK(sampler.candidates()[1].logit == 4.0f);
    }
}

// An explicit seed makes a request's sampling reproducible (C2: the old
// implicit seed was the constant 42 for every sampler in the process, so
// concurrent requests were correlated).
TEST(rng_seed_reproducible) {
    std::vector<float> logits;
    for (int i = 0; i < 10; ++i) logits.push_back(static_cast<float>(i));

    llama_sampling_params params;
    params.temperature = 1.0f;
    params.top_k = 2;
    params.top_p = 1.0f;
    params.min_p = 0.0f;
    params.seed = 1;

    auto draw = [&](uint32_t seed, std::vector<uint32_t>* out) {
        llama_sampling_params p = params;
        p.seed = seed;
        llama_sampler s(p);
        for (int i = 0; i < 32; ++i) {
            s.init(logits.data(), 10);
            out->push_back(s.sample());
        }
    };

    std::vector<uint32_t> a, b, c;
    draw(1, &a);
    draw(1, &b);
    draw(2, &c);

    CHECK(a == b);               // same seed -> identical sequence
    bool mixed = false;
    for (size_t i = 1; i < a.size(); ++i) mixed |= (a[i] != a[i - 1]);
    CHECK(mixed);                // the draw actually varies (not a constant)
    CHECK(a != c);               // different seed -> different sequence
}

// --- Group: stochastic correctness (C2 cross-check) ---
// The old draw mapped a 31-bit value over UINT64_MAX, so r < 1.2e-10 always
// and sample() returned the FIRST live candidate — argmax with sorting
// filters, token 0 without. These tests pin the distribution itself.

static std::vector<uint32_t> sample_counts(const std::vector<float>& logits,
                                           const llama_sampling_params& params,
                                           int n) {
    std::vector<uint32_t> counts(logits.size(), 0);
    llama_sampler sampler(params);
    for (int i = 0; i < n; ++i) {
        sampler.init(logits.data(), static_cast<int32_t>(logits.size()));
        counts[sampler.sample()]++;
    }
    return counts;
}

// With no filters and temperature 1, the empirical distribution over many
// draws must match the softmax (within 2 absolute percentage points at
// N=20000; the old broken draw would give {1, 0, 0}).
TEST(stochastic_distribution_matches_softmax) {
    std::vector<float> logits = {3.0f, 1.0f, 0.0f};
    // softmax({3,1,0}) = {0.8438, 0.1142, 0.0420}

    llama_sampling_params params;
    params.temperature = 1.0f;
    params.top_k = 0;
    params.top_p = 1.0f;
    params.min_p = 0.0f;
    params.seed = 7;

    const int n = 20000;
    auto counts = sample_counts(logits, params, n);
    const double exp_probs[3] = {0.8438, 0.1142, 0.0420};
    for (int i = 0; i < 3; ++i) {
        const double emp = static_cast<double>(counts[static_cast<size_t>(i)]) / n;
        std::cout << "  token " << i << ": empirical " << emp << " expected "
                  << exp_probs[i] << std::endl;
        CHECK(std::fabs(emp - exp_probs[i]) < 0.02);
    }
}

// min_p must mask below-threshold tokens WITHOUT double-counting survivors:
// the old compaction left a survivor's original slot live, inflating its
// probability (token 2 would read ~0.425 instead of 0.269 here).
TEST(min_p_no_double_counting) {
    std::vector<float> logits = {10.0f, 0.0f, 9.0f};
    // softmax: {0.7310, 0.00003, 0.2689}; min_p 0.2 keeps tokens 0 and 2
    // (exp(9-10)=0.368 >= 0.2; exp(0-10) is not) -> renormalized {0.7310, 0, 0.2689}

    llama_sampling_params params;
    params.temperature = 1.0f;
    params.top_k = 0;
    params.top_p = 1.0f;
    params.min_p = 0.2f;
    params.seed = 11;

    const int n = 20000;
    auto counts = sample_counts(logits, params, n);
    CHECK(counts[1] == 0);
    const double exp_probs[3] = {0.7310, 0.0, 0.2689};
    for (int i = 0; i < 3; ++i) {
        const double emp = static_cast<double>(counts[static_cast<size_t>(i)]) / n;
        std::cout << "  token " << i << ": empirical " << emp << " expected "
                  << exp_probs[i] << std::endl;
        CHECK(std::fabs(emp - exp_probs[i]) < 0.02);
    }
}

// The top_p cutoff must be taken over the temperature-SCALED distribution
// (reference order). Scaled {4,3,2.8}: cumulative 0.599 + 0.220 = 0.820 >
// 0.8 -> token 2 cut. Unscaled {2,1.5,1.4}: 0.464 + 0.281 = 0.745 < 0.8 ->
// all three kept (the old order) — so a nonzero token-2 count fails.
TEST(top_p_uses_scaled_cutoff) {
    std::vector<float> logits = {2.0f, 1.5f, 1.4f};

    llama_sampling_params params;
    params.temperature = 0.5f;
    params.top_k = 0;
    params.top_p = 0.8f;
    params.min_p = 0.0f;
    params.seed = 13;

    const int n = 5000;
    auto counts = sample_counts(logits, params, n);
    CHECK(counts[2] == 0);
    // renormalized over {0.599, 0.220} -> {0.731, 0.269}
    const double exp_probs[2] = {0.731, 0.269};
    for (int i = 0; i < 2; ++i) {
        const double emp = static_cast<double>(counts[static_cast<size_t>(i)]) / n;
        std::cout << "  token " << i << ": empirical " << emp << " expected "
                  << exp_probs[i] << std::endl;
        CHECK(std::fabs(emp - exp_probs[i]) < 0.02);
    }
}

// temperature > 1 flattens the distribution: a token the argmax would never
// pick (here token 2, p = 0.042 at temp 1) must be reachable — impossible
// under the old r ~ 0 draw, which always returned the first live candidate.
TEST(stochastic_tail_reachable) {
    std::vector<float> logits = {3.0f, 1.0f, 0.0f};

    llama_sampling_params params;
    params.temperature = 1.0f;
    params.top_k = 0;
    params.top_p = 1.0f;
    params.min_p = 0.0f;
    params.seed = 17;

    const int n = 20000;
    auto counts = sample_counts(logits, params, n);
    std::cout << "  token 2 sampled " << counts[2] << " / " << n << " times" << std::endl;
    CHECK(counts[2] > 0);
}

TEST(softmax_normalization) {
    std::vector<float> logits;
    for (int i = 0; i < 10; ++i) logits.push_back(static_cast<float>(i));

    llama_sampling_params params;
    params.temperature = 1.0f;
    params.top_k = 3;
    params.top_p = 1.0f;
    params.min_p = 0.0f;

    llama_sampler sampler(params);
    sampler.init(logits.data(), 10);
    sampler.sample();
    const auto& cands = sampler.candidates();

    float sum = 0.0f;
    for (const auto& c : cands) sum += c.p;
    CHECK(std::fabs(sum - 1.0f) < 1e-4f);
}

TEST_MAIN();
