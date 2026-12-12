// Coverage:
//   llama_context.h | llama_sampler | greedy argmax, top_k/top_p/min_p filters, temperature, RNG determinism, softmax,
//                    repetition/frequency/presence penalties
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

// --- Group: penalties (wired 2026-12-12; parsed-but-dead until then) ---

// accept() runs AFTER the next init() (complete()/scheduler order: sample →
// decode → init(new logits) → accept(prev token)), so penalties applied in
// accept() shape the NEXT sample. Direction is llama.cpp's: positive logits
// are DIVIDED by repetition_penalty, negative ones multiplied — the old code
// was inverted (it boosted repeats) and unreachable (nothing set
// penalty_range).
TEST(repetition_penalty_suppresses_recent_token) {
    std::vector<float> l1 = {0.0f, 5.0f, 0.1f, 0.2f};  // token 1 wins step 1
    std::vector<float> l2 = {0.0f, 2.5f, 1.0f, 0.1f};  // token 1 wins unpenalized

    llama_sampling_params params;
    params.temperature = 0.0f;
    params.top_k = 0;
    params.top_p = 1.0f;
    params.min_p = 0.0f;

    // Control: no penalty -> argmax of l2 is token 1.
    {
        llama_sampler s(params);
        s.init(l2.data(), 4);
        CHECK(s.sample() == 1);
    }
    // penalty_repeat=3.0 over the full history: token 1 (just accepted, and
    // in history) drops 2.5/3 = 0.83 < 1.0 -> token 2 wins.
    params.penalty_repeat = 3.0f;
    params.penalty_range = 16;
    {
        llama_sampler s(params);
        s.init(l1.data(), 4);
        uint32_t t1 = s.sample();  // token 1
        CHECK(t1 == 1);
        s.init(l2.data(), 4);      // fresh candidates for step 2
        s.accept(t1);               // pushes history + suppresses token 1
        CHECK(s.sample() == 2);
    }
}

// frequency penalty scales with the candidate's count in the history;
// presence is binary. Both act on GENERATED history only (the sampler never
// sees prompt ids) — a documented gap vs OpenAI's full-context counting.
TEST(frequency_penalty_scales_with_count) {
    std::vector<float> l1 = {0.0f, 1.0f, 2.0f, 3.0f};  // throwaway seed target
    std::vector<float> l2 = {0.0f, 3.0f, 0.5f, 4.0f};  // token 3 wins unpenalized

    llama_sampling_params params;
    params.temperature = 0.0f;
    params.top_k = 0;
    params.top_p = 1.0f;
    params.min_p = 0.0f;
    params.penalty_freq = 1.0f;

    llama_sampler s(params);
    s.init(l1.data(), 4);  // seed the history on throwaway candidates
    s.accept(3);
    s.accept(3);
    s.init(l2.data(), 4);  // measured candidates
    s.accept(3);           // count=3 -> token 3: 4.0 - 3 = 1.0 < 3.0 -> token 1
    CHECK(s.sample() == 1);

    // Control: freq=0 -> token 3 still wins on the same logits.
    llama_sampling_params plain = params;
    plain.penalty_freq = 0.0f;
    llama_sampler s2(plain);
    s2.init(l2.data(), 4);
    CHECK(s2.sample() == 3);
}

// presence is BINARY (once if seen), not count-scaled: three occurrences
// still subtract present exactly once.
TEST(presence_penalty_is_binary_not_count_scaled) {
    std::vector<float> l1 = {0.0f, 1.0f, 2.0f, 3.0f};  // throwaway seed target
    std::vector<float> l2 = {0.0f, 2.0f, 0.5f, 3.5f};  // token 3 wins unpenalized

    llama_sampling_params params;
    params.temperature = 0.0f;
    params.top_k = 0;
    params.top_p = 1.0f;
    params.min_p = 0.0f;
    params.penalty_present = 1.0f;

    llama_sampler s(params);
    s.init(l1.data(), 4);  // seed the history on throwaway candidates
    s.accept(3);
    s.accept(3);
    s.accept(3);
    s.init(l2.data(), 4);  // measured candidates
    s.accept(3);           // history [3,3,3,3] -> count=4; binary: 3.5 - 1 =
                           // 2.5 > 2.0 -> token 3 STILL wins (a count-scaled
                           // implementation would give 3.5 - 4 -> token 1)
    CHECK(s.sample() == 3);
}

TEST_MAIN();
