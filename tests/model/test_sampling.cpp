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

// Greedy with filters disabled returns the positional-first candidate (id 0),
// NOT argmax. Documents a latent gap: temperature=0 does not sharpen the
// distribution, and sample() picks the first entry.
TEST(greedy_disabled_filters_positional) {
    std::vector<float> logits = {0.0f, 1.0f, 2.0f, 3.0f};

    llama_sampling_params params;
    params.temperature = 0.0f;
    params.top_k = 0;   // disabled -> no sort
    params.top_p = 1.0f; // disabled -> no sort
    params.min_p = 0.0f;

    llama_sampler sampler(params);
    sampler.init(logits.data(), 4);
    uint32_t chosen = sampler.sample();

    CHECK(chosen == 0);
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
    std::vector<float> logits = {5.0f, 4.9f, 4.8f, 4.7f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    llama_sampling_params params;
    params.temperature = 0.0f;
    params.top_k = 0;
    params.top_p = 0.5f;
    params.min_p = 0.0f;

    llama_sampler sampler(params);
    sampler.init(logits.data(), 10);
    uint32_t chosen = sampler.sample();
    const auto& cands = sampler.candidates();

    CHECK(chosen == 0);
    CHECK(cands[0].p > 0.0f);
    CHECK(cands[1].p > 0.0f);
    CHECK(cands[2].id == 2);
    CHECK(cands[2].p == 0.0f);
}

TEST(min_p_filtering) {
    std::vector<float> logits(10, 1.0f);
    logits[0] = 10.0f;

    llama_sampling_params params;
    params.temperature = 0.0f;
    params.top_k = 0;
    params.top_p = 1.0f;
    params.min_p = 0.3f;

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

TEST(rng_determinism) {
    std::vector<float> logits;
    for (int i = 0; i < 10; ++i) logits.push_back(static_cast<float>(i));

    llama_sampling_params params;
    params.temperature = 1.0f;
    params.top_k = 2;
    params.top_p = 1.0f;
    params.min_p = 0.0f;

    llama_sampler sam1(params);
    sam1.init(logits.data(), 10);
    uint32_t r1 = sam1.sample();

    llama_sampler sam2(params);
    sam2.init(logits.data(), 10);
    uint32_t r2 = sam2.sample();

    CHECK(r1 == r2);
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
