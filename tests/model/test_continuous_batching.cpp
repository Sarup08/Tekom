// Coverage:
//   llama_scheduler.h | continuous-batch step: slot admission, per-request
//                        persistent sampler, ONE batched decode, fail-loud
//   llama_kv_cache_view | per-slot block tables, clear_slot, pool exhaustion
//   transformer_executor.cpp | per-(slot,pos) KV store + per-slot attention
//                        grouping in execute_attention
//
// Oracle: the synthetic model is deterministic (fixed seed + temp-0 sampler),
// so a batched two-request run must produce EXACTLY the tokens each request
// produces run alone (the historical single-stream path). Any cross-slot KV
// leak or grouping error changes the logits and the tokens.
// Run: ctest --output-on-failure
#include <chrono>
#include <future>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "tekom/model/llama_context.h"
#include "tekom/model/llama_model.h"
#include "tekom/model/llama_scheduler.h"
#include "tekom/test/synthetic_model.h"
#include "tekom/test/test_common.h"

using namespace tekom;
using namespace tekom::test;

static llama_sampling_params greedy_params() {
    llama_sampling_params p;
    p.temperature = 0.0f;
    p.top_k = 40;
    p.top_p = 0.95f;
    p.min_p = 0.05f;
    return p;
}

static SyntheticModel::Config batch_cfg() {
    SyntheticModel::Config c;
    c.n_layer = 2;
    c.n_embd = 32;
    c.n_head = 4;
    c.n_head_kv = 4;
    c.n_ff = 64;
    c.n_vocab = 1000;
    c.ctx_size = 256;
    c.block_size = 8;
    c.weight_std = 0.02f;
    c.seed = 42;
    return c;
}

template <typename T>
static bool wait_ready(std::future<T>& f) {
    return f.wait_for(std::chrono::seconds(60)) == std::future_status::ready;
}

// Submit one request to a fresh scheduler on `ctx`, block until it settles.
// Returns false (and leaves `out` empty) if it can't be submitted, times out,
// or settles with an error.
static bool run_one(
    std::shared_ptr<llama_context> ctx,
    const std::vector<uint32_t>& prompt,
    int32_t n_predict,
    std::vector<uint32_t>& out) {
    auto fut = std::make_shared<std::promise<std::vector<uint32_t>>>();
    auto f = fut->get_future();
    llama_scheduler sched(ctx, 2);
    llama_request r;
    r.type = request_type::COMPLETE;
    r.prompt_tokens = prompt;
    r.sampling = greedy_params();
    r.n_predict = n_predict;
    r.callback = [fut](const std::vector<uint32_t>& t) {
        try { fut->set_value(t); } catch (const std::future_error&) {}
    };
    r.error_callback = [fut](const std::string& e) {
        try { fut->set_exception(std::make_exception_ptr(std::runtime_error(e))); }
        catch (const std::future_error&) {}
    };
    sched.start();
    if (!sched.submit(r)) return false;
    if (!wait_ready(f)) return false;
    try {
        out = f.get();
    } catch (const std::exception&) {
        return false;
    }
    sched.stop();
    return true;
}

// Two requests in flight at once (2-slot ctx, n_parallel=2) must match the
// two serial runs token-for-token.
TEST(two_concurrent_requests_match_serial_generation) {
    auto model = SyntheticModel(batch_cfg()).create_model();
    auto ctx = std::make_shared<llama_context>(model, 256, 2);

    const std::vector<uint32_t> prompt_a = {1, 2, 3, 4, 5};
    const std::vector<uint32_t> prompt_b = {10, 20, 30, 40, 50, 60};
    const int32_t n_predict = 8;

    // Serial reference: the historical single-stream path.
    auto ref_model = SyntheticModel(batch_cfg()).create_model();
    llama_context ref(ref_model, 256);
    auto ref_a = ref.complete(prompt_a, n_predict, greedy_params());
    auto ref_b = ref.complete(prompt_b, n_predict, greedy_params());
    REQUIRE(!ref_a.empty() && !ref_b.empty());

    auto fut_a = std::make_shared<std::promise<std::vector<uint32_t>>>();
    auto fut_b = std::make_shared<std::promise<std::vector<uint32_t>>>();
    auto fa = fut_a->get_future();
    auto fb = fut_b->get_future();

    llama_scheduler sched(ctx, 2);
    llama_request ra;
    ra.type = request_type::COMPLETE;
    ra.prompt_tokens = prompt_a;
    ra.sampling = greedy_params();
    ra.n_predict = n_predict;
    ra.callback = [fut_a](const std::vector<uint32_t>& t) {
        try { fut_a->set_value(t); } catch (const std::future_error&) {}
    };
    ra.error_callback = [fut_a](const std::string& e) {
        try { fut_a->set_exception(std::make_exception_ptr(std::runtime_error(e))); }
        catch (const std::future_error&) {}
    };
    llama_request rb = ra;
    rb.prompt_tokens = prompt_b;
    rb.callback = [fut_b](const std::vector<uint32_t>& t) {
        try { fut_b->set_value(t); } catch (const std::future_error&) {}
    };
    rb.error_callback = [fut_b](const std::string& e) {
        try { fut_b->set_exception(std::make_exception_ptr(std::runtime_error(e))); }
        catch (const std::future_error&) {}
    };

    sched.start();
    REQUIRE(sched.submit(ra));
    REQUIRE(sched.submit(rb));
    REQUIRE(wait_ready(fa));
    REQUIRE(wait_ready(fb));
    auto got_a = fa.get();
    auto got_b = fb.get();
    CHECK(got_a == ref_a);
    CHECK(got_b == ref_b);
    sched.stop();
}

// Sequential requests on the SAME context: the second reuses slot 0. If the
// first request's rows survived clear_slot, the second's attention span would
// include stale keys and its deterministic tokens would drift.
TEST(kv_slots_are_isolated_between_requests) {
    auto model = SyntheticModel(batch_cfg()).create_model();
    auto ctx = std::make_shared<llama_context>(model, 256, 2);

    const std::vector<uint32_t> prompt_a = {1, 2, 3, 4, 5};
    const std::vector<uint32_t> prompt_b = {10, 20, 30, 40, 50, 60};
    const int32_t n_predict = 8;

    auto ref_model = SyntheticModel(batch_cfg()).create_model();
    llama_context ref(ref_model, 256);
    auto ref_a = ref.complete(prompt_a, n_predict, greedy_params());
    auto ref_b = ref.complete(prompt_b, n_predict, greedy_params());
    REQUIRE(!ref_a.empty() && !ref_b.empty());

    std::vector<uint32_t> got_a, got_b;
    REQUIRE(run_one(ctx, prompt_a, n_predict, got_a));
    REQUIRE(run_one(ctx, prompt_b, n_predict, got_b));
    CHECK(got_a == ref_a);
    CHECK(got_b == ref_b);
}

// 1 slot, ctx 32, block 8 -> pool cap 4 blocks = 32 tokens. A 40-token prompt
// needs a 5th block: alloc_block() hits the cap and the executor throws
// "KV cache full". The scheduler must settle that request via error_callback,
// free the half-written slot, and keep serving the next request.
TEST(kv_cache_exhaustion_fails_loud) {
    SyntheticModel::Config c = batch_cfg();
    c.ctx_size = 32;
    c.block_size = 8;
    auto model = SyntheticModel(c).create_model();
    auto ctx = std::make_shared<llama_context>(model, 32, 1);

    std::vector<uint32_t> big(40);
    for (size_t i = 0; i < big.size(); ++i) big[i] = static_cast<uint32_t>(i + 1);
    const std::vector<uint32_t> small = {1, 2, 3};

    // Serial reference for the small request (fresh single-slot context,
    // same config so the deterministic oracle holds).
    auto ref_model = SyntheticModel(c).create_model();
    llama_context ref(ref_model, 32);
    auto ref_small = ref.complete(small, 8, greedy_params());
    REQUIRE(!ref_small.empty());

    auto fut_err = std::make_shared<std::promise<std::string>>();
    auto fut_ok = std::make_shared<std::promise<std::vector<uint32_t>>>();
    auto fe = fut_err->get_future();
    auto fo = fut_ok->get_future();

    llama_scheduler sched(ctx, 1);
    llama_request r_big;
    r_big.type = request_type::COMPLETE;
    r_big.prompt_tokens = big;
    r_big.sampling = greedy_params();
    r_big.n_predict = 8;
    r_big.error_callback = [fut_err](const std::string& e) {
        try { fut_err->set_value(e); } catch (const std::future_error&) {}
    };
    llama_request r_small;
    r_small.type = request_type::COMPLETE;
    r_small.prompt_tokens = small;
    r_small.sampling = greedy_params();
    r_small.n_predict = 8;
    r_small.callback = [fut_ok](const std::vector<uint32_t>& t) {
        try { fut_ok->set_value(t); } catch (const std::future_error&) {}
    };
    r_small.error_callback = [fut_err](const std::string& e) {
        try { fut_err->set_value(e); } catch (const std::future_error&) {}
    };

    sched.start();
    REQUIRE(sched.submit(r_big));
    REQUIRE(sched.submit(r_small));
    REQUIRE(wait_ready(fe));
    std::string err = fe.get();
    CHECK(err.find("KV cache full") != std::string::npos);
    // The loop survived the failed request and served the next one.
    REQUIRE(wait_ready(fo));
    CHECK(fo.get() == ref_small);
    sched.stop();
}

TEST_MAIN();
