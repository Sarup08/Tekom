// Coverage:
//   core/batching.h | ContinuousBatchScheduler | priority order, collect()
//   wait-for-completion (deadlock fix: cv_ must fire on completion, not just
//   on submit)
// Run: ctest --output-on-failure
#include "tekom/core/batching.h"
#include "tekom/core/ops.h"
#include "tekom/backend/cpu/cpu_allocator.h"
#include "tekom/test/test_common.h"
#include <chrono>
#include <thread>

using namespace tekom;

static InferenceRequest make_req(int id, int priority, float value,
                                 std::shared_ptr<CpuMemoryAllocator> alloc) {
    InferenceRequest req;
    req.id = id;
    req.priority = priority;
    req.compute_fn = [value, alloc]() {
        return make_filled_tensor(value, Shape{1, 1}, DType::FLOAT32, alloc);
    };
    return req;
}

static float result_value(const Tensor& t) {
    return static_cast<const float*>(t.data_ptr())[0];
}

// Priority ordering: higher priority runs first within one batch.
TEST(batching_priority_order_and_results) {
    auto alloc = std::make_shared<CpuMemoryAllocator>();
    ContinuousBatchScheduler sched(4);

    sched.submit(make_req(1, 1, 10.0f, alloc));
    sched.submit(make_req(2, 3, 20.0f, alloc));
    sched.submit(make_req(3, 2, 30.0f, alloc));

    CHECK(sched.queue_size() == 3);
    sched.process();
    auto results = sched.collect(1000);

    CHECK(results.size() == 3);
    // collect() returns completed_ in execution order: priority desc.
    CHECK(result_value(results[0]) == 20.0f);
    CHECK(result_value(results[1]) == 30.0f);
    CHECK(result_value(results[2]) == 10.0f);
    CHECK(sched.queue_size() == 0);
}

// collect() must return once completions land — even though the work started
// after the collect() call began. Before the D6 fix, cv_ was only notified on
// submit, so collect() slept out its timeout and returned empty (and a
// follow-up collect() blocked indefinitely).
TEST(batching_collect_waits_for_background_completion) {
    auto alloc = std::make_shared<CpuMemoryAllocator>();
    ContinuousBatchScheduler sched(2);

    sched.submit(make_req(1, 0, 1.0f, alloc));
    sched.submit(make_req(2, 0, 2.0f, alloc));

    std::thread worker([&sched]() {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        sched.process();
    });

    auto t0 = std::chrono::steady_clock::now();
    auto results = sched.collect(3000);
    auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();
    worker.join();

    CHECK(results.size() == 2);
    // The completion notify should wake collect() well before the 3 s timeout.
    CHECK(elapsed_ms < 2000);
    // A second collect() after the queue is empty must also return promptly
    // (predicate wait times out instead of blocking on a dead notification).
    auto t1 = std::chrono::steady_clock::now();
    auto empty = sched.collect(200);
    auto elapsed2_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t1).count();
    CHECK(empty.empty());
    CHECK(elapsed2_ms >= 150 && elapsed2_ms < 2000);
}

TEST_MAIN();
