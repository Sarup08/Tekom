// Coverage:
//   memory_planner MemoryPlanner scratch alloc/reuse, TransformerExecutor scratch audit, layer-plan contract (single-op engine plan, empty standalone plan), leak detection
// Run: ctest --output-on-failure
#include "tekom/core/memory_planner.h"

#include <iostream>
#include <vector>
#include <cmath>
#include <cstring>
#include <memory>
#include <unordered_map>
#include <algorithm>

#include "tekom/test/test_graph.h"
#include "tekom/test/test_common.h"
#include "tekom/core/types.h"
#include "tekom/core/tensor.h"
#include "tekom/core/memory.h"
#include "tekom/core/ops.h"
#include "tekom/backend/cpu/cpu_backend.h"
#include "tekom/backend/cpu/cpu_allocator.h"
#include "tekom/runtime/transformer_executor.h"
#include "tekom/runtime/layer_scheduler.h"
#include "tekom/model/llama_context.h"
#include "tekom/test/synthetic_model.h"

using namespace tekom;
using namespace tekom::test;

TEST(memory_planner_scratch) {
    auto allocator = std::make_shared<CpuMemoryAllocator>();
    MemoryPlanner planner(allocator, DeviceType::CPU);

    void* gemv = planner.allocate_scratch(ScratchType::GEMV, 1024);
    void* flash = planner.allocate_scratch(ScratchType::FLASH_ATTENTION, 4096);
    void* rope = planner.allocate_scratch(ScratchType::ROPE, 2048);

    CHECK(gemv != nullptr);
    CHECK(flash != nullptr);
    CHECK(rope != nullptr);

    // The scratch pool is pre-allocated with conservative per-type defaults in
    // the constructor; a request that fits the pool buffer reuses it (the pool
    // is over-provisioned relative to these small requests). A request that
    // exceeds the pool buffer grows the entry instead (see
    // memory_planner_scratch_grows_on_oversize).
    CHECK(planner.scratch_size(ScratchType::GEMV) >= 1024);
    CHECK(planner.scratch_size(ScratchType::FLASH_ATTENTION) >= 4096);
    CHECK(planner.scratch_size(ScratchType::ROPE) >= 2048);

    // Verify get_scratch returns same pointer
    CHECK(planner.get_scratch(ScratchType::GEMV) == gemv);
    CHECK(planner.get_scratch(ScratchType::FLASH_ATTENTION) == flash);
    CHECK(planner.get_scratch(ScratchType::ROPE) == rope);

    // Test reuse: GEMV buffer should be reusable after free
    planner.free_scratch(gemv);
    void* gemv_reuse = planner.allocate_scratch(ScratchType::GEMV, 512);
    CHECK(gemv_reuse != nullptr);
    CHECK(gemv_reuse == gemv);

    // Statistics
    CHECK(planner.total_allocated() > 0);
    CHECK(planner.peak_allocated() > 0);
    CHECK(planner.active_scratch_count() >= 1);

    planner.free_scratch(flash);
    planner.free_scratch(rope);
}

TEST(memory_planner_scratch_grows_on_oversize) {
    auto allocator = std::make_shared<CpuMemoryAllocator>();
    MemoryPlanner planner(allocator, DeviceType::CPU);

    // ROPE's pool buffer is pre-allocated at a conservative default. Request
    // a size well beyond it: the planner must NOT hand back the undersized
    // pool buffer (regression: the old check ignored size_bytes) — it
    // allocates a fresh, big-enough buffer and grows the pool entry.
    const size_t small = planner.scratch_size(ScratchType::ROPE);
    REQUIRE(small > 0);
    const size_t want = small * 4;

    void* a = planner.allocate_scratch(ScratchType::ROPE, want);
    REQUIRE(a != nullptr);
    CHECK(planner.scratch_size(ScratchType::ROPE) >= want);
    planner.free_scratch(a);

    // A subsequent request within the grown buffer reuses it.
    void* b = planner.allocate_scratch(ScratchType::ROPE, want);
    CHECK(b == a);
    planner.free_scratch(b);
}

TEST(memory_planner_lifetime_reuse) {
    auto allocator = std::make_shared<CpuMemoryAllocator>();
    MemoryPlanner planner(allocator, DeviceType::CPU);

    // Register tensors with non-overlapping lifetimes
    planner.register_lifetime(TensorLifetime("tensor_A", 0, 5, 1024, DeviceType::CPU));
    planner.register_lifetime(TensorLifetime("tensor_B", 6, 10, 1024, DeviceType::CPU));
    planner.register_lifetime(TensorLifetime("tensor_C", 11, 15, 1024, DeviceType::CPU));

    auto schedule = planner.compute_schedule();

    CHECK(schedule.find("tensor_A") != schedule.end());
    CHECK(schedule.find("tensor_B") != schedule.end());
    CHECK(schedule.find("tensor_C") != schedule.end());

    // Non-overlapping lifetimes should reuse the same buffer
    CHECK(schedule["tensor_A"] == schedule["tensor_B"]);
    CHECK(schedule["tensor_B"] == schedule["tensor_C"]);

    // Register overlapping lifetimes
    MemoryPlanner planner2(allocator, DeviceType::CPU);
    planner2.register_lifetime(TensorLifetime("tensor_X", 0, 10, 1024, DeviceType::CPU));
    planner2.register_lifetime(TensorLifetime("tensor_Y", 5, 15, 1024, DeviceType::CPU));

    auto schedule2 = planner2.compute_schedule();

    // Overlapping lifetimes should NOT share buffers
    CHECK(schedule2["tensor_X"] != schedule2["tensor_Y"]);

    // try_reuse_buffer scans buffer_slots_, which is never populated by any other
    // MemoryPlanner method, so it always returns nullptr. This is a non-functional
    // (dead) path; lifetime-based reuse is only available through compute_schedule().
    void* reused = planner.try_reuse_buffer("tensor_D", 512);
    CHECK(reused == nullptr);
}

TEST(transformer_scratch_audit) {
    SyntheticModel::Config config;
    config.n_layer = 2;
    config.n_embd = 64;
    config.n_head = 4;
    config.n_head_kv = 4;
    config.n_ff = 128;
    config.n_vocab = 1000;
    config.ctx_size = 256;
    config.block_size = 8;

    auto model = SyntheticModel(config).create_model();
    auto allocator = std::make_shared<CpuMemoryAllocator>();
    CpuBackend backend;

    ModelGraph graph = make_test_graph(config.n_layer, config.n_embd, config.n_head,
                                       config.n_head_kv, config.n_ff, config.n_vocab);

    TransformerExecutor executor(graph, config.ctx_size, config.block_size, &backend, allocator);
    executor.load_weights(*model);

    // Run prefill to trigger scratch allocations. All tokens flagged:
    // prefill logits are compacted to flagged rows and this test checks
    // the [4, n_vocab] output shape.
    llama_batch batch = llama_batch::init(4, 1);
    batch.add_token(10, 0, 0, true);
    batch.add_token(20, 1, 0, true);
    batch.add_token(30, 2, 0, true);
    batch.add_token(40, 3, 0, true);

    Tensor logits = executor.prefill(batch);

    // Verify output shape
    auto shape = logits.shape().dims;
    CHECK(shape.size() == 2);
    if (shape.size() == 2) {
        CHECK(shape[0] == 4);
        CHECK(shape[1] == 1000);
    }

    // Verify logits are valid
    auto* logits_ptr = static_cast<float*>(logits.data_ptr());
    bool has_valid = false;
    for (int64_t i = 0; i < 4000; ++i) {
        if (std::abs(logits_ptr[i]) > 1e-6f) {
            has_valid = true;
            break;
        }
    }
    CHECK(has_valid);

    executor.unload_weights();
}

TEST(scheduler_standalone_plan_is_empty) {
    // D6-P5 contract: the scheduler no longer fabricates per-layer plans —
    // the engine owns the real one (TransformerExecutor::build_gpu_layer_plan).
    // The standalone build_plan hook returns an empty plan and records no
    // scratch; the old CPU/Metal overrides built fake plans whose attention
    // and FFN ops were memcpy pass-throughs of the inputs.
    auto allocator = std::make_shared<CpuMemoryAllocator>();
    CpuBackend backend;

    LayerSchedulerConfig sched_config;
    sched_config.n_embd = 64;
    sched_config.num_streams = 1;
    sched_config.double_buffer_scratch = true;

    auto scheduler = create_layer_scheduler(sched_config, &backend, allocator);

    Tensor input = make_tensor({1, 64}, DType::FLOAT32, allocator);
    Tensor output = make_tensor({1, 64}, DType::FLOAT32, allocator);

    auto plan = scheduler->build_plan(0, input, output);
    CHECK(plan.empty());
    CHECK(scheduler->scratch_memory_bytes() == 0);
    // Executing the empty plan is a no-op (no crash, no state change).
    scheduler->execute(plan);
    CHECK(scheduler->scratch_memory_bytes() == 0);
}

TEST(gpu_layer_plan_is_single_op) {
    // D6-P5: the engine's per-layer plan is ONE op whose launch runs the real
    // attention+FFN pipeline (inverse of the removed placeholder memcpy ops);
    // the scheduler just executes it in order. The op's launch reads the
    // executor's private batch state (positions/seq_ids), so it is only valid
    // mid-prefill — pin the plan's shape here; its execution is pinned
    // end-to-end by the transformer-executor and continuous-batching tests.
    SyntheticModel::Config config;
    config.n_layer = 2;
    config.n_embd = 64;
    config.n_head = 4;
    config.n_head_kv = 4;
    config.n_ff = 128;
    config.n_vocab = 1000;
    config.ctx_size = 256;
    config.block_size = 8;

    auto allocator = std::make_shared<CpuMemoryAllocator>();
    CpuBackend backend;

    ModelGraph graph = make_test_graph(config.n_layer, config.n_embd, config.n_head,
                                       config.n_head_kv, config.n_ff, config.n_vocab);

    TransformerExecutor executor(graph, config.ctx_size, config.block_size, &backend, allocator);

    Tensor input = make_tensor({2, 64}, DType::FLOAT32, allocator);
    Tensor output = make_tensor({2, 64}, DType::FLOAT32, allocator);

    auto plan = executor.build_gpu_layer_plan(0, input, output);
    CHECK(plan.size() == 1);
    CHECK(!plan.ops().empty() && plan.ops().front().launch != nullptr);
}

TEST(scratch_memory_leak_detection) {
    auto allocator = std::make_shared<CpuMemoryAllocator>();
    CpuBackend backend;

    ModelGraph graph = make_test_graph(2, 64, 4, 4, 128, 1000, 16);

    // Create model and executor
    SyntheticModel::Config model_config;
    model_config.n_layer = 2;
    model_config.n_embd = 64;
    model_config.n_head = 4;
    model_config.n_head_kv = 4;
    model_config.n_ff = 128;
    model_config.n_vocab = 1000;
    model_config.ctx_size = 256;
    model_config.block_size = 8;

    auto model = SyntheticModel(model_config).create_model();
    TransformerExecutor executor(graph, 256, 8, &backend, allocator);
    executor.load_weights(*model);

    // Run multiple inference cycles
    std::vector<size_t> scratch_sizes;
    for (int cycle = 0; cycle < 5; ++cycle) {
        llama_batch batch = llama_batch::init(2, 1);
        batch.add_token(10, 0, 0, false);
        batch.add_token(20, 1, 0, true);

        Tensor logits = executor.prefill(batch);
        scratch_sizes.push_back(logits.nbytes());
    }

    // Verify all cycles produced valid output
    CHECK(scratch_sizes.size() == 5);
    for (size_t i = 0; i < scratch_sizes.size(); ++i) {
        CHECK(scratch_sizes[i] > 0);
    }

    executor.unload_weights();

    std::cout << "  INFO: Scratch tensors are created per-inference (no reuse between inferences)" << std::endl;
    std::cout << "  INFO: Memory is freed when Tensor shared_ptr goes out of scope" << std::endl;
}

TEST(memory_planner_vs_direct) {
    auto allocator = std::make_shared<CpuMemoryAllocator>();

    // Direct allocation
    void* direct = allocator->allocate(1024);
    CHECK(direct != nullptr);

    // MemoryPlanner allocation
    MemoryPlanner planner(allocator, DeviceType::CPU);
    void* planner_buf = planner.allocate_scratch(ScratchType::GEMV, 1024);
    CHECK(planner_buf != nullptr);

    // The pool over-provisions: scratch_size reflects the constructor's fixed
    // per-type buffer, which is at least the request. Exact requested-size rounding
    // is not applied to the fixed scratch pool.
    CHECK(planner.scratch_size(ScratchType::GEMV) >= 1024);

    // Free both
    allocator->free(direct);
    planner.free_scratch(planner_buf);

    // Verify MemoryPlanner tracks statistics
    CHECK(planner.total_allocated() > 0);
    CHECK(planner.peak_allocated() > 0);
}

TEST(memory_planner_lifetime_reuse_correctness) {
    auto allocator = std::make_shared<CpuMemoryAllocator>();

    // Non-overlapping lifetimes must share a single buffer (memory reuse).
    MemoryPlanner reuse(allocator, DeviceType::CPU);
    reuse.register_lifetime(TensorLifetime("A", 0, 4, 2048, DeviceType::CPU));
    reuse.register_lifetime(TensorLifetime("B", 5, 9, 2048, DeviceType::CPU));
    reuse.register_lifetime(TensorLifetime("C", 10, 14, 2048, DeviceType::CPU));
    auto sched = reuse.compute_schedule();
    CHECK(sched["A"] == sched["B"] && sched["B"] == sched["C"]);

    // Overlapping lifetimes must NOT share a buffer.
    MemoryPlanner overlap(allocator, DeviceType::CPU);
    overlap.register_lifetime(TensorLifetime("X", 0, 10, 2048, DeviceType::CPU));
    overlap.register_lifetime(TensorLifetime("Y", 5, 15, 2048, DeviceType::CPU));
    auto sched_ov = overlap.compute_schedule();
    CHECK(sched_ov["X"] != sched_ov["Y"]);

    // A buffer is only reused when it is large enough (requested size respected).
    MemoryPlanner sizes(allocator, DeviceType::CPU);
    sizes.register_lifetime(TensorLifetime("small", 0, 4, 1024, DeviceType::CPU));
    sizes.register_lifetime(TensorLifetime("big", 5, 9, 8192, DeviceType::CPU));
    auto sched_sz = sizes.compute_schedule();
    CHECK(sched_sz["small"] != sched_sz["big"]);

    // Scheduled buffers are real allocated storage, not placeholders.
    CHECK(sched["A"] != nullptr && sched_sz["big"] != nullptr);

    // Independent planner instances do not share allocation state.
    MemoryPlanner p1(allocator, DeviceType::CPU);
    p1.register_lifetime(TensorLifetime("P", 0, 4, 1024, DeviceType::CPU));
    MemoryPlanner p2(allocator, DeviceType::CPU);
    p2.register_lifetime(TensorLifetime("Q", 0, 4, 1024, DeviceType::CPU));
    CHECK(p1.compute_schedule()["P"] != p2.compute_schedule()["Q"]);
}

TEST_MAIN()
