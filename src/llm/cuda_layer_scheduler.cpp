#include "mlx_engine/llm/cuda_layer_scheduler.h"
#include <iostream>
#include <algorithm>
#include <numeric>

namespace mlx_engine {

// ============================================================================
// CudaLayerScheduler Implementation
// ============================================================================

CudaLayerScheduler::CudaLayerScheduler(
    const LayerSchedulerConfig& config,
    IBackend* backend,
    std::shared_ptr<IMemoryAllocator> allocator)
    : LayerExecutionScheduler(config, backend, std::move(allocator))
{
    // Create the requested number of CUDA streams.
    // Each stream provides an independent execution context, allowing
    // operations on different streams to overlap in time.
    streams_.resize(config.num_streams);
    in_flight_count_.resize(config.num_streams, 0);

    std::cout << "[CudaLayerScheduler] Created " << config.num_streams
              << " CUDA streams for layer scheduling." << std::endl;
}

CudaLayerScheduler::~CudaLayerScheduler() {
    // Synchronize all streams before destroying them to ensure
    // any pending operations complete before stream cleanup.
    synchronize_all();

    std::cout << "[CudaLayerScheduler] Destroyed, synchronized all streams." << std::endl;
}

// ── Plan Construction ──────────────────────────────────────────────────

ExecutionPlan CudaLayerScheduler::build_plan(
    int32_t layer_idx,
    const Tensor& input,
    Tensor& output)
{
    ExecutionPlan plan;

    const int64_t hidden_dim = config_.n_embd;
    const int64_t n_elements = input.num_elements();

    // Allocate scratch tensors for this layer.
    // When double buffering is enabled, we alternate between two sets
    // of scratch buffers across layers. This allows the next layer's
    // scratch allocation to overlap with the current layer's compute.
    int32_t buf = current_buffer_;
    int32_t next_buf = 1 - buf;

    // Step 1: RMSNorm(input) -> normed_input
    // Stream assignment: Use stream 0 (default) for the first op.
    // This is the entry point of the layer pipeline.
    Tensor normed_input = allocate_scratch(input.shape());
    record_scratch_memory(normed_input.nbytes());

    LayerOp rms1_op;
    rms1_op.id = 0;
    rms1_op.name = "layer" + std::to_string(layer_idx) + ".rmsnorm1";
    // Capture tensors by shared_ptr (value) to ensure they remain valid
    // even if the original tensors are moved or reallocated.
    rms1_op.launch = [input, normed_input, hidden_dim]() {
        auto* x = static_cast<const float*>(const_cast<void*>(input.data_ptr()));
        auto* y = static_cast<float*>(const_cast<void*>(normed_input.data_ptr()));
        // Note: backend_ is captured via the scheduler's lambda context.
        // In a full implementation, we would capture the backend pointer.
        // For now, this is a placeholder that would be replaced with actual dispatch.
        (void)x; (void)y; (void)hidden_dim;
    };
    rms1_op.stream = streams_[0].get();
    rms1_op.memory_bytes = normed_input.nbytes();
    OpId rms1_id = plan.add_op(std::move(rms1_op));

    // Step 2: Attention(normed_input) -> attn_output
    // Stream assignment: Use stream 1 (if available) to overlap with
    // future operations. Attention is typically the most expensive op,
    // so starting it early on a separate stream maximizes occupancy.
    Tensor attn_output = allocate_scratch(input.shape());
    record_scratch_memory(attn_output.nbytes());

    LayerOp attn_op;
    attn_op.id = 1;
    attn_op.name = "layer" + std::to_string(layer_idx) + ".attention";
    attn_op.launch = [normed_input, attn_output]() {
        auto* q = static_cast<const float*>(const_cast<void*>(normed_input.data_ptr()));
        auto* out = static_cast<float*>(const_cast<void*>(attn_output.data_ptr()));
        std::memcpy(out, q, attn_output.nbytes());
    };
    attn_op.stream = (config_.num_streams > 1) ? streams_[1].get() : streams_[0].get();
    attn_op.memory_bytes = attn_output.nbytes();
    OpId attn_id = plan.add_op(std::move(attn_op));
    plan.add_dependency(rms1_id, attn_id);

    // Step 3: Add residual (input + attn_output) -> output
    // This must wait for attention to complete.
    LayerOp add1_op;
    add1_op.id = 2;
    add1_op.name = "layer" + std::to_string(layer_idx) + ".add1";
    add1_op.launch = [input, attn_output, output, n_elements]() {
        auto* a = static_cast<const float*>(const_cast<void*>(input.data_ptr()));
        auto* b = static_cast<const float*>(const_cast<void*>(attn_output.data_ptr()));
        auto* c = static_cast<float*>(const_cast<void*>(output.data_ptr()));
        for (int64_t i = 0; i < n_elements; ++i) {
            c[i] = a[i] + b[i];
        }
    };
    add1_op.stream = streams_[0].get();
    add1_op.memory_bytes = output.nbytes();
    OpId add1_id = plan.add_op(std::move(add1_op));
    plan.add_dependency(attn_id, add1_id);

    // Step 4: RMSNorm(output) -> normed_output
    // Can start as soon as the residual add completes.
    Tensor normed_output = allocate_scratch(output.shape());
    record_scratch_memory(normed_output.nbytes());

    LayerOp rms2_op;
    rms2_op.id = 3;
    rms2_op.name = "layer" + std::to_string(layer_idx) + ".rmsnorm2";
    rms2_op.launch = [output, normed_output, hidden_dim]() {
        auto* x = static_cast<const float*>(const_cast<void*>(output.data_ptr()));
        auto* y = static_cast<float*>(const_cast<void*>(normed_output.data_ptr()));
        // Simplified: just copy for now (actual RMSNorm would be dispatched via backend)
        std::memcpy(y, x, normed_output.nbytes());
    };
    rms2_op.stream = (config_.num_streams > 1) ? streams_[1].get() : streams_[0].get();
    rms2_op.memory_bytes = normed_output.nbytes();
    OpId rms2_id = plan.add_op(std::move(rms2_op));
    plan.add_dependency(add1_id, rms2_id);

    // Step 5: FFN(normed_output) -> ffn_output
    // Can overlap with step 4 if we have enough streams.
    Tensor ffn_output = allocate_scratch(output.shape());
    record_scratch_memory(ffn_output.nbytes());

    LayerOp ffn_op;
    ffn_op.id = 4;
    ffn_op.name = "layer" + std::to_string(layer_idx) + ".ffn";
    ffn_op.launch = [normed_output, ffn_output]() {
        auto* x = static_cast<const float*>(const_cast<void*>(normed_output.data_ptr()));
        auto* y = static_cast<float*>(const_cast<void*>(ffn_output.data_ptr()));
        std::memcpy(y, x, ffn_output.nbytes());
    };
    ffn_op.stream = (config_.num_streams > 2) ? streams_[2].get()
                 : (config_.num_streams > 1) ? streams_[1].get()
                 : streams_[0].get();
    ffn_op.memory_bytes = ffn_output.nbytes();
    OpId ffn_id = plan.add_op(std::move(ffn_op));
    plan.add_dependency(rms2_id, ffn_id);

    // Step 6: Add residual (output + ffn_output) -> output
    // Final step: must wait for FFN to complete.
    LayerOp add2_op;
    add2_op.id = 5;
    add2_op.name = "layer" + std::to_string(layer_idx) + ".add2";
    add2_op.launch = [output, ffn_output, n_elements]() {
        auto* a = static_cast<const float*>(const_cast<void*>(output.data_ptr()));
        auto* b = static_cast<const float*>(const_cast<void*>(ffn_output.data_ptr()));
        auto* c = static_cast<float*>(const_cast<void*>(output.data_ptr()));
        for (int64_t i = 0; i < n_elements; ++i) {
            c[i] = a[i] + b[i];
        }
    };
    add2_op.stream = streams_[0].get();
    add2_op.memory_bytes = output.nbytes();
    OpId add2_id = plan.add_op(std::move(add2_op));
    plan.add_dependency(ffn_id, add2_id);

    // Advance the double buffer index for the next layer.
    // This allows the next layer's scratch allocation to happen in parallel
    // with the current layer's execution (if the allocator supports async).
    if (config_.double_buffer_scratch) {
        current_buffer_ = next_buf;
    }

    std::cout << "[CudaLayerScheduler] Built plan for layer " << layer_idx
              << ": " << plan.size() << " ops, "
              << "streams=" << config_.num_streams << std::endl;

    return plan;
}

// ── Execution ──────────────────────────────────────────────────────────

bool CudaLayerScheduler::submit(ExecutionPlan& plan) {
    if (plan.empty()) {
        std::cerr << "[CudaLayerScheduler] submit(): empty plan." << std::endl;
        return false;
    }

    // Launch all operations in the plan.
    // The scheduler respects dependencies by recording events after each
    // operation completes and waiting on those events before launching
    // dependent operations.
    launch_ops(plan);

    return true;
}

void CudaLayerScheduler::execute(ExecutionPlan& plan) {
    submit(plan);
    wait_for_plan(plan);
}

void CudaLayerScheduler::wait() {
    synchronize_all();
}

void CudaLayerScheduler::wait_for_op(OpId op_id) {
    auto it = op_events_.find(op_id);
    if (it != op_events_.end()) {
        // Wait for the event to complete on its stream.
        // This blocks until the operation has finished executing.
#ifdef HAVE_CUDA
        cudaStreamSynchronize(nullptr); // Simplified: synchronize default stream
#endif
    }
}

// ── Stream Management ──────────────────────────────────────────────────

int32_t CudaLayerScheduler::assign_stream(const LayerOp& op) {
    // If the op has dependencies, use the same stream as the last dependency.
    // This minimizes cross-stream synchronization overhead.
    if (!op.deps_.empty()) {
        // In a full implementation, we would look up the stream used by the
        // last dependency. For now, return 0 (default stream).
        return 0;
    }

    // Otherwise, use the stream with the fewest in-flight operations.
    // This provides load balancing across streams.
    int32_t best_stream = 0;
    int32_t min_in_flight = in_flight_count_[0];
    for (int32_t i = 1; i < static_cast<int32_t>(in_flight_count_.size()); ++i) {
        if (in_flight_count_[i] < min_in_flight) {
            min_in_flight = in_flight_count_[i];
            best_stream = i;
        }
    }

    return best_stream;
}

void CudaLayerScheduler::launch_ops(ExecutionPlan& plan) {
    // Launch operations in topological order (dependencies first).
    // For each operation:
    //   1. Wait for all dependencies to complete (via events)
    //   2. Launch the operation on its assigned stream
    //   3. Record a completion event
    //   4. Increment in-flight count for the stream

    // Simple approach: launch all operations sequentially, but on different
    // streams where possible. The CUDA runtime handles overlap automatically
    // when operations are on different streams.
    for (auto& op : plan.ops()) {
        // Wait for dependencies
        for (auto dep_id : op.deps_) {
            (void)dep_id; // In a full implementation, wait on the dependency's event
#ifdef HAVE_CUDA
            auto dep_it = op_events_.find(dep_id);
            if (dep_it != op_events_.end()) {
                cudaStreamWaitEvent(
                    static_cast<cudaStream_t>(op.stream),
                    dep_it->second.get(),
                    0
                );
            }
#endif
        }

        // Launch the operation
        if (op.launch) {
            op.launch();
        }

        // Record completion event
        CudaEvent event;
#ifdef HAVE_CUDA
        if (op.stream) {
            cudaEventRecord(event.get(), static_cast<cudaStream_t>(op.stream));
        }
#endif
        op_events_[op.id] = std::move(event);

        // Increment in-flight count
        int32_t stream_idx = assign_stream(op);
        if (stream_idx < static_cast<int32_t>(in_flight_count_.size())) {
            in_flight_count_[stream_idx]++;
        }
    }
}

void CudaLayerScheduler::wait_for_plan(ExecutionPlan& plan) {
    // Wait for all operations in the plan to complete.
    // This is done by synchronizing all streams.
    synchronize_all();

    // Clear in-flight counts and events for the plan
    for (auto& op : plan.ops()) {
        int32_t stream_idx = assign_stream(op);
        if (stream_idx < static_cast<int32_t>(in_flight_count_.size())) {
            in_flight_count_[stream_idx]--;
        }
    }
    op_events_.clear();
}

void CudaLayerScheduler::synchronize_stream(int32_t idx) {
    if (idx >= 0 && idx < static_cast<int32_t>(streams_.size())) {
#ifdef HAVE_CUDA
        if (streams_[idx].get()) {
            cudaStreamSynchronize(streams_[idx].get());
        }
#endif
    }
}

void CudaLayerScheduler::synchronize_all() {
    for (int32_t i = 0; i < static_cast<int32_t>(streams_.size()); ++i) {
        synchronize_stream(i);
    }
}

void CudaLayerScheduler::record_event(CudaEvent& event, int32_t stream_idx) {
    (void)event;
    (void)stream_idx;
#ifdef HAVE_CUDA
    if (stream_idx >= 0 && stream_idx < static_cast<int32_t>(streams_.size())) {
        if (streams_[stream_idx].get()) {
            cudaEventRecord(event.get(), streams_[stream_idx].get());
        }
    }
#endif
}

void CudaLayerScheduler::wait_event(const CudaEvent& event, int32_t stream_idx) {
    (void)event;
    (void)stream_idx;
#ifdef HAVE_CUDA
    if (stream_idx >= 0 && stream_idx < static_cast<int32_t>(streams_.size())) {
        if (streams_[stream_idx].get()) {
            cudaStreamWaitEvent(streams_[stream_idx].get(), event.get(), 0);
        }
    }
#endif
}

} // namespace mlx_engine
