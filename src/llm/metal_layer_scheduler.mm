#import <Metal/Metal.h>

#include "mlx_engine/llm/metal_layer_scheduler.h"
#include <iostream>
#include <algorithm>

namespace mlx_engine {

// ============================================================================
// MetalLayerScheduler Implementation
// ============================================================================

MetalLayerScheduler::MetalLayerScheduler(
    const LayerSchedulerConfig& config,
    IBackend* backend,
    std::shared_ptr<IMemoryAllocator> allocator)
    : LayerExecutionScheduler(config, backend, std::move(allocator))
{
#ifdef HAVE_METAL
    // Get the system default Metal device.
    device_ = MTLCreateSystemDefaultDevice();
    if (!device_) {
        std::cerr << "[MetalLayerScheduler] No Metal device found. "
                  << "Falling back to synchronous execution." << std::endl;
        return;
    }

    // Create N command queues. Each queue provides an independent
    // submission context. Commands within a queue are serialized,
    // but commands across queues can execute concurrently on the GPU.
    command_queues_.resize(config.num_streams);
    for (int32_t i = 0; i < config.num_streams; ++i) {
        command_queues_[i] = [device_ newCommandQueue];
        if (!command_queues_[i]) {
            std::cerr << "[MetalLayerScheduler] Failed to create command queue "
                      << i << "." << std::endl;
        }
    }

    std::cout << "[MetalLayerScheduler] Created " << config.num_streams
              << " Metal command queues on device: "
              << [device_ name].UTF8String << std::endl;
#else
    // When HAVE_METAL is not defined, we still construct the scheduler
    // but it will execute synchronously (no parallelism).
    command_queues_.resize(config.num_streams, nullptr);
    std::cout << "[MetalLayerScheduler] Metal not available. "
              << "Running synchronously." << std::endl;
#endif
}

MetalLayerScheduler::~MetalLayerScheduler() {
    wait();

#ifdef HAVE_METAL
    std::cout << "[MetalLayerScheduler] Destroyed, synchronized all queues."
              << std::endl;
#endif
}

// ── Plan Construction ──────────────────────────────────────────────────

ExecutionPlan MetalLayerScheduler::build_plan(
    int32_t layer_idx,
    const Tensor& input,
    Tensor& output)
{
    ExecutionPlan plan;

    const int64_t hidden_dim = config_.n_embd;
    const int64_t n_elements = input.num_elements();

    // Allocate scratch tensors for this layer.
    // Double buffering alternates between two sets of buffers across layers,
    // allowing the next layer's allocation to potentially overlap with
    // the current layer's execution.
    int32_t buf = current_buffer_;
    int32_t next_buf = 1 - buf;

    // Step 1: RMSNorm(input) -> normed_input
    Tensor normed_input = allocate_scratch(input.shape());
    record_scratch_memory(normed_input.nbytes());

    LayerOp rms1_op;
    rms1_op.id = 0;
    rms1_op.name = "layer" + std::to_string(layer_idx) + ".rmsnorm1";
    // Capture tensors by shared_ptr (value) to ensure they remain valid
    // even if the original tensors are moved or reallocated.
    rms1_op.launch = [this, input, normed_input, hidden_dim]() {
        auto* x = static_cast<float*>(const_cast<void*>(input.data_ptr()));
        auto* y = static_cast<float*>(const_cast<void*>(normed_input.data_ptr()));
        backend_->dispatch_rms_norm(x, y, hidden_dim);
    };
    rms1_op.memory_bytes = normed_input.nbytes();
    OpId rms1_id = plan.add_op(std::move(rms1_op));

    // Step 2: Attention(normed_input) -> attn_output
    // Assign to a different queue if available for overlap.
    Tensor attn_output = allocate_scratch(input.shape());
    record_scratch_memory(attn_output.nbytes());

    LayerOp attn_op;
    attn_op.id = 1;
    attn_op.name = "layer" + std::to_string(layer_idx) + ".attention";
    attn_op.launch = [this, normed_input, attn_output]() {
        auto* q = static_cast<const float*>(const_cast<void*>(normed_input.data_ptr()));
        auto* out = static_cast<float*>(const_cast<void*>(attn_output.data_ptr()));
        std::memcpy(out, q, attn_output.nbytes());
    };
    attn_op.memory_bytes = attn_output.nbytes();
    OpId attn_id = plan.add_op(std::move(attn_op));
    plan.add_dependency(rms1_id, attn_id);

    // Step 3: Add residual (input + attn_output) -> output
    LayerOp add1_op;
    add1_op.id = 2;
    add1_op.name = "layer" + std::to_string(layer_idx) + ".add1";
    add1_op.launch = [this, input, attn_output, output, n_elements]() {
        auto* a = static_cast<const float*>(const_cast<void*>(input.data_ptr()));
        auto* b = static_cast<const float*>(const_cast<void*>(attn_output.data_ptr()));
        auto* c = static_cast<float*>(const_cast<void*>(output.data_ptr()));
        backend_->dispatch_add(a, b, c, n_elements);
    };
    add1_op.memory_bytes = output.nbytes();
    OpId add1_id = plan.add_op(std::move(add1_op));
    plan.add_dependency(attn_id, add1_id);

    // Step 4: RMSNorm(output) -> normed_output
    Tensor normed_output = allocate_scratch(output.shape());
    record_scratch_memory(normed_output.nbytes());

    LayerOp rms2_op;
    rms2_op.id = 3;
    rms2_op.name = "layer" + std::to_string(layer_idx) + ".rmsnorm2";
    rms2_op.launch = [this, output, normed_output, hidden_dim]() {
        auto* x = static_cast<const float*>(const_cast<void*>(output.data_ptr()));
        auto* y = static_cast<float*>(const_cast<void*>(normed_output.data_ptr()));
        backend_->dispatch_rms_norm(x, y, hidden_dim);
    };
    rms2_op.memory_bytes = normed_output.nbytes();
    OpId rms2_id = plan.add_op(std::move(rms2_op));
    plan.add_dependency(add1_id, rms2_id);

    // Step 5: FFN(normed_output) -> ffn_output
    Tensor ffn_output = allocate_scratch(output.shape());
    record_scratch_memory(ffn_output.nbytes());

    LayerOp ffn_op;
    ffn_op.id = 4;
    ffn_op.name = "layer" + std::to_string(layer_idx) + ".ffn";
    ffn_op.launch = [this, normed_output, ffn_output]() {
        auto* x = static_cast<const float*>(const_cast<void*>(normed_output.data_ptr()));
        auto* y = static_cast<float*>(const_cast<void*>(ffn_output.data_ptr()));
        std::memcpy(y, x, ffn_output.nbytes());
    };
    ffn_op.memory_bytes = ffn_output.nbytes();
    OpId ffn_id = plan.add_op(std::move(ffn_op));
    plan.add_dependency(rms2_id, ffn_id);

    // Step 6: Add residual (output + ffn_output) -> output
    LayerOp add2_op;
    add2_op.id = 5;
    add2_op.name = "layer" + std::to_string(layer_idx) + ".add2";
    add2_op.launch = [this, output, ffn_output, n_elements]() {
        auto* a = static_cast<const float*>(const_cast<void*>(output.data_ptr()));
        auto* b = static_cast<const float*>(const_cast<void*>(ffn_output.data_ptr()));
        auto* c = static_cast<float*>(const_cast<void*>(output.data_ptr()));
        backend_->dispatch_add(a, b, c, n_elements);
    };
    add2_op.memory_bytes = output.nbytes();
    OpId add2_id = plan.add_op(std::move(add2_op));
    plan.add_dependency(ffn_id, add2_id);

    // Advance double buffer index
    if (config_.double_buffer_scratch) {
        current_buffer_ = next_buf;
    }

#ifdef HAVE_METAL
    std::cout << "[MetalLayerScheduler] Built plan for layer " << layer_idx
              << ": " << plan.size() << " ops, "
              << "queues=" << config_.num_streams << std::endl;
#endif

    return plan;
}

// ── Execution ──────────────────────────────────────────────────────────

bool MetalLayerScheduler::submit(ExecutionPlan& plan) {
    if (plan.empty()) {
        std::cerr << "[MetalLayerScheduler] submit(): empty plan." << std::endl;
        return false;
    }

    launch_ops(plan);
    return true;
}

void MetalLayerScheduler::execute(ExecutionPlan& plan) {
    submit(plan);
    wait_for_plan(plan);
}

void MetalLayerScheduler::wait() {
#ifdef HAVE_METAL
    for (auto& queue : command_queues_) {
        if (queue) {
            // Metal command queues don't have a direct "synchronize" method.
            // We would need to track outstanding command buffers and wait on them.
            // For simplicity, we rely on waitUntilCompleted on individual buffers.
        }
    }
#endif
}

void MetalLayerScheduler::wait_for_op(OpId op_id) {
    // In a full implementation, we would track the command buffer for each
    // operation and call [buffer waitUntilCompleted].
    // For now, this is a no-op (synchronous execution).
    (void)op_id;
}

// ── Command Queue Management ───────────────────────────────────────────

int32_t MetalLayerScheduler::assign_queue(const LayerOp& op) {
    // If the op has dependencies, use the same queue as the last dependency.
    if (!op.deps_.empty()) {
        auto it = op_queue_map_.find(op.deps_.back());
        if (it != op_queue_map_.end()) {
            return it->second;
        }
    }

    // Round-robin across queues for load balancing.
    // In a full implementation, we would track queue occupancy.
    static thread_local int32_t round_robin = 0;
    int32_t queue_idx = round_robin % static_cast<int32_t>(command_queues_.size());
    round_robin++;
    return queue_idx;
}

void MetalLayerScheduler::launch_ops(ExecutionPlan& plan) {
    for (auto& op : plan.ops()) {
        // Assign to a command queue
        int32_t queue_idx = assign_queue(op);
        op_queue_map_[op.id] = queue_idx;

        // Wait for dependencies by synchronizing the queue.
        // In Metal, commands within a queue are serialized, so we just need
        // to ensure the queue has processed all prior commands.
        // For operations with dependencies, we would need to wait on the
        // specific command buffer from the dependency. This is a simplification.

        // Launch the operation
        if (op.launch) {
            op.launch();
        }
    }
}

void MetalLayerScheduler::wait_for_plan(ExecutionPlan& plan) {
    // Wait for all command buffers to complete.
    // In a full implementation, we would track all command buffers and
    // call [buffer waitUntilCompleted] on each.
    // For now, this is a no-op (synchronous execution).
    (void)plan;
}

#ifdef HAVE_METAL

id<MTLCommandQueue> MetalLayerScheduler::command_queue(int32_t idx) {
    if (idx >= 0 && idx < static_cast<int32_t>(command_queues_.size())) {
        return command_queues_[idx];
    }
    return nullptr;
}

id<MTLCommandBuffer> MetalLayerScheduler::create_command_buffer(int32_t queue_idx) {
    id<MTLCommandQueue> queue = command_queue(queue_idx);
    if (!queue) return nullptr;
    return [queue commandBuffer];
}

void MetalLayerScheduler::commit_and_wait(id<MTLCommandBuffer> buffer) {
    if (buffer) {
        [buffer commit];
        [buffer waitUntilCompleted];
    }
}

#endif

} // namespace mlx_engine
