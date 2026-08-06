#pragma once
// Metal headers are only included when HAVE_METAL is defined.
// This header is safe to include from C++ (.cpp) files because
// the Metal types are forward-declared when HAVE_METAL is off.
#ifdef HAVE_METAL
#include <Metal/Metal.h>
#endif
#include "mlx_engine/llm/layer_scheduler.h"

namespace mlx_engine {

// Forward declare Metal types to keep this header pure C++
class MetalCommandBuffer;

/**
 * @brief Metal-specific LayerExecutionScheduler.
 *
 * Features:
 *   - Multiple MTLCommandQueue instances for parallel command submission
 *   - MTLCommandBuffer-based synchronization (waitUntilCompleted)
 *   - Double buffering for scratch tensors
 *   - Pipeline overlap via concurrent command buffer execution
 *
 * Architecture:
 *   - Each "stream" is an MTLCommandQueue (Metal's abstraction for
 *     serialized command submission)
 *   - Each operation is an MTLCommandBuffer that encodes compute commands
 *   - Synchronization uses [commandBuffer waitUntilCompleted] or
 *     MTLCommandBufferCompletionHandler (not used here for simplicity)
 *
 * Metal's command queues are serialized within a queue but can execute
 * concurrently across queues. This scheduler creates N queues and
 * distributes operations across them for maximum parallelism.
 */
class MetalLayerScheduler : public LayerExecutionScheduler {
public:
    MetalLayerScheduler(
        const LayerSchedulerConfig& config,
        IBackend* backend,
        std::shared_ptr<IMemoryAllocator> allocator);

    ~MetalLayerScheduler() override;

    // ── Plan Construction ──────────────────────────────────────────────

    ExecutionPlan build_plan(
        int32_t layer_idx,
        const Tensor& input,
        Tensor& output) override;

    // ── Execution ──────────────────────────────────────────────────────

    bool submit(ExecutionPlan& plan) override;
    void execute(ExecutionPlan& plan) override;
    void wait() override;
    void wait_for_op(OpId op_id) override;

    // ── Command Queue Management ───────────────────────────────────────

    /**
     * @brief Get a specific command queue by index.
     */
#ifdef HAVE_METAL
    id<MTLCommandQueue> command_queue(int32_t idx);
#endif

    /**
     * @brief Create a new command buffer on a specific queue.
     */
#ifdef HAVE_METAL
    id<MTLCommandBuffer> create_command_buffer(int32_t queue_idx);
#endif

    /**
     * @brief Commit and wait for a command buffer to complete.
     */
#ifdef HAVE_METAL
    void commit_and_wait(id<MTLCommandBuffer> buffer);
#endif

private:
    /**
     * @brief Assign an operation to the best available command queue.
     *
     * Strategy: round-robin across queues for load balancing.
     * Operations with dependencies use the same queue as the last dependency.
     */
    int32_t assign_queue(const LayerOp& op);

    /**
     * @brief Launch all operations in the plan on their assigned queues.
     */
    void launch_ops(ExecutionPlan& plan);

    /**
     * @brief Wait for all operations in the plan to complete.
     */
    void wait_for_plan(ExecutionPlan& plan);

    // Metal command queues for parallel execution
    // Each queue provides an independent submission context.
    // Commands within a queue are serialized; commands across queues can overlap.
#ifdef HAVE_METAL
    std::vector<id<MTLCommandQueue>> command_queues_;
    id<MTLDevice> device_;
#else
    std::vector<void*> command_queues_;
    void* device_ = nullptr;
#endif

    // Double-buffered scratch tensors
    std::vector<Tensor> scratch_buffers_[2];
    int32_t current_buffer_ = 0;

    // Track which queue each operation was assigned to
    std::map<OpId, int32_t> op_queue_map_;
};

} // namespace mlx_engine
