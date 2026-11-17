#pragma once
#include "tekom/runtime/layer_scheduler.h"

namespace tekom {

/**
 * @brief Metal-specific LayerExecutionScheduler.
 *
 * Runs the executor's per-layer plan on the Metal backend. The backend
 * owns its command queue and its gpu scopes (one device sync per island
 * of consecutive dispatches); a layer's ops form a serial data chain, so
 * this scheduler adds no parallelism of its own — it executes the plan's
 * ops in order and reports success.
 */
class MetalLayerScheduler : public LayerExecutionScheduler {
public:
    MetalLayerScheduler(
        const LayerSchedulerConfig& config,
        IBackend* backend,
        std::shared_ptr<IMemoryAllocator> allocator);

    ~MetalLayerScheduler() override;

    bool submit(ExecutionPlan& plan) override;
    void execute(ExecutionPlan& plan) override;
    void wait() override;
    void wait_for_op(OpId op_id) override;
};

} // namespace tekom
