#include "tekom/runtime/metal_layer_scheduler.h"
#include <iostream>

namespace tekom {

// ============================================================================
// MetalLayerScheduler Implementation
//
// The old version created N MTLCommandQueues and round-robined ops across
// them, but nothing ever dispatched to those queues (the ops' launch
// lambdas use the backend's own queue) and its build_plan contained
// placeholder memcpy "attention"/"FFN" ops that would silently pass inputs
// through as outputs if executed. It is now the honest synchronous runner
// it always was in practice: run the plan's ops in order on the backend,
// which serializes work and batches device syncs via its gpu scopes.
// ============================================================================

MetalLayerScheduler::MetalLayerScheduler(
    const LayerSchedulerConfig& config,
    IBackend* backend,
    std::shared_ptr<IMemoryAllocator> allocator)
    : LayerExecutionScheduler(config, backend, std::move(allocator))
{
}

MetalLayerScheduler::~MetalLayerScheduler() = default;

bool MetalLayerScheduler::submit(ExecutionPlan& plan) {
    if (plan.empty()) {
        std::cerr << "[MetalLayerScheduler] submit(): empty plan." << std::endl;
        return false;
    }
    for (auto& op : plan.ops()) {
        if (op.launch) {
            op.launch();
        }
    }
    return true;
}

void MetalLayerScheduler::execute(ExecutionPlan& plan) {
    submit(plan);
}

void MetalLayerScheduler::wait() {
    // Synchronous: each op's backend dispatch commits its own command
    // buffer and gpu scopes wait at island boundaries, so nothing is in
    // flight when an op returns.
}

void MetalLayerScheduler::wait_for_op(OpId op_id) {
    // Synchronous — see wait().
    (void)op_id;
}

} // namespace tekom
