#include "tekom/runtime/layer_scheduler.h"
#include "tekom/runtime/cuda_layer_scheduler.h"
#include "tekom/core/ops.h"  // For make_tensor
#include <iostream>

// Forward declaration for Metal factory (defined in metal_layer_scheduler_factory.mm)
namespace tekom {
std::unique_ptr<LayerExecutionScheduler> create_metal_scheduler(
    const LayerSchedulerConfig& config,
    IBackend* backend,
    std::shared_ptr<IMemoryAllocator> allocator);
}

namespace tekom {

// ============================================================================
// LayerExecutionScheduler — Base Implementation
// ============================================================================

LayerExecutionScheduler::LayerExecutionScheduler(
    const LayerSchedulerConfig& config,
    IBackend* backend,
    std::shared_ptr<IMemoryAllocator> allocator)
    : config_(config),
      backend_(backend),
      allocator_(std::move(allocator))
{
    if (!backend_) {
        throw std::runtime_error(
            "LayerExecutionScheduler requires a valid backend");
    }
}

Tensor LayerExecutionScheduler::allocate_scratch(
    const Shape& shape, DType dtype)
{
    return make_tensor(shape, dtype, allocator_);
}

void LayerExecutionScheduler::record_scratch_memory(size_t bytes) {
    total_scratch_bytes_ += bytes;
}

// ============================================================================
// Factory Function
// ============================================================================

std::unique_ptr<LayerExecutionScheduler> create_layer_scheduler(
    const LayerSchedulerConfig& config,
    IBackend* backend,
    std::shared_ptr<IMemoryAllocator> allocator)
{
    if (!backend) {
        throw std::runtime_error(
            "create_layer_scheduler: backend is null");
    }

    std::string backend_id = backend->backend_id();

    // Create the appropriate scheduler based on the backend type.
    if (backend_id.find("cuda") != std::string::npos) {
        // CUDA backend: use multi-stream scheduler
#ifdef HAVE_CUDA
        return std::make_unique<CudaLayerScheduler>(config, backend, allocator);
#else
        std::cerr << "[LayerScheduler] CUDA backend detected but HAVE_CUDA "
                  << "not defined. Falling back to synchronous execution."
                  << std::endl;
        // Fall through to generic scheduler
#endif
    }

    if (backend_id.find("metal") != std::string::npos) {
        // Metal backend: use command queue scheduler
        // Created via factory function in metal_layer_scheduler_factory.mm
        // because Metal headers cannot be included in .cpp files.
        return create_metal_scheduler(config, backend, allocator);
    }

    // CPU backend or unknown: use a simple synchronous scheduler
    // that wraps the base class with a no-op implementation.
    // We create a minimal inline scheduler for CPU execution.
    struct CpuFallbackScheduler : public LayerExecutionScheduler {
        using LayerExecutionScheduler::LayerExecutionScheduler;

        // No build_plan override: the engine builds its own per-layer plan
        // (TransformerExecutor::build_gpu_layer_plan), and the base default
        // returns an empty plan for standalone callers. The old override
        // here contained placeholder memcpy "attention"/"FFN" ops — a
        // correctness landmine, since executing the plan would pass the
        // inputs straight through as the layer outputs.

        bool submit(ExecutionPlan& plan) override {
            execute(plan);
            return true;
        }

        void execute(ExecutionPlan& plan) override {
            for (auto& op : plan.ops()) {
                if (op.launch) {
                    op.launch();
                }
            }
        }

        void wait() override {
            // No-op for CPU (synchronous)
        }

        void wait_for_op(OpId op_id) override {
            (void)op_id;
        }
    };

    return std::make_unique<CpuFallbackScheduler>(config, backend, allocator);
}

} // namespace tekom
