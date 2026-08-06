#include "mlx_engine/llm/layer_scheduler.h"
#include "mlx_engine/llm/cuda_layer_scheduler.h"
#include "mlx_engine/core/ops.h"  // For make_tensor
#include <iostream>

// Forward declaration for Metal factory (defined in metal_layer_scheduler_factory.mm)
namespace mlx_engine {
std::unique_ptr<LayerExecutionScheduler> create_metal_scheduler(
    const LayerSchedulerConfig& config,
    IBackend* backend,
    std::shared_ptr<IMemoryAllocator> allocator);
}

namespace mlx_engine {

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

        ExecutionPlan build_plan(
            int32_t layer_idx,
            const Tensor& input,
            Tensor& output) override
        {
            // For CPU, we just build a simple sequential plan.
            // The TransformerExecutor will execute it directly.
            ExecutionPlan plan;

            const int64_t hidden_dim = config_.n_embd;
            const int64_t n_elements = input.num_elements();

            // Step 1: RMSNorm
            Tensor normed_input = allocate_scratch(input.shape());
            record_scratch_memory(normed_input.nbytes());
            LayerOp rms1_op;
            rms1_op.id = 0;
            rms1_op.name = "layer" + std::to_string(layer_idx) + ".rmsnorm1";
            // Capture tensors by shared_ptr (value) to avoid dangling references
            rms1_op.launch = [this, input, normed_input, hidden_dim]() {
                auto* x = static_cast<float*>(const_cast<void*>(input.data_ptr()));
                auto* y = static_cast<float*>(const_cast<void*>(normed_input.data_ptr()));
                backend_->dispatch_rms_norm(x, y, hidden_dim);
            };
            OpId rms1_id = plan.add_op(std::move(rms1_op));

            // Step 2: Attention (placeholder)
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
            OpId attn_id = plan.add_op(std::move(attn_op));
            plan.add_dependency(rms1_id, attn_id);

            // Step 3: Add residual
            LayerOp add1_op;
            add1_op.id = 2;
            add1_op.name = "layer" + std::to_string(layer_idx) + ".add1";
            add1_op.launch = [this, input, attn_output, output, n_elements]() {
                auto* a = static_cast<const float*>(const_cast<void*>(input.data_ptr()));
                auto* b = static_cast<const float*>(const_cast<void*>(attn_output.data_ptr()));
                auto* c = static_cast<float*>(const_cast<void*>(output.data_ptr()));
                backend_->dispatch_add(a, b, c, n_elements);
            };
            OpId add1_id = plan.add_op(std::move(add1_op));
            plan.add_dependency(attn_id, add1_id);

            // Step 4: RMSNorm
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
            OpId rms2_id = plan.add_op(std::move(rms2_op));
            plan.add_dependency(add1_id, rms2_id);

            // Step 5: FFN (placeholder)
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
            OpId ffn_id = plan.add_op(std::move(ffn_op));
            plan.add_dependency(rms2_id, ffn_id);

            // Step 6: Add residual
            LayerOp add2_op;
            add2_op.id = 5;
            add2_op.name = "layer" + std::to_string(layer_idx) + ".add2";
            add2_op.launch = [this, output, ffn_output, n_elements]() {
                auto* a = static_cast<const float*>(const_cast<void*>(output.data_ptr()));
                auto* b = static_cast<const float*>(const_cast<void*>(ffn_output.data_ptr()));
                auto* c = static_cast<float*>(const_cast<void*>(output.data_ptr()));
                backend_->dispatch_add(a, b, c, n_elements);
            };
            OpId add2_id = plan.add_op(std::move(add2_op));
            plan.add_dependency(ffn_id, add2_id);

            return plan;
        }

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

} // namespace mlx_engine
