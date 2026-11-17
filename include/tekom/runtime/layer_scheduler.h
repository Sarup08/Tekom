#pragma once
#include <memory>
#include <string>
#include <vector>
#include <map>
#include <functional>
#include <mutex>
#include <atomic>
#include <condition_variable>
#include "tekom/core/types.h"
#include "tekom/core/tensor.h"
#include "tekom/core/memory.h"
#include "tekom/backend/backend.h"

namespace tekom {

// Forward declarations for backend-specific scheduler implementations
class CudaLayerScheduler;
class MetalLayerScheduler;

/**
 * @brief Unique identifier for a scheduled operation within a plan.
 */
using OpId = uint32_t;

/**
 * @brief Opaque handle to a GPU stream/queue managed by the scheduler.
 *
 * CUDA: wraps a cudaStream_t
 * Metal: wraps an id<MTLCommandBuffer>
 * CPU/Default: nullptr (synchronous execution)
 */
using StreamHandle = void*;

/**
 * @brief Opaque handle to a GPU synchronization event.
 *
 * CUDA: wraps a cudaEvent_t
 * Metal: wraps an id<MTLCommandBuffer> (completion signalled via callback)
 * CPU/Default: nullptr
 */
using EventHandle = void*;

/**
 * @brief Describes a single operation to be scheduled.
 *
 * Each LayerOp captures:
 *   - A callable that dispatches to a backend method (e.g., dispatch_matmul)
 *   - The tensors involved (inputs/outputs) — the scheduler does NOT own them,
 *     the TransformerExecutor retains ownership and ensures they are on-device
 *   - Dependency information (which ops must complete before this one starts)
 *   - The stream/queue to execute on
 *
 * The callable receives the raw data pointers and any kernel launch parameters.
 * This avoids the scheduler needing to know about tensor shapes or backend APIs.
 */
struct LayerOp {
    OpId id;
    std::string name;           // Human-readable name (e.g., "layer0.attention")
    std::function<void()> launch; // The actual kernel dispatch
    StreamHandle stream = nullptr;
    EventHandle completion_event = nullptr; // Set after launch to track completion

    // Dependency edges: this op cannot start until all deps_ complete
    std::vector<OpId> deps_;

    // Memory footprint for planning (bytes)
    size_t memory_bytes = 0;

    // Whether this op is a memory transfer (vs compute)
    bool is_transfer = false;
};

/**
 * @brief A complete execution plan for one transformer layer.
 *
 * The plan is a directed acyclic graph (DAG) of LayerOps.
 * The scheduler walks the DAG, respecting dependencies, and assigns
 * operations to streams to maximize overlap between compute and transfer.
 */
class ExecutionPlan {
public:
    ExecutionPlan() = default;

    /**
     * @brief Add an operation to the plan.
     * @param op The operation to add
     * @return The OpId assigned to this operation
     */
    OpId add_op(LayerOp op) {
        OpId id = static_cast<OpId>(ops_.size());
        op.id = id;
        ops_.push_back(std::move(op));
        return id;
    }

    /**
     * @brief Record a dependency: `dep` must complete before `after` starts.
     */
    void add_dependency(OpId dep, OpId after) {
        ops_[after].deps_.push_back(dep);
    }

    /**
     * @brief Get all operations in the plan.
     */
    const std::vector<LayerOp>& ops() const { return ops_; }

    /**
     * @brief Get a specific operation by ID.
     */
    const LayerOp& op(OpId id) const { return ops_[id]; }

    /**
     * @brief Number of operations in the plan.
     */
    size_t size() const { return ops_.size(); }

    /**
     * @brief Check if the plan is empty.
     */
    bool empty() const { return ops_.empty(); }

private:
    std::vector<LayerOp> ops_;
};

/**
 * @brief Configuration for the LayerExecutionScheduler.
 *
 * Only `num_streams` (the CUDA scheduler sizes its streams from it) and
 * `double_buffer_scratch` (the CUDA standalone plan toggles scratch
 * bookkeeping with it) are read today; the overlap knobs are reserved —
 * a layer's ops are a serial data chain, so there is nothing to overlap
 * (see the class doc).
 */
struct LayerSchedulerConfig {
    /**
     * @brief Number of parallel streams/queues (read by the CUDA scheduler).
     */
    int32_t num_streams = 2;

    /**
     * @brief Enable double buffering for input tensors.
     *
     * Reserved — no scheduler implements input double buffering.
     */
    bool double_buffer_inputs = true;

    /**
     * @brief Enable double buffering for output/scratch tensors.
     *
     * Read by the CUDA scheduler's standalone plan only.
     */
    bool double_buffer_scratch = true;

    /**
     * @brief Maximum number of in-flight operations per stream.
     *
     * Reserved — not enforced by any scheduler today.
     */
    int32_t max_in_flight = 4;

    /**
     * @brief Enable overlap between attention and FFN sub-layers.
     *
     * Reserved — illegal: the FFN consumes the attention output.
     */
    bool overlap_attention_ffn = false;

    /**
     * @brief Enable overlap between layer-to-layer transfers and compute.
     *
     * Reserved — no scheduler implements transfer overlap.
     */
    bool overlap_layer_transfer = true;

    /**
     * @brief Hidden dimension size (n_embd).
     *
     * Needed to determine tensor shapes for scratch buffer allocation.
     */
    int32_t n_embd = 0;
};

/**
 * @brief LayerExecutionScheduler — runs the executor's per-layer execution
 *        plans on the backend.
 *
 * What it actually does (D6-P5):
 *   - TransformerExecutor builds a single-op plan per layer
 *     (build_gpu_layer_plan; the op's launch runs the full attention/FFN
 *     pipeline through backend dispatches) and submits it via execute().
 *   - The scheduler runs the plan's ops in order. GPU submission batching
 *     (one device sync per island of consecutive dispatches) lives in the
 *     backend's gpu scopes (IBackend::begin_gpu_scope/end_gpu_scope), not
 *     here.
 *   - There is NO multi-stream overlap: a layer's ops form a serial data
 *     chain (norm → attention → residual → norm → FFN → residual), so
 *     overlapping them would be illegal, not just slow.
 *
 * build_plan() is a standalone hook the engine does not use (see its doc).
 *
 * Thread safety:
 *   - The scheduler is NOT thread-safe. All calls must come from the same thread.
 *   - The TransformerExecutor uses a single execution thread, so this is fine.
 */
class LayerExecutionScheduler {
public:
    /**
     * @brief Construct a LayerExecutionScheduler.
     * @param config Scheduler configuration
     * @param backend The GPU backend to dispatch operations to
     * @param allocator Memory allocator for scratch buffers
     */
    LayerExecutionScheduler(
        const LayerSchedulerConfig& config,
        IBackend* backend,
        std::shared_ptr<IMemoryAllocator> allocator);

    virtual ~LayerExecutionScheduler() = default;

    // ── Plan Construction ──────────────────────────────────────────────

    /**
     * @brief Standalone layer plan — NOT used by the engine.
     *
     * The engine never calls this: TransformerExecutor builds its own
     * single-op plan per layer (build_gpu_layer_plan, whose launch runs the
     * real attention/FFN pipeline through the backend) and submits it via
     * execute(). This hook exists for standalone tooling and tests; the
     * default returns an empty plan. Subclasses that need a standalone plan
     * provide one — but a plan's ops must run real compute, never a
     * placeholder pass-through of inputs.
     *
     * @param layer_idx Index of the transformer layer
     * @param input Input tensor [batch, seq_len, n_embd]
     * @param output Output tensor (same shape as input, reused across layers)
     * @return ExecutionPlan ready to be submitted (default: empty)
     */
    virtual ExecutionPlan build_plan(
        int32_t layer_idx,
        const Tensor& input,
        Tensor& output)
    {
        (void)layer_idx; (void)input; (void)output;
        return ExecutionPlan{};
    }

    /**
     * @brief Submit an execution plan for asynchronous execution.
     *
     * Launches all operations in the plan on their assigned streams.
     * Operations start as soon as their dependencies are satisfied.
     *
     * @param plan The execution plan to submit
     * @return true if submission succeeded, false if the scheduler is shutting down
     */
    virtual bool submit(ExecutionPlan& plan) = 0;

    /**
     * @brief Execute an execution plan synchronously.
     *
     * Launches all operations and waits for completion before returning.
     * Equivalent to submit() followed by wait().
     *
     * @param plan The execution plan to execute
     */
    virtual void execute(ExecutionPlan& plan) = 0;

    /**
     * @brief Wait for all in-flight operations to complete.
     *
     * Blocks the calling thread until every operation submitted via
     * submit() has finished executing on its stream.
     */
    virtual void wait() = 0;

    /**
     * @brief Wait for a specific operation to complete.
     * @param op_id The operation to wait for
     */
    virtual void wait_for_op(OpId op_id) = 0;

    // ── Stream Management ──────────────────────────────────────────────

    /**
     * @brief Get the number of streams managed by the scheduler.
     */
    int32_t num_streams() const { return config_.num_streams; }

    /**
     * @brief Get the backend.
     */
    IBackend* backend() const { return backend_; }

    /**
     * @brief Get the configuration.
     */
    const LayerSchedulerConfig& config() const { return config_; }

    /**
     * @brief Get total scratch memory allocated by the scheduler.
     */
    size_t scratch_memory_bytes() const { return total_scratch_bytes_; }

protected:
    LayerSchedulerConfig config_;
    IBackend* backend_;
    std::shared_ptr<IMemoryAllocator> allocator_;

    /**
     * @brief Allocate a scratch tensor for intermediate computations.
     *
     * A fresh tensor per call (no reuse); provided for standalone plan
     * builders. The engine's scratch lives with the executor.
     */
    Tensor allocate_scratch(const Shape& shape, DType dtype = DType::FLOAT32);

    /**
     * @brief Record total scratch memory usage for reporting.
     */
    void record_scratch_memory(size_t bytes);

    size_t total_scratch_bytes_ = 0;
};

/**
 * @brief Factory function to create the appropriate scheduler for the backend.
 *
 * Returns a CPU fallback scheduler (synchronous, single-stream) if the
 * backend does not support asynchronous execution.
 */
std::unique_ptr<LayerExecutionScheduler> create_layer_scheduler(
    const LayerSchedulerConfig& config,
    IBackend* backend,
    std::shared_ptr<IMemoryAllocator> allocator);

} // namespace tekom
