#pragma once
#ifdef HAVE_CUDA
#include <cuda_runtime.h>
#endif
#include "mlx_engine/llm/layer_scheduler.h"

namespace mlx_engine {

/**
 * @brief RAII wrapper around a CUDA stream.
 *
 * Ensures streams are properly created and destroyed. Each stream
 * provides an independent execution context for overlapping operations.
 *
 * When HAVE_CUDA is not defined, this is a no-op wrapper that stores
 * a nullptr stream handle. This allows the rest of the code to compile
 * and run on systems without CUDA.
 */
class CudaStream {
public:
    CudaStream() {
#ifdef HAVE_CUDA
        CUDA_CHECK(cudaStreamCreate(&stream_));
#endif
    }

    ~CudaStream() {
#ifdef HAVE_CUDA
        if (stream_) {
            cudaStreamDestroy(stream_);
            stream_ = nullptr;
        }
#endif
    }

    CudaStream(const CudaStream&) = delete;
    CudaStream& operator=(const CudaStream&) = delete;

    CudaStream(CudaStream&& other) noexcept
#ifdef HAVE_CUDA
        : stream_(other.stream_)
#endif
    {
#ifdef HAVE_CUDA
        other.stream_ = nullptr;
#endif
    }

    CudaStream& operator=(CudaStream&& other) noexcept {
        if (this != &other) {
#ifdef HAVE_CUDA
            if (stream_) {
                cudaStreamDestroy(stream_);
            }
            stream_ = other.stream_;
            other.stream_ = nullptr;
#endif
        }
        return *this;
    }

#ifdef HAVE_CUDA
    cudaStream_t get() const noexcept { return stream_; }
#else
    void* get() const noexcept { return nullptr; }
#endif

private:
#ifdef HAVE_CUDA
    cudaStream_t stream_ = nullptr;
#else
    void* stream_ = nullptr;
#endif
};

/**
 * @brief RAII wrapper around a CUDA event.
 *
 * Events are used for fine-grained synchronization between operations
 * on the same or different streams. Record an event after an operation
 * completes, then wait on it before starting dependent operations.
 *
 * When HAVE_CUDA is not defined, this is a no-op wrapper.
 */
class CudaEvent {
public:
    CudaEvent() {
#ifdef HAVE_CUDA
        CUDA_CHECK(cudaEventCreateWithFlags(&event_, cudaEventDisableTiming));
#endif
    }

    ~CudaEvent() {
#ifdef HAVE_CUDA
        if (event_) {
            cudaEventDestroy(event_);
            event_ = nullptr;
        }
#endif
    }

    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;

    CudaEvent(CudaEvent&& other) noexcept
#ifdef HAVE_CUDA
        : event_(other.event_)
#endif
    {
#ifdef HAVE_CUDA
        other.event_ = nullptr;
#endif
    }

    CudaEvent& operator=(CudaEvent&& other) noexcept {
        if (this != &other) {
#ifdef HAVE_CUDA
            if (event_) {
                cudaEventDestroy(event_);
            }
            event_ = other.event_;
            other.event_ = nullptr;
#endif
        }
        return *this;
    }

#ifdef HAVE_CUDA
    cudaEvent_t get() const noexcept { return event_; }
#else
    void* get() const noexcept { return nullptr; }
#endif

private:
#ifdef HAVE_CUDA
    cudaEvent_t event_ = nullptr;
#else
    void* event_ = nullptr;
#endif
};

/**
 * @brief CUDA-specific LayerExecutionScheduler.
 *
 * Features:
 *   - Multiple CUDA streams for parallel execution
 *   - CUDA events for fine-grained dependency synchronization
 *   - Double buffering for input and scratch tensors
 *   - Overlap between compute and memory transfers
 *
 * The scheduler creates N streams (where N = config.num_streams) and
 * assigns operations to streams based on dependency analysis. Operations
 * on different streams can execute in parallel; operations with dependencies
 * are synchronized using CUDA events.
 *
 * Memory management:
 *   - Scratch tensors are allocated once and reused across layers
 *   - Double buffering alternates between two sets of scratch tensors
 *   - Pinned host memory is used for async transfers when available
 */
class CudaLayerScheduler : public LayerExecutionScheduler {
public:
    CudaLayerScheduler(
        const LayerSchedulerConfig& config,
        IBackend* backend,
        std::shared_ptr<IMemoryAllocator> allocator);

    ~CudaLayerScheduler() override;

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

    // ── Stream Management ──────────────────────────────────────────────

    /**
     * @brief Get a specific stream by index.
     */
    CudaStream& stream(int32_t idx) { return streams_[idx]; }

    /**
     * @brief Get the default stream (stream 0).
     */
    CudaStream& default_stream() { return streams_[0]; }

    /**
     * @brief Synchronize a specific stream.
     */
    void synchronize_stream(int32_t idx);

    /**
     * @brief Synchronize all streams.
     */
    void synchronize_all();

    /**
     * @brief Record an event on a stream after an operation completes.
     */
    void record_event(CudaEvent& event, int32_t stream_idx);

    /**
     * @brief Wait for an event to complete on a stream.
     */
    void wait_event(const CudaEvent& event, int32_t stream_idx);

private:
    /**
     * @brief Assign an operation to the best available stream.
     *
     * Strategy:
     *   - If the op has dependencies, use the same stream as the last dependency
     *   - Otherwise, use the stream with the fewest in-flight operations
     *   - Respect max_in_flight limit
     */
    int32_t assign_stream(const LayerOp& op);

    /**
     * @brief Launch all operations in the plan on their assigned streams.
     *
     * Operations are launched in dependency order. An operation is launched
     * as soon as all its dependencies have completed (events recorded).
     */
    void launch_ops(ExecutionPlan& plan);

    /**
     * @brief Wait for all operations in the plan to complete.
     */
    void wait_for_plan(ExecutionPlan& plan);

    // CUDA streams for parallel execution
    std::vector<CudaStream> streams_;

    // Double-buffered scratch tensors
    // scratch_buffers_[0] and scratch_buffers_[1] alternate across layers
    std::vector<Tensor> scratch_buffers_[2];
    int32_t current_buffer_ = 0;

    // Track in-flight operations per stream for backpressure
    std::vector<int32_t> in_flight_count_;

    // Track completion events for each operation
    std::map<OpId, CudaEvent> op_events_;
};

} // namespace mlx_engine
