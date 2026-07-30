#pragma once
#include <vector>
#include <queue>
#include <memory>
#include <functional>
#include <mutex>
#include <condition_variable>
#include <chrono>
#include <future>
#include "mlx_engine/core/program.h"
#include "mlx_engine/core/memory.h"
#include "mlx_engine/backend/backend.h"

namespace mlx_engine {

/**
 * @brief Request priority for scheduling.
 */
enum class RequestPriority : uint8_t {
    LOW,
    NORMAL,
    HIGH,
};

/**
 * @brief A single inference request.
 */
struct InferenceRequest {
    std::string id;
    RequestPriority priority;
    std::chrono::steady_clock::time_point submitted_at;
    std::function<Tensor()> compute_fn; // Lazy computation
    Tensor result; // Computed result (set after execution)
    bool completed = false;
};

/**
 * @brief Continuous batching scheduler for LLM inference.
 *
 * Features:
 *   - Continuous batching: new requests batched with running ones
 *   - Priority queue: high-priority requests jump ahead
 *   - KV cache management: shared between requests in same batch
 *   - Dynamic batch sizing: adjusts based on memory pressure
 *
 * Usage:
 *   auto scheduler = std::make_unique<ContinuousBatchScheduler>(max_batch_size);
 *   scheduler->submit(request);
 *   auto result = scheduler->wait_and_collect();
 */
class ContinuousBatchScheduler {
public:
    /**
     * @brief Create a scheduler with max batch size.
     */
    explicit ContinuousBatchScheduler(int max_batch_size = 32);

    /**
     * @brief Submit a request for inference.
     */
    void submit(InferenceRequest request);

    /**
     * @brief Collect completed requests.
     * @param timeout_ms Maximum wait time (0 = non-blocking)
     * @return Vector of completed request results
     */
    std::vector<Tensor> collect(int timeout_ms = 100);

    /**
     * @brief Get current queue size.
     */
    size_t queue_size() const;

    /**
     * @brief Get current batch size.
     */
    size_t batch_size() const;

    /**
     * @brief Get average wait time.
     */
    double avg_wait_time_ms() const;

    /**
     * @brief Process pending requests (public interface).
     */
    void process();

private:
    int max_batch_size_;
    std::vector<InferenceRequest> pending_;
    std::vector<InferenceRequest> running_;
    std::vector<InferenceRequest> completed_;

    mutable std::mutex mutex_;
    std::condition_variable cv_;

    // Statistics
    double total_wait_time_ms_ = 0.0;
    size_t total_requests_ = 0;

    // Execute a batch of requests
    void execute_batch();

    // Sort pending requests by priority
    void sort_pending();
};

} // namespace mlx_engine
