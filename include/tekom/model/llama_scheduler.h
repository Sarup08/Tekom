#pragma once
#include <vector>
#include <cstdint>
#include <string>
#include <map>
#include <memory>
#include <functional>
#include <mutex>
#include <condition_variable>
#include <thread>
#include <queue>
#include <atomic>
#include "tekom/model/llama_context.h"

namespace tekom {

/**
 * @brief Request type for the inference scheduler.
 */
enum class request_type : uint8_t {
    PREFILL,
    DECODE,
    COMPLETE,
};

/**
 * @brief A single inference request in the scheduler queue.
 */
struct llama_request {
    std::string id;
    request_type type;
    std::vector<uint32_t> prompt_tokens;
    llama_sampling_params sampling;
    int32_t n_predict = 1;
    bool stream = false;
    int32_t seq_id = -1;
    // Admission priority (D6): higher runs first; FIFO among equal priority.
    int32_t priority = 0;
    std::function<void(const std::vector<uint32_t>&)> callback;
    // Invoked instead of callback when the request is never run (shutdown
    // drain) — keeps promise-based waiters from hanging on a stopped server.
    std::function<void(const std::string&)> error_callback;
    std::chrono::steady_clock::time_point submitted_at;
    bool completed = false;
};

/**
 * @brief Chunked prefill scheduler with in-flight batching.
 *
 * Implements the dual-batch interleaving strategy:
 *   - Slices long prompts into PREFILL_CHUNK_SIZE token chunks
 *   - Interleaves prefill computation with decode steps
 *   - Maintains low TTFT and flat ITL across concurrent requests
 *
 * Also manages:
 *   - Async CPU-GPU pipeline double-buffering
 *   - Concurrent request slots (continuous batching)
 *   - Emergency VRAM purge on SIGINT
 */
class llama_scheduler {
public:
    explicit llama_scheduler(std::shared_ptr<llama_context> ctx,
                              int32_t n_parallel = 4);
    ~llama_scheduler();

    /**
     * @brief Submit a request for inference.
     * @return false if the scheduler is stopped (the request is NOT queued —
     *         its callback/error_callback must handle the rejection).
     */
    bool submit(llama_request req);

    /**
     * @brief Start the scheduler loop (runs in background thread).
     */
    void start();

    /**
     * @brief Whether the scheduler loop is running.
     */
    bool is_running() const { return running_; }

    /**
     * @brief Stop the scheduler loop.
     */
    void stop();

    /**
     * @brief Process one iteration of the scheduler loop.
     */
    void step();

    /**
     * @brief Get the number of active requests.
     */
    int32_t active_requests() const;

    /**
     * @brief Get total queued requests.
     */
    int32_t queued_requests() const;

    /**
     * @brief Get average TTFT in ms.
     */
    double avg_ttft_ms() const;

    /**
     * @brief Get average ITL in ms.
     */
    double avg_itl_ms() const;

    /**
     * @brief Handle SIGINT — emergency VRAM purge.
     */
    static void handle_sigint();

private:
    std::shared_ptr<llama_context> ctx_;
    int32_t n_parallel_;

    // D6: priority admission — highest priority first, FIFO among ties
    // (submitted_at is set in submit() before the push).
    struct RequestOrder {
        bool operator()(const llama_request& a, const llama_request& b) const {
            if (a.priority != b.priority) return a.priority < b.priority;
            return a.submitted_at > b.submitted_at;
        }
    };
    std::priority_queue<llama_request, std::vector<llama_request>, RequestOrder> queue_;
    std::vector<llama_request> active_;
    std::vector<llama_request> completed_;

    std::mutex mutex_;
    std::condition_variable cv_;
    std::atomic<bool> running_{false};
    std::thread worker_thread_;

    // Statistics
    double total_ttft_ms_ = 0.0;
    double total_itl_ms_ = 0.0;
    int32_t n_ttft_samples_ = 0;
    int32_t n_itl_samples_ = 0;

    // Prefill chunking state per active request
    struct prefill_state {
        int32_t chunk_idx = 0;
        int32_t n_chunks = 0;
        std::vector<uint32_t> tokens;
    };
    std::map<int32_t, prefill_state> prefill_states_;

    void scheduler_loop();
    void process_prefill(llama_request& req);
    void process_decode(llama_request& req);
    void schedule_step();
};

} // namespace tekom
