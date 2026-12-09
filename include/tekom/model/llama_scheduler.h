#pragma once
#include <vector>
#include <cstdint>
#include <string>
#include <memory>
#include <functional>
#include <mutex>
#include <condition_variable>
#include <thread>
#include <queue>
#include <atomic>
#include <random>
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
 * @brief Continuous-batching request scheduler.
 *
 * One background loop (`step()` per tick):
 *   - admits queued requests up to n_parallel (priority order), giving each
 *     its own KV-cache slot and a persistent `llama_sampler` (penalty/grammar
 *     state survives across steps);
 *   - samples one token per active request and runs ALL of them through ONE
 *     batched `ctx_->decode()` call (one token per active request, at its own
 *     position and slot) — the executor stores K/V per (slot, pos) and groups
 *     attention per slot, so concurrent sequences never mix;
 *   - finishes requests at EOS / n_predict: callback with the generated
 *     tokens, then frees the request's KV slot.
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

    // One entry per admitted request. Slot/position/sampler persist across
    // steps so each sequence's KV rows and sampling state are its own.
    struct active_seq {
        llama_request req;
        int32_t slot = 0;
        int32_t pos = 0;
        int32_t n_generated = 0;
        std::vector<uint32_t> generated;
        std::unique_ptr<llama_sampler> sampler;
        std::chrono::steady_clock::time_point prefill_end;
        bool finished = false;
        // Non-empty when the request failed (settle via error_callback
        // instead of callback).
        std::string error;
        // MTP speculative rounds (ADR 0012): the previous round's
        // corrected/bonus carry. MtpSpecDecoder::kMtpNoCarry (UINT32_MAX) =
        // none — duplicated as a literal so this model header keeps no
        // runtime-subsystem include (the repo's layering precedent).
        uint32_t mtp_carry = UINT32_MAX;
        // DFlash2 rounds (ADR 0013): same carry contract (DFlash2SpecDecoder
        // ::kNoCarry = UINT32_MAX, duplicated for the same layering reason)
        // plus the per-request draft-walk RNG, seeded at admission
        // (request seed ^ 0x85ebca6b; 0 = OS entropy).
        uint32_t dflash2_carry = UINT32_MAX;
        std::mt19937 dflash2_rng;
    };
    std::vector<active_seq> active_;

    std::mutex mutex_;
    std::condition_variable cv_;
    std::atomic<bool> running_{false};
    std::thread worker_thread_;

    // Statistics
    double total_ttft_ms_ = 0.0;
    double total_itl_ms_ = 0.0;
    int32_t n_ttft_samples_ = 0;
    int32_t n_itl_samples_ = 0;

    void scheduler_loop();
    bool slot_in_use(int32_t slot) const;
    int32_t first_free_slot() const;
};

} // namespace tekom
