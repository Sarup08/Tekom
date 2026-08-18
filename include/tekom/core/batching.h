#pragma once
#include <vector>
#include <queue>
#include <mutex>
#include <condition_variable>
#include <functional>
#include <chrono>
#include <string>
#include "tekom/core/tensor.h"

namespace tekom {

struct InferenceRequest {
    int id;
    std::string prompt;
    int priority = 0;
    std::function<Tensor()> compute_fn;
    Tensor result;
    bool completed = false;
};

class ContinuousBatchScheduler {
public:
    explicit ContinuousBatchScheduler(int max_batch_size = 8);

    void submit(InferenceRequest request);
    std::vector<Tensor> collect(int timeout_ms = -1);
    size_t queue_size() const;
    size_t batch_size() const;
    double avg_wait_time_ms() const;
    void process();

private:
    void execute_batch();
    void sort_pending();

    int max_batch_size_;
    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::vector<InferenceRequest> pending_;
    std::vector<InferenceRequest> running_;
    std::vector<InferenceRequest> completed_;
    int total_requests_ = 0;
    double total_wait_time_ms_ = 0.0;
};

} // namespace tekom
