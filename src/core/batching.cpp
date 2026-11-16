#include "tekom/core/batching.h"
#include <algorithm>
#include <iostream>

namespace tekom {

ContinuousBatchScheduler::ContinuousBatchScheduler(int max_batch_size)
    : max_batch_size_(max_batch_size) {}

void ContinuousBatchScheduler::submit(InferenceRequest request) {
    std::lock_guard<std::mutex> lock(mutex_);
    pending_.push_back(std::move(request));
    total_requests_++;
    cv_.notify_one();
}

std::vector<Tensor> ContinuousBatchScheduler::collect(int timeout_ms) {
    std::vector<Tensor> results;

    // Wait only while nothing is completed (D6 deadlock fix): cv_ is notified
    // both on submit and on execute_batch completion; a bare wait() would
    // block forever once the notifications ran out.
    std::unique_lock<std::mutex> lock(mutex_);
    if (timeout_ms > 0) {
        cv_.wait_for(lock, std::chrono::milliseconds(timeout_ms),
                     [this] { return !completed_.empty(); });
    } else {
        cv_.wait(lock, [this] { return !completed_.empty(); });
    }

    // Move completed requests to results
    for (auto& req : completed_) {
        results.push_back(req.result);
    }
    completed_.clear();

    return results;
}

size_t ContinuousBatchScheduler::queue_size() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return pending_.size() + running_.size();
}

size_t ContinuousBatchScheduler::batch_size() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return running_.size();
}

double ContinuousBatchScheduler::avg_wait_time_ms() const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (total_requests_ == 0) return 0.0;
    return total_wait_time_ms_ / total_requests_;
}

void ContinuousBatchScheduler::execute_batch() {
    // Sort pending by priority
    sort_pending();

    // Take up to max_batch_size from pending
    int batch_size = std::min(static_cast<int>(pending_.size()), max_batch_size_);
    for (int i = 0; i < batch_size; ++i) {
        running_.push_back(std::move(pending_[static_cast<size_t>(i)]));
    }
    pending_.erase(pending_.begin(), pending_.begin() + batch_size);

    // Execute running batch
    for (auto& req : running_) {
        auto start = std::chrono::steady_clock::now();
        auto result = req.compute_fn();
        auto end = std::chrono::steady_clock::now();

        auto wait_ms = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
        total_wait_time_ms_ += static_cast<double>(wait_ms);

        req.result = result;
        req.completed = true;
        completed_.push_back(std::move(req));
    }
    running_.clear();

    cv_.notify_all();  // wake collect() waiters (predicate re-checks completed_)
}

void ContinuousBatchScheduler::sort_pending() {
    std::sort(pending_.begin(), pending_.end(),
              [](const InferenceRequest& a, const InferenceRequest& b) {
                  return static_cast<int>(a.priority) > static_cast<int>(b.priority);
              });
}

void ContinuousBatchScheduler::process() {
    execute_batch();
}

} // namespace tekom
