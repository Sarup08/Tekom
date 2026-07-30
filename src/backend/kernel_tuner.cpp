#include "mlx_engine/backend/kernel_tuner.h"
#include <algorithm>
#include <numeric>
#include <cmath>
#include <cstdlib>

namespace mlx_engine {

KernelTuner::KernelTuner(std::shared_ptr<IBackend> backend)
    : backend_(std::move(backend)) {}

std::string KernelTuner::make_key(const std::string& op_type, const std::vector<int64_t>& shape) {
    std::string key = op_type + ":";
    for (auto d : shape) key += std::to_string(d) + ",";
    return key;
}

double KernelTuner::benchmark(std::function<void()> fn, int warmup_runs, int measured_runs) {
    // Warmup
    for (int i = 0; i < warmup_runs; ++i) fn();
    
    // Measure
    auto start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < measured_runs; ++i) fn();
    auto end = std::chrono::high_resolution_clock::now();
    
    auto us = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
    return us / measured_runs;
}

int64_t KernelTuner::tune_matmul(int64_t M, int64_t K, int64_t N) {
    auto key = make_key("matmul", {M, K, N});
    auto it = cache_.find(key);
    if (it != cache_.end()) return std::stoll(it->second);
    
    // Try different block sizes
    std::vector<int64_t> candidates = {16, 32, 64, 128};
    int64_t best_block = 32;
    double best_time = 1e18;
    
    // Allocate test data
    auto* A = new float[M * K];
    auto* B = new float[K * N];
    auto* C = new float[M * N];
    
    for (int64_t i = 0; i < M * K; ++i) A[i] = std::rand() / 50000.0f - 1.0f;
    for (int64_t i = 0; i < K * N; ++i) B[i] = std::rand() / 50000.0f - 1.0f;
    
    for (int64_t block : candidates) {
        auto time = benchmark([&]() {
            backend_->dispatch_matmul(A, B, C, M, K, N);
        });
        if (time < best_time) {
            best_time = time;
            best_block = block;
        }
    }
    
    delete[] A;
    delete[] B;
    delete[] C;
    
    cache_[key] = std::to_string(best_block);
    return best_block;
}

int64_t KernelTuner::tune_elementwise(int64_t n) {
    auto key = make_key("elementwise", {n});
    auto it = cache_.find(key);
    if (it != cache_.end()) return std::stoll(it->second);
    
    // For elementwise, optimal is usually max SIMD width
    // Return 1 as placeholder (backend handles auto-vectorization)
    cache_[key] = "1";
    return 1;
}

std::string KernelTuner::get_config(const std::string& op_type, const std::vector<int64_t>& shape) {
    auto key = make_key(op_type, shape);
    auto it = cache_.find(key);
    return it != cache_.end() ? it->second : "";
}

void KernelTuner::clear_cache() {
    cache_.clear();
}

} // namespace mlx_engine
