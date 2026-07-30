#pragma once
#include <string>
#include <vector>
#include <chrono>
#include <functional>
#include <map>
#include <memory>
#include "mlx_engine/backend/backend.h"

namespace mlx_engine {

/**
 * @brief Kernel auto-tuning framework.
 *
 * Benchmarks multiple kernel configurations and selects the fastest.
 * Results are cached by hardware signature + operation type + shape.
 *
 * Usage:
 *   auto tuner = std::make_unique<KernelTuner>(backend);
 *   auto config = tuner->tune_matmul(M, K, N);
 *   // config contains optimal block size, tiling, etc.
 */
class KernelTuner {
public:
    explicit KernelTuner(std::shared_ptr<IBackend> backend);
    
    /**
     * @brief Tune matmul kernel for given dimensions.
     * Returns optimal block size.
     */
    int64_t tune_matmul(int64_t M, int64_t K, int64_t N);
    
    /**
     * @brief Tune elementwise kernel for given size.
     * Returns optimal vector width.
     */
    int64_t tune_elementwise(int64_t n);
    
    /**
     * @brief Get cached config for operation.
     */
    std::string get_config(const std::string& op_type, const std::vector<int64_t>& shape);
    
    /**
     * @brief Clear cache.
     */
    void clear_cache();

private:
    std::shared_ptr<IBackend> backend_;
    
    // Cache: op_type + shape → config string
    std::map<std::string, std::string> cache_;
    
    // Generate cache key
    std::string make_key(const std::string& op_type, const std::vector<int64_t>& shape);
    
    // Benchmark a function and return time in microseconds
    double benchmark(std::function<void()> fn, int warmup_runs = 3, int measured_runs = 10);
};

} // namespace mlx_engine
