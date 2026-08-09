#pragma once

#include <string>
#include <vector>
#include <unordered_map>
#include <mutex>
#include <chrono>
#include <map>
#include <memory>
#include <cstdint>
#include <functional>

namespace mlx_engine {

// ============================================================================
// Metrics — counters, gauges, and histograms.
//
// Thread-safe. Supports Prometheus and JSON export formats.
// ============================================================================
class Metrics {
public:
    void increment(const std::string& name);
    void increment(const std::string& name, int64_t amount);
    void gauge(const std::string& name, double value);
    void observe(const std::string& name, double value);

    int64_t get_counter(const std::string& name) const;
    double get_gauge(const std::string& name) const;
    std::vector<double> get_histogram(const std::string& name) const;

    std::string export_prometheus() const;
    void export_json(std::ostream& os) const;

private:
    mutable std::mutex mutex_;
    std::unordered_map<std::string, int64_t> counters_;
    std::unordered_map<std::string, double> gauges_;
    std::unordered_map<std::string, std::vector<double>> histograms_;
};

// ============================================================================
// TraceSpan — a named timing span with attributes.
//
// Stack-based: start() records a timestamp, end() records the stop.
// duration_ms() returns elapsed milliseconds.
// ============================================================================
class TraceSpan {
public:
    explicit TraceSpan(const std::string& name,
                       const std::map<std::string, std::string>& attrs = {});

    void end();
    void set_status(bool ok, const std::string& message = "");
    void add_attribute(const std::string& key, const std::string& value);

    const std::string& name() const { return name_; }
    double duration_ms() const;
    bool ended() const { return ended_; }

private:
    std::string name_;
    std::map<std::string, std::string> attributes_;
    std::chrono::steady_clock::time_point start_;
    std::chrono::steady_clock::time_point end_;
    bool ended_ = false;
    bool status_ok_ = true;
    std::string status_message_;
};

// ============================================================================
// TraceCollector — stack-based span collector.
//
// start_span() pushes a span, end_span() ends the top span.
// get_spans() returns all collected spans.
// ============================================================================
class TraceCollector {
public:
    void start_span(const std::string& name,
                    const std::map<std::string, std::string>& attrs = {});
    void end_span();
    void add_attribute(const std::string& key, const std::string& value);

    std::vector<TraceSpan> get_spans() const;
    void clear();

private:
    mutable std::mutex mutex_;
    std::vector<TraceSpan> spans_;
};

// ============================================================================
// GPU Profiling — layer and kernel latency, memory bandwidth, VRAM usage,
// stream utilization.
//
// Platform-specific timing via CUDA events (CUDA) or GPU timestamps (Metal).
// Runtime toggle via GPUProfiler::set_enabled().
// ============================================================================

/**
 * @brief A single layer-level profile record.
 *
 * Captures the overall profile of one dispatch call (one "layer" in the
 * transformer, e.g. a matmul block, a flash-attention block, etc.).
 */
struct GPULayerProfile {
    std::string layer_name;       // e.g. "flash_attention", "matmul"
    std::string backend;          // e.g. "cuda:0", "metal:gpu"
    double latency_ms = 0.0;      // Total wall-clock latency
    double kernel_start_ms = 0.0; // Kernel launch time (GPU timestamp)
    double kernel_end_ms = 0.0;   // Kernel completion time (GPU timestamp)
    double gpu_kernel_ms = 0.0;   // GPU-side kernel execution time
    size_t bytes_transferred = 0; // Host↔Device transfer bytes
    double memory_bandwidth_GBps = 0.0; // Effective memory bandwidth
    double throughput_GFLOPS = 0.0; // Compute throughput
    int64_t vram_before = 0;      // VRAM usage before (bytes)
    int64_t vram_after = 0;       // VRAM usage after (bytes)
    double stream_utilization = 0.0; // Fraction of stream busy time
    std::map<std::string, std::string> attributes;
};

/**
 * @brief A single kernel-level profile record.
 *
 * Captures fine-grained metrics for one kernel dispatch within a layer.
 */
struct GPUKernelProfile {
    std::string kernel_name;      // e.g. "flash_attn_v2", "fused_rms_norm_gemv"
    std::string backend;
    double latency_ms = 0.0;      // GPU kernel execution time
    double throughput_GFLOPS = 0.0;
    double occupancy = 0.0;       // Estimated occupancy (0..1)
    size_t bytes_processed = 0;   // Total bytes the kernel touched
    double memory_bandwidth_GBps = 0.0;
    std::map<std::string, std::string> attributes;
};

/**
 * @brief Platform-agnostic GPU timing handle.
 *
 * Wraps CUDA events or Metal GPU timestamps.
 */
struct GPUTimingHandle {
    // CUDA event pair (valid when platform == "cuda")
    void* cuda_start_event = nullptr;
    void* cuda_end_event = nullptr;

    // Metal GPU timestamp handles (opaque pointers to MTLGPUCounterEvent)
    void* metal_start_counter = nullptr;
    void* metal_end_counter = nullptr;

    // Platform name
    std::string platform;

    void destroy() {
        // Destruction is handled by GPUProfiler::destroy_timing_handle()
        // which has access to CUDA/Metal headers.
    }
};

/**
 * @brief GPU profiler singleton.
 *
 * Provides CUDA event-based and Metal GPU timestamp-based profiling.
 * Records layer-level and kernel-level profiles. Integrates with
 * Metrics (via observe/gauge) and TraceCollector (via start_span/end_span).
 *
 * Runtime toggle: GPUProfiler::instance().set_enabled(true/false).
 */
class GPUProfiler {
public:
    static GPUProfiler& instance() {
        static GPUProfiler profiler;
        return profiler;
    }

    /**
     * @brief Enable or disable profiling at runtime.
     *
     * When disabled, dispatch wrappers are a no-op (branch prediction
     * eliminates the profiling overhead).
     */
    void set_enabled(bool enabled) { enabled_ = enabled; }
    bool is_enabled() const { return enabled_; }

    // ── Layer profiling ──────────────────────────────────────────────

    /**
     * @brief Begin recording a layer profile.
     *
     * Returns a GPUTimingHandle that must be passed to record_layer_end().
     * For CPU backends, returns a null handle (CPU timing uses chrono).
     */
    GPUTimingHandle begin_layer(const std::string& layer_name,
                                const std::string& backend_id,
                                size_t bytes_transferred = 0);

    /**
     * @brief Record the end of a layer profile.
     *
     * Extracts GPU timestamps (or wall-clock for CPU), computes metrics,
     * records into Metrics and TraceCollector, and stores the record.
     * Also destroys the timing handle to prevent resource leaks.
     */
    void record_layer_end(const GPUTimingHandle& handle,
                          const std::string& layer_name,
                          const std::string& backend_id,
                          size_t bytes_transferred = 0,
                          double flops = 0.0);

    // ── Kernel profiling ─────────────────────────────────────────────

    /**
     * @brief Record a kernel-level profile directly.
     *
     * Use when you already have GPU timestamps (e.g. from CUDA events
     * or Metal GPU counters) and want to record fine-grained metrics.
     */
    void record_kernel(const std::string& kernel_name,
                       const std::string& backend_id,
                       double latency_ms,
                       double throughput_GFLOPS = 0.0,
                       double occupancy = 0.0,
                       size_t bytes_processed = 0,
                       double memory_bandwidth_GBps = 0.0,
                       const std::map<std::string, std::string>& attrs = {});

    // ── Queries ──────────────────────────────────────────────────────

    /**
     * @brief Get all recorded layer profiles.
     */
    std::vector<GPULayerProfile> get_layer_profiles() const;

    /**
     * @brief Get all recorded kernel profiles.
     */
    std::vector<GPUKernelProfile> get_kernel_profiles() const;

    /**
     * @brief Clear all recorded profiles.
     */
    void clear_profiles();

    // ── VRAM usage ───────────────────────────────────────────────────

    /**
     * @brief Query current VRAM usage (bytes).
     *
     * Returns -1 if the backend doesn't support VRAM queries.
     */
    int64_t get_vram_usage(const std::string& backend_id) const;

    /**
     * @brief Get total device memory (bytes).
     *
     * Returns -1 if not available.
     */
    int64_t get_total_memory(const std::string& backend_id) const;

    // ── Metrics export ───────────────────────────────────────────────

    /**
     * @brief Export all profile metrics as JSON.
     */
    void export_json(std::ostream& os) const;

private:
    GPUProfiler() = default;
    GPUProfiler(const GPUProfiler&) = delete;
    GPUProfiler& operator=(const GPUProfiler&) = delete;

    // Platform-specific timing helpers
    GPUTimingHandle create_timing_handle(const std::string& platform);
    void record_timing_start(GPUTimingHandle& handle);
    double record_timing_end(GPUTimingHandle& handle);
    void destroy_timing_handle(const GPUTimingHandle& handle);

    // VRAM query helpers
    int64_t query_cuda_vram() const;
    int64_t query_metal_vram() const;

    mutable std::mutex mutex_;
    bool enabled_ = false;
    std::vector<GPULayerProfile> layer_profiles_;
    std::vector<GPUKernelProfile> kernel_profiles_;
    std::unique_ptr<Metrics> metrics_;
};

// ============================================================================
// Convenience macros for profiling dispatch calls.
//
// Usage:
//   GPU_PROFILE_LAYER(layer_name, backend, bytes_transferred, flops) {
//       backend->dispatch_matmul(...);
//   }
//
// This wraps the block with begin_layer/end_layer, computing metrics.
// When profiling is disabled, the block is a no-op.
// ============================================================================
#define GPU_PROFILE_LAYER(name, backend, bytes, flops) \
    do { \
        if (mlx_engine::GPUProfiler::instance().is_enabled()) { \
            auto _prof_handle = mlx_engine::GPUProfiler::instance().begin_layer(name, backend, bytes); \
            do {

#define GPU_PROFILE_LAYER_END(name, backend, bytes, flops) \
        } while(0); \
            mlx_engine::GPUProfiler::instance().record_layer_end(_prof_handle, name, backend, bytes, flops); \
        } \
    } while(0)

// GPU_PROFILE_KERNEL records a single kernel with explicit timing
#define GPU_PROFILE_KERNEL(kernel_name, backend, latency_ms, flops, occupancy, bytes) \
    do { \
        if (mlx_engine::GPUProfiler::instance().is_enabled()) { \
            mlx_engine::GPUProfiler::instance().record_kernel( \
                kernel_name, backend, latency_ms, flops, occupancy, bytes); \
        } \
    } while(0)

} // namespace mlx_engine
