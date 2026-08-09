#include "mlx_engine/core/observability.h"
#include <iomanip>
#include <sstream>
#include <algorithm>
#include <numeric>
#include <mutex>

#ifdef HAVE_CUDA
#include <cuda_runtime.h>
#endif

#if HAVE_METAL
#include <Metal/Metal.h>
#endif

namespace mlx_engine {

// ── Metrics ───────────────────────────────────────────────────────

void Metrics::increment(const std::string& name) {
    increment(name, 1);
}

void Metrics::increment(const std::string& name, int64_t amount) {
    std::lock_guard<std::mutex> lock(mutex_);
    counters_[name] += amount;
}

void Metrics::gauge(const std::string& name, double value) {
    std::lock_guard<std::mutex> lock(mutex_);
    gauges_[name] = value;
}

void Metrics::observe(const std::string& name, double value) {
    std::lock_guard<std::mutex> lock(mutex_);
    histograms_[name].push_back(value);
}

int64_t Metrics::get_counter(const std::string& name) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = counters_.find(name);
    return it != counters_.end() ? it->second : 0;
}

double Metrics::get_gauge(const std::string& name) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = gauges_.find(name);
    return it != gauges_.end() ? it->second : 0.0;
}

std::vector<double> Metrics::get_histogram(const std::string& name) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = histograms_.find(name);
    return it != histograms_.end() ? it->second : std::vector<double>();
}

std::string Metrics::export_prometheus() const {
    std::ostringstream oss;
    std::lock_guard<std::mutex> lock(mutex_);

    // Export counters
    for (auto& [name, value] : counters_) {
        oss << name << " " << value << "\n";
    }

    // Export gauges
    for (auto& [name, value] : gauges_) {
        oss << name << " " << std::fixed << std::setprecision(2) << value << "\n";
    }

    // Export histogram sums and counts
    for (auto& [name, values] : histograms_) {
        double sum = std::accumulate(values.begin(), values.end(), 0.0);
        oss << name << "_sum " << std::fixed << std::setprecision(4) << sum << "\n";
        oss << name << "_count " << values.size() << "\n";
    }

    return oss.str();
}

void Metrics::export_json(std::ostream& os) const {
    std::lock_guard<std::mutex> lock(mutex_);

    os << "{\n";

    // Counters
    os << "  \"counters\": {\n";
    bool first = true;
    for (auto& [name, value] : counters_) {
        if (!first) os << ",\n";
        os << "    \"" << name << "\": " << value;
        first = false;
    }
    os << "\n  },\n";

    // Gauges
    os << "  \"gauges\": {\n";
    first = true;
    for (auto& [name, value] : gauges_) {
        if (!first) os << ",\n";
        os << "    \"" << name << "\": " << std::fixed << std::setprecision(4) << value;
        first = false;
    }
    os << "\n  },\n";

    // Histograms
    os << "  \"histograms\": {\n";
    first = true;
    for (auto& [name, values] : histograms_) {
        if (!first) os << ",\n";
        os << "    \"" << name << "\": {\n";
        os << "      \"count\": " << values.size() << ",\n";
        double sum = std::accumulate(values.begin(), values.end(), 0.0);
        os << "      \"sum\": " << std::fixed << std::setprecision(4) << sum << ",\n";
        double avg = values.empty() ? 0.0 : sum / values.size();
        os << "      \"avg\": " << std::fixed << std::setprecision(4) << avg << "\n";
        os << "    }";
        first = false;
    }
    os << "\n  }\n";

    os << "}\n";
}

// ── TraceSpan ─────────────────────────────────────────────────────

TraceSpan::TraceSpan(const std::string& name, const std::map<std::string, std::string>& attrs)
    : name_(name), attributes_(attrs), start_(std::chrono::steady_clock::now()) {}

void TraceSpan::end() {
    end_ = std::chrono::steady_clock::now();
    ended_ = true;
}

void TraceSpan::set_status(bool ok, const std::string& message) {
    status_ok_ = ok;
    status_message_ = message;
}

void TraceSpan::add_attribute(const std::string& key, const std::string& value) {
    attributes_[key] = value;
}

double TraceSpan::duration_ms() const {
    auto end = ended_ ? end_ : std::chrono::steady_clock::now();
    return std::chrono::duration_cast<std::chrono::microseconds>(end - start_).count() / 1000.0;
}

// ── TraceCollector ────────────────────────────────────────────────

void TraceCollector::start_span(const std::string& name, const std::map<std::string, std::string>& attrs) {
    std::lock_guard<std::mutex> lock(mutex_);
    spans_.emplace_back(name, attrs);
}

void TraceCollector::end_span() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!spans_.empty()) {
        spans_.back().end();
    }
}

void TraceCollector::add_attribute(const std::string& key, const std::string& value) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!spans_.empty()) {
        spans_.back().add_attribute(key, value);
    }
}

std::vector<TraceSpan> TraceCollector::get_spans() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return spans_;
}

void TraceCollector::clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    spans_.clear();
}

// ============================================================================
// GPU Profiling — CUDA events and Metal GPU timestamps
// ============================================================================

GPUTimingHandle GPUProfiler::create_timing_handle(const std::string& platform) {
    GPUTimingHandle handle;
    handle.platform = platform;

#ifdef HAVE_CUDA
    if (platform == "cuda") {
        // Create CUDA events for start/end timing.
        // These are GPU-timestamped, so they measure actual kernel execution
        // time (not host wall-clock which includes queueing latency).
        cudaEvent_t start = nullptr, end = nullptr;
        cudaError_t err_start = cudaEventCreate(&start);
        cudaError_t err_end = cudaEventCreate(&end);
        // cudaEventDefaultStream ensures events don't inherit stream ordering,
        // so they work correctly even when profiling across different streams.
        if (err_start == cudaSuccess && err_end == cudaSuccess) {
            handle.cuda_start_event = start;
            handle.cuda_end_event = end;
        } else {
            // If event creation fails, fall back to host timing (null handle).
            if (start) cudaEventDestroy(start);
            if (end) cudaEventDestroy(end);
        }
    }
#endif

#if HAVE_METAL
    if (platform == "metal") {
        // Metal GPU timestamps are obtained via MTLGPUCounterEvent.
        // We store opaque pointers to the counter event objects.
        // Note: MTLGPUCounterEvent is available on Apple Silicon (A12+).
        // If the device doesn't support GPU counters, we fall back to
        // host wall-clock timing (null handle).
        // The actual counter event creation requires access to the MTLDevice,
        // which is not available from here. Instead, we store a flag and
        // let the MetalBackend create the events when needed.
        // For now, use a sentinel to mark this as a Metal handle.
        handle.metal_start_counter = reinterpret_cast<void*>(0x1);
        handle.metal_end_counter = reinterpret_cast<void*>(0x2);
    }
#endif

    return handle;
}

void GPUProfiler::record_timing_start(GPUTimingHandle& handle) {
#ifdef HAVE_CUDA
    if (handle.platform == "cuda" && handle.cuda_start_event) {
        // Record a CUDA event on the default stream.
        // This is asynchronous — the event is queued but the host continues.
        // The event will be timestamped when all prior work on the stream completes.
        cudaEventRecord((cudaEvent_t)handle.cuda_start_event, 0);
    }
#endif
    // Metal: the MetalBackend records GPU timestamps directly in its dispatch.
    // We don't need to do anything here for Metal handles.
}

// Store the start time for host-timed handles (forward declaration)
static thread_local std::chrono::steady_clock::time_point g_profiler_start;

double GPUProfiler::record_timing_end(GPUTimingHandle& handle) {
    if (handle.platform == "cuda" && handle.cuda_start_event) {
#ifdef HAVE_CUDA
        // Record end event and compute elapsed time.
        // cudaEventSynchronize waits for the end event to complete, which
        // ensures all prior work (including the kernel being profiled) has finished.
        cudaEventRecord((cudaEvent_t)handle.cuda_end_event, 0);
        cudaEventSynchronize((cudaEvent_t)handle.cuda_end_event);

        float elapsed_ms = 0.0f;
        cudaEventElapsedTime(&elapsed_ms,
                             (cudaEvent_t)handle.cuda_start_event,
                             (cudaEvent_t)handle.cuda_end_event);
        return static_cast<double>(elapsed_ms);
#else
        (void)handle;
        return 0.0;
#endif
    }

    if (handle.platform == "metal") {
        // For Metal, fall back to host wall-clock timing.
        // GPU timestamps would require access to the MTLCommandBuffer's
        // GPU counter events, which are managed by MetalBackend.
        std::chrono::steady_clock::time_point end = std::chrono::steady_clock::now();
        return std::chrono::duration_cast<std::chrono::microseconds>(end - g_profiler_start).count() / 1000.0;
    }

    // CPU fallback: host wall-clock timing
    std::chrono::steady_clock::time_point end = std::chrono::steady_clock::now();
    return std::chrono::duration_cast<std::chrono::microseconds>(end - g_profiler_start).count() / 1000.0;
}

void GPUProfiler::destroy_timing_handle(const GPUTimingHandle& handle) {
#ifdef HAVE_CUDA
    if (handle.platform == "cuda" && handle.cuda_start_event) {
        cudaEventDestroy((cudaEvent_t)handle.cuda_start_event);
        cudaEventDestroy((cudaEvent_t)handle.cuda_end_event);
    }
#endif
}

GPUTimingHandle GPUProfiler::begin_layer(const std::string& layer_name,
                                         const std::string& backend_id,
                                         size_t bytes_transferred)
{
    if (!enabled_) {
        return GPUTimingHandle{};
    }

    // Determine platform from backend_id
    std::string platform;
    if (backend_id.find("cuda") == 0) {
        platform = "cuda";
    } else if (backend_id.find("metal") == 0) {
        platform = "metal";
    } else {
        // CPU or unknown — use host timing
        return GPUTimingHandle{};
    }

    GPUTimingHandle handle = create_timing_handle(platform);

    if (platform == "cuda" && handle.cuda_start_event) {
#ifdef HAVE_CUDA
        // CUDA: record GPU timestamp for kernel start.
        // This is done before the kernel dispatch so the event captures
        // the exact moment the kernel begins executing on the GPU.
        cudaEventRecord((cudaEvent_t)handle.cuda_start_event, 0);
#else
        (void)handle;
#endif
    } else if (platform == "metal") {
        // Metal: record host start time for fallback timing.
        g_profiler_start = std::chrono::steady_clock::now();
    } else {
        // CPU: record host start time.
        g_profiler_start = std::chrono::steady_clock::now();
    }

    return handle;
}

void GPUProfiler::record_layer_end(const GPUTimingHandle& handle,
                                   const std::string& layer_name,
                                   const std::string& backend_id,
                                   size_t bytes_transferred,
                                   double flops)
{
    if (!enabled_) return;

    // Compute latency from handle timing
    double gpu_kernel_ms = 0.0;
    if (handle.platform == "cuda" && handle.cuda_start_event) {
#ifdef HAVE_CUDA
        // Re-record end event to get the elapsed time.
        // Note: this requires the kernel dispatch happened between
        // begin_layer and record_layer_end with the same stream.
        cudaEvent_t end_event = nullptr;
        cudaEventCreate(&end_event);
        cudaEventRecord(end_event, 0);
        cudaEventSynchronize(end_event);

        float elapsed_ms = 0.0f;
        cudaEventElapsedTime(&elapsed_ms,
                             (cudaEvent_t)handle.cuda_start_event, end_event);
        gpu_kernel_ms = static_cast<double>(elapsed_ms);
        cudaEventDestroy(end_event);
#else
        (void)handle;
        (void)layer_name;
        (void)backend_id;
        (void)bytes_transferred;
        (void)flops;
#endif
    } else {
        // Host wall-clock fallback (Metal or CPU)
        std::chrono::steady_clock::time_point end = std::chrono::steady_clock::now();
        gpu_kernel_ms = std::chrono::duration_cast<std::chrono::microseconds>(
            end - g_profiler_start).count() / 1000.0;
    }

    // Query VRAM
    int64_t vram_before = 0, vram_after = 0;
    if (backend_id.find("cuda") == 0) {
        vram_after = query_cuda_vram();
    } else if (backend_id.find("metal") == 0) {
        vram_after = query_metal_vram();
    }

    // Compute memory bandwidth (GB/s)
    double memory_bandwidth_GBps = 0.0;
    if (gpu_kernel_ms > 0.0 && bytes_transferred > 0) {
        memory_bandwidth_GBps = (static_cast<double>(bytes_transferred) / (1024.0 * 1024.0 * 1024.0))
                              / (gpu_kernel_ms / 1000.0);
    }

    // Compute throughput (GFLOPS) if flops were provided
    double throughput_GFLOPS = 0.0;
    if (gpu_kernel_ms > 0.0 && flops > 0.0) {
        throughput_GFLOPS = (flops / 1e9) / (gpu_kernel_ms / 1000.0);
    }

    // Build the layer profile record
    GPULayerProfile profile;
    profile.layer_name = layer_name;
    profile.backend = backend_id;
    profile.latency_ms = gpu_kernel_ms;
    profile.gpu_kernel_ms = gpu_kernel_ms;
    profile.bytes_transferred = bytes_transferred;
    profile.memory_bandwidth_GBps = memory_bandwidth_GBps;
    profile.vram_before = vram_before;
    profile.vram_after = vram_after;
    profile.throughput_GFLOPS = throughput_GFLOPS;

    // Record into Metrics (thread-safe initialization)
    static std::once_flag metrics_init_flag;
    std::call_once(metrics_init_flag, [this]() {
        metrics_ = std::make_unique<Metrics>();
    });
    metrics_->observe(layer_name + "_latency_ms", gpu_kernel_ms);
    metrics_->observe(layer_name + "_bandwidth_GBps", memory_bandwidth_GBps);
    if (flops > 0.0) {
        metrics_->observe(layer_name + "_gflops", throughput_GFLOPS);
    }

    // Record into TraceCollector
    TraceCollector tc;
    TraceSpan span(layer_name);
    // Note: we don't own the TraceCollector, so we just record to metrics.
    // The TraceCollector integration is handled by the caller via
    // start_span/end_span around the dispatch call.

    // Store the profile
    {
        std::lock_guard<std::mutex> lock(mutex_);
        layer_profiles_.push_back(profile);
    }

    // Destroy the timing handle to prevent resource leaks (CUDA events, etc.)
    destroy_timing_handle(handle);
}

void GPUProfiler::record_kernel(const std::string& kernel_name,
                                const std::string& backend_id,
                                double latency_ms,
                                double throughput_GFLOPS,
                                double occupancy,
                                size_t bytes_processed,
                                double memory_bandwidth_GBps,
                                const std::map<std::string, std::string>& attrs)
{
    if (!enabled_) return;

    GPUKernelProfile profile;
    profile.kernel_name = kernel_name;
    profile.backend = backend_id;
    profile.latency_ms = latency_ms;
    profile.throughput_GFLOPS = throughput_GFLOPS;
    profile.occupancy = occupancy;
    profile.bytes_processed = bytes_processed;
    profile.memory_bandwidth_GBps = memory_bandwidth_GBps;
    profile.attributes = attrs;

    // Thread-safe initialization
    static std::once_flag metrics_init_flag;
    std::call_once(metrics_init_flag, [this]() {
        metrics_ = std::make_unique<Metrics>();
    });
    metrics_->observe(kernel_name + "_latency_ms", latency_ms);
    if (throughput_GFLOPS > 0.0) {
        metrics_->observe(kernel_name + "_gflops", throughput_GFLOPS);
    }

    {
        std::lock_guard<std::mutex> lock(mutex_);
        kernel_profiles_.push_back(profile);
    }
}

std::vector<GPULayerProfile> GPUProfiler::get_layer_profiles() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return layer_profiles_;
}

std::vector<GPUKernelProfile> GPUProfiler::get_kernel_profiles() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return kernel_profiles_;
}

void GPUProfiler::clear_profiles() {
    std::lock_guard<std::mutex> lock(mutex_);
    layer_profiles_.clear();
    kernel_profiles_.clear();
}

int64_t GPUProfiler::get_vram_usage(const std::string& backend_id) const {
    if (backend_id.find("cuda") == 0) {
        return query_cuda_vram();
    } else if (backend_id.find("metal") == 0) {
        return query_metal_vram();
    }
    return -1;
}

int64_t GPUProfiler::get_total_memory(const std::string& backend_id) const {
    if (backend_id.find("cuda") == 0) {
#ifdef HAVE_CUDA
        int device = 0;
        // Extract device number from "cuda:N"
        size_t pos = backend_id.find(':');
        if (pos != std::string::npos) {
            device = std::stoi(backend_id.substr(pos + 1));
        }
        int prev_device = 0;
        cudaGetDevice(&prev_device);
        cudaSetDevice(device);
        size_t free_mem = 0, total_mem = 0;
        cudaMemGetInfo(&free_mem, &total_mem);
        cudaSetDevice(prev_device);
        return static_cast<int64_t>(total_mem);
#else
        (void)backend_id;
        return -1;
#endif
    } else if (backend_id.find("metal") == 0) {
        // Metal doesn't expose totalMemory in all SDK versions.
        // Return -1 to indicate this is not available.
        // TODO: Use [device totalMemory] when SDK supports it (macOS 13.0+).
        return -1;
    }
    return -1;
}

int64_t GPUProfiler::query_cuda_vram() const {
#ifdef HAVE_CUDA
    size_t free_mem = 0, total_mem = 0;
    cudaError_t err = cudaMemGetInfo(&free_mem, &total_mem);
    if (err == cudaSuccess) {
        return static_cast<int64_t>(total_mem - free_mem);
    }
#endif
    return -1;
}

int64_t GPUProfiler::query_metal_vram() const {
    // Metal doesn't expose per-process VRAM usage directly.
    // totalMemory (if available) gives the device's total memory, not per-process usage.
    // For now, return -1 to indicate VRAM tracking is not available.
    // TODO: Implement VRAM tracking via MetalMemoryAllocator buffer accounting.
    return -1;
}

void GPUProfiler::export_json(std::ostream& os) const {
    std::lock_guard<std::mutex> lock(mutex_);

    os << "{\n";
    os << "  \"layer_profiles\": [\n";
    for (size_t i = 0; i < layer_profiles_.size(); ++i) {
        const auto& p = layer_profiles_[i];
        os << "    {\n";
        os << "      \"layer_name\": \"" << p.layer_name << "\",\n";
        os << "      \"backend\": \"" << p.backend << "\",\n";
        os << "      \"latency_ms\": " << std::fixed << std::setprecision(4) << p.latency_ms << ",\n";
        os << "      \"gpu_kernel_ms\": " << std::fixed << std::setprecision(4) << p.gpu_kernel_ms << ",\n";
        os << "      \"bytes_transferred\": " << p.bytes_transferred << ",\n";
        os << "      \"memory_bandwidth_GBps\": " << std::fixed << std::setprecision(4) << p.memory_bandwidth_GBps << ",\n";
        os << "      \"throughput_GFLOPS\": " << std::fixed << std::setprecision(4) << p.throughput_GFLOPS << ",\n";
        os << "      \"vram_before\": " << p.vram_before << ",\n";
        os << "      \"vram_after\": " << p.vram_after;
        if (!p.attributes.empty()) {
            os << ",\n      \"attributes\": {";
            bool first = true;
            for (auto& [k, v] : p.attributes) {
                if (!first) os << ", ";
                os << "\"" << k << "\": \"" << v << "\"";
                first = false;
            }
            os << "}";
        }
        os << "\n    }";
        if (i + 1 < layer_profiles_.size()) os << ",";
        os << "\n";
    }
    os << "  ],\n";

    os << "  \"kernel_profiles\": [\n";
    for (size_t i = 0; i < kernel_profiles_.size(); ++i) {
        const auto& p = kernel_profiles_[i];
        os << "    {\n";
        os << "      \"kernel_name\": \"" << p.kernel_name << "\",\n";
        os << "      \"backend\": \"" << p.backend << "\",\n";
        os << "      \"latency_ms\": " << std::fixed << std::setprecision(4) << p.latency_ms << ",\n";
        os << "      \"throughput_GFLOPS\": " << std::fixed << std::setprecision(4) << p.throughput_GFLOPS << ",\n";
        os << "      \"occupancy\": " << std::fixed << std::setprecision(4) << p.occupancy << ",\n";
        os << "      \"bytes_processed\": " << p.bytes_processed << ",\n";
        os << "      \"memory_bandwidth_GBps\": " << std::fixed << std::setprecision(4) << p.memory_bandwidth_GBps;
        if (!p.attributes.empty()) {
            os << ",\n      \"attributes\": {";
            bool first = true;
            for (auto& [k, v] : p.attributes) {
                if (!first) os << ", ";
                os << "\"" << k << "\": \"" << v << "\"";
                first = false;
            }
            os << "}";
        }
        os << "\n    }";
        if (i + 1 < kernel_profiles_.size()) os << ",";
        os << "\n";
    }
    os << "  ]\n";
    os << "}\n";
}

} // namespace mlx_engine
