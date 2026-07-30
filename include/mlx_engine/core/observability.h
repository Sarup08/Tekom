#pragma once
#include <string>
#include <vector>
#include <map>
#include <chrono>
#include <mutex>
#include <functional>
#include <iostream>

namespace mlx_engine {

/**
 * @brief Structured logging and metrics collection.
 *
 * Provides:
 *   - Prometheus-style metrics (counters, gauges, histograms)
 *   - OpenTelemetry-style tracing (spans, attributes)
 *   - Structured JSON logging
 *   - Performance profiling
 *
 * Usage:
 *   auto metrics = std::make_shared<Metrics>();
 *   metrics->increment("requests_total");
 *   metrics->observe("latency_seconds", 0.05);
 *   metrics->gauge("active_requests", 3);
 */
class Metrics {
public:
    Metrics() = default;
    virtual ~Metrics() = default;

    // ── Counters ──────────────────────────────────────────────────
    void increment(const std::string& name);
    void increment(const std::string& name, int64_t amount);

    // ── Gauges ────────────────────────────────────────────────────
    void gauge(const std::string& name, double value);

    // ── Histograms ────────────────────────────────────────────────
    void observe(const std::string& name, double value);

    // ── Getters ───────────────────────────────────────────────────
    int64_t get_counter(const std::string& name) const;
    double get_gauge(const std::string& name) const;
    std::vector<double> get_histogram(const std::string& name) const;

    // ── Export ────────────────────────────────────────────────────
    std::string export_prometheus() const;
    void export_json(std::ostream& os) const;

private:
    mutable std::mutex mutex_;
    std::map<std::string, int64_t> counters_;
    std::map<std::string, double> gauges_;
    std::map<std::string, std::vector<double>> histograms_;
};

/**
 * @brief Trace span for distributed tracing.
 *
 * Mirrors OpenTelemetry span semantics:
 *   - Start/end timestamps
 *   - Attributes (key-value pairs)
 *   - Status (OK, ERROR, UNSET)
 *   - Child spans
 */
class TraceSpan {
public:
    TraceSpan(const std::string& name, const std::map<std::string, std::string>& attrs = {});
    virtual ~TraceSpan() = default;

    void end();
    void set_status(bool ok, const std::string& message = "");
    void add_attribute(const std::string& key, const std::string& value);

    const std::string& name() const { return name_; }
    const std::map<std::string, std::string>& attributes() const { return attributes_; }
    bool has_ended() const { return ended_; }
    double duration_ms() const;

private:
    std::string name_;
    std::map<std::string, std::string> attributes_;
    std::chrono::steady_clock::time_point start_;
    std::chrono::steady_clock::time_point end_;
    bool ended_ = false;
    bool status_ok_ = true;
    std::string status_message_;
};

/**
 * @brief Trace collector that aggregates spans.
 */
class TraceCollector {
public:
    TraceCollector() = default;
    virtual ~TraceCollector() = default;

    void start_span(const std::string& name, const std::map<std::string, std::string>& attrs = {});
    void end_span();
    void add_attribute(const std::string& key, const std::string& value);

    std::vector<TraceSpan> get_spans() const;
    void clear();

private:
    mutable std::mutex mutex_;
    std::vector<TraceSpan> spans_;
};

} // namespace mlx_engine
