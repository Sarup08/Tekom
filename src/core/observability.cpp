#include "mlx_engine/core/observability.h"
#include <iomanip>
#include <sstream>
#include <algorithm>
#include <numeric>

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

} // namespace mlx_engine
