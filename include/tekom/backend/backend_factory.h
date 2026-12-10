#pragma once
#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <map>
#include <mutex>
#include <iostream>
#include "tekom/backend/backend.h"
#include "tekom/backend/cpu/cpu_backend.h"
#include "tekom/backend/cuda/cuda_backend.h"
#include "tekom/backend/metal/metal_backend.h"

namespace tekom {

/**
 * @brief Singleton that manages available backends and selects the best one.
 *
 * The BackendFactory is the central routing layer between operations and
 * device-specific backends. It:
 *
 *   1. Detects which backends are available (CUDA, Metal, CPU) at startup.
 *   2. Selects the best backend for each operation based on:
 *      - Tensor device locations (prefer the device where most tensors live)
 *      - Kernel capabilities (prefer backends that support the requested op)
 *      - Quantization type (quantized ops may require CPU dequantization first)
 *      - Device availability (skip unavailable backends)
 *   3. Provides transparent CPU fallback for any operation not supported
 *      by GPU backends.
 *
 * Thread safety: The factory is thread-safe for concurrent select_backend
 * calls. Backend registration happens once at construction.
 *
 * Usage:
 *   auto& factory = BackendFactory::instance();
 *   IBackend* backend = factory.select_backend("matmul", {tensor_a, tensor_b});
 *   backend->dispatch_matmul(a_ptr, b_ptr, c_ptr, M, K, N);
 */
class BackendFactory {
public:
    /**
     * @brief Get the singleton instance.
     *
     * Constructs the factory on first call, detecting available backends.
     * Subsequent calls return the same instance.
     */
    static BackendFactory& instance() {
        static BackendFactory factory;
        return factory;
    }

    /**
     * @brief Select the best backend for an operation.
     *
     * This is the main entry point for backend selection. It:
     *   1. Checks which backends support the requested operation.
     *   2. Prefers the backend where most input tensors reside.
     *   3. Falls back to CPU if no GPU backend supports the operation.
     *
     * @param op_name Operation name (e.g., "add", "matmul", "flash_attention")
     * @param input_devices Device types of input tensors (empty = CPU preferred)
     * @return The best available backend, or nullptr if none can handle it.
     *         Never returns nullptr in practice — CPU is always the fallback.
     */
    IBackend* select_backend(const std::string& op_name,
                             const std::vector<DeviceType>& input_devices = {}) {
        std::lock_guard<std::mutex> lock(mutex_);

        // Count tensor devices to determine preference.
        // We prefer the backend where the majority of input tensors already
        // reside, to minimize unnecessary data transfers.
        int cuda_count = 0, metal_count = 0, cpu_count = 0;
        for (DeviceType dt : input_devices) {
            switch (dt) {
                case DeviceType::CUDA: cuda_count++; break;
                case DeviceType::METAL: metal_count++; break;
                case DeviceType::CPU: cpu_count++; break;
                default: break;
            }
        }

        // Determine preferred device based on tensor residency.
        // Priority: the device with the most tensors wins.
        // Ties are broken by: CUDA > Metal > CPU.
        DeviceType preferred = DeviceType::CPU;
        if (cuda_count > metal_count && cuda_count > cpu_count) {
            preferred = DeviceType::CUDA;
        } else if (metal_count > cuda_count && metal_count > cpu_count) {
            preferred = DeviceType::METAL;
        }

        // Try preferred backend first, then fall back through the priority
        // chain: preferred → CUDA → Metal → CPU.
        // CPU is always registered, so this loop always returns a valid backend.
        static const DeviceType fallback_order[] = {
            preferred, DeviceType::CUDA, DeviceType::METAL, DeviceType::CPU
        };

        for (DeviceType dt : fallback_order) {
            auto it = backends_.find(dt);
            if (it == backends_.end() || !it->second) continue;
            if (it->second->capabilities().supports(op_name)) {
                return it->second.get();
            }
        }

        // Should never reach here — CPU is always registered with full capabilities.
        return nullptr;
    }

    /**
     * @brief Select the best backend, simplified version (no device info).
     *
     * When no device information is available, this method prefers
     * CUDA > Metal > CPU based on availability and capabilities.
     */
    IBackend* select_backend(const std::string& op_name) {
        return select_backend(op_name, {});
    }

    /**
     * @brief Select the best available backend overall (no per-op/device info).
     *
     * Priority: CUDA > Metal > CPU. Returns the first available backend.
     * CPU is always registered, so this never returns nullptr.
     */
    IBackend* best_backend() const {
        std::lock_guard<std::mutex> lock(mutex_);
        if (has_force_) return backends_.at(forced_).get();  // TEKOM_BACKEND pin
        if (IBackend* b = cuda_backend()) return b;
        if (IBackend* b = metal_backend()) return b;
        return cpu_backend();
    }

    /**
     * @brief Get the CPU backend (always available).
     */
    IBackend* cpu_backend() const {
        auto it = backends_.find(DeviceType::CPU);
        return (it != backends_.end()) ? it->second.get() : nullptr;
    }

    /**
     * @brief Get the CUDA backend if available.
     */
    IBackend* cuda_backend() const {
        auto it = backends_.find(DeviceType::CUDA);
        return (it != backends_.end() && it->second) ? it->second.get() : nullptr;
    }

    /**
     * @brief Get the Metal backend if available.
     */
    IBackend* metal_backend() const {
        auto it = backends_.find(DeviceType::METAL);
        return (it != backends_.end() && it->second) ? it->second.get() : nullptr;
    }

    /**
     * @brief Get all registered backends.
     */
    const std::map<DeviceType, std::unique_ptr<IBackend>>& backends() const {
        return backends_;
    }

    /**
     * @brief Check if a specific device type is available.
     */
    bool is_device_available(DeviceType dt) const {
        auto it = backends_.find(dt);
        return (it != backends_.end() && it->second != nullptr);
    }

    /**
     * @brief Get a human-readable summary of available backends.
     */
    std::string summary() const {
        std::string s = "[BackendFactory] Available backends:\n";
        for (auto& [dt, backend] : backends_) {
            if (!backend) continue;
            s += "  - " + backend->backend_id()
               + " (" + device_type_to_string(dt) + ")";
            KernelCapability caps = backend->capabilities();
            s += " [supports: ";
            bool first = true;
            if (caps.add) { s += "add"; first = false; }
            if (caps.matmul) { s += (first ? std::string("") : std::string(", ")) + "matmul"; first = false; }
            if (caps.flash_attention) { s += (first ? std::string("") : std::string(", ")) + "flash_attn"; first = false; }
            if (caps.fused_rms_norm_gemv) { s += (first ? std::string("") : std::string(", ")) + "fused_rms_norm_gemv"; first = false; }
            if (first) { s += "basic"; }
            s += "]\n";
        }
        return s;
    }

private:
    BackendFactory() {
        initialize_backends();
    }

    BackendFactory(const BackendFactory&) = delete;
    BackendFactory& operator=(const BackendFactory&) = delete;

    /**
     * @brief Detect and register available backends.
     *
     * Order of detection:
     *   1. CUDA — if ENABLE_CUDA and CUDA runtime is available
     *   2. Metal — if on Apple platform and Metal is available
     *   3. CPU — always available (last resort)
     */
    void initialize_backends() {
        // CUDA backend
#ifdef HAVE_CUDA
        if (CudaBackend::is_available()) {
            backends_.emplace(DeviceType::CUDA, std::unique_ptr<IBackend>(static_cast<IBackend*>(new CudaBackend(0))));
            std::cout << "[BackendFactory] Registered CUDA backend: "
                      << backends_[DeviceType::CUDA]->backend_id() << std::endl;
        } else {
            std::cout << "[BackendFactory] CUDA not available, skipping." << std::endl;
        }
#endif

        // Metal backend
        if (MetalBackend::is_available()) {
            backends_.emplace(DeviceType::METAL, std::unique_ptr<IBackend>(static_cast<IBackend*>(new MetalBackend())));
            std::cout << "[BackendFactory] Registered Metal backend: "
                      << backends_[DeviceType::METAL]->backend_id() << std::endl;
        } else {
            std::cout << "[BackendFactory] Metal not available, skipping." << std::endl;
        }

        // CPU backend — always available as the universal fallback
        backends_.emplace(DeviceType::CPU, std::unique_ptr<IBackend>(static_cast<IBackend*>(new CpuBackend())));
        std::cout << "[BackendFactory] Registered CPU backend: "
                  << backends_[DeviceType::CPU]->backend_id() << std::endl;

        // TEKOM_BACKEND pin (cpu|metal|cuda, case-insensitive): oracle
        // comparisons need the engine on a reproducible backend — best_backend()
        // (the engine's single dispatch point) then returns only that backend,
        // and weights/KV land on its allocator. An unknown value or one naming
        // an unavailable backend fails loudly HERE: a knob that silently
        // ignores its value would make comparison runs quietly untrustworthy.
        if (const char* env = std::getenv("TEKOM_BACKEND")) {
            std::string v(env);
            std::transform(v.begin(), v.end(), v.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            DeviceType dt;
            if (v == "cpu") dt = DeviceType::CPU;
            else if (v == "metal") dt = DeviceType::METAL;
            else if (v == "cuda") dt = DeviceType::CUDA;
            else throw std::runtime_error("TEKOM_BACKEND must be one of: cpu, metal, cuda (got '" + std::string(env) + "')");
            auto it = backends_.find(dt);
            if (it == backends_.end() || !it->second) {
                throw std::runtime_error(std::string("TEKOM_BACKEND='") + v +
                                         "' requested, but that backend is not available on this machine");
            }
            forced_ = dt;
            has_force_ = true;
            std::cout << "[BackendFactory] TEKOM_BACKEND=" << v << " — pinned to "
                      << it->second->backend_id() << std::endl;
        }
    }

    // Registered backends, keyed by device type.
    // Order of iteration: CUDA → Metal → CPU (priority order).
    std::map<DeviceType, std::unique_ptr<IBackend>> backends_;

    // TEKOM_BACKEND pin (set in initialize_backends; only when the named
    // backend registered successfully).
    DeviceType forced_ = DeviceType::CPU;
    bool has_force_ = false;

    // Mutex for thread-safe backend selection
    mutable std::mutex mutex_;
};

} // namespace tekom
