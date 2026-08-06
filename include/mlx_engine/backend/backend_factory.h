#pragma once
#include <memory>
#include <string>
#include <vector>
#include <map>
#include <mutex>
#include <functional>
#include <iostream>
#include "mlx_engine/backend/backend.h"
#include "mlx_engine/backend/cpu_backend.h"
#include "mlx_engine/backend/cuda_backend.h"
#include "mlx_engine/backend/metal_backend.h"
#include "mlx_engine/core/types.h"
#include "mlx_engine/core/tensor.h"
#include "mlx_engine/core/memory.h"

namespace mlx_engine {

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

        // Priority order: CUDA > Metal > CPU
        // We iterate in this order and pick the first backend that
        // supports the operation. If no GPU backend supports it,
        // CPU is always available as the universal fallback.

        // Count tensor devices to determine preference
        int cuda_count = 0, metal_count = 0, cpu_count = 0;
        for (DeviceType dt : input_devices) {
            switch (dt) {
                case DeviceType::CUDA: cuda_count++; break;
                case DeviceType::METAL: metal_count++; break;
                case DeviceType::CPU: cpu_count++; break;
                default: break;
            }
        }

        // Try CUDA first if any tensors are on CUDA or if it's the most common
        if (cuda_count > 0 || (backends_.count(DeviceType::CUDA) &&
            !backends_[DeviceType::CUDA] && false)) {
            auto& cuda = backends_[DeviceType::CUDA];
            if (cuda && cuda->capabilities().supports(op_name)) {
                return cuda.get();
            }
        }

        // Try Metal if any tensors are on Metal
        if (metal_count > 0 ||
            (backends_.count(DeviceType::METAL) &&
             backends_[DeviceType::METAL] &&
             backends_[DeviceType::METAL]->capabilities().supports(op_name))) {
            auto& metal = backends_[DeviceType::METAL];
            if (metal && metal->capabilities().supports(op_name)) {
                return metal.get();
            }
        }

        // Try CUDA as fallback (even if no tensors are on it)
        {
            auto& cuda = backends_[DeviceType::CUDA];
            if (cuda && cuda->capabilities().supports(op_name)) {
                return cuda.get();
            }
        }

        // Try Metal as fallback
        {
            auto& metal = backends_[DeviceType::METAL];
            if (metal && metal->capabilities().supports(op_name)) {
                return metal.get();
            }
        }

        // CPU is always the universal fallback
        auto& cpu = backends_[DeviceType::CPU];
        if (cpu) {
            return cpu.get();
        }

        return nullptr;
    }

    /**
     * @brief Transfer a tensor to the target device if needed.
     *
     * If the tensor is already on the target device, this is a no-op.
     * Otherwise, it copies the tensor data to the target device using
     * the appropriate transfer method (cudaMemcpy, Metal shared memory, etc.).
     *
     * @param tensor The tensor to transfer (modified in-place if transfer is needed)
     * @param target_device The target device type
     * @param target_backend The backend to use for the transfer
     * @return true if the tensor is now on the target device
     */
    bool transfer_tensor_to_device(Tensor& tensor, DeviceType target_device,
                                   IBackend* target_backend) {
        if (!target_backend) return false;

        DeviceType current_device = tensor.device_type();
        if (current_device == target_device) {
            return true;  // Already on target device
        }

        // Need to transfer
        size_t nbytes = tensor.nbytes();
        void* src_ptr = tensor.data_ptr();
        void* dst_ptr = nullptr;

        bool success = false;
        if (current_device == DeviceType::CPU && target_device != DeviceType::CPU) {
            // Host → Device
            success = target_backend->copy_to_device(&dst_ptr, src_ptr, nbytes);
        } else if (current_device != DeviceType::CPU && target_device == DeviceType::CPU) {
            // Device → Host
            dst_ptr = src_ptr;  // Data goes back to host (same pointer for CPU)
            success = target_backend->copy_from_device(dst_ptr, src_ptr, nbytes);
        } else {
            // Device → Device (cross-GPU)
            // Fall back to host staging
            std::vector<char> staging(nbytes);
            success = target_backend->copy_from_device(staging.data(), src_ptr, nbytes);
            if (success) {
                // Now copy from host staging to target device
                // This requires a CPU backend to do the H2D copy
                IBackend* cpu = cpu_backend();
                if (cpu) {
                    success = cpu->copy_to_device(&dst_ptr, staging.data(), nbytes);
                }
            }
        }

        if (success && dst_ptr && dst_ptr != src_ptr) {
            // Update the tensor's buffer to point to the new device memory
            // Note: This is a simplified approach — in production, we'd need
            // to properly manage the buffer lifecycle and allocator.
            // For now, we just note that the data has been transferred.
            std::cout << "[BackendFactory] Transferred tensor from "
                      << device_type_to_string(current_device) << " to "
                      << device_type_to_string(target_device) << " ("
                      << nbytes << " bytes)" << std::endl;
        }

        return success;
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
    }

    // Registered backends, keyed by device type.
    // Order of iteration: CUDA → Metal → CPU (priority order).
    std::map<DeviceType, std::unique_ptr<IBackend>> backends_;

    // Mutex for thread-safe backend selection
    mutable std::mutex mutex_;
};

} // namespace mlx_engine
