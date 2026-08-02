#pragma once
#include <memory>
#include <string>
#include <map>
#include <vector>
#include "mlx_engine/ir/ir.h"
#include "mlx_engine/core/program.h"
#include "mlx_engine/core/memory.h"
#include "mlx_engine/backend/backend.h"
#include "mlx_engine/backend/cpu_backend.h"

namespace mlx_engine {

class Tensor;

/**
 * @brief Graph optimizer with operator fusion passes.
 */
class GraphOptimizer {
public:
    /**
     * @brief Fuse sequential operations into fused kernels.
     *
     * Identifies patterns like:
     * - RMSNorm + MatMul -> FusedRMSNormGEMV
     * - Add + SwiGLU -> FusedSwiGLU
     */
    static void fuse_ops(Program& graph);
};

/**
 * @brief Executes an IRGraph by lowering it to engine Programs.
 *
 * Supports both CPU and GPU backends. When a GPU backend is provided,
 * operations are dispatched to IBackend methods for hardware acceleration.
 * Falls back to CpuBackend (implementing IBackend) for CPU execution.
 */
class IRExecutor {
public:
    explicit IRExecutor(std::shared_ptr<IMemoryAllocator> allocator);

    /**
     * @brief Set the GPU backend for hardware-accelerated execution.
     * @param backend Pointer to IBackend implementation (CUDA or Metal).
     *                If nullptr, uses the built-in CpuBackend.
     */
    void set_backend(IBackend* backend) { backend_ = backend; }

    void bind_shape(const std::string& name, int64_t value);
    std::unique_ptr<Program> compile(const IRGraph& graph);
    void clear();
    Tensor get_output(const std::string& name);
    void set_input(const std::string& name, const Tensor& tensor);

private:
    std::shared_ptr<IMemoryAllocator> allocator_;
    std::unique_ptr<CpuBackend> cpu_backend_;  // Default CPU backend
    IBackend* backend_ = nullptr;  // GPU backend (optional); falls back to cpu_backend_
    std::map<std::string, int64_t> shape_bindings_;
    std::map<std::string, Tensor> tensors_;

    IBackend* active_backend() const { return backend_ ? backend_ : cpu_backend_.get(); }
    Shape resolve_shape(const std::vector<std::string>& hints);
};

} // namespace mlx_engine
