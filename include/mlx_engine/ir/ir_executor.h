#pragma once
#include <memory>
#include <string>
#include <map>
#include "mlx_engine/ir/ir.h"
#include "mlx_engine/core/program.h"
#include "mlx_engine/core/memory.h"
#include "mlx_engine/backend/backend.h"

namespace mlx_engine {

class Tensor;

/**
 * @brief Executes an IRGraph by lowering it to engine Programs.
 *
 * Takes a parsed IRGraph, resolves dynamic shapes, allocates tensors,
 * and builds a Program with backend-dispatched ops.
 *
 * This is the bridge between model format (ONNX) and execution (backend kernels).
 */
class IRExecutor {
public:
    IRExecutor(std::shared_ptr<IMemoryAllocator> allocator,
               std::shared_ptr<IBackend> backend);

    /**
     * @brief Bind dynamic shape names to runtime values.
     * E.g., bind("batch", 32) for batch_size=32.
     */
    void bind_shape(const std::string& name, int64_t value);

    /**
     * @brief Compile IRGraph into an executable Program.
     * Returns the program ready for sync().
     */
    std::unique_ptr<Program> compile(const IRGraph& graph);

    /**
     * @brief Clear all cached tensors (call before re-compiling with new inputs).
     */
    void clear();

    /**
     * @brief Get output tensor by name after execution.
     */
    Tensor get_output(const std::string& name);

    /**
     * @brief Set input tensor by name.
     */
    void set_input(const std::string& name, const Tensor& tensor);

private:
    std::shared_ptr<IMemoryAllocator> allocator_;
    std::shared_ptr<IBackend> backend_;
    std::map<std::string, int64_t> shape_bindings_;
    std::map<std::string, Tensor> tensors_;

    // Resolve a shape hint (may contain symbolic names)
    Shape resolve_shape(const std::vector<std::string>& hints);
};

} // namespace mlx_engine
