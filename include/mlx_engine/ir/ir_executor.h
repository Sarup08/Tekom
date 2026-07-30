#pragma once
#include <memory>
#include <string>
#include <map>
#include "mlx_engine/ir/ir.h"
#include "mlx_engine/core/program.h"
#include "mlx_engine/core/memory.h"

namespace mlx_engine {

class Tensor;

/**
 * @brief Executes an IRGraph by lowering it to engine Programs.
 */
class IRExecutor {
public:
    explicit IRExecutor(std::shared_ptr<IMemoryAllocator> allocator);

    void bind_shape(const std::string& name, int64_t value);
    std::unique_ptr<Program> compile(const IRGraph& graph);
    void clear();
    Tensor get_output(const std::string& name);
    void set_input(const std::string& name, const Tensor& tensor);

private:
    std::shared_ptr<IMemoryAllocator> allocator_;
    std::map<std::string, int64_t> shape_bindings_;
    std::map<std::string, Tensor> tensors_;

    Shape resolve_shape(const std::vector<std::string>& hints);
};

} // namespace mlx_engine
