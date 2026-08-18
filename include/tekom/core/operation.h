#pragma once
#include <memory>
#include <vector>
#include "tekom/core/tensor.h"

namespace tekom {

/**
 * @brief Abstract interface for all operations.
 *
 * Every op (Add, Mul, Matmul, Conv...) implements this interface.
 * The engine never calls kernels directly — it dispatches through
 * `evaluate()`, which lets us swap in hardware-specific kernels later.
 */
class IOperation {
public:
    virtual ~IOperation() = default;

    /**
     * @brief Input tensors consumed by this op.
     */
    virtual const std::vector<Tensor>& inputs() const = 0;

    /**
     * @brief Output tensors produced by this op.
     */
    virtual const std::vector<Tensor>& outputs() const = 0;

    /**
     * @brief Execute the kernel on the inputs → write results into outputs.
     *
     * The executor calls this in topological order. Each implementation
     * reads from inputs' data_ptr() and writes into outputs' data_ptr().
     */
    virtual void evaluate() = 0;

    /**
     * @brief Human-readable name for debugging/logging.
     */
    virtual std::string name() const = 0;
};

using OpPtr = std::shared_ptr<IOperation>;

} // namespace tekom
