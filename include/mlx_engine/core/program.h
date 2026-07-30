#pragma once
#include <memory>
#include <vector>
#include <algorithm>
#include <iostream>
#include <numeric>
#include <map>
#include "mlx_engine/core/operation.h"
#include "mlx_engine/core/gradient_tape.h"

namespace mlx_engine {

/**
 * @brief Lazy execution graph — collects operations and runs them in order.
 *
 * MLX-style lazy evaluation:
 *   - Factory functions (add, mul, matmul) REGISTER ops here but don't execute.
 *   - Calling sync()/eval() walks the graph and dispatches kernels.
 *
 * This enables:
 *   - Kernel fusion (future: merge consecutive elementwise ops)
 *   - Memory planning (future: reuse dead buffers)
 *   - Multi-device scheduling (future: group ops by device)
 */
class Program {
private:
    std::vector<OpPtr> ops_;
    GradientTape* tape_ = nullptr;  // Optional gradient tape for autograd

public:
    /**
     * @brief Default constructor (no autograd).
     */
    Program() = default;

    /**
     * @brief Construct with an autograd tape.
     */
    explicit Program(GradientTape& tape) : tape_(&tape) {}

    /**
     * @brief Register an operation into the graph.
     *
     * Ops are executed in insertion order, which is guaranteed to be
     * topologically valid because each op's inputs come from earlier ops.
     */
    void add_op(OpPtr op) {
        ops_.push_back(std::move(op));
    }

    /**
     * @brief Execute all registered operations in order.
     *
     * This is the only point where kernels actually run.
     * After sync(), all output tensors contain valid data.
     */
    void sync() {
        for (auto& op : ops_) {
            op->evaluate();
        }
        std::cout << "[Program] Executed " << ops_.size() << " operations." << std::endl;
    }

    /**
     * @brief Clear the graph after execution (for one-shot use).
     */
    void clear() {
        ops_.clear();
    }

    /**
     * @brief Snapshot mul inputs for backward pass.
     *
     * Must be called after sync() and before backward() to capture
     * original input values needed for multiplication gradients.
     */
    void snapshot_mul_inputs() {
        if (tape_) {
            tape_->snapshot_mul_inputs();
        }
    }

    size_t op_count() const { return ops_.size(); }
    GradientTape* tape() const { return tape_; }
};

} // namespace mlx_engine
