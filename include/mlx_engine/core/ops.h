#pragma once
#include <memory>
#include <vector>
#include <cmath>
#include <cstring>
#include "mlx_engine/core/operation.h"
#include "mlx_engine/core/program.h"
#include "mlx_engine/core/gradient_tape.h"
#include "mlx_engine/backend/backend.h"

namespace mlx_engine {

// ──────────────────────────────────────────────────────────────────
// Add: C = A + B
// ──────────────────────────────────────────────────────────────────
class AddOp : public IOperation {
private:
    std::vector<Tensor> inputs_;
    std::vector<Tensor> outputs_;
    std::shared_ptr<IBackend> backend_;

public:
    AddOp(Tensor a, Tensor b, Tensor out, std::shared_ptr<IBackend> backend)
        : inputs_{std::move(a), std::move(b)}, outputs_{std::move(out)},
          backend_(std::move(backend)) {}

    const std::vector<Tensor>& inputs() const override { return inputs_; }
    const std::vector<Tensor>& outputs() const override { return outputs_; }

    void evaluate() override {
        auto* a = static_cast<const float*>(inputs_[0].data_ptr());
        auto* b = static_cast<const float*>(inputs_[1].data_ptr());
        auto* c = static_cast<float*>(outputs_[0].data_ptr());
        backend_->dispatch_add(a, b, c, inputs_[0].num_elements());
    }

    std::string name() const override { return "Add"; }
};

// ──────────────────────────────────────────────────────────────────
// Mul: C = A * B
// ──────────────────────────────────────────────────────────────────
class MulOp : public IOperation {
private:
    std::vector<Tensor> inputs_;
    std::vector<Tensor> outputs_;
    std::shared_ptr<IBackend> backend_;

public:
    MulOp(Tensor a, Tensor b, Tensor out, std::shared_ptr<IBackend> backend)
        : inputs_{std::move(a), std::move(b)}, outputs_{std::move(out)},
          backend_(std::move(backend)) {}

    const std::vector<Tensor>& inputs() const override { return inputs_; }
    const std::vector<Tensor>& outputs() const override { return outputs_; }

    void evaluate() override {
        auto* a = static_cast<const float*>(inputs_[0].data_ptr());
        auto* b = static_cast<const float*>(inputs_[1].data_ptr());
        auto* c = static_cast<float*>(outputs_[0].data_ptr());
        backend_->dispatch_mul(a, b, c, inputs_[0].num_elements());
    }

    std::string name() const override { return "Mul"; }
};

// ──────────────────────────────────────────────────────────────────
// Fill: set all elements to scalar
// ──────────────────────────────────────────────────────────────────
class FillOp : public IOperation {
private:
    float value_;
    std::vector<Tensor> inputs_;
    std::vector<Tensor> outputs_;
    std::shared_ptr<IBackend> backend_;

public:
    FillOp(float value, Tensor out, std::shared_ptr<IBackend> backend)
        : value_(value), inputs_(), outputs_{std::move(out)},
          backend_(std::move(backend)) {}

    const std::vector<Tensor>& inputs() const override { return inputs_; }
    const std::vector<Tensor>& outputs() const override { return outputs_; }

    void evaluate() override {
        auto* data = static_cast<float*>(outputs_[0].data_ptr());
        backend_->dispatch_fill(value_, data, outputs_[0].num_elements());
    }

    std::string name() const override { return "Fill"; }
};

// ──────────────────────────────────────────────────────────────────
// Sum: scalar = sum(A)
// ──────────────────────────────────────────────────────────────────
class SumOp : public IOperation {
private:
    std::vector<Tensor> inputs_;
    std::vector<Tensor> outputs_;
    std::shared_ptr<IBackend> backend_;

public:
    SumOp(Tensor input, Tensor out, std::shared_ptr<IBackend> backend)
        : inputs_{std::move(input)}, outputs_{std::move(out)},
          backend_(std::move(backend)) {}

    const std::vector<Tensor>& inputs() const override { return inputs_; }
    const std::vector<Tensor>& outputs() const override { return outputs_; }

    void evaluate() override {
        auto* data = static_cast<const float*>(inputs_[0].data_ptr());
        auto* out = static_cast<float*>(outputs_[0].data_ptr());
        backend_->dispatch_sum(data, out, inputs_[0].num_elements());
    }

    std::string name() const override { return "Sum"; }
};

// ──────────────────────────────────────────────────────────────────
// ReLU: B = max(0, A)
// ──────────────────────────────────────────────────────────────────
class ReluOp : public IOperation {
private:
    std::vector<Tensor> inputs_;
    std::vector<Tensor> outputs_;
    std::shared_ptr<IBackend> backend_;

public:
    ReluOp(Tensor input, Tensor out, std::shared_ptr<IBackend> backend)
        : inputs_{std::move(input)}, outputs_{std::move(out)},
          backend_(std::move(backend)) {}

    const std::vector<Tensor>& inputs() const override { return inputs_; }
    const std::vector<Tensor>& outputs() const override { return outputs_; }

    void evaluate() override {
        auto* data = static_cast<const float*>(inputs_[0].data_ptr());
        auto* out = static_cast<float*>(outputs_[0].data_ptr());
        backend_->dispatch_relu(data, out, inputs_[0].num_elements());
    }

    std::string name() const override { return "Relu"; }
};

// ──────────────────────────────────────────────────────────────────
// Transpose: B = A^T (swap last two dims)
// ──────────────────────────────────────────────────────────────────
class TransposeOp : public IOperation {
private:
    std::vector<Tensor> inputs_;
    std::vector<Tensor> outputs_;
    std::shared_ptr<IBackend> backend_;

public:
    TransposeOp(Tensor input, Tensor out, std::shared_ptr<IBackend> backend)
        : inputs_{std::move(input)}, outputs_{std::move(out)},
          backend_(std::move(backend)) {}

    const std::vector<Tensor>& inputs() const override { return inputs_; }
    const std::vector<Tensor>& outputs() const override { return outputs_; }

    void evaluate() override {
        auto* data = static_cast<const float*>(inputs_[0].data_ptr());
        auto* out = static_cast<float*>(outputs_[0].data_ptr());
        auto shape = inputs_[0].shape().dims;
        int64_t M = shape[shape.size() - 2];
        int64_t N = shape[shape.size() - 1];
        backend_->dispatch_transpose(data, out, M, N);
    }

    std::string name() const override { return "Transpose"; }
};

// ──────────────────────────────────────────────────────────────────
// Negate: B = -A
// ──────────────────────────────────────────────────────────────────
class NegateOp : public IOperation {
private:
    std::vector<Tensor> inputs_;
    std::vector<Tensor> outputs_;
    std::shared_ptr<IBackend> backend_;

public:
    NegateOp(Tensor input, Tensor out, std::shared_ptr<IBackend> backend)
        : inputs_{std::move(input)}, outputs_{std::move(out)},
          backend_(std::move(backend)) {}

    const std::vector<Tensor>& inputs() const override { return inputs_; }
    const std::vector<Tensor>& outputs() const override { return outputs_; }

    void evaluate() override {
        auto* data = static_cast<const float*>(inputs_[0].data_ptr());
        auto* out = static_cast<float*>(outputs_[0].data_ptr());
        backend_->dispatch_negate(data, out, inputs_[0].num_elements());
    }

    std::string name() const override { return "Negate"; }
};

// ──────────────────────────────────────────────────────────────────
// Matmul: C = A @ B
// ──────────────────────────────────────────────────────────────────
class MatmulOp : public IOperation {
private:
    std::vector<Tensor> inputs_;
    std::vector<Tensor> outputs_;
    std::shared_ptr<IBackend> backend_;

public:
    MatmulOp(Tensor a, Tensor b, Tensor out, std::shared_ptr<IBackend> backend)
        : inputs_{std::move(a), std::move(b)}, outputs_{std::move(out)},
          backend_(std::move(backend)) {}

    const std::vector<Tensor>& inputs() const override { return inputs_; }
    const std::vector<Tensor>& outputs() const override { return outputs_; }

    void evaluate() override {
        auto* a = static_cast<const float*>(inputs_[0].data_ptr());
        auto* b = static_cast<const float*>(inputs_[1].data_ptr());
        auto* c = static_cast<float*>(outputs_[0].data_ptr());

        auto a_shape = inputs_[0].shape().dims;
        auto b_shape = inputs_[1].shape().dims;
        int64_t M = a_shape[a_shape.size() - 2];
        int64_t K = a_shape[a_shape.size() - 1];
        int64_t N = b_shape[b_shape.size() - 1];

        backend_->dispatch_matmul(a, b, c, M, K, N);
    }

    std::string name() const override { return "Matmul"; }
};

// ──────────────────────────────────────────────────────────────────
// Factory functions — public API
// ──────────────────────────────────────────────────────────────────
// Note: inputs are taken by const reference so caller retains valid
// tensors for auto-diff tape recording.

inline Tensor make_tensor(Shape shape, DType dtype,
                   std::shared_ptr<IMemoryAllocator> allocator) {
    size_t nbytes = shape.size() * dtype_byte_size(dtype);
    auto buffer = std::make_shared<Buffer>(
        allocator->allocate(nbytes), nbytes,
        allocator->get_device_id(), allocator);
    return Tensor(std::move(shape), dtype, buffer);
}

/**
 * @brief Create a tensor filled with a scalar value (no graph registration).
 */
inline Tensor make_filled_tensor(float value, Shape shape, DType dtype,
                          std::shared_ptr<IMemoryAllocator> allocator,
                          std::shared_ptr<IBackend> backend) {
    auto t = make_tensor(std::move(shape), dtype, allocator);
    auto* data = static_cast<float*>(t.data_ptr());
    backend->dispatch_fill(value, data, t.num_elements());
    return t;
}

inline Tensor add(const Tensor& a, const Tensor& b, Program& prog,
           std::shared_ptr<IMemoryAllocator> allocator,
           std::shared_ptr<IBackend> backend) {
    auto out = make_tensor(a.shape(), a.dtype(), allocator);
    prog.add_op(std::make_shared<AddOp>(a, b, out, backend));
    return out;
}

inline Tensor mul(const Tensor& a, const Tensor& b, Program& prog,
           std::shared_ptr<IMemoryAllocator> allocator,
           std::shared_ptr<IBackend> backend) {
    auto out = make_tensor(a.shape(), a.dtype(), allocator);
    prog.add_op(std::make_shared<MulOp>(a, b, out, backend));
    return out;
}

inline Tensor fill(float value, Shape shape, DType dtype, Program& prog,
            std::shared_ptr<IMemoryAllocator> allocator,
            std::shared_ptr<IBackend> backend) {
    auto out = make_tensor(std::move(shape), dtype, allocator);
    prog.add_op(std::make_shared<FillOp>(value, out, backend));
    return out;
}

inline Tensor matmul(const Tensor& a, const Tensor& b, Program& prog,
              std::shared_ptr<IMemoryAllocator> allocator,
              std::shared_ptr<IBackend> backend) {
    auto a_shape = a.shape().dims;
    auto b_shape = b.shape().dims;
    int64_t M = a_shape[a_shape.size() - 2];
    int64_t N = b_shape[b_shape.size() - 1];
    auto out = make_tensor(Shape{M, N}, a.dtype(), allocator);
    prog.add_op(std::make_shared<MatmulOp>(a, b, out, backend));
    return out;
}

inline Tensor sum(const Tensor& input, Program& prog,
           std::shared_ptr<IMemoryAllocator> allocator,
           std::shared_ptr<IBackend> backend) {
    auto out = make_tensor(Shape{}, DType::FLOAT32, allocator);
    prog.add_op(std::make_shared<SumOp>(input, out, backend));
    return out;
}

inline Tensor relu(const Tensor& input, Program& prog,
            std::shared_ptr<IMemoryAllocator> allocator,
            std::shared_ptr<IBackend> backend) {
    auto out = make_tensor(input.shape(), input.dtype(), allocator);
    prog.add_op(std::make_shared<ReluOp>(input, out, backend));
    return out;
}

inline Tensor transpose(const Tensor& input, Program& prog,
                 std::shared_ptr<IMemoryAllocator> allocator,
                 std::shared_ptr<IBackend> backend) {
    auto shape = input.shape().dims;
    int64_t M = shape[shape.size() - 2];
    int64_t N = shape[shape.size() - 1];
    auto out = make_tensor(Shape{N, M}, input.dtype(), allocator);
    prog.add_op(std::make_shared<TransposeOp>(input, out, backend));
    return out;
}

inline Tensor negate(const Tensor& input, Program& prog,
              std::shared_ptr<IMemoryAllocator> allocator,
              std::shared_ptr<IBackend> backend) {
    auto out = make_tensor(input.shape(), input.dtype(), allocator);
    prog.add_op(std::make_shared<NegateOp>(input, out, backend));
    return out;
}

// ──────────────────────────────────────────────────────────────────
// Tape-aware factory functions — record on gradient tape
// ──────────────────────────────────────────────────────────────────

inline Tensor add_tape(const Tensor& a, const Tensor& b, Program& prog,
           std::shared_ptr<IMemoryAllocator> allocator,
           std::shared_ptr<IBackend> backend, GradientTape& tape) {
    auto out = make_tensor(a.shape(), a.dtype(), allocator);
    prog.add_op(std::make_shared<AddOp>(a, b, out, backend));
    tape.record_add(a, b, out);
    return out;
}

inline Tensor mul_tape(const Tensor& a, const Tensor& b, Program& prog,
           std::shared_ptr<IMemoryAllocator> allocator,
           std::shared_ptr<IBackend> backend, GradientTape& tape) {
    auto out = make_tensor(a.shape(), a.dtype(), allocator);
    prog.add_op(std::make_shared<MulOp>(a, b, out, backend));
    tape.record_mul(a, b, out);
    return out;
}

inline Tensor matmul_tape(const Tensor& a, const Tensor& b, Program& prog,
              std::shared_ptr<IMemoryAllocator> allocator,
              std::shared_ptr<IBackend> backend, GradientTape& tape) {
    auto a_shape = a.shape().dims;
    auto b_shape = b.shape().dims;
    int64_t M = a_shape[a_shape.size() - 2];
    int64_t N = b_shape[b_shape.size() - 1];
    auto out = make_tensor(Shape{M, N}, a.dtype(), allocator);
    prog.add_op(std::make_shared<MatmulOp>(a, b, out, backend));
    tape.record_matmul(a, b, out);
    return out;
}

inline Tensor sum_tape(const Tensor& input, Program& prog,
           std::shared_ptr<IMemoryAllocator> allocator,
           std::shared_ptr<IBackend> backend, GradientTape& tape) {
    auto out = make_tensor(Shape{}, DType::FLOAT32, allocator);
    prog.add_op(std::make_shared<SumOp>(input, out, backend));
    tape.record_sum(input, out);
    return out;
}

inline Tensor relu_tape(const Tensor& input, Program& prog,
            std::shared_ptr<IMemoryAllocator> allocator,
            std::shared_ptr<IBackend> backend, GradientTape& tape) {
    auto out = make_tensor(input.shape(), input.dtype(), allocator);
    prog.add_op(std::make_shared<ReluOp>(input, out, backend));
    tape.record_relu(input, out);
    return out;
}

inline Tensor transpose_tape(const Tensor& input, Program& prog,
                 std::shared_ptr<IMemoryAllocator> allocator,
                 std::shared_ptr<IBackend> backend, GradientTape& tape) {
    auto shape = input.shape().dims;
    int64_t M = shape[shape.size() - 2];
    int64_t N = shape[shape.size() - 1];
    auto out = make_tensor(Shape{N, M}, input.dtype(), allocator);
    prog.add_op(std::make_shared<TransposeOp>(input, out, backend));
    tape.record_transpose(input, out);
    return out;
}

inline Tensor negate_tape(const Tensor& input, Program& prog,
              std::shared_ptr<IMemoryAllocator> allocator,
              std::shared_ptr<IBackend> backend, GradientTape& tape) {
    auto out = make_tensor(input.shape(), input.dtype(), allocator);
    prog.add_op(std::make_shared<NegateOp>(input, out, backend));
    tape.record_negate(input, out);
    return out;
}

} // namespace mlx_engine
