#pragma once
#include <memory>
#include <vector>
#include <cmath>
#include <cstring>
#include "mlx_engine/core/operation.h"
#include "mlx_engine/core/program.h"
#include "mlx_engine/core/gradient_tape.h"
#include "mlx_engine/backend/backend.h"
#include "mlx_engine/backend/backend_factory.h"

namespace mlx_engine {

// ============================================================================
// Helper: dispatch an operation through the BackendFactory.
//
// This function selects the best backend for the given operation based on
// tensor device locations and backend capabilities, then calls the
// appropriate dispatch method on the selected backend.
//
// The CPU backend is always available as a fallback, so this function
// never returns nullptr in practice.
// ============================================================================
inline IBackend* select_backend_for_op(const std::string& op_name,
                                       const std::vector<Tensor>& inputs) {
    std::vector<DeviceType> input_devices;
    input_devices.reserve(inputs.size());
    for (const auto& t : inputs) {
        input_devices.push_back(t.device_type());
    }
    return BackendFactory::instance().select_backend(op_name, input_devices);
}

// ============================================================================
// Add: C = A + B
// ============================================================================
class AddOp : public IOperation {
private:
    std::vector<Tensor> inputs_;
    std::vector<Tensor> outputs_;

public:
    AddOp(Tensor a, Tensor b, Tensor out)
        : inputs_{std::move(a), std::move(b)}, outputs_{std::move(out)} {}

    const std::vector<Tensor>& inputs() const override { return inputs_; }
    const std::vector<Tensor>& outputs() const override { return outputs_; }

    void evaluate() override {
        auto* a = static_cast<const float*>(inputs_[0].data_ptr());
        auto* b = static_cast<const float*>(inputs_[1].data_ptr());
        auto* c = static_cast<float*>(outputs_[0].data_ptr());
        int64_t n = inputs_[0].num_elements();

        // Dispatch through BackendFactory for device-aware execution
        IBackend* backend = select_backend_for_op("add", inputs_);
        if (backend) {
            backend->dispatch_add(a, b, c, n);
        } else {
            // Fallback to static Backend (should never happen — CPU is always available)
            Backend::dispatch_add(a, b, c, n);
        }
    }

    std::string name() const override { return "Add"; }
};

// ============================================================================
// Mul: C = A * B
// ============================================================================
class MulOp : public IOperation {
private:
    std::vector<Tensor> inputs_;
    std::vector<Tensor> outputs_;

public:
    MulOp(Tensor a, Tensor b, Tensor out)
        : inputs_{std::move(a), std::move(b)}, outputs_{std::move(out)} {}

    const std::vector<Tensor>& inputs() const override { return inputs_; }
    const std::vector<Tensor>& outputs() const override { return outputs_; }

    void evaluate() override {
        auto* a = static_cast<const float*>(inputs_[0].data_ptr());
        auto* b = static_cast<const float*>(inputs_[1].data_ptr());
        auto* c = static_cast<float*>(outputs_[0].data_ptr());
        int64_t n = inputs_[0].num_elements();

        IBackend* backend = select_backend_for_op("mul", inputs_);
        if (backend) {
            backend->dispatch_mul(a, b, c, n);
        } else {
            Backend::dispatch_mul(a, b, c, n);
        }
    }

    std::string name() const override { return "Mul"; }
};

// ============================================================================
// Fill: set all elements to scalar
// ============================================================================
class FillOp : public IOperation {
private:
    float value_;
    std::vector<Tensor> inputs_;
    std::vector<Tensor> outputs_;

public:
    FillOp(float value, Tensor out)
        : value_(value), inputs_(), outputs_{std::move(out)} {}

    const std::vector<Tensor>& inputs() const override { return inputs_; }
    const std::vector<Tensor>& outputs() const override { return outputs_; }

    void evaluate() override {
        auto* data = static_cast<float*>(outputs_[0].data_ptr());
        int64_t n = outputs_[0].num_elements();

        IBackend* backend = select_backend_for_op("fill", outputs_);
        if (backend) {
            backend->dispatch_fill(value_, data, n);
        } else {
            Backend::dispatch_fill(value_, data, n);
        }
    }

    std::string name() const override { return "Fill"; }
};

// ============================================================================
// Sum: scalar = sum(A)
// ============================================================================
class SumOp : public IOperation {
private:
    std::vector<Tensor> inputs_;
    std::vector<Tensor> outputs_;

public:
    SumOp(Tensor input, Tensor out)
        : inputs_{std::move(input)}, outputs_{std::move(out)} {}

    const std::vector<Tensor>& inputs() const override { return inputs_; }
    const std::vector<Tensor>& outputs() const override { return outputs_; }

    void evaluate() override {
        auto* data = static_cast<const float*>(inputs_[0].data_ptr());
        auto* out = static_cast<float*>(outputs_[0].data_ptr());
        int64_t n = inputs_[0].num_elements();

        // Sum is a basic operation — use static Backend directly
        Backend::dispatch_sum(data, out, n);
    }

    std::string name() const override { return "Sum"; }
};

// ============================================================================
// ReLU: B = max(0, A)
// ============================================================================
class ReluOp : public IOperation {
private:
    std::vector<Tensor> inputs_;
    std::vector<Tensor> outputs_;

public:
    ReluOp(Tensor input, Tensor out)
        : inputs_{std::move(input)}, outputs_{std::move(out)} {}

    const std::vector<Tensor>& inputs() const override { return inputs_; }
    const std::vector<Tensor>& outputs() const override { return outputs_; }

    void evaluate() override {
        auto* data = static_cast<const float*>(inputs_[0].data_ptr());
        auto* out = static_cast<float*>(outputs_[0].data_ptr());
        int64_t n = inputs_[0].num_elements();

        // ReLU is a basic operation — use static Backend directly
        Backend::dispatch_relu(data, out, n);
    }

    std::string name() const override { return "Relu"; }
};

// ============================================================================
// Transpose: B = A^T (swap last two dims)
// ============================================================================
class TransposeOp : public IOperation {
private:
    std::vector<Tensor> inputs_;
    std::vector<Tensor> outputs_;

public:
    TransposeOp(Tensor input, Tensor out)
        : inputs_{std::move(input)}, outputs_{std::move(out)} {}

    const std::vector<Tensor>& inputs() const override { return inputs_; }
    const std::vector<Tensor>& outputs() const override { return outputs_; }

    void evaluate() override {
        auto* data = static_cast<const float*>(inputs_[0].data_ptr());
        auto* out = static_cast<float*>(outputs_[0].data_ptr());
        auto shape = inputs_[0].shape().dims;
        int64_t M = shape[shape.size() - 2];
        int64_t N = shape[shape.size() - 1];

        // Transpose is a basic operation — use static Backend directly
        Backend::dispatch_transpose(data, out, M, N);
    }

    std::string name() const override { return "Transpose"; }
};

// ============================================================================
// Negate: B = -A
// ============================================================================
class NegateOp : public IOperation {
private:
    std::vector<Tensor> inputs_;
    std::vector<Tensor> outputs_;

public:
    NegateOp(Tensor input, Tensor out)
        : inputs_{std::move(input)}, outputs_{std::move(out)} {}

    const std::vector<Tensor>& inputs() const override { return inputs_; }
    const std::vector<Tensor>& outputs() const override { return outputs_; }

    void evaluate() override {
        auto* data = static_cast<const float*>(inputs_[0].data_ptr());
        auto* out = static_cast<float*>(outputs_[0].data_ptr());
        int64_t n = inputs_[0].num_elements();

        // Negate is a basic operation — use static Backend directly
        Backend::dispatch_negate(data, out, n);
    }

    std::string name() const override { return "Negate"; }
};

// ============================================================================
// Matmul: C = A @ B
// ============================================================================
class MatmulOp : public IOperation {
private:
    std::vector<Tensor> inputs_;
    std::vector<Tensor> outputs_;

public:
    MatmulOp(Tensor a, Tensor b, Tensor out)
        : inputs_{std::move(a), std::move(b)}, outputs_{std::move(out)} {}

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

        IBackend* backend = select_backend_for_op("matmul", inputs_);
        if (backend) {
            backend->dispatch_matmul(a, b, c, M, K, N);
        } else {
            Backend::dispatch_matmul(a, b, c, M, K, N);
        }
    }

    std::string name() const override { return "Matmul"; }
};

// ============================================================================
// Factory functions — public API
// ============================================================================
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
                           std::shared_ptr<IMemoryAllocator> allocator) {
    auto t = make_tensor(std::move(shape), dtype, allocator);
    auto* data = static_cast<float*>(t.data_ptr());
    IBackend* backend = select_backend_for_op("fill", {});
    if (backend) {
        backend->dispatch_fill(value, data, t.num_elements());
    } else {
        Backend::dispatch_fill(value, data, t.num_elements());
    }
    return t;
}

inline Tensor add(const Tensor& a, const Tensor& b, Program& prog,
           std::shared_ptr<IMemoryAllocator> allocator) {
    auto out = make_tensor(a.shape(), a.dtype(), allocator);
    prog.add_op(std::make_shared<AddOp>(a, b, out));
    return out;
}

inline Tensor mul(const Tensor& a, const Tensor& b, Program& prog,
           std::shared_ptr<IMemoryAllocator> allocator) {
    auto out = make_tensor(a.shape(), a.dtype(), allocator);
    prog.add_op(std::make_shared<MulOp>(a, b, out));
    return out;
}

inline Tensor fill(float value, Shape shape, DType dtype, Program& prog,
            std::shared_ptr<IMemoryAllocator> allocator) {
    auto out = make_tensor(std::move(shape), dtype, allocator);
    prog.add_op(std::make_shared<FillOp>(value, out));
    return out;
}

inline Tensor matmul(const Tensor& a, const Tensor& b, Program& prog,
              std::shared_ptr<IMemoryAllocator> allocator) {
    auto a_shape = a.shape().dims;
    auto b_shape = b.shape().dims;
    int64_t M = a_shape[a_shape.size() - 2];
    int64_t N = b_shape[b_shape.size() - 1];
    auto out = make_tensor(Shape{M, N}, a.dtype(), allocator);
    prog.add_op(std::make_shared<MatmulOp>(a, b, out));
    return out;
}

inline Tensor sum(const Tensor& input, Program& prog,
           std::shared_ptr<IMemoryAllocator> allocator) {
    auto out = make_tensor(Shape{}, DType::FLOAT32, allocator);
    prog.add_op(std::make_shared<SumOp>(input, out));
    return out;
}

inline Tensor relu(const Tensor& input, Program& prog,
            std::shared_ptr<IMemoryAllocator> allocator) {
    auto out = make_tensor(input.shape(), input.dtype(), allocator);
    prog.add_op(std::make_shared<ReluOp>(input, out));
    return out;
}

inline Tensor transpose(const Tensor& input, Program& prog,
                 std::shared_ptr<IMemoryAllocator> allocator) {
    auto shape = input.shape().dims;
    int64_t M = shape[shape.size() - 2];
    int64_t N = shape[shape.size() - 1];
    auto out = make_tensor(Shape{N, M}, input.dtype(), allocator);
    prog.add_op(std::make_shared<TransposeOp>(input, out));
    return out;
}

inline Tensor negate(const Tensor& input, Program& prog,
              std::shared_ptr<IMemoryAllocator> allocator) {
    auto out = make_tensor(input.shape(), input.dtype(), allocator);
    prog.add_op(std::make_shared<NegateOp>(input, out));
    return out;
}

// ============================================================================
// RMSNorm: y = x / sqrt(mean(x*x) + eps)
// ============================================================================
class RMSNormOp : public IOperation {
private:
    float eps_;
    std::vector<Tensor> inputs_;
    std::vector<Tensor> outputs_;

public:
    RMSNormOp(Tensor input, Tensor out, float eps = 1e-6f)
        : eps_(eps), inputs_{std::move(input)}, outputs_{std::move(out)} {}

    const std::vector<Tensor>& inputs() const override { return inputs_; }
    const std::vector<Tensor>& outputs() const override { return outputs_; }

    void evaluate() override {
        auto* x = static_cast<const float*>(inputs_[0].data_ptr());
        auto* y = static_cast<float*>(outputs_[0].data_ptr());
        int64_t hidden_dim = inputs_[0].num_elements();

        IBackend* backend = select_backend_for_op("rms_norm", inputs_);
        if (backend) {
            backend->dispatch_rms_norm(x, y, hidden_dim, eps_);
        } else {
            Backend::dispatch_rms_norm(x, y, hidden_dim, eps_);
        }
    }

    std::string name() const override { return "RMSNorm"; }
};

inline Tensor rms_norm(const Tensor& input, Program& prog,
                std::shared_ptr<IMemoryAllocator> allocator, float eps = 1e-6f) {
    auto out = make_tensor(input.shape(), input.dtype(), allocator);
    prog.add_op(std::make_shared<RMSNormOp>(input, out, eps));
    return out;
}

// ============================================================================
// SwiGLU: y = x * sigmoid(x) * gate
// ============================================================================
class SwiGLUOp : public IOperation {
private:
    std::vector<Tensor> inputs_;
    std::vector<Tensor> outputs_;

public:
    SwiGLUOp(Tensor x, Tensor gate, Tensor out)
        : inputs_{std::move(x), std::move(gate)}, outputs_{std::move(out)} {}

    const std::vector<Tensor>& inputs() const override { return inputs_; }
    const std::vector<Tensor>& outputs() const override { return outputs_; }

    void evaluate() override {
        auto* x = static_cast<const float*>(inputs_[0].data_ptr());
        auto* gate = static_cast<const float*>(inputs_[1].data_ptr());
        auto* y = static_cast<float*>(outputs_[0].data_ptr());
        int64_t hidden_dim = inputs_[0].num_elements();

        IBackend* backend = select_backend_for_op("swiglu", inputs_);
        if (backend) {
            backend->dispatch_swiglu(x, gate, y, hidden_dim);
        } else {
            Backend::dispatch_swiglu(x, gate, y, hidden_dim);
        }
    }

    std::string name() const override { return "SwiGLU"; }
};

inline Tensor swiglu(const Tensor& x, const Tensor& gate, Program& prog,
               std::shared_ptr<IMemoryAllocator> allocator) {
    auto out = make_tensor(x.shape(), x.dtype(), allocator);
    prog.add_op(std::make_shared<SwiGLUOp>(x, gate, out));
    return out;
}

// ============================================================================
// Tape-aware factory functions — record on gradient tape
// ============================================================================

inline Tensor add_tape(const Tensor& a, const Tensor& b, Program& prog,
           std::shared_ptr<IMemoryAllocator> allocator, GradientTape& tape) {
    auto out = make_tensor(a.shape(), a.dtype(), allocator);
    prog.add_op(std::make_shared<AddOp>(a, b, out));
    tape.record_add(a, b, out);
    return out;
}

inline Tensor mul_tape(const Tensor& a, const Tensor& b, Program& prog,
           std::shared_ptr<IMemoryAllocator> allocator, GradientTape& tape) {
    auto out = make_tensor(a.shape(), a.dtype(), allocator);
    prog.add_op(std::make_shared<MulOp>(a, b, out));
    tape.record_mul(a, b, out);
    return out;
}

inline Tensor matmul_tape(const Tensor& a, const Tensor& b, Program& prog,
              std::shared_ptr<IMemoryAllocator> allocator, GradientTape& tape) {
    auto a_shape = a.shape().dims;
    auto b_shape = b.shape().dims;
    int64_t M = a_shape[a_shape.size() - 2];
    int64_t N = b_shape[b_shape.size() - 1];
    auto out = make_tensor(Shape{M, N}, a.dtype(), allocator);
    prog.add_op(std::make_shared<MatmulOp>(a, b, out));
    tape.record_matmul(a, b, out);
    return out;
}

inline Tensor sum_tape(const Tensor& input, Program& prog,
           std::shared_ptr<IMemoryAllocator> allocator, GradientTape& tape) {
    auto out = make_tensor(Shape{}, DType::FLOAT32, allocator);
    prog.add_op(std::make_shared<SumOp>(input, out));
    tape.record_sum(input, out);
    return out;
}

inline Tensor relu_tape(const Tensor& input, Program& prog,
            std::shared_ptr<IMemoryAllocator> allocator, GradientTape& tape) {
    auto out = make_tensor(input.shape(), input.dtype(), allocator);
    prog.add_op(std::make_shared<ReluOp>(input, out));
    tape.record_relu(input, out);
    return out;
}

inline Tensor transpose_tape(const Tensor& input, Program& prog,
                 std::shared_ptr<IMemoryAllocator> allocator, GradientTape& tape) {
    auto shape = input.shape().dims;
    int64_t M = shape[shape.size() - 2];
    int64_t N = shape[shape.size() - 1];
    auto out = make_tensor(Shape{N, M}, input.dtype(), allocator);
    prog.add_op(std::make_shared<TransposeOp>(input, out));
    tape.record_transpose(input, out);
    return out;
}

inline Tensor negate_tape(const Tensor& input, Program& prog,
              std::shared_ptr<IMemoryAllocator> allocator, GradientTape& tape) {
    auto out = make_tensor(input.shape(), input.dtype(), allocator);
    prog.add_op(std::make_shared<NegateOp>(input, out));
    tape.record_negate(input, out);
    return out;
}

} // namespace mlx_engine
