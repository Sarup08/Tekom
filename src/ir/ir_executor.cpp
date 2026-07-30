#include "mlx_engine/ir/ir_executor.h"
#include "mlx_engine/core/ops.h"
#include <stdexcept>

namespace mlx_engine {

IRExecutor::IRExecutor(std::shared_ptr<IMemoryAllocator> allocator,
                       std::shared_ptr<IBackend> backend)
    : allocator_(std::move(allocator)), backend_(std::move(backend)) {}

void IRExecutor::bind_shape(const std::string& name, int64_t value) {
    shape_bindings_[name] = value;
}

Shape IRExecutor::resolve_shape(const std::vector<std::string>& hints) {
    std::vector<int64_t> dims;
    for (auto& hint : hints) {
        auto it = shape_bindings_.find(hint);
        if (it != shape_bindings_.end()) {
            dims.push_back(it->second);
        } else {
            // Try parsing as literal number
            try {
                dims.push_back(std::stoll(hint));
            } catch (...) {
                throw std::runtime_error("Unresolved shape dimension: " + hint);
            }
        }
    }
    return Shape{dims};
}

std::unique_ptr<Program> IRExecutor::compile(const IRGraph& graph) {
    auto prog = std::make_unique<Program>();

    // Merge shape bindings from graph
    for (auto& [name, value] : graph.shape_bindings) {
        shape_bindings_[name] = value;
    }

    // Process each layer
    for (auto& layer : graph.layers) {
        switch (layer.op_type) {
            case IRLayer::OpType::ADD: {
                auto& a = tensors_[layer.input_names[0]];
                auto& b = tensors_[layer.input_names[1]];
                auto out = add(a, b, *prog, allocator_, backend_);
                tensors_[layer.output_names[0]] = out;
                break;
            }
            case IRLayer::OpType::MUL: {
                auto& a = tensors_[layer.input_names[0]];
                auto& b = tensors_[layer.input_names[1]];
                auto out = mul(a, b, *prog, allocator_, backend_);
                tensors_[layer.output_names[0]] = out;
                break;
            }
            case IRLayer::OpType::MATMUL: {
                auto& a = tensors_[layer.input_names[0]];
                auto& b = tensors_[layer.input_names[1]];
                auto out = matmul(a, b, *prog, allocator_, backend_);
                tensors_[layer.output_names[0]] = out;
                break;
            }
            case IRLayer::OpType::IDENTITY: {
                // Input tensor — pass through (user provides via set_input)
                if (layer.input_names.empty()) {
                    // No input specified — skip (input will be set later)
                    break;
                }
                auto& inp = tensors_[layer.input_names[0]];
                tensors_[layer.output_names[0]] = inp;
                break;
            }
            case IRLayer::OpType::WEIGHT: {
                // Pre-computed weight tensor — create it directly from weight_data
                int64_t nelem = 1;
                for (auto d : layer.weight_shape) nelem *= d;
                size_t nbytes = nelem * sizeof(float);
                auto buf = std::make_shared<Buffer>(
                    allocator_->allocate(nbytes), nbytes,
                    allocator_->get_device_id(), allocator_);
                std::memcpy(buf->data, layer.weight_data.data(), nbytes);
                tensors_[layer.output_names[0]] = Tensor(
                    Shape{layer.weight_shape}, DType::FLOAT32, buf);
                break;
            }
            case IRLayer::OpType::RELU: {
                auto& inp = tensors_[layer.input_names[0]];
                auto out = relu(inp, *prog, allocator_, backend_);
                tensors_[layer.output_names[0]] = out;
                break;
            }
            case IRLayer::OpType::RESHAPE: {
                auto& inp = tensors_[layer.input_names[0]];
                auto out_shape = resolve_shape(layer.output_shape_hints);
                auto out = make_tensor(out_shape, inp.dtype(), allocator_);
                size_t nbytes = inp.nbytes();
                std::memcpy(out.data_ptr(), inp.data_ptr(), nbytes);
                tensors_[layer.output_names[0]] = out;
                break;
            }
            case IRLayer::OpType::TRANSPOSE: {
                auto& inp = tensors_[layer.input_names[0]];
                auto out = transpose(inp, *prog, allocator_, backend_);
                tensors_[layer.output_names[0]] = out;
                break;
            }
            case IRLayer::OpType::CONCAT: {
                // Concatenate along last dimension
                std::vector<const float*> inputs;
                for (auto& in_name : layer.input_names) {
                    auto& t = tensors_[in_name];
                    inputs.push_back(static_cast<const float*>(t.data_ptr()));
                }
                // Output shape: same as first input except last dim = sum of last dims
                auto out_shape = tensors_[layer.input_names[0]].shape().dims;
                out_shape.back() = 0;
                for (auto& in_name : layer.input_names) {
                    out_shape.back() += tensors_[in_name].shape().dims.back();
                }
                auto out = make_tensor(Shape{out_shape}, DType::FLOAT32, allocator_);
                auto* out_ptr = static_cast<float*>(out.data_ptr());
                int64_t prefix = 1;
                for (size_t i = 0; i + 1 < out_shape.size(); ++i) prefix *= out_shape[i];
                int64_t offset = 0;
                for (size_t i = 0; i < inputs.size(); ++i) {
                    int64_t dim = tensors_[layer.input_names[i]].shape().dims.back();
                    for (int64_t p = 0; p < prefix; ++p) {
                        std::memcpy(out_ptr + p * out_shape.back() + offset,
                                    inputs[i] + p * dim, dim * sizeof(float));
                    }
                    offset += dim;
                }
                tensors_[layer.output_names[0]] = out;
                break;
            }
            case IRLayer::OpType::LINEAR: {
                // MatMul + optional bias add
                auto& a = tensors_[layer.input_names[0]];
                auto& b = tensors_[layer.input_names[1]];
                auto out = matmul(a, b, *prog, allocator_, backend_);
                // Optional bias
                if (layer.input_names.size() > 2) {
                    auto& bias = tensors_[layer.input_names[2]];
                    out = add(out, bias, *prog, allocator_, backend_);
                }
                tensors_[layer.output_names[0]] = out;
                break;
            }
            default: {
                // Skip unsupported ops for now
                break;
            }
        }
    }

    return prog;
}

Tensor IRExecutor::get_output(const std::string& name) {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        throw std::runtime_error("Output tensor not found: " + name);
    }
    return it->second;
}

void IRExecutor::set_input(const std::string& name, const Tensor& tensor) {
    tensors_[name] = tensor;
}

void IRExecutor::clear() {
    tensors_.clear();
}

} // namespace mlx_engine
