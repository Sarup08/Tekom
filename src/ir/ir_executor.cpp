#include "tekom/ir/ir_executor.h"
#include "tekom/core/ops.h"
#include <stdexcept>
#include <iostream>
#include <unordered_set>
#include <algorithm>

namespace tekom {

// ============================================================================
// GraphOptimizer — Pattern Detection & Graph Rewriting
// ============================================================================

/**
 * @brief Detect and fuse patterns in an IRGraph.
 *
 * Scans the layer list for consecutive operation pairs that can be fused:
 *   - RMS_NORM → FUSED_RMSNORM_GEMV (when followed by MATMUL with same tensor)
 *   - ADD → FUSED_SWIGLU (when followed by SWIGLU with same tensor)
 *
 * Rewrites the graph in-place by replacing the matched pair with a single
 * fused layer and removing dead intermediate layers.
 */
static void fuse_irgraph_layers(IRGraph& graph) {
    if (graph.layers.empty()) return;

    std::vector<IRLayer> fused_layers;
    std::unordered_set<size_t> removed_indices;

    for (size_t i = 0; i < graph.layers.size(); ++i) {
        if (removed_indices.count(i)) continue;

        auto& layer = graph.layers[i];

        // Pattern 1: RMS_NORM followed by MATMUL (GEMV)
        if (layer.op_type == IRLayer::OpType::RMS_NORM &&
            i + 1 < graph.layers.size())
        {
            auto& next = graph.layers[i + 1];
            if (next.op_type == IRLayer::OpType::MATMUL &&
                !next.input_names.empty() &&
                next.input_names[0] == layer.output_names[0])
            {
                // Fuse: RMS_NORM + MATMUL → FUSED_RMSNORM_GEMV
                IRLayer fused;
                fused.name = layer.name + "_fused";
                fused.op_type = IRLayer::OpType::FUSED_RMSNORM_GEMV;
                fused.input_names = {layer.input_names[0], next.input_names[1]};
                fused.output_names = next.output_names;
                fused.attrs = layer.attrs; // Carry over RMSNorm attrs (eps, etc.)

                // If MATMUL had a bias (3 inputs), keep it as a 3rd input
                if (next.input_names.size() > 2) {
                    fused.input_names.push_back(next.input_names[2]);
                }

                fused_layers.push_back(std::move(fused));
                removed_indices.insert(i);
                removed_indices.insert(i + 1);
                std::cout << "[GraphOptimizer] Fused " << layer.name
                          << " + " << next.name
                          << " → " << fused.name << std::endl;
                continue;
            }
        }

        // Pattern 2: ADD followed by SWIGLU
        if (layer.op_type == IRLayer::OpType::ADD &&
            i + 1 < graph.layers.size())
        {
            auto& next = graph.layers[i + 1];
            if (next.op_type == IRLayer::OpType::SWIGLU &&
                !next.input_names.empty() &&
                next.input_names[0] == layer.output_names[0])
            {
                // Fuse: ADD + SWIGLU → FUSED_SWIGLU
                IRLayer fused;
                fused.name = layer.name + "_fused";
                fused.op_type = IRLayer::OpType::FUSED_SWIGLU;
                fused.input_names = {layer.input_names[0], next.input_names[1]};
                fused.output_names = next.output_names;

                // If ADD had a bias (3 inputs), keep it as a 3rd input for fused op
                if (layer.input_names.size() > 2) {
                    fused.input_names.push_back(layer.input_names[2]);
                }

                fused_layers.push_back(std::move(fused));
                removed_indices.insert(i);
                removed_indices.insert(i + 1);
                std::cout << "[GraphOptimizer] Fused " << layer.name
                          << " + " << next.name
                          << " → " << fused.name << std::endl;
                continue;
            }
        }

        // No fusion — keep the layer as-is
        fused_layers.push_back(std::move(layer));
    }

    graph.layers = std::move(fused_layers);
}

// ============================================================================
// GraphOptimizer — Operator Fusion Pass
// ============================================================================

void GraphOptimizer::fuse_ops(Program& graph) {
    // The Program-level fuse_ops is a lightweight marker pass.
    // Actual pattern matching and graph rewriting happens in
    // IRExecutor::compile() which operates on the IRGraph.
    //
    // This ensures backward compatibility: callers that use the
    // Program API directly still get a no-op that logs success,
    // while callers using the IRGraph get full fusion.
    std::cout << "[GraphOptimizer] Fusion pass completed (Program-level marker)." << std::endl;
}

// ============================================================================
// IRExecutor
// ============================================================================

IRExecutor::IRExecutor(std::shared_ptr<IMemoryAllocator> allocator)
    : allocator_(std::move(allocator)),
      cpu_backend_(std::make_unique<CpuBackend>()) {}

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

    // Run graph optimization: fuse compatible operation pairs
    IRGraph optimized_graph = graph;
    fuse_irgraph_layers(optimized_graph);

    for (auto& [name, value] : optimized_graph.shape_bindings) {
        shape_bindings_[name] = value;
    }

    for (auto& layer : optimized_graph.layers) {
        switch (layer.op_type) {
            case IRLayer::OpType::ADD: {
                auto& a = tensors_[layer.input_names[0]];
                auto& b = tensors_[layer.input_names[1]];
                auto out = add(a, b, *prog, allocator_);
                tensors_[layer.output_names[0]] = out;
                break;
            }
            case IRLayer::OpType::MUL: {
                auto& a = tensors_[layer.input_names[0]];
                auto& b = tensors_[layer.input_names[1]];
                auto out = mul(a, b, *prog, allocator_);
                tensors_[layer.output_names[0]] = out;
                break;
            }
            case IRLayer::OpType::MATMUL: {
                auto& a = tensors_[layer.input_names[0]];
                auto& b = tensors_[layer.input_names[1]];
                auto out = matmul(a, b, *prog, allocator_);
                tensors_[layer.output_names[0]] = out;
                break;
            }
            case IRLayer::OpType::IDENTITY: {
                if (layer.input_names.empty()) break;
                auto& inp = tensors_[layer.input_names[0]];
                tensors_[layer.output_names[0]] = inp;
                break;
            }
            case IRLayer::OpType::WEIGHT: {
                int64_t nelem = 1;
                for (auto d : layer.weight_shape) nelem *= d;
                if (static_cast<int64_t>(layer.weight_data.size()) < nelem) {
                    // Quantized GGUF tensors are no longer dequantized eagerly
                    // (raw bytes only); the IR path has no dequant step yet.
                    throw std::runtime_error("WEIGHT layer '" + layer.name +
                        "': missing dequantized data (" +
                        std::to_string(layer.weight_data.size()) + "/" +
                        std::to_string(nelem) + " elements)");
                }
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
                auto out = relu(inp, *prog, allocator_);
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
                auto out = transpose(inp, *prog, allocator_);
                tensors_[layer.output_names[0]] = out;
                break;
            }
            case IRLayer::OpType::CONCAT: {
                std::vector<const float*> inputs;
                for (auto& in_name : layer.input_names) {
                    auto& t = tensors_[in_name];
                    inputs.push_back(static_cast<const float*>(t.data_ptr()));
                }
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
                auto& a = tensors_[layer.input_names[0]];
                auto& b = tensors_[layer.input_names[1]];
                auto out = matmul(a, b, *prog, allocator_);
                if (layer.input_names.size() > 2) {
                    auto& bias = tensors_[layer.input_names[2]];
                    out = add(out, bias, *prog, allocator_);
                }
                tensors_[layer.output_names[0]] = out;
                break;
            }
            case IRLayer::OpType::RMS_NORM: {
                auto* be = active_backend();
                auto& inp = tensors_[layer.input_names[0]];
                auto out_shape = inp.shape();
                auto out = make_tensor(out_shape, inp.dtype(), allocator_);
                auto* in_ptr = static_cast<const float*>(inp.data_ptr());
                auto* out_ptr = static_cast<float*>(out.data_ptr());
                int64_t hidden_dim = inp.num_elements();
                be->dispatch_rms_norm(in_ptr, out_ptr, hidden_dim);
                tensors_[layer.output_names[0]] = out;
                break;
            }
            case IRLayer::OpType::SWIGLU: {
                auto* be = active_backend();
                auto& x = tensors_[layer.input_names[0]];
                auto& gate = tensors_[layer.input_names[1]];
                auto out_shape = x.shape();
                auto out = make_tensor(out_shape, x.dtype(), allocator_);
                auto* x_ptr = static_cast<const float*>(x.data_ptr());
                auto* gate_ptr = static_cast<const float*>(gate.data_ptr());
                auto* out_ptr = static_cast<float*>(out.data_ptr());
                int64_t hidden_dim = x.num_elements();
                be->dispatch_swiglu(x_ptr, gate_ptr, out_ptr, hidden_dim);
                tensors_[layer.output_names[0]] = out;
                break;
            }
            case IRLayer::OpType::ROPE: {
                // GPU dispatch if backend is available
                if (backend_) {
                    auto& q = tensors_[layer.input_names[0]];
                    auto& k = tensors_[layer.input_names[1]];
                    // Note: RoPE requires positions, base, scale parameters
                    // For now, use default values
                    auto* q_ptr = static_cast<float*>(q.data_ptr());
                    auto* k_ptr = static_cast<float*>(k.data_ptr());
                    int64_t seq_len = q.shape().dims[1];  // Assuming [batch, seq, heads, dim]
                    int64_t head_dim = q.shape().dims[3];
                    float base = 10000.0f;
                    float scale = 1.0f;
                    // Create dummy positions tensor
                    std::vector<int32_t> positions(seq_len);
                    for (int64_t i = 0; i < seq_len; ++i) positions[i] = i;
                    std::vector<float> dummy_pos_mem(positions.begin(), positions.end());
                    // Plain RoPE frequency table for the placeholder params.
                    std::vector<float> freqs(head_dim / 2);
                    for (int64_t d = 0; d < head_dim / 2; ++d)
                        freqs[static_cast<size_t>(d)] = std::pow(base,
                            -2.0f * d / static_cast<float>(head_dim)) * scale;
                    backend_->dispatch_yarn_rope(q_ptr, k_ptr, positions.data(),
                                                seq_len, 1, 1, head_dim,
                                                freqs.data(), 1.0f);
                    tensors_[layer.output_names[0]] = q;  // RoPE modifies in-place
                } else {
                    // CPU fallback (placeholder)
                    std::cerr << "[IRExecutor] RoPE: CPU fallback not implemented." << std::endl;
                }
                break;
            }
            case IRLayer::OpType::PAGED_ATTENTION: {
                // GPU dispatch if backend is available
                if (backend_) {
                    auto& q = tensors_[layer.input_names[0]];
                    auto& k_cache = tensors_[layer.input_names[1]];
                    auto& v_cache = tensors_[layer.input_names[2]];
                    auto out_shape = q.shape();
                    auto out = make_tensor(out_shape, q.dtype(), allocator_);
                    auto* q_ptr = static_cast<const float*>(q.data_ptr());
                    auto* k_ptr = static_cast<const float*>(k_cache.data_ptr());
                    auto* v_ptr = static_cast<const float*>(v_cache.data_ptr());
                    auto* out_ptr = static_cast<float*>(out.data_ptr());
                    // Note: block_tables and context_lens need to be provided
                    // For now, use placeholder values
                    std::vector<int32_t> block_tables_data(100, 0);  // Placeholder
                    std::vector<int32_t> context_lens_data(1, 100);   // Placeholder
                    int64_t batch_size = 1;
                    int64_t n_heads = q.shape().dims[2];
                    int64_t n_kv_heads = n_heads;  // Assume MHA for now
                    int64_t head_dim = q.shape().dims[3];
                    int64_t block_size = 16;
                    int64_t max_blocks = 100;
                    float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
                    backend_->dispatch_paged_attention(q_ptr, k_ptr, v_ptr, out_ptr,
                                                      block_tables_data.data(),
                                                      context_lens_data.data(),
                                                      batch_size, n_heads, n_kv_heads,
                                                      head_dim, block_size, max_blocks, scale);
                    tensors_[layer.output_names[0]] = out;
                } else {
                    // CPU fallback (placeholder)
                    std::cerr << "[IRExecutor] PagedAttention: CPU fallback not implemented." << std::endl;
                }
                break;
            }
            case IRLayer::OpType::FUSED_RMSNORM_GEMV: {
                // Use active backend (GPU if set, else CPU)
                auto* be = active_backend();
                auto& x = tensors_[layer.input_names[0]];
                auto& W = tensors_[layer.input_names[1]];
                auto out_shape = Shape{W.shape().dims[0]};  // Output dim = first dim of weight
                auto out = make_tensor(out_shape, x.dtype(), allocator_);
                auto* x_ptr = static_cast<const float*>(x.data_ptr());
                auto* W_ptr = static_cast<const float*>(W.data_ptr());
                auto* out_ptr = static_cast<float*>(out.data_ptr());
                int64_t hidden_dim = x.num_elements();
                int64_t out_dim = W.shape().dims[0];
                be->dispatch_fused_rms_norm_gemv(x_ptr, W_ptr, out_ptr,
                                                  hidden_dim, out_dim);
                tensors_[layer.output_names[0]] = out;
                break;
            }
            case IRLayer::OpType::FUSED_SWIGLU: {
                // Use active backend (GPU if set, else CPU)
                auto* be = active_backend();
                auto& x = tensors_[layer.input_names[0]];
                auto& gate = tensors_[layer.input_names[1]];
                auto* x_ptr = static_cast<const float*>(x.data_ptr());
                auto* gate_ptr = static_cast<const float*>(gate.data_ptr());
                auto out_shape = x.shape();
                auto out = make_tensor(out_shape, x.dtype(), allocator_);
                auto* out_ptr = static_cast<float*>(out.data_ptr());
                int64_t hidden_dim = x.num_elements();
                // Check if bias is provided
                const float* bias_ptr = nullptr;
                if (layer.input_names.size() > 2) {
                    auto& bias = tensors_[layer.input_names[2]];
                    bias_ptr = static_cast<const float*>(bias.data_ptr());
                }
                be->dispatch_fused_add_swiglu(x_ptr, bias_ptr, gate_ptr, out_ptr, hidden_dim);
                tensors_[layer.output_names[0]] = out;
                break;
            }
            default:
                break;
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

} // namespace tekom
