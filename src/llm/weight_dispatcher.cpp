#include "mlx_engine/llm/weight_dispatcher.h"
#include <iostream>
#include <cstring>

namespace mlx_engine {

// ============================================================================
// WeightDispatcher Implementation
// ============================================================================

WeightDispatcher::WeightDispatcher(
    IBackend* backend,
    std::shared_ptr<IMemoryAllocator> allocator)
    : backend_(backend),
      allocator_(std::move(allocator))
{
    if (!backend_) {
        throw std::runtime_error("WeightDispatcher requires a valid backend");
    }
}

void WeightDispatcher::load_weights(const llama_model& model) {
    std::lock_guard<std::mutex> lock(mutex_);

    std::cout << "[WeightDispatcher] Loading weights with quantization awareness..." << std::endl;

    const auto& tensor_names = model.tensor_names();

    for (const auto& name : tensor_names) {
        const auto* tensor_info = model.get_tensor_info(name);
        if (!tensor_info) {
            std::cerr << "[WeightDispatcher] Tensor info not found: " << name << std::endl;
            continue;
        }

        const auto* weight_data = model.get_weight_data(name);
        if (!weight_data) {
            std::cerr << "[WeightDispatcher] Weight data not found: " << name << std::endl;
            continue;
        }

        // Map GGUF tensor name to executor-expected name.
        // GGUF stores: "tok_embeddings.weight", "blk.0.attn_q.weight"
        // Executor expects: "token_embd", "blk.0.attn_q"
        std::string exec_name = gguf_to_executor_name(name);
        load_single_weight(exec_name, *tensor_info, *weight_data);
    }

    std::cout << "[WeightDispatcher] Loaded " << weights_.size() << " weight tensors." << std::endl;
}

std::string WeightDispatcher::gguf_to_executor_name(const std::string& gguf_name) {
    // Strip trailing ".weight" suffix if present (e.g., "tok_embeddings.weight" → "tok_embeddings")
    std::string name = gguf_name;
    constexpr const char* kWeightSuffix = ".weight";
    if (name.size() > strlen(kWeightSuffix) &&
        name.compare(name.size() - strlen(kWeightSuffix), strlen(kWeightSuffix), kWeightSuffix) == 0)
    {
        name = name.substr(0, name.size() - strlen(kWeightSuffix));
    }

    // Map "tok_embeddings" → "token_embd" (executor convention)
    if (name == "tok_embeddings") {
        name = "token_embd";
    }

    return name;
}

void WeightDispatcher::load_single_weight(
    const std::string& name,
    const llama_tensor_info& tensor_info,
    const std::vector<float>& weight_data)
{
    QuantizedWeight qw;
    qw.name = name;
    qw.shape = Shape(tensor_info.shape);
    qw.quant_type = tensor_info.quant;
    qw.dequantized_dtype = tensor_info.dequantized_dtype;
    qw.fp32_data = weight_data;

    std::cout << "[WeightDispatcher] Loading " << name << ": "
              << quant_type_to_string(qw.quant_type)
              << " [";
    for (size_t i = 0; i < qw.shape.dims.size(); ++i) {
        std::cout << qw.shape.dims[i];
        if (i < qw.shape.dims.size() - 1) std::cout << ", ";
    }
    std::cout << "]" << std::endl;

    // For now, all weights are FP32 (dequantized by GGUF parser).
    // In future phases, we will:
    // 1. Preserve raw quantized data (Q4/Q8/FP8)
    // 2. Extract per-row scales for Q4/Q8
    // 3. Store raw data on GPU and dispatch quantized GEMV kernels

    // Allocate GPU memory for FP32 weights
    int64_t n_rows = qw.shape.dims[0];
    int64_t n_cols = (qw.shape.dims.size() > 1) ? qw.shape.dims[1] : 1;
    size_t weight_size = n_rows * n_cols * sizeof(float);

    void* gpu_ptr = allocator_->allocate(weight_size);
    if (!gpu_ptr) {
        std::cerr << "[WeightDispatcher] Failed to allocate GPU memory for " << name << std::endl;
        return;
    }

    // Copy FP32 data to GPU
    std::memcpy(gpu_ptr, weight_data.data(), weight_size);

    // Determine device type from allocator
    std::string device_id = allocator_->get_device_id();
    DeviceType dt = DeviceType::CPU;
    if (device_id.find("cuda") != std::string::npos) {
        dt = DeviceType::CUDA;
    } else if (device_id.find("metal") != std::string::npos) {
        dt = DeviceType::METAL;
    }

    // Create GPU tensor
    auto buffer = std::make_shared<Buffer>(
        gpu_ptr, weight_size,
        device_id,
        allocator_,
        dt,
        ResidencyState::ON_DEVICE,
        false, false, false
    );

    qw.gpu_tensor = Tensor(qw.shape, DType::FLOAT32, buffer);
    weights_[name] = std::move(qw);
}

void WeightDispatcher::dispatch_gemm(
    const std::string& weight_name,
    const float* x,
    float* y,
    int64_t n_rows,
    int64_t n_cols)
{
    std::lock_guard<std::mutex> lock(mutex_);

    auto it = weights_.find(weight_name);
    if (it == weights_.end()) {
        throw std::runtime_error("Weight not found: " + weight_name);
    }

    const QuantizedWeight& qw = it->second;

    // Select GEMV kernel based on quantization type
    switch (qw.quant_type) {
        case llama_quant_type::F32:
        case llama_quant_type::F16: {
            // FP32/F16 path: use matmul (RMSNorm is handled separately)
            const float* W = static_cast<const float*>(qw.gpu_tensor.data_ptr());
            backend_->dispatch_matmul(x, W, y, n_rows, n_cols, n_cols);
            break;
        }

        case llama_quant_type::Q4_0: {
            // Q4_0 path: use dispatch_gemv_q4_0
            // Note: Currently weights are FP32, so this is a fallback
            // In future, will use raw Q4 data with scales
            const float* W = static_cast<const float*>(qw.gpu_tensor.data_ptr());
            backend_->dispatch_matmul(x, W, y, n_rows, n_cols, n_cols);
            break;
        }

        case llama_quant_type::Q8_0: {
            // Q8_0 path: use dispatch_gemv_q8_0
            // Note: Currently weights are FP32, so this is a fallback
            const float* W = static_cast<const float*>(qw.gpu_tensor.data_ptr());
            backend_->dispatch_matmul(x, W, y, n_rows, n_cols, n_cols);
            break;
        }

        case llama_quant_type::FP8_E5M2: {
            // FP8 E5M2 path: use dispatch_gemv_fp8_e5m2
            // Note: Currently weights are FP32, so this is a fallback
            const float* W = static_cast<const float*>(qw.gpu_tensor.data_ptr());
            backend_->dispatch_matmul(x, W, y, n_rows, n_cols, n_cols);
            break;
        }

        default: {
            // Unsupported quantization: dequantize to FP32 and use FP32 kernel
            std::cerr << "[WeightDispatcher] Unsupported quantization type for "
                      << weight_name << ", using FP32 fallback" << std::endl;
            const float* W = static_cast<const float*>(qw.gpu_tensor.data_ptr());
            backend_->dispatch_matmul(x, W, y, n_rows, n_cols, n_cols);
            break;
        }
    }
}

const QuantizedWeight* WeightDispatcher::get_weight(const std::string& name) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = weights_.find(name);
    if (it != weights_.end()) {
        return &it->second;
    }
    return nullptr;
}

bool WeightDispatcher::has_weight(const std::string& name) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return weights_.find(name) != weights_.end();
}

void WeightDispatcher::unload_weights() {
    std::lock_guard<std::mutex> lock(mutex_);
    weights_.clear();
    std::cout << "[WeightDispatcher] Unloaded all weights." << std::endl;
}

size_t WeightDispatcher::total_memory_bytes() const {
    std::lock_guard<std::mutex> lock(mutex_);
    size_t total = 0;
    for (const auto& [name, qw] : weights_) {
        // Check if tensor has valid buffer before calling nbytes()
        if (qw.gpu_tensor.device_type() != DeviceType::UNKNOWN) {
            total += qw.gpu_tensor.nbytes();
        }
    }
    return total;
}

std::string WeightDispatcher::quant_type_to_string(llama_quant_type quant) {
    switch (quant) {
        case llama_quant_type::F32: return "F32";
        case llama_quant_type::F16: return "F16";
        case llama_quant_type::Q4_0: return "Q4_0";
        case llama_quant_type::Q4_1: return "Q4_1";
        case llama_quant_type::Q5_0: return "Q5_0";
        case llama_quant_type::Q5_1: return "Q5_1";
        case llama_quant_type::Q8_0: return "Q8_0";
        case llama_quant_type::Q8_1: return "Q8_1";
        case llama_quant_type::FP8_E5M2: return "FP8_E5M2";
        default: return "Unknown";
    }
}

} // namespace mlx_engine
