#include "tekom/runtime/weight_dispatcher.h"
#include <iostream>
#include <cstring>

namespace tekom {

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
    qw.raw_data = tensor_info.raw_data;

    std::cout << "[WeightDispatcher] Loading " << name << ": "
              << quant_type_to_string(qw.quant_type)
              << " [";
    for (size_t i = 0; i < qw.shape.dims.size(); ++i) {
        std::cout << qw.shape.dims[i];
        if (i < qw.shape.dims.size() - 1) std::cout << ", ";
    }
    std::cout << "]" << std::endl;

    // Phase 6.16 audit (source-backed): the quantized GEMV branches in
    // dispatch_gemm() are currently UNREACHABLE in normal transformer
    // execution. The real loading path (llama_model::parse_gguf ->
    // GgufParser) dequantizes every tensor to FP32 eagerly and records
    // llama_quant_type::F32 for every tensor, so:
    //   - qw.quant_type is always F32 for file-loaded models;
    //   - qw.raw_data and qw.scales are never populated by this loader;
    //   - the FP8/Q4/Q8 kernel paths in the backends exist and are
    //     unit-tested directly, but production execution always takes the
    //     FP32 path (or the dequantized-fallback path when a quantized
    //     kernel is unavailable).
    // This is a documented architectural limitation, not a bug: the
    // quantized branches are exercised by tests via
    // llama_model::set_weight_data()/set_tensor_quant(), and they remain
    // correct for when raw quantized bytes are preserved in a future phase.
    // Do not treat the "For now, all weights are FP32" behavior as a
    // silent fallback: it is the only path the loader currently produces.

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

    // Phase 6.20: preserve the raw quantized bytes on-device so the per-quant
    // GEMV kernels can consume them directly, without an FP32 dequantize round
    // trip. Follows the same allocator/buffer pattern as gpu_tensor above so
    // raw_gpu_tensor->data_ptr() is the correct device pointer for CPU (host)
    // and, in Phase 1, CUDA/Metal. Only allocated when raw bytes are present
    // (real quantized tensors from the GGUF loader); the eager-FP32 test path
    // leaves raw_data empty and therefore raw_gpu_tensor null.
    if (!qw.raw_data.empty()) {
        void* raw_gpu_ptr = allocator_->allocate(qw.raw_data.size());
        if (raw_gpu_ptr) {
            std::memcpy(raw_gpu_ptr, qw.raw_data.data(), qw.raw_data.size());
            auto raw_buffer = std::make_shared<Buffer>(
                raw_gpu_ptr, qw.raw_data.size(),
                device_id,
                allocator_,
                dt,
                ResidencyState::ON_DEVICE,
                false, false, false
            );
            // Shape is informational for GEMV (dims are passed explicitly);
            // report the byte length so nbytes()/memory accounting is sane.
            qw.raw_gpu_tensor = std::make_shared<Tensor>(
                Shape({1, static_cast<int64_t>(qw.raw_data.size())}),
                DType::UINT8, raw_buffer);
        }
    }

    weights_[name] = std::move(qw);
}

void WeightDispatcher::dispatch_gemm(
    const std::string& weight_name,
    const float* x,
    float* y,
    int64_t M,
    int64_t K,
    int64_t N)
{
    std::lock_guard<std::mutex> lock(mutex_);

    auto it = weights_.find(weight_name);
    if (it == weights_.end()) {
        throw std::runtime_error("Weight not found: " + weight_name);
    }

    const QuantizedWeight& qw = it->second;

    // Phase 6.20: route single-token (M == 1) GEMV calls to per-quantization
    // GEMV kernels that consume the preserved raw bytes directly, avoiding the
    // eager FP32 dequantize. Gated on the backend's gemv capability (CPU has
    // real kernels in Phase 0; CUDA/Metal in Phase 1) plus raw data being
    // present, so any call that lacks a matching kernel keeps the FP32 matmul
    // fallback below.
    bool has_gemv_kernel = (qw.quant_type == llama_quant_type::Q4_0 ||
                            qw.quant_type == llama_quant_type::Q8_0 ||
                            qw.quant_type == llama_quant_type::FP8_E5M2 ||
                            qw.quant_type == llama_quant_type::Q1_0 ||
                            qw.quant_type == llama_quant_type::Q2_0 ||
                            qw.quant_type == llama_quant_type::Q2_1 ||
                            qw.quant_type == llama_quant_type::Q3_0 ||
                            qw.quant_type == llama_quant_type::Q3_1 ||
                            qw.quant_type == llama_quant_type::Q4_1 ||
                            qw.quant_type == llama_quant_type::Q5_0 ||
                            qw.quant_type == llama_quant_type::Q5_1 ||
                            qw.quant_type == llama_quant_type::Q6_0 ||
                            qw.quant_type == llama_quant_type::Q8_1 ||
                            qw.quant_type == llama_quant_type::FP8_E4M3 ||
                            qw.quant_type == llama_quant_type::IQ8_S ||
                            qw.quant_type == llama_quant_type::Q2_K ||
                            qw.quant_type == llama_quant_type::Q3_K ||
                            qw.quant_type == llama_quant_type::Q4_K ||
                            qw.quant_type == llama_quant_type::Q5_K ||
                            qw.quant_type == llama_quant_type::Q6_K ||
                            qw.quant_type == llama_quant_type::Q8_K ||
                            qw.quant_type == llama_quant_type::IQ2_XXS ||
                            qw.quant_type == llama_quant_type::IQ2_XS ||
                            qw.quant_type == llama_quant_type::IQ2_S ||
                            qw.quant_type == llama_quant_type::IQ3_XXS ||
                            qw.quant_type == llama_quant_type::IQ3_S ||
                            qw.quant_type == llama_quant_type::IQ1_S ||
                            qw.quant_type == llama_quant_type::IQ1_M ||
                            qw.quant_type == llama_quant_type::IQ4_NL ||
                            qw.quant_type == llama_quant_type::IQ4_XS);
    if (M == 1 && backend_->capabilities().gemv &&
        has_gemv_kernel && !qw.raw_data.empty() &&
        qw.raw_gpu_tensor != nullptr) {
        backend_->dispatch_gemv(
            static_cast<QuantType>(static_cast<uint8_t>(qw.quant_type)),
            static_cast<const uint8_t*>(qw.raw_gpu_tensor->data_ptr()),
            x, y, N, K);
        return;
    }

    // Phase 6.16 bug fix: backend dispatch_matmul(A, B, C, M, K, N) computes
    // C = A @ B with B laid out as [K, N]. Weights are stored as [N, K]
    // (rows = outputs), so for non-square weights passing the raw pointer
    // produced silently wrong results (the bug was invisible for square
    // weights, which is how production models exercised it). Transpose into
    // a scratch buffer for the matmul.
    // Weights are stored as [N, K] (rows = outputs). The matmul kernel reads B
    // as [K, N] (B[k*N + n]), so the weight must be transposed into [K, N]
    // regardless of shape — a square weight is still stored output-row-major and
    // would be silently transposed the wrong way if passed raw.
    std::vector<float> wt;
    const float* W = static_cast<const float*>(qw.gpu_tensor.data_ptr());
    wt.resize(static_cast<size_t>(K) * N);
    for (int64_t k = 0; k < K; ++k) {
        for (int64_t n = 0; n < N; ++n) {
            wt[static_cast<size_t>(k) * N + n] = W[static_cast<size_t>(n) * K + k];
        }
    }
    W = wt.data();

    // Select GEMM kernel based on quantization type
    switch (qw.quant_type) {
        case llama_quant_type::F32:
        case llama_quant_type::F16: {
            // FP32/F16 path: use matmul
            backend_->dispatch_matmul(x, W, y, M, K, N);
            break;
        }

        case llama_quant_type::Q4_0: {
            // Q4_0 path: use dispatch_gemv_q4_0
            // Note: Currently weights are FP32, so this is a fallback
            // In future, will use raw Q4 data with scales
            backend_->dispatch_matmul(x, W, y, M, K, N);
            break;
        }

        case llama_quant_type::Q8_0: {
            // Q8_0 path: use dispatch_gemv_q8_0
            // Note: Currently weights are FP32, so this is a fallback
            backend_->dispatch_matmul(x, W, y, M, K, N);
            break;
        }

        case llama_quant_type::FP8_E5M2: {
            // FP8 E5M2 path: use dispatch_gemv_fp8_e5m2
            // Note: Currently weights are FP32, so this is a fallback
            backend_->dispatch_matmul(x, W, y, M, K, N);
            break;
        }

        default: {
            // Unsupported quantization: dequantize to FP32 and use FP32 kernel
            std::cerr << "[WeightDispatcher] Unsupported quantization type for "
                      << weight_name << ", using FP32 fallback" << std::endl;
            backend_->dispatch_matmul(x, W, y, M, K, N);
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

} // namespace tekom
