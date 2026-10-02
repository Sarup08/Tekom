#pragma once

#include <memory>
#include <string>
#include <vector>
#include <map>
#include <cstdint>

#include "tekom/core/memory.h"
#include "tekom/core/tensor.h"
#include "tekom/backend/backend.h"
#include "tekom/model/llama_model.h"

namespace tekom {

/**
 * @brief Quantization-aware weight metadata.
 *
 * Stores the raw quantized weight data, per-row scale factors (for Q4/Q8),
 * and the quantization type. This allows the WeightDispatcher to select
 * the appropriate GEMV kernel without dequantizing on the host.
 */
struct QuantizedWeight {
    std::string name;
    Shape shape;
    llama_quant_type quant_type;
    DType dequantized_dtype;

    // Raw quantized data (if quantized)
    std::vector<uint8_t> raw_data;

    // Per-row scale factors (for Q4_0, Q8_0)
    std::vector<float> scales;

    // Dequantized FP32 data (fallback for unsupported quant types)
    std::vector<float> fp32_data;

    // GPU-resident tensor (populated after load_weights)
    Tensor gpu_tensor;
    Tensor gpu_scales;  // For quantized weights

    // Device-resident copy of raw_data for GEMV kernels (empty until loaded).
    std::shared_ptr<Tensor> raw_gpu_tensor;
};

/**
 * @brief WeightDispatcher — quantization-aware weight management.
 *
 * Responsibilities:
 *   - Load model weights with quantization awareness
 *   - Store quantization metadata (type, scales, raw data)
 *   - Select appropriate GEMV kernel based on quantization type
 *   - Manage GPU-resident weight tensors
 *
 * Design:
 *   - Preserves quantization info from GGUF/Safetensors
 *   - Stores raw quantized data when possible (Q4/Q8/FP8)
 *   - Falls back to FP32 dequantization for unsupported types
 *   - Provides dispatch_gemm() that selects kernel automatically
 *
 * Quantization support:
 *   - FP32: Direct GEMV with float weights
 *   - FP16/BF16: Dequantize to FP32 (or use dedicated kernels in future)
 *   - Q4_0: dispatch_gemv_q4_0 with per-row scales
 *   - Q8_0: dispatch_gemv_q8_0 with per-row scales
 *   - FP8 E5M2: dispatch_gemv_fp8_e5m2
 *   - Others: Dequantize to FP32 as fallback
 */
class WeightDispatcher {
public:
    /**
     * @brief Construct a WeightDispatcher.
     * @param backend GPU backend for kernel dispatch
     * @param allocator Memory allocator for GPU tensors
     */
    WeightDispatcher(IBackend* backend, std::shared_ptr<IMemoryAllocator> allocator);

    /**
     * @brief Load all model weights with quantization awareness.
     * @param model The model to load weights from
     */
    void load_weights(const llama_model& model);

    /**
     * @brief Map a GGUF tensor name to the executor's expected weight name.
     *
     * GGUF files store weights with names like "tok_embeddings.weight" and
     * "blk.0.attn_q.weight". The TransformerExecutor expects names like
     * "token_embd" and "blk.0.attn_q". This method performs the conversion.
     *
     * @param gguf_name Original GGUF tensor name
     * @return Executor-compatible weight name
     */
    static std::string gguf_to_executor_name(const std::string& gguf_name);

    /**
     * @brief Dispatch a GEMM operation with automatic quantization handling.
     *
     * Computes y = x @ W^T where:
     *   - x = [M, K]
     *   - W = [N, K] (weight stored as [out_features, in_features])
     *   - y = [M, N]
     *
     * Selects the appropriate kernel based on the weight's quantization type:
     *   - FP32: dispatch_matmul
     *   - Q4_0: dispatch_gemv_q4_0
     *   - Q8_0: dispatch_gemv_q8_0
     *   - FP8 E5M2: dispatch_gemv_fp8_e5m2
     *   - Others: Dequantize to FP32 and use FP32 kernel
     *
     * @param weight_name Name of the weight tensor
     * @param x Input vector [M, K]
     * @param y Output vector [M, N]
     * @param M Number of rows (output rows)
     * @param K Number of columns in x / rows in W^T
     * @param N Number of columns in output / rows in W
     */
    void dispatch_gemm(
        const std::string& weight_name,
        const float* x,
        float* y,
        int64_t M,
        int64_t K,
        int64_t N);

    /**
     * @brief Get a weight tensor by name.
     * @param name Weight tensor name
     * @return The quantized weight metadata, or nullptr if not found
     */
    const QuantizedWeight* get_weight(const std::string& name) const;

    /**
     * @brief Check if a weight tensor is loaded.
     * @param name Weight tensor name
     * @return true if loaded
     */
    bool has_weight(const std::string& name) const;

    /**
     * @brief Unload all weights from GPU.
     */
    void unload_weights();

    /**
     * @brief Get total GPU memory used by weights.
     * @return Memory in bytes
     */
    size_t total_memory_bytes() const;

private:
    IBackend* backend_;
    std::shared_ptr<IMemoryAllocator> allocator_;
    std::map<std::string, QuantizedWeight> weights_;
    mutable std::mutex mutex_;

    /**
     * @brief Load a single weight tensor with quantization handling.
     * @param name Tensor name
     * @param tensor_info Tensor metadata from model
     * @param weight_data Raw weight data (dequantized FP32)
     */
    void load_single_weight(
        const std::string& name,
        const llama_tensor_info& tensor_info,
        const std::vector<float>& weight_data);

    /**
     * @brief Map llama_quant_type to a human-readable string.
     */
    static std::string quant_type_to_string(llama_quant_type quant);
};

} // namespace tekom
