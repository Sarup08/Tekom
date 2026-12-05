#pragma once

#include <memory>
#include <string>
#include <vector>
#include <map>
#include <unordered_map>
#include <cstdint>

#include "tekom/core/memory.h"
#include "tekom/core/tensor.h"
#include "tekom/backend/backend.h"
#include "tekom/model/llama_model.h"

namespace tekom {

/**
 * @brief Quantization-aware weight metadata.
 *
 * Stores the quantization type and the device-resident weight representation.
 * Per the "4x FP32 memory" fix, a quantized tensor keeps only its raw bytes
 * on device (raw_gpu_tensor) — no per-tensor FP32 copy. decode (M==1) runs
 * the native GEMV kernel on the raw bytes; prefill (M>1) dequantizes into a
 * single shared scratch buffer (see WeightDispatcher) and matmuls.
 */
struct QuantizedWeight {
    std::string name;
    Shape shape;
    llama_quant_type quant_type;
    DType dequantized_dtype;

    // Per-row scale factors (for Q4_0, Q8_0)
    std::vector<float> scales;

    // FP32-resident tensor. Populated for float types (F32/F16/BF16), for the
    // token_embd exception (row-gathered, no quantized gather kernel), and for
    // quantized weights loaded without raw bytes (test-hook path). Empty for
    // raw-only quantized weights — those dequantize on demand.
    Tensor gpu_tensor;
    Tensor gpu_scales;  // For quantized weights

    // Device-resident copy of the raw quant bytes for GEMV kernels.
    // Populated only for quantized tensors that carry raw bytes; nullptr for
    // everything else.
    std::shared_ptr<Tensor> raw_gpu_tensor;
};

/**
 * @brief WeightDispatcher — quantization-aware weight management.
 *
 * Responsibilities:
 *   - Load model weights with quantization awareness
 *   - Store quantization metadata (type, scales)
 *   - Select appropriate GEMV kernel based on quantization type
 *   - Manage device-resident weight tensors
 *
 * Placement rule (per tensor, decided at load):
 *   - float types (F32/F16/BF16)      -> FP32 gpu_tensor
 *   - quantized + raw bytes present   -> raw_gpu_tensor only (no FP32 copy)
 *   - quantized + no raw bytes        -> FP32 gpu_tensor (test-hook fallback)
 *   - "token_embd" (embedding table)  -> always FP32 gpu_tensor (row-gathered
 *     on every token; a quantized embedding is dequantized once at load)
 *   - "per_layer_token_embd" (PLE engram, gather-only) -> DISK-RESIDENT under
 *     a zero-copy parse: the borrowed mmap bytes are wrapped WITHOUT upload
 *     (null-allocator Buffer + owner kept in borrowed_owners_); dequant_rows
 *     reads them host-side. Eager parses fall back to the upload copy.
 *
 * Quantization support:
 *   - FP32: native matmul
 *   - Q4_0/Q8_0/FP8_E5M2 and all K/IQ quants: native GEMV kernel on the raw
 *     device bytes for M==1; shared-scratch dequant + matmul for M>1
 *   - Others: matmul on the FP32 view (see placement rule)
 */
class WeightDispatcher {
public:
    /**
     * @brief Construct a WeightDispatcher.
     * @param backend GPU backend for kernel dispatch
     * @param allocator Memory allocator for device tensors (the backend's own
     *        allocator, so weights land on the backend's device)
     */
    WeightDispatcher(IBackend* backend, std::shared_ptr<IMemoryAllocator> allocator);

    /**
     * @brief Load all model weights with quantization awareness.
     * @param model The model to load weights from. Non-const: after each
     *        raw-only (quantized) tensor's device upload succeeds, its host
     *        raw bytes are released (release_tensor) so host and device
     *        copies don't co-reside for the whole upload (the 2x-file-size
     *        load peak). FP32-resident host data is kept (model stays
     *        re-loadable / inspectable).
     * @param name_map gguf-name -> executor-name renames, applied after the
     *        ".weight" suffix strip (the ModelGraph's naming axis; an empty
     *        map passes names through unchanged).
     */
    void load_weights(llama_model& model,
                      const std::unordered_map<std::string, std::string>& name_map = {});

    /**
     * @brief Dispatch a GEMM operation with automatic quantization handling.
     *
     * Computes y = x @ W^T where:
     *   - x = [M, K]
     *   - W = [N, K] (weight stored as [out_features, in_features])
     *   - y = [M, N]
     *
     * Kernel selection:
     *   - M == 1 with a matching GEMV kernel and raw device bytes present:
     *     native per-quant GEMV on the raw bytes (decode hot path)
     *   - otherwise: matmul on an FP32 view of the weight — gpu_tensor when
     *     present, else the raw bytes dequantized into the shared scratch
     *     buffer (one per dispatcher, reused across calls)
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
     * @brief GEMM against one expert of a 3D expert-major MoE tensor.
     *
     * The weight is [K, N, E] innermost-first (dims[0]=K, dims[1]=N,
     * dims[2]=E); expert-major means expert `e` is a contiguous [N, K]
     * block. Same kernel selection as dispatch_gemm (native GEMV on the
     * offset raw pointer for M==1, dequant-slice + matmul otherwise).
     */
    void dispatch_gemm_expert(
        const std::string& weight_name,
        int64_t expert_idx,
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
     * @brief Dequantize the raw device bytes of one named tensor into a flat
     *        host buffer, one row per index.
     *
     * Rows are the outer dim (shape.dims[1]) of the tensor — identical layout
     * to how the token_embd dequant is fed. The returned buffer is flat
     * [row_indices.size() * shape.dims[0]] FP32. Requires the weight to be
     * raw-only quantized (the only case gemma4's per-layer-embedding gather
     * needs) and the raw bytes to be host-readable (CPU/Metal); throws on
     * CUDA (raw bytes live on the device).
     * @param name Executor name of the tensor
     * @param row_indices Row indices (e.g. token ids) to dequantize
     * @return Flat FP32 buffer
     */
    std::vector<float> dequant_rows(const std::string& name,
                                    const std::vector<int64_t>& row_indices) const;

    /**
     * @brief Check if a weight tensor is loaded.
     * @param name Weight tensor name
     * @return true if loaded
     */
    bool has_weight(const std::string& name) const;

    /**
     * @brief Unload all weights from the device (frees the shared scratch too).
     */
    void unload_weights();

    /**
     * @brief Get total device memory used by weights + the shared scratch.
     * @return Memory in bytes
     */
    size_t total_memory_bytes() const;

private:
    IBackend* backend_;
    std::shared_ptr<IMemoryAllocator> allocator_;
    std::map<std::string, QuantizedWeight> weights_;
    mutable std::mutex mutex_;

    // Shared FP32 scratch for M>1 dequant of raw-only quantized weights.
    // Lazily allocated on the first M>1 matmul, grown as needed, freed in
    // unload_weights().
    BufferPtr scratch_dequant_;
    size_t scratch_capacity_ = 0;

    // Reusable host buffer for the M>1 matmul transpose (dispatch_gemm). A
    // per-call local vector made malloc retain every freed large chunk — the
    // arena grew to multiple GiB during a 1B prefill and was never returned to
    // the OS. One member vector bounds host retention to the largest K*N ever
    // seen. dispatch_gemm holds mutex_, so the buffer is not shared.
    std::vector<float> transpose_scratch_;

    // Keeps the mmaps of disk-resident (borrowed) raw buffers alive: those
    // Buffers carry a null allocator so their dtor never frees the bytes; the
    // file's owner shared_ptr is held here for the dispatcher's lifetime
    // (release_tensor may drop the model's copy). Cleared in unload_weights().
    std::vector<std::shared_ptr<void>> borrowed_owners_;

    /**
     * @brief Allocate a device buffer with the allocator's device type.
     */
    BufferPtr make_device_buffer(void* ptr, size_t nbytes);

    /**
     * @brief Load a single weight tensor with quantization handling.
     * @param name Executor name for the tensor
     * @param tensor_info Tensor metadata from model (carries raw bytes)
     * @param weight_data FP32 data (empty for raw-only quantized tensors)
     */
    void load_single_weight(
        const std::string& name,
        const llama_tensor_info& tensor_info,
        const std::vector<float>& weight_data);

    /**
     * @brief Grow the shared scratch to at least `bytes` if needed.
     */
    void ensure_scratch(size_t bytes);

    /**
     * @brief Dequantize qw's raw device bytes (row-major [N, K]) into the
     *        shared scratch. Same block math as GgufParser::dequantize.
     */
    void dequant_raw_into_scratch(const QuantizedWeight& qw, int64_t K, int64_t N);

    /**
     * @brief Matmul on an FP32 [N, K] weight view (rows = outputs): b_is_nk
     *        backends read it directly; everyone else gets a host transpose
     *        into the reusable buffer first (the Phase 6.16 layout fix).
     *        Shared by dispatch_gemm and dispatch_gemm_expert.
     */
    void matmul_fp32_view(const float* w_nk, const float* x, float* y,
                          int64_t M, int64_t K, int64_t N);

    /**
     * @brief Map llama_quant_type to a human-readable string.
     */
    static std::string quant_type_to_string(llama_quant_type quant);
};

} // namespace tekom
