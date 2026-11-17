#include "tekom/runtime/weight_dispatcher.h"
#include "tekom/core/quant_block.h"
#include <iostream>
#include <algorithm>
#include <cstring>

namespace tekom {

// ============================================================================
// WeightDispatcher Implementation
// ============================================================================

// Dequantize raw quant bytes (row-major [N, K] blocks) into an FP32 buffer.
// Same block math as GgufParser::dequantize, but writes into a caller-owned
// buffer (no temporary allocation).
static void dequant_into(const uint8_t* raw, float* out,
                         llama_quant_type quant, int64_t N, int64_t K) {
    QuantType qt = static_cast<QuantType>(static_cast<uint8_t>(quant));
    if (!can_dequant(qt)) {
        throw std::runtime_error("dequant_into: no dequant for quant type " +
                                 std::to_string(static_cast<int>(quant)));
    }
    QuantLayout L = quant_layout(qt);
    int64_t n_blocks = (K + L.qk - 1) / L.qk;
    for (int64_t r = 0; r < N; ++r) {
        const uint8_t* row = raw + static_cast<size_t>(r) * n_blocks * L.block_bytes;
        float* orow = out + static_cast<size_t>(r) * K;
        for (int64_t b = 0; b < n_blocks; ++b) {
            const uint8_t* blk = row + static_cast<size_t>(b) * L.block_bytes;
            int64_t start = b * L.qk;
            int64_t end = std::min(start + L.qk, K);
            for (int64_t i = start; i < end; ++i) {
                orow[i] = dequant_element(qt, blk, static_cast<int>(i - start));
            }
        }
    }
}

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

void WeightDispatcher::load_weights(
    llama_model& model,
    const std::unordered_map<std::string, std::string>& name_map) {
    std::lock_guard<std::mutex> lock(mutex_);

    std::cout << "[WeightDispatcher] Loading weights with quantization awareness..." << std::endl;

    const auto& tensor_names = model.tensor_names();

    for (const auto& name : tensor_names) {
        const auto* tensor_info = model.get_tensor_info(name);
        if (!tensor_info) {
            std::cerr << "[WeightDispatcher] Tensor info not found: " << name << std::endl;
            continue;
        }

        // get_weight_data returns a pointer to the (possibly empty) FP32 data:
        // quantized GGUF tensors are parsed raw-only, so weight_data is empty
        // for them and the raw bytes live in tensor_info->raw_data.
        const auto* weight_data = model.get_weight_data(name);
        if (!weight_data) {
            std::cerr << "[WeightDispatcher] Weight data not found: " << name << std::endl;
            continue;
        }

        // Executor-expected name: strip the trailing ".weight" suffix (GGUF
        // stores "tok_embeddings.weight", "blk.0.attn_q.weight"; the executor
        // expects "token_embd", "blk.0.attn_q"), then apply the graph's
        // per-arch name renames (name_map; empty = pass-through).
        std::string exec_name = name;
        constexpr const char* kWeightSuffix = ".weight";
        if (exec_name.size() > strlen(kWeightSuffix) &&
            exec_name.compare(exec_name.size() - strlen(kWeightSuffix), strlen(kWeightSuffix),
                              kWeightSuffix) == 0) {
            exec_name = exec_name.substr(0, exec_name.size() - strlen(kWeightSuffix));
        }
        auto map_it = name_map.find(exec_name);
        if (map_it != name_map.end()) {
            exec_name = map_it->second;
        } else if (exec_name.rfind("blk.", 0) == 0) {
            // Per-block tensors ("blk.0.attn_norm.bias") match the map on
            // the block-relative suffix ("attn_norm.bias"), keeping the
            // "blk.<i>." prefix on the renamed result.
            const size_t d1 = exec_name.find('.');
            const size_t d2 = (d1 == std::string::npos)
                                  ? std::string::npos
                                  : exec_name.find('.', d1 + 1);
            if (d2 != std::string::npos) {
                auto it2 = name_map.find(exec_name.substr(d2 + 1));
                if (it2 != name_map.end())
                    exec_name = exec_name.substr(0, d2 + 1) + it2->second;
            }
        }
        load_single_weight(exec_name, *tensor_info, *weight_data);
        // Upload succeeded -> for raw-only (quantized) tensors the host raw
        // bytes were the upload source and are now redundant. Release them
        // per tensor (instead of all at once after the loop) so the growing
        // device copy and the full host file don't co-reside during upload.
        // FP32-resident host data (small norms; synthetic/test-hook models
        // that carry no raw bytes) is kept so the model stays re-loadable and
        // inspectable.
        if (weights_.count(exec_name) > 0 && !tensor_info->raw_data.empty()) {
            model.release_tensor(name);
        }
    }

    std::cout << "[WeightDispatcher] Loaded " << weights_.size() << " weight tensors." << std::endl;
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

    int64_t n_rows = qw.shape.dims[0];
    int64_t n_cols = (qw.shape.dims.size() > 1) ? qw.shape.dims[1] : 1;

    bool is_float = (qw.quant_type == llama_quant_type::F32 ||
                     qw.quant_type == llama_quant_type::F16 ||
                     qw.quant_type == llama_quant_type::BF16);
    bool has_raw = !tensor_info.raw_data.empty();
    // token_embd is row-gathered on every token (no quantized gather kernel),
    // so it must stay FP32-resident even when quantized.
    bool keep_fp32 = is_float || !has_raw || name == "token_embd";

    if (keep_fp32) {
        // FP32-resident path: float types (eager dequant in the parser), the
        // token_embd exception, or quantized test-hook weights without raw
        // bytes. The device buffer is always FP32.
        size_t weight_size = static_cast<size_t>(n_rows) * n_cols * sizeof(float);
        void* gpu_ptr = allocator_->allocate(weight_size);
        if (!gpu_ptr) {
            std::cerr << "[WeightDispatcher] Failed to allocate device memory for " << name << std::endl;
            return;
        }
        if (weight_data.empty()) {
            // Quantized token_embd: one-time dequant at load (the only place
            // a quantized tensor gets an FP32 copy).
            // GGUF shapes are innermost-first: dims = [n_embd, n_vocab], so a
            // TOKEN is the raw row (n_cols of them, n_rows elements each) and
            // the gather wants out[token_id * n_embd + d]. dequant_into takes
            // (N rows, K cols); passing (n_cols, n_rows) names the real row
            // structure. The result is byte-identical to passing (n_rows,
            // n_cols) whenever the block size divides n_cols (dequant_into
            // walks the flat block stream; for Q8_0, 32 | 1536) — this is
            // documentation, not a behavioral change.
            dequant_into(tensor_info.raw_data.data(),
                         static_cast<float*>(gpu_ptr), qw.quant_type, n_cols, n_rows);
        } else {
            std::memcpy(gpu_ptr, weight_data.data(), weight_size);
        }
        auto buffer = make_device_buffer(gpu_ptr, weight_size);
        qw.gpu_tensor = Tensor(qw.shape, DType::FLOAT32, buffer);
    } else {
        // Raw-only quantized path: upload the quant bytes verbatim, no FP32
        // copy. decode uses the native GEMV kernels; prefill dequantizes into
        // the shared scratch (dispatch_gemm).
        void* raw_gpu_ptr = allocator_->allocate(tensor_info.raw_data.size());
        if (!raw_gpu_ptr) {
            std::cerr << "[WeightDispatcher] Failed to allocate device memory for " << name << std::endl;
            return;
        }
        std::memcpy(raw_gpu_ptr, tensor_info.raw_data.data(), tensor_info.raw_data.size());
        auto raw_buffer = make_device_buffer(raw_gpu_ptr, tensor_info.raw_data.size());
        // Shape is informational for GEMV (dims are passed explicitly);
        // report the byte length so nbytes()/memory accounting is sane.
        qw.raw_gpu_tensor = std::make_shared<Tensor>(
            Shape({1, static_cast<int64_t>(tensor_info.raw_data.size())}),
            DType::UINT8, raw_buffer);
    }

    std::cout << "[WeightDispatcher] Loading " << name << ": "
              << quant_type_to_string(qw.quant_type)
              << (keep_fp32 ? " (FP32-resident)" : " (raw-only)")
              << " [";
    for (size_t i = 0; i < qw.shape.dims.size(); ++i) {
        std::cout << qw.shape.dims[i];
        if (i < qw.shape.dims.size() - 1) std::cout << ", ";
    }
    std::cout << "]" << std::endl;

    weights_[name] = std::move(qw);
}

BufferPtr WeightDispatcher::make_device_buffer(void* ptr, size_t nbytes) {
    // Map the allocator's device id onto the enum the way Buffer consumers
    // expect ("metal:gpu" -> METAL, "cuda:N" -> CUDA, else CPU).
    std::string device_id = allocator_->get_device_id();
    DeviceType dt = DeviceType::CPU;
    if (device_id.find("cuda") != std::string::npos) {
        dt = DeviceType::CUDA;
    } else if (device_id.find("metal") != std::string::npos) {
        dt = DeviceType::METAL;
    }
    return std::make_shared<Buffer>(
        ptr, nbytes, device_id, allocator_, dt, ResidencyState::ON_DEVICE,
        false, false, false);
}

void WeightDispatcher::ensure_scratch(size_t bytes) {
    if (scratch_dequant_ && scratch_capacity_ >= bytes) return;
    scratch_capacity_ = std::max(scratch_capacity_, bytes);
    void* p = allocator_->allocate(scratch_capacity_);
    if (!p) {
        throw std::bad_alloc();
    }
    // Replacing scratch_dequant_ frees the previous buffer (Buffer destructor
    // calls allocator->free).
    scratch_dequant_ = make_device_buffer(p, scratch_capacity_);
}

void WeightDispatcher::dequant_raw_into_scratch(const QuantizedWeight& qw, int64_t K, int64_t N) {
    dequant_into(
        static_cast<const uint8_t*>(qw.raw_gpu_tensor->data_ptr()),
        static_cast<float*>(scratch_dequant_->data),
        qw.quant_type, N, K);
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

    // M == 1: route to per-quantization GEMV kernels that consume the raw
    // device bytes directly (decode hot path — no dequant, no FP32 copy).
    // Gated on the backend's gemv capability plus a raw device buffer, so any
    // call that lacks a matching kernel falls through to the matmul path.
    bool has_gemv_kernel = (qw.quant_type == llama_quant_type::Q4_0 ||
                            qw.quant_type == llama_quant_type::Q8_0 ||
                            qw.quant_type == llama_quant_type::FP8_E5M2 ||
                            qw.quant_type == llama_quant_type::Q1_0_LEGACY ||
                            qw.quant_type == llama_quant_type::Q2_0_LEGACY ||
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
        has_gemv_kernel && qw.raw_gpu_tensor != nullptr) {
        backend_->dispatch_gemv(
            static_cast<QuantType>(static_cast<uint8_t>(qw.quant_type)),
            static_cast<const uint8_t*>(qw.raw_gpu_tensor->data_ptr()),
            x, y, N, K);
        return;
    }

    // M > 1 (or M == 1 without a GEMV kernel): matmul on an FP32 view of the
    // weight.
    const QuantType qt =
        static_cast<QuantType>(static_cast<uint8_t>(qw.quant_type));

    // Raw-only quantized weight + backend with a native dequant kernel (D1):
    // fused GPU dequant + transpose writes the [K,N] view straight into the
    // shared scratch — no CPU dequant, no host K*N transpose.
    if (qw.raw_gpu_tensor &&
        backend_->capabilities().dequant_weight &&
        backend_->supports_dequant_transpose(qt)) {
        ensure_scratch(static_cast<size_t>(N) * K * sizeof(float));
        backend_->dispatch_dequant_transpose(
            static_cast<const uint8_t*>(qw.raw_gpu_tensor->data_ptr()),
            qt, static_cast<float*>(scratch_dequant_->data), K, N);
        backend_->dispatch_matmul(
            x, static_cast<const float*>(scratch_dequant_->data), y, M, K, N);
        return;
    }

    // FP32-resident weights use gpu_tensor directly; raw-only quantized
    // weights (CPU backend, or a type without a native dequant kernel) are
    // dequantized into the shared scratch buffer first (one buffer per
    // dispatcher, sized to the largest quantized tensor).
    const float* W;
    if (qw.gpu_tensor.device_type() != DeviceType::UNKNOWN) {
        // FP32-resident: the weight is already [N,K] (rows = outputs).
        // Backends with the b_is_nk matmul kernel (D1) read it directly —
        // no host transpose; everyone else falls through to the host
        // transpose below.
        if (backend_->capabilities().matmul_nk) {
            backend_->dispatch_matmul_nk(
                x, static_cast<const float*>(qw.gpu_tensor.data_ptr()),
                y, M, K, N);
            return;
        }
        W = static_cast<const float*>(qw.gpu_tensor.data_ptr());
    } else if (qw.raw_gpu_tensor) {
        ensure_scratch(static_cast<size_t>(N) * K * sizeof(float));
        // A GPU scope may be deferring earlier kernels that still read the
        // shared dequant scratch; drain before this host dequant overwrites
        // it (no-op when no scope is open).
        if (backend_->gpu_scope_active()) backend_->synchronize();
        dequant_raw_into_scratch(qw, K, N);
        W = static_cast<const float*>(scratch_dequant_->data);
    } else {
        throw std::runtime_error("Weight not resident on device: " + weight_name);
    }

    // Phase 6.16 bug fix: backend dispatch_matmul(A, B, C, M, K, N) computes
    // C = A @ B with B laid out as [K, N]. Weights are stored as [N, K]
    // (rows = outputs), so they must be transposed into [K, N] first — a
    // square weight is still stored output-row-major and would be silently
    // transposed the wrong way if passed raw.
    // As above: the host transpose overwrites scratch that a pending
    // in-scope matmul may still be reading.
    if (backend_->gpu_scope_active()) backend_->synchronize();
    transpose_scratch_.resize(static_cast<size_t>(K) * N);
    for (int64_t k = 0; k < K; ++k) {
        for (int64_t n = 0; n < N; ++n) {
            transpose_scratch_[static_cast<size_t>(k) * N + n] = W[static_cast<size_t>(n) * K + k];
        }
    }

    backend_->dispatch_matmul(x, transpose_scratch_.data(), y, M, K, N);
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
    scratch_dequant_.reset();  // frees the shared scratch (Buffer dtor -> allocator->free)
    scratch_capacity_ = 0;
    std::cout << "[WeightDispatcher] Unloaded all weights." << std::endl;
}

size_t WeightDispatcher::total_memory_bytes() const {
    std::lock_guard<std::mutex> lock(mutex_);
    size_t total = 0;
    for (const auto& [name, qw] : weights_) {
        if (qw.gpu_tensor.device_type() != DeviceType::UNKNOWN) {
            total += qw.gpu_tensor.nbytes();
        }
        if (qw.raw_gpu_tensor) {
            total += qw.raw_gpu_tensor->nbytes();
        }
    }
    if (scratch_dequant_) {
        total += scratch_dequant_->nbytes;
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
        case llama_quant_type::MXFP4: return "MXFP4";
        case llama_quant_type::NVFP4: return "NVFP4";
        case llama_quant_type::Q2_0: return "Q2_0";
        case llama_quant_type::Q1_0: return "Q1_0";
        case llama_quant_type::TQ1_0: return "TQ1_0";
        case llama_quant_type::TQ2_0: return "TQ2_0";
        case llama_quant_type::I8: return "I8";
        case llama_quant_type::I16: return "I16";
        case llama_quant_type::I32: return "I32";
        case llama_quant_type::I64: return "I64";
        case llama_quant_type::F64: return "F64";
        default: return "Unknown";
    }
}

} // namespace tekom
