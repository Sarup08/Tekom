#include "tekom/runtime/weight_dispatcher.h"
#include "tekom/core/quant_block.h"
#include <iostream>
#include <algorithm>
#include <cstring>
#include <thread>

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
    const int64_t n_blocks = (K + L.qk - 1) / L.qk;

    // Rows are independent — split large slices across threads. The per-element
    // decode dominates prefill (sampled ~80% of a T=64 prefill); the split is
    // bit-identical (no reduction crosses rows, each element's math unchanged).
    const auto dequant_rows = [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r) {
            const uint8_t* row = raw + static_cast<size_t>(r) * n_blocks * L.block_bytes;
            float* orow = out + static_cast<size_t>(r) * K;
            for (int64_t b = 0; b < n_blocks; ++b) {
                const uint8_t* blk = row + static_cast<size_t>(b) * L.block_bytes;
                const int64_t start = b * L.qk;
                const int64_t end = std::min(start + L.qk, K);
                for (int64_t i = start; i < end; ++i) {
                    orow[i] = dequant_element(qt, blk, static_cast<int>(i - start));
                }
            }
        }
    };
    const unsigned hw = std::thread::hardware_concurrency();
    const int64_t nt = (N * K >= 262144 && N >= 2 && hw > 1)
                           ? std::min<int64_t>(static_cast<int64_t>(hw), std::min<int64_t>(N, 8))
                           : 1;
    if (nt <= 1) {
        dequant_rows(0, N);
        return;
    }
    std::vector<std::thread> threads;
    threads.reserve(static_cast<size_t>(nt - 1));
    const int64_t chunk = (N + nt - 1) / nt;
    for (int64_t t = 1; t < nt; ++t) {
        const int64_t r0 = t * chunk;
        const int64_t r1 = std::min(r0 + chunk, N);
        if (r0 >= r1) break;
        threads.emplace_back([&, r0, r1]() { dequant_rows(r0, r1); });
    }
    dequant_rows(0, std::min(chunk, N));
    for (auto& th : threads) th.join();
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

// Native per-quant GEMV kernel availability (shared by dispatch_gemm and
// dispatch_gemm_expert — one list, no drift).
static bool has_gemv_kernel_for(llama_quant_type q) {
    return (q == llama_quant_type::Q4_0 ||
            q == llama_quant_type::Q8_0 ||
            q == llama_quant_type::FP8_E5M2 ||
            q == llama_quant_type::Q1_0_LEGACY ||
            q == llama_quant_type::Q2_0_LEGACY ||
            q == llama_quant_type::Q2_1 ||
            q == llama_quant_type::Q3_0 ||
            q == llama_quant_type::Q3_1 ||
            q == llama_quant_type::Q4_1 ||
            q == llama_quant_type::Q5_0 ||
            q == llama_quant_type::Q5_1 ||
            q == llama_quant_type::Q6_0 ||
            q == llama_quant_type::Q8_1 ||
            q == llama_quant_type::FP8_E4M3 ||
            q == llama_quant_type::IQ8_S ||
            q == llama_quant_type::Q2_K ||
            q == llama_quant_type::Q3_K ||
            q == llama_quant_type::Q4_K ||
            q == llama_quant_type::Q5_K ||
            q == llama_quant_type::Q6_K ||
            q == llama_quant_type::Q8_K ||
            q == llama_quant_type::IQ2_XXS ||
            q == llama_quant_type::IQ2_XS ||
            q == llama_quant_type::IQ2_S ||
            q == llama_quant_type::IQ3_XXS ||
            q == llama_quant_type::IQ3_S ||
            q == llama_quant_type::IQ1_S ||
            q == llama_quant_type::IQ1_M ||
            q == llama_quant_type::IQ4_NL ||
            q == llama_quant_type::IQ4_XS ||
            q == llama_quant_type::BF16);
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
        // EAGER parses only: under zero-copy the "host bytes" ARE the
        // borrowed mmap — releasing the model's reference makes it
        // non-reloadable (a second load_weights reads cleared raw → NULL
        // dequant source; repro .tmp/q4double, lldb-backtraced 2026-12-06).
        // Keeping the borrowed reference costs nothing (pages fault from the
        // page cache on demand); eager parses own real host RAM — release
        // those (A5).
        if (weights_.count(exec_name) > 0 && !tensor_info->raw_data.empty() &&
            tensor_info->raw_data.borrowed == nullptr) {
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
    // DISK RESIDENCY: the PLE engram is gather-only (read exclusively row by
    // row through dequant_rows), so under a zero-copy parse it never needs a
    // device copy — wrap the borrowed mmap bytes instead (see the raw branch).
    // Hot weights are re-read densely and must stay resident; only this one
    // name qualifies. Eager parses have no borrowed bytes -> upload copy.
    const bool disk_resident = name == "per_layer_token_embd" &&
                               tensor_info.raw_data.borrowed != nullptr;

    if (keep_fp32) {
        // FP32-resident path: float types (eager dequant in the parser), the
        // token_embd exception, or quantized test-hook weights without raw
        // bytes. The device buffer is always FP32.
        // Buffer size is the FULL element product (3D MoE expert tensors
        // carry a third, expert-major dim — the old dims[0]*dims[1] sizing
        // allocated a short buffer for them).
        size_t weight_size = sizeof(float);
        for (size_t d = 0; d < qw.shape.dims.size(); ++d) {
            weight_size *= static_cast<size_t>(qw.shape.dims[d]);
        }
        void* gpu_ptr = allocator_->allocate(weight_size);
        if (!gpu_ptr) {
            std::cerr << "[WeightDispatcher] Failed to allocate device memory for " << name << std::endl;
            return;
        }
        if (weight_data.empty()) {
            if (tensor_info.raw_data.empty()) {
                // Defense in depth: an eager-parse model IS consumed by the
                // first dispatcher load (release_tensor clears raw + FP32
                // data). Fail loud instead of dequant_into(NULL).
                throw std::runtime_error(
                    "load_single_weight('" + name +
                    "'): neither FP32 data nor raw bytes — this model was "
                    "already consumed by a previous WeightDispatcher load "
                    "(release_tensor clears raw after upload for eager "
                    "parses). Re-parse the model file to load it again.");
            }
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
    } else if (disk_resident) {
        // Disk-resident gather-only tensor: NO allocate, NO memcpy — the
        // Buffer wraps the mmap'd file bytes with a NULL allocator (Buffer's
        // dtor frees only when an allocator is set), and borrowed_owners_
        // keeps the mmap alive for the dispatcher's lifetime (the model's
        // release_tensor may drop its own owner copy). dequant_rows reads the
        // bytes host-side per gather; the page cache/disk serves them. RSS
        // stays at the active weights instead of file-size + active.
        qw.raw_gpu_tensor = std::make_shared<Tensor>(
            Shape({1, static_cast<int64_t>(tensor_info.raw_data.borrowed_size)}),
            DType::UINT8,
            std::make_shared<Buffer>(
                const_cast<uint8_t*>(tensor_info.raw_data.borrowed),
                tensor_info.raw_data.borrowed_size,
                "cpu:borrowed", nullptr,
                DeviceType::CPU, ResidencyState::HOST_ONLY, false, false, false));
        borrowed_owners_.push_back(tensor_info.raw_data.owner);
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
              << (keep_fp32 ? " (FP32-resident)"
                            : (disk_resident ? " (raw-only, DISK-RESIDENT borrowed)"
                                             : " (raw-only)"))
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

    // Trust-boundary shape validation. Two dims conventions coexist: GGUF
    // records [K, N] innermost-first (the contract dispatch_gemm_expert,
    // dequant_rows and the builder enforce), while older synthetic fixtures
    // record the [N, K] buffer shape verbatim — matmul_fp32_view consumes
    // the FP32 view as [N, K] (rows = outputs) either way, so both compute
    // correctly. Validate the invariant that actually matters: the tensor
    // holds exactly K*N elements in one of the two orientations. A 1-D [K]
    // weight is a scalar projection (N == 1, e.g. ffn_gate_inp_shexp).
    // Without this, a caller whose (K, N) disagree with the stored weight
    // reads past the tensor: the qwen4 output-hc fixture stored {kE, hc_lr}
    // against a K=hc_dim GEMM and the matmul ran off the end (ASan:
    // heap-buffer-overflow) into adjacent heap, silently jittering logits.
    {
        const auto& d = qw.shape.dims;
        const bool ok = (d.size() == 1 && N == 1 && d[0] == K) ||
                        (d.size() >= 2 && d[0] * d[1] == K * N &&
                         ((d[0] == K && d[1] == N) || (d[0] == N && d[1] == K)));
        if (!ok) {
            std::string dims_str;
            for (size_t dd = 0; dd < d.size(); ++dd)
                dims_str += (dd ? "," : "") + std::to_string(d[dd]);
            throw std::runtime_error("dispatch_gemm: '" + weight_name +
                "' dims [" + dims_str + "] disagree with K,N=" +
                std::to_string(K) + "," + std::to_string(N));
        }
    }

    // M == 1: route to per-quantization GEMV kernels that consume the raw
    // device bytes directly (decode hot path — no dequant, no FP32 copy).
    // Gated on the backend's gemv capability plus a raw device buffer, so any
    // call that lacks a matching kernel falls through to the matmul path.
    if (M == 1 && backend_->capabilities().gemv &&
        has_gemv_kernel_for(qw.quant_type) && qw.raw_gpu_tensor != nullptr) {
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
    if (qw.gpu_tensor.device_type() != DeviceType::UNKNOWN) {
        // FP32-resident: the weight is already [N,K] (rows = outputs).
        matmul_fp32_view(static_cast<const float*>(qw.gpu_tensor.data_ptr()),
                         x, y, M, K, N);
    } else if (qw.raw_gpu_tensor) {
        ensure_scratch(static_cast<size_t>(N) * K * sizeof(float));
        // A GPU scope may be deferring earlier kernels that still read the
        // shared dequant scratch; drain before this host dequant overwrites
        // it (no-op when no scope is open).
        if (backend_->gpu_scope_active()) backend_->synchronize();
        dequant_raw_into_scratch(qw, K, N);
        matmul_fp32_view(static_cast<const float*>(scratch_dequant_->data),
                         x, y, M, K, N);
    } else {
        throw std::runtime_error("Weight not resident on device: " + weight_name);
    }
}

void WeightDispatcher::dispatch_gemm_expert(
    const std::string& weight_name,
    int64_t expert_idx,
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

    // 3D expert-major layout: dims = [K, N, E] innermost-first, so expert e
    // is a contiguous [N, K] block at element offset e*N*K (raw: e*raw/E
    // bytes — the K blocks of each expert row are self-contained because the
    // innermost dim is K).
    if (qw.shape.dims.size() != 3) {
        throw std::runtime_error("dispatch_gemm_expert: '" + weight_name +
            "' is not a 3D [K, N, E] expert tensor");
    }
    const int64_t E = qw.shape.dims[2];
    if (expert_idx < 0 || expert_idx >= E) {
        throw std::runtime_error("dispatch_gemm_expert: expert " +
            std::to_string(expert_idx) + " out of range for '" + weight_name +
            "' (E=" + std::to_string(E) + ")");
    }
    if (qw.shape.dims[0] != K || qw.shape.dims[1] != N) {
        throw std::runtime_error("dispatch_gemm_expert: '" + weight_name +
            "' dims [" + std::to_string(qw.shape.dims[0]) + "," +
            std::to_string(qw.shape.dims[1]) + "] disagree with K,N=" +
            std::to_string(K) + "," + std::to_string(N));
    }

    // M == 1: native GEMV on the offset raw pointer (same kernel gate as
    // dispatch_gemm).
    if (M == 1 && backend_->capabilities().gemv &&
        has_gemv_kernel_for(qw.quant_type) && qw.raw_gpu_tensor != nullptr) {
        const size_t bpe = qw.raw_gpu_tensor->nbytes() / static_cast<size_t>(E);
        backend_->dispatch_gemv(
            static_cast<QuantType>(static_cast<uint8_t>(qw.quant_type)),
            static_cast<const uint8_t*>(qw.raw_gpu_tensor->data_ptr()) +
                static_cast<size_t>(expert_idx) * bpe,
            x, y, N, K);
        return;
    }

    const QuantType qt =
        static_cast<QuantType>(static_cast<uint8_t>(qw.quant_type));
    if (qw.gpu_tensor.device_type() != DeviceType::UNKNOWN) {
        // FP32-resident (float experts / test-hook path): offset into the
        // [K, N, E] element buffer.
        matmul_fp32_view(static_cast<const float*>(qw.gpu_tensor.data_ptr()) +
                             static_cast<size_t>(expert_idx) * N * K,
                         x, y, M, K, N);
        return;
    }
    if (qw.raw_gpu_tensor) {
        ensure_scratch(static_cast<size_t>(N) * K * sizeof(float));
        if (backend_->capabilities().dequant_weight &&
            backend_->supports_dequant_transpose(qt)) {
            // Fused GPU dequant+transpose of the slice into the shared
            // scratch (the slice is block-aligned: K is the innermost dim).
            const size_t bpe = qw.raw_gpu_tensor->nbytes() / static_cast<size_t>(E);
            backend_->dispatch_dequant_transpose(
                static_cast<const uint8_t*>(qw.raw_gpu_tensor->data_ptr()) +
                    static_cast<size_t>(expert_idx) * bpe,
                qt, static_cast<float*>(scratch_dequant_->data), K, N);
            backend_->dispatch_matmul(x, static_cast<float*>(scratch_dequant_->data),
                                      y, M, K, N);
            return;
        }
        // Host dequant of the slice (CPU backend / no native kernel):
        // dequant_into walks a flat [N, K] block stream, so feed it the
        // slice's offset pointer (each expert row's K blocks are
        // self-contained — K is the innermost dim).
        if (backend_->gpu_scope_active()) backend_->synchronize();
        dequant_into(
            static_cast<const uint8_t*>(qw.raw_gpu_tensor->data_ptr()) +
                static_cast<size_t>(expert_idx) *
                    (qw.raw_gpu_tensor->nbytes() / static_cast<size_t>(E)),
            static_cast<float*>(scratch_dequant_->data),
            qw.quant_type, N, K);
        matmul_fp32_view(static_cast<const float*>(scratch_dequant_->data),
                         x, y, M, K, N);
        return;
    }
    throw std::runtime_error("Weight not resident on device: " + weight_name);
}

void WeightDispatcher::matmul_fp32_view(
    const float* w_nk, const float* x, float* y, int64_t M, int64_t K, int64_t N)
{
    // Backends with the b_is_nk matmul kernel (D1) read the [N,K] view
    // directly — no host transpose; everyone else falls through below.
    if (backend_->capabilities().matmul_nk) {
        backend_->dispatch_matmul_nk(x, w_nk, y, M, K, N);
        return;
    }
    // Phase 6.16 bug fix: backend dispatch_matmul(A, B, C, M, K, N) computes
    // C = A @ B with B laid out as [K, N]. Weights are stored as [N, K]
    // (rows = outputs), so they must be transposed into [K, N] first — a
    // square weight is still stored output-row-major and would be silently
    // transposed the wrong way if passed raw.
    // The host transpose overwrites scratch that a pending in-scope matmul
    // may still be reading.
    if (backend_->gpu_scope_active()) backend_->synchronize();
    transpose_scratch_.resize(static_cast<size_t>(K) * N);
    for (int64_t k = 0; k < K; ++k) {
        for (int64_t n = 0; n < N; ++n) {
            transpose_scratch_[static_cast<size_t>(k) * N + n] = w_nk[static_cast<size_t>(n) * K + k];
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

std::vector<float> WeightDispatcher::dequant_rows(
    const std::string& name, const std::vector<int64_t>& row_indices) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = weights_.find(name);
    if (it == weights_.end()) {
        throw std::runtime_error("Weight not found: " + name);
    }
    const QuantizedWeight& qw = it->second;
    if (!qw.raw_gpu_tensor) {
        throw std::runtime_error("dequant_rows: '" + name +
            "' is not raw-only quantized (no device bytes)");
    }
    if (qw.shape.dims.size() != 2) {
        throw std::runtime_error("dequant_rows: '" + name +
            "' is not a 2D [K, N] tensor");
    }
    const int64_t K = qw.shape.dims[0];
    const int64_t N = qw.shape.dims[1];
    QuantType qt = static_cast<QuantType>(static_cast<uint8_t>(qw.quant_type));
    if (!can_dequant(qt)) {
        throw std::runtime_error("dequant_rows: no dequant for quant type " +
            std::to_string(static_cast<int>(qw.quant_type)));
    }
    QuantLayout L = quant_layout(qt);
    const int64_t n_blocks = (K + L.qk - 1) / L.qk;
    const int64_t n_rows = static_cast<int64_t>(row_indices.size());
    std::vector<float> out(static_cast<size_t>(n_rows) * static_cast<size_t>(K));
    const uint8_t* raw = static_cast<const uint8_t*>(qw.raw_gpu_tensor->data_ptr());
    for (int64_t r = 0; r < n_rows; ++r) {
        const int64_t row_idx = row_indices[static_cast<size_t>(r)];
        if (row_idx < 0 || row_idx >= N) {
            throw std::runtime_error("dequant_rows: row " + std::to_string(row_idx) +
                " out of range (N=" + std::to_string(N) + ")");
        }
        dequant_into(raw + static_cast<size_t>(row_idx) * n_blocks * L.block_bytes,
                     out.data() + static_cast<size_t>(r) * K, qw.quant_type, 1, K);
    }
    return out;
}

bool WeightDispatcher::has_weight(const std::string& name) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return weights_.find(name) != weights_.end();
}

void WeightDispatcher::unload_weights() {
    std::lock_guard<std::mutex> lock(mutex_);
    weights_.clear();
    borrowed_owners_.clear();  // drop the mmaps of disk-resident borrowed buffers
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
