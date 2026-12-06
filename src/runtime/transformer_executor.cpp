#include "tekom/runtime/transformer_executor.h"
#include "tekom/core/ops.h"
#include "tekom/core/log.h"
#include <iostream>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <cstring>

namespace tekom {
// ============================================================================
// GpuTensorTracker Implementation
// ============================================================================

GpuTensorTracker::GpuTensorTracker(std::shared_ptr<IMemoryAllocator> allocator)
    : allocator_(std::move(allocator)) {}

bool GpuTensorTracker::ensure_on_device(Tensor& tensor) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (tensor.device_type() == DeviceType::CUDA ||
        tensor.device_type() == DeviceType::METAL ||
        tensor.device_type() == DeviceType::CPU) {
        return true;
    }
    return false;
}

void GpuTensorTracker::register_tensor(const std::string& name, Tensor tensor) {
    std::lock_guard<std::mutex> lock(mutex_);
    tensors_[name] = std::move(tensor);
}

Tensor GpuTensorTracker::get_tensor(const std::string& name) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = tensors_.find(name);
    return (it != tensors_.end()) ? it->second : Tensor();
}

bool GpuTensorTracker::has_tensor(const std::string& name) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return tensors_.find(name) != tensors_.end();
}

void GpuTensorTracker::unregister_tensor(const std::string& name) {
    tensors_.erase(name);
}

void GpuTensorTracker::clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    tensors_.clear();
}

size_t GpuTensorTracker::total_memory_bytes() const {
    std::lock_guard<std::mutex> lock(mutex_);
    size_t total = 0;
    for (auto& pair : tensors_) total += pair.second.nbytes();
    return total;
}

size_t GpuTensorTracker::tensor_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return tensors_.size();
}

// ============================================================================
// TransformerExecutor Implementation
// ============================================================================

TransformerExecutor::TransformerExecutor(
    const ModelGraph& graph,
    int32_t ctx_size,
    int32_t block_size,
    IBackend* backend,
    std::shared_ptr<IMemoryAllocator> allocator)
    : graph_(graph),
      ctx_size_(ctx_size),
      block_size_(block_size),
      backend_(backend),
      allocator_(std::move(allocator)),
      // Members initialize in DECLARATION order: allocator_ precedes
      // tensor_tracker_, so this must reference the member — the parameter was
      // already moved-from (null) at this point (clang-analyzer-cplusplus.Move).
      tensor_tracker_(allocator_),
      weight_dispatcher_(std::make_unique<WeightDispatcher>(backend, allocator_))
{
    if (!backend_) {
        throw std::runtime_error("TransformerExecutor requires a valid backend");
    }

    scheduler_config_.num_streams = 2;
    scheduler_config_.double_buffer_inputs = true;
    scheduler_config_.double_buffer_scratch = true;
    scheduler_config_.max_in_flight = 4;
    scheduler_config_.overlap_attention_ffn = false;
    scheduler_config_.overlap_layer_transfer = true;
    scheduler_config_.n_embd = graph_.embed.n_embd;

    scheduler_ = create_layer_scheduler(scheduler_config_, backend_, allocator_);

    LOG_INFO("TransformerExecutor initialized for device: %s", backend_->backend_id().c_str());
    LOG_INFO("Graph: layers=%d loop_factor=%d n_embd=%d n_vocab=%d ctx_size=%d",
             static_cast<int>(graph_.layers.size()), graph_.loop_factor,
             graph_.embed.n_embd, graph_.embed.n_vocab, ctx_size_);
    if (!graph_.layers.empty()) {
        const LayerSpec& l0 = graph_.layers[0];
        LOG_INFO("Layer 0: n_head=%d n_head_kv=%d head_dim=%d n_ff=%d",
                 l0.attn.n_head, l0.attn.n_head_kv, l0.attn.head_dim, l0.ffn.n_ff);
    }
}

TransformerExecutor::~TransformerExecutor() {
    if (weight_dispatcher_) weight_dispatcher_->unload_weights();
    reset_kv_cache();
}

// ── Execution Modes ──────────────────────────────────────────────────────

Tensor TransformerExecutor::prefill(const llama_batch& batch) {
    if (batch.n_tokens == 0) throw std::runtime_error("Prefill batch is empty");

    LOG_DEBUG("Prefill: %d tokens", batch.n_tokens);

    Tensor embeddings = compute_embeddings(batch);

    current_positions_ = batch.positions;
    current_seq_ids_ = batch.seq_ids;
    if (static_cast<int32_t>(current_seq_ids_.size()) != batch.n_tokens) {
        current_seq_ids_.assign(static_cast<size_t>(batch.n_tokens), 0);  // legacy batch: single stream
    }
    // Qwen4 PLE: record the batch tokens and update the per-sequence token
    // history (the n-gram hash reads predecessors from positions p-1, …).
    if (graph_.qwen4.active) {
        current_tokens_ = batch.tokens;
        for (int32_t t = 0;
             t < batch.n_tokens && t < static_cast<int32_t>(batch.tokens.size()); ++t) {
            const int32_t seq = current_seq_ids_[static_cast<size_t>(t)];
            const int32_t pos = current_positions_[static_cast<size_t>(t)];
            auto& hist = qwen4_token_hist_[seq];
            if (static_cast<int32_t>(hist.size()) <= pos)
                hist.resize(static_cast<size_t>(pos) + 1, 0);
            hist[static_cast<size_t>(pos)] = batch.tokens[static_cast<size_t>(t)];
        }
    }
    // gemma4 (Track 3): build the per-layer embedding inputs once for the batch.
    ple_inputs_ = Tensor();
    if (graph_.gemma4.active) {
        compute_gemma4_ple(batch, embeddings);
    }
    Tensor hidden_states = embeddings;
    if (graph_.inkling.active) {
        // Inkling-2 owns its own stack + output stage (depth-mix, output_norm,
        // LM head, logit soft-cap, padded-vocab drop).
        run_inkling_forward(hidden_states);
        current_positions_.clear();
        current_seq_ids_.clear();
        ple_inputs_ = Tensor();
        return hidden_states;
    }
    for (int32_t layer_idx = 0; layer_idx < n_layers(); ++layer_idx) {
        execute_layer(layer_idx, hidden_states, hidden_states);
    }
    current_positions_.clear();
    current_seq_ids_.clear();
    ple_inputs_ = Tensor();

    // Qwen4: the final hc_mix IS the output norm (no separate output_norm).
    // Collapse the wide HC state [hc, n_tokens, n_embd] → [n_tokens, n_embd]
    // using output_hc_{norm,down,up} (no inject — the head mix has none).
    if (graph_.qwen4.active && !qwen4_hc_.empty()) {
        const int64_t n_embd = graph_.embed.n_embd;
        const int64_t hc = graph_.qwen4.hc_count;
        const int64_t hc_dim = hc * n_embd;
        const int64_t hc_lr = graph_.qwen4.hc_low_rank;
        const int64_t n_tokens = batch.n_tokens;
        const float eps = graph_.norm_eps;
        const float inv_hc = 1.0f / static_cast<float>(hc);
        auto sigmoid = [](float x) { return 1.0f / (1.0f + std::expf(-x)); };
        auto silu = [](float x) { return x / (1.0f + std::expf(-x)); };

        const float* hc_data = qwen4_hc_.back().data();
        // Grouped RMSNorm.
        const auto* norm_w = weight_dispatcher_->get_weight("output_hc_norm");
        const auto* down_w = weight_dispatcher_->get_weight("output_hc_down");
        const auto* up_w = weight_dispatcher_->get_weight("output_hc_up");
        if (!norm_w || !down_w || !up_w)
            throw std::runtime_error("qwen4: output_hc_{norm,down,up} not loaded");
        const float* nw = static_cast<const float*>(norm_w->gpu_tensor.data_ptr());

        Tensor xn = allocate_scratch({n_tokens, hc_dim});
        float* xn_ptr = static_cast<float*>(xn.data_ptr());
        for (int64_t t = 0; t < n_tokens; ++t) {
            for (int64_t s = 0; s < hc; ++s) {
                const float* ri = hc_data + (s * n_tokens + t) * n_embd;
                float* ro = xn_ptr + t * hc_dim + s * n_embd;
                double ss = 0.0;
                for (int64_t d = 0; d < n_embd; ++d) ss += static_cast<double>(ri[d]) * ri[d];
                const float rms = 1.0f / std::sqrt(static_cast<float>(ss / n_embd) + eps);
                for (int64_t d = 0; d < n_embd; ++d) ro[d] = ri[d] * rms * nw[s * n_embd + d];
            }
        }
        // down → SiLU(/hc) → up → sigmoid gate → mean.
        Tensor lo = allocate_scratch({n_tokens, hc_lr});
        float* lo_ptr = static_cast<float*>(lo.data_ptr());
        backend_->begin_gpu_scope();
        weight_dispatcher_->dispatch_gemm("output_hc_down", xn_ptr, lo_ptr, n_tokens, hc_dim, hc_lr);
        backend_->end_gpu_scope();
        backend_->synchronize();
        for (int64_t i = 0; i < n_tokens * hc_lr; ++i) lo_ptr[i] = silu(lo_ptr[i] * inv_hc);

        Tensor gate_buf = allocate_scratch({n_tokens, hc_dim});
        float* gate_ptr = static_cast<float*>(gate_buf.data_ptr());
        backend_->begin_gpu_scope();
        weight_dispatcher_->dispatch_gemm("output_hc_up", lo_ptr, gate_ptr, n_tokens, hc_lr, hc_dim);
        backend_->end_gpu_scope();
        backend_->synchronize();

        Tensor mixed = allocate_scratch({n_tokens, n_embd});
        float* mix_ptr = static_cast<float*>(mixed.data_ptr());
        for (int64_t t = 0; t < n_tokens; ++t) {
            for (int64_t d = 0; d < n_embd; ++d) {
                float acc = 0.0f;
                for (int64_t s = 0; s < hc; ++s)
                    acc += xn_ptr[t * hc_dim + s * n_embd + d] *
                           sigmoid(gate_ptr[t * hc_dim + s * n_embd + d]);
                mix_ptr[t * n_embd + d] = acc * inv_hc;
            }
        }
        hidden_states = std::move(mixed);
        qwen4_hc_.clear();  // free the wide state
    }

    // BertModel (M7) has no norm after the encoder stack — skip for None.
    Tensor normed_states = hidden_states;
    if (graph_.final_norm.kind != NormKind::None && !graph_.qwen4.active) {
        normed_states = apply_final_rms_norm(hidden_states);
    }

    // LM head over the FLAGGED rows only — the batch.logits contract (the
    // upstream semantics; the batch carries the flag per token). Projecting
    // every position made the head O(T·n_vocab): at T=4576 that is a 4.5 GB
    // logits buffer plus the ~130 MB output weight re-streamed per row by the
    // ikj matmul — hours of runtime and the memory pressure that degraded the
    // whole prefill. Generation consumes the last flagged row; chunked prefill
    // and the scheduler flag exactly one token per chunk.
    int32_t n_flagged = batch.n_tokens;  // legacy batches without flags: all
    if (static_cast<int32_t>(batch.logits.size()) == batch.n_tokens) {
        n_flagged = 0;
        for (int32_t t = 0; t < batch.n_tokens; ++t) {
            if (batch.logits[static_cast<size_t>(t)]) ++n_flagged;
        }
    }
    if (n_flagged == 0) {
        LOG_DEBUG("Prefill complete. No logits requested.");
        return allocate_scratch({0, graph_.embed.n_vocab});  // empty; head skipped
    }
    if (n_flagged < batch.n_tokens) {
        // Compact the flagged rows so the head GEMM sees M = n_flagged.
        const int64_t n_embd = normed_states.shape().dims[1];
        Tensor sel = allocate_scratch({static_cast<int64_t>(n_flagged), n_embd});
        float* sel_ptr = static_cast<float*>(sel.data_ptr());
        const float* hs = static_cast<const float*>(normed_states.data_ptr());
        int64_t r = 0;
        for (int32_t t = 0; t < batch.n_tokens; ++t) {
            if (batch.logits[static_cast<size_t>(t)]) {
                std::memcpy(sel_ptr + r * n_embd,
                            hs + static_cast<int64_t>(t) * n_embd,
                            static_cast<size_t>(n_embd) * sizeof(float));
                ++r;
            }
        }
        normed_states = std::move(sel);
    }
    Tensor logits = project_lm_head(normed_states);

    LOG_DEBUG("Prefill complete. Logits: [%d, %d]", n_flagged, graph_.embed.n_vocab);
    return logits;
}

Tensor TransformerExecutor::decode(const llama_batch& batch) {
    // D6: batched decode — one token per active slot (each at its own
    // position / seq_id) in ONE forward pass. n_tokens==1 is the single-stream
    // case; the pipeline below is n_tokens-oriented throughout.
    if (batch.n_tokens == 0) throw std::runtime_error("Decode batch is empty");

    LOG_DEBUG("Decode: %d tokens", batch.n_tokens);

    Tensor embeddings = compute_embeddings(batch);

    current_positions_ = batch.positions;
    current_seq_ids_ = batch.seq_ids;
    if (static_cast<int32_t>(current_seq_ids_.size()) != batch.n_tokens) {
        current_seq_ids_.assign(static_cast<size_t>(batch.n_tokens), 0);  // legacy batch: single stream
    }
    // Qwen4 PLE: record the batch tokens and update the per-sequence token
    // history (the n-gram hash reads predecessors from positions p-1, …).
    if (graph_.qwen4.active) {
        current_tokens_ = batch.tokens;
        for (int32_t t = 0;
             t < batch.n_tokens && t < static_cast<int32_t>(batch.tokens.size()); ++t) {
            const int32_t seq = current_seq_ids_[static_cast<size_t>(t)];
            const int32_t pos = current_positions_[static_cast<size_t>(t)];
            auto& hist = qwen4_token_hist_[seq];
            if (static_cast<int32_t>(hist.size()) <= pos)
                hist.resize(static_cast<size_t>(pos) + 1, 0);
            hist[static_cast<size_t>(pos)] = batch.tokens[static_cast<size_t>(t)];
        }
    }
    // gemma4 (Track 3): build the per-layer embedding inputs once for the batch.
    ple_inputs_ = Tensor();
    if (graph_.gemma4.active) {
        compute_gemma4_ple(batch, embeddings);
    }
    Tensor hidden_states = embeddings;
    if (graph_.inkling.active) {
        // Inkling-2 owns its own stack + output stage (depth-mix, output_norm,
        // LM head, logit soft-cap, padded-vocab drop).
        run_inkling_forward(hidden_states);
        current_positions_.clear();
        current_seq_ids_.clear();
        ple_inputs_ = Tensor();
        return hidden_states;
    }
    for (int32_t layer_idx = 0; layer_idx < n_layers(); ++layer_idx) {
        execute_layer(layer_idx, hidden_states, hidden_states);
    }
    current_positions_.clear();
    current_seq_ids_.clear();
    ple_inputs_ = Tensor();

    // Qwen4: final hc_mix = output norm (same as prefill).
    if (graph_.qwen4.active && !qwen4_hc_.empty()) {
        const int64_t n_embd = graph_.embed.n_embd;
        const int64_t hc = graph_.qwen4.hc_count;
        const int64_t hc_dim = hc * n_embd;
        const int64_t hc_lr = graph_.qwen4.hc_low_rank;
        const int64_t n_tokens = batch.n_tokens;
        const float eps = graph_.norm_eps;
        const float inv_hc = 1.0f / static_cast<float>(hc);
        auto sigmoid = [](float x) { return 1.0f / (1.0f + std::expf(-x)); };
        auto silu = [](float x) { return x / (1.0f + std::expf(-x)); };
        const float* hc_data = qwen4_hc_.back().data();
        const auto* norm_w = weight_dispatcher_->get_weight("output_hc_norm");
        const auto* down_w = weight_dispatcher_->get_weight("output_hc_down");
        const auto* up_w = weight_dispatcher_->get_weight("output_hc_up");
        if (!norm_w || !down_w || !up_w)
            throw std::runtime_error("qwen4: output_hc_{norm,down,up} not loaded");
        const float* nw = static_cast<const float*>(norm_w->gpu_tensor.data_ptr());
        Tensor xn = allocate_scratch({n_tokens, hc_dim});
        float* xn_ptr = static_cast<float*>(xn.data_ptr());
        for (int64_t t = 0; t < n_tokens; ++t)
            for (int64_t s = 0; s < hc; ++s) {
                const float* ri = hc_data + (s * n_tokens + t) * n_embd;
                float* ro = xn_ptr + t * hc_dim + s * n_embd;
                double ss = 0.0;
                for (int64_t d = 0; d < n_embd; ++d) ss += static_cast<double>(ri[d]) * ri[d];
                const float rms = 1.0f / std::sqrt(static_cast<float>(ss / n_embd) + eps);
                for (int64_t d = 0; d < n_embd; ++d) ro[d] = ri[d] * rms * nw[s * n_embd + d];
            }
        Tensor lo = allocate_scratch({n_tokens, hc_lr});
        float* lo_ptr = static_cast<float*>(lo.data_ptr());
        backend_->begin_gpu_scope();
        weight_dispatcher_->dispatch_gemm("output_hc_down", xn_ptr, lo_ptr, n_tokens, hc_dim, hc_lr);
        backend_->end_gpu_scope();
        backend_->synchronize();
        for (int64_t i = 0; i < n_tokens * hc_lr; ++i) lo_ptr[i] = silu(lo_ptr[i] * inv_hc);
        Tensor gate_buf = allocate_scratch({n_tokens, hc_dim});
        float* gate_ptr = static_cast<float*>(gate_buf.data_ptr());
        backend_->begin_gpu_scope();
        weight_dispatcher_->dispatch_gemm("output_hc_up", lo_ptr, gate_ptr, n_tokens, hc_lr, hc_dim);
        backend_->end_gpu_scope();
        backend_->synchronize();
        Tensor mixed = allocate_scratch({n_tokens, n_embd});
        float* mix_ptr = static_cast<float*>(mixed.data_ptr());
        for (int64_t t = 0; t < n_tokens; ++t)
            for (int64_t d = 0; d < n_embd; ++d) {
                float acc = 0.0f;
                for (int64_t s = 0; s < hc; ++s)
                    acc += xn_ptr[t * hc_dim + s * n_embd + d] * sigmoid(gate_ptr[t * hc_dim + s * n_embd + d]);
                mix_ptr[t * n_embd + d] = acc * inv_hc;
            }
        hidden_states = std::move(mixed);
        qwen4_hc_.clear();
    }

    // BertModel (M7) has no norm after the encoder stack — skip for None.
    Tensor normed_states = hidden_states;
    if (graph_.final_norm.kind != NormKind::None && !graph_.qwen4.active) {
        normed_states = apply_final_rms_norm(hidden_states);
    }
    Tensor logits = project_lm_head(normed_states);

    LOG_DEBUG("Decode complete. Logits: [%d, %d]", batch.n_tokens, graph_.embed.n_vocab);
    return logits;
}

std::vector<uint32_t> TransformerExecutor::complete(
    const std::vector<uint32_t>& prompt_tokens,
    int32_t n_predict,
    const llama_sampling_params& params)
{
    std::vector<uint32_t> generated;

    llama_batch prompt_batch = llama_batch::init(static_cast<int32_t>(prompt_tokens.size()), 1);
    for (size_t i = 0; i < prompt_tokens.size(); ++i) {
        prompt_batch.add_token(prompt_tokens[i], static_cast<int32_t>(i), 0, true);
    }
    Tensor logits = prefill(prompt_batch);

    for (int32_t i = 0; i < n_predict; ++i) {
        auto* logits_ptr = static_cast<float*>(logits.data_ptr());
        int32_t next_token = 0;
        float max_logit = -1e30f;
        for (int32_t j = 0; j < graph_.embed.n_vocab; ++j) {
            if (logits_ptr[j] > max_logit) {
                max_logit = logits_ptr[j];
                next_token = j;
            }
        }
        generated.push_back(static_cast<uint32_t>(next_token));

        llama_batch decode_batch = llama_batch::init(1, 1);
        decode_batch.add_token(static_cast<uint32_t>(next_token),
            static_cast<int32_t>(prompt_tokens.size() + static_cast<size_t>(i)), 0, true);
        logits = decode(decode_batch);
    }
    return generated;
}

// ── Async Execution ──────────────────────────────────────────────────────

std::shared_ptr<AsyncHandle> TransformerExecutor::prefill_async(const llama_batch& batch, void* stream) {
    auto handle = std::make_shared<AsyncHandle>();
    handle->stream = stream;

    uint64_t op_id = register_async_op(handle);
    handle->op_id = op_id;

    // Launch async work in a background thread
    std::thread([this, batch, handle, op_id]() {
        try {
            // Execute prefill synchronously in the async thread
             Tensor logits = prefill(batch);

             // Store result for later retrieval
             handle->result = logits;

             complete_async_op(op_id, true, "");
        } catch (const std::exception& e) {
            LOG_ERROR("Async prefill failed: %s", e.what());
            complete_async_op(op_id, false, e.what());
        }
    }).detach();

    return handle;
}

std::shared_ptr<AsyncHandle> TransformerExecutor::decode_async(const llama_batch& batch, void* stream) {
    auto handle = std::make_shared<AsyncHandle>();
    handle->stream = stream;

    uint64_t op_id = register_async_op(handle);
    handle->op_id = op_id;

    // Launch async work in a background thread
    std::thread([this, batch, handle, op_id]() {
        try {
            // Execute decode synchronously in the async thread
             Tensor logits = decode(batch);

             // Store result for later retrieval
             handle->result = logits;

             complete_async_op(op_id, true, "");
        } catch (const std::exception& e) {
            LOG_ERROR("Async decode failed: %s", e.what());
            complete_async_op(op_id, false, e.what());
        }
    }).detach();

    return handle;
}

void TransformerExecutor::wait(const AsyncHandle& handle) {
    // Find the corresponding async op by op_id
    std::shared_ptr<AsyncHandle> op = find_async_op(handle.op_id);
    if (!op) {
        LOG_ERROR("wait(): Async handle not found (op_id=%llu)", (unsigned long long)handle.op_id);
        return;
    }

    // Wait for the operation to complete
    while (op->is_in_progress()) {
        // Spin-wait with a small sleep to avoid busy-waiting
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }

    // Execute callback if present and not yet executed
    execute_callback(op);
}

uint64_t TransformerExecutor::register_async_op(const std::shared_ptr<AsyncHandle>& handle) {
    std::lock_guard<std::mutex> lock(async_mutex_);
    uint64_t op_id = async_op_counter_++;
    active_async_ops_[op_id] = handle;
    return op_id;
}

void TransformerExecutor::complete_async_op(uint64_t op_id, bool success,
                                              const std::string& error_msg) {
    std::lock_guard<std::mutex> lock(async_mutex_);

    auto it = active_async_ops_.find(op_id);
    if (it != active_async_ops_.end()) {
        it->second->state = success ? AsyncHandle::State::COMPLETED : AsyncHandle::State::FAILED;
        if (!success) {
            it->second->error_message = error_msg;
        }
    }
}

void TransformerExecutor::execute_callback(const std::shared_ptr<AsyncHandle>& handle) {
    if (handle && handle->callback && handle->is_complete()) {
        try {
            handle->callback();
        } catch (const std::exception& e) {
            LOG_ERROR("Async callback threw exception: %s", e.what());
        }
    }
}

std::shared_ptr<AsyncHandle> TransformerExecutor::find_async_op(uint64_t op_id) {
    std::lock_guard<std::mutex> lock(async_mutex_);
    auto it = active_async_ops_.find(op_id);
    if (it != active_async_ops_.end()) {
        return it->second;
    }
    return nullptr;
}

// ── Tensor Residency Management ──────────────────────────────────────────

void TransformerExecutor::load_weights(llama_model& model) {
    LOG_INFO("Loading weights via WeightDispatcher...");
    weight_dispatcher_->load_weights(model, graph_.name_map);
    LOG_INFO("Weight loading complete.");
}

void TransformerExecutor::unload_weights() {
    LOG_INFO("Unloading weights from GPU...");
    if (weight_dispatcher_) weight_dispatcher_->unload_weights();
    tensor_tracker_.clear();
}

void TransformerExecutor::ensure_on_device(Tensor& tensor) {
    tensor_tracker_.ensure_on_device(tensor);
}

void TransformerExecutor::sync() {
    LOG_DEBUG("Sync completed");
}

// ── KV Cache Management ──────────────────────────────────────────────────

void TransformerExecutor::init_kv_cache(int32_t ctx_size, const std::string& cache_type) {
    if (kv_cache_initialized_) reset_kv_cache();

    LOG_INFO("Initializing KV cache: ctx_size=%d, type=%s", ctx_size, cache_type.c_str());
    // gemma4 (Track 3): owning layers only (shared-KV layers reuse the reused
    // slot); cache typed by the MAX head_dim (SWA layers zero-pad).
    int32_t kv_layers = n_layers();
    int32_t kv_head_dim = graph_.layers.empty() ? 0 : graph_.layers[0].attn.head_dim;
    if (graph_.gemma4.active && graph_.gemma4.n_layer_kv_from_start > 0) {
        kv_layers = graph_.gemma4.n_layer_kv_from_start;
        kv_head_dim = 0;
        for (const LayerSpec& l : graph_.layers) {
            kv_head_dim = std::max(kv_head_dim, l.attn.head_dim);
        }
    }
    // Qwen3.5 (Track 3): recurrent layers carry no KV cache — the full layers
    // are sparse and get a dense 0..N-1 kv_slot; the cache holds one slot per
    // full-attention layer, typed by the MAX head_dim across those layers.
    int32_t kv_head_kv = graph_.layers.empty() ? 0 : graph_.layers[0].attn.n_head_kv;
    if (graph_.qwen35.active || graph_.qwen4.active) {
        kv_layers = 0;
        kv_head_dim = 0;
        kv_head_kv = 0;
        for (const LayerSpec& l : graph_.layers) {
            if (l.attn.kind == AttentionSpec::Kind::Softmax &&
                l.attn.kv_slot >= 0) {
                kv_layers = std::max(kv_layers, l.attn.kv_slot + 1);
                kv_head_dim = std::max(kv_head_dim, l.attn.head_dim);
                kv_head_kv = std::max(kv_head_kv, l.attn.n_head_kv);
            }
        }
    }
    kv_cache_owner_ = std::make_unique<llama_kv_cache_view>(
        kv_layers,
        kv_head_kv,
        kv_head_dim,
        ctx_size, block_size_);
    kv_cache_owner_->set_cache_type(cache_type);
    kv_cache_ = kv_cache_owner_.get();
    kv_cache_initialized_ = true;

    LOG_INFO("KV cache initialized: blocks=%zu, capacity=%zu tokens",
             kv_cache_->total_blocks(), kv_cache_->capacity_tokens());
}

void TransformerExecutor::attach_kv_cache(llama_kv_cache_view* view) {
    if (kv_cache_initialized_) reset_kv_cache();
    // Non-owning: the caller (llama_context) owns the view and its lifetime.
    kv_cache_ = view;
    kv_cache_initialized_ = true;
}

void TransformerExecutor::reset_kv_cache() {
    if (kv_cache_owner_) {
        kv_cache_owner_->clear();
        kv_cache_owner_.reset();
        LOG_INFO("KV cache reset");
    }
    kv_cache_ = nullptr;
    kv_cache_initialized_ = false;
    // An attached view is only detached, never cleared or deleted here:
    // its owner manages both.
}

size_t TransformerExecutor::kv_cache_memory_used() const {
    return kv_cache_ ? kv_cache_->memory_used_bytes() : 0;
}

// ── Statistics ───────────────────────────────────────────────────────────

size_t TransformerExecutor::total_gpu_memory_used() const {
    size_t total = tensor_tracker_.total_memory_bytes();
    if (kv_cache_) total += kv_cache_->memory_used_bytes();
    return total;
}

int32_t TransformerExecutor::n_sequences() const {
    std::lock_guard<std::mutex> lock(sequences_mutex_);
    return static_cast<int32_t>(active_sequences_.size());
}

// ── Layer Execution ──────────────────────────────────────────────────────

void TransformerExecutor::execute_layer(
    int32_t layer_idx,
    const Tensor& input,
    Tensor& output)
{
    // LFM2 (and similar hybrid archs) interleave standard-attention blocks with
    // shortconv blocks. The routing is by weight presence, not by a hardcoded
    // pattern, so it works for any arch that follows the "one or the other per
    // block" convention (the GGUF only stores the tensors a block uses).
    const auto attn_kind = layer_spec(layer_idx).attn.kind;
    auto run = [this, layer_idx, attn_kind, &input, &output]() {
        // Qwen4 owns its full layer (HC residual + attn/SSM + MoE).
        if (graph_.qwen4.active) {
            execute_qwen4_layer(layer_idx, input, output);
            return;
        }
        if (attn_kind == AttentionSpec::Kind::Shortconv)
            execute_shortconv(layer_idx, input, output);
        else if (attn_kind == AttentionSpec::Kind::Mla)
            execute_mla(layer_idx, input, output);
        else if (attn_kind == AttentionSpec::Kind::Ssm)
            execute_ssm(layer_idx, input, output);
        else if (attn_kind == AttentionSpec::Kind::LinearLa)
            execute_linear_la(layer_idx, input, output);
        else if (attn_kind == AttentionSpec::Kind::Kda)
            execute_kda(layer_idx, input, output);
        else if (attn_kind == AttentionSpec::Kind::Qwen35Recr)
            execute_qwen35_recr(layer_idx, input, output);
        else
            execute_attention(layer_idx, input, output);
        execute_ffn(layer_idx, output, output);
    };

    // gemma4 owns its own stack (host-side PLE step + post-norms + layer-out
    // scale), so it stays on the synchronous path rather than the scheduler.
    DeviceType dev = device_type();
    if (dev == DeviceType::CPU || graph_.gemma4.active || graph_.qwen4.active) {
        run();
    } else if (scheduler_) {
        ExecutionPlan plan = build_gpu_layer_plan(layer_idx, input, output);
        scheduler_->execute(plan);
    } else {
        run();
    }

    // gemma4 (Track 3): per-layer PLE branch + layer-out scale — applied after
    // the attention+FFN sublayer (+ their residuals), per the reference block.
    if (graph_.gemma4.active) {
        execute_gemma4_ple_layer(layer_idx, output);
    }

    LOG_DEBUG("Layer %d complete (%s)", layer_idx,
              attn_kind == AttentionSpec::Kind::Shortconv ? "shortconv"
              : attn_kind == AttentionSpec::Kind::Mla ? "mla"
              : attn_kind == AttentionSpec::Kind::Ssm ? "ssm"
               : attn_kind == AttentionSpec::Kind::Kda ? "kda"
               : attn_kind == AttentionSpec::Kind::Qwen35Recr ? "qwen35recr" : "attn");
}

/**
 * @brief Build a GPU execution plan for one transformer layer.
 *
 * The plan calls execute_attention and execute_ffn which use real backend
 * dispatch (RMSNorm, GEMV, FlashAttention, SwiGLU). The scheduler can later
 * decompose this into finer-grained overlapping operations.
 */
ExecutionPlan TransformerExecutor::build_gpu_layer_plan(
    int32_t layer_idx,
    const Tensor& input,
    Tensor& output)
{
    ExecutionPlan plan;
    LayerOp layer_op;
    layer_op.name = "layer" + std::to_string(layer_idx) + ".full";
    const auto attn_kind = layer_spec(layer_idx).attn.kind;
    layer_op.launch = [this, layer_idx, attn_kind, &input, &output]() {
        if (attn_kind == AttentionSpec::Kind::Shortconv)
            execute_shortconv(layer_idx, input, output);
        else if (attn_kind == AttentionSpec::Kind::Mla)
            execute_mla(layer_idx, input, output);
        else if (attn_kind == AttentionSpec::Kind::Ssm)
            execute_ssm(layer_idx, input, output);
        else if (attn_kind == AttentionSpec::Kind::LinearLa)
            execute_linear_la(layer_idx, input, output);
        else if (attn_kind == AttentionSpec::Kind::Kda)
            execute_kda(layer_idx, input, output);
        else if (attn_kind == AttentionSpec::Kind::Qwen35Recr)
            execute_qwen35_recr(layer_idx, input, output);
        else
            execute_attention(layer_idx, input, output);
        execute_ffn(layer_idx, output, output);
    };
    layer_op.id = plan.add_op(std::move(layer_op));
    return plan;
}

// ── Scheduler Configuration ────────────────────────────────────────────

void TransformerExecutor::set_scheduler_config(const LayerSchedulerConfig& config) {
    scheduler_config_ = config;
    scheduler_ = create_layer_scheduler(scheduler_config_, backend_, allocator_);
    LOG_INFO("Scheduler config updated");
}

} // namespace tekom
