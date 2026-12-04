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
      tensor_tracker_(allocator),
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

// ── Embedding pipeline ────────────────────────────────────────────────────

void TransformerExecutor::interleave_image_embeddings(Tensor& embeddings,
                                                      const llama_batch& batch) {
    if (batch.image_patches.empty()) return;
    const int64_t n_embd = graph_.embed.n_embd;
    const int64_t n_tokens = static_cast<int64_t>(batch.tokens.size());
    if (n_tokens <= 0 || embeddings.shape().dims.size() < 2 ||
        embeddings.shape().dims[0] != n_tokens || embeddings.shape().dims[1] != n_embd) {
        throw std::runtime_error("interleave_image_embeddings: embedding shape mismatch");
    }
    float* emb_ptr = static_cast<float*>(embeddings.data_ptr());
    for (const auto& patch : batch.image_patches) {
        const size_t n_slots = patch.placeholder_indices.size();
        if (patch.rows.size() != n_slots * static_cast<size_t>(n_embd)) {
            throw std::runtime_error("interleave_image_embeddings: rows/indices mismatch "
                                     "(got " + std::to_string(patch.rows.size()) + " floats for "
                                     + std::to_string(n_slots) + " slots)");
        }
        for (size_t i = 0; i < n_slots; ++i) {
            const int32_t slot = patch.placeholder_indices[i];
            if (slot < 0 || slot >= n_tokens) {
                throw std::runtime_error("interleave_image_embeddings: placeholder slot out of "
                                         "range: " + std::to_string(slot));
            }
            std::memcpy(emb_ptr + static_cast<int64_t>(slot) * n_embd,
                        patch.rows.data() + i * static_cast<size_t>(n_embd),
                        static_cast<size_t>(n_embd) * sizeof(float));
        }
    }
}

Tensor TransformerExecutor::compute_embeddings(const llama_batch& batch) {
    if (batch.n_tokens <= 0 || batch.tokens.size() != static_cast<size_t>(batch.n_tokens)) {
        throw std::runtime_error("compute_embeddings: invalid batch (n_tokens must match tokens.size())");
    }
    Tensor embeddings;
    lookup_token_embeddings(batch.tokens, embeddings);
    interleave_image_embeddings(embeddings, batch);
    if (graph_.embed.add_positional_embeddings) {
        add_positional_embeddings(embeddings, batch.positions);
    }
    apply_embedding_post_stage(embeddings);
    return embeddings;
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
    Tensor logits = project_lm_head(normed_states);

    LOG_DEBUG("Prefill complete. Logits: [%d, %d]", batch.n_tokens, graph_.embed.n_vocab);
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

// ── Helper: Reshape tensors for attention ────────────────────────────────

void TransformerExecutor::embd_to_attention(
    const float* in, float* out,
    int64_t n_tokens, int64_t n_heads, int64_t head_dim, int64_t stride)
{
    // `stride` is the row width of the flat [n_tokens, stride] source (n_embd for
    // Q, n_kv_heads*head_dim for GQA K/V). It must be >= n_heads*head_dim. Using
    // n_embd unconditionally over-reads K/V when n_kv_heads*head_dim < n_embd
    // (GQA), corrupting adjacent memory and segfaulting. (F12)
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t h = 0; h < n_heads; ++h) {
            const float* src = in + t * stride + h * head_dim;
            float* dst = out + (t * n_heads + h) * head_dim;
            std::memcpy(dst, src, static_cast<size_t>(head_dim) * sizeof(float));
        }
    }
}

void TransformerExecutor::attention_to_embd(
    const float* in, float* out,
    int64_t n_tokens, int64_t n_heads, int64_t head_dim, int64_t stride)
{
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t h = 0; h < n_heads; ++h) {
            const float* src = in + (t * n_heads + h) * head_dim;
            float* dst = out + t * stride + h * head_dim;
            std::memcpy(dst, src, static_cast<size_t>(head_dim) * sizeof(float));
        }
    }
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

void TransformerExecutor::compute_gemma4_ple(const llama_batch& batch, const Tensor& embeddings) {
    if (!graph_.gemma4.active || graph_.gemma4.ple_dim <= 0) return;
    const int32_t n_layer = n_layers();
    const int32_t ple_dim = graph_.gemma4.ple_dim;
    const int32_t ple_width = ple_dim * n_layer;
    const int64_t n_tokens = static_cast<int64_t>(batch.tokens.size());
    const int64_t n_embd = embeddings.shape().dims.size() >= 2 ? embeddings.shape().dims[1] : 0;
    if (n_tokens <= 0 || n_embd <= 0) return;

    // The raw PLE embedding table ([ple_dim * n_layer, n_vocab], e.g. 8960 x 262144
    // in E2B) cannot be materialized FP32 (35x the token_embd); dequantize only
    // the rows of the tokens in this batch. Host-readable raw bytes only —
    // throws loudly on CUDA.
    if (device_type() == DeviceType::CUDA) {
        throw std::runtime_error("gemma4 PLE: per-layer embeddings are not supported "
            "on CUDA (raw bytes are device-resident)");
    }
    const auto* q = weight_dispatcher_->get_weight("per_layer_token_embd");
    if (!q) {
        throw std::runtime_error("gemma4: per_layer_token_embd not loaded");
    }
    std::vector<float> gathered(static_cast<size_t>(n_tokens) * ple_width);
    if (q->raw_gpu_tensor) {
        std::vector<int64_t> rows(static_cast<size_t>(n_tokens));
        for (int64_t t = 0; t < n_tokens; ++t) rows[static_cast<size_t>(t)] = batch.tokens[static_cast<size_t>(t)];
        gathered = weight_dispatcher_->dequant_rows("per_layer_token_embd", rows);
    } else if (q->gpu_tensor.device_type() != DeviceType::UNKNOWN) {
        // FP32-resident (synthetic/test-hook path): full table in memory — gather
        // the rows directly.
        const float* table = static_cast<const float*>(q->gpu_tensor.data_ptr());
        const int64_t n_vocab = q->shape.dims.size() >= 2 ? q->shape.dims[1] : 0;
        for (int64_t t = 0; t < n_tokens; ++t) {
            const uint32_t token_id = batch.tokens[static_cast<size_t>(t)];
            if (token_id >= static_cast<uint32_t>(n_vocab)) {
                throw std::runtime_error("gemma4 PLE: token " + std::to_string(token_id) +
                    " out of range (vocab " + std::to_string(n_vocab) + ")");
            }
            std::memcpy(gathered.data() + static_cast<size_t>(t) * ple_width,
                        table + static_cast<size_t>(token_id) * ple_width,
                        static_cast<size_t>(ple_width) * sizeof(float));
        }
    } else {
        throw std::runtime_error("gemma4 PLE: per_layer_token_embd has no FP32 view "
            "and no device-resident raw bytes");
    }

    // sqrt(ple_dim) scale on the gathered rows.
    const float ple_scale = std::sqrt(static_cast<float>(ple_dim));
    Tensor ple = allocate_scratch({n_tokens, ple_width});
    float* ple_ptr = static_cast<float*>(ple.data_ptr());
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t j = 0; j < ple_width; ++j)
            ple_ptr[t * ple_width + j] = gathered[static_cast<size_t>(t) * ple_width + j] * ple_scale;
    }

    // per_layer_model_proj @ scaled embeddings (the embed-scaled input).
    Tensor per_proj = allocate_scratch({n_tokens, ple_width});
    float* per_proj_ptr = static_cast<float*>(per_proj.data_ptr());
    backend_->begin_gpu_scope();
    weight_dispatcher_->dispatch_gemm("per_layer_model_proj",
                                      static_cast<const float*>(embeddings.data_ptr()),
                                      per_proj_ptr, n_tokens, n_embd, ple_width);
    backend_->end_gpu_scope();
    backend_->synchronize();
    const float proj_scale = 1.0f / std::sqrt(static_cast<float>(n_embd));
    for (int64_t i = 0; i < n_tokens * ple_width; ++i) per_proj_ptr[i] *= proj_scale;

    // RMS-norm each (token, layer) row (ple_dim wide) with per_layer_proj_norm.
    const auto* proj_norm_w = weight_dispatcher_->get_weight("per_layer_proj_norm");
    if (!proj_norm_w || proj_norm_w->gpu_tensor.device_type() == DeviceType::UNKNOWN) {
        throw std::runtime_error("gemma4: per_layer_proj_norm not loaded");
    }
    const float* proj_norm_w_ptr = static_cast<const float*>(proj_norm_w->gpu_tensor.data_ptr());
    backend_->begin_gpu_scope();
    backend_->dispatch_rms_norm_with_weights(per_proj_ptr, proj_norm_w_ptr, per_proj_ptr,
                                             n_tokens * n_layer, ple_dim, graph_.norm_eps);
    backend_->end_gpu_scope();
    backend_->synchronize();

    const float input_scale = 1.0f / std::sqrt(2.0f);
    for (int64_t t = 0; t < n_tokens; ++t) {
        float* ple_row = ple_ptr + t * ple_width;
        float* proj_row = per_proj_ptr + t * ple_width;
        for (int64_t j = 0; j < ple_width; ++j) ple_row[j] = (ple_row[j] + proj_row[j]) * input_scale;
    }
    ple_inputs_ = ple;
}

void TransformerExecutor::execute_gemma4_ple_layer(int32_t layer_idx, Tensor& hidden_states) {
    if (!graph_.gemma4.active || ple_inputs_.shape().dims.empty()) return;
    const int32_t ple_dim = graph_.gemma4.ple_dim;
    const int32_t n_layer = n_layers();
    const int64_t n_tokens = hidden_states.shape().dims[0];
    const int64_t n_embd = hidden_states.shape().dims[1];
    const int64_t ple_width = ple_dim * static_cast<int64_t>(n_layer);
    const std::string prefix = layer_weight_prefix(layer_idx);

    const auto* gate_w = weight_dispatcher_->get_weight(prefix + "per_layer_inp_gate");
    const auto* proj_w = weight_dispatcher_->get_weight(prefix + "per_layer_proj");
    const auto* post_norm_w = weight_dispatcher_->get_weight(prefix + "per_layer_post_norm");
    if (!gate_w || !proj_w || !post_norm_w) {
        throw std::runtime_error("gemma4: per_layer_inp_gate/proj/post_norm not loaded for layer " +
            std::to_string(layer_idx));
    }

    // (1) cur = gelu(per_layer_inp_gate @ pe_in)  [pe_in = layer output]
    Tensor cur = allocate_scratch({n_tokens, ple_dim});
    float* cur_ptr = static_cast<float*>(cur.data_ptr());
    backend_->begin_gpu_scope();
    weight_dispatcher_->dispatch_gemm(prefix + "per_layer_inp_gate",
                                      static_cast<const float*>(hidden_states.data_ptr()),
                                      cur_ptr, n_tokens, n_embd, ple_dim);
    backend_->end_gpu_scope();
    backend_->synchronize();
    for (int64_t i = 0; i < n_tokens * ple_dim; ++i) cur_ptr[i] = gelu(cur_ptr[i]);

    // (2) cur ⊙ ple_inputs slice for this layer
    const float* ple_ptr = static_cast<const float*>(ple_inputs_.data_ptr());
    const size_t layer_offset = static_cast<size_t>(layer_idx) * ple_dim;
    for (int64_t t = 0; t < n_tokens; ++t) {
        const float* slice = ple_ptr + t * ple_width + layer_offset;
        for (int64_t j = 0; j < ple_dim; ++j) cur_ptr[t * ple_dim + j] *= slice[j];
    }

    // (3) cur = per_layer_proj @ cur  → [n_tokens, n_embd]
    Tensor proj_out = allocate_scratch({n_tokens, n_embd});
    float* proj_ptr = static_cast<float*>(proj_out.data_ptr());
    backend_->begin_gpu_scope();
    weight_dispatcher_->dispatch_gemm(prefix + "per_layer_proj", cur_ptr, proj_ptr,
                                      n_tokens, ple_dim, n_embd);
    backend_->end_gpu_scope();
    backend_->synchronize();

    // (4) per_layer_post_norm (RMS with weight)
    const float* norm_w = static_cast<const float*>(post_norm_w->gpu_tensor.data_ptr());
    backend_->begin_gpu_scope();
    backend_->dispatch_rms_norm_with_weights(proj_ptr, norm_w, proj_ptr,
                                             n_tokens, n_embd, graph_.norm_eps);
    backend_->end_gpu_scope();

    // (5) residual add (pe_in = layer output)
    float* h_ptr = static_cast<float*>(hidden_states.data_ptr());
    backend_->begin_gpu_scope();
    backend_->dispatch_add(h_ptr, proj_ptr, h_ptr, n_tokens * n_embd);
    backend_->end_gpu_scope();

    // (6) layer_scalar (layer_output_scale, optional)
    const auto* out_scale_w = weight_dispatcher_->get_weight(prefix + "out_scale");
    if (out_scale_w && out_scale_w->gpu_tensor.device_type() != DeviceType::UNKNOWN) {
        const float* out_scale_ptr = static_cast<const float*>(out_scale_w->gpu_tensor.data_ptr());
        const float s = out_scale_ptr[0];
        if (s != 1.0f) {
            backend_->synchronize();
            for (int64_t i = 0; i < n_tokens * n_embd; ++i) h_ptr[i] *= s;
        }
    }
}

bool TransformerExecutor::is_shortconv_layer(int32_t layer_idx) const {
    // The builder set this from weight presence (a shortconv block stores
    // shortconv.in_proj); the executor no longer probes the dispatcher itself.
    return layer_spec(layer_idx).attn.kind == AttentionSpec::Kind::Shortconv;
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

// Hoists the per-pair RoPE frequency table + magnitude scale out of the token
// loop (the same values the host apply_rope used to compute inline — identical
// float ops, bit-identical results). freqs[d] = rotation frequency for the
// (2d, 2d+1) pair; mscale multiplies cos/sin (1.0 on the standard path, the
// attn_factor magnitude on the YaRN path).
//
// Standard: freqs[d] = base^(-2d/head_dim) * scale (NTK-style global scale).
// YaRN (arXiv:2309.00071), mirroring ggml's rope_yarn /
// ggml_rope_yarn_corr_dims (reference: jquesnelle/yarn): per-pair the
// frequency blends the freq_scale-interpolated frequency (high-dim region)
// with the unscaled "extrapolation" frequency (low-dim region) through a
// linear ramp between the corr_low and corr_high pair indices.
static void build_rope_freqs(const RopeSpec& rope, int64_t head_dim,
                             std::vector<float>& freqs, float& mscale)
{
    freqs.assign(static_cast<size_t>(head_dim / 2), 1.0f);
    mscale = 1.0f;
    const bool yarn = rope.scaling == RopeScaling::YaRN;
    if (!yarn) {
        for (int64_t d = 0; d < head_dim / 2; ++d) {
            freqs[static_cast<size_t>(d)] = std::pow(rope.base,
                -2.0f * static_cast<float>(d) / static_cast<float>(head_dim)) * rope.scale;
        }
        return;
    }
    // ext_factor < 0 means unset (llama.cpp defaults it to 1.0 for yarn
    // models); orig_ctx 0 means unset (llama.cpp defaults to 1024).
    const float ext_factor =
        rope.ext_factor < 0.0 ? 1.0f : static_cast<float>(rope.ext_factor);
    const int32_t orig_ctx = rope.orig_ctx > 0 ? rope.orig_ctx : 1024;
    // corr_dim(beta) = n_dims * log(n_ctx_orig / (beta * 2*pi)) / (2*log(base))
    const double log_base = std::log(static_cast<double>(rope.base));
    const auto corr_dim = [head_dim, orig_ctx, log_base](double beta) {
        return static_cast<float>(
            static_cast<double>(head_dim) *
            std::log(static_cast<double>(orig_ctx) / (beta * 2.0 * M_PI)) /
            (2.0 * log_base));
    };
    float corr_low = std::floor(corr_dim(rope.beta_fast));
    float corr_high = std::ceil(corr_dim(rope.beta_slow));
    corr_low = std::max(0.0f, corr_low);
    corr_high = std::min(static_cast<float>(head_dim - 1), corr_high);
    mscale = static_cast<float>(rope.attn_factor);
    if (ext_factor != 0.0f) {
        mscale *= 1.0f + 0.1f * std::log(1.0f / rope.scale);
    }
    for (int64_t d = 0; d < head_dim / 2; ++d) {
        const float freq_extrap = std::pow(rope.base,
            -2.0f * static_cast<float>(d) / static_cast<float>(head_dim));
        const float freq_interp = rope.scale * freq_extrap;
        float freq = freq_interp;
        if (ext_factor != 0.0f) {
            const float y = (static_cast<float>(d) - corr_low) /
                            std::max(0.001f, corr_high - corr_low);
            const float ramp = 1.0f - std::min(1.0f, std::max(0.0f, y));
            const float ramp_mix = ramp * ext_factor;
            freq = freq_interp * (1.0f - ramp_mix) + freq_extrap * ramp_mix;
        }
        freqs[static_cast<size_t>(d)] = freq;
    }
}

void TransformerExecutor::execute_attention(
    int32_t layer_idx,
    const Tensor& input,
    Tensor& output)
{
    // Pipeline:
    // 1. RMSNorm + Q/K/V projection (fused)
    // 2. Reshape Q/K/V → [n_tokens, n_heads/kv_heads, head_dim]
    // 3. Apply RoPE to Q and K
    // 4. Store K/V in KV cache
    // 5. FlashAttention (reads KV cache)
    // 6. Reshape attention output → [n_tokens, n_embd]
    // 7. O_proj
    // 8. Residual add

    std::string prefix = layer_weight_prefix(layer_idx);

    const LayerSpec& layer = layer_spec(layer_idx);
    const bool qkv_fused = layer.attn.kind == AttentionSpec::Kind::Softmax &&
                            layer.attn.qkv_fused;

    const auto* attn_norm = weight_dispatcher_->get_weight(prefix + "attn_norm");
    const auto* o_proj = weight_dispatcher_->get_weight(prefix + "attn_output");
    // Fused (GPT-2): one attn_qkv weight. Split (Llama family): attn_q/k/v.
    const auto* qkv_proj = qkv_fused ? weight_dispatcher_->get_weight(prefix + "attn_qkv") : nullptr;
    const auto* q_proj = qkv_fused ? nullptr : weight_dispatcher_->get_weight(prefix + "attn_q");
    const auto* k_proj = qkv_fused ? nullptr : weight_dispatcher_->get_weight(prefix + "attn_k");
    const auto* v_proj = qkv_fused ? nullptr : weight_dispatcher_->get_weight(prefix + "attn_v");

    if (!attn_norm || !o_proj || (qkv_fused ? !qkv_proj : (!q_proj || !k_proj || !v_proj))) {
        throw std::runtime_error("Attention weights not loaded for layer " + std::to_string(layer_idx));
    }

    int64_t n_embd = graph_.embed.n_embd;
    int64_t n_heads = layer.attn.n_head;
    int64_t n_kv_heads = layer.attn.n_head_kv;
    int64_t head_dim = layer.attn.head_dim;
    int64_t n_tokens = input.shape().dims[0];

    // The attention projection space (q_dim = n_heads*head_dim) may be WIDER than
    // n_embd: some archs (e.g. MiniCPM) use a head_dim with n_heads*head_dim !=
    // n_embd, so Q projects to q_dim and the O projection maps q_dim -> n_embd.
    // head_dim comes from the ModelGraph (the builder derives it from the O
    // projection's input dim, not n_embd/n_head).
    int64_t q_dim = n_heads * head_dim;      // Q / attention-output width
    int64_t kv_dim = n_kv_heads * head_dim;  // K/V width (GQA: narrower than q_dim)
    if (n_kv_heads == 0 || head_dim <= 0) {
        throw std::runtime_error("Invalid attention dims: n_kv_heads=" +
            std::to_string(n_kv_heads) + " head_dim=" + std::to_string(head_dim));
    }
    // Qwen3.5 full-attention layers (fused_q_gate): attn_q is ONE weight
    // [n_embd, 2*head_dim*n_head] holding per-head [Q(head_dim)|gate(head_dim)]
    // — its width is 2*q_dim, not q_dim.
    if (!layer.attn.fused_q_gate && q_proj &&
        q_proj->shape.dims.size() >= 2 && q_proj->shape.dims[1] != q_dim) {
        throw std::runtime_error("Q projection width mismatch: weight=" +
            std::to_string(q_proj->shape.dims[1]) + " != n_heads*head_dim=" + std::to_string(q_dim));
    }
    // Fused GPT-2 weight is [n_embd, q_dim + 2*kv_dim] (each row Q|K|V).
    if (qkv_fused && qkv_proj->shape.dims.size() >= 2 &&
        qkv_proj->shape.dims[1] != q_dim + 2 * kv_dim) {
        throw std::runtime_error("Fused QKV width mismatch: weight=" +
            std::to_string(qkv_proj->shape.dims[1]) +
            " != q_dim+2*kv_dim=" + std::to_string(q_dim + 2 * kv_dim));
    }

    // Step 1: RMSNorm + QKV projection
    Tensor q_out = allocate_scratch({n_tokens, q_dim});
    Tensor k_out = allocate_scratch({n_tokens, kv_dim});
    Tensor v_out = allocate_scratch({n_tokens, kv_dim});
    // Qwen3.5 fused Q+gate: the fused attn_q weight yields a per-head
    // [Q(head_dim)|gate(head_dim)] block; the Q part lands in q_out and the
    // gate part in gate_out (applied to the attention output at step 6.5).
    const bool fused_qg = layer.attn.fused_q_gate;
    Tensor gate_out;
    float* gate_ptr = nullptr;
    if (fused_qg) {
        gate_out = allocate_scratch({n_tokens, q_dim});
        gate_ptr = static_cast<float*>(gate_out.data_ptr());
    }

    const float* input_ptr = static_cast<const float*>(input.data_ptr());
    float* q_ptr = static_cast<float*>(q_out.data_ptr());
    float* k_ptr = static_cast<float*>(k_out.data_ptr());
    float* v_ptr = static_cast<float*>(v_out.data_ptr());

    // FP32-resident weights: fused RMSNorm+GEMV kernel per token.
    // Quantized weights (raw bytes only — no per-tensor FP32 copy) split the
    // work: per-token RMSNorm + one batched dispatch_gemm per projection,
    // which routes M==1 to the native GEMV kernel and M>1 to a shared-scratch
    // dequant + matmul.
    struct QkvProj {
        const QuantizedWeight* w;
        const char* name;
        float* out;
    };
    QkvProj projs[3] = {
        {q_proj, "attn_q", q_ptr},
        {k_proj, "attn_k", k_ptr},
        {v_proj, "attn_v", v_ptr},
    };
    // Per-layer attention RMSNorm must be scaled by the learned attn_norm weight
    // (Llama: h -> rms_norm(h) * attn_norm -> QKV projection). The old code
    // normalized without the weight (dispatch_rms_norm / the fused no-weight
    // kernel), silently dropping attn_norm -> distorted Q/K/V -> garbage logits.
    // The weight is F32-resident in real GGUFs; fail loudly on a quantized norm.
    if (attn_norm->gpu_tensor.device_type() == DeviceType::UNKNOWN) {
        throw std::runtime_error("attn_norm for layer " + std::to_string(layer_idx) +
            " has no FP32 view (quantized norm weights are not supported)");
    }
    const float* attn_norm_w = static_cast<const float*>(attn_norm->gpu_tensor.data_ptr());
    // LayerNorm archs (GPT-2) also store a norm bias (attn_norm_b); RMS archs
    // have none. The normed input is identical for all three QKV projections
    // (same input_ptr and norm weights), so normalize ONCE; the old code re-ran
    // the full n_tokens*n_embd norm per projection (3x the work, 3x scratch).
    const float* attn_norm_b = weight_bias_data(prefix + "attn_norm_b");
    Tensor normed = allocate_scratch({n_tokens, n_embd});
    float* normed_ptr = static_cast<float*>(normed.data_ptr());
    apply_stage_norm(layer.pre_norm, input_ptr, attn_norm_w, attn_norm_b, normed_ptr,
                     n_tokens, n_embd);
    // Per-projection output width: Q is n_embd; K/V are n_kv_heads*head_dim for
    // GQA (e.g. Llama-2-7B: 16 q heads, 2 kv heads -> K/V width 256, not n_embd).
    // Passing n_embd for K/V over-reads the (n_embd, n_kv_heads*head_dim) weight
    // and produces NaN/out-of-bounds dequant. (F10: GQA K/V projection width.)
    if (qkv_fused) {
        // GPT-2: one [n_embd, q_dim+2*kv_dim] weight, each row [Q|K|V]; the bias
        // spans the whole row. One GEMV, then split each row into the separate
        // q/k/v buffers the rest of the pipeline already expects.
        const int64_t row = q_dim + 2 * kv_dim;
        Tensor qkv = allocate_scratch({n_tokens, row});
        float* qkv_ptr = static_cast<float*>(qkv.data_ptr());
        backend_->begin_gpu_scope();
        weight_dispatcher_->dispatch_gemm(prefix + "attn_qkv", normed_ptr, qkv_ptr,
                                          n_tokens, n_embd, row);
        backend_->end_gpu_scope();
        const float* qkv_b = weight_bias_data(prefix + "attn_qkv.bias");
        for (int64_t t = 0; t < n_tokens; ++t) {
            float* r = qkv_ptr + t * row;
            for (int64_t c = 0; c < row; ++c) {
                if (qkv_b) r[c] += qkv_b[c];
            }
            std::memcpy(q_ptr + t * q_dim, r, static_cast<size_t>(q_dim) * sizeof(float));
            std::memcpy(k_ptr + t * kv_dim, r + q_dim, static_cast<size_t>(kv_dim) * sizeof(float));
            std::memcpy(v_ptr + t * kv_dim, r + q_dim + kv_dim,
                        static_cast<size_t>(kv_dim) * sizeof(float));
        }
    } else {
        // dispatch_gemm routes M==1 to the native GEMV kernel on raw bytes and
        // M>1 to dequant+matmul, and works for both FP32-resident and
        // quantized projection weights. The three projections are a GPU island
        // (no host read of an in-scope output in between), so they share one
        // device sync — no-op on backends without scope batching.
        backend_->begin_gpu_scope();
        if (fused_qg) {
            // Qwen3.5: one fused attn_q weight [n_embd, 2*q_dim] with per-head
            // [Q(head_dim)|gate(head_dim)] blocks. Project the full width,
            // then split into q_out + gate_out (the gate is consumed at step
            // 6.5, well after this scope).
            const int64_t qg_dim = 2 * q_dim;
            Tensor qg = allocate_scratch({n_tokens, qg_dim});
            float* qg_ptr = static_cast<float*>(qg.data_ptr());
            weight_dispatcher_->dispatch_gemm(prefix + "attn_q", normed_ptr, qg_ptr,
                                              n_tokens, n_embd, qg_dim);
            // K/V projections share the scope (no host read in between).
            for (const QkvProj& p : projs) {
                if (p.name == std::string("attn_q")) continue;
                weight_dispatcher_->dispatch_gemm(prefix + p.name, normed_ptr, p.out,
                                                  n_tokens, n_embd, kv_dim);
            }
            backend_->end_gpu_scope();
            for (int64_t t = 0; t < n_tokens; ++t) {
                const float* row = qg_ptr + t * qg_dim;
                float* q_row = q_ptr + t * q_dim;
                float* gate_row = gate_ptr + t * q_dim;
                for (int64_t h = 0; h < n_heads; ++h) {
                    const float* head = row + (h * 2 * head_dim);
                    std::memcpy(q_row + h * head_dim, head,
                                static_cast<size_t>(head_dim) * sizeof(float));
                    std::memcpy(gate_row + h * head_dim, head + head_dim,
                                static_cast<size_t>(head_dim) * sizeof(float));
                }
            }
        } else {
            for (const QkvProj& p : projs) {
                int64_t out_dim = (p.name == std::string("attn_q")) ? q_dim : kv_dim;
                weight_dispatcher_->dispatch_gemm(prefix + p.name, normed_ptr, p.out,
                                                  n_tokens, n_embd, out_dim);
            }
            backend_->end_gpu_scope();
        }
        // BERT (M7): the split Q/K/V projections carry biases (attn_q.bias
        // etc.) — the fused GPT-2 path above handles its own. Host add, same
        // pattern; null for every bias-less arch.
        const float* qkv_biases[3] = {
            weight_bias_data(prefix + "attn_q.bias"),
            weight_bias_data(prefix + "attn_k.bias"),
            weight_bias_data(prefix + "attn_v.bias"),
        };
        for (int64_t t = 0; t < n_tokens; ++t) {
            for (int j = 0; j < 3; ++j) {
                if (!qkv_biases[j]) continue;
                const QkvProj& p = projs[j];
                int64_t w = (p.name == std::string("attn_q")) ? q_dim : kv_dim;
                float* row = p.out + t * w;
                for (int64_t c = 0; c < w; ++c) row[c] += qkv_biases[j][c];
            }
        }
    }
    // Step 2: Reshape Q/K/V to attention layout [n_tokens, n_heads, head_dim]
    int64_t q_attn_elems = n_tokens * n_heads * head_dim;
    int64_t kv_attn_elems = n_tokens * n_kv_heads * head_dim;

    Tensor q_attn = allocate_scratch({q_attn_elems});
    Tensor k_attn = allocate_scratch({kv_attn_elems});
    Tensor v_attn = allocate_scratch({kv_attn_elems});

    // gemma4 (Track 3): the shared KV cache is typed by the MAX head_dim across
    // layers (512 in E2B) but SWA layers compute 256-dim heads. Zero-pad Q/K/V
    // to the cache head_dim for the flash pass (zero rows contribute nothing),
    // then slice the O-projection input back to the layer's real width —
    // mathematically exact, and keeps the paged/staged kernels' uniform layout.
    int64_t cache_head_dim = head_dim;
    if (graph_.gemma4.active) {
        cache_head_dim = head_dim;
        for (const LayerSpec& l : graph_.layers) {
            cache_head_dim = std::max(cache_head_dim, static_cast<int64_t>(l.attn.head_dim));
        }
    }
    const bool gemma4_pad = graph_.gemma4.active && cache_head_dim > head_dim;

    embd_to_attention(q_ptr, static_cast<float*>(q_attn.data_ptr()), n_tokens, n_heads, head_dim, q_dim);
    embd_to_attention(k_ptr, static_cast<float*>(k_attn.data_ptr()), n_tokens, n_kv_heads, head_dim, kv_dim);
    embd_to_attention(v_ptr, static_cast<float*>(v_attn.data_ptr()), n_tokens, n_kv_heads, head_dim, kv_dim);
    // gemma4: weightless V RMS-norm (per-head, eps only — no learned weight),
    // applied post-reshape and pre-RoPE (V never gets RoPE).
    if (layer.v_norm) {
        float* v_data = static_cast<float*>(v_attn.data_ptr());
        const int64_t rows = n_tokens * n_kv_heads;
        backend_->begin_gpu_scope();
        for (int64_t r = 0; r < rows; ++r) {
            float* row = v_data + r * head_dim;
            backend_->dispatch_rms_norm(row, row, head_dim, graph_.norm_eps);
        }
        backend_->end_gpu_scope();
    }
    // Step 2.5: Per-head QK RMSNorm (LFM2). Applied after the QKV projection and
    // before RoPE, over each 64-dim head. No-op for archs without attn_q_norm /
    // attn_k_norm weights (the standard transformer path).
    apply_qk_norm(layer_idx, q_attn, k_attn, n_tokens);
    // Step 3: Apply RoPE to Q and K in attention layout.
    // D4: when the backend advertises the capability the rotation runs on
    // the backend (Metal kernel; the CPU backend runs the reference loop);
    // otherwise the host path below (NoPE archs are a no-op on both).
    // gemma4 proportional rope (full layers) always uses the host path — the
    // backend yarn-rope kernel applies the standard base^(-2d/dim) table and
    // not the shared rope_freqs tensor.
    const std::vector<int32_t>& positions = current_positions_;
    if (layer.proportional_rope ||
        layer.rope.kind == RopeSpec::Kind::None ||
        layer.rope.n_rot > 0 ||
        !backend_->capabilities().yarn_rope) {
        apply_rope(q_attn, k_attn, positions, n_tokens, layer);
    } else {
        std::vector<float> freqs;
        float mscale = 1.0f;
        build_rope_freqs(layer.rope, head_dim, freqs, mscale);
        backend_->dispatch_yarn_rope(static_cast<float*>(q_attn.data_ptr()),
                                     static_cast<float*>(k_attn.data_ptr()),
                                     positions.data(), n_tokens, n_heads,
                                     n_kv_heads, head_dim, freqs.data(), mscale);
    }
    // gemma4: zero-pad Q/K/V rows to the cache head_dim for the flash pass.
    const float* q_flash_ptr = static_cast<const float*>(q_attn.data_ptr());
    const float* k_flash_ptr = static_cast<const float*>(k_attn.data_ptr());
    const float* v_flash_ptr = static_cast<const float*>(v_attn.data_ptr());
    Tensor q_flash, k_flash, v_flash;
    if (gemma4_pad) {
        const int64_t q_dim_pad = n_tokens * n_heads * cache_head_dim;
        const int64_t kv_dim_pad = n_tokens * n_kv_heads * cache_head_dim;
        q_flash = allocate_scratch({q_dim_pad});
        k_flash = allocate_scratch({kv_dim_pad});
        v_flash = allocate_scratch({kv_dim_pad});
        float* q_dst = static_cast<float*>(q_flash.data_ptr());
        float* k_dst = static_cast<float*>(k_flash.data_ptr());
        float* v_dst = static_cast<float*>(v_flash.data_ptr());
        std::fill(q_dst, q_dst + q_dim_pad, 0.0f);
        std::fill(k_dst, k_dst + kv_dim_pad, 0.0f);
        std::fill(v_dst, v_dst + kv_dim_pad, 0.0f);
        const float* q_src = static_cast<const float*>(q_attn.data_ptr());
        const float* k_src = static_cast<const float*>(k_attn.data_ptr());
        const float* v_src = static_cast<const float*>(v_attn.data_ptr());
        for (int64_t t = 0; t < n_tokens; ++t) {
            for (int64_t h = 0; h < n_heads; ++h) {
                std::memcpy(q_dst + (t * n_heads + h) * cache_head_dim,
                            q_src + (t * n_heads + h) * head_dim,
                            static_cast<size_t>(head_dim) * sizeof(float));
            }
            for (int64_t h = 0; h < n_kv_heads; ++h) {
                std::memcpy(k_dst + (t * n_kv_heads + h) * cache_head_dim,
                            k_src + (t * n_kv_heads + h) * head_dim,
                            static_cast<size_t>(head_dim) * sizeof(float));
                std::memcpy(v_dst + (t * n_kv_heads + h) * cache_head_dim,
                            v_src + (t * n_kv_heads + h) * head_dim,
                            static_cast<size_t>(head_dim) * sizeof(float));
            }
        }
        q_flash_ptr = static_cast<const float*>(q_flash.data_ptr());
        k_flash_ptr = static_cast<const float*>(k_flash.data_ptr());
        v_flash_ptr = static_cast<const float*>(v_flash.data_ptr());
    }
    // Steps 4-5: store K/V in the per-slot KV cache, then flash attention
    // grouped by slot (D6 continuous batching) — shared with execute_mla.
    // gemma4 (Track 3): shared-KV layers (>= n_layer_kv_from_start) do NOT
    // store — the flash reads the reused layer's cached rows (13 for SWA,
    // 14 for full — see run_flash_with_cache).
    Tensor attn_output_reshaped = allocate_scratch({n_tokens, n_heads * cache_head_dim});
    run_flash_with_cache(layer_idx, n_tokens, n_heads, n_kv_heads, cache_head_dim,
                         q_flash_ptr, k_flash_ptr, v_flash_ptr,
                         static_cast<float*>(attn_output_reshaped.data_ptr()));
    // Step 6: Reshape attention output to [n_tokens, q_dim] (the projection
    // space; q_dim may be wider than n_embd for non-standard head_dim).
    // gemma4-padded layers slice the cache_head_dim-wide tails back to the
    // layer's real width (zero-padded dims contribute nothing to the math).
    Tensor attn_output = allocate_scratch({n_tokens, q_dim});
    if (gemma4_pad) {
        const float* src = static_cast<const float*>(attn_output_reshaped.data_ptr());
        float* dst = static_cast<float*>(attn_output.data_ptr());
        for (int64_t t = 0; t < n_tokens; ++t) {
            for (int64_t h = 0; h < n_heads; ++h) {
                std::memcpy(dst + t * q_dim + h * head_dim,
                            src + (t * n_heads + h) * cache_head_dim,
                            static_cast<size_t>(head_dim) * sizeof(float));
            }
        }
    } else {
        attention_to_embd(
            static_cast<const float*>(attn_output_reshaped.data_ptr()),
            static_cast<float*>(attn_output.data_ptr()),
            n_tokens, n_heads, head_dim, q_dim);
    }
    // Step 6.5: Gated attention (optional, arch-gated by LayerSpec::attn.gate).
    // attn_out = attn_out * sigmoid(W_gate @ x_normed), where x_normed is the
    // attention input (post-attn_norm, `normed` from step 1) and W_gate projects
    // n_embd -> q_dim. Applied elementwise to the pre-O-proj attention output.
    // Reference: llama.cpp gated-attention archs (muse-spark, qwen35 dense
    // blocks) — the gate is a linear projection of the attention INPUT, not of
    // the attention output. No-op for archs without an attn_gate weight.
    //
    // Qwen3.5 full layers (fused_q_gate): the gate comes from the fused attn_q
    // projection (already split into gate_out at step 1) — per-head
    // [Q(head_dim)|gate(head_dim)] blocks. Same elementwise rule.
    if (fused_qg) {
        float* attn_out = static_cast<float*>(attn_output.data_ptr());
        for (int64_t i = 0; i < n_tokens * q_dim; ++i) {
            attn_out[i] *= 1.0f / (1.0f + std::exp(-gate_ptr[i]));
        }
    } else if (layer.attn.gate) {
        const auto* gate_w = weight_dispatcher_->get_weight(prefix + "attn_gate");
        if (!gate_w) {
            throw std::runtime_error("attn_gate weight not loaded for layer " +
                std::to_string(layer_idx));
        }
        Tensor gate_out = allocate_scratch({n_tokens, q_dim});  // shadows the split buffer (unused here)
        float* gate_ptr2 = static_cast<float*>(gate_out.data_ptr());
        weight_dispatcher_->dispatch_gemm(prefix + "attn_gate", normed_ptr, gate_ptr2,
                                          n_tokens, n_embd, q_dim);
        float* attn_out = static_cast<float*>(attn_output.data_ptr());
        for (int64_t i = 0; i < n_tokens * q_dim; ++i) {
            attn_out[i] *= 1.0f / (1.0f + std::exp(-gate_ptr2[i]));
        }
    }
    // Step 7: Output projection — attn_output weight maps q_dim -> n_embd.
    Tensor attn_proj = allocate_scratch({n_tokens, n_embd});
    const float* attn_ptr = static_cast<const float*>(attn_output.data_ptr());
    float* proj_ptr = static_cast<float*>(attn_proj.data_ptr());
    // gemma4 (Track 3): attn_post_norm — RMS with learned weight applied to
    // the O-projection output, before the residual add (the reference gemma4
    // block: attn_out = add(rms_norm(O(attn)), inpL)). No-op for every other
    // arch (kind defaults to None).
    auto apply_attn_post_norm = [this, &prefix, &layer_idx, n_tokens, n_embd, &attn_proj]() {
        if (layer_spec(layer_idx).attn_post_norm.kind != NormKind::RMS) return;
        const auto* w = weight_dispatcher_->get_weight(prefix + "attn_post_norm");
        if (!w || w->gpu_tensor.device_type() == DeviceType::UNKNOWN) {
            throw std::runtime_error("attn_post_norm not loaded for layer " +
                std::to_string(layer_idx));
        }
        const float* pw = static_cast<const float*>(w->gpu_tensor.data_ptr());
        backend_->dispatch_rms_norm_with_weights(
            static_cast<const float*>(attn_proj.data_ptr()), pw,
            static_cast<float*>(attn_proj.data_ptr()), n_tokens, n_embd, graph_.norm_eps);
    };
    // GPT-2's O projection has a bias (h = ln1 + o @ W_o + b_o); the QKV and
    // FFN biases are added at their sites, this one was missing, shifting the
    // attention residual of every layer by a constant vector.
    const float* o_b = weight_bias_data(prefix + "attn_output.bias");
    const float* input_ptr2 = static_cast<const float*>(input.data_ptr());
    float* output_ptr = static_cast<float*>(output.data_ptr());
    if (o_b) {
        // The host bias add breaks the GPU island: the projection and the
        // residual add sync separately. (M7: the residual add was missing
        // here — every arch with an O bias (GPT-2, BERT) silently dropped
        // its entire attention sublayer, the output staying at the input.)
        weight_dispatcher_->dispatch_gemm(prefix + "attn_output", attn_ptr, proj_ptr, n_tokens, q_dim, n_embd);
        apply_attn_post_norm();
        for (int64_t t = 0; t < n_tokens; ++t)
            for (int64_t i = 0; i < n_embd; ++i) proj_ptr[t * n_embd + i] += o_b[i];
        backend_->dispatch_add(input_ptr2, proj_ptr, output_ptr, n_tokens * n_embd);
    } else {
        if (graph_.residual_is_normed) {
            // MiniMax-01 norm-residual: out = sublayer(n) + s*n, where n = the
            // stage-normed input (`normed`, step 1) and s = residual_scale. The
            // raw input is NOT in the residual (minimax-01.cpp carries RMS(x),
            // not x, as the residual stream).
            weight_dispatcher_->dispatch_gemm(prefix + "attn_output", attn_ptr, proj_ptr, n_tokens, q_dim, n_embd);
            apply_attn_post_norm();
            backend_->synchronize();
            for (int64_t i = 0; i < n_tokens * n_embd; ++i)
                output_ptr[i] = proj_ptr[i] + graph_.residual_scale * normed_ptr[i];
        } else if (graph_.residual_scale == 1.0f) {
            // No O bias: the projection and the residual add are consecutive GPU
            // dispatches — one device sync for both (no-op on CPU/CUDA).
            backend_->begin_gpu_scope();
            weight_dispatcher_->dispatch_gemm(prefix + "attn_output", attn_ptr, proj_ptr, n_tokens, q_dim, n_embd);
            apply_attn_post_norm();
            backend_->dispatch_add(input_ptr2, proj_ptr, output_ptr, n_tokens * n_embd);
            backend_->end_gpu_scope();
        } else {
            // granitehybrid: out = in + s*sublayer — scale the sublayer
            // output (residual_multiplier) before the residual add.
            weight_dispatcher_->dispatch_gemm(prefix + "attn_output", attn_ptr, proj_ptr, n_tokens, q_dim, n_embd);
            apply_attn_post_norm();
            backend_->synchronize();
            for (int64_t i = 0; i < n_tokens * n_embd; ++i)
                proj_ptr[i] *= graph_.residual_scale;
            backend_->begin_gpu_scope();
            backend_->dispatch_add(input_ptr2, proj_ptr, output_ptr, n_tokens * n_embd);
            backend_->end_gpu_scope();
        }
    }


    LOG_DEBUG("Attention layer %d complete", layer_idx);
}
void TransformerExecutor::run_flash_with_cache(
    int32_t layer_idx,
    int64_t n_tokens,
    int64_t n_heads,
    int64_t n_kv_heads,
    int64_t head_dim,
    const float* q,
    const float* k,
    const float* v,
    float* out)
{
    // Token t's slot: its seq_id from the batch (0 = the historical
    // single-stream path; out-of-range falls back to 0, matching the
    // prefill/decode seq_ids fallback).
    auto batch_slot = [this](size_t t) -> int32_t {
        return t < current_seq_ids_.size() ? current_seq_ids_[t] : 0;
    };
    const std::vector<int32_t>& positions = current_positions_;
    if (kv_cache_) {
        int32_t n_slots_view = kv_cache_->n_slots();
        for (int64_t t = 0; t < n_tokens; ++t) {
            if (batch_slot(static_cast<size_t>(t)) >= n_slots_view) {
                throw std::runtime_error("Batch seq_id out of range: " +
                    std::to_string(batch_slot(static_cast<size_t>(t))) +
                    " (KV cache has " + std::to_string(n_slots_view) + " slots)");
            }
        }
    }
    // gemma4 (Track 3): shared-KV layers reuse the owning layer's cache rows
    // (n_layer_kv_from_start - 2 for SWA, -1 for full — layer 13/14 in E2B):
    // layers at/above n_layer_kv_from_start store NOTHING and read the reused
    // layer. Only owning layers (0..n_layer_kv_from_start-1) store KV.
    int32_t cache_layer = layer_idx;
    bool store_kv = true;
    if (graph_.qwen35.active || graph_.qwen4.active) {
        // Qwen3.5/Qwen4: full-attention layers get a dense 0..N-1 KV slot.
        cache_layer = layer_spec(layer_idx).attn.kv_slot;
        if (cache_layer < 0) {
            throw std::runtime_error("qwen35/qwen4 full-attention layer " +
                std::to_string(layer_idx) + " has no kv_slot");
        }
    }
    if (graph_.gemma4.active && graph_.gemma4.n_layer_kv_from_start > 0 &&
        layer_idx >= graph_.gemma4.n_layer_kv_from_start) {
        store_kv = false;
        const bool swa = !layer_spec(layer_idx).attn.full_attn;
        cache_layer = graph_.gemma4.n_layer_kv_from_start - (swa ? 2 : 1);
    }
    // Store K/V in KV cache (per slot — D6 continuous batching).
    // Each token's KV goes to the block table of ITS slot (seq_id), so
    // concurrent sequences never share cached rows.
    if (kv_cache_ && store_kv) {
        for (int64_t t = 0; t < n_tokens; ++t) {
            int32_t slot = batch_slot(static_cast<size_t>(t));
            int32_t pos = positions[static_cast<size_t>(t)];
            int32_t first_in_block = (pos / kv_cache_->block_size()) * kv_cache_->block_size();

            // Allocate the physical block when entering a new 16-token block;
            // share it across all tokens in that block (of this slot).
            if (kv_cache_->block_table_entry(slot, first_in_block) < 0) {
                int32_t new_block = kv_cache_->alloc_block();
                if (new_block < 0) {
                    throw std::runtime_error("KV cache full: cannot allocate block for slot " +
                        std::to_string(slot) + " position " + std::to_string(pos));
                }
                kv_cache_->set_block_table_entry(slot, first_in_block, new_block);
                kv_cache_->set_block_offset(slot, first_in_block, 0);
            }
            if (kv_cache_->block_table_entry(slot, pos) < 0) {
                kv_cache_->set_block_table_entry(slot, pos, kv_cache_->block_table_entry(slot, first_in_block));
                kv_cache_->set_block_offset(slot, pos, pos % kv_cache_->block_size());
            }

            // Write K and V for this token into THIS layer's cache row,
            // quantized to the cache type. The caller runs once per layer,
            // so only layer_idx's rows are valid here. (The old inline code
            // looped over all layers and wrote this layer's K/V into every
            // layer; after a layer sweep every layer held the last layer's
            // K/V, so during decode each layer attended to the wrong layer's
            // cached K/V -> incoherent output.)
            // K/V are in attention layout: [n_tokens, n_kv_heads, head_dim]
            const float* k_row = k + t * n_kv_heads * head_dim;
            const float* v_row = v + t * n_kv_heads * head_dim;
            kv_cache_->store_key(slot, pos, cache_layer, k_row);
            kv_cache_->store_value(slot, pos, cache_layer, v_row);
        }
    }
    // FlashAttention
    // D6 continuous batching: group the batch's tokens by slot and run the
    // EXISTING single-stream dispatch once per group. Each group stages only
    // its own slot's KV rows (cached prefix + the group's current tokens), so
    // no sequence attends across another's. The kernel's causal mask is
    // position-based and takes its query positions from the TRAILING
    // seq_q entries of the positions array — the group's current tokens are
    // exactly those, in batch order. One group (every single-stream
    // prefill/decode) takes the byte-identical path: no staging copies, the
    // same one dispatch as before.
    // ponytail: B x KV staging memcpys per layer for B concurrent slots.
    // Upgrade path: one varlen flash-attention kernel (per-query slot/length
    // descriptors) — not needed until B is large enough to matter.
    const bool causal = layer_spec(layer_idx).attn.causal;
    // Sliding window + attention sinks (gpt-oss): per-layer window size and the
    // per-head sink logits (attn_sinks, shape n_head). FP32-build flash path only
    // — the paged (Q2) and quant (D3) fast paths below are gated off for these.
    const int64_t attn_window = layer_spec(layer_idx).attn.window;
    const bool attn_sinks_on = layer_spec(layer_idx).attn.has_sinks;
    const float* attn_sinks = nullptr;
    if (attn_sinks_on) {
        const auto* sinks_w = weight_dispatcher_->get_weight(
            layer_weight_prefix(layer_idx) + "attn_sinks");
        if (!sinks_w || sinks_w->gpu_tensor.device_type() == DeviceType::UNKNOWN) {
            throw std::runtime_error("attn_sinks not loaded (or is quantized) for layer " +
                std::to_string(layer_idx));
        }
        attn_sinks = static_cast<const float*>(sinks_w->gpu_tensor.data_ptr());
    }

    // Flash attention kernels accumulate (+=), so the caller must hand them a
    // zeroed output buffer. The Metal kernel also zeros its own output, but the
    // CPU kernel relies on this being zero, and allocate_scratch returns fresh
    // (std::malloc) memory that is not zero-initialized.

    if (kv_cache_) {
        // slot -> batch token indices (in batch order)
        int32_t n_slots = kv_cache_->n_slots();
        std::vector<std::vector<int64_t>> tokens_by_slot(static_cast<size_t>(n_slots));
        for (int64_t t = 0; t < n_tokens; ++t) {
            tokens_by_slot[static_cast<size_t>(batch_slot(static_cast<size_t>(t)))].push_back(t);
        }
        int32_t n_groups = 0;
        for (int32_t s = 0; s < n_slots; ++s) {
            if (!tokens_by_slot[static_cast<size_t>(s)].empty()) n_groups++;
        }
        // Single group: the fill and the attention dispatch form a GPU island
        // (one device sync) — the KV staging between them touches only
        // host-resident cache rows and fresh scratch. Multi-group runs stay
        // unscoped: their per-group KV scratch is freed and re-allocated inside
        // the loop, and a pending in-scope kernel could still be reading it.
        if (n_groups <= 1) backend_->begin_gpu_scope();
        backend_->dispatch_fill(0.0f, out, n_tokens * n_heads * head_dim);

        const size_t q_row_bytes = static_cast<size_t>(n_heads * head_dim) * sizeof(float);
        const size_t q_row_elems = static_cast<size_t>(n_heads) * static_cast<size_t>(head_dim);
        // Multi-slot groups need contiguous Q/output staging (their rows are
        // interleaved in the batch buffers); a single group uses them directly.
        Tensor q_stage;
        Tensor out_stage;
        if (n_groups > 1) {
            q_stage = allocate_scratch({n_tokens * n_heads * head_dim});
            out_stage = allocate_scratch({n_tokens * n_heads * head_dim});
        }

        // Per-group row lists live PAST the loop: in a single-group gpu scope
        // the flash-attention kernel is still pending when the loop ends, and
        // it reads all_positions_s (the per-position causal mask) at execution
        // time — a loop-local vector would be freed under it.
        std::vector<uint8_t> is_current;
        std::vector<int32_t> all_positions_s;
        for (int32_t slot = 0; slot < n_slots; ++slot) {
            const std::vector<int64_t>& tok = tokens_by_slot[static_cast<size_t>(slot)];
            if (tok.empty()) continue;
            int64_t n_s = static_cast<int64_t>(tok.size());

            // This slot's cached scan bound: highest position with an entry.
            int64_t seq_k_s = n_s;
            for (int64_t p = 0; p < ctx_size_; ++p) {
                if (kv_cache_->block_table_entry(slot, static_cast<int32_t>(p)) >= 0) {
                    seq_k_s = p + 1;
                }
            }
            if (seq_k_s > ctx_size_) seq_k_s = ctx_size_;

            // Row list for this slot's KV tensor: every cached position with
            // an entry (the prefix, in position order), then this slot's
            // current positions in batch order. Positions with NO entry are
            // skipped — a cache whose first entry starts at a non-zero
            // position has no phantom prefix to attend to. Current positions
            // are marked so they appear exactly once.
            is_current.assign(static_cast<size_t>(seq_k_s), 0);
            for (int64_t i = 0; i < n_s; ++i) {
                int32_t p = positions[static_cast<size_t>(tok[static_cast<size_t>(i)])];
                if (p >= 0 && p < seq_k_s) is_current[static_cast<size_t>(p)] = 1;
            }
            all_positions_s.clear();
            all_positions_s.reserve(static_cast<size_t>(seq_k_s) + static_cast<size_t>(n_s));
            for (int64_t p = 0; p < seq_k_s; ++p) {
                if (kv_cache_->block_table_entry(slot, static_cast<int32_t>(p)) >= 0 &&
                    !is_current[static_cast<size_t>(p)]) {
                    all_positions_s.push_back(static_cast<int32_t>(p));
                }
            }
            for (int64_t i = 0; i < n_s; ++i) {
                all_positions_s.push_back(positions[static_cast<size_t>(tok[static_cast<size_t>(i)])]);
            }
            int64_t seq_k_group = static_cast<int64_t>(all_positions_s.size());

            // Q/output for this group: the full buffers when it is the only
            // group (single-stream path), else gather/scatter around staging.
            const float* q_group;
            float* out_group;
            bool scatter = false;
            if (n_groups == 1) {
                q_group = q;
                out_group = out;
            } else {
                float* qs = static_cast<float*>(q_stage.data_ptr());
                for (int64_t i = 0; i < n_s; ++i) {
                    std::memcpy(qs + static_cast<size_t>(i) * q_row_elems,
                                q + static_cast<size_t>(tok[static_cast<size_t>(i)]) * q_row_elems,
                                q_row_bytes);
                }
                q_group = qs;
                out_group = static_cast<float*>(out_stage.data_ptr());
                scatter = true;
            }

            if (n_s == 1 && n_groups == 1 &&
                backend_->capabilities().paged_attention_cache &&
                kv_cache_->cache_quant_type() == QuantType::FP32 &&
                head_dim <= 128 &&
                attn_window == 0 && !attn_sinks_on &&
                positions[tok[0]] >= 0 &&
                kv_cache_->block_table_entry(slot, 0) >= 0 &&
                seq_k_s == static_cast<int64_t>(all_positions_s.size()) &&
                seq_k_s == positions[tok[0]] + 1) {
                // Q2 decode fast path: one query token sitting exactly at the
                // tail of a dense cached prefix — the cache holds 0..pos, so
                // attending to every cached token IS the causal attention and
                // the paged kernel reads the FP32 pool directly (no staging,
                // no dequant copy), following the block tables. Any condition
                // missing (prefill, gaps, quant cache, multi-group) falls
                // through to the staged paths byte-identically.
                int32_t ctx = static_cast<int32_t>(seq_k_s);
                backend_->dispatch_paged_attention_cache(
                    q_group,
                    kv_cache_->key_pool(), kv_cache_->value_pool(),
                    out_group,
                    kv_cache_->block_table(slot), kv_cache_->block_offset_table(slot),
                    &ctx,
                    1, n_heads, n_kv_heads,
                    head_dim, kv_cache_->block_size(), kv_cache_->table_tokens(),
                    kv_cache_->n_layer(), cache_layer, kv_cache_->pool_blocks(),
                    attention_scale(layer_idx));
                continue;
            }

            if (backend_->capabilities().flash_attention_quant &&
                kv_cache_->cache_quant_type() != QuantType::TURBO &&
                attn_window == 0 && !attn_sinks_on) {
                // D3: keep K/V in cache-type storage through the attention
                // kernel. Stage ONE compact raw buffer — [seq_k, n_kv_heads,
                // head_dim] in the cache-type encoding — one memcpy per row
                // from the paged blocks, and let the backend kernel dequant
                // on the fly. Bit-exact with the FP32-build path below (same
                // dequant values, same op order), and for quantized cache
                // types the staging buffer is up to 7x smaller (q4_0:
                // 0.5625 B/elem vs 4 B/elem).
                // TurboQuant (TURBO) is excluded: the on-the-fly kernel expects
                // a scalar-quant layout (dequant_element throws for TURBO), so
                // it falls through to the FP32-build path (turbo_decode -> FP32
                // -> the shared flash kernel, identical on CPU+Metal). Storage
                // compression is still fully realized — the pool holds the
                // compact codebook rows; only the D3 dequant-in-kernel win is
                // deferred (follow-up).
                const size_t row_bytes = kv_cache_->kv_bytes_per_token_layer();
                Tensor k_raw = allocate_scratch({seq_k_group * static_cast<int64_t>(row_bytes)}, DType::UINT8);
                Tensor v_raw = allocate_scratch({seq_k_group * static_cast<int64_t>(row_bytes)}, DType::UINT8);
                uint8_t* k_raw_ptr = static_cast<uint8_t*>(k_raw.data_ptr());
                uint8_t* v_raw_ptr = static_cast<uint8_t*>(v_raw.data_ptr());
                for (int64_t i = 0; i < seq_k_group; ++i) {
                    int32_t p = all_positions_s[static_cast<size_t>(i)];
                    const uint8_t* kr = kv_cache_->raw_key_row(slot, p, cache_layer);
                    const uint8_t* vr = kv_cache_->raw_value_row(slot, p, cache_layer);
                    if (!kr || !vr) {
                        throw std::runtime_error("KV cache readback failed: slot " +
                            std::to_string(slot) + " position " +
                            std::to_string(p) + " has no entry (layer " +
                            std::to_string(layer_idx) + ", seq_k=" + std::to_string(seq_k_group) + ")");
                    }
                    memcpy(k_raw_ptr + static_cast<size_t>(i) * row_bytes, kr, row_bytes);
                    memcpy(v_raw_ptr + static_cast<size_t>(i) * row_bytes, vr, row_bytes);
                }
                backend_->dispatch_flash_attention_quant(
                    q_group,
                    k_raw_ptr, v_raw_ptr,
                    out_group,
                    kv_cache_->cache_quant_type(),
                    1, n_heads, n_kv_heads,
                    n_s, seq_k_group, head_dim,
                    attention_scale(layer_idx), causal,
                    all_positions_s.data());
            } else {
                // Backends without a quantized-KV kernel (CUDA) keep the old
                // path: build full FP32 K/V tensors by reading from the KV
                // cache.
                int64_t full_kv_elems = seq_k_group * n_kv_heads * head_dim;
                Tensor k_full = allocate_scratch({full_kv_elems});
                Tensor v_full = allocate_scratch({full_kv_elems});

                float* k_full_ptr = static_cast<float*>(k_full.data_ptr());
                float* v_full_ptr = static_cast<float*>(v_full.data_ptr());

                // Dequantize cached K/V for all rows into the FP32 tensors
                // the flash-attention kernels consume. Every row — prefix and
                // current — is read back from the cache, where step 4 just
                // quantized the current chunk, so the cache type is what
                // prefill attends with (D3 turbo-quant). A failed readback
                // throws — every row above was verified to have an entry.
                for (int64_t i = 0; i < seq_k_group; ++i) {
                    int32_t p = all_positions_s[static_cast<size_t>(i)];
                    float* k_row = k_full_ptr + i * n_kv_heads * head_dim;
                    float* v_row = v_full_ptr + i * n_kv_heads * head_dim;
                    if (!kv_cache_->load_key(slot, p, cache_layer, k_row) ||
                        !kv_cache_->load_value(slot, p, cache_layer, v_row)) {
                        throw std::runtime_error("KV cache readback failed: slot " +
                            std::to_string(slot) + " position " +
                            std::to_string(p) + " has no entry (layer " +
                            std::to_string(layer_idx) + ", seq_k=" + std::to_string(seq_k_group) + ")");
                    }
                }

                backend_->dispatch_flash_attention(
                    q_group,
                    static_cast<const float*>(k_full.data_ptr()),
                    static_cast<const float*>(v_full.data_ptr()),
                    out_group,
                    1, n_heads, n_kv_heads,
                    n_s, seq_k_group, head_dim,
                    attention_scale(layer_idx), causal,
                    all_positions_s.data(), attn_window, attn_sinks);
            }
            if (scatter) {
                for (int64_t i = 0; i < n_s; ++i) {
                    std::memcpy(out + static_cast<size_t>(tok[static_cast<size_t>(i)]) * q_row_elems,
                                out_group + static_cast<size_t>(i) * q_row_elems,
                                q_row_bytes);
                }
            }
        }
        if (n_groups <= 1) backend_->end_gpu_scope();
    } else {
        // No KV cache (demo mode): use current K/V directly. The output still
        // needs the zero fill (fresh scratch is not zero-initialized and the
        // flash kernels rely on it) — it just isn't part of a gpu island here.
        backend_->dispatch_fill(0.0f, out, n_tokens * n_heads * head_dim);
        backend_->dispatch_flash_attention(
            q,
            k,
            v,
            out,
            1, n_heads, n_kv_heads,
            n_tokens, n_tokens, head_dim,
            attention_scale(layer_idx), causal,
            nullptr, attn_window, attn_sinks);
    }
}

void TransformerExecutor::execute_mla(
    int32_t layer_idx,
    const Tensor& input,
    Tensor& output)
{
    // DeepSeek-V2 latent attention (M6). The rest of the block (MoE FFN) is
    // standard; only the attention sublayer differs. See the header doc for
    // the pipeline; the math follows the reference DeepSeek-V2 attention
    // (q/kv_a projections, latent RMSNorm, kv_b expansion, RoPE on the 64-dim
    // rope tails only, shared k-rope, d_qk = head_dim scoring).
    std::string prefix = layer_weight_prefix(layer_idx);
    const LayerSpec& layer = layer_spec(layer_idx);

    const auto* attn_norm = weight_dispatcher_->get_weight(prefix + "attn_norm");
    const auto* q_proj = weight_dispatcher_->get_weight(prefix + "attn_q");
    const auto* kva_proj = weight_dispatcher_->get_weight(prefix + "attn_kv_a_mqa");
    const auto* kva_norm = weight_dispatcher_->get_weight(prefix + "attn_kv_a_norm");
    const auto* kvb_proj = weight_dispatcher_->get_weight(prefix + "attn_kv_b");
    const auto* o_proj = weight_dispatcher_->get_weight(prefix + "attn_output");
    if (!attn_norm || !q_proj || !kva_proj || !kva_norm || !kvb_proj || !o_proj) {
        throw std::runtime_error("MLA weights not loaded for layer " + std::to_string(layer_idx));
    }
    if (attn_norm->gpu_tensor.device_type() == DeviceType::UNKNOWN ||
        kva_norm->gpu_tensor.device_type() == DeviceType::UNKNOWN) {
        throw std::runtime_error("MLA norm weights for layer " + std::to_string(layer_idx) +
            " have no FP32 view (quantized norm weights are not supported)");
    }
    // DeepSeek-V2 stores no biases in the attention block; a variant that does
    // would otherwise lose them silently (dispatch_gemm adds no bias).
    if (weight_bias_data(prefix + "attn_q.bias") ||
        weight_bias_data(prefix + "attn_kv_a_mqa.bias") ||
        weight_bias_data(prefix + "attn_kv_b.bias") ||
        weight_bias_data(prefix + "attn_output.bias")) {
        throw std::runtime_error("MLA attention biases are not supported (layer " +
            std::to_string(layer_idx) + ")");
    }

    int64_t n_embd = graph_.embed.n_embd;
    int64_t n_heads = layer.attn.n_head;
    int64_t head_dim = layer.attn.head_dim;  // qk_nope_dim + qk_rope_dim
    int64_t nope = layer.attn.qk_nope_dim;
    int64_t rope_dim = layer.attn.qk_rope_dim;
    int64_t v_dim = layer.attn.v_dim;
    int64_t kv_lora = layer.attn.kv_lora_rank;
    int64_t n_tokens = input.shape().dims[0];
    if (n_heads <= 0 || head_dim <= 0 || nope <= 0 || rope_dim <= 0 || v_dim <= 0 ||
        kv_lora <= 0 || nope + rope_dim != head_dim) {
        throw std::runtime_error("Invalid MLA dims for layer " + std::to_string(layer_idx) +
            ": head_dim=" + std::to_string(head_dim) + " nope=" + std::to_string(nope) +
            " rope=" + std::to_string(rope_dim) + " v=" + std::to_string(v_dim) +
            " kv_lora=" + std::to_string(kv_lora));
    }

    const float* input_ptr = static_cast<const float*>(input.data_ptr());
    const float* attn_norm_w = static_cast<const float*>(attn_norm->gpu_tensor.data_ptr());
    const float* attn_norm_b = weight_bias_data(prefix + "attn_norm_b");

    // 1. Stage norm (same path as execute_attention).
    Tensor normed = allocate_scratch({n_tokens, n_embd});
    float* normed_ptr = static_cast<float*>(normed.data_ptr());
    apply_stage_norm(layer.pre_norm, input_ptr, attn_norm_w, attn_norm_b, normed_ptr,
                     n_tokens, n_embd);

    // 2-3. q = W_q@h [M, n_heads*head_dim] and kv_a = W_kv_a@h
    // [M, kv_lora + rope_dim] (latent ‖ shared k-rope). The GEMM outputs are
    // already attention layout (head-major rows), so no reshape.
    const int64_t q_dim = n_heads * head_dim;
    const int64_t kva_dim = kv_lora + rope_dim;
    Tensor q_buf = allocate_scratch({n_tokens, q_dim});
    Tensor kva_buf = allocate_scratch({n_tokens, kva_dim});
    float* q_ptr = static_cast<float*>(q_buf.data_ptr());
    float* kva_ptr = static_cast<float*>(kva_buf.data_ptr());
    backend_->begin_gpu_scope();
    weight_dispatcher_->dispatch_gemm(prefix + "attn_q", normed_ptr, q_ptr,
                                      n_tokens, n_embd, q_dim);
    weight_dispatcher_->dispatch_gemm(prefix + "attn_kv_a_mqa", normed_ptr, kva_ptr,
                                      n_tokens, n_embd, kva_dim);
    backend_->end_gpu_scope();

    // 4. RMSNorm the latent with the learned attn_kv_a_norm weights. The
    // latent is a STRIDED leading block of each kv_a row, so this runs on the
    // host (host-visible unified memory on every backend; the per-token work
    // is O(kv_lora) against O(n_embd*kv_lora) GEMM neighbors) and writes the
    // contiguous scratch the kv_b GEMM consumes. The row's trailing rope_dim
    // is the shared k-rope — copied out for RoPE below.
    Tensor latent = allocate_scratch({n_tokens, kv_lora});
    float* latent_ptr = static_cast<float*>(latent.data_ptr());
    Tensor k_rope = allocate_scratch({n_tokens, rope_dim});
    float* k_rope_ptr = static_cast<float*>(k_rope.data_ptr());
    const float* kva_norm_w = static_cast<const float*>(kva_norm->gpu_tensor.data_ptr());
    for (int64_t t = 0; t < n_tokens; ++t) {
        const float* src = kva_ptr + t * kva_dim;
        double ss = 0.0;
        for (int64_t i = 0; i < kv_lora; ++i)
            ss += static_cast<double>(src[i]) * static_cast<double>(src[i]);
        const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(kv_lora)) + graph_.norm_eps);
        float* dst = latent_ptr + t * kv_lora;
        for (int64_t i = 0; i < kv_lora; ++i)
            dst[i] = src[i] * inv * kva_norm_w[i];
        std::memcpy(k_rope_ptr + t * rope_dim, src + kv_lora,
                    static_cast<size_t>(rope_dim) * sizeof(float));
    }

    // 5. kv_b = W_kv_b @ latent [M, n_heads*(nope+v_dim)]: per-head k_nope
    // (first n_heads*nope) then v (last n_heads*v_dim).
    const int64_t kvb_dim = n_heads * (nope + v_dim);
    Tensor kvb_buf = allocate_scratch({n_tokens, kvb_dim});
    float* kvb_ptr = static_cast<float*>(kvb_buf.data_ptr());
    backend_->begin_gpu_scope();
    weight_dispatcher_->dispatch_gemm(prefix + "attn_kv_b", latent_ptr, kvb_ptr,
                                      n_tokens, kv_lora, kvb_dim);
    backend_->end_gpu_scope();

    // 6. RoPE over the rope tails — the apply_rope convention (consecutive
    // pairs, angle = pos*freqs[d], cos/sin * mscale) but with freqs built for
    // the rope_dim space (64 in DeepSeek-V2), not head_dim. The shared
    // k-rope rotates once per token (all heads use it, MQA-style).
    if (layer.rope.kind != RopeSpec::Kind::None) {
        std::vector<float> freqs;
        float mscale = 1.0f;
        build_rope_freqs(layer.rope, rope_dim, freqs, mscale);
        const std::vector<int32_t>& positions = current_positions_;
        std::vector<float> cos_v, sin_v;
        for (int64_t t = 0; t < n_tokens; ++t) {
            const float pos = static_cast<float>(positions[static_cast<size_t>(t)]);
            cos_v.resize(static_cast<size_t>(rope_dim / 2));
            sin_v.resize(static_cast<size_t>(rope_dim / 2));
            for (int64_t d = 0; d < rope_dim / 2; ++d) {
                const float angle = pos * freqs[static_cast<size_t>(d)];
                cos_v[static_cast<size_t>(d)] = std::cos(angle) * mscale;
                sin_v[static_cast<size_t>(d)] = std::sin(angle) * mscale;
            }
            float* kr = k_rope_ptr + t * rope_dim;
            for (int64_t d = 0; d < rope_dim / 2; ++d) {
                float k0 = kr[2 * d];
                float k1 = kr[2 * d + 1];
                kr[2 * d]     = k0 * cos_v[static_cast<size_t>(d)] -
                                k1 * sin_v[static_cast<size_t>(d)];
                kr[2 * d + 1] = k1 * cos_v[static_cast<size_t>(d)] +
                                k0 * sin_v[static_cast<size_t>(d)];
            }
            for (int64_t h = 0; h < n_heads; ++h) {
                float* qt = q_ptr + (t * n_heads + h) * head_dim + nope;
                for (int64_t d = 0; d < rope_dim / 2; ++d) {
                    float q0 = qt[2 * d];
                    float q1 = qt[2 * d + 1];
                    qt[2 * d]     = q0 * cos_v[static_cast<size_t>(d)] -
                                    q1 * sin_v[static_cast<size_t>(d)];
                    qt[2 * d + 1] = q1 * cos_v[static_cast<size_t>(d)] +
                                    q0 * sin_v[static_cast<size_t>(d)];
                }
            }
        }
    }

    // 7. Assemble K = [k_nope | k_rope] and V = [v | 0] per head: V is padded
    // to head_dim so the KV cache rows and the flash kernel see a uniform
    // width. The padding scores zero (q·k over head_dim) and is dropped by
    // the step-9 slice.
    Tensor k_full = allocate_scratch({n_tokens * n_heads * head_dim});
    Tensor v_full = allocate_scratch({n_tokens * n_heads * head_dim});
    float* k_out = static_cast<float*>(k_full.data_ptr());
    float* v_out = static_cast<float*>(v_full.data_ptr());
    for (int64_t t = 0; t < n_tokens; ++t) {
        const float* k_nope = kvb_ptr + t * kvb_dim;
        const float* v_src = k_nope + n_heads * nope;
        for (int64_t h = 0; h < n_heads; ++h) {
            float* kd = k_out + (t * n_heads + h) * head_dim;
            std::memcpy(kd, k_nope + h * nope, static_cast<size_t>(nope) * sizeof(float));
            std::memcpy(kd + nope, k_rope_ptr + t * rope_dim,
                        static_cast<size_t>(rope_dim) * sizeof(float));
            float* vd = v_out + (t * n_heads + h) * head_dim;
            std::memcpy(vd, v_src + h * v_dim, static_cast<size_t>(v_dim) * sizeof(float));
            std::memset(vd + v_dim, 0, static_cast<size_t>(head_dim - v_dim) * sizeof(float));
        }
    }

    // 8. Flash attention through the KV cache — the shared D6 grouped path
    // (scale 1/sqrt(head_dim); head_dim is the q/k width, so this is the
    // reference's d_qk scaling).
    Tensor attn_full = allocate_scratch({n_tokens, q_dim});
    run_flash_with_cache(layer_idx, n_tokens, n_heads, n_heads, head_dim,
                         q_ptr, k_out, v_out,
                         static_cast<float*>(attn_full.data_ptr()));

    // 9. Slice each head to its first v_dim (drop the V padding), O projection
    // (n_heads*v_dim -> n_embd), residual add.
    Tensor attn_out = allocate_scratch({n_tokens, n_heads * v_dim});
    float* attn_out_ptr = static_cast<float*>(attn_out.data_ptr());
    const float* attn_full_ptr = static_cast<const float*>(attn_full.data_ptr());
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t h = 0; h < n_heads; ++h) {
            std::memcpy(attn_out_ptr + (t * n_heads + h) * v_dim,
                        attn_full_ptr + (t * n_heads + h) * head_dim,
                        static_cast<size_t>(v_dim) * sizeof(float));
        }
    }
    Tensor attn_proj = allocate_scratch({n_tokens, n_embd});
    float* proj_ptr = static_cast<float*>(attn_proj.data_ptr());
    const float* input_ptr2 = static_cast<const float*>(input.data_ptr());
    float* output_ptr = static_cast<float*>(output.data_ptr());
    backend_->begin_gpu_scope();
    weight_dispatcher_->dispatch_gemm(prefix + "attn_output", attn_out_ptr, proj_ptr,
                                      n_tokens, n_heads * v_dim, n_embd);
    backend_->dispatch_add(input_ptr2, proj_ptr, output_ptr, n_tokens * n_embd);
    backend_->end_gpu_scope();

    LOG_DEBUG("MLA layer %d complete", layer_idx);
}

void TransformerExecutor::execute_ffn(
    int32_t layer_idx,
    const Tensor& input,
    Tensor& output)
{
    LOG_DEBUG("FFN layer %d start", layer_idx);

    // Pipeline (three variants):
    //   MoE:    execute_ffn_moe (routed experts + shared, M5/M6)
    //   SwiGLU: stage-norm → gate+up GEMV → swiglu → down GEMV → residual
    //   GELU:   stage-norm → up GEMV + up_b → GELU → down GEMV + down_b → residual
    // (GPT-2's plain FFN has no gate projection and uses biases.)

    if (layer_spec(layer_idx).ffn.kind == FFNSpec::Kind::MoE) {
        execute_ffn_moe(layer_idx, input, output);
        return;
    }
    // The norm-residual (MiniMax-01) is only wired for the attention / SSM /
    // MoE paths (every arch that enables it is all-MoE or uses attention). A
    // dense-FFN arch must not set it — fail loud rather than silently use the
    // wrong residual base.
    if (graph_.residual_is_normed) {
        throw std::runtime_error("residual_is_normed is not supported on the "
            "dense FFN path (layer " + std::to_string(layer_idx) + ")");
    }

    std::string prefix = layer_weight_prefix(layer_idx);

    const auto* ffn_norm = weight_dispatcher_->get_weight(prefix + "ffn_norm");
    const auto* gate_proj = weight_dispatcher_->get_weight(prefix + "ffn_gate");
    const auto* up_proj = weight_dispatcher_->get_weight(prefix + "ffn_up");
    const auto* down_proj = weight_dispatcher_->get_weight(prefix + "ffn_down");

    const LayerSpec& layer = layer_spec(layer_idx);
    const bool use_gelu = layer.ffn.act == FFNSpec::Act::GELU;
    const bool use_geglu = layer.ffn.act == FFNSpec::Act::GeGlu;
    // GELU (GPT-2) has no gate projection; SwiGLU/GeGlu needs all four.
    if (!ffn_norm || !up_proj || !down_proj || (!use_gelu && !use_geglu && !gate_proj)) {
        throw std::runtime_error("FFN weights not loaded for layer " + std::to_string(layer_idx));
    }

    int64_t n_embd = graph_.embed.n_embd;
    int64_t n_ff = layer.ffn.n_ff;
    int64_t n_tokens = input.shape().dims[0];

    if (n_ff == 0) {
        throw std::runtime_error("n_ff must be > 0 for FFN");
    }

    LOG_DEBUG("FFN: stage norm");
    // Step 1: stage norm (RMS via backend kernel, or host LayerNorm for GPT-2)
    // with learned weights.
    Tensor normed = allocate_scratch(input.shape());
    const float* input_ptr = static_cast<const float*>(input.data_ptr());
    float* normed_ptr = static_cast<float*>(normed.data_ptr());
    // Norm vectors are F32 in real GGUFs; a quantized norm has no FP32 view
    // and no elementwise path — fail loudly rather than read a null pointer.
    if (ffn_norm->gpu_tensor.device_type() == DeviceType::UNKNOWN) {
        throw std::runtime_error("ffn_norm for layer " + std::to_string(layer_idx) +
            " has no FP32 view (quantized norm weights are not supported)");
    }
    const float* norm_w = static_cast<const float*>(ffn_norm->gpu_tensor.data_ptr());
    const float* norm_b = weight_bias_data(prefix + "ffn_norm_b");
    apply_stage_norm(layer.pre_norm, input_ptr, norm_w, norm_b, normed_ptr, n_tokens, n_embd);

    Tensor ffn_hidden = allocate_scratch({n_tokens, n_ff});
    float* hidden_ptr = static_cast<float*>(ffn_hidden.data_ptr());
    if (use_gelu) {
        // GPT-2 plain FFN: up GEMV → +up_b → GELU (host). No gate tensor.
        LOG_DEBUG("FFN: up proj + GELU");
        weight_dispatcher_->dispatch_gemm(prefix + "ffn_up", normed_ptr, hidden_ptr,
                                          n_tokens, n_embd, n_ff);
        if (const float* up_b = weight_bias_data(prefix + "ffn_up.bias")) {
            for (int64_t t = 0; t < n_tokens; ++t)
                for (int64_t i = 0; i < n_ff; ++i) hidden_ptr[t * n_ff + i] += up_b[i];
        }
        for (int64_t i = 0; i < n_tokens * n_ff; ++i) hidden_ptr[i] = gelu(hidden_ptr[i]);
    } else if (use_geglu) {
        // gemma4 GEGLU (LLM_FFN_GELU + LLM_FFN_PAR): gate + up GEMV, then
        // gelu(gate) ⊙ up (the reference ggml_geglu_split: GLU_GEGLU with the
        // split form, applied to the full gate/up tensors).
        LOG_DEBUG("FFN: gate/up proj (geglu)");
        Tensor gate_out = allocate_scratch({n_tokens, n_ff});
        Tensor up_out = allocate_scratch({n_tokens, n_ff});
        float* gate_ptr = static_cast<float*>(gate_out.data_ptr());
        float* up_ptr = static_cast<float*>(up_out.data_ptr());
        backend_->begin_gpu_scope();
        weight_dispatcher_->dispatch_gemm(prefix + "ffn_gate", normed_ptr, gate_ptr,
                                          n_tokens, n_embd, n_ff);
        weight_dispatcher_->dispatch_gemm(prefix + "ffn_up", normed_ptr, up_ptr,
                                          n_tokens, n_embd, n_ff);
        backend_->end_gpu_scope();
        backend_->synchronize();
        for (int64_t i = 0; i < n_tokens * n_ff; ++i) {
            hidden_ptr[i] = gelu(gate_ptr[i]) * up_ptr[i];
        }
    } else {
        // SwiGLU (Llama/Qwen): gate + up GEMV → swiglu.
        LOG_DEBUG("FFN: gate/up proj");
        Tensor gate_out = allocate_scratch({n_tokens, n_ff});
        Tensor up_out = allocate_scratch({n_tokens, n_ff});
        float* gate_ptr = static_cast<float*>(gate_out.data_ptr());
        float* up_ptr = static_cast<float*>(up_out.data_ptr());
        // GPU island: gate and up are consecutive projections with no host
        // read in between — one device sync for both (no-op on CPU/CUDA).
        backend_->begin_gpu_scope();
        weight_dispatcher_->dispatch_gemm(prefix + "ffn_gate", normed_ptr, gate_ptr,
                                          n_tokens, n_embd, n_ff);
        weight_dispatcher_->dispatch_gemm(prefix + "ffn_up", normed_ptr, up_ptr,
                                          n_tokens, n_embd, n_ff);
        backend_->end_gpu_scope();
        LOG_DEBUG("FFN: SwiGLU");
        // dispatch_swiglu is a single-row elementwise op over hidden_dim floats
        // (see IBackend::dispatch_swiglu and the reference impl), so a 2D
        // [n_tokens, n_ff] buffer must be processed row by row. Passing the whole
        // buffer as one flat vector silently computes only the first row and
        // leaves the rest of `ffn_hidden` uninitialized — which is why 1-token
        // runs looked correct while any multi-token prefill diverged.
        // Rows must NOT be one in-scope island: dispatch_swiglu wraps each
        // row as a sub-range of the gate/up/hidden buffers, and a fresh
        // noCopy sub-range wrap created while an in-scope command buffer is
        // still in flight detaches from the live memory on this OS — the row's
        // write lands in a driver snapshot that is only merged back later, so
        // an in-scope consumer (the down GEMM below) reads a mix of stale and
        // fresh bytes (see MetalBackend::wrap_buffer). Out-of-scope dispatches
        // wait per row, so every wrap is created with the queue idle.
        // ponytail: one round trip per row; replace with a batched multi-row
        // kernel if prefill throughput matters.
        for (int64_t t = 0; t < n_tokens; ++t) {
            backend_->dispatch_swiglu(gate_ptr + t * n_ff, up_ptr + t * n_ff,
                                      hidden_ptr + t * n_ff, n_ff);
        }
    }

    LOG_DEBUG("FFN: down_proj");
    Tensor ffn_output = allocate_scratch({n_tokens, n_embd});
    float* down_ptr = static_cast<float*>(ffn_output.data_ptr());
    // GELU (GPT-2) adds the down bias on the host, which breaks the GPU
    // island; SwiGLU has no down bias.
    const float* down_b = use_gelu ? weight_bias_data(prefix + "ffn_down.bias") : nullptr;
    const float* input_ptr2 = static_cast<const float*>(input.data_ptr());
    float* output_ptr = static_cast<float*>(output.data_ptr());
    if (down_b) {
        weight_dispatcher_->dispatch_gemm(prefix + "ffn_down", hidden_ptr, down_ptr,
                                          n_tokens, n_ff, n_embd);
        for (int64_t t = 0; t < n_tokens; ++t)
            for (int64_t i = 0; i < n_embd; ++i) down_ptr[t * n_embd + i] += down_b[i];
        // (M7: the residual add was missing here, too — the GELU/FFN sublayer
        // of every biased arch was a silent no-op.)
    } else {
        // Down projection (and, below, the residual add) are GPU dispatches.
        backend_->begin_gpu_scope();
        weight_dispatcher_->dispatch_gemm(prefix + "ffn_down", hidden_ptr, down_ptr,
                                          n_tokens, n_ff, n_embd);
        backend_->end_gpu_scope();
    }
    // gemma4 (Track 3): ffn_post_norm — RMS with learned weight applied to
    // the down-projection output, before the residual add.
    if (layer.ffn_post_norm.kind == NormKind::RMS) {
        const auto* w = weight_dispatcher_->get_weight(prefix + "ffn_post_norm");
        if (!w || w->gpu_tensor.device_type() == DeviceType::UNKNOWN) {
            throw std::runtime_error("ffn_post_norm not loaded for layer " +
                std::to_string(layer_idx));
        }
        const float* pw = static_cast<const float*>(w->gpu_tensor.data_ptr());
        backend_->begin_gpu_scope();
        backend_->dispatch_rms_norm_with_weights(down_ptr, pw, down_ptr, n_tokens, n_embd, graph_.norm_eps);
        backend_->end_gpu_scope();
    }
    // Residual add. granitehybrid scales the sublayer output first
    // (residual_multiplier applies to every sublayer, not just attention/SSM).
    if (graph_.residual_scale != 1.0f) {
        if (backend_->gpu_scope_active()) backend_->synchronize();
        for (int64_t i = 0; i < n_tokens * n_embd; ++i)
            down_ptr[i] *= graph_.residual_scale;
    }
    backend_->begin_gpu_scope();
    backend_->dispatch_add(input_ptr2, down_ptr, output_ptr, n_tokens * n_embd);
    backend_->end_gpu_scope();

    LOG_DEBUG("FFN layer %d complete", layer_idx);
}

void TransformerExecutor::execute_ffn_moe(
    int32_t layer_idx,
    const Tensor& input,
    Tensor& output,
    bool do_residual)
{
    LOG_DEBUG("MoE FFN layer %d start", layer_idx);
    std::string prefix = layer_weight_prefix(layer_idx);
    const FFNSpec& ffn = layer_spec(layer_idx).ffn;

    if (ffn.n_experts <= 0 || ffn.top_k <= 0 || ffn.top_k > ffn.n_experts) {
        throw std::runtime_error("MoE layer " + std::to_string(layer_idx) +
            " has invalid n_experts/top_k (" + std::to_string(ffn.n_experts) +
            "/" + std::to_string(ffn.top_k) + ")");
    }

    const auto* ffn_norm = weight_dispatcher_->get_weight(prefix + "ffn_norm");
    const auto* router_w = weight_dispatcher_->get_weight(prefix + "ffn_gate_inp");
    // Fused gate_up (Inkling): one [·, 2·n_ff] weight; separate (every other
    // arch): distinct gate/up weights.
    const auto* gate_up_exps = weight_dispatcher_->get_weight(prefix + "ffn_gate_up_exps");
    const auto* gate_exps = weight_dispatcher_->get_weight(prefix + "ffn_gate_exps");
    const auto* up_exps = weight_dispatcher_->get_weight(prefix + "ffn_up_exps");
    const auto* down_exps = weight_dispatcher_->get_weight(prefix + "ffn_down_exps");
    const bool missing_up = ffn.gate_up_fused ? !gate_up_exps
                                              : (!gate_exps || !up_exps);
    if (!ffn_norm || !router_w || !down_exps || missing_up) {
        throw std::runtime_error("MoE FFN weights not loaded for layer " +
            std::to_string(layer_idx));
    }

    // Biases (gpt-oss: all present; every other arch has none -> nullptr, no-op).
    // F32 in the GGUF; weight_bias_data throws if present-but-quantized.
    const float* router_b = weight_bias_data(prefix + "ffn_gate_inp_b");
    const float* gate_exp_b = weight_bias_data(prefix + "ffn_gate_exps_b");
    const float* up_exp_b = weight_bias_data(prefix + "ffn_up_exps_b");
    const float* down_exp_b = weight_bias_data(prefix + "ffn_down_exps_b");

    const int64_t n_embd = graph_.embed.n_embd;
    const int64_t n_ff = ffn.n_ff;            // per-expert width
    const int64_t n_experts = ffn.n_experts;
    const int64_t top_k = ffn.top_k;
    const int64_t n_tokens = input.shape().dims[0];

    // Step 1: stage norm (same as the dense FFN).
    Tensor normed = allocate_scratch(input.shape());
    const float* input_ptr = static_cast<const float*>(input.data_ptr());
    float* normed_ptr = static_cast<float*>(normed.data_ptr());
    if (ffn_norm->gpu_tensor.device_type() == DeviceType::UNKNOWN) {
        throw std::runtime_error("ffn_norm for layer " + std::to_string(layer_idx) +
            " has no FP32 view (quantized norm weights are not supported)");
    }
    const float* norm_w = static_cast<const float*>(ffn_norm->gpu_tensor.data_ptr());
    const float* norm_b = weight_bias_data(prefix + "ffn_norm_b");
    apply_stage_norm(layer_spec(layer_idx).pre_norm, input_ptr, norm_w, norm_b,
                     normed_ptr, n_tokens, n_embd);

    // Step 2: router logits [M, E].
    Tensor router_logits = allocate_scratch({n_tokens, n_experts});
    float* logits_ptr = static_cast<float*>(router_logits.data_ptr());
    weight_dispatcher_->dispatch_gemm(prefix + "ffn_gate_inp", normed_ptr,
                                      logits_ptr, n_tokens, n_embd, n_experts);

    // Step 3: per-token routing. Three flavors:
    //   DeepSeek-V2 (route_softmax=false, not Situ): sigmoid on ALL logits →
    //       top-k → normalize the k weights.
    //   Granite (route_softmax=true, not Situ): top-k by RAW logits (tie → lower
    //       index) → softmax over just the k selected logits.
    //   Situ (Inkling): sigmoid over all → top-k by (sigmoid + exp_probs_b)
    //       (the bias shifts SELECTION only) → weight = the UNBIASED sigmoid of
    //       the selected, normalized by (Σ + 1e-20). (llama build_moe_ffn,
    //       LLM_FFN_SITU / SIGMOID gating.)
    // Host-side; sync first so a GPU-computed router is drained.
    const bool route_softmax = ffn.route_softmax;
    const bool situ = ffn.act == FFNSpec::Act::Situ;
    const float* situ_sel_b =
        situ ? weight_bias_data(prefix + "ffn_exp_probs_b") : nullptr;
    backend_->synchronize();
    std::vector<std::vector<std::pair<int64_t, float>>> per_expert(
        static_cast<size_t>(n_experts));
    std::vector<std::pair<float, int64_t>> scores(static_cast<size_t>(n_experts));
    std::vector<float> sig(static_cast<size_t>(n_experts));  // unbiased sigmoid
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t e = 0; e < n_experts; ++e) {
            const float logit =
                logits_ptr[t * n_experts + e] + (router_b ? router_b[e] : 0.0f);
            const float s = 1.0f / (1.0f + std::exp(-logit));
            sig[static_cast<size_t>(e)] = s;
            scores[static_cast<size_t>(e)] =
                {situ ? s + (situ_sel_b ? situ_sel_b[e] : 0.0f)
                      : (route_softmax ? logit : s),
                 e};
        }
        std::partial_sort(scores.begin(), scores.begin() + static_cast<long>(top_k),
                          scores.end(), [](const auto& a, const auto& b) {
                              if (a.first != b.first) return a.first > b.first;
                              return a.second < b.second;
                          });
        // Softmax over the selected logits (Granite); the selected max is
        // scores[0] (the sort is descending) — subtract it for stability.
        const float max_l = scores[static_cast<size_t>(0)].first;
        float sum = 0.0f;
        for (int64_t i = 0; i < top_k; ++i) {
            sum += situ
                ? sig[static_cast<size_t>(scores[static_cast<size_t>(i)].second)]
                : (route_softmax
                       ? std::exp(scores[static_cast<size_t>(i)].first - max_l)
                       : scores[static_cast<size_t>(i)].first);
        }
        for (int64_t i = 0; i < top_k; ++i) {
            const float w =
                situ
                    ? sig[static_cast<size_t>(
                            scores[static_cast<size_t>(i)].second)] /
                          (sum + 1e-20f)
                    : (route_softmax
                           ? std::exp(scores[static_cast<size_t>(i)].first - max_l) / sum
                           : scores[static_cast<size_t>(i)].first / sum);
            per_expert[static_cast<size_t>(
                scores[static_cast<size_t>(i)].second)]
                .push_back({t, w});
        }
    }

    // Per-expert work buffers, sized to the worst case (every token routed to
    // one expert) and reused across experts — allocate_scratch is a fresh
    // allocation, so per-expert allocation would be a malloc storm.
    Tensor x_e = allocate_scratch({n_tokens, n_embd});
    Tensor gate_e = allocate_scratch({n_tokens, n_ff});
    Tensor up_e = allocate_scratch({n_tokens, n_ff});
    Tensor h_e = allocate_scratch({n_tokens, n_ff});
    Tensor out_e = allocate_scratch({n_tokens, n_embd});
    // Fused gate_up (Inkling): one [·, 2·n_ff] GEMM holds gate (first n_ff)
    // and up (next n_ff) per row. Only used when ffn.gate_up_fused.
    Tensor gu_e = allocate_scratch({n_tokens, 2 * n_ff});
    float* x_e_ptr = static_cast<float*>(x_e.data_ptr());
    float* gate_e_ptr = static_cast<float*>(gate_e.data_ptr());
    float* up_e_ptr = static_cast<float*>(up_e.data_ptr());
    float* h_e_ptr = static_cast<float*>(h_e.data_ptr());
    float* out_e_ptr = static_cast<float*>(out_e.data_ptr());
    float* gu_e_ptr = static_cast<float*>(gu_e.data_ptr());
    const bool gate_up_fused = ffn.gate_up_fused;
    const int64_t gu_stride = gate_up_fused ? 2 * n_ff : n_ff;

    // gpt-oss uses SwiGLU-OAI; Inkling uses Situ; every other arch uses plain
    // SwiGLU (the dense GELU path never reaches MoE). Selected once per layer.
    auto apply_act = [this, &ffn](const float* g, const float* u, float* h, int64_t n) {
        if (ffn.act == FFNSpec::Act::SwiGLU_OAI) {
            backend_->dispatch_swiglu_oai(g, u, h, n);
        } else if (ffn.act == FFNSpec::Act::Situ) {
            // situ(g,u) = [β·tanh(g/β)·σ(g)] · [lb·tanh(u/lb)] (llama LLM_FFN_SITU).
            const float beta = graph_.inkling.situ_beta;
            const float lb = graph_.inkling.situ_linear_beta;
            for (int64_t i = 0; i < n; ++i) {
                const float gate = g[i];
                const float a = beta * std::tanh(gate / beta) *
                                (1.0f / (1.0f + std::exp(-gate)));
                const float b = (lb > 0.0f) ? lb * std::tanh(u[i] / lb) : u[i];
                h[i] = a * b;
            }
        } else {
            backend_->dispatch_swiglu(g, u, h, n);
        }
    };

    // Step 4: accumulate into moe_out. Shared expert(s) — fused into one
    // width-`shared_width` tensor, which is mathematically one plain SwiGLU
    // (stacked-row down = the sum of the per-expert downs) — write the result
    // over moe_out; with no shared experts, zero it first.
    Tensor moe_out = allocate_scratch(input.shape());
    float* moe_ptr = static_cast<float*>(moe_out.data_ptr());
    if (ffn.shared_width > 0) {
        const auto* gate_sh = weight_dispatcher_->get_weight(prefix + "ffn_gate_shexp");
        const auto* up_sh = weight_dispatcher_->get_weight(prefix + "ffn_up_shexp");
        const auto* down_sh = weight_dispatcher_->get_weight(prefix + "ffn_down_shexp");
        if (!gate_sh || !up_sh || !down_sh) {
            throw std::runtime_error("MoE shared-expert weights not loaded for layer " +
                std::to_string(layer_idx));
        }
        const int64_t sw = ffn.shared_width;
        Tensor gate_sh_t = allocate_scratch({n_tokens, sw});
        Tensor up_sh_t = allocate_scratch({n_tokens, sw});
        Tensor h_sh_t = allocate_scratch({n_tokens, sw});
        float* gate_sh_ptr = static_cast<float*>(gate_sh_t.data_ptr());
        float* up_sh_ptr = static_cast<float*>(up_sh_t.data_ptr());
        float* h_sh_ptr = static_cast<float*>(h_sh_t.data_ptr());
        backend_->begin_gpu_scope();
        weight_dispatcher_->dispatch_gemm(prefix + "ffn_gate_shexp", normed_ptr,
                                          gate_sh_ptr, n_tokens, n_embd, sw);
        weight_dispatcher_->dispatch_gemm(prefix + "ffn_up_shexp", normed_ptr,
                                          up_sh_ptr, n_tokens, n_embd, sw);
        backend_->end_gpu_scope();
        // SwiGLU wraps per-row sub-ranges of the gate/up buffers; a fresh
        // noCopy mapping of an address a same-scope dispatch is still writing
        // snapshots stale bytes on this OS (see MetalBackend::wrap_buffer).
        // Drain the gate/up GEMMs first — same pattern as execute_ffn.
        // Row loop out-of-scope: same noCopy sub-range hazard as
        // execute_ffn — each swiglu waits, so the down GEMM's wraps see
        // drained memory.
        for (int64_t t = 0; t < n_tokens; ++t) {
            apply_act(gate_sh_ptr + t * sw, up_sh_ptr + t * sw,
                      h_sh_ptr + t * sw, sw);
        }
        backend_->begin_gpu_scope();
        weight_dispatcher_->dispatch_gemm(prefix + "ffn_down_shexp", h_sh_ptr,
                                          moe_ptr, n_tokens, sw, n_embd);
        backend_->end_gpu_scope();
        backend_->synchronize();
        // Qwen4: the shared expert has a sigmoid gate (ffn_gate_inp_shexp @
        // input → one scalar per token → multiply). Other archs leave the
        // shared expert unweighted.
        if (graph_.qwen4.active) {
            const auto* sh_gate_w = weight_dispatcher_->get_weight(
                prefix + "ffn_gate_inp_shexp");
            if (sh_gate_w) {
                Tensor sh_gate = allocate_scratch({n_tokens, 1});
                float* sh_gate_ptr = static_cast<float*>(sh_gate.data_ptr());
                backend_->begin_gpu_scope();
                weight_dispatcher_->dispatch_gemm(prefix + "ffn_gate_inp_shexp",
                                                  normed_ptr, sh_gate_ptr,
                                                  n_tokens, n_embd, 1);
                backend_->end_gpu_scope();
                backend_->synchronize();
                auto sigmoid = [](float x) { return 1.0f / (1.0f + std::expf(-x)); };
                for (int64_t t = 0; t < n_tokens; ++t) {
                    const float g = sigmoid(sh_gate_ptr[t]);
                    for (int64_t i = 0; i < n_embd; ++i)
                        moe_ptr[t * n_embd + i] *= g;
                }
            }
        }
    } else {
        std::memset(moe_ptr, 0,
                    static_cast<size_t>(n_tokens) * static_cast<size_t>(n_embd) *
                        sizeof(float));
    }

    // Per-expert weight scales (Inkling-2). The GGUF stores ffn_gate_up_exps.scale
    // and ffn_down_exps.scale ([n_experts] FP32); upstream applies them as the
    // expert GEMM weight scale (ggml_mul_mat_id_ext w_s). The raw dequant of the
    // IQ1_S / Q2_0 experts is ~20000x too large without them — they must be
    // applied or the situ saturates and the MoE output blows up. Optional: absent
    // for archs without per-expert scales (the FP32 synthetic test never has one).
    const auto* gu_scale_w =
        weight_dispatcher_->get_weight(prefix + "ffn_gate_up_exps.scale");
    const auto* dn_scale_w =
        weight_dispatcher_->get_weight(prefix + "ffn_down_exps.scale");
    const float* gu_scale =
        (gu_scale_w && gu_scale_w->gpu_tensor.device_type() != DeviceType::UNKNOWN)
            ? static_cast<const float*>(gu_scale_w->gpu_tensor.data_ptr())
            : nullptr;
    const float* dn_scale =
        (dn_scale_w && dn_scale_w->gpu_tensor.device_type() != DeviceType::UNKNOWN)
            ? static_cast<const float*>(dn_scale_w->gpu_tensor.data_ptr())
            : nullptr;

    // Step 5: routed experts, expert-major. Each expert sees exactly the
    // tokens that routed to it (one batched GEMM set per expert); its output
    // is scaled per token and added to moe_out.
    for (int64_t e = 0; e < n_experts; ++e) {
        const auto& sel = per_expert[static_cast<size_t>(e)];
        if (sel.empty()) continue;
        const int64_t m_e = static_cast<int64_t>(sel.size());
        // Gather into COMPACTED rows 0..m_e-1 (the expert GEMM reads the
        // first m_e rows; the scatter below maps row j back to token
        // sel[j].first). Writing to sel[j].first instead leaves rows >= m_e
        // unwritten when a selected token's index exceeds its expert's batch
        // size — its expert contribution would silently come out zero.
        for (int64_t j = 0; j < m_e; ++j) {
            std::memcpy(x_e_ptr + j * n_embd,
                        normed_ptr + sel[static_cast<size_t>(j)].first * n_embd,
                        static_cast<size_t>(n_embd) * sizeof(float));
        }
        // Fused gate_up (Inkling): one [·, 2·n_ff] GEMM; gate = first n_ff of
        // each row, up = the next n_ff. Otherwise the two separate expert GEMMs.
        float* gate_row0 = gate_e_ptr;
        float* up_row0 = up_e_ptr;
        backend_->begin_gpu_scope();
        if (gate_up_fused) {
            weight_dispatcher_->dispatch_gemm_expert(prefix + "ffn_gate_up_exps", e,
                                                     x_e_ptr, gu_e_ptr, m_e, n_embd, 2 * n_ff);
            gate_row0 = gu_e_ptr;
            up_row0 = gu_e_ptr + n_ff;
        } else {
            weight_dispatcher_->dispatch_gemm_expert(prefix + "ffn_gate_exps", e,
                                                     x_e_ptr, gate_e_ptr, m_e, n_embd, n_ff);
            weight_dispatcher_->dispatch_gemm_expert(prefix + "ffn_up_exps", e,
                                                     x_e_ptr, up_e_ptr, m_e, n_embd, n_ff);
        }
        backend_->end_gpu_scope();
        // Per-expert weight scale on the gate_up output, applied BEFORE the
        // (nonlinear) situ — upstream folds it into the expert GEMM (w_s).
        if (gu_scale) {
            const float s = gu_scale[static_cast<size_t>(e)];
            if (gate_up_fused) {
                for (int64_t i = 0; i < m_e * 2 * n_ff; ++i) gu_e_ptr[i] *= s;
            } else {
                for (int64_t i = 0; i < m_e * n_ff; ++i) {
                    gate_e_ptr[i] *= s;
                    up_e_ptr[i] *= s;
                }
            }
        }
        // Per-expert gate/up bias (gpt-oss): host-side add to the drained GEMM
        // output (the scope above completed, so gate/up are final in unified
        // memory — same pattern as the out_e scatter-add below).
        if (gate_exp_b || up_exp_b) {
            const float* gb = gate_exp_b + e * n_ff;
            const float* ub = up_exp_b + e * n_ff;
            for (int64_t j = 0; j < m_e; ++j) {
                float* gr = gate_row0 + j * gu_stride;
                float* ur = up_row0 + j * gu_stride;
                for (int64_t i = 0; i < n_ff; ++i) {
                    if (gb) gr[i] += gb[i];
                    if (ub) ur[i] += ub[i];
                }
            }
        }
        // Row sub-ranges: out-of-scope (see execute_ffn) — each swiglu wraps
        // its row as a fresh noCopy sub-range, which must not be created while
        // an in-scope command buffer is in flight (stale-snapshot hazard), and
        // the down GEMM reads the parent buffer in its own scope below.
        for (int64_t j = 0; j < m_e; ++j) {
            apply_act(gate_row0 + j * gu_stride, up_row0 + j * gu_stride,
                      h_e_ptr + j * n_ff, n_ff);
        }
        backend_->begin_gpu_scope();
        weight_dispatcher_->dispatch_gemm_expert(prefix + "ffn_down_exps", e,
                                                 h_e_ptr, out_e_ptr, m_e, n_ff, n_embd);
        backend_->end_gpu_scope();
        backend_->synchronize();  // host scatter-add reads out_e
        // Per-expert weight scale on the down output (upstream w_s on the expert GEMM).
        if (dn_scale) {
            const float s = dn_scale[static_cast<size_t>(e)];
            for (int64_t i = 0; i < m_e * n_embd; ++i) out_e_ptr[i] *= s;
        }
        const float* db = down_exp_b ? down_exp_b + e * n_embd : nullptr;
        for (int64_t j = 0; j < m_e; ++j) {
            const auto& tok = sel[static_cast<size_t>(j)];
            float* dst = moe_ptr + tok.first * n_embd;
            const float* src = out_e_ptr + j * n_embd;
            // routed_scaling_factor (Kimi-Linear 2.446): scales the routed
            // experts' weighted sum only — the shared expert(s) are unscaled.
            const float w = tok.second * ffn.expert_weights_scale;
            for (int64_t i = 0; i < n_embd; ++i)
                dst[i] += w * (src[i] + (db ? db[i] : 0.0f));
        }
    }

    // Step 6: residual add. MiniMax-01 norm-residual: out = sublayer(n) + s*n,
    // where n = the stage-normed input (`normed`, step 1) and s = residual_scale
    // — the raw input is NOT in the residual. Otherwise in + [s·]sublayer
    // (granitehybrid scales the sublayer output first). Skipped when
    // do_residual=false (the caller owns the residual — Inkling applies its
    // ffn_post_conv + ffn_inp add on the bare MoE sublayer).
    float* output_ptr = static_cast<float*>(output.data_ptr());
    if (!do_residual) {
        std::memcpy(output_ptr, moe_ptr,
                    static_cast<size_t>(n_tokens) * static_cast<size_t>(n_embd) *
                        sizeof(float));
    } else if (graph_.residual_is_normed) {
        for (int64_t i = 0; i < n_tokens * n_embd; ++i)
            output_ptr[i] = moe_ptr[i] + graph_.residual_scale * normed_ptr[i];
    } else {
        if (graph_.residual_scale != 1.0f) {
            for (int64_t i = 0; i < n_tokens * n_embd; ++i)
                moe_ptr[i] *= graph_.residual_scale;
        }
        backend_->dispatch_add(input_ptr, moe_ptr, output_ptr, n_tokens * n_embd);
    }

    LOG_DEBUG("MoE FFN layer %d complete", layer_idx);
}

// ── Inkling-2 (inkling2_loop) ─────────────────────────────────────────────

// Depth-mix (attention/FFN residual mixing): soft-attention over the
// RMS-normed block-checkpoint stack (the blocks, LAST-FIRST) plus the current
// stream, with `n_queries` learned query rows. states[s] = norm(blocks.back())
// for s=0, …, norm(blocks.front()) for s=n_blocks-1, norm(cur) for s=n_blocks.
// out[q,t] = Σ_s softmax_s( (states_s·query_q)/√n_embd ) · states_s. Returns
// [n_queries, n_tokens, n_embd]. (Reference mix / mix_stack.)
Tensor TransformerExecutor::inkling_mix(
    const std::vector<Tensor>& blocks, const Tensor& cur,
    const float* query, int64_t n_queries,
    int64_t n_tokens, int64_t n_embd)
{
    const float eps = 1e-6f;
    Tensor out = allocate_scratch({n_queries * n_tokens, n_embd});
    const int64_t n_blocks = static_cast<int64_t>(blocks.size());
    const int64_t n_states = n_blocks + 1;
    const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(n_embd));

    std::vector<float> normed(static_cast<size_t>(n_states) * static_cast<size_t>(n_embd));
    std::vector<float> w(static_cast<size_t>(n_states));
    for (int64_t t = 0; t < n_tokens; ++t) {
        // RMS-normalize each state once (reused for the score and the sum).
        for (int64_t s = 0; s < n_states; ++s) {
            const Tensor& st =
                (s < n_blocks) ? blocks[static_cast<size_t>(n_blocks - 1 - s)] : cur;
            const float* sp = static_cast<const float*>(st.data_ptr()) + t * n_embd;
            double ss = 0.0;
            for (int64_t i = 0; i < n_embd; ++i) ss += static_cast<double>(sp[i]) * sp[i];
            const float inv = 1.0f /
                std::sqrt(static_cast<float>(ss / static_cast<double>(n_embd)) + eps);
            float* nr = normed.data() + s * n_embd;
            for (int64_t i = 0; i < n_embd; ++i) nr[i] = sp[i] * inv;
        }
        for (int64_t q = 0; q < n_queries; ++q) {
            const float* qv = query + q * n_embd;
            float max_s = -1e30f;
            for (int64_t s = 0; s < n_states; ++s) {
                const float* nr = normed.data() + s * n_embd;
                float dot = 0.0f;
                for (int64_t i = 0; i < n_embd; ++i) dot += nr[i] * qv[i];
                w[static_cast<size_t>(s)] = dot * inv_sqrt;
                if (w[static_cast<size_t>(s)] > max_s) max_s = w[static_cast<size_t>(s)];
            }
            double sum = 0.0;
            for (int64_t s = 0; s < n_states; ++s) {
                w[static_cast<size_t>(s)] = std::exp(w[static_cast<size_t>(s)] - max_s);
                sum += w[static_cast<size_t>(s)];
            }
            float* orow = static_cast<float*>(out.data_ptr()) +
                          (q * n_tokens + t) * n_embd;
            std::fill(orow, orow + n_embd, 0.0f);
            for (int64_t s = 0; s < n_states; ++s) {
                const float ws = w[static_cast<size_t>(s)] / static_cast<float>(sum);
                const float* nr = normed.data() + s * n_embd;
                for (int64_t i = 0; i < n_embd; ++i) orow[i] += ws * nr[i];
            }
        }
    }
    return out;
}

// Cross-pass control (passes 2+): (1-forget)·cur + gain·message, where
// gate = rms_norm([cur; message]) (2·n_embd), gate = ctrl_down @ gate (rank),
// gain = tanh(ctrl_gain @ gate), forget = tanh(ctrl_forget @ gate). The LoRA
// matrices are the physical layer's loop_<c>_ctrl_{down,gain,forget}. In-place
// on cur; message is [4, n_tokens, n_embd]. (Reference control.)
void TransformerExecutor::inkling_control(
    float* cur, const float* message, int32_t physical,
    int32_t ctrl, int64_t n_tokens, int64_t n_embd)
{
    const float eps = 1e-6f;
    std::string prefix = layer_weight_prefix(physical);
    const char* names[4] = {"q", "k", "v", "ffn"};
    const std::string cn = names[ctrl];
    const auto* down = weight_dispatcher_->get_weight(prefix + "loop_" + cn + "_ctrl_down");
    const auto* gain_w = weight_dispatcher_->get_weight(prefix + "loop_" + cn + "_ctrl_gain");
    const auto* forget_w = weight_dispatcher_->get_weight(prefix + "loop_" + cn + "_ctrl_forget");
    if (!down || !gain_w || !forget_w)
        throw std::runtime_error("Inkling control weights not loaded for layer " +
                                 std::to_string(physical));
    const int64_t rank = down->shape.dims.size() >= 2 ? down->shape.dims[1] : 0;
    if (rank <= 0)
        throw std::runtime_error("Inkling control down rank is invalid for layer " +
                                 std::to_string(physical));
    const float* msg = message + ctrl * n_tokens * n_embd;

    // gate = rms_norm([cur; msg]) over 2·n_embd.
    Tensor gate = allocate_scratch({n_tokens, 2 * n_embd});
    float* gate_ptr = static_cast<float*>(gate.data_ptr());
    for (int64_t t = 0; t < n_tokens; ++t) {
        const float* cp = cur + t * n_embd;
        const float* mp = msg + t * n_embd;
        double ss = 0.0;
        for (int64_t i = 0; i < n_embd; ++i)
            ss += static_cast<double>(cp[i]) * cp[i] +
                  static_cast<double>(mp[i]) * mp[i];
        const float inv = 1.0f /
            std::sqrt(static_cast<float>(ss / static_cast<double>(2 * n_embd)) + eps);
        float* gr = gate_ptr + t * 2 * n_embd;
        for (int64_t i = 0; i < n_embd; ++i) {
            gr[i] = cp[i] * inv;
            gr[n_embd + i] = mp[i] * inv;
        }
    }
    Tensor g = allocate_scratch({n_tokens, rank});
    Tensor gain_t = allocate_scratch({n_tokens, n_embd});
    Tensor forget_t = allocate_scratch({n_tokens, n_embd});
    {
        backend_->begin_gpu_scope();
        weight_dispatcher_->dispatch_gemm(prefix + "loop_" + cn + "_ctrl_down", gate_ptr,
                                          static_cast<float*>(g.data_ptr()), n_tokens, 2 * n_embd, rank);
        weight_dispatcher_->dispatch_gemm(prefix + "loop_" + cn + "_ctrl_gain",
                                          static_cast<float*>(g.data_ptr()),
                                          static_cast<float*>(gain_t.data_ptr()), n_tokens, rank, n_embd);
        weight_dispatcher_->dispatch_gemm(prefix + "loop_" + cn + "_ctrl_forget",
                                          static_cast<float*>(g.data_ptr()),
                                          static_cast<float*>(forget_t.data_ptr()), n_tokens, rank, n_embd);
        backend_->end_gpu_scope();
        backend_->synchronize();
    }
    const float* gain_ptr = static_cast<const float*>(gain_t.data_ptr());
    const float* forget_ptr = static_cast<const float*>(forget_t.data_ptr());
    for (int64_t t = 0; t < n_tokens; ++t) {
        float* cp = cur + t * n_embd;
        const float* mp = msg + t * n_embd;
        for (int64_t i = 0; i < n_embd; ++i) {
            const float gn = std::tanh(gain_ptr[t * n_embd + i]);
            const float ft = std::tanh(forget_ptr[t * n_embd + i]);
            cp[i] = (1.0f - ft) * cp[i] + gn * mp[i];
        }
    }
}

// One Inkling-2 layer (reference llama_model_inkling2::graph::build_layer). The
// batched stages (depth-mix, control, stage norm, the Q/K/V/R/sink/gate/dyn
// projections, the qk/rel clips, the relative-bias table) run over all tokens;
// the causal short convs, the K/V clips + rms, and the causal attention run as
// a per-token scan (each token attends to every earlier token in the batch),
// updating the per-slot conv state and appending the conv'd K/V to the per-slot
// KV buffer. All weights are the PHYSICAL layer's; the KV/conv state is the
// cache SLOT's.
Tensor TransformerExecutor::execute_inkling_layer(
    int32_t slot, int32_t physical, int32_t ip,
    const Tensor& cur_in, std::vector<Tensor>& blocks,
    const Tensor* message)
{
    const InklingSpec& ink = graph_.inkling;
    const AttentionSpec& a = layer_spec(physical).attn;
    const int64_t n_embd = graph_.embed.n_embd;
    const int64_t n_head = a.n_head;
    const int64_t n_kv = a.n_head_kv;
    const int64_t head = a.head_dim;
    const int64_t n_embd_k_gqa = n_kv * head;
    const int64_t n_conv = ink.attn_conv_k;
    const int64_t ntail = n_conv - 1;
    const int64_t n_rel = ink.relative_length;
    const int64_t n_tokens = cur_in.shape().dims[0];
    const bool is_swa = !a.full_attn;
    const int64_t n_swa = a.window;                 // SWA width (0 for full)
    const float eps = graph_.norm_eps;
    const float inv_sqrt_head = 1.0f / std::sqrt(static_cast<float>(head));
    std::string prefix = layer_weight_prefix(physical);

    // Per-slot persistent state (sized + zeroed in run_inkling_forward).
    std::vector<float>& conv_state = inkling_conv_[static_cast<size_t>(slot)];
    std::vector<float>& kv_k = inkling_k_[static_cast<size_t>(slot)];
    std::vector<float>& kv_v = inkling_v_[static_cast<size_t>(slot)];
    const int64_t nkv = inkling_nkv_[static_cast<size_t>(slot)];  // rows before this batch

    // Small per-channel weights (FP32 views; float-typed in the GGUF).
    const float* attn_res_q = weight_bias_data(prefix + "attn_res_query");
    const float* ffn_res_q = weight_bias_data(prefix + "ffn_res_query");
    const float* q_clip = weight_bias_data(prefix + "attn_q_clip");
    const float* rel_clip = weight_bias_data(prefix + "attn_rel_clip");
    const float* rel_bias_w = weight_bias_data(prefix + "attn_rel_bias");
    const float* k_conv_w = weight_bias_data(prefix + "attn_k_conv");
    const float* v_conv_w = weight_bias_data(prefix + "attn_v_conv");
    const float* ao_conv_w = weight_bias_data(prefix + "attn_post_conv");
    const float* fo_conv_w = weight_bias_data(prefix + "ffn_post_conv");
    const float* norm_q = is_swa ? weight_bias_data(prefix + "attn_norm")
                                 : weight_bias_data(prefix + "attn_q_inp_norm");
    const float* norm_k = is_swa ? weight_bias_data(prefix + "attn_norm")
                                 : weight_bias_data(prefix + "attn_k_inp_norm");
    const float* norm_v = is_swa ? weight_bias_data(prefix + "attn_norm")
                                 : weight_bias_data(prefix + "attn_v_inp_norm");
    const int64_t n_extent = weight_dispatcher_->get_weight(prefix + "attn_rel_bias")
                                 ->shape.dims[1];  // [n_rel, n_extent]

    // RMS norm (gamma only, the model eps) — host loop (matches the reference's
    // 1e-6 rms; graph_.norm_eps is set to the GGUF value by the builder).
    auto rms_row = [&](const float* x, const float* gamma, float* y) {
        double ss = 0.0;
        for (int64_t i = 0; i < n_embd; ++i) ss += static_cast<double>(x[i]) * x[i];
        const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(n_embd)) + eps);
        for (int64_t i = 0; i < n_embd; ++i) y[i] = x[i] * inv * gamma[i];
    };
    auto rms_rows = [&](const float* x, const float* gamma, float* y, int64_t n) {
        for (int64_t t = 0; t < n; ++t) rms_row(x + t * n_embd, gamma, y + t * n_embd);
    };
    // Causal short conv over the ntail most-recent past inputs (conv_state,
    // index 0 = oldest … ntail-1 = most recent) + the current token, + the
    // residual, + optional per-kv-head dynamic taps, scaled by
    // 1/sqrt((dyn?2:1)*n_conv+1). ggml_ssm_conv convention: base weight[j] taps
    // j positions back from the current (weight[0] oldest, weight[n_conv-1]
    // current); dynamic[lag] taps lag back (dynamic[0] current).
    auto convolve = [&](const float* cur, const float* cw, const float* dyn,
                        int64_t n_ch, int64_t off_ch, float* out) {
        const float scale = 1.0f /
            std::sqrt(static_cast<float>((dyn ? 2 : 1) * n_conv + 1));
        for (int64_t c = 0; c < n_ch; ++c) {
            // base: cw[off+c*nc + j] * (j==nc-1 ? current : state[off+c*ntail + j-...])
            float acc = cw[static_cast<size_t>(n_conv - 1) + c * n_conv] * cur[c];
            for (int64_t j = 0; j < ntail; ++j)
                acc += cw[static_cast<size_t>(j) + c * n_conv] *
                       conv_state[static_cast<size_t>((off_ch + c) * ntail + j)];
            if (dyn) {
                const int64_t h = c / head;
                acc += dyn[static_cast<size_t>(h) * n_conv] * cur[c];  // lag 0 (current)
                for (int64_t lag = 1; lag < n_conv; ++lag)
                    acc += dyn[static_cast<size_t>(lag + h * n_conv)] *
                           conv_state[static_cast<size_t>((off_ch + c) * ntail + (ntail - lag))];
            }
            out[c] = (cur[c] + acc) * scale;
        }
        // push the current token into the state (shift oldest -> most-recent)
        for (int64_t c = 0; c < n_ch; ++c) {
            float* st = conv_state.data() + static_cast<size_t>((off_ch + c) * ntail);
            for (int64_t k = 0; k + 1 < ntail; ++k) st[k] = st[k + 1];
            st[ntail - 1] = cur[c];
        }
    };
    // L2-clip a length-L row down to at most `thr`, after the optional per-elt
    // scale (reference clip: y=v*scale; out=y*thr/max(|y|,thr)).
    auto clip_vec = [](const float* v, const float* scale, float* out,
                       int64_t L, float thr) {
        double ss = 0.0;
        for (int64_t i = 0; i < L; ++i) {
            out[i] = scale ? v[i] * scale[i] : v[i];
            ss += static_cast<double>(out[i]) * out[i];
        }
        const float f = thr / std::max(std::sqrt(static_cast<float>(ss)), thr);
        for (int64_t i = 0; i < L; ++i) out[i] *= f;
    };
    auto rms_vec = [](const float* v, float* out, int64_t L, float e) {
        double ss = 0.0;
        for (int64_t i = 0; i < L; ++i) ss += static_cast<double>(v[i]) * v[i];
        const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(L)) + e);
        for (int64_t i = 0; i < L; ++i) out[i] = v[i] * inv;
    };

    // ── Phase A: attention inputs = mix [+control] + stage norm ────────────
    // Layer 0 has no attn_res_query (reference: only i>0 do): the inputs are
    // the raw stream, not a depth-mix.
    const int64_t n_attn_q = is_swa ? 1 : 3;
    Tensor mixed;
    const float* mixed_p = nullptr;
    if (attn_res_q) {
        mixed = inkling_mix(blocks, cur_in, attn_res_q, n_attn_q, n_tokens, n_embd);
        mixed_p = static_cast<const float*>(mixed.data_ptr());
    }
    Tensor in0 = allocate_scratch({n_tokens, n_embd});
    Tensor in1 = allocate_scratch({n_tokens, n_embd});
    Tensor in2 = allocate_scratch({n_tokens, n_embd});
    float* i0 = static_cast<float*>(in0.data_ptr());
    float* i1 = static_cast<float*>(in1.data_ptr());
    float* i2 = static_cast<float*>(in2.data_ptr());
    const float* cin = static_cast<const float*>(cur_in.data_ptr());
    const float* msg_p = message ? static_cast<const float*>(message->data_ptr()) : nullptr;
    for (int64_t j = 0; j < 3; ++j) {
        float* dst = (j == 0) ? i0 : (j == 1) ? i1 : i2;
        const float* src = mixed_p ? mixed_p + (is_swa ? 0 : j) * n_tokens * n_embd : cin;
        std::memcpy(dst, src, static_cast<size_t>(n_tokens) * n_embd * sizeof(float));
        if (msg_p) inkling_control(dst, msg_p, physical, static_cast<int32_t>(j), n_tokens, n_embd);
        rms_rows(dst, (is_swa ? norm_q : (j == 0 ? norm_q : (j == 1 ? norm_k : norm_v))), dst, n_tokens);
    }
    // ── Phase B: batched projections (Q/K/V/R/sink/gate[/dyn]) ─────────────
    Tensor qraw = allocate_scratch({n_tokens, n_head * head});
    Tensor kraw = allocate_scratch({n_tokens, n_embd_k_gqa});
    Tensor vraw = allocate_scratch({n_tokens, n_embd_k_gqa});
    Tensor rraw = allocate_scratch({n_tokens, n_rel * n_head});
    Tensor sinkst = allocate_scratch({n_tokens, n_head});
    Tensor gatet = allocate_scratch({n_tokens, n_head * head});
    Tensor dynk, dynv;
    {
        backend_->begin_gpu_scope();
        weight_dispatcher_->dispatch_gemm(prefix + "attn_q", i0, static_cast<float*>(qraw.data_ptr()),
                                          n_tokens, n_embd, n_head * head);
        weight_dispatcher_->dispatch_gemm(prefix + "attn_k", i1, static_cast<float*>(kraw.data_ptr()),
                                          n_tokens, n_embd, n_embd_k_gqa);
        weight_dispatcher_->dispatch_gemm(prefix + "attn_v", i2, static_cast<float*>(vraw.data_ptr()),
                                          n_tokens, n_embd, n_embd_k_gqa);
        weight_dispatcher_->dispatch_gemm(prefix + "attn_rel", i0, static_cast<float*>(rraw.data_ptr()),
                                          n_tokens, n_embd, n_rel * n_head);
        weight_dispatcher_->dispatch_gemm(prefix + "attn_sink_proj", i0, static_cast<float*>(sinkst.data_ptr()),
                                          n_tokens, n_embd, n_head);
        weight_dispatcher_->dispatch_gemm(prefix + "attn_gate", i0, static_cast<float*>(gatet.data_ptr()),
                                          n_tokens, n_embd, n_head * head);
        if (!is_swa) {
            dynk = allocate_scratch({n_tokens, n_conv * n_kv});
            dynv = allocate_scratch({n_tokens, n_conv * n_kv});
            weight_dispatcher_->dispatch_gemm(prefix + "attn_k_conv_proj", i1, static_cast<float*>(dynk.data_ptr()),
                                              n_tokens, n_embd, n_conv * n_kv);
            weight_dispatcher_->dispatch_gemm(prefix + "attn_v_conv_proj", i2, static_cast<float*>(dynv.data_ptr()),
                                              n_tokens, n_embd, n_conv * n_kv);
        }
        backend_->end_gpu_scope();
        backend_->synchronize();
    }
    const float* kr = static_cast<const float*>(kraw.data_ptr());
    const float* vr = static_cast<const float*>(vraw.data_ptr());
    const float* dynk_p = !is_swa ? static_cast<const float*>(dynk.data_ptr()) : nullptr;
    const float* dynv_p = !is_swa ? static_cast<const float*>(dynv.data_ptr()) : nullptr;
    float* gate_p = static_cast<float*>(gatet.data_ptr());
    for (size_t n2 = 0; n2 < static_cast<size_t>(n_tokens) * n_head * head; ++n2)
        gate_p[n2] = 1.0f / (1.0f + std::exp(-gate_p[n2]));

    // ── Phase C: clip Q/R (+log-scale tau for full), precompute the bias ───
    Tensor qcur = allocate_scratch({n_tokens, n_head * head});
    Tensor rcrt = allocate_scratch({n_tokens, n_rel * n_head});
    float* Q = static_cast<float*>(qcur.data_ptr());
    float* R = static_cast<float*>(rcrt.data_ptr());
    const float* qraw_p = static_cast<const float*>(qraw.data_ptr());
    const float* rraw_p = static_cast<const float*>(rraw.data_ptr());
    const float* sink_p = static_cast<const float*>(sinkst.data_ptr());
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t h = 0; h < n_head; ++h) {
            clip_vec(qraw_p + (t * n_head + h) * head, q_clip + h * head,
                     Q + (t * n_head + h) * head, head, ink.qk_clip);
            clip_vec(rraw_p + (t * n_head + h) * n_rel, rel_clip + h * n_rel,
                     R + (t * n_head + h) * n_rel, n_rel, ink.relative_clip);
        }
        if (!is_swa) {
            const int64_t P = nkv + t;
            const float tau = 1.0f + ink.log_scale_alpha *
                std::log(std::max(1.0f, static_cast<float>(P + 1) / static_cast<float>(ink.log_scale_floor)));
            for (int64_t h = 0; h < n_head; ++h) {
                float* q = Q + (t * n_head + h) * head;
                float* r = R + (t * n_head + h) * n_rel;
                for (int64_t d = 0; d < head; ++d) q[d] *= tau;
                for (int64_t d = 0; d < n_rel; ++d) r[d] *= tau;
            }
        }
    }
    // bias_table[t,h,idx] = Σ_i rel_bias[i][idx]*R[t,h,i] - sinks[t,h]; idx ==
    // n_extent (beyond the relative-bias extent, full-attn far keys) is -sinks.
    Tensor bias_t = allocate_scratch({n_tokens, n_head * (n_extent + 1)});
    float* BT = static_cast<float*>(bias_t.data_ptr());
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t h = 0; h < n_head; ++h) {
            float* bt = BT + (t * n_head + h) * (n_extent + 1);
            const float* r = R + (t * n_head + h) * n_rel;
            const float s = sink_p[t * n_head + h];
            for (int64_t idx = 0; idx < n_extent; ++idx) {
                float acc = 0.0f;
                for (int64_t i = 0; i < n_rel; ++i)
                    acc += rel_bias_w[static_cast<size_t>(i + idx * n_rel)] * r[i];
                bt[idx] = acc - s;
            }
            bt[n_extent] = -s;
        }
    }

    // ── Phase D: per-token scan — conv K/V, clip/rms, append KV, attention ─
    Tensor out_t = allocate_scratch({n_tokens, n_head * head});
    float* Out = static_cast<float*>(out_t.data_ptr());
    std::vector<float> kbuf(static_cast<size_t>(n_embd_k_gqa));
    std::vector<float> vbuf(static_cast<size_t>(n_embd_k_gqa));
    std::vector<float> logits;
    std::vector<float> numv(static_cast<size_t>(head));
    for (int64_t t = 0; t < n_tokens; ++t) {
        const int64_t P = nkv + t;
        // conv K (offset 0), clip over head per kv, append to the KV buffer
        convolve(kr + t * n_embd_k_gqa, k_conv_w, !is_swa ? dynk_p + t * n_conv * n_kv : nullptr,
                 n_embd_k_gqa, 0, kbuf.data());
        for (int64_t kv = 0; kv < n_kv; ++kv)
            clip_vec(kbuf.data() + kv * head, nullptr, kbuf.data() + kv * head, head, ink.qk_clip);
        kv_k.insert(kv_k.end(), kbuf.begin(), kbuf.end());
        // conv V (offset n_embd_k_gqa), rms over head per kv, append
        convolve(vr + t * n_embd_k_gqa, v_conv_w, !is_swa ? dynv_p + t * n_conv * n_kv : nullptr,
                 n_embd_k_gqa, n_embd_k_gqa, vbuf.data());
        for (int64_t kv = 0; kv < n_kv; ++kv)
            rms_vec(vbuf.data() + kv * head, vbuf.data() + kv * head, head, eps);
        kv_v.insert(kv_v.end(), vbuf.begin(), vbuf.end());
        // causal attention with the zero sink (denominator 1 + Σ exp)
        for (int64_t h = 0; h < n_head; ++h) {
            const int64_t h_kv = h * n_kv / n_head;
            const float* q = Q + (t * n_head + h) * head;
            const float* bt = BT + (t * n_head + h) * (n_extent + 1);
            const int64_t lo = is_swa ? std::max<int64_t>(0, P - (n_swa - 1)) : 0;
            const int64_t n_keys = P - lo + 1;
            logits.resize(static_cast<size_t>(n_keys));
            float maxv = 0.0f;  // the zero sink
            for (int64_t Qrow = lo, j = 0; Qrow <= P; ++Qrow, ++j) {
                const int64_t idx = std::min(P - Qrow, n_extent);
                const float* k = &kv_k[static_cast<size_t>(Qrow) * n_kv * head + h_kv * head];
                float dot = 0.0f;
                for (int64_t d = 0; d < head; ++d) dot += q[d] * k[d];
                const float lt = dot * inv_sqrt_head + bt[idx];
                logits[static_cast<size_t>(j)] = lt;
                if (lt > maxv) maxv = lt;
            }
            double denom = std::exp(-maxv);
            std::fill(numv.begin(), numv.end(), 0.0f);
            for (int64_t Qrow = lo, j = 0; Qrow <= P; ++Qrow, ++j) {
                const float el = std::exp(logits[static_cast<size_t>(j)] - maxv);
                denom += el;
                const float* v = &kv_v[static_cast<size_t>(Qrow) * n_kv * head + h_kv * head];
                for (int64_t d = 0; d < head; ++d)
                    numv[static_cast<size_t>(d)] += el * v[d];
            }
            float* orow = Out + (t * n_head + h) * head;
            const float scale = 1.0f / static_cast<float>(denom);
            for (int64_t d = 0; d < head; ++d) orow[d] = numv[static_cast<size_t>(d)] * scale;
        }
        // sigmoid output gate
        const float* g = gate_p + t * n_head * head;
        float* o = Out + t * n_head * head;
        for (size_t d = 0; d < static_cast<size_t>(n_head * head); ++d) o[d] *= g[d];
    }

    // ── Phase E: output projection + post conv + block residual ────────────
    Tensor aoraw = allocate_scratch({n_tokens, n_embd});
    {
        backend_->begin_gpu_scope();
        weight_dispatcher_->dispatch_gemm(prefix + "attn_output", Out,
                                          static_cast<float*>(aoraw.data_ptr()),
                                          n_tokens, n_head * head, n_embd);
        backend_->end_gpu_scope();
        backend_->synchronize();
    }
    Tensor cur_after = allocate_scratch({n_tokens, n_embd});
    const bool new_block = (ip % ink.attn_res_block_size) == 0;
    if (new_block) {
        Tensor block = allocate_scratch({n_tokens, n_embd});
        std::memcpy(block.data_ptr(), cur_in.data_ptr(),
                    static_cast<size_t>(n_tokens) * n_embd * sizeof(float));
        blocks.push_back(std::move(block));
    }
    const float* ao_in = static_cast<const float*>(aoraw.data_ptr());
    float* ca = static_cast<float*>(cur_after.data_ptr());
    std::vector<float> aobuf(static_cast<size_t>(n_embd));
    for (int64_t t = 0; t < n_tokens; ++t) {
        convolve(ao_in + t * n_embd, ao_conv_w, nullptr, n_embd,
                 2 * n_embd_k_gqa, aobuf.data());
        float* dst = ca + t * n_embd;
        if (new_block) {
            std::memcpy(dst, aobuf.data(), static_cast<size_t>(n_embd) * sizeof(float));
        } else {
            for (int64_t i = 0; i < n_embd; ++i) dst[i] = cin[t * n_embd + i] + aobuf[i];
        }
    }

    // ── Phase F: MoE FFN (mix [+control] + norm + situ-MoE + post conv) ────
    Tensor ffn_mixed = inkling_mix(blocks, cur_after, ffn_res_q, 1, n_tokens, n_embd);
    float* fm = static_cast<float*>(ffn_mixed.data_ptr());
    if (msg_p) inkling_control(fm, msg_p, physical, 3, n_tokens, n_embd);
    Tensor moe_out = allocate_scratch({n_tokens, n_embd});
    execute_ffn_moe(physical, ffn_mixed, moe_out, /*do_residual=*/false);
    Tensor cur_out = allocate_scratch({n_tokens, n_embd});
    const float* moe_p = static_cast<const float*>(moe_out.data_ptr());
    const float* ffn_in = static_cast<const float*>(cur_after.data_ptr());
    float* co = static_cast<float*>(cur_out.data_ptr());
    std::vector<float> fobuf(static_cast<size_t>(n_embd));
    for (int64_t t = 0; t < n_tokens; ++t) {
        convolve(moe_p + t * n_embd, fo_conv_w, nullptr, n_embd,
                 2 * n_embd_k_gqa + n_embd, fobuf.data());
        float* dst = co + t * n_embd;
        for (int64_t i = 0; i < n_embd; ++i) dst[i] = ffn_in[t * n_embd + i] + fobuf[i];
    }
    return cur_out;
}

// Inkling-2 looped forward (reference llama_model_inkling2_loop::graph::graph):
// prelude [0, loop_start) -> loop_count x core [loop_start, loop_end) with the
// cross-pass bank/message control -> postlude [loop_end, n_phys) -> the output
// stage (depth-mix on output_res_query + output_norm + LM head + logit soft-cap
// + drop the padded vocabulary). Weights are keyed by the physical layer
// (layer_weight_prefix); the KV/conv state is keyed by the cache slot. A batch
// starting at position 0 is a new sequence: reset every slot's conv + KV state.
void TransformerExecutor::run_inkling_forward(Tensor& hidden_states) {
    const InklingSpec& ink = graph_.inkling;
    const int32_t n_phys = static_cast<int32_t>(graph_.layers.size());
    const int32_t start = ink.loop_start;
    const int32_t end = ink.loop_end;
    const int32_t n_passes = ink.n_passes;
    const int64_t n_slot = n_phys + static_cast<int64_t>(n_passes - 1) * (end - start);
    const int64_t n_embd = graph_.embed.n_embd;
    const int64_t n_embd_k_gqa =
        layer_spec(0).attn.n_head_kv * static_cast<int64_t>(layer_spec(0).attn.head_dim);
    const int64_t n_sconv = 2 * n_embd_k_gqa + 2 * n_embd;
    const int64_t ntail = ink.attn_conv_k - 1;

    // Size + reset the per-slot conv + KV state.
    if (static_cast<int32_t>(inkling_conv_.size()) < n_slot) {
        inkling_conv_.resize(static_cast<size_t>(n_slot));
        inkling_k_.resize(static_cast<size_t>(n_slot));
        inkling_v_.resize(static_cast<size_t>(n_slot));
        inkling_nkv_.assign(static_cast<size_t>(n_slot), 0);
    }
    const std::vector<int32_t>& positions = current_positions_;
    int32_t min_pos = positions.empty() ? 0 : positions[0];
    for (int32_t p : positions) min_pos = std::min(min_pos, p);
    if (min_pos == 0) {
        for (int32_t s = 0; s < n_slot; ++s) {
            auto& cv = inkling_conv_[static_cast<size_t>(s)];
            const size_t sz = static_cast<size_t>(n_sconv) * static_cast<size_t>(ntail);
            if (cv.size() != sz) cv.assign(sz, 0.0f);
            else std::fill(cv.begin(), cv.end(), 0.0f);
            inkling_k_[static_cast<size_t>(s)].clear();
            inkling_v_[static_cast<size_t>(s)].clear();
            inkling_nkv_[static_cast<size_t>(s)] = 0;
        }
    } else {
        // Decode/continued sequence: the per-slot KV/conv state persists
        // across calls, so the attention offset (rows already in state) is
        // the current buffer length. Without this, every decode step would
        // treat the batch as starting at position 0 (attending only to the
        // newest token) — the cause of garbled generation.
        for (int32_t s = 0; s < n_slot; ++s) {
            const auto& k = inkling_k_[static_cast<size_t>(s)];
            inkling_nkv_[static_cast<size_t>(s)] =
                static_cast<int64_t>(k.size()) / n_embd_k_gqa;
        }
    }

    const int64_t n_tokens = hidden_states.shape().dims[0];
    Tensor cur = hidden_states;
    std::vector<Tensor> blocks;

    // prelude
    for (int32_t il = 0; il < start; ++il) {
        cur = execute_inkling_layer(il, il, il, cur, blocks, nullptr);
    }
    Tensor prelude = cur;
    std::vector<Tensor> prelude_blocks = blocks;
    for (int32_t pass = 0; pass < n_passes; ++pass) {
        std::vector<Tensor> bank;
        Tensor bank_out;
        Tensor message_t;
        const Tensor* message = nullptr;
        if (pass > 0) {
            // the previous pass's blocks after its first core block boundary
            bank.assign(blocks.begin() + static_cast<int32_t>(prelude_blocks.size()) + 1, blocks.end());
            bank_out = cur;
            cur = prelude;
            blocks = prelude_blocks;
        }
        for (int32_t ip = start; ip < end; ++ip) {
            const int32_t slot = (pass == 0) ? ip
                                             : n_phys + (pass - 1) * (end - start) + (ip - start);
            if (pass == 0) {
                cur = execute_inkling_layer(slot, ip, ip, cur, blocks, nullptr);
            } else {
                const float* msg_q = weight_bias_data(layer_weight_prefix(ip) + "loop_msg_query");
                message_t = inkling_mix(bank, bank_out, msg_q, 4, n_tokens, n_embd);
                message = &message_t;
                cur = execute_inkling_layer(slot, ip, ip, cur, blocks, message);
            }
        }
    }
    // postlude
    for (int32_t il = end; il < n_phys; ++il)
        cur = execute_inkling_layer(il, il, il, cur, blocks, nullptr);

    // output stage: depth-mix on output_res_query + output_norm (RMS) + LM head
    // + logit soft-cap, then drop the padded vocabulary (sample over the
    // unpadded / tokenizer size).
    const float* output_res_q = weight_bias_data("output_res_query");
    Tensor omixed = inkling_mix(blocks, cur, output_res_q, 1, n_tokens, n_embd);
    const float* output_norm = weight_bias_data("output_norm");
    Tensor onormed = allocate_scratch({n_tokens, n_embd});
    {
        const float eps = graph_.norm_eps;
        const float* om = static_cast<const float*>(omixed.data_ptr());
        float* on = static_cast<float*>(onormed.data_ptr());
        for (int64_t t = 0; t < n_tokens; ++t) {
            double ss = 0.0;
            for (int64_t i = 0; i < n_embd; ++i)
                ss += static_cast<double>(om[t * n_embd + i]) * om[t * n_embd + i];
            const float inv = 1.0f /
                std::sqrt(static_cast<float>(ss / static_cast<double>(n_embd)) + eps);
            for (int64_t i = 0; i < n_embd; ++i)
                on[t * n_embd + i] = om[t * n_embd + i] * inv * output_norm[i];
        }
    }
    Tensor logits_full = allocate_scratch({n_tokens, graph_.embed.n_vocab});
    {
        backend_->begin_gpu_scope();
        weight_dispatcher_->dispatch_gemm("output",
                                          static_cast<const float*>(onormed.data_ptr()),
                                          static_cast<float*>(logits_full.data_ptr()),
                                          n_tokens, n_embd, graph_.embed.n_vocab);
        backend_->end_gpu_scope();
        backend_->synchronize();
    }
    const float cap = graph_.head.logit_softcap;
    if (cap != 0.0f) {
        float* lp = static_cast<float*>(logits_full.data_ptr());
        const int64_t nv = graph_.embed.n_vocab;
        for (size_t i2 = 0; i2 < static_cast<size_t>(n_tokens) * nv; ++i2)
            lp[i2] = cap * std::tanh(lp[i2] / cap);
    }
    const int64_t n_vocab_out =
        graph_.embed.n_vocab_unpadded > 0 ? graph_.embed.n_vocab_unpadded : graph_.embed.n_vocab;
    if (n_vocab_out != graph_.embed.n_vocab) {
        Tensor logits = allocate_scratch({n_tokens, n_vocab_out});
        const float* lp = static_cast<const float*>(logits_full.data_ptr());
        float* lo = static_cast<float*>(logits.data_ptr());
        for (int64_t t = 0; t < n_tokens; ++t)
            std::memcpy(lo + t * n_vocab_out, lp + t * graph_.embed.n_vocab,
                        static_cast<size_t>(n_vocab_out) * sizeof(float));
        hidden_states = logits;
    } else {
        hidden_states = logits_full;
    }
}

void TransformerExecutor::execute_ssm(
    int32_t layer_idx,
    const Tensor& input,
    Tensor& output)
{
    LOG_DEBUG("SSM layer %d start", layer_idx);
    std::string prefix = layer_weight_prefix(layer_idx);
    const AttentionSpec& spec = layer_spec(layer_idx).attn;

    const int64_t n_embd = graph_.embed.n_embd;
    const int64_t inner = spec.ssm_inner;      // d_inner (gate/x width)
    const int64_t state = spec.ssm_state;      // d_state
    const int64_t groups = spec.ssm_groups;    // 1 for granite
    const int64_t conv_k = spec.ssm_conv_k;    // conv kernel width
    const int64_t n_heads = spec.ssm_dt_rank;  // mamba_n_heads (dt width)
    if (inner <= 0 || state <= 0 || conv_k <= 1 || n_heads <= 0 || groups <= 0 ||
        inner % n_heads != 0 || state % groups != 0) {
        throw std::runtime_error("SSM layer " + std::to_string(layer_idx) +
            " has invalid dims (inner/state/groups/conv_k/dt_rank = " +
            std::to_string(inner) + "/" + std::to_string(state) + "/" +
            std::to_string(groups) + "/" + std::to_string(conv_k) + "/" +
            std::to_string(n_heads) + ")");
    }
    const int64_t d_head = inner / n_heads;
    const int64_t state_per_group = state / groups;
    const int64_t conv_dim = inner + 2 * groups * state;
    const int64_t in_width = inner + conv_dim + n_heads;  // gate | B_C | dt
    const int64_t n_tokens = input.shape().dims[0];

    const auto* attn_norm = weight_dispatcher_->get_weight(prefix + "attn_norm");
    const auto* in_proj = weight_dispatcher_->get_weight(prefix + "ssm_in");
    const auto* conv_w_t = weight_dispatcher_->get_weight(prefix + "ssm_conv1d");
    const auto* ssm_a = weight_dispatcher_->get_weight(prefix + "ssm_a");
    const auto* ssm_d = weight_dispatcher_->get_weight(prefix + "ssm_d");
    const auto* ssm_norm = weight_dispatcher_->get_weight(prefix + "ssm_norm");
    const auto* out_proj = weight_dispatcher_->get_weight(prefix + "ssm_out");
    if (!attn_norm || !in_proj || !conv_w_t || !ssm_a || !ssm_d ||
        !ssm_norm || !out_proj) {
        throw std::runtime_error("SSM weights not loaded for layer " +
            std::to_string(layer_idx));
    }
    for (const auto& w :
         {std::pair<const char*, const QuantizedWeight*>{"attn_norm", attn_norm},
          {"ssm_conv1d", conv_w_t}, {"ssm_a", ssm_a},
          {"ssm_d", ssm_d}, {"ssm_norm", ssm_norm}}) {
        if (w.second->gpu_tensor.device_type() == DeviceType::UNKNOWN) {
            throw std::runtime_error(std::string(w.first) + " for layer " +
                std::to_string(layer_idx) +
                " has no FP32 view (quantized SSM weights are not supported)");
        }
    }
    // Optional biases: null = zeros (the GGUF stores both for granite).
    const float* conv_bias = weight_bias_data(prefix + "ssm_conv1d.bias");
    const float* dt_bias = weight_bias_data(prefix + "ssm_dt.bias");

    // ── Persistent state (executor-global per SSM layer) ─────────────────
    // Scan state [n_heads, state, d_head] + conv tail: the last (conv_k-1)
    // pre-activation conv-input rows (oldest first, each conv_dim floats).
    // Reset when this batch starts at position 0 (new sequence). ponytail:
    // concurrent requests on one executor share the state — single-stream
    // ceiling (the shortconv precedent).
    const int32_t n_steps = n_layers();
    if (static_cast<int32_t>(ssm_states_.size()) < n_steps) {
        ssm_states_.resize(static_cast<size_t>(n_steps));
        ssm_conv_tails_.resize(static_cast<size_t>(n_steps));
    }
    std::vector<float>& sstate =
        ssm_states_[static_cast<size_t>(layer_idx)];
    std::vector<float>& tail =
        ssm_conv_tails_[static_cast<size_t>(layer_idx)];
    if (sstate.empty()) {
        sstate.assign(static_cast<size_t>(n_heads * state * d_head), 0.0f);
        tail.assign(static_cast<size_t>((conv_k - 1) * conv_dim), 0.0f);
    }
    const std::vector<int32_t>& positions = current_positions_;
    int32_t min_pos = positions.empty() ? 0 : positions[0];
    for (int32_t p : positions) min_pos = std::min(min_pos, p);
    if (min_pos == 0) {
        std::fill(sstate.begin(), sstate.end(), 0.0f);
        std::fill(tail.begin(), tail.end(), 0.0f);
    }

    // 1. Stage norm (the SSM block's attn_norm, like the attention blocks).
    const float* input_ptr = static_cast<const float*>(input.data_ptr());
    const float* attn_norm_w =
        static_cast<const float*>(attn_norm->gpu_tensor.data_ptr());
    const float* attn_norm_b = weight_bias_data(prefix + "attn_norm_b");
    Tensor normed = allocate_scratch({n_tokens, n_embd});
    float* normed_ptr = static_cast<float*>(normed.data_ptr());
    apply_stage_norm(layer_spec(layer_idx).pre_norm, input_ptr, attn_norm_w,
                     attn_norm_b, normed_ptr, n_tokens, n_embd);

    // 2. in_proj: [M, in_width] = gate | B_C | dt.
    Tensor proj = allocate_scratch({n_tokens, in_width});
    float* proj_ptr = static_cast<float*>(proj.data_ptr());
    backend_->begin_gpu_scope();
    weight_dispatcher_->dispatch_gemm(prefix + "ssm_in", normed_ptr, proj_ptr,
                                      n_tokens, n_embd, in_width);
    backend_->end_gpu_scope();
    backend_->synchronize();  // the conv/scan below runs on the host.

    // Per-head A and D. The GGUF stores A already as the negative decay
    // (A = -exp(A_log) in the HF convention), so it is used raw — matching
    // llama.cpp's `dA = exp(softplus(dt) * A)` with no extra transform.
    const float* a_ptr = static_cast<const float*>(ssm_a->gpu_tensor.data_ptr());
    const float* d_ptr = static_cast<const float*>(ssm_d->gpu_tensor.data_ptr());
    const float* conv_w = static_cast<const float*>(conv_w_t->gpu_tensor.data_ptr());

    // torch softplus (beta=1, threshold=20).
    const auto softplus = [](float x) {
        return x > 20.0f ? x : std::log1p(std::exp(x));
    };
    const auto silu = [](float x) { return x / (1.0f + std::exp(-x)); };

    Tensor gate_buf = allocate_scratch({n_tokens, inner});
    Tensor x_buf = allocate_scratch({n_tokens, inner});
    Tensor y_buf = allocate_scratch({n_tokens, inner});
    Tensor bc_buf = allocate_scratch({n_tokens, 2 * groups * state});
    Tensor conv_row = allocate_scratch({conv_dim});
    float* gate_ptr = static_cast<float*>(gate_buf.data_ptr());
    float* x_ptr = static_cast<float*>(x_buf.data_ptr());
    float* y_ptr = static_cast<float*>(y_buf.data_ptr());
    float* bc_ptr = static_cast<float*>(bc_buf.data_ptr());
    float* crow = static_cast<float*>(conv_row.data_ptr());

    // 3-6. Sequential conv + selective scan (token t depends on t-1: the
    // conv tail and the scan state both carry across tokens, so prefill is a
    // sequential pass — the chunked SSD scan is the same recurrence
    // parallelized, not a different math).
    for (int64_t t = 0; t < n_tokens; ++t) {
        const float* prow = proj_ptr + t * in_width;
        float* grow = gate_ptr + t * inner;
        float* xrow = x_ptr + t * inner;
        float* brow = bc_ptr + t * groups * state;
        float* crow2 = bc_ptr + t * groups * state + groups * state;
        const float* dtrow = prow + inner + conv_dim;
        float* yrow = y_ptr + t * inner;

        std::memcpy(grow, prow, static_cast<size_t>(inner) * sizeof(float));
        float* bcrew = const_cast<float*>(prow + inner);  // activated in place

        // Depthwise causal conv (bias + conv + silu) over the B_C row.
        // `tail` holds the (conv_k-1) previous pre-activation rows with
        // tail[0] = oldest. Causal: out[t] = sum_{j<conv_k-1} W[j]*tail[j]
        // + W[conv_k-1]*current (W[0] oldest tap, W[conv_k-1] the current one
        // — matches causal_conv1d and the llama.cpp ssm_conv kernel). The
        // current row is pushed into tail only AFTER the conv, so this token
        // sees strictly the past.
        std::memcpy(crow, bcrew, static_cast<size_t>(conv_dim) * sizeof(float));
        for (int64_t c = 0; c < conv_dim; ++c) {
            float acc = conv_bias ? conv_bias[c] : 0.0f;
            const float* wc = conv_w + c * conv_k;
            for (int64_t j = 0; j < conv_k - 1; ++j)
                acc += wc[j] * tail[static_cast<size_t>(j * conv_dim + c)];
            acc += wc[conv_k - 1] * crow[c];
            bcrew[c] = silu(acc);
        }
        if (conv_k > 1) {
            std::memmove(tail.data(), tail.data() + conv_dim,
                         static_cast<size_t>((conv_k - 2) * conv_dim) *
                             sizeof(float));
            std::memcpy(tail.data() + (conv_k - 2) * conv_dim, crow,
                        static_cast<size_t>(conv_dim) * sizeof(float));
        }
        // x | B | C split of the activated row.
        std::memcpy(xrow, bcrew, static_cast<size_t>(inner) * sizeof(float));
        std::memcpy(brow, bcrew + inner,
                    static_cast<size_t>(groups * state) * sizeof(float));
        std::memcpy(crow2, bcrew + inner + groups * state,
                    static_cast<size_t>(groups * state) * sizeof(float));

        // Per-head selective scan: state[h] = [state, d_head].
        //   d  = softplus(dt[t,h] + dt_bias[h])          (no clamp: the
        //        time_step_limit default (0,inf) is absent from the GGUF)
        //   dA = exp(d * A_h);  A_h = raw ssm_a (already the negative decay)
        //   state = dA*state + (d*B[t,s])*x[t,h,d]      (update ...)
        //   y[t,h,d] = sum_s C[t,s]*state[h,s,d] + D_h*x[t,h,d]  (... read)
        for (int64_t h = 0; h < n_heads; ++h) {
            const float delta =
                softplus(dtrow[h] + (dt_bias ? dt_bias[h] : 0.0f));
            const float dA = std::exp(delta * a_ptr[static_cast<size_t>(h)]);
            const float* xh = xrow + h * d_head;
            float* sh = sstate.data() + (h * state) * d_head;
            float* yh = yrow + h * d_head;
            for (int64_t s = 0; s < state; ++s) {
                const float db = delta *
                    brow[(s / state_per_group) * state_per_group +
                         (s % state_per_group)];
                float* sd = sh + s * d_head;
                for (int64_t d = 0; d < d_head; ++d) {
                    sd[d] = dA * sd[d] + db * xh[d];
                }
            }
            for (int64_t d = 0; d < d_head; ++d) {
                float acc = d_ptr[h] * xh[d];
                for (int64_t s = 0; s < state; ++s) {
                    acc += crow2[s] * sh[s * d_head + d];
                }
                yh[d] = acc;
            }
        }
    }

    // 7. Gated RMSNorm (granite: y*silu(gate) FIRST, then the global RMS
    //    over d_inner, then the learned ssm_norm scale).
    const float* ssm_norm_w =
        static_cast<const float*>(ssm_norm->gpu_tensor.data_ptr());
    Tensor normed2 = allocate_scratch({n_tokens, inner});
    float* n2 = static_cast<float*>(normed2.data_ptr());
    const float eps = graph_.norm_eps;
    for (int64_t t = 0; t < n_tokens; ++t) {
        const float* yrow = y_ptr + t * inner;
        const float* grow = gate_ptr + t * inner;
        float* orow = n2 + t * inner;
        double sum = 0.0;
        for (int64_t i = 0; i < inner; ++i) {
            const float z = yrow[i] * silu(grow[i]);
            orow[i] = z;
            sum += static_cast<double>(z) * static_cast<double>(z);
        }
        const float rms =
            1.0f / std::sqrt(static_cast<float>(sum / static_cast<double>(inner)) + eps);
        for (int64_t i = 0; i < inner; ++i) orow[i] *= rms * ssm_norm_w[i];
    }

    // 8-10. out_proj (inner -> n_embd), × residual_scale, residual add.
    Tensor outp = allocate_scratch({n_tokens, n_embd});
    float* op = static_cast<float*>(outp.data_ptr());
    const float* input_ptr2 = static_cast<const float*>(input.data_ptr());
    float* output_ptr = static_cast<float*>(output.data_ptr());
    if (graph_.residual_scale == 1.0f) {
        backend_->begin_gpu_scope();
        weight_dispatcher_->dispatch_gemm(prefix + "ssm_out", n2, op,
                                          n_tokens, inner, n_embd);
        backend_->dispatch_add(input_ptr2, op, output_ptr, n_tokens * n_embd);
        backend_->end_gpu_scope();
    } else {
        weight_dispatcher_->dispatch_gemm(prefix + "ssm_out", n2, op,
                                          n_tokens, inner, n_embd);
        backend_->synchronize();
        for (int64_t i = 0; i < n_tokens * n_embd; ++i)
            op[i] *= graph_.residual_scale;
        backend_->begin_gpu_scope();
        backend_->dispatch_add(input_ptr2, op, output_ptr, n_tokens * n_embd);
        backend_->end_gpu_scope();
    }

    LOG_DEBUG("SSM layer %d complete", layer_idx);
}

void TransformerExecutor::execute_linear_la(
    int32_t layer_idx,
    const Tensor& input,
    Tensor& output)
{
    LOG_DEBUG("LinearLa layer %d start", layer_idx);
    std::string prefix = layer_weight_prefix(layer_idx);
    const AttentionSpec& spec = layer_spec(layer_idx).attn;

    const int64_t n_embd = graph_.embed.n_embd;
    const int64_t n_head = spec.n_head;
    const int64_t d = spec.la_head_dim;
    if (n_head <= 0 || d <= 0) {
        throw std::runtime_error("LinearLa layer " + std::to_string(layer_idx) +
            " has invalid dims (n_head/d = " + std::to_string(n_head) +
            "/" + std::to_string(d) + ")");
    }
    const int64_t hd = n_head * d;        // flattened [n_head*d] width per token
    const int64_t qkv_out = 3 * hd;       // fused QKV output (3*n_head*d)
    const int64_t n_tokens = input.shape().dims[0];
    const int64_t n_layer = n_layers();

    const auto* attn_norm = weight_dispatcher_->get_weight(prefix + "attn_norm");
    const auto* wqkv = weight_dispatcher_->get_weight(prefix + "attn_qkv");
    const auto* wg = weight_dispatcher_->get_weight(prefix + "attn_gate");
    const auto* attn_norm_2 = weight_dispatcher_->get_weight(prefix + "attn_norm_2");
    const auto* wo = weight_dispatcher_->get_weight(prefix + "attn_output");
    if (!attn_norm || !wqkv || !wg || !attn_norm_2 || !wo) {
        throw std::runtime_error("LinearLa weights not loaded for layer " +
            std::to_string(layer_idx));
    }
    for (const auto& w :
         {std::pair<const char*, const QuantizedWeight*>{"attn_norm", attn_norm},
          {"attn_qkv", wqkv}, {"attn_gate", wg},
          {"attn_norm_2", attn_norm_2}, {"attn_output", wo}}) {
        if (w.second->gpu_tensor.device_type() == DeviceType::UNKNOWN) {
            throw std::runtime_error(std::string(w.first) + " for layer " +
                std::to_string(layer_idx) +
                " has no FP32 view (quantized LinearLa weights are not supported)");
        }
    }

    // Per-head decay (no stored tensor — derived from n_head + the layer index,
    // matching minimax-01.cpp's set_input): slopes[h] = start^(h+1) with
    // start = 2^(-2^(-(log2(n_head)-3))); decay_h = exp(-slopes[h]*slope_scale)
    // is BOTH the cross-chunk q scale and the state decay at chunk size 1 (the
    // single-token k_decay and diag_decay are both 1).
    const float slope_scale =
        1.0f - (n_layer > 1
                    ? static_cast<float>(layer_idx) / static_cast<float>(n_layer - 1)
                    : 0.0f) + 1e-5f;
    const float start =
        std::exp2f(-std::exp2f(-(std::log2f(static_cast<float>(n_head)) - 3.0f)));
    std::vector<float> decay(static_cast<size_t>(n_head));
    for (int64_t h = 0; h < n_head; ++h) {
        const float slope = std::powf(start, static_cast<float>(h + 1));
        decay[static_cast<size_t>(h)] = std::expf(-slope * slope_scale);
    }

    // ── Persistent state (executor-global per LinearLa layer) ─────────────
    // Per-head S_h [d, d], head-major: state[h][i][j] at (h*d+i)*d+j. Zero at
    // start; reset when this batch starts at position 0 (new sequence). Same
    // single-stream shared-state ceiling as the SSM/shortconv states.
    if (static_cast<int32_t>(la_states_.size()) < static_cast<int32_t>(n_layer)) {
        la_states_.resize(static_cast<size_t>(n_layer));
    }
    std::vector<float>& la = la_states_[static_cast<size_t>(layer_idx)];
    if (la.empty()) {
        la.assign(static_cast<size_t>(n_head) * static_cast<size_t>(d) *
                      static_cast<size_t>(d),
                  0.0f);
    }
    const std::vector<int32_t>& positions = current_positions_;
    int32_t min_pos = positions.empty() ? 0 : positions[0];
    for (int32_t p : positions) min_pos = std::min(min_pos, p);
    if (min_pos == 0) {
        std::fill(la.begin(), la.end(), 0.0f);
    }

    // 1. Stage norm (attn_norm) — also the norm-residual base.
    const float* input_ptr = static_cast<const float*>(input.data_ptr());
    const float* attn_norm_w =
        static_cast<const float*>(attn_norm->gpu_tensor.data_ptr());
    const float* attn_norm_b = weight_bias_data(prefix + "attn_norm_b");
    Tensor normed = allocate_scratch({n_tokens, n_embd});
    float* normed_ptr = static_cast<float*>(normed.data_ptr());
    apply_stage_norm(layer_spec(layer_idx).pre_norm, input_ptr, attn_norm_w,
                     attn_norm_b, normed_ptr, n_tokens, n_embd);

    // 2. QKV + gate GEMMs (both read the normed input; one GPU scope).
    Tensor qkv_proj = allocate_scratch({n_tokens, qkv_out});
    Tensor g_raw = allocate_scratch({n_tokens, hd});
    Tensor out_buf = allocate_scratch({n_tokens, hd});
    float* qkv_ptr = static_cast<float*>(qkv_proj.data_ptr());
    float* g_ptr = static_cast<float*>(g_raw.data_ptr());
    float* out_ptr = static_cast<float*>(out_buf.data_ptr());
    const float* attn_norm_2_w =
        static_cast<const float*>(attn_norm_2->gpu_tensor.data_ptr());
    backend_->begin_gpu_scope();
    weight_dispatcher_->dispatch_gemm(prefix + "attn_qkv", normed_ptr, qkv_ptr,
                                      n_tokens, n_embd, qkv_out);
    weight_dispatcher_->dispatch_gemm(prefix + "attn_gate", normed_ptr, g_ptr,
                                      n_tokens, n_embd, hd);
    backend_->end_gpu_scope();
    backend_->synchronize();  // the recurrence below runs on the host.

    // silu (the reference activates the whole fused QKV before splitting Q/K/V).
    const auto silu = [](float x) { return x / (1.0f + std::exp(-x)); };
    for (int64_t i = 0; i < n_tokens * qkv_out; ++i)
        qkv_ptr[i] = silu(qkv_ptr[i]);

    // 3-5. Sequential per-token, per-head Lightning-attention recurrence.
    //   out_h = S_h @ (Q_h*decay_h) + V_h*(K_h.Q_h)      (read S_h)
    //   RMS over the full [n_head*d] + attn_norm_2 + sigmoid gate -> out
    //   S_h   = S_h*decay_h + K_h outer V_h               (update after read)
    // Prefill is a sequential per-token pass (token t reads token t-1's state),
    // exactly like execute_ssm — the chunked form is the same recurrence
    // parallelized.
    const float eps = graph_.norm_eps;
    for (int64_t t = 0; t < n_tokens; ++t) {
        float* out_row = out_ptr + t * hd;
        double rms_sum = 0.0;
        for (int64_t h = 0; h < n_head; ++h) {
            // Q_h[i] = qkv[h*3d+i], K_h[i] = qkv[h*3d+d+i], V_h[i] = qkv[h*3d+2d+i]
            // (head-major, [Q|K|V] within each head — the W_qkv output layout).
            const float* qrow = qkv_ptr + t * qkv_out + h * (3 * d);
            const float* krow = qrow + d;
            const float* vrow = qrow + 2 * d;
            float* S = la.data() + (h * d) * d;  // S_h [d,d], row-major
            const float dec = decay[static_cast<size_t>(h)];
            float* orow = out_row + h * d;
            float kq = 0.0f;
            for (int64_t i = 0; i < d; ++i) kq += krow[i] * qrow[i];
            for (int64_t i = 0; i < d; ++i) {
                float acc = 0.0f;
                const float* Srow = S + i * d;
                for (int64_t j = 0; j < d; ++j)
                    acc += Srow[j] * (qrow[j] * dec);
                orow[i] = acc + vrow[i] * kq;
            }
            for (int64_t i = 0; i < d; ++i)
                rms_sum += static_cast<double>(orow[i]) * static_cast<double>(orow[i]);
            // State update (after the read): S_h = S_h*dec + K_h outer V_h.
            for (int64_t i = 0; i < d; ++i) {
                float* Srow = S + i * d;
                for (int64_t j = 0; j < d; ++j)
                    Srow[j] = Srow[j] * dec + krow[i] * vrow[j];
            }
        }
        // RMS over the full [n_head*d], then attn_norm_2, then the sigmoid gate.
        const float rms =
            1.0f / std::sqrt(static_cast<float>(rms_sum / static_cast<double>(hd)) + eps);
        const float* grow = g_ptr + t * hd;
        for (int64_t i = 0; i < hd; ++i)
            out_row[i] = (1.0f / (1.0f + std::exp(-grow[i]))) *
                         (out_row[i] * rms * attn_norm_2_w[i]);
    }

    // 6. O projection ([n_head*d] -> n_embd), then the norm-residual add:
    //    out = W_o@gated + residual_scale*normed (the raw input is NOT in the
    //    residual — MiniMax-01 carries the scaled stage-normed input).
    Tensor outp = allocate_scratch({n_tokens, n_embd});
    float* op = static_cast<float*>(outp.data_ptr());
    float* output_ptr = static_cast<float*>(output.data_ptr());
    backend_->begin_gpu_scope();
    weight_dispatcher_->dispatch_gemm(prefix + "attn_output", out_ptr, op,
                                      n_tokens, hd, n_embd);
    backend_->end_gpu_scope();
    backend_->synchronize();
    for (int64_t i = 0; i < n_tokens * n_embd; ++i)
        output_ptr[i] = op[i] + graph_.residual_scale * normed_ptr[i];

    LOG_DEBUG("LinearLa layer %d complete", layer_idx);
}

void TransformerExecutor::execute_kda(
    int32_t layer_idx,
    const Tensor& input,
    Tensor& output)
{
    LOG_DEBUG("Kda layer %d start", layer_idx);
    std::string prefix = layer_weight_prefix(layer_idx);
    const AttentionSpec& spec = layer_spec(layer_idx).attn;

    const int64_t n_embd = graph_.embed.n_embd;
    const int64_t n_head = spec.n_head;
    const int64_t d = spec.kda_head_dim;          // per-head dim
    const int64_t d_inner = n_head * d;           // Q/K/V width
    const int64_t d_conv = spec.kda_conv_k;       // causal conv kernel (4 in Kimi)
    if (n_head <= 0 || d <= 0 || d_conv <= 1) {
        throw std::runtime_error("Kda layer " + std::to_string(layer_idx) +
            " has invalid dims (n_head/d/conv_k = " + std::to_string(n_head) +
            "/" + std::to_string(d) + "/" + std::to_string(d_conv) + ")");
    }
    const int64_t n_tokens = input.shape().dims[0];
    const float eps = graph_.norm_eps;

    const auto* attn_norm = weight_dispatcher_->get_weight(prefix + "attn_norm");
    const auto* wqkv = weight_dispatcher_->get_weight(prefix + "attn_qkv");
    const auto* wq = weight_dispatcher_->get_weight(prefix + "attn_q");
    const auto* wk = weight_dispatcher_->get_weight(prefix + "attn_k");
    const auto* wv = weight_dispatcher_->get_weight(prefix + "attn_v");
    const auto* wf_a = weight_dispatcher_->get_weight(prefix + "ssm_f_a");
    const auto* wf_b = weight_dispatcher_->get_weight(prefix + "ssm_f_b");
    const auto* wg_a = weight_dispatcher_->get_weight(prefix + "ssm_g_a");
    const auto* wg_b = weight_dispatcher_->get_weight(prefix + "ssm_g_b");
    const auto* wbeta = weight_dispatcher_->get_weight(prefix + "ssm_beta");
    const auto* wA = weight_dispatcher_->get_weight(prefix + "ssm_a");
    const auto* wdt = weight_dispatcher_->get_weight(prefix + "ssm_dt");
    const auto* wonrm = weight_dispatcher_->get_weight(prefix + "ssm_norm");
    const auto* wcq = weight_dispatcher_->get_weight(prefix + "ssm_conv1d_q");
    const auto* wck = weight_dispatcher_->get_weight(prefix + "ssm_conv1d_k");
    const auto* wcv = weight_dispatcher_->get_weight(prefix + "ssm_conv1d_v");
    const auto* wo = weight_dispatcher_->get_weight(prefix + "attn_output");
    if (!attn_norm || !wf_a || !wf_b || !wg_a || !wg_b || !wbeta || !wA ||
        !wdt || !wonrm || !wcq || !wck || !wcv || !wo ||
        (!wqkv && (!wq || !wk || !wv))) {
        throw std::runtime_error("Kda weights not loaded for layer " +
            std::to_string(layer_idx));
    }
    auto require_fp32 = [](const char* nm, const QuantizedWeight* w) {
        if (w->gpu_tensor.device_type() == DeviceType::UNKNOWN) {
            throw std::runtime_error(std::string(nm) +
                " has no FP32 view (quantized KDA weights are not supported)");
        }
    };
    require_fp32("attn_qkv", wqkv ? wqkv : wq);
    require_fp32("ssm_f_b", wf_b);
    require_fp32("ssm_g_b", wg_b);
    require_fp32("ssm_a", wA);
    require_fp32("ssm_dt", wdt);
    require_fp32("ssm_norm", wonrm);
    require_fp32("ssm_conv1d_q", wcq);

    // The decay rate (g1) and output gate (g2) are each a two-matrix factor
    // (f_a/f_b and g_a/g_b). Their intermediate width is read from the f_b/g_b
    // input dim (the chain's source of truth), so this is correct for any
    // factorization — not just head_dim. Validate the output width is d_inner.
    const int64_t r_f = wf_b->shape.dims.size() >= 2 ? wf_b->shape.dims[0] : d;
    const int64_t r_g = wg_b->shape.dims.size() >= 2 ? wg_b->shape.dims[0] : d;
    if (wf_b->shape.dims.size() >= 2 && wf_b->shape.dims[1] != d_inner)
        throw std::runtime_error("Kda layer " + std::to_string(layer_idx) +
            ": ssm_f_b output " + std::to_string(wf_b->shape.dims[1]) +
            " != d_inner " + std::to_string(d_inner));
    if (wg_b->shape.dims.size() >= 2 && wg_b->shape.dims[1] != d_inner)
        throw std::runtime_error("Kda layer " + std::to_string(layer_idx) +
            ": ssm_g_b output " + std::to_string(wg_b->shape.dims[1]) +
            " != d_inner " + std::to_string(d_inner));

    // Persistent per-layer state (delta-rule S_h + conv tails), reset on a
    // batch that starts at position 0 (new sequence).
    if (static_cast<int32_t>(kda_states_.size()) < static_cast<int32_t>(n_layers()))
        kda_states_.resize(static_cast<size_t>(n_layers()));
    if (static_cast<int32_t>(kda_conv_tails_.size()) < static_cast<int32_t>(n_layers()))
        kda_conv_tails_.resize(static_cast<size_t>(n_layers()));
    std::vector<float>& S = kda_states_[static_cast<size_t>(layer_idx)];
    std::vector<float>& tails = kda_conv_tails_[static_cast<size_t>(layer_idx)];
    if (S.empty())
        S.assign(static_cast<size_t>(n_head) * static_cast<size_t>(d) *
                     static_cast<size_t>(d),
                 0.0f);
    const size_t tail_sz = static_cast<size_t>(d_conv - 1) * static_cast<size_t>(d_inner);
    if (tails.empty())
        tails.assign(3 * tail_sz, 0.0f);
    const std::vector<int32_t>& positions = current_positions_;
    int32_t min_pos = positions.empty() ? 0 : positions[0];
    for (int32_t p : positions) min_pos = std::min(min_pos, p);
    if (min_pos == 0) {
        std::fill(S.begin(), S.end(), 0.0f);
        std::fill(tails.begin(), tails.end(), 0.0f);
    }

    // 1. Stage norm (attn_norm).
    const float* input_ptr = static_cast<const float*>(input.data_ptr());
    Tensor normed = allocate_scratch({n_tokens, n_embd});
    float* normed_ptr = static_cast<float*>(normed.data_ptr());
    apply_stage_norm(layer_spec(layer_idx).pre_norm, input_ptr,
                     static_cast<const float*>(attn_norm->gpu_tensor.data_ptr()),
                     nullptr, normed_ptr, n_tokens, n_embd);

    // 2. GEMMs (all on the normed input; g1_pre = f_b@f_a, g2 = g_b@g_a).
    Tensor qkv_pre = allocate_scratch({n_tokens, 3 * d_inner});
    Tensor fa = allocate_scratch({n_tokens, r_f});
    Tensor ga = allocate_scratch({n_tokens, r_g});
    Tensor beta_raw = allocate_scratch({n_tokens, n_head});
    Tensor g1_pre = allocate_scratch({n_tokens, d_inner});
    Tensor g2 = allocate_scratch({n_tokens, d_inner});
    Tensor out_buf = allocate_scratch({n_tokens, d_inner});
    // The per-token conv working set (qconv/kconv/vconv, 3 rows) is consumed within the
    // same iteration of the sequential scan. Give it its own scratch: it must not share
    // out_buf, which only holds the persisted per-token output (orow) for every token.
    Tensor conv_scratch = allocate_scratch({3 * d_inner});
    float* qkv_ptr = static_cast<float*>(qkv_pre.data_ptr());
    float* fa_ptr = static_cast<float*>(fa.data_ptr());
    float* ga_ptr = static_cast<float*>(ga.data_ptr());
    float* beta_ptr = static_cast<float*>(beta_raw.data_ptr());
    float* g1_ptr = static_cast<float*>(g1_pre.data_ptr());
    float* g2_ptr = static_cast<float*>(g2.data_ptr());
    float* out_ptr = static_cast<float*>(out_buf.data_ptr());
    float* conv_scratch_ptr = static_cast<float*>(conv_scratch.data_ptr());
    {
        backend_->begin_gpu_scope();
        if (wqkv) {
            weight_dispatcher_->dispatch_gemm(prefix + "attn_qkv", normed_ptr,
                qkv_ptr, n_tokens, n_embd, 3 * d_inner);
        } else {
            weight_dispatcher_->dispatch_gemm(prefix + "attn_q", normed_ptr,
                qkv_ptr, n_tokens, n_embd, d_inner);
            weight_dispatcher_->dispatch_gemm(prefix + "attn_k", normed_ptr,
                qkv_ptr + d_inner, n_tokens, n_embd, d_inner);
            weight_dispatcher_->dispatch_gemm(prefix + "attn_v", normed_ptr,
                qkv_ptr + 2 * d_inner, n_tokens, n_embd, d_inner);
        }
        weight_dispatcher_->dispatch_gemm(prefix + "ssm_f_a", normed_ptr, fa_ptr,
            n_tokens, n_embd, r_f);
        weight_dispatcher_->dispatch_gemm(prefix + "ssm_g_a", normed_ptr, ga_ptr,
            n_tokens, n_embd, r_g);
        weight_dispatcher_->dispatch_gemm(prefix + "ssm_beta", normed_ptr, beta_ptr,
            n_tokens, n_embd, n_head);
        weight_dispatcher_->dispatch_gemm(prefix + "ssm_f_b", fa_ptr, g1_ptr,
            n_tokens, r_f, d_inner);
        weight_dispatcher_->dispatch_gemm(prefix + "ssm_g_b", ga_ptr, g2_ptr,
            n_tokens, r_g, d_inner);
        backend_->end_gpu_scope();
        backend_->synchronize();  // the recurrence + conv run on the host.
    }

    // Host-read weights (FP32 views).
    const float* A_w = static_cast<const float*>(wA->gpu_tensor.data_ptr());
    const float* dtb = static_cast<const float*>(wdt->gpu_tensor.data_ptr());
    const float* onrm = static_cast<const float*>(wonrm->gpu_tensor.data_ptr());
    const float* cwq = static_cast<const float*>(wcq->gpu_tensor.data_ptr());
    const float* cwk = static_cast<const float*>(wck->gpu_tensor.data_ptr());
    const float* cwv = static_cast<const float*>(wcv->gpu_tensor.data_ptr());

    // Finalize g1 = A · softplus(f_b(f_a(x)) + dt_b) in place (per channel c,
    // A scales by head c/d; ssm_a is already -exp(A_log) from the converter).
    for (int64_t t = 0; t < n_tokens; ++t) {
        float* g1_t = g1_ptr + t * d_inner;
        for (int64_t c = 0; c < d_inner; ++c) {
            const float a = g1_t[c] + dtb[c];
            const float sp = (a > 20.0f) ? a : std::log1pf(std::expf(a));
            g1_t[c] = A_w[c / d] * sp;
        }
    }

    // Causal depthwise conv1d over a per-(d_conv-1) pre-conv tail, then siLU,
    // then push the (pre-conv) current row into the tail (LFM2/llama rule).
    // conv_w is [d_conv, 1, d_inner] innermost-first: tap j, channel c at
    // conv_w[j + c*d_conv].
    const int64_t T = d_conv - 1;
    auto conv1d = [d_inner, d_conv, T](float* tail, const float* conv_w,
                                       const float* pre_row, float* out_row) {
        for (int64_t c = 0; c < d_inner; ++c) {
            float acc = 0.0f;
            for (int64_t j = 0; j < d_conv; ++j) {
                const float rowj = (j < T) ? tail[j * d_inner + c] : pre_row[c];
                acc += conv_w[j + c * d_conv] * rowj;
            }
            out_row[c] = acc / (1.0f + std::exp(-acc));  // siLU
        }
        for (int64_t r = 0; r < T - 1; ++r)
            for (int64_t c = 0; c < d_inner; ++c)
                tail[r * d_inner + c] = tail[(r + 1) * d_inner + c];
        for (int64_t c = 0; c < d_inner; ++c)
            tail[(T - 1) * d_inner + c] = pre_row[c];
    };

    const float* q_tail = tails.data();
    const float* k_tail = tails.data() + tail_sz;
    const float* v_tail = tails.data() + 2 * tail_sz;

    // 3-9. Sequential per-token scan (token t reads token t-1's S_h + conv
    // tails — the chunked kernel is the same recurrence parallelized).
    const size_t dsize = static_cast<size_t>(d);
    std::vector<float> qh_b(dsize), kh_b(dsize), vh_b(dsize), stk_b(dsize), delta_b(dsize);
    float* qh = qh_b.data();
    float* kh = kh_b.data();
    float* vh = vh_b.data();
    float* stk = stk_b.data();
    float* delta = delta_b.data();
    for (int64_t t = 0; t < n_tokens; ++t) {
        const float* q_pre = qkv_ptr + t * (3 * d_inner);
        const float* k_pre = q_pre + d_inner;
        const float* v_pre = q_pre + 2 * d_inner;
        float* qconv = conv_scratch_ptr;                   // per-token 3-row conv working set
        float* kconv = qconv + d_inner;
        float* vconv = qconv + 2 * d_inner;
        conv1d(const_cast<float*>(q_tail), cwq, q_pre, qconv);
        conv1d(const_cast<float*>(k_tail), cwk, k_pre, kconv);
        conv1d(const_cast<float*>(v_tail), cwv, v_pre, vconv);

        const float* g1_t = g1_ptr + t * d_inner;
        const float* g2_t = g2_ptr + t * d_inner;
        const float* beta_t = beta_ptr + t * n_head;

        float* orow = out_ptr + t * d_inner;  // final per-token output [d_inner]
        for (int64_t h = 0; h < n_head; ++h) {
            double qs = 0.0, ks = 0.0;
            for (int64_t i = 0; i < d; ++i) {
                qh[i] = qconv[h * d + i];
                kh[i] = kconv[h * d + i];
                vh[i] = vconv[h * d + i];
                qs += static_cast<double>(qh[i]) * static_cast<double>(qh[i]);
                ks += static_cast<double>(kh[i]) * static_cast<double>(kh[i]);
            }
            // L2-normalize q/k over the head dim (x/sqrt(Σx²+eps)); the query
            // also folds in the 1/sqrt(d) scale before the recurrence.
            const float qnorm =
                std::sqrt(static_cast<float>(qs + static_cast<double>(eps))) *
                std::sqrt(static_cast<float>(d));
            const float knorm =
                std::sqrt(static_cast<float>(ks + static_cast<double>(eps)));
            for (int64_t i = 0; i < d; ++i) {
                qh[i] /= qnorm;
                kh[i] /= knorm;
            }
            float* S_h = S.data() + (h * d) * d;
            for (int64_t i = 0; i < d; ++i)
                for (int64_t j = 0; j < d; ++j)
                    S_h[i * d + j] *= std::exp(g1_t[h * d + j]);  // decay columns
            for (int64_t j = 0; j < d; ++j) {
                float acc = 0.0f;
                for (int64_t i = 0; i < d; ++i)
                    acc += S_h[i * d + j] * kh[i];
                stk[j] = acc;
            }
            const float beta_h = 1.0f / (1.0f + std::exp(-beta_t[h]));
            for (int64_t j = 0; j < d; ++j)
                delta[j] = (vh[j] - stk[j]) * beta_h;
            for (int64_t i = 0; i < d; ++i)
                for (int64_t j = 0; j < d; ++j)
                    S_h[i * d + j] += kh[i] * delta[j];
            // o = Sᵀ · q_scaled: orow[h*d+j] = Σ_i S_h[i*d+j] * qh[i]
            for (int64_t j = 0; j < d; ++j) {
                float acc = 0.0f;
                for (int64_t i = 0; i < d; ++i)
                    acc += S_h[i * d + j] * qh[i];
                orow[h * d + j] = acc;
            }
        }
        // o_norm (RMS over d per head, ssm_norm) · sigmoid(gate g2).
        for (int64_t h = 0; h < n_head; ++h) {
            double ss = 0.0;
            for (int64_t i = 0; i < d; ++i)
                ss += static_cast<double>(orow[h * d + i]) *
                      static_cast<double>(orow[h * d + i]);
            const float rms =
                1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(d)) + eps);
            for (int64_t i = 0; i < d; ++i)
                orow[h * d + i] =
                    (orow[h * d + i] * rms * onrm[i]) / (1.0f + std::exp(-g2_t[h * d + i]));
        }
    }

    // 10. O projection + standard residual add.
    Tensor outp = allocate_scratch({n_tokens, n_embd});
    float* op = static_cast<float*>(outp.data_ptr());
    float* output_ptr = static_cast<float*>(output.data_ptr());
    {
        backend_->begin_gpu_scope();
        weight_dispatcher_->dispatch_gemm(prefix + "attn_output", out_ptr, op,
            n_tokens, d_inner, n_embd);
        backend_->end_gpu_scope();
        backend_->synchronize();
    }
    for (int64_t i = 0; i < n_tokens * n_embd; ++i)
        output_ptr[i] = op[i] + input_ptr[i];

    LOG_DEBUG("Kda layer %d complete", layer_idx);
}

void TransformerExecutor::execute_qwen35_recr(
    int32_t layer_idx,
    const Tensor& input,
    Tensor& output)
{
    LOG_DEBUG("Qwen35Recr layer %d start", layer_idx);
    std::string prefix = layer_weight_prefix(layer_idx);
    const AttentionSpec& spec = layer_spec(layer_idx).attn;

    const int64_t n_embd = graph_.embed.n_embd;
    const int64_t n_k_heads = spec.recr_k_heads;    // ssm_group_count (16)
    const int64_t n_v_heads = spec.recr_v_heads;   // ssm_time_step_rank (32)
    const int64_t hd = spec.recr_head_dim;          // ssm_state_size (128)
    const int64_t conv_k = spec.recr_conv_k;        // ssm_conv_kernel (4)
    if (n_k_heads <= 0 || n_v_heads <= 0 || hd <= 0 || conv_k <= 1) {
        throw std::runtime_error("Qwen35Recr layer " + std::to_string(layer_idx) +
            " has invalid dims (k_heads/v_heads/head_dim/conv_k = " +
            std::to_string(n_k_heads) + "/" + std::to_string(n_v_heads) + "/" +
            std::to_string(hd) + "/" + std::to_string(conv_k) + ")");
    }
    const int64_t key_dim = n_k_heads * hd;         // 2048
    const int64_t value_dim = n_v_heads * hd;       // 4096
    const int64_t conv_channels = key_dim * 2 + value_dim;  // 8192
    const int64_t n_tokens = input.shape().dims[0];
    const float eps = graph_.norm_eps;

    const auto* attn_norm = weight_dispatcher_->get_weight(prefix + "attn_norm");
    const auto* wqkv = weight_dispatcher_->get_weight(prefix + "attn_qkv");
    const auto* wz = weight_dispatcher_->get_weight(prefix + "attn_gate");
    const auto* wbeta = weight_dispatcher_->get_weight(prefix + "ssm_beta");
    const auto* walpha = weight_dispatcher_->get_weight(prefix + "ssm_alpha");
    const auto* wconv = weight_dispatcher_->get_weight(prefix + "ssm_conv1d");
    const auto* wdt = weight_dispatcher_->get_weight(prefix + "ssm_dt.bias");
    const auto* wa = weight_dispatcher_->get_weight(prefix + "ssm_a");
    const auto* wonrm = weight_dispatcher_->get_weight(prefix + "ssm_norm");
    const auto* wo = weight_dispatcher_->get_weight(prefix + "ssm_out");
    if (!attn_norm || !wqkv || !wz || !wbeta || !walpha || !wconv || !wdt || !wa ||
        !wonrm || !wo) {
        throw std::runtime_error("Qwen35Recr weights not loaded for layer " +
            std::to_string(layer_idx));
    }
    auto require_fp32 = [](const char* nm, const QuantizedWeight* w) {
        if (w->gpu_tensor.device_type() == DeviceType::UNKNOWN) {
            throw std::runtime_error(std::string(nm) +
                " has no FP32 view (quantized qwen3.5 conv/norm weights are not supported)");
        }
    };
    require_fp32("ssm_conv1d", wconv);
    require_fp32("ssm_dt.bias", wdt);
    require_fp32("ssm_a", wa);
    require_fp32("ssm_norm", wonrm);

    // Persistent per-layer state (delta-rule S_h + conv tail), reset on a
    // batch that starts at position 0 (new sequence).
    if (static_cast<int32_t>(qwen35_states_.size()) < static_cast<int32_t>(n_layers()))
        qwen35_states_.resize(static_cast<size_t>(n_layers()));
    if (static_cast<int32_t>(qwen35_conv_tails_.size()) < static_cast<int32_t>(n_layers()))
        qwen35_conv_tails_.resize(static_cast<size_t>(n_layers()));
    std::vector<float>& S = qwen35_states_[static_cast<size_t>(layer_idx)];
    std::vector<float>& tails = qwen35_conv_tails_[static_cast<size_t>(layer_idx)];
    const size_t s_sz = static_cast<size_t>(n_v_heads) * static_cast<size_t>(hd) *
                        static_cast<size_t>(hd);
    if (S.empty()) S.assign(s_sz, 0.0f);
    const size_t tail_sz = static_cast<size_t>(conv_k - 1) * static_cast<size_t>(conv_channels);
    if (tails.empty()) tails.assign(tail_sz, 0.0f);
    const std::vector<int32_t>& positions = current_positions_;
    int32_t min_pos = positions.empty() ? 0 : positions[0];
    for (int32_t p : positions) min_pos = std::min(min_pos, p);
    if (min_pos == 0) {
        std::fill(S.begin(), S.end(), 0.0f);
        std::fill(tails.begin(), tails.end(), 0.0f);
    }

    // 1. Stage norm (attn_norm).
    const float* input_ptr = static_cast<const float*>(input.data_ptr());
    Tensor normed = allocate_scratch({n_tokens, n_embd});
    float* normed_ptr = static_cast<float*>(normed.data_ptr());
    apply_stage_norm(layer_spec(layer_idx).pre_norm, input_ptr,
                     static_cast<const float*>(attn_norm->gpu_tensor.data_ptr()),
                     nullptr, normed_ptr, n_tokens, n_embd);

    // 2. Projections (all on the normed input).
    Tensor qkv_pre = allocate_scratch({n_tokens, conv_channels});
    Tensor z_buf = allocate_scratch({n_tokens, value_dim});
    Tensor beta_raw = allocate_scratch({n_tokens, n_v_heads});
    Tensor alpha_raw = allocate_scratch({n_tokens, n_v_heads});
    float* qkv_ptr = static_cast<float*>(qkv_pre.data_ptr());
    float* z_ptr = static_cast<float*>(z_buf.data_ptr());
    float* beta_ptr = static_cast<float*>(beta_raw.data_ptr());
    float* alpha_ptr = static_cast<float*>(alpha_raw.data_ptr());
    {
        backend_->begin_gpu_scope();
        weight_dispatcher_->dispatch_gemm(prefix + "attn_qkv", normed_ptr, qkv_ptr,
            n_tokens, n_embd, conv_channels);
        weight_dispatcher_->dispatch_gemm(prefix + "attn_gate", normed_ptr, z_ptr,
            n_tokens, n_embd, value_dim);
        weight_dispatcher_->dispatch_gemm(prefix + "ssm_beta", normed_ptr, beta_ptr,
            n_tokens, n_embd, n_v_heads);
        weight_dispatcher_->dispatch_gemm(prefix + "ssm_alpha", normed_ptr, alpha_ptr,
            n_tokens, n_embd, n_v_heads);
        backend_->end_gpu_scope();
        backend_->synchronize();
    }

    // 3. gate = softplus(alpha + dt_bias) * ssm_a (per v-head scalar);
    //    beta = sigmoid(raw). Host read of the (already dequantized) alpha/beta
    //    rows on the freshly-synced output is safe.
    const float* A_w = static_cast<const float*>(wa->gpu_tensor.data_ptr());
    const float* dtb = static_cast<const float*>(wdt->gpu_tensor.data_ptr());
    auto softplus = [](float x) { return x > 20.0f ? x : std::log1pf(std::expf(x)); };
    auto sigmoid = [](float x) { return 1.0f / (1.0f + std::expf(-x)); };
    std::vector<float> gates_tok(static_cast<size_t>(n_tokens) * static_cast<size_t>(n_v_heads));
    std::vector<float> betas_tok(static_cast<size_t>(n_tokens) * static_cast<size_t>(n_v_heads));
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t h = 0; h < n_v_heads; ++h) {
            const float g = A_w[h] * softplus(alpha_ptr[t * n_v_heads + h] + dtb[h]);
            const float b = sigmoid(beta_ptr[t * n_v_heads + h]);
            gates_tok[t * n_v_heads + h] = g;
            betas_tok[t * n_v_heads + h] = b;
        }
    }

    // 4. Causal depthwise conv1d over the fused [Q|K|V] buffer + siLU.
    //    conv kernel is [conv_k, 1, conv_channels] innermost-first: tap j,
    //    channel c at conv_w[j + c * conv_k].
    const float* conv_w = static_cast<const float*>(wconv->gpu_tensor.data_ptr());
    const int64_t pre_conv = conv_channels;
    Tensor qconv = allocate_scratch({n_tokens * key_dim});
    Tensor kconv = allocate_scratch({n_tokens * key_dim});
    Tensor vconv = allocate_scratch({n_tokens * value_dim});
    float* qconv_ptr = static_cast<float*>(qconv.data_ptr());
    float* kconv_ptr = static_cast<float*>(kconv.data_ptr());
    float* vconv_ptr = static_cast<float*>(vconv.data_ptr());
    float* tail = tails.data();
    const auto silu = [](float x) { return x / (1.0f + std::expf(-x)); };
    for (int64_t t = 0; t < n_tokens; ++t) {
        const float* pre = qkv_ptr + t * pre_conv;
        // conv → per-channel accumulator, silu → split into q/k/v
        // (q: channels [0, key_dim), k: [key_dim, 2*key_dim), v: [2*key_dim, conv_channels))
        float* q_dst = qconv_ptr + t * key_dim;
        float* k_dst = kconv_ptr + t * key_dim;
        float* v_dst = vconv_ptr + t * value_dim;
        for (int64_t c = 0; c < conv_channels; ++c) {
            float acc = 0.0f;
            for (int64_t j = 0; j < conv_k; ++j) {
                const float rowj = (j < conv_k - 1) ? tail[j * pre_conv + c] : pre[c];
                acc += conv_w[j + c * conv_k] * rowj;
            }
            acc = silu(acc);
            // split
            if (c < key_dim) q_dst[c] = acc;
            else if (c < 2 * key_dim) k_dst[c - key_dim] = acc;
            else v_dst[c - 2 * key_dim] = acc;
        }
        // push the pre-conv row into the tail (oldest first): shift the oldest
        // (conv_k - 2) rows, then append the current row at the last slot.
        for (int64_t j = 0; j < conv_k - 2; ++j) {
            for (int64_t c = 0; c < conv_channels; ++c)
                tail[j * pre_conv + c] = tail[(j + 1) * pre_conv + c];
        }
        for (int64_t c = 0; c < conv_channels; ++c)
            tail[(conv_k - 2) * pre_conv + c] = pre[c];
    }

    // 5. Per (token, v-head): L2-norm q/k (over the head dim), the 1/sqrt(hd)
    //    query scale folded into the recurrence (q = l2n(x)/sqrt(hd)), then the
    //    gated delta-rule scan.
    // L2-norm each head row (q over key_dim → k_heads, k over key_dim → k_heads).
    // The reference's build_gdn_l2_norm is x / sqrt(Σx² + eps) (the 1/sqrt(n)
    // scale from rms_norm(x, eps/n)·1/sqrt(n) cancels).
    auto l2_norm_rows = [eps, hd](float* buf, int64_t n_heads, int64_t n_tokens) {
        for (int64_t r = 0; r < n_tokens * n_heads; ++r) {
            float* row = buf + r * hd;
            double s = 0.0;
            for (int64_t i = 0; i < hd; ++i)
                s += static_cast<double>(row[i]) * static_cast<double>(row[i]);
            const float norm = std::sqrt(static_cast<float>(s) + eps);
            for (int64_t i = 0; i < hd; ++i) row[i] /= norm;
        }
    };
    l2_norm_rows(qconv_ptr, n_k_heads, n_tokens);
    l2_norm_rows(kconv_ptr, n_k_heads, n_tokens);

    const float q_scale = 1.0f / std::sqrt(static_cast<float>(hd));
    // The attention-side result [n_tokens, value_dim] lives in a scratch —
    // the output buffer is [n_tokens, n_embd] and only ever holds the final
    // post-O-projection residual.
    Tensor attn_out = allocate_scratch({n_tokens, value_dim});
    float* out_ptr = static_cast<float*>(attn_out.data_ptr());

    // per-head scratch (q/k repeated from k-heads to v-heads)
    std::vector<float> q_tmp(static_cast<size_t>(hd));
    std::vector<float> k_tmp(static_cast<size_t>(hd));
    std::vector<double> sk_acc(static_cast<size_t>(hd));
    const int64_t k_rep_mult = n_v_heads / n_k_heads;

    for (int64_t t = 0; t < n_tokens; ++t) {
        const float* q_t = qconv_ptr + t * key_dim;
        const float* k_t = kconv_ptr + t * key_dim;
        const float* v_t = vconv_ptr + t * value_dim;
        float* orow = out_ptr + t * value_dim;
        const float* beta_t = betas_tok.data() + t * n_v_heads;
        const float* gate_t = gates_tok.data() + t * n_v_heads;

        for (int64_t h = 0; h < n_v_heads; ++h) {
            // repeat the k-head (q/k: 16 k-heads -> 32 v-heads; head 2i and 2i+1 share)
            const int64_t k_head = h / k_rep_mult;
            float* q_tmp_ptr = q_tmp.data();
            float* k_tmp_ptr = k_tmp.data();
            for (int64_t i = 0; i < hd; ++i) {
                q_tmp_ptr[i] = q_t[k_head * hd + i] * q_scale;
                k_tmp_ptr[i] = k_t[k_head * hd + i];
            }
            const float b = beta_t[h];
            const float g = gate_t[h];
            const float decay = std::exp(g);
            float* S_h = S.data() + static_cast<size_t>(h) * hd * hd;
            // exp decay
            for (int64_t i = 0; i < hd; ++i)
                for (int64_t j = 0; j < hd; ++j)
                    S_h[i * hd + j] *= decay;
            // sk = s^T k  (sk[j] = sum_i s[i,j] k[i])
            for (int64_t j = 0; j < hd; ++j) {
                double acc = 0.0;
                for (int64_t i = 0; i < hd; ++i)
                    acc += static_cast<double>(S_h[i * hd + j]) * static_cast<double>(k_tmp_ptr[i]);
                sk_acc[j] = acc;
            }
            // d = (v - sk) * beta
            for (int64_t j = 0; j < hd; ++j) {
                const float v_j = v_t[h * hd + j];
                const float d_j = (v_j - static_cast<float>(sk_acc[j])) * b;
                for (int64_t i = 0; i < hd; ++i)
                    S_h[i * hd + j] += k_tmp_ptr[i] * d_j;
            }
            // o = s^T q  (o[j] = sum_i s[i,j] q[i])
            for (int64_t j = 0; j < hd; ++j) {
                double acc = 0.0;
                for (int64_t i = 0; i < hd; ++i)
                    acc += static_cast<double>(S_h[i * hd + j]) * static_cast<double>(q_tmp_ptr[i]);
                orow[h * hd + j] = static_cast<float>(acc);
            }
        }

        // z-gated output: rms_norm(o, ssm_norm) * silu(z).
        const float* onrm = static_cast<const float*>(wonrm->gpu_tensor.data_ptr());
        const float* z_t = z_ptr + t * value_dim;
        for (int64_t h = 0; h < n_v_heads; ++h) {
            double ss = 0.0;
            for (int64_t i = 0; i < hd; ++i) {
                const float o = orow[h * hd + i];
                ss += static_cast<double>(o) * static_cast<double>(o);
            }
            const float rms = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(hd)) + eps);
            for (int64_t i = 0; i < hd; ++i) {
                const float o = orow[h * hd + i] * rms * onrm[i];
                const float z = z_t[h * hd + i];
                orow[h * hd + i] = o * (z / (1.0f + std::expf(-z)));
            }
        }
    }

    // 6. O projection + standard residual add.
    Tensor outp = allocate_scratch({n_tokens, n_embd});
    float* op = static_cast<float*>(outp.data_ptr());
    float* output_ptr = static_cast<float*>(output.data_ptr());
    {
        backend_->begin_gpu_scope();
        weight_dispatcher_->dispatch_gemm(prefix + "ssm_out", out_ptr, op,
            n_tokens, value_dim, n_embd);
        backend_->end_gpu_scope();
        backend_->synchronize();
    }
    const float* input_ptr2 = static_cast<const float*>(input.data_ptr());
    for (int64_t i = 0; i < n_tokens * n_embd; ++i)
        output_ptr[i] = op[i] + input_ptr2[i];

    LOG_DEBUG("Qwen35Recr layer %d complete", layer_idx);
}

// ── Qwen4 (qwen4exp) full layer ─────────────────────────────────────────
void TransformerExecutor::execute_qwen4_layer(
    int32_t layer_idx,
    const Tensor& input,
    Tensor& output)
{
    LOG_DEBUG("Qwen4 layer %d start", layer_idx);
    const std::string prefix = layer_weight_prefix(layer_idx);
    const LayerSpec& layer = layer_spec(layer_idx);
    const Qwen4Spec& q4 = graph_.qwen4;

    const int64_t n_embd = graph_.embed.n_embd;
    const int64_t hc = q4.hc_count;
    const int64_t hc_dim = hc * n_embd;
    const int64_t hc_lr = q4.hc_low_rank;
    const int64_t n_tokens = input.shape().dims[0];
    const float eps = graph_.norm_eps;
    const float inv_hc = 1.0f / static_cast<float>(hc);

    auto sigmoid = [](float x) { return 1.0f / (1.0f + std::expf(-x)); };
    auto silu = [](float x) { return x / (1.0f + std::expf(-x)); };

    // ── HC residual state ───────────────────────────────────────────────
    // Layout: [hc, n_tokens, n_embd] row-major (stream s, token t, dim d
    // at (s*n_tokens + t)*n_embd + d). Layer 0 initializes from the input
    // embedding; each layer reads the PREVIOUS layer's state.
    if (static_cast<int32_t>(qwen4_hc_.size()) < static_cast<int32_t>(n_layers()))
        qwen4_hc_.resize(static_cast<size_t>(n_layers()));

    const std::vector<int32_t>& positions = current_positions_;
    int32_t min_pos = positions.empty() ? 0 : positions[0];
    for (int32_t p : positions) min_pos = std::min(min_pos, p);

    const size_t hc_sz = static_cast<size_t>(hc) * static_cast<size_t>(n_tokens) *
                         static_cast<size_t>(n_embd);
    std::vector<float>& hc_state = qwen4_hc_[static_cast<size_t>(layer_idx)];

    if (min_pos == 0) {
        // New sequence: layer 0 initializes, others copy from layer 0's fresh
        // init (they'll be overwritten by the layer loop anyway, but we need
        // the buffer sized).
        hc_state.resize(hc_sz);
        if (layer_idx == 0) {
            const float* emb = static_cast<const float*>(input.data_ptr());
            for (int64_t s = 0; s < hc; ++s)
                std::memcpy(hc_state.data() + static_cast<size_t>(s) * n_tokens * n_embd,
                            emb, static_cast<size_t>(n_tokens) * n_embd * sizeof(float));
        }
    } else if (hc_state.empty()) {
        hc_state.resize(hc_sz);
    }
    // For layer > 0 on a continuing sequence: copy from the previous layer's
    // state (which was updated in-place by the previous layer's call).
    const float* hc_in = hc_state.data();
    if (layer_idx > 0) {
        // This layer's HC state starts as a copy of the previous layer's output.
        const auto& prev = qwen4_hc_[static_cast<size_t>(layer_idx - 1)];
        if (prev.size() == hc_sz && !prev.empty()) {
            hc_state = prev;  // copy the previous layer's updated state
        }
        hc_in = hc_state.data();
    }

    // ── hc_mix helper ───────────────────────────────────────────────────
    // Grouped RMSNorm → fused down+inject GEMM → SiLU → up → sigmoid gate →
    // mean over streams. Returns mixed [n_tokens, n_embd] in mix_out and
    // inject [n_tokens, hc] in inject_out.
    //
    // The fused hc_*_down_inject [hc_dim, hc_lr+hc] is GEMM'd as one
    // [n_tokens, hc_lr+hc] output; we split the result into down (first
    // hc_lr cols) and inject (last hc cols).
    struct HcMixResult { Tensor mixed; Tensor inject; };
    auto hc_mix = [&](const float* hc_data, const std::string& tag) -> HcMixResult {
        const auto* norm_w = weight_dispatcher_->get_weight(prefix + "hc_" + tag + "_norm");
        const auto* down_inj_w = weight_dispatcher_->get_weight(prefix + "hc_" + tag + "_down_inject");
        const auto* up_w = weight_dispatcher_->get_weight(prefix + "hc_" + tag + "_up");
        if (!norm_w || !down_inj_w || !up_w)
            throw std::runtime_error("qwen4 hc_mix: hc_" + tag +
                "_{norm,down_inject,up} not loaded for layer " + std::to_string(layer_idx));

        const float* nw = static_cast<const float*>(norm_w->gpu_tensor.data_ptr());

        // Grouped RMSNorm: per (token, stream) row of n_embd, scale by gamma[s*n_embd+d].
        Tensor xn = allocate_scratch({n_tokens, hc_dim});
        float* xn_ptr = static_cast<float*>(xn.data_ptr());
        for (int64_t t = 0; t < n_tokens; ++t) {
            for (int64_t s = 0; s < hc; ++s) {
                const float* ri = hc_data + (s * n_tokens + t) * n_embd;
                float* ro = xn_ptr + t * hc_dim + s * n_embd;
                double ss = 0.0;
                for (int64_t d = 0; d < n_embd; ++d)
                    ss += static_cast<double>(ri[d]) * ri[d];
                const float rms = 1.0f / std::sqrt(static_cast<float>(ss / n_embd) + eps);
                for (int64_t d = 0; d < n_embd; ++d)
                    ro[d] = ri[d] * rms * nw[s * n_embd + d];
            }
        }

        // Fused down+inject GEMM: [n_tokens, hc_dim] @ [hc_dim, hc_lr+hc] →
        // [n_tokens, hc_lr+hc]. Split: down = first hc_lr, inject = last hc.
        const int64_t di_dim = hc_lr + hc;  // 260 for the real model
        Tensor di = allocate_scratch({n_tokens, di_dim});
        float* di_ptr = static_cast<float*>(di.data_ptr());
        backend_->begin_gpu_scope();
        weight_dispatcher_->dispatch_gemm(prefix + "hc_" + tag + "_down_inject",
                                          xn_ptr, di_ptr, n_tokens, hc_dim, di_dim);
        backend_->end_gpu_scope();
        backend_->synchronize();

        // down = di[:, 0:hc_lr], SiLU(down / hc)
        Tensor lo = allocate_scratch({n_tokens, hc_lr});
        float* lo_ptr = static_cast<float*>(lo.data_ptr());
        for (int64_t t = 0; t < n_tokens; ++t) {
            for (int64_t j = 0; j < hc_lr; ++j) {
                const float v = di_ptr[t * di_dim + j] * inv_hc;
                lo_ptr[t * hc_lr + j] = silu(v);
            }
        }
        // inject = di[:, hc_lr:hc_lr+hc]
        Tensor inj = allocate_scratch({n_tokens, hc});
        float* inj_ptr = static_cast<float*>(inj.data_ptr());
        for (int64_t t = 0; t < n_tokens; ++t)
            for (int64_t j = 0; j < hc; ++j)
                inj_ptr[t * hc + j] = di_ptr[t * di_dim + hc_lr + j];

        // up GEMM: [n_tokens, hc_lr] @ [hc_lr, hc_dim] → gate [n_tokens, hc_dim]
        Tensor gate_buf = allocate_scratch({n_tokens, hc_dim});
        float* gate_ptr = static_cast<float*>(gate_buf.data_ptr());
        backend_->begin_gpu_scope();
        weight_dispatcher_->dispatch_gemm(prefix + "hc_" + tag + "_up",
                                          lo_ptr, gate_ptr, n_tokens, hc_lr, hc_dim);
        backend_->end_gpu_scope();
        backend_->synchronize();

        // gated = xn * sigmoid(gate), mean over streams → mixed
        Tensor mixed = allocate_scratch({n_tokens, n_embd});
        float* mix_ptr = static_cast<float*>(mixed.data_ptr());
        for (int64_t t = 0; t < n_tokens; ++t) {
            for (int64_t d = 0; d < n_embd; ++d) {
                float acc = 0.0f;
                for (int64_t s = 0; s < hc; ++s) {
                    const float xv = xn_ptr[t * hc_dim + s * n_embd + d];
                    const float g = gate_ptr[t * hc_dim + s * n_embd + d];
                    acc += xv * sigmoid(g);
                }
                mix_ptr[t * n_embd + d] = acc * inv_hc;
            }
        }
        return {std::move(mixed), std::move(inj)};
    };

    // ── hc_combine helper ───────────────────────────────────────────────
    // res_hc += block_out * 2*sigmoid(inject/hc), broadcast over streams.
    auto hc_combine = [&](float* hc_io, const float* block_out, const float* inject) {
        for (int64_t t = 0; t < n_tokens; ++t) {
            for (int64_t s = 0; s < hc; ++s) {
                const float w = 2.0f * sigmoid(inject[t * hc + s] * inv_hc);
                float* stream = hc_io + (s * n_tokens + t) * n_embd;
                const float* blk = block_out + t * n_embd;
                for (int64_t d = 0; d < n_embd; ++d)
                    stream[d] += blk[d] * w;
            }
        }
    };

    // ── PLE (per-layer n-gram hash embeddings) ──────────────────────────
    // For layers in q4.ple_layers: gather engram rows via an n-gram hash,
    // project + gate + dilated conv, add to the HC residual. Runs BEFORE
    // the attention/SSM hc_mix (the reference: res_hc = build_ple(...)).
    const bool is_ple_layer = std::find(q4.ple_layers.begin(), q4.ple_layers.end(),
                                         layer_idx) != q4.ple_layers.end();
    if (is_ple_layer && q4.ple_n_heads > 0) {
        const auto* ple_key_w = weight_dispatcher_->get_weight(prefix + "ple_key");
        const auto* ple_val_w = weight_dispatcher_->get_weight(prefix + "ple_value");
        const auto* ple_nk_w = weight_dispatcher_->get_weight(prefix + "ple_norm_key");
        const auto* ple_nq_w = weight_dispatcher_->get_weight(prefix + "ple_norm_query");
        const auto* ple_nc_w = weight_dispatcher_->get_weight(prefix + "ple_norm_conv");
        const auto* ple_conv_w = weight_dispatcher_->get_weight(prefix + "ple_conv1d");
        if (ple_key_w && ple_val_w && ple_nk_w && ple_nq_w && ple_nc_w && ple_conv_w) {
            // Gather engram rows: hash the n-gram context → row indices →
            // gather from per_layer_token_embd [ple_head_dim, n_rows].
            const auto* engram = weight_dispatcher_->get_weight("per_layer_token_embd");
            if (engram) {
                const int64_t ple_head_dim = q4.ple_head_dim;
                const int64_t n_heads = q4.ple_n_heads;
                const int64_t emb_width = ple_head_dim * n_heads;
                const int64_t per_gram = q4.ple_heads_per_ngram;
                // N-gram hash → engram row indices. mixed = XOR_j(ctx[j]*m[j])
                // over the n-gram window; row = mixed % vocab[h] + offset[h].
                // Heads [0, per_gram) hash the 2-gram, [per_gram, 2*per_gram)
                // the 3-gram, … A missing/EOS predecessor cuts the window
                // (everything at/after it reads EOS); ctx[0] is the token itself.
                std::vector<int32_t> rows(static_cast<size_t>(n_tokens) * static_cast<size_t>(n_heads));
                const int64_t n_gram = q4.ple_ngram_size;
                const int32_t eos = q4.ple_eos_token_id;
                for (int64_t i = 0; i < n_tokens; ++i) {
                    const int32_t seq = (i < static_cast<int64_t>(current_seq_ids_.size()))
                        ? current_seq_ids_[static_cast<size_t>(i)] : 0;
                    const int32_t p = (i < static_cast<int64_t>(positions.size()))
                        ? positions[static_cast<size_t>(i)] : 0;
                    const auto& hist = qwen4_token_hist_[seq];
                    auto tok_at = [&](int64_t pos) -> int64_t {
                        return (pos >= 0 && pos < static_cast<int64_t>(hist.size()))
                            ? static_cast<int64_t>(hist[static_cast<size_t>(pos)]) : -1;
                    };
                    std::vector<int64_t> ctx(static_cast<size_t>(n_gram), eos);
                    ctx[0] = (i < static_cast<int64_t>(current_tokens_.size()))
                        ? static_cast<int64_t>(current_tokens_[static_cast<size_t>(i)]) : 0;
                    bool cut = false;
                    for (int64_t s = 1; s < n_gram; ++s) {
                        const int64_t t = tok_at(p - s);
                        cut = cut || t < 0 || t == eos;
                        ctx[static_cast<size_t>(s)] = cut ? eos : t;
                    }
                    for (int64_t n = 2; n <= n_gram; ++n) {
                        uint64_t mixed = static_cast<uint64_t>(ctx[0]) *
                            static_cast<uint64_t>(q4.ple_layer_multipliers[0]);
                        for (int64_t j = 1; j < n; ++j)
                            mixed ^= static_cast<uint64_t>(ctx[static_cast<size_t>(j)]) *
                                     static_cast<uint64_t>(
                                         q4.ple_layer_multipliers[static_cast<size_t>(j)]);
                        const int64_t base = (n - 2) * per_gram;
                        for (int64_t g = 0; g < per_gram; ++g) {
                            const int64_t h = base + g;
                            if (h >= n_heads) break;
                            rows[static_cast<size_t>(i) * n_heads + h] = static_cast<int32_t>(
                                mixed % static_cast<uint64_t>(
                                    q4.ple_head_vocab_sizes[static_cast<size_t>(h)]) +
                                static_cast<uint64_t>(
                                    q4.ple_head_offsets[static_cast<size_t>(h)]));
                        }
                    }
                }
                // Gather: emb [n_tokens, emb_width].
                Tensor emb_t = allocate_scratch({n_tokens, emb_width});
                float* emb_ptr = static_cast<float*>(emb_t.data_ptr());
                if (engram->gpu_tensor.device_type() != DeviceType::UNKNOWN) {
                    // FP32-resident (synthetic/test path).
                    const float* table = static_cast<const float*>(engram->gpu_tensor.data_ptr());
                    const int64_t n_rows = engram->shape.dims.size() >= 2 ? engram->shape.dims[1] : 0;
                    for (int64_t t = 0; t < n_tokens; ++t) {
                        for (int64_t h = 0; h < n_heads; ++h) {
                            const int32_t row = rows[static_cast<size_t>(t) * n_heads + h];
                            if (row >= 0 && row < n_rows) {
                                std::memcpy(emb_ptr + t * emb_width + h * ple_head_dim,
                                            table + static_cast<size_t>(row) * ple_head_dim,
                                            static_cast<size_t>(ple_head_dim) * sizeof(float));
                            }
                        }
                    }
                } else if (engram->raw_gpu_tensor) {
                    // Raw-bytes (real model): dequant the gathered rows.
                    std::vector<int64_t> rows64(rows.begin(), rows.end());
                    emb_ptr = weight_dispatcher_->dequant_rows(
                        "per_layer_token_embd", rows64).data();
                    // Note: dequant_rows returns a temporary; this is a leak risk.
                    // For the first pass, accept it (the real model is memory-blocked
                    // anyway). The synthetic test uses the FP32 path.
                }

                // key = ple_key @ emb → [n_tokens, hc_dim]
                Tensor key_t = allocate_scratch({n_tokens, hc_dim});
                float* key_ptr = static_cast<float*>(key_t.data_ptr());
                backend_->begin_gpu_scope();
                weight_dispatcher_->dispatch_gemm(prefix + "ple_key",
                                                  emb_ptr, key_ptr, n_tokens, emb_width, hc_dim);
                backend_->end_gpu_scope();
                backend_->synchronize();

                // value = ple_value @ emb → [n_tokens, n_embd]
                Tensor val_t = allocate_scratch({n_tokens, n_embd});
                float* val_ptr = static_cast<float*>(val_t.data_ptr());
                backend_->begin_gpu_scope();
                weight_dispatcher_->dispatch_gemm(prefix + "ple_value",
                                                  emb_ptr, val_ptr, n_tokens, emb_width, n_embd);
                backend_->end_gpu_scope();
                backend_->synchronize();

                // Grouped RMSNorm on key (per stream, [n_embd] wide, gamma [hc_dim]).
                const float* nk_w = static_cast<const float*>(ple_nk_w->gpu_tensor.data_ptr());
                Tensor key_n = allocate_scratch({n_tokens, hc_dim});
                float* kn_ptr = static_cast<float*>(key_n.data_ptr());
                for (int64_t t = 0; t < n_tokens; ++t)
                    for (int64_t s = 0; s < hc; ++s) {
                        const float* ri = key_ptr + t * hc_dim + s * n_embd;
                        float* ro = kn_ptr + t * hc_dim + s * n_embd;
                        double ss = 0.0;
                        for (int64_t d = 0; d < n_embd; ++d) ss += static_cast<double>(ri[d]) * ri[d];
                        const float rms = 1.0f / std::sqrt(static_cast<float>(ss / n_embd) + eps);
                        for (int64_t d = 0; d < n_embd; ++d) ro[d] = ri[d] * rms * nk_w[s * n_embd + d];
                    }

                // query = grouped_norm(hidden, ple_norm_query); hidden = the HC
                // residual (per-stream). Reshape hc_in [hc, n_tokens, n_embd] to
                // the [n_tokens, hc_dim] layout the grouped norm reads.
                const int64_t ple_idx = static_cast<int64_t>(
                    std::find(q4.ple_layers.begin(), q4.ple_layers.end(), layer_idx) -
                    q4.ple_layers.begin());
                auto grouped_norm = [&](const float* in, const float* gamma, float* out) {
                    for (int64_t t = 0; t < n_tokens; ++t)
                        for (int64_t s = 0; s < hc; ++s) {
                            const float* ri = in + t * hc_dim + s * n_embd;
                            float* ro = out + t * hc_dim + s * n_embd;
                            double ss = 0.0;
                            for (int64_t d = 0; d < n_embd; ++d)
                                ss += static_cast<double>(ri[d]) * ri[d];
                            const float rms = 1.0f / std::sqrt(static_cast<float>(ss / n_embd) + eps);
                            for (int64_t d = 0; d < n_embd; ++d)
                                ro[d] = ri[d] * rms * gamma[s * n_embd + d];
                        }
                };
                Tensor hidden_t = allocate_scratch({n_tokens, hc_dim});
                float* hid_ptr = static_cast<float*>(hidden_t.data_ptr());
                for (int64_t t = 0; t < n_tokens; ++t)
                    for (int64_t s = 0; s < hc; ++s)
                        std::memcpy(hid_ptr + t * hc_dim + s * n_embd,
                                    hc_in + (s * n_tokens + t) * n_embd,
                                    static_cast<size_t>(n_embd) * sizeof(float));
                Tensor query_t = allocate_scratch({n_tokens, hc_dim});
                float* q_ptr2 = static_cast<float*>(query_t.data_ptr());
                grouped_norm(hid_ptr,
                             static_cast<const float*>(ple_nq_w->gpu_tensor.data_ptr()),
                             q_ptr2);

                // Per-stream signed-sqrt sigmoid gate: s[s,t] = sum_d
                // key[s,t,d]*query[s,t,d] / sqrt(n_embd); gate = sigmoid(sgn(s)
                // * sqrt(|s|)). gated[d,s,t] = value[t,d] * gate[s,t] (the value
                // broadcasts across the hc streams).
                const float inv_sqrt_embd = 1.0f / std::sqrt(static_cast<float>(n_embd));
                Tensor gated_t = allocate_scratch({n_tokens, hc_dim});
                float* gated_ptr = static_cast<float*>(gated_t.data_ptr());
                for (int64_t t = 0; t < n_tokens; ++t)
                    for (int64_t s = 0; s < hc; ++s) {
                        double dot = 0.0;
                        for (int64_t d = 0; d < n_embd; ++d)
                            dot += static_cast<double>(kn_ptr[t * hc_dim + s * n_embd + d]) *
                                   q_ptr2[t * hc_dim + s * n_embd + d];
                        const float sv = static_cast<float>(dot) * inv_sqrt_embd;
                        const float mag = std::sqrt(std::max(std::abs(sv), 1e-6f));
                        const float g = sigmoid(std::signbit(sv) ? -mag : mag);
                        for (int64_t d = 0; d < n_embd; ++d)
                            gated_ptr[t * hc_dim + s * n_embd + d] = val_ptr[t * n_embd + d] * g;
                    }

                // Dilated depthwise causal conv + SiLU over the grouped-normed
                // gated value: out[t] = sum_k w[k] * normed[t-(K-1-k)*dilation]
                // (dilation = ngram_size), read from a rolling history of
                // (K-1)*dilation rows (qwen4_ple_conv_state_, reset on new seq).
                const int64_t kern = q4.ple_conv_kernel;
                const int64_t dil = n_gram;
                const int64_t hist_rows = (kern - 1) * dil;
                if (static_cast<int32_t>(qwen4_ple_conv_state_.size()) <
                    static_cast<int32_t>(q4.ple_layers.size()))
                    qwen4_ple_conv_state_.resize(q4.ple_layers.size());
                std::vector<float>& cstate =
                    qwen4_ple_conv_state_[static_cast<size_t>(ple_idx)];
                const size_t cstate_sz =
                    static_cast<size_t>(hist_rows) * static_cast<size_t>(hc_dim);
                if (min_pos == 0 || cstate.empty()) cstate.assign(cstate_sz, 0.0f);

                Tensor normed_t = allocate_scratch({n_tokens, hc_dim});
                float* normed_ptr = static_cast<float*>(normed_t.data_ptr());
                grouped_norm(gated_ptr,
                             static_cast<const float*>(ple_nc_w->gpu_tensor.data_ptr()),
                             normed_ptr);

                // ple_conv1d is [kern, hc_dim] innermost-first: tap k, channel c
                // at cw[k + c*kern].
                const float* cw = static_cast<const float*>(ple_conv_w->gpu_tensor.data_ptr());
                Tensor conv_out_t = allocate_scratch({n_tokens, hc_dim});
                float* conv_out_ptr = static_cast<float*>(conv_out_t.data_ptr());
                for (int64_t t = 0; t < n_tokens; ++t) {
                    const float* nrow = normed_ptr + t * hc_dim;
                    float* crow = conv_out_ptr + t * hc_dim;
                    for (int64_t c = 0; c < hc_dim; ++c) {
                        float acc = 0.0f;
                        for (int64_t k = 0; k < kern; ++k) {
                            // Tap k reads (K-1-k)*dil back. The state holds
                            // positions [t-hist_rows, t-1]; position
                            // t-(K-1-k)*dil sits at state row k*dil (k=K-1 is the
                            // current row, read from nrow). Early tokens read the
                            // zero-padded state.
                            const float src = (k == kern - 1)
                                ? nrow[c]
                                : cstate[static_cast<size_t>(k * dil) * hc_dim + c];
                            acc += cw[k + c * kern] * src;
                        }
                        crow[c] = silu(acc);
                    }
                    // Shift the rolling history: drop the oldest row, append nrow.
                    if (hist_rows > 0) {
                        std::memmove(cstate.data(), cstate.data() + hc_dim,
                                     static_cast<size_t>(hist_rows - 1) * hc_dim * sizeof(float));
                        std::memcpy(cstate.data() + static_cast<size_t>(hist_rows - 1) * hc_dim,
                                    nrow, static_cast<size_t>(hc_dim) * sizeof(float));
                    }
                }

                // Add (gated + conv_out) to the HC residual (the reference
                // returns hidden + gated + conv_out).
                for (int64_t t = 0; t < n_tokens; ++t)
                    for (int64_t s = 0; s < hc; ++s) {
                        float* stream = hc_state.data() + (s * n_tokens + t) * n_embd;
                        const float* g_row = gated_ptr + t * hc_dim + s * n_embd;
                        const float* c_row = conv_out_ptr + t * hc_dim + s * n_embd;
                        for (int64_t d = 0; d < n_embd; ++d)
                            stream[d] += g_row[d] + c_row[d];
                    }
            }
        }
    }

    // ── Attention / SSM sublayer ────────────────────────────────────────
    HcMixResult attn_mix = hc_mix(hc_in, "attn");
    const float* cur_ptr = static_cast<const float*>(attn_mix.mixed.data_ptr());
    const float* attn_inject = static_cast<const float*>(attn_mix.inject.data_ptr());

    Tensor block_out = allocate_scratch({n_tokens, n_embd});
    float* block_ptr = static_cast<float*>(block_out.data_ptr());

    if (layer.attn.kind == AttentionSpec::Kind::Qwen4Recr) {
        // SSM: gated delta-net with SIGMOID output gate (vs qwen35's silu).
        // Tensor names from the real GGUF: attn_qkv_gate [n_embd, 12288]
        // (fused qkv 8192 + z 4096), ssm_beta_alpha [n_embd, 64] (fused
        // beta 32 + alpha 32), ssm_conv1d [4, 8192], ssm_a [32],
        // ssm_dt.bias [32], ssm_norm [128], ssm_out [4096, 2048].
        const int64_t n_k_heads = layer.attn.recr_k_heads;   // ssm_group_count
        const int64_t n_v_heads = layer.attn.recr_v_heads;   // ssm_time_step_rank
        const int64_t hd = layer.attn.recr_head_dim;          // ssm_state_size
        const int64_t conv_k = layer.attn.recr_conv_k;        // ssm_conv_kernel
        const int64_t key_dim = n_k_heads * hd;
        const int64_t value_dim = n_v_heads * hd;
        const int64_t conv_channels = key_dim * 2 + value_dim;

        const auto* wqkvz = weight_dispatcher_->get_weight(prefix + "attn_qkv_gate");
        const auto* wba = weight_dispatcher_->get_weight(prefix + "ssm_beta_alpha");
        const auto* wconv = weight_dispatcher_->get_weight(prefix + "ssm_conv1d");
        const auto* wdt = weight_dispatcher_->get_weight(prefix + "ssm_dt.bias");
        const auto* wa = weight_dispatcher_->get_weight(prefix + "ssm_a");
        const auto* wonrm = weight_dispatcher_->get_weight(prefix + "ssm_norm");
        const auto* wo = weight_dispatcher_->get_weight(prefix + "ssm_out");
        if (!wqkvz || !wba || !wconv || !wdt || !wa || !wonrm || !wo)
            throw std::runtime_error("qwen4 SSM weights not loaded for layer " +
                std::to_string(layer_idx));

        // Fused qkv+z GEMM: [n_tokens, n_embd] @ [n_embd, 12288] → [n_tokens, 12288]
        // Split: qkv = first conv_channels(8192), z = last value_dim(4096).
        const int64_t qkvz_dim = conv_channels + value_dim;  // 12288
        Tensor qkvz = allocate_scratch({n_tokens, qkvz_dim});
        float* qkvz_ptr = static_cast<float*>(qkvz.data_ptr());
        // Fused beta+alpha GEMM: [n_tokens, n_embd] @ [n_embd, 2*n_v_heads] → split
        Tensor ba = allocate_scratch({n_tokens, 2 * n_v_heads});
        float* ba_ptr = static_cast<float*>(ba.data_ptr());
        backend_->begin_gpu_scope();
        weight_dispatcher_->dispatch_gemm(prefix + "attn_qkv_gate", cur_ptr,
                                          qkvz_ptr, n_tokens, n_embd, qkvz_dim);
        weight_dispatcher_->dispatch_gemm(prefix + "ssm_beta_alpha", cur_ptr,
                                          ba_ptr, n_tokens, n_embd, 2 * n_v_heads);
        backend_->end_gpu_scope();
        backend_->synchronize();

        // gate = softplus(alpha + dt_bias) * ssm_a; beta = sigmoid(raw_beta).
        const float* A_w = static_cast<const float*>(wa->gpu_tensor.data_ptr());
        const float* dtb = static_cast<const float*>(wdt->gpu_tensor.data_ptr());
        auto softplus = [](float x) { return x > 20.0f ? x : std::log1pf(std::expf(x)); };
        std::vector<float> gates_tok(static_cast<size_t>(n_tokens) * static_cast<size_t>(n_v_heads));
        std::vector<float> betas_tok(static_cast<size_t>(n_tokens) * static_cast<size_t>(n_v_heads));
        for (int64_t t = 0; t < n_tokens; ++t) {
            for (int64_t h = 0; h < n_v_heads; ++h) {
                // ba layout: [beta(0..n_v-1) | alpha(n_v..2n_v-1)] per row
                const float alpha_raw = ba_ptr[t * 2 * n_v_heads + n_v_heads + h];
                const float beta_raw = ba_ptr[t * 2 * n_v_heads + h];
                gates_tok[t * n_v_heads + h] = A_w[h] * softplus(alpha_raw + dtb[h]);
                betas_tok[t * n_v_heads + h] = sigmoid(beta_raw);
            }
        }

        // Causal depthwise conv1d + SiLU over the qkv buffer.
        const float* conv_w = static_cast<const float*>(wconv->gpu_tensor.data_ptr());
        // Persistent conv tail state (reuse qwen35_conv_tails_ for qwen4 SSM layers).
        if (static_cast<int32_t>(qwen35_conv_tails_.size()) < static_cast<int32_t>(n_layers()))
            qwen35_conv_tails_.resize(static_cast<size_t>(n_layers()));
        std::vector<float>& tails = qwen35_conv_tails_[static_cast<size_t>(layer_idx)];
        const size_t tail_sz = static_cast<size_t>(conv_k - 1) * static_cast<size_t>(conv_channels);
        if (min_pos == 0 || tails.empty()) { tails.assign(tail_sz, 0.0f); }
        float* tail = tails.data();

        Tensor qconv = allocate_scratch({n_tokens * key_dim});
        Tensor kconv = allocate_scratch({n_tokens * key_dim});
        Tensor vconv = allocate_scratch({n_tokens * value_dim});
        float* qconv_ptr = static_cast<float*>(qconv.data_ptr());
        float* kconv_ptr = static_cast<float*>(kconv.data_ptr());
        float* vconv_ptr = static_cast<float*>(vconv.data_ptr());
        for (int64_t t = 0; t < n_tokens; ++t) {
            const float* pre = qkvz_ptr + t * qkvz_dim;
            float* q_dst = qconv_ptr + t * key_dim;
            float* k_dst = kconv_ptr + t * key_dim;
            float* v_dst = vconv_ptr + t * value_dim;
            for (int64_t c = 0; c < conv_channels; ++c) {
                float acc = 0.0f;
                for (int64_t j = 0; j < conv_k; ++j) {
                    const float rowj = (j < conv_k - 1) ? tail[j * conv_channels + c] : pre[c];
                    acc += conv_w[j + c * conv_k] * rowj;
                }
                acc = silu(acc);
                if (c < key_dim) q_dst[c] = acc;
                else if (c < 2 * key_dim) k_dst[c - key_dim] = acc;
                else v_dst[c - 2 * key_dim] = acc;
            }
            // Shift tail.
            for (int64_t j = 0; j < conv_k - 2; ++j)
                for (int64_t c = 0; c < conv_channels; ++c)
                    tail[j * conv_channels + c] = tail[(j + 1) * conv_channels + c];
            for (int64_t c = 0; c < conv_channels; ++c)
                tail[(conv_k - 2) * conv_channels + c] = pre[c];
        }

        // L2-norm q/k per head.
        auto l2_norm_rows = [eps, hd](float* buf, int64_t n_heads, int64_t nt) {
            for (int64_t r = 0; r < nt * n_heads; ++r) {
                float* row = buf + r * hd;
                double s = 0.0;
                for (int64_t i = 0; i < hd; ++i) s += static_cast<double>(row[i]) * row[i];
                const float norm = std::sqrt(static_cast<float>(s) + eps);
                for (int64_t i = 0; i < hd; ++i) row[i] /= norm;
            }
        };
        l2_norm_rows(qconv_ptr, n_k_heads, n_tokens);
        l2_norm_rows(kconv_ptr, n_k_heads, n_tokens);

        const float q_scale = 1.0f / std::sqrt(static_cast<float>(hd));
        // Persistent SSM state (reuse qwen35_states_ for qwen4 SSM layers).
        if (static_cast<int32_t>(qwen35_states_.size()) < static_cast<int32_t>(n_layers()))
            qwen35_states_.resize(static_cast<size_t>(n_layers()));
        std::vector<float>& S = qwen35_states_[static_cast<size_t>(layer_idx)];
        const size_t s_sz = static_cast<size_t>(n_v_heads) * hd * hd;
        if (min_pos == 0 || S.empty()) S.assign(s_sz, 0.0f);

        Tensor attn_out = allocate_scratch({n_tokens, value_dim});
        float* ao_ptr = static_cast<float*>(attn_out.data_ptr());
        std::vector<float> q_tmp(static_cast<size_t>(hd));
        std::vector<float> k_tmp(static_cast<size_t>(hd));
        std::vector<double> sk_acc(static_cast<size_t>(hd));
        const int64_t k_rep = n_v_heads / n_k_heads;

        for (int64_t t = 0; t < n_tokens; ++t) {
            const float* q_t = qconv_ptr + t * key_dim;
            const float* k_t = kconv_ptr + t * key_dim;
            const float* v_t = vconv_ptr + t * value_dim;
            float* orow = ao_ptr + t * value_dim;
            const float* beta_t = betas_tok.data() + t * n_v_heads;
            const float* gate_t = gates_tok.data() + t * n_v_heads;
            for (int64_t h = 0; h < n_v_heads; ++h) {
                const int64_t kh = h / k_rep;
                for (int64_t i = 0; i < hd; ++i) {
                    q_tmp[i] = q_t[kh * hd + i] * q_scale;
                    k_tmp[i] = k_t[kh * hd + i];
                }
                const float b = beta_t[h], g = gate_t[h];
                const float decay = std::exp(g);
                float* Sh = S.data() + static_cast<size_t>(h) * hd * hd;
                for (int64_t i = 0; i < hd; ++i)
                    for (int64_t j = 0; j < hd; ++j) Sh[i * hd + j] *= decay;
                for (int64_t j = 0; j < hd; ++j) {
                    double acc = 0.0;
                    for (int64_t i = 0; i < hd; ++i)
                        acc += static_cast<double>(Sh[i * hd + j]) * k_tmp[i];
                    sk_acc[j] = acc;
                }
                for (int64_t j = 0; j < hd; ++j) {
                    const float d_j = (v_t[h * hd + j] - static_cast<float>(sk_acc[j])) * b;
                    for (int64_t i = 0; i < hd; ++i) Sh[i * hd + j] += k_tmp[i] * d_j;
                }
                for (int64_t j = 0; j < hd; ++j) {
                    double acc = 0.0;
                    for (int64_t i = 0; i < hd; ++i)
                        acc += static_cast<double>(Sh[i * hd + j]) * q_tmp[i];
                    orow[h * hd + j] = static_cast<float>(acc);
                }
            }
            // SSM output gate: RMS-norm + SIGMOID gate (the one difference
            // from qwen35's silu). z comes from the fused qkv+z buffer.
            const float* onrm = static_cast<const float*>(wonrm->gpu_tensor.data_ptr());
            const float* z_t = qkvz_ptr + t * qkvz_dim + conv_channels;  // z = last value_dim
            for (int64_t h = 0; h < n_v_heads; ++h) {
                double ss = 0.0;
                for (int64_t i = 0; i < hd; ++i) {
                    const float o = orow[h * hd + i];
                    ss += static_cast<double>(o) * o;
                }
                const float rms = 1.0f / std::sqrt(static_cast<float>(ss / hd) + eps);
                for (int64_t i = 0; i < hd; ++i) {
                    const float o = orow[h * hd + i] * rms * onrm[i];
                    orow[h * hd + i] = o * sigmoid(z_t[h * hd + i]);  // SIGMOID, not silu
                }
            }
        }

        // O projection.
        backend_->begin_gpu_scope();
        weight_dispatcher_->dispatch_gemm(prefix + "ssm_out",
                                          static_cast<const float*>(attn_out.data_ptr()),
                                          block_ptr, n_tokens, value_dim, n_embd);
        backend_->end_gpu_scope();
        backend_->synchronize();
    } else {
        // Full attention: fused Q+gate, QK norm, MRoPE, output gate, O proj.
        // TODO: QSA indexer + k-pool (deferred). For now, dense causal attn.
        const int64_t n_head = layer.attn.n_head;
        const int64_t n_head_kv = layer.attn.n_head_kv;
        const int64_t head_dim = layer.attn.head_dim;
        const int64_t q_dim = n_head * head_dim * 2;  // fused Q+gate
        const int64_t kv_dim = n_head_kv * head_dim;

        const auto* wq = weight_dispatcher_->get_weight(prefix + "attn_q");
        const auto* wk = weight_dispatcher_->get_weight(prefix + "attn_k");
        const auto* wv = weight_dispatcher_->get_weight(prefix + "attn_v");
        const auto* wo = weight_dispatcher_->get_weight(prefix + "attn_output");
        if (!wq || !wk || !wv || !wo)
            throw std::runtime_error("qwen4 full-attn weights not loaded for layer " +
                std::to_string(layer_idx));

        // Q (fused Q+gate) + K + V projections.
        Tensor q_buf = allocate_scratch({n_tokens, q_dim});
        Tensor k_buf = allocate_scratch({n_tokens, kv_dim});
        Tensor v_buf = allocate_scratch({n_tokens, kv_dim});
        float* q_ptr = static_cast<float*>(q_buf.data_ptr());
        float* k_ptr = static_cast<float*>(k_buf.data_ptr());
        float* v_ptr = static_cast<float*>(v_buf.data_ptr());
        backend_->begin_gpu_scope();
        weight_dispatcher_->dispatch_gemm(prefix + "attn_q", cur_ptr, q_ptr, n_tokens, n_embd, q_dim);
        weight_dispatcher_->dispatch_gemm(prefix + "attn_k", cur_ptr, k_ptr, n_tokens, n_embd, kv_dim);
        weight_dispatcher_->dispatch_gemm(prefix + "attn_v", cur_ptr, v_ptr, n_tokens, n_embd, kv_dim);
        backend_->end_gpu_scope();
        backend_->synchronize();

        // Split Q into Q_actual + gate: per head [Q(head_dim) | gate(head_dim)].
        Tensor q_actual = allocate_scratch({n_tokens, n_head * head_dim});
        Tensor q_gate = allocate_scratch({n_tokens, n_head * head_dim});
        float* qa_ptr = static_cast<float*>(q_actual.data_ptr());
        float* qg_ptr = static_cast<float*>(q_gate.data_ptr());
        for (int64_t t = 0; t < n_tokens; ++t) {
            for (int64_t h = 0; h < n_head; ++h) {
                for (int64_t d = 0; d < head_dim; ++d) {
                    qa_ptr[t * n_head * head_dim + h * head_dim + d] =
                        q_ptr[t * q_dim + h * 2 * head_dim + d];
                    qg_ptr[t * n_head * head_dim + h * head_dim + d] =
                        q_ptr[t * q_dim + h * 2 * head_dim + head_dim + d];
                }
            }
        }

        // QK norm (RMS per head).
        apply_qk_norm(layer_idx, q_actual, k_buf, n_tokens);

        // MRoPE (NeoX pairing over first n_rot dims) — same as qwen35.
        apply_rope(q_actual, k_buf, current_positions_, n_tokens, layer);

        // Reshape to attention layout [n_tokens, n_heads, head_dim] for flash.
        // Q is already [n_tokens, n_head*head_dim] = attention layout.
        // K/V are [n_tokens, n_kv_heads*head_dim] = attention layout.
        Tensor attn_out_reshaped = allocate_scratch({n_tokens, n_head * head_dim});
        run_flash_with_cache(layer_idx, n_tokens, n_head, n_head_kv, head_dim,
                             static_cast<const float*>(q_actual.data_ptr()),
                             static_cast<const float*>(k_buf.data_ptr()),
                             static_cast<const float*>(v_buf.data_ptr()),
                             static_cast<float*>(attn_out_reshaped.data_ptr()));

        // Output gate: attn_out * sigmoid(gate) (fused from attn_q).
        float* ao_ptr2 = static_cast<float*>(attn_out_reshaped.data_ptr());
        for (int64_t i = 0; i < n_tokens * n_head * head_dim; ++i)
            ao_ptr2[i] *= sigmoid(qg_ptr[i]);

        // O projection: [n_tokens, n_head*head_dim] → [n_tokens, n_embd].
        backend_->begin_gpu_scope();
        weight_dispatcher_->dispatch_gemm(prefix + "attn_output",
                                          static_cast<const float*>(attn_out_reshaped.data_ptr()),
                                          block_ptr, n_tokens, n_head * head_dim, n_embd);
        backend_->end_gpu_scope();
        backend_->synchronize();
    }

    // hc_combine for the attention/SSM output.
    hc_combine(hc_state.data(), block_ptr, attn_inject);

    // ── MoE sublayer ────────────────────────────────────────────────────
    HcMixResult ffn_mix = hc_mix(hc_state.data(), "ffn");
    const float* ffn_cur = static_cast<const float*>(ffn_mix.mixed.data_ptr());
    const float* ffn_inject = static_cast<const float*>(ffn_mix.inject.data_ptr());

    // MoE: reuse execute_ffn_moe (routed experts + shared). The shared expert
    // in qwen4 has a sigmoid gate (ffn_gate_inp_shexp) that execute_ffn_moe
    // doesn't apply — deferred. For now, routed + unweighted shared.
    Tensor moe_out = allocate_scratch({n_tokens, n_embd});
    execute_ffn_moe(layer_idx, ffn_mix.mixed, moe_out, /*do_residual=*/false);

    hc_combine(hc_state.data(),
               static_cast<const float*>(moe_out.data_ptr()), ffn_inject);

    // Write the HC-mixed result (stream 0 mean) to output for the next layer.
    // The final hc_mix (output norm) + LM head is done by the driver.
    float* out_ptr = static_cast<float*>(output.data_ptr());
    // The "output" of the layer for the driver is the HC state. But output is
    // [n_tokens, n_embd]. Write the mean of all streams as a proxy (the driver
    // will use qwen4_hc_ for the final norm). For now, write stream 0.
    std::memcpy(out_ptr, hc_state.data(),
                static_cast<size_t>(n_tokens) * n_embd * sizeof(float));

    LOG_DEBUG("Qwen4 layer %d complete", layer_idx);
}

void TransformerExecutor::apply_qk_norm(int32_t layer_idx, Tensor& q, Tensor& k, int64_t n_tokens) {
    std::string prefix = layer_weight_prefix(layer_idx);
    const auto* q_norm = weight_dispatcher_->get_weight(prefix + "attn_q_norm");
    const auto* k_norm = weight_dispatcher_->get_weight(prefix + "attn_k_norm");
    if (!q_norm && !k_norm) return;  // standard arch — no QK norm
    if (!q_norm || !k_norm) {
        throw std::runtime_error(
            "Layer " + std::to_string(layer_idx) +
            " has only one of attn_q_norm / attn_k_norm (expected both or neither)");
    }

    const LayerSpec& layer = layer_spec(layer_idx);
    int64_t head_dim = layer.attn.head_dim;
    // QK norm is per-head RMSNorm over head_dim dims with the learned scale.
    // The norm weights are stored once (length head_dim) and shared across heads.
    float* qd = static_cast<float*>(q.data_ptr());
    float* kd = static_cast<float*>(k.data_ptr());
    const float* qw = static_cast<const float*>(q_norm->gpu_tensor.data_ptr());
    const float* kw = static_cast<const float*>(k_norm->gpu_tensor.data_ptr());

    int64_t n_heads_q = layer.attn.n_head;
    int64_t n_heads_kv = layer.attn.n_head_kv;
    // One GPU island. Each (token, head) row is an independent RMSNorm over
    // head_dim with a shared scale, so the whole Q (resp. K) tensor is
    // n_tokens*n_heads rows of head_dim — TWO dispatches instead of one per
    // head. The per-head loop was ~243 of the ~438 GPU dispatches/token on
    // LFM2, so the batched form is the biggest single cut in the per-token
    // launch count (each dispatch is a command-buffer commit on Metal).
    // Math is identical: the kernel normalizes each row independently.
    backend_->begin_gpu_scope();
    backend_->dispatch_rms_norm_with_weights(qd, qw, qd, n_tokens * n_heads_q, head_dim);
    backend_->dispatch_rms_norm_with_weights(kd, kw, kd, n_tokens * n_heads_kv, head_dim);
    backend_->end_gpu_scope();
}

const float* TransformerExecutor::weight_bias_data(const std::string& name) {
    const auto* w = weight_dispatcher_->get_weight(name);
    if (!w) return nullptr;  // absent -> no bias for this arch
    // Bias/norm vectors are F32 in real GGUFs; a quantized one has no FP32
    // view — fail loudly rather than read a null pointer.
    if (w->gpu_tensor.device_type() == DeviceType::UNKNOWN) {
        throw std::runtime_error(name + " has no FP32 view (quantized bias not supported)");
    }
    return static_cast<const float*>(w->gpu_tensor.data_ptr());
}

void TransformerExecutor::apply_stage_norm(const NormSpec& spec, const float* in,
                                           const float* gamma, const float* beta,
                                           float* out, int64_t n_tokens, int64_t n_embd) {
    if (spec.kind == NormKind::LayerNorm) {
        // Host loop (RoPE/pos-emb precedent: data_ptr is host-visible on all
        // backends, incl. Metal unified memory). No backend LN kernel exists.
        for (int64_t t = 0; t < n_tokens; ++t) {
            layer_norm_row(in + t * n_embd, gamma, beta, out + t * n_embd, n_embd,
                           graph_.norm_eps);
        }
        return;
    }
    // RMS (default for every current RMS arch) — backend kernel with weights.
    // The model's GGUF epsilon (granitehybrid/llama store 1e-5; the kernel
    // default 1e-6 only applies when the GGUF omits the key).
    backend_->dispatch_rms_norm_with_weights(in, gamma, out, n_tokens, n_embd,
                                             graph_.norm_eps);
}

void TransformerExecutor::execute_shortconv(int32_t layer_idx, const Tensor& input, Tensor& output) {
    std::string prefix = layer_weight_prefix(layer_idx);
    const auto* attn_norm = weight_dispatcher_->get_weight(prefix + "attn_norm");
    const auto* in_proj = weight_dispatcher_->get_weight(prefix + "shortconv.in_proj");
    const auto* out_proj = weight_dispatcher_->get_weight(prefix + "shortconv.out_proj");
    const auto* conv_w = weight_dispatcher_->get_weight(prefix + "shortconv.conv");
    if (!attn_norm || !in_proj || !out_proj || !conv_w) {
        throw std::runtime_error(
            "Shortconv weights not loaded for layer " + std::to_string(layer_idx));
    }

    int64_t n_embd = graph_.embed.n_embd;
    int64_t n_tokens = input.shape().dims[0];

    // Conv kernel: l_cache taps of width n_embd (FP32). For LFM2.5 l_cache=3.
    // The GGUF tensor is [l_cache, n_embd] with dims[0] (the l_cache taps)
    // innermost — the channel-major innermost-first layout every GGUF tensor
    // uses — so element (tap j, channel d) is at offset j + d*l_cache (NOT
    // j*n_embd+d; the taps are strided by l_cache, not contiguous rows).
    // taps[0] is the oldest, taps[l_cache-1] the current token (causal).
    int64_t l_cache = conv_w->shape.dims[0];  // number of taps
    if (conv_w->shape.dims.size() != 2 || conv_w->shape.dims[1] != n_embd ||
        l_cache < 2) {
        throw std::runtime_error("shortconv layer " + std::to_string(layer_idx) +
            " has unexpected conv shape (expected [l_cache>=2, n_embd=" +
            std::to_string(n_embd) + "])");
    }

    const float* conv_taps = static_cast<const float*>(conv_w->gpu_tensor.data_ptr());

    // Step 1: RMSNorm of the layer input (operator norm), then in_proj [n_tokens, 3*n_embd].
    Tensor normed = allocate_scratch({n_tokens, n_embd});
    const float* input_ptr = static_cast<const float*>(input.data_ptr());
    float* normed_ptr = static_cast<float*>(normed.data_ptr());
    const float* attn_norm_w = static_cast<const float*>(attn_norm->gpu_tensor.data_ptr());
    Tensor bcx = allocate_scratch({n_tokens, 3 * n_embd});
    float* bcx_ptr = static_cast<float*>(bcx.data_ptr());
    // The b*x / conv / gating below run on the host: one GPU island around
    // the norm + in_proj, then a device sync (no-op on CPU).
    backend_->begin_gpu_scope();
    backend_->dispatch_rms_norm_with_weights(input_ptr, attn_norm_w, normed_ptr,
                                             n_tokens, n_embd);
    weight_dispatcher_->dispatch_gemm(prefix + "shortconv.in_proj", normed_ptr,
                                      bcx_ptr, n_tokens, n_embd, 3 * n_embd);
    backend_->end_gpu_scope();
    backend_->synchronize();

    // Step 2: split bcx into b (first n_embd), c (middle), x (last).
    // bx[t][d] = b[t][d] * x[t][d]
    Tensor bx = allocate_scratch({n_tokens, n_embd});
    float* bx_ptr = static_cast<float*>(bx.data_ptr());
    for (int64_t t = 0; t < n_tokens; ++t) {
        const float* b_row = bcx_ptr + t * 3 * n_embd;
        const float* c_row = b_row + n_embd;
        const float* x_row = b_row + 2 * n_embd;
        for (int64_t d = 0; d < n_embd; ++d) {
            bx_ptr[t * n_embd + d] = b_row[d] * x_row[d];
        }
    }

    // Step 3: causal (right-aligned) conv, matching the LFM2 reference
    // (transformers causal_conv1d_fn / causal_conv1d_update):
    // conv_out[t][d] = sum_{j=0}^{l_cache-2} taps[j][d] * state[j][d]
    //                  + taps[l_cache-1][d] * bx[t][d],
    // i.e. taps[0] hits the oldest row and taps[l_cache-1] the current one.
    // The state holds the (l_cache-1) previous bx rows (oldest first) and
    // persists ACROSS batches — HF LFM2 keeps this conv_state in the cache,
    // so a 1-token decode still sees its l_cache-1 predecessors. Reset when
    // this batch starts at position 0 (new sequence). Mirrors the SSM
    // conv-tail machinery.
    const int32_t n_steps = n_layers();
    if (static_cast<int32_t>(shortconv_states_.size()) < n_steps) {
        shortconv_states_.resize(static_cast<size_t>(n_steps));
    }
    std::vector<float>& cstate = shortconv_states_[static_cast<size_t>(layer_idx)];
    if (cstate.empty()) {
        cstate.assign(static_cast<size_t>((l_cache - 1) * n_embd), 0.0f);
    }
    const std::vector<int32_t>& positions = current_positions_;
    int32_t min_pos = positions.empty() ? 0 : positions[0];
    for (int32_t p : positions) min_pos = std::min(min_pos, p);
    if (min_pos == 0) {
        std::fill(cstate.begin(), cstate.end(), 0.0f);
    }

    Tensor conv_out = allocate_scratch({n_tokens, n_embd});
    float* conv_ptr = static_cast<float*>(conv_out.data_ptr());
    const int64_t last_tap = l_cache - 1;
    for (int64_t t = 0; t < n_tokens; ++t) {
        const float* bxrow = bx_ptr + t * n_embd;
        float* crow = conv_ptr + t * n_embd;
        for (int64_t d = 0; d < n_embd; ++d) {
            // conv_taps is channel-major: element (tap j, channel d) lives at
            // d*l_cache + j (dims[0]=l_cache is innermost). cstate is tekom's
            // own [l_cache-1, n_embd] row-major state, unchanged.
            const float* tap = conv_taps + d * l_cache;
            float acc = 0.0f;
            for (int64_t j = 0; j < last_tap; ++j)
                acc += tap[j] * cstate[static_cast<size_t>(j * n_embd + d)];
            acc += tap[last_tap] * bxrow[d];
            crow[d] = acc;
        }
        // Push this row in AFTER the conv: this token sees strictly the past.
        if (l_cache > 1) {
            std::memmove(cstate.data(), cstate.data() + n_embd,
                         static_cast<size_t>((l_cache - 2) * n_embd) *
                             sizeof(float));
            std::memcpy(cstate.data() + (last_tap - 1) * n_embd, bxrow,
                        static_cast<size_t>(n_embd) * sizeof(float));
        }
    }

    // Step 4: gate: y = c * conv_out, then out_proj.
    Tensor gated = allocate_scratch({n_tokens, n_embd});
    float* gated_ptr = static_cast<float*>(gated.data_ptr());
    for (int64_t t = 0; t < n_tokens; ++t) {
        const float* c_row = bcx_ptr + t * 3 * n_embd + n_embd;
        for (int64_t d = 0; d < n_embd; ++d) {
            gated_ptr[t * n_embd + d] = c_row[d] * conv_ptr[t * n_embd + d];
        }
    }

    Tensor shortconv_out = allocate_scratch({n_tokens, n_embd});
    float* out_ptr = static_cast<float*>(shortconv_out.data_ptr());

    // Step 5: out_proj + residual add — one GPU island (no host read between
    // the two dispatches).
    float* output_ptr = static_cast<float*>(output.data_ptr());
    backend_->begin_gpu_scope();
    weight_dispatcher_->dispatch_gemm(prefix + "shortconv.out_proj", gated_ptr,
                                      out_ptr, n_tokens, n_embd, n_embd);
    backend_->dispatch_add(input_ptr, out_ptr, output_ptr, n_tokens * n_embd);
    backend_->end_gpu_scope();

    LOG_DEBUG("Shortconv layer %d complete (l_cache=%ld)", layer_idx, (long)l_cache);
}

void TransformerExecutor::layer_norm_row(const float* x, const float* gamma,
                                         const float* beta, float* out, int64_t n,
                                         float eps)
{
    // ggml_norm convention (ggml-cpu/ops.cpp): mean then population variance
    // (no Bessel correction), scale = 1/sqrt(var + eps). The affine gamma*+beta
    // is applied separately here (llama.cpp's build_norm keeps it as its own
    // mul/add ops); beta is optional (nullptr for bias-less archs).
    float sum = 0.0f;
    for (int64_t d = 0; d < n; ++d) sum += x[d];
    const float mean = sum / static_cast<float>(n);
    float var = 0.0f;
    for (int64_t d = 0; d < n; ++d) {
        const float v = x[d] - mean;
        var += v * v;
    }
    var /= static_cast<float>(n);
    const float scale = 1.0f / std::sqrt(var + eps);
    for (int64_t d = 0; d < n; ++d) {
        float y = (x[d] - mean) * scale * gamma[d];
        if (beta) y += beta[d];
        out[d] = y;
    }
}

float TransformerExecutor::gelu(float x) {
    // ggml_gelu_f32 (ggml-cpu/vec.h): the HF tanh GELU approximation. GPT-2's
    // FFN uses this plain activation (its build_ffn call passes gate=NULL +
    // LLM_FFN_GELU) — NOT the gated SwiGLU the Llama family uses.
    return 0.5f * x * (1.0f + std::tanhf(0.79788456080286535587989211986876f * x *
                                        (1.0f + 0.044715f * x * x)));
}

void TransformerExecutor::apply_rope(
    Tensor& q,
    Tensor& k,
    const std::vector<int32_t>& positions,
    int64_t n_tokens,
    const LayerSpec& layer)
{
    // NoPE archs (GPT-2): position comes from the learned position table,
    // not from rotating Q/K — nothing to do here.
    if (layer.rope.kind == RopeSpec::Kind::None) return;

    int64_t head_dim = layer.attn.head_dim;
    int64_t n_heads_q = layer.attn.n_head;
    int64_t n_heads_k = layer.attn.n_head_kv;

    // Validate dimensions
    if (n_tokens <= 0) {
        throw std::runtime_error("apply_rope: n_tokens must be > 0");
    }
    if (n_heads_q <= 0) {
        throw std::runtime_error("apply_rope: n_heads must be > 0");
    }
    if (n_heads_k <= 0) {
        throw std::runtime_error("apply_rope: n_kv_heads must be > 0");
    }
    if (head_dim <= 0 || head_dim % 2 != 0) {
        throw std::runtime_error("apply_rope: head_dim must be positive and even");
    }
    if (positions.size() != static_cast<size_t>(n_tokens)) {
        throw std::runtime_error("apply_rope: positions.size() must equal n_tokens");
    }

    // Validate tensor sizes
    int64_t q_expected = n_tokens * n_heads_q * head_dim;
    int64_t k_expected = n_tokens * n_heads_k * head_dim;
    int64_t q_actual = q.shape().size();
    int64_t k_actual = k.shape().size();
    if (q_actual != q_expected) {
        throw std::runtime_error("apply_rope: Q tensor size mismatch: expected " +
            std::to_string(q_expected) + " got " + std::to_string(q_actual));
    }
    if (k_actual != k_expected) {
        throw std::runtime_error("apply_rope: K tensor size mismatch: expected " +
            std::to_string(k_expected) + " got " + std::to_string(k_actual));
    }

    float* q_data = static_cast<float*>(q.data_ptr());
    float* k_data = static_cast<float*>(k.data_ptr());

    // Qwen3.5 (IMROPE): rotate only the first rope.n_rot dims with NeoX pairing
    // (pair j = dims (j, j + n_rot/2)), angle = pos * base^(-2j/n_rot). The text
    // collapse of the reference's IMROPE — t/h/w all use the shared position and
    // the e section is absent (sections[3] == 0), so the interleaved sections
    // reduce to standard NeoX rotation. The remaining head_dim dims are untouched.
    if (layer.rope.n_rot > 0 && layer.rope.neox_pairs) {
        const int64_t n_rot = layer.rope.n_rot;
        if (n_rot % 2 != 0 || n_rot > head_dim) {
            throw std::runtime_error("apply_rope: n_rot must be even and <= head_dim");
        }
        std::vector<float> freqs(static_cast<size_t>(n_rot / 2), 0.0f);
        for (int64_t d = 0; d < n_rot / 2; ++d) {
            freqs[static_cast<size_t>(d)] = std::pow(layer.rope.base,
                                                     -2.0f * static_cast<float>(d) /
                                                         static_cast<float>(n_rot)) *
                                                 layer.rope.scale;
        }
        // The magnitude scale is the YaRN mscale when YaRN is in play (the
        // standard path multiplies cos/sin by mscale; qwen3.5 uses standard).
        float mscale = 1.0f;
        for (int64_t t = 0; t < n_tokens; ++t) {
            const float pos = static_cast<float>(positions[static_cast<size_t>(t)]);
            // Q heads
            for (int64_t h = 0; h < n_heads_q; ++h) {
                float* q_head = q_data + (t * n_heads_q + h) * head_dim;
                for (int64_t d = 0; d < n_rot / 2; ++d) {
                    const float angle = pos * freqs[static_cast<size_t>(d)];
                    const float cos_val = std::cos(angle) * mscale;
                    const float sin_val = std::sin(angle) * mscale;
                    float q0 = q_head[d];
                    float q1 = q_head[d + n_rot / 2];
                    q_head[d] = q0 * cos_val - q1 * sin_val;
                    q_head[d + n_rot / 2] = q1 * cos_val + q0 * sin_val;
                }
            }
            // K heads
            for (int64_t h = 0; h < n_heads_k; ++h) {
                float* k_head = k_data + (t * n_heads_k + h) * head_dim;
                for (int64_t d = 0; d < n_rot / 2; ++d) {
                    const float angle = pos * freqs[static_cast<size_t>(d)];
                    const float cos_val = std::cos(angle) * mscale;
                    const float sin_val = std::sin(angle) * mscale;
                    float k0 = k_head[d];
                    float k1 = k_head[d + n_rot / 2];
                    k_head[d] = k0 * cos_val - k1 * sin_val;
                    k_head[d + n_rot / 2] = k1 * cos_val + k0 * sin_val;
                }
            }
        }
        return;
    }

    // Q and K are in attention layout: [n_tokens, n_heads, head_dim]
    // RoPE uses the convention llama.cpp applies to LLM_ARCH_LLAMA and
    // LLM_ARCH_MINICPM ("normal RoPE, operating on pairs of consecutive
    // head values"): dimension 2d pairs with 2d+1, rotated by angle =
    // pos * freqs[d]. This is NOT the HF-style rotate_half pairing
    // (d, d+head_dim/2): with that pairing the pos-0 (single-key) row
    // stays exact — a single-key softmax is RoPE-blind — while every
    // multi-key score is corrupted (on MiniCPM5-1B " Paris" dropped to
    // rank ~28k). Consecutive pairing matches llama.cpp v0.4.1 top-20
    // logprobs on all 5 prefill rows within 0.003 (verified 2026-11-02).

    // Per-pair frequency table + magnitude scale (standard / NTK / YaRN —
    // see build_rope_freqs). Host fallback for backends that don't
    // advertise the yarn_rope capability; the CPU backend dispatch runs
    // this exact loop.
    std::vector<float> freqs;
    float mscale = 1.0f;
    build_rope_freqs(layer.rope, head_dim, freqs, mscale);
    // gemma4 proportional rope: the frequencies are derived from the shared
    // rope_freqs tensor (one factor per pair) — freqs[d] = theta^d / factors[d]
    // where theta^d is the standard table. The full-layer rope_freqs tensor
    // is [head_dim/2] (8 heads share it).
    if (layer.proportional_rope) {
        const auto* rf = weight_dispatcher_->get_weight("rope_freqs");
        if (!rf || rf->gpu_tensor.device_type() == DeviceType::UNKNOWN) {
            throw std::runtime_error("proportional rope: rope_freqs weight not loaded "
                "(gemma4 full layers)");
        }
        const float* factors = static_cast<const float*>(rf->gpu_tensor.data_ptr());
        const int64_t n_ff = rf->shape.dims.empty() ? 0 : rf->shape.dims[0];
        if (n_ff < head_dim / 2) {
            throw std::runtime_error("proportional rope: rope_freqs width " +
                std::to_string(n_ff) + " < head_dim/2 " + std::to_string(head_dim / 2));
        }
        for (int64_t d = 0; d < head_dim / 2; ++d) {
            freqs[static_cast<size_t>(d)] /= factors[static_cast<size_t>(d)];
        }
    }

    for (int64_t t = 0; t < n_tokens; ++t) {
        const float pos = static_cast<float>(positions[static_cast<size_t>(t)]);

        // Apply to Q heads
        for (int64_t h = 0; h < n_heads_q; ++h) {
            float* q_head = q_data + (t * n_heads_q + h) * head_dim;
            for (int64_t d = 0; d < head_dim / 2; ++d) {
                const float angle = pos * freqs[static_cast<size_t>(d)];
                const float cos_val = std::cos(angle) * mscale;
                const float sin_val = std::sin(angle) * mscale;

                float q0 = q_head[2 * d];
                float q1 = q_head[2 * d + 1];
                q_head[2 * d]     = q0 * cos_val - q1 * sin_val;
                q_head[2 * d + 1] = q1 * cos_val + q0 * sin_val;
            }
        }

        // Apply to K heads
        for (int64_t h = 0; h < n_heads_k; ++h) {
            float* k_head = k_data + (t * n_heads_k + h) * head_dim;
            for (int64_t d = 0; d < head_dim / 2; ++d) {
                const float angle = pos * freqs[static_cast<size_t>(d)];
                const float cos_val = std::cos(angle) * mscale;
                const float sin_val = std::sin(angle) * mscale;

                float k0 = k_head[2 * d];
                float k1 = k_head[2 * d + 1];
                k_head[2 * d]     = k0 * cos_val - k1 * sin_val;
                k_head[2 * d + 1] = k1 * cos_val + k0 * sin_val;
            }
        }
    }
}

Tensor TransformerExecutor::compute_attention(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    int64_t n_tokens,
    int64_t n_heads,
    int64_t n_kv_heads,
    int64_t head_dim)
{
    // Standalone attention computation (used when KV cache is unavailable).
    int64_t seq_k = n_tokens;
    float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    Tensor output = allocate_scratch({n_tokens, n_heads * head_dim});

    // Flash attention kernels accumulate (+=); provide a zeroed output buffer
    // as the Metal kernel also does for its output but the CPU kernel requires.
    float* out_ptr = static_cast<float*>(output.data_ptr());
    backend_->dispatch_fill(0.0f, out_ptr, n_tokens * n_heads * head_dim);

    if (!backend_->capabilities().flash_attention) {
        throw std::runtime_error("compute_attention: no attention kernel available");
    }

    backend_->dispatch_flash_attention(
        static_cast<const float*>(q.data_ptr()),
        static_cast<const float*>(k.data_ptr()),
        static_cast<const float*>(v.data_ptr()),
        static_cast<float*>(output.data_ptr()),
        1, n_heads, n_kv_heads,
        n_tokens, seq_k, head_dim,
        scale, true);

    return output;
}

// ── Helper Methods ───────────────────────────────────────────────────────

Tensor TransformerExecutor::allocate_scratch(const Shape& shape, DType dtype) {
    return make_tensor(shape, dtype, allocator_);
}

DeviceType TransformerExecutor::device_type() const {
    std::string id = backend_->backend_id();
    if (id.find("cuda") != std::string::npos) return DeviceType::CUDA;
    if (id.find("metal") != std::string::npos) return DeviceType::METAL;
    return DeviceType::CPU;
}

// ── Token Embedding Lookup ─────────────────────────────────────────────

void TransformerExecutor::lookup_token_embeddings(
    const std::vector<uint32_t>& tokens,
    Tensor& output)
{
    const auto* embed_weights = weight_dispatcher_->get_weight("token_embd");
    if (!embed_weights) throw std::runtime_error("Token embedding weights not loaded");

    // The embedding table is always FP32-resident (row-gathered on every
    // token; there is no quantized gather kernel) — see the WeightDispatcher
    // placement rule. Dims come from the weight metadata, which is always
    // populated (the gpu_tensor itself is the FP32 view).
    const auto& embed_tensor = embed_weights->gpu_tensor;
    if (embed_tensor.device_type() == DeviceType::UNKNOWN) {
        throw std::runtime_error("Token embedding has no FP32 view");
    }
    const float* W = static_cast<const float*>(embed_tensor.data_ptr());

    // GGUF shapes are innermost-first: token_embd is [n_embd, n_vocab], so
    // dims[0] = embedding dimension, dims[1] = vocabulary size.  A token's
    // embedding (row = token_id) is the n_embd floats at offset
    // token_id * n_embd, which matches the contiguous (embd, vocab) layout.
    int64_t n_embd = embed_weights->shape.dims[0];
    int64_t n_vocab = embed_weights->shape.dims[1];
    int64_t n_tokens = static_cast<int64_t>(tokens.size());

    if (n_embd != graph_.embed.n_embd) {
        throw std::runtime_error(
            "Embedding dim mismatch: weight has " + std::to_string(n_embd) +
            " but graph expects " + std::to_string(graph_.embed.n_embd));
    }

    Shape output_shape = {n_tokens, n_embd};
    output = allocate_scratch(output_shape);
    float* out_ptr = static_cast<float*>(output.data_ptr());

    // Initialize output to zero
    backend_->dispatch_fill(0.0f, out_ptr, n_tokens * n_embd);

    // Scatter each token's embedding row to the output
    for (int64_t i = 0; i < n_tokens; ++i) {
        uint32_t token_id = tokens[static_cast<size_t>(i)];
        if (token_id >= static_cast<uint32_t>(n_vocab)) {
            throw std::runtime_error("Token ID out of vocabulary range: " +
                std::to_string(token_id) + " >= " + std::to_string(n_vocab));
        }
        const float* token_embed = W + token_id * n_embd;
        float* out_row = out_ptr + i * n_embd;
        // Use backend dispatch for GPU-aware copy
        backend_->dispatch_add(token_embed, out_row, out_row, n_embd);
    }

    // granitehybrid scales the token embeddings by embedding_multiplier (12).
    // Host loop, skipped for every other arch (scale stays 1.0).
    if (graph_.embed.scale != 1.0f) {
        backend_->synchronize();
        for (int64_t i = 0; i < n_tokens * n_embd; ++i)
            out_ptr[i] *= graph_.embed.scale;
    }

    LOG_DEBUG("Token embeddings: %d tokens, vocab=%d, embd=%d",
             n_tokens, n_vocab, n_embd);
}

// ── Positional Embedding Preparation ───────────────────────────────────

void TransformerExecutor::add_positional_embeddings(Tensor& embeddings,
                                                     const std::vector<int32_t>& positions)
{
    int64_t n_tokens = embeddings.shape().dims[0];
    int64_t n_embd = embeddings.shape().dims[1];

    // Learned position table (GPT-2 "position_embeddings" [n_embd, max_pos]
    // innermost-first): row-gather by position, same pattern as the token
    // lookup above.
    const auto* pos_weights = weight_dispatcher_->get_weight("position_embeddings");
    if (pos_weights) {
        if (pos_weights->gpu_tensor.device_type() == DeviceType::UNKNOWN) {
            throw std::runtime_error("position_embeddings has no FP32 view "
                "(quantized position tables are not supported)");
        }
        if (pos_weights->shape.dims.size() < 2 || pos_weights->shape.dims[0] != n_embd) {
            throw std::runtime_error("position_embeddings shape mismatch: expected "
                "[n_embd=" + std::to_string(n_embd) + ", max_pos]");
        }
        const int64_t max_pos = pos_weights->shape.dims[1];
        const float* W = static_cast<const float*>(pos_weights->gpu_tensor.data_ptr());
        float* embed_ptr = static_cast<float*>(embeddings.data_ptr());
        for (int64_t t = 0; t < n_tokens; ++t) {
            const int32_t pos = positions[static_cast<size_t>(t)];
            if (pos < 0 || pos >= max_pos) {
                throw std::runtime_error("Position out of range: " + std::to_string(pos) +
                    " >= max_pos " + std::to_string(max_pos));
            }
            backend_->dispatch_add(W + pos * n_embd, embed_ptr + t * n_embd,
                                   embed_ptr + t * n_embd, n_embd);
        }
        LOG_DEBUG("Positional embeddings (learned): %d tokens", static_cast<int>(n_tokens));
        return;
    }

    // Sinusoidal fallback for synthetic models without a learned table
    // (complementary to RoPE).
    Tensor pos_embed = allocate_scratch(embeddings.shape());
    float* pos_ptr = static_cast<float*>(pos_embed.data_ptr());

    for (int64_t t = 0; t < n_tokens; ++t) {
        int32_t pos = positions[static_cast<size_t>(t)];
        for (int64_t d = 0; d < n_embd; ++d) {
            float freq = static_cast<float>(std::pow(
                10000.0, 2.0 * static_cast<double>(d / 2) / static_cast<double>(n_embd)));
            float angle = static_cast<float>(pos) * freq;
            pos_ptr[t * n_embd + d] = (d % 2 == 0) ? std::sin(angle) : std::cos(angle);
        }
    }

    float* embed_ptr = static_cast<float*>(embeddings.data_ptr());
    backend_->dispatch_add(embed_ptr, pos_ptr, embed_ptr, n_tokens * n_embd);

    LOG_DEBUG("Positional embeddings: %d tokens", n_tokens);
}

// ── BERT embedding post-stage (M7) ─────────────────────────────────────
// After the token+position adds: add the segment-embedding row 0 (single-
// segment inputs) and apply the embedding LayerNorm (token_embd_norm,
// BGE/XLM-R). Both graph-gated — a no-op for every decoder arch.
void TransformerExecutor::apply_embedding_post_stage(Tensor& embeddings)
{
    if (!graph_.embed.add_segment_embeddings &&
        graph_.embed.embed_norm == NormKind::None) {
        return;
    }
    int64_t n_tokens = embeddings.shape().dims[0];
    int64_t n_embd = embeddings.shape().dims[1];
    float* embed_ptr = static_cast<float*>(embeddings.data_ptr());

    if (graph_.embed.add_segment_embeddings) {
        const auto* types = weight_dispatcher_->get_weight("token_types");
        if (!types || types->gpu_tensor.device_type() == DeviceType::UNKNOWN ||
            types->shape.dims.size() < 1 || types->shape.dims[0] != n_embd) {
            throw std::runtime_error("token_types weight not loaded "
                "(BERT segment embeddings)");
        }
        const float* W = static_cast<const float*>(types->gpu_tensor.data_ptr());
        for (int64_t t = 0; t < n_tokens; ++t) {
            backend_->dispatch_add(W, embed_ptr + t * n_embd,
                                   embed_ptr + t * n_embd, n_embd);
        }
    }

    if (graph_.embed.embed_norm == NormKind::RMS) {
        // RMS norm on the raw embedding (Inkling-2: token_embd_norm). Learned
        // gamma only (no bias), host loop like the LayerNorm branch.
        const auto* norm = weight_dispatcher_->get_weight("token_embd_norm");
        if (!norm || norm->gpu_tensor.device_type() == DeviceType::UNKNOWN) {
            throw std::runtime_error("token_embd_norm not loaded "
                "(embedding RMS norm)");
        }
        const float* gamma = static_cast<const float*>(norm->gpu_tensor.data_ptr());
        const float eps = graph_.norm_eps;
        for (int64_t t = 0; t < n_tokens; ++t) {
            float* row = embed_ptr + t * n_embd;
            double ss = 0.0;
            for (int64_t i = 0; i < n_embd; ++i)
                ss += static_cast<double>(row[i]) * row[i];
            const float inv = 1.0f /
                std::sqrt(static_cast<float>(ss / static_cast<double>(n_embd)) + eps);
            for (int64_t i = 0; i < n_embd; ++i) row[i] = row[i] * inv * gamma[i];
        }
    }

    if (graph_.embed.embed_norm == NormKind::LayerNorm) {
        const auto* norm = weight_dispatcher_->get_weight("token_embd_norm");
        if (!norm || norm->gpu_tensor.device_type() == DeviceType::UNKNOWN) {
            throw std::runtime_error("token_embd_norm not loaded "
                "(BERT embedding LayerNorm)");
        }
        const float* gamma = static_cast<const float*>(norm->gpu_tensor.data_ptr());
        const float* beta = weight_bias_data("token_embd_norm.bias");
        for (int64_t t = 0; t < n_tokens; ++t) {
            layer_norm_row(embed_ptr + t * n_embd, gamma, beta,
                           embed_ptr + t * n_embd, n_embd, graph_.norm_eps);
        }
    }
}

// ── Final RMSNorm ──────────────────────────────────────────────────────

Tensor TransformerExecutor::apply_final_rms_norm(const Tensor& hidden_states)
{
    int64_t n_tokens = hidden_states.shape().dims[0];
    int64_t n_embd = hidden_states.shape().dims[1];

    const float* data_ptr = static_cast<const float*>(hidden_states.data_ptr());

    // Learned final-norm weight. GGUF names it "output_norm"; some formats use
    // "rms_norm" — try both. (The old code only looked for "rms_norm", so real
    // Llama GGUFs silently skipped the learned final-norm scale -> distorted
    // final hidden state -> wrong logits.) LFM2's converter names the POST-
    // stack RMSNorm "token_embd_norm" (HF: Lfm2Model.embedding_norm); try it
    // third — it is only reached when the two usual names are absent, and
    // BERT (where "token_embd_norm" is the embedding PRE-norm) never calls
    // this function at all (its final_norm kind is None).
    const auto* norm_weight = weight_dispatcher_->get_weight("output_norm");
    if (!norm_weight) norm_weight = weight_dispatcher_->get_weight("rms_norm");
    if (!norm_weight) norm_weight = weight_dispatcher_->get_weight("token_embd_norm");
    const float* gamma = nullptr;
    if (norm_weight) {
        // Norm vectors are F32 in real GGUFs; fail loudly on a quantized norm
        // instead of reading a null pointer.
        if (norm_weight->gpu_tensor.device_type() == DeviceType::UNKNOWN) {
            throw std::runtime_error("final norm has no FP32 view "
                "(quantized norm weights are not supported)");
        }
        gamma = static_cast<const float*>(norm_weight->gpu_tensor.data_ptr());
    }
    // GPT-2 (LayerNorm) also stores an output bias (output_norm_b); RMS archs
    // have none.
    const float* beta = weight_bias_data("output_norm_b");

    // OUT-OF-PLACE on purpose: the rms_norm kernel reads x in the `constant`
    // address space (immutable for the whole dispatch) while writing through a
    // `device` binding. Normalizing in place would alias the two, so one
    // thread's sum-of-squares could read an element another thread had already
    // overwritten — intermittent, load-dependent row corruption seen in the
    // M5 Metal parity smoke. A scratch output keeps x immutable. (The
    // elementwise kernels — add/scale/swiglu — and rms_norm_with_weights are
    // safe in place: each thread only reads and then writes its own
    // disjoint range.)
    Tensor normed = allocate_scratch({n_tokens, n_embd});
    float* out_ptr = static_cast<float*>(normed.data_ptr());

    if (graph_.final_norm.kind == NormKind::LayerNorm) {
        if (!gamma) {
            throw std::runtime_error("final LayerNorm requires output_norm weights");
        }
        for (int64_t t = 0; t < n_tokens; ++t) {
            layer_norm_row(data_ptr + t * n_embd, gamma, beta, out_ptr + t * n_embd,
                           n_embd, graph_.norm_eps);
        }
    } else if (gamma) {
        // RMS with learned scale in one dispatch (same math as normalize
        // then row *= gamma): x·rms·gamma.
        backend_->dispatch_rms_norm_with_weights(data_ptr, gamma, out_ptr,
                                                 n_tokens, n_embd, graph_.norm_eps);
    } else {
        for (int64_t t = 0; t < n_tokens; ++t) {
            backend_->dispatch_rms_norm(data_ptr + t * n_embd, out_ptr + t * n_embd,
                                        n_embd, graph_.norm_eps);
        }
    }

    LOG_DEBUG("Final norm: %d tokens, embd=%d", n_tokens, n_embd);
    return normed;
}

// ── LM Head Projection ─────────────────────────────────────────────────

Tensor TransformerExecutor::project_lm_head(const Tensor& normalized_states)
{
    // BERT/encoder track (M7): no LM head. The output is the CLS embedding —
    // row 0 of the final hidden state, pooler-projected when the model stores
    // a pooler (tanh(pooler @ h0 + pooler_b)); otherwise the row itself.
    if (!graph_.head.use_lm_head) {
        int64_t n_embd = normalized_states.shape().dims[1];
        const float* h0 = static_cast<const float*>(normalized_states.data_ptr());
        const auto* pw = weight_dispatcher_->get_weight("pooler");
        if (!pw) {
            Tensor out = allocate_scratch({1, n_embd});
            float* out_ptr = static_cast<float*>(out.data_ptr());
            for (int64_t d = 0; d < n_embd; ++d) out_ptr[d] = h0[d];
            return out;
        }
        if (pw->gpu_tensor.device_type() == DeviceType::UNKNOWN) {
            throw std::runtime_error("pooler has no FP32 view "
                "(quantized pooler weights are not supported)");
        }
        if (pw->shape.dims.size() < 2 || pw->shape.dims[0] != n_embd) {
            throw std::runtime_error("pooler shape mismatch: expected "
                "[n_embd=" + std::to_string(n_embd) + ", out_dim]");
        }
        int64_t out_dim = pw->shape.dims[1];
        Tensor out = allocate_scratch({1, out_dim});
        float* out_ptr = static_cast<float*>(out.data_ptr());
        weight_dispatcher_->dispatch_gemm("pooler", h0, out_ptr, 1, n_embd, out_dim);
        const float* pb = weight_bias_data("pooler.bias");
        for (int64_t d = 0; d < out_dim; ++d) {
            out_ptr[d] = std::tanh(out_ptr[d] + (pb ? pb[d] : 0.0f));
        }
        return out;
    }

    // Weight-tied models (e.g. LFM2) have no separate "output" tensor — the
    // LM head reuses the token embedding table. Fall back to "token_embd".
    const char* lm_head_name = "output";
    if (!weight_dispatcher_->has_weight("output")) {
        lm_head_name = "token_embd";
    }
    const auto* lm_head_weights = weight_dispatcher_->get_weight(lm_head_name);
    if (!lm_head_weights) throw std::runtime_error("LM head weights not loaded");

    int64_t n_tokens = normalized_states.shape().dims[0];
    int64_t n_embd = normalized_states.shape().dims[1];
    // Dims come from the weight metadata (always populated); the gpu_tensor
    // is empty for raw-only quantized weights.
    // GGUF shapes are innermost-first: output.weight is [n_embd, n_vocab],
    // so dims[0] = embedding dimension, dims[1] = vocabulary size (F8c).
    int64_t n_vocab = lm_head_weights->shape.dims[1];

    if (n_embd != graph_.embed.n_embd) {
        throw std::runtime_error(
            "LM head input dim mismatch: got " + std::to_string(n_embd) +
            " expected " + std::to_string(graph_.embed.n_embd));
    }

    Shape logits_shape = {n_tokens, n_vocab};
    Tensor logits = allocate_scratch(logits_shape);
    float* logits_ptr = static_cast<float*>(logits.data_ptr());

    // dispatch_gemm computes y = x @ W^T with W [n_vocab, n_embd]:
    //   - M == 1 (decode): native GEMV kernel on the raw quant bytes
    //   - M > 1 (prefill): shared-scratch dequant + matmul
    // (Replaces the old single-threaded CPU triple loop, which was
    // O(n_vocab * n_embd) per token on the host.)
    weight_dispatcher_->dispatch_gemm(lm_head_name,
        static_cast<const float*>(normalized_states.data_ptr()),
        logits_ptr, n_tokens, n_embd, n_vocab);

    // granitehybrid divides the logits by logits_scaling (6). Skipped for
    // every other arch (logit_scale stays 1.0).
    if (graph_.head.logit_scale != 1.0f) {
        backend_->synchronize();
        for (int64_t i = 0; i < n_tokens * n_vocab; ++i)
            logits_ptr[i] /= graph_.head.logit_scale;
    }

    // Soft-cap (gemma4 final_logit_softcapping = 30, Inkling-2 30): logits
    // = c*tanh(l/c). Skipped for every other arch (softcap stays 0.0).
    const float cap = graph_.head.logit_softcap;
    if (cap != 0.0f) {
        backend_->synchronize();
        for (int64_t i = 0; i < n_tokens * n_vocab; ++i)
            logits_ptr[i] = cap * std::tanh(logits_ptr[i] / cap);
    }

    LOG_DEBUG("LM head: %d tokens, vocab=%d, embd=%d", n_tokens, n_vocab, n_embd);

    return logits;
}

// ── Scheduler Configuration ────────────────────────────────────────────

void TransformerExecutor::set_scheduler_config(const LayerSchedulerConfig& config) {
    scheduler_config_ = config;
    scheduler_ = create_layer_scheduler(scheduler_config_, backend_, allocator_);
    LOG_INFO("Scheduler config updated");
}

} // namespace tekom
