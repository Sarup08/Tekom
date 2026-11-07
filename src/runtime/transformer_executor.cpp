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
    const TransformerExecutorConfig& config,
    IBackend* backend,
    std::shared_ptr<IMemoryAllocator> allocator)
    : config_(config),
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
    scheduler_config_.n_embd = config_.n_embd;

    scheduler_ = create_layer_scheduler(scheduler_config_, backend_, allocator_);

    LOG_INFO("TransformerExecutor initialized for device: %s", backend_->backend_id().c_str());
    LOG_INFO("Config: n_layer=%d, n_embd=%d, n_head=%d, n_head_kv=%d, n_ff=%d, n_vocab=%d, ctx_size=%d",
             config_.n_layer, config_.n_embd, config_.n_head, config_.n_head_kv,
             config_.n_ff, config_.n_vocab, config_.ctx_size);
}

TransformerExecutor::~TransformerExecutor() {
    if (weight_dispatcher_) weight_dispatcher_->unload_weights();
    reset_kv_cache();
}

// ── Execution Modes ──────────────────────────────────────────────────────

Tensor TransformerExecutor::prefill(const llama_batch& batch) {
    if (batch.n_tokens == 0) throw std::runtime_error("Prefill batch is empty");

    LOG_INFO("Prefill: %d tokens", batch.n_tokens);

    Tensor embeddings = allocate_scratch({batch.n_tokens, config_.n_embd});
    lookup_token_embeddings(batch.tokens, embeddings);
    if (config_.add_positional_embeddings) {
        add_positional_embeddings(embeddings, batch.positions);
    }

    current_positions_ = batch.positions;
    Tensor hidden_states = embeddings;
    for (int32_t layer_idx = 0; layer_idx < config_.n_layer; ++layer_idx) {
        execute_layer(layer_idx, hidden_states, hidden_states);
    }
    current_positions_.clear();

    apply_final_rms_norm(hidden_states);
    Tensor logits = project_lm_head(hidden_states);

    LOG_INFO("Prefill complete. Logits: [%d, %d]", batch.n_tokens, config_.n_vocab);
    return logits;
}

Tensor TransformerExecutor::decode(const llama_batch& batch) {
    if (batch.n_tokens != 1) throw std::runtime_error("Decode requires exactly 1 token");

    LOG_INFO("Decode: token %d at position %d", batch.tokens[0], batch.positions[0]);

    Tensor embeddings = allocate_scratch({1, config_.n_embd});
    lookup_token_embeddings(batch.tokens, embeddings);
    if (config_.add_positional_embeddings) {
        add_positional_embeddings(embeddings, batch.positions);
    }

    LOG_INFO("Decode: about to execute layers");

    current_positions_ = batch.positions;
    Tensor hidden_states = embeddings;
    for (int32_t layer_idx = 0; layer_idx < config_.n_layer; ++layer_idx) {
        LOG_INFO("Decode: executing layer %d", layer_idx);
        try {
            execute_layer(layer_idx, hidden_states, hidden_states);
        } catch (const std::exception& e) {
            LOG_ERROR("ERROR in layer %d: %s", layer_idx, e.what());
            throw;
        }
    }
    current_positions_.clear();

    apply_final_rms_norm(hidden_states);
    Tensor logits = project_lm_head(hidden_states);

    LOG_INFO("Decode complete. Logits: [1, %d]", config_.n_vocab);
    return logits;
}

std::vector<uint32_t> TransformerExecutor::complete(
    const std::vector<uint32_t>& prompt_tokens,
    int32_t n_predict,
    const llama_sampling_params& params)
{
    std::vector<uint32_t> generated;

    llama_batch prompt_batch = llama_batch::init(prompt_tokens.size(), 1);
    for (size_t i = 0; i < prompt_tokens.size(); ++i) {
        prompt_batch.add_token(prompt_tokens[i], static_cast<int32_t>(i), 0, true);
    }
    Tensor logits = prefill(prompt_batch);

    for (int32_t i = 0; i < n_predict; ++i) {
        auto* logits_ptr = static_cast<float*>(logits.data_ptr());
        int32_t next_token = 0;
        float max_logit = -1e30f;
        for (int32_t j = 0; j < config_.n_vocab; ++j) {
            if (logits_ptr[j] > max_logit) {
                max_logit = logits_ptr[j];
                next_token = j;
            }
        }
        generated.push_back(next_token);

        llama_batch decode_batch = llama_batch::init(1, 1);
        decode_batch.add_token(next_token,
            static_cast<int32_t>(prompt_tokens.size() + i), 0, true);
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

void TransformerExecutor::load_weights(const llama_model& model) {
    LOG_INFO("Loading weights via WeightDispatcher...");
    weight_dispatcher_->load_weights(model);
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
    LOG_INFO("Sync completed");
}

// ── KV Cache Management ──────────────────────────────────────────────────

void TransformerExecutor::init_kv_cache(int32_t ctx_size) {
    if (kv_cache_initialized_) reset_kv_cache();

    LOG_INFO("Initializing KV cache: ctx_size=%d", ctx_size);
    kv_cache_owner_ = std::make_unique<llama_kv_cache_view>(
        config_.n_layer, config_.n_head_kv, config_.head_dim, ctx_size, config_.block_size);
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
    // config_.n_embd unconditionally over-reads K/V when n_kv_heads*head_dim <
    // n_embd (GQA), corrupting adjacent memory and segfaulting. (F12)
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t h = 0; h < n_heads; ++h) {
            const float* src = in + t * stride + h * head_dim;
            float* dst = out + (t * n_heads + h) * head_dim;
            std::memcpy(dst, src, head_dim * sizeof(float));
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
            std::memcpy(dst, src, head_dim * sizeof(float));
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
    bool shortconv = is_shortconv_layer(layer_idx);
    auto run = [this, layer_idx, shortconv, &input, &output]() {
        if (shortconv) execute_shortconv(layer_idx, input, output);
        else            execute_attention(layer_idx, input, output);
        execute_ffn(layer_idx, output, output);
    };

    DeviceType dev = device_type();
    if (dev == DeviceType::CPU) {
        run();
    } else if (scheduler_) {
        ExecutionPlan plan = build_gpu_layer_plan(layer_idx, input, output);
        scheduler_->execute(plan);
    } else {
        run();
    }

    LOG_INFO("Layer %d complete (%s)", layer_idx, shortconv ? "shortconv" : "attn");
}

bool TransformerExecutor::is_shortconv_layer(int32_t layer_idx) const {
    std::string prefix = "blk." + std::to_string(layer_idx) + ".";
    // A shortconv block stores shortconv.in_proj; an attention block stores attn_q.
    // (Both store attn_norm + the FFN weights, so those can't discriminate.)
    return weight_dispatcher_->get_weight(prefix + "shortconv.in_proj") != nullptr;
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
    const bool shortconv = is_shortconv_layer(layer_idx);
    layer_op.launch = [this, layer_idx, shortconv, &input, &output]() {
        if (shortconv) execute_shortconv(layer_idx, input, output);
        else            execute_attention(layer_idx, input, output);
        execute_ffn(layer_idx, output, output);
    };
    layer_op.id = plan.add_op(std::move(layer_op));
    return plan;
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

    std::string prefix = "blk." + std::to_string(layer_idx) + ".";

    const auto* attn_norm = weight_dispatcher_->get_weight(prefix + "attn_norm");
    const auto* q_proj = weight_dispatcher_->get_weight(prefix + "attn_q");
    const auto* k_proj = weight_dispatcher_->get_weight(prefix + "attn_k");
    const auto* v_proj = weight_dispatcher_->get_weight(prefix + "attn_v");
    const auto* o_proj = weight_dispatcher_->get_weight(prefix + "attn_output");

    if (!attn_norm || !q_proj || !k_proj || !v_proj || !o_proj) {
        throw std::runtime_error("Attention weights not loaded for layer " + std::to_string(layer_idx));
    }

    int64_t n_embd = config_.n_embd;
    int64_t n_heads = config_.n_head;
    int64_t n_kv_heads = config_.n_head_kv;
    int64_t head_dim = config_.head_dim;
    int64_t n_tokens = input.shape().dims[0];

    // The attention projection space (q_dim = n_heads*head_dim) may be WIDER than
    // n_embd: some archs (e.g. MiniCPM) use a head_dim with n_heads*head_dim !=
    // n_embd, so Q projects to q_dim and the O projection maps q_dim -> n_embd.
    // head_dim is derived from the O weight at context setup (not n_embd/n_head).
    int64_t q_dim = n_heads * head_dim;      // Q / attention-output width
    int64_t kv_dim = n_kv_heads * head_dim;  // K/V width (GQA: narrower than q_dim)
    if (n_kv_heads == 0 || head_dim <= 0) {
        throw std::runtime_error("Invalid attention dims: n_kv_heads=" +
            std::to_string(n_kv_heads) + " head_dim=" + std::to_string(head_dim));
    }
    // Fail loudly if the derived head_dim disagrees with the actual Q weight width
    // (q_proj weight is [n_embd, n_heads*head_dim] innermost-first -> dims[1]=q_dim).
    if (q_proj && q_proj->shape.dims.size() >= 2 && q_proj->shape.dims[1] != q_dim) {
        throw std::runtime_error("Q projection width mismatch: weight=" +
            std::to_string(q_proj->shape.dims[1]) + " != n_heads*head_dim=" + std::to_string(q_dim));
    }

    // Step 1: RMSNorm + QKV projection
    Tensor q_out = allocate_scratch({n_tokens, q_dim});
    Tensor k_out = allocate_scratch({n_tokens, kv_dim});
    Tensor v_out = allocate_scratch({n_tokens, kv_dim});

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
    // The RMSNormed input is identical for all three QKV projections (same
    // input_ptr and attn_norm_w), so normalize ONCE; the old code re-ran the
    // full n_tokens*n_embd RMSNorm per projection (3x the work, 3x scratch).
    Tensor normed = allocate_scratch({n_tokens, n_embd});
    float* normed_ptr = static_cast<float*>(normed.data_ptr());
    backend_->dispatch_rms_norm_with_weights(input_ptr, attn_norm_w, normed_ptr,
                                             n_tokens, n_embd);
    // Per-projection output width: Q is n_embd; K/V are n_kv_heads*head_dim for
    // GQA (e.g. Llama-2-7B: 16 q heads, 2 kv heads -> K/V width 256, not n_embd).
    // Passing n_embd for K/V over-reads the (n_embd, n_kv_heads*head_dim) weight
    // and produces NaN/out-of-bounds dequant. (F10: GQA K/V projection width.)
    for (const QkvProj& p : projs) {
        int64_t out_dim = (p.name == std::string("attn_q")) ? q_dim : kv_dim;
        // dispatch_gemm routes M==1 to the native GEMV kernel on raw bytes and
        // M>1 to dequant+matmul, and works for both FP32-resident and
        // quantized projection weights.
        weight_dispatcher_->dispatch_gemm(prefix + p.name, normed_ptr, p.out,
                                          n_tokens, n_embd, out_dim);
    }
    // Step 2: Reshape Q/K/V to attention layout [n_tokens, n_heads, head_dim]
    int64_t q_attn_elems = n_tokens * n_heads * head_dim;
    int64_t kv_attn_elems = n_tokens * n_kv_heads * head_dim;

    Tensor q_attn = allocate_scratch({q_attn_elems});
    Tensor k_attn = allocate_scratch({kv_attn_elems});
    Tensor v_attn = allocate_scratch({kv_attn_elems});

    embd_to_attention(q_ptr, static_cast<float*>(q_attn.data_ptr()), n_tokens, n_heads, head_dim, q_dim);
    embd_to_attention(k_ptr, static_cast<float*>(k_attn.data_ptr()), n_tokens, n_kv_heads, head_dim, kv_dim);
    embd_to_attention(v_ptr, static_cast<float*>(v_attn.data_ptr()), n_tokens, n_kv_heads, head_dim, kv_dim);
    // Step 2.5: Per-head QK RMSNorm (LFM2). Applied after the QKV projection and
    // before RoPE, over each 64-dim head. No-op for archs without attn_q_norm /
    // attn_k_norm weights (the standard transformer path).
    apply_qk_norm(layer_idx, q_attn, k_attn, n_tokens);
    // Step 3: Apply RoPE to Q and K in attention layout
    const std::vector<int32_t>& positions = current_positions_;
    apply_rope(q_attn, k_attn, positions, n_tokens);
    // Step 4: Store K/V in KV cache
    if (kv_cache_) {
        for (int64_t t = 0; t < n_tokens; ++t) {
            int32_t pos = positions[t];
            int32_t first_in_block = (pos / kv_cache_->block_size()) * kv_cache_->block_size();

            // Allocate the physical block when entering a new 16-token block;
            // share it across all tokens in that block.
            if (kv_cache_->block_table_entry(first_in_block) < 0) {
                int32_t new_block = kv_cache_->alloc_block();
                if (new_block < 0) {
                    throw std::runtime_error("KV cache full: cannot allocate block for position " + std::to_string(pos));
                }
                kv_cache_->set_block_table_entry(first_in_block, new_block);
                kv_cache_->set_block_offset(first_in_block, 0);
            }
            if (kv_cache_->block_table_entry(pos) < 0) {
                kv_cache_->set_block_table_entry(pos, kv_cache_->block_table_entry(first_in_block));
                kv_cache_->set_block_offset(pos, pos % kv_cache_->block_size());
            }

            // Write K and V for this token into THIS layer's cache slot.
            // execute_attention runs once per layer, so only layer_idx's slot
            // is valid here. (The old code looped over all layers and wrote
            // this layer's K/V into every slot; after a layer sweep every slot
            // held the last layer's K/V, so during decode each layer attended
            // to the wrong layer's cached K/V -> incoherent output.)
            float* k_cache = kv_cache_->key_ptr(pos, layer_idx);
            float* v_cache = kv_cache_->value_ptr(pos, layer_idx);
            if (!k_cache || !v_cache) {
                throw std::runtime_error("KV cache pointer is null for position " + std::to_string(pos) + " layer " + std::to_string(layer_idx));
            }
            // K/V are in attention layout: [n_tokens, n_kv_heads, head_dim]
            for (int32_t h = 0; h < config_.n_head_kv; ++h) {
                const float* k_head = static_cast<const float*>(k_attn.data_ptr()) + (t * config_.n_head_kv + h) * head_dim;
                const float* v_head = static_cast<const float*>(v_attn.data_ptr()) + (t * config_.n_head_kv + h) * head_dim;
                float* k_dst = k_cache + h * head_dim;
                float* v_dst = v_cache + h * head_dim;
                std::memcpy(k_dst, k_head, head_dim * sizeof(float));
                std::memcpy(v_dst, v_head, head_dim * sizeof(float));
            }
        }
    }
    // Step 5: FlashAttention
    // Build full KV cache tensor by concatenating cached K/V with current K/V.
    // This is needed because flash attention expects all K/V in a single contiguous tensor.
    int64_t seq_k = n_tokens;
    std::vector<int32_t> all_positions;
    Tensor attn_output_reshaped = allocate_scratch({n_tokens, n_heads * head_dim});

    // Flash attention kernels accumulate (+=), so the caller must hand them a
    // zeroed output buffer. The Metal kernel also zeros its own output, but the
    // CPU kernel relies on this being zero, and allocate_scratch returns fresh
    // (std::malloc) memory that is not zero-initialized.
    float* attn_out_ptr = static_cast<float*>(attn_output_reshaped.data_ptr());
    backend_->dispatch_fill(0.0f, attn_out_ptr, n_tokens * n_heads * head_dim);

    if (kv_cache_) {
        // Count how many tokens have KV cache entries
        for (int64_t t = 0; t < config_.ctx_size; ++t) {
            if (kv_cache_->block_table_entry(static_cast<int32_t>(t)) >= 0) {
                seq_k = t + 1;
            }
        }
        if (seq_k > config_.ctx_size) seq_k = config_.ctx_size;

        // Build full KV cache tensor by concatenating cached K/V with current K/V.

        // Build positions array for all cached tokens plus current tokens
        all_positions.reserve(seq_k);
        for (int64_t t = 0; t < seq_k - n_tokens; ++t) {
            all_positions.push_back(static_cast<int32_t>(t));
        }
        for (int64_t t = 0; t < n_tokens; ++t) {
            all_positions.push_back(positions[t]);
        }

        // Build full K and V tensors by reading from KV cache
        int64_t full_kv_elems = seq_k * n_kv_heads * head_dim;
        Tensor k_full = allocate_scratch({full_kv_elems});
        Tensor v_full = allocate_scratch({full_kv_elems});

        float* k_full_ptr = static_cast<float*>(k_full.data_ptr());
        float* v_full_ptr = static_cast<float*>(v_full.data_ptr());

        // Copy cached K/V for all positions
        for (int64_t t = 0; t < seq_k - n_tokens; ++t) {
            int32_t pos = static_cast<int32_t>(t);
            for (int64_t h = 0; h < n_kv_heads; ++h) {
                const float* k_cache = kv_cache_->key_ptr(pos, layer_idx);
                const float* v_cache = kv_cache_->value_ptr(pos, layer_idx);
                if (k_cache) {
                    std::memcpy(k_full_ptr + (t * n_kv_heads + h) * head_dim,
                               k_cache + h * head_dim, head_dim * sizeof(float));
                }
                if (v_cache) {
                    std::memcpy(v_full_ptr + (t * n_kv_heads + h) * head_dim,
                               v_cache + h * head_dim, head_dim * sizeof(float));
                }
            }
        }

        // Append current K/V
        std::memcpy(k_full_ptr + (seq_k - n_tokens) * n_kv_heads * head_dim,
                   k_attn.data_ptr(), n_tokens * n_kv_heads * head_dim * sizeof(float));
        std::memcpy(v_full_ptr + (seq_k - n_tokens) * n_kv_heads * head_dim,
                    v_attn.data_ptr(), n_tokens * n_kv_heads * head_dim * sizeof(float));

        // Dispatch flash attention with full KV cache and positions
        backend_->dispatch_flash_attention(
            static_cast<const float*>(q_attn.data_ptr()),
            static_cast<const float*>(k_full.data_ptr()),
            static_cast<const float*>(v_full.data_ptr()),
            static_cast<float*>(attn_output_reshaped.data_ptr()),
            1, n_heads, n_kv_heads,
            n_tokens, seq_k, head_dim,
            attention_scale(), true,
            all_positions.data());
    } else {
        // No KV cache: use current K/V directly
        backend_->dispatch_flash_attention(
            static_cast<const float*>(q_attn.data_ptr()),
            static_cast<const float*>(k_attn.data_ptr()),
            static_cast<const float*>(v_attn.data_ptr()),
            static_cast<float*>(attn_output_reshaped.data_ptr()),
            1, n_heads, n_kv_heads,
            n_tokens, seq_k, head_dim,
            attention_scale(), true);
    }
    // Step 6: Reshape attention output to [n_tokens, q_dim] (the projection
    // space; q_dim may be wider than n_embd for non-standard head_dim).
    Tensor attn_output = allocate_scratch({n_tokens, q_dim});
    attention_to_embd(
        static_cast<const float*>(attn_output_reshaped.data_ptr()),
        static_cast<float*>(attn_output.data_ptr()),
        n_tokens, n_heads, head_dim, q_dim);
    // Step 7: Output projection — attn_output weight maps q_dim -> n_embd.
    Tensor attn_proj = allocate_scratch({n_tokens, n_embd});
    const float* attn_ptr = static_cast<const float*>(attn_output.data_ptr());
    float* proj_ptr = static_cast<float*>(attn_proj.data_ptr());
    weight_dispatcher_->dispatch_gemm(prefix + "attn_output", attn_ptr, proj_ptr, n_tokens, q_dim, n_embd);

    // Step 8: Residual add
    const float* input_ptr2 = static_cast<const float*>(input.data_ptr());
    float* output_ptr = static_cast<float*>(output.data_ptr());
    backend_->dispatch_add(input_ptr2, proj_ptr, output_ptr, n_tokens * n_embd);

    LOG_INFO("Attention layer %d complete", layer_idx);
}

void TransformerExecutor::execute_ffn(
    int32_t layer_idx,
    const Tensor& input,
    Tensor& output)
{
    LOG_INFO("FFN layer %d start", layer_idx);

    // Pipeline:
    // 1. RMSNorm of input
    // 2. gate_proj: normed → gate [n_tokens, n_ff]
    // 3. up_proj: normed → up [n_tokens, n_ff]
    // 4. SwiGLU(gate, up) → hidden [n_tokens, n_ff]
    // 5. down_proj: hidden → ffn_output [n_tokens, n_embd]
    // 6. Residual add

    std::string prefix = "blk." + std::to_string(layer_idx) + ".";

    const auto* ffn_norm = weight_dispatcher_->get_weight(prefix + "ffn_norm");
    const auto* gate_proj = weight_dispatcher_->get_weight(prefix + "ffn_gate");
    const auto* up_proj = weight_dispatcher_->get_weight(prefix + "ffn_up");
    const auto* down_proj = weight_dispatcher_->get_weight(prefix + "ffn_down");

    if (!ffn_norm || !gate_proj || !up_proj || !down_proj) {
        throw std::runtime_error("FFN weights not loaded for layer " + std::to_string(layer_idx));
    }

    int64_t n_embd = config_.n_embd;
    int64_t n_ff = config_.n_ff;
    int64_t n_tokens = input.shape().dims[0];

    if (n_ff == 0) {
        throw std::runtime_error("n_ff must be > 0 for FFN");
    }

    LOG_INFO("FFN: RMSNorm");
    // Step 1: RMSNorm with learned weights via backend dispatch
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
    backend_->dispatch_rms_norm_with_weights(input_ptr, norm_w, normed_ptr, n_tokens, n_embd);

    LOG_INFO("FFN: gate/up proj");
    // Step 2-3: gate_proj and up_proj
    Tensor gate_out = allocate_scratch({n_tokens, n_ff});
    Tensor up_out = allocate_scratch({n_tokens, n_ff});
    float* gate_ptr = static_cast<float*>(gate_out.data_ptr());
    float* up_ptr = static_cast<float*>(up_out.data_ptr());

    weight_dispatcher_->dispatch_gemm(prefix + "ffn_gate", normed_ptr, gate_ptr, n_tokens, n_embd, n_ff);
    weight_dispatcher_->dispatch_gemm(prefix + "ffn_up", normed_ptr, up_ptr, n_tokens, n_embd, n_ff);

    LOG_INFO("FFN: SwiGLU");
    // Step 4: SwiGLU(gate, up) → hidden.
    // dispatch_swiglu is a single-row elementwise op over hidden_dim floats
    // (see IBackend::dispatch_swiglu and the reference impl), so a 2D
    // [n_tokens, n_ff] buffer must be processed row by row. Passing the whole
    // buffer as one flat vector silently computes only the first row and
    // leaves the rest of `ffn_hidden` uninitialized — which is why 1-token
    // runs looked correct while any multi-token prefill diverged.
    Tensor ffn_hidden = allocate_scratch({n_tokens, n_ff});
    float* hidden_ptr = static_cast<float*>(ffn_hidden.data_ptr());
    for (int64_t t = 0; t < n_tokens; ++t) {
        backend_->dispatch_swiglu(gate_ptr + t * n_ff, up_ptr + t * n_ff,
                                  hidden_ptr + t * n_ff, n_ff);
    }

    LOG_INFO("FFN: down_proj");
    // Step 5: down_proj
    Tensor ffn_output = allocate_scratch({n_tokens, n_embd});
    float* down_ptr = static_cast<float*>(ffn_output.data_ptr());
    weight_dispatcher_->dispatch_gemm(prefix + "ffn_down", hidden_ptr, down_ptr, n_tokens, n_ff, n_embd);

    LOG_INFO("FFN: residual add");
    // Step 6: Residual add
    const float* input_ptr2 = static_cast<const float*>(input.data_ptr());
    float* output_ptr = static_cast<float*>(output.data_ptr());
    backend_->dispatch_add(input_ptr2, down_ptr, output_ptr, n_tokens * n_embd);

    LOG_INFO("FFN layer %d complete", layer_idx);
}

void TransformerExecutor::apply_qk_norm(int32_t layer_idx, Tensor& q, Tensor& k, int64_t n_tokens) {
    std::string prefix = "blk." + std::to_string(layer_idx) + ".";
    const auto* q_norm = weight_dispatcher_->get_weight(prefix + "attn_q_norm");
    const auto* k_norm = weight_dispatcher_->get_weight(prefix + "attn_k_norm");
    if (!q_norm && !k_norm) return;  // standard arch — no QK norm
    if (!q_norm || !k_norm) {
        throw std::runtime_error(
            "Layer " + std::to_string(layer_idx) +
            " has only one of attn_q_norm / attn_k_norm (expected both or neither)");
    }

    int64_t head_dim = config_.head_dim;
    // QK norm is per-head RMSNorm over head_dim dims with the learned scale.
    // The norm weights are stored once (length head_dim) and shared across heads.
    float* qd = static_cast<float*>(q.data_ptr());
    float* kd = static_cast<float*>(k.data_ptr());
    const float* qw = static_cast<const float*>(q_norm->gpu_tensor.data_ptr());
    const float* kw = static_cast<const float*>(k_norm->gpu_tensor.data_ptr());

    int64_t n_heads_q = config_.n_head;
    int64_t n_heads_kv = config_.n_head_kv;
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t h = 0; h < n_heads_q; ++h) {
            float* head = qd + (t * n_heads_q + h) * head_dim;
            backend_->dispatch_rms_norm_with_weights(head, qw, head, 1, head_dim);
        }
        for (int64_t h = 0; h < n_heads_kv; ++h) {
            float* head = kd + (t * n_heads_kv + h) * head_dim;
            backend_->dispatch_rms_norm_with_weights(head, kw, head, 1, head_dim);
        }
    }
}

void TransformerExecutor::execute_shortconv(int32_t layer_idx, const Tensor& input, Tensor& output) {
    std::string prefix = "blk." + std::to_string(layer_idx) + ".";
    const auto* attn_norm = weight_dispatcher_->get_weight(prefix + "attn_norm");
    const auto* in_proj = weight_dispatcher_->get_weight(prefix + "shortconv.in_proj");
    const auto* out_proj = weight_dispatcher_->get_weight(prefix + "shortconv.out_proj");
    const auto* conv_w = weight_dispatcher_->get_weight(prefix + "shortconv.conv");
    if (!attn_norm || !in_proj || !out_proj || !conv_w) {
        throw std::runtime_error(
            "Shortconv weights not loaded for layer " + std::to_string(layer_idx));
    }

    int64_t n_embd = config_.n_embd;
    int64_t n_tokens = input.shape().dims[0];

    // Conv kernel: l_cache taps of width n_embd (FP32). For LFM2.5 l_cache=3.
    // Stored innermost-first in the GGUF: shape [n_embd, l_cache] with the tap
    // index as the outer dim → dims[0] = n_embd, dims[1] = l_cache. The conv
    // taps are indexed [tap][channel], so a contiguous FP32 row per tap.
    int64_t l_cache = conv_w->shape.dims[1];  // number of taps
    if (l_cache <= 0) l_cache = 3;  // LFM2.5 default

    const float* conv_taps = static_cast<const float*>(conv_w->gpu_tensor.data_ptr());
    // conv_taps is [l_cache][n_embd] row-major: tap t at conv_taps + t * n_embd.

    // Step 1: RMSNorm of the layer input (operator norm), then in_proj [n_tokens, 3*n_embd].
    Tensor normed = allocate_scratch({n_tokens, n_embd});
    const float* input_ptr = static_cast<const float*>(input.data_ptr());
    float* normed_ptr = static_cast<float*>(normed.data_ptr());
    const float* attn_norm_w = static_cast<const float*>(attn_norm->gpu_tensor.data_ptr());
    backend_->dispatch_rms_norm_with_weights(input_ptr, attn_norm_w, normed_ptr, n_tokens, n_embd);

    Tensor bcx = allocate_scratch({n_tokens, 3 * n_embd});
    float* bcx_ptr = static_cast<float*>(bcx.data_ptr());
    weight_dispatcher_->dispatch_gemm(prefix + "shortconv.in_proj", normed_ptr, bcx_ptr,
                                      n_tokens, n_embd, 3 * n_embd);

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

    // Step 3: causal (right-aligned) conv, matching the LFM2.5 reference
    // (transformers causal_conv1d_fn): conv_state[t] = (bx[t-l_cache+1..t],
    // zeros) and conv_out[t][d] = sum_{j=0}^{l_cache-1} taps[j][d] * state[j][d]
    // = sum_{j=0}^{l_cache-1} taps[j][d] * bx[t - (l_cache - 1 - j)][d],
    // i.e. taps[0] hits the oldest token and taps[l_cache-1] the current one.
    // bx[t<0] = 0.
    Tensor conv_out = allocate_scratch({n_tokens, n_embd});
    float* conv_ptr = static_cast<float*>(conv_out.data_ptr());
    int64_t last_tap = l_cache - 1;
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t d = 0; d < n_embd; ++d) {
            float acc = 0.0f;
            for (int64_t j = 0; j < l_cache; ++j) {
                int64_t src_t = t - (last_tap - j);  // 0 for tap l_cache-1 (current)
                if (src_t < 0 || src_t >= n_tokens) continue;
                acc += conv_taps[j * n_embd + d] * bx_ptr[src_t * n_embd + d];
            }
            conv_ptr[t * n_embd + d] = acc;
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
    weight_dispatcher_->dispatch_gemm(prefix + "shortconv.out_proj", gated_ptr, out_ptr,
                                      n_tokens, n_embd, n_embd);

    // Step 5: residual add.
    float* output_ptr = static_cast<float*>(output.data_ptr());
    backend_->dispatch_add(input_ptr, out_ptr, output_ptr, n_tokens * n_embd);

    LOG_INFO("Shortconv layer %d complete (l_cache=%ld)", layer_idx, (long)l_cache);
}

void TransformerExecutor::apply_rope(
    Tensor& q,
    Tensor& k,
    const std::vector<int32_t>& positions,
    int64_t n_tokens)
{
    int64_t head_dim = config_.head_dim;
    int64_t n_heads_q = config_.n_head;
    int64_t n_heads_k = config_.n_head_kv;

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

    // Q and K are in attention layout: [n_tokens, n_heads, head_dim]
    // RoPE uses the convention llama.cpp applies to LLM_ARCH_LLAMA and
    // LLM_ARCH_MINICPM ("normal RoPE, operating on pairs of consecutive
    // head values"): dimension 2d pairs with 2d+1, rotated by angle =
    // pos * base^(-2d/head_dim). This is NOT the HF-style rotate_half
    // pairing (d, d+head_dim/2): with that pairing the pos-0 (single-key)
    // row stays exact — a single-key softmax is RoPE-blind — while every
    // multi-key score is corrupted (on MiniCPM5-1B " Paris" dropped to
    // rank ~28k). Consecutive pairing matches llama.cpp v0.4.1 top-20
    // logprobs on all 5 prefill rows within 0.003 (verified 2026-11-02).
    float* q_data = static_cast<float*>(q.data_ptr());
    float* k_data = static_cast<float*>(k.data_ptr());

    for (int64_t t = 0; t < n_tokens; ++t) {
        int32_t pos = positions[t];

        // Apply to Q heads
        for (int64_t h = 0; h < n_heads_q; ++h) {
            float* q_head = q_data + (t * n_heads_q + h) * head_dim;
            for (int64_t d = 0; d < head_dim / 2; ++d) {
                float freq = std::pow(config_.rope_freq_base,
                    -2.0f * d / static_cast<float>(head_dim)) * config_.rope_freq_scale;
                float angle = static_cast<float>(pos) * freq;
                float cos_val = std::cos(angle);
                float sin_val = std::sin(angle);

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
                float freq = std::pow(config_.rope_freq_base,
                    -2.0f * d / static_cast<float>(head_dim)) * config_.rope_freq_scale;
                float angle = static_cast<float>(pos) * freq;
                float cos_val = std::cos(angle);
                float sin_val = std::sin(angle);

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
    int64_t n_tokens = tokens.size();

    if (n_embd != config_.n_embd) {
        throw std::runtime_error(
            "Embedding dim mismatch: weight has " + std::to_string(n_embd) +
            " but config expects " + std::to_string(config_.n_embd));
    }

    Shape output_shape = {n_tokens, n_embd};
    output = allocate_scratch(output_shape);
    float* out_ptr = static_cast<float*>(output.data_ptr());

    // Initialize output to zero
    backend_->dispatch_fill(0.0f, out_ptr, n_tokens * n_embd);

    // Scatter each token's embedding row to the output
    for (int64_t i = 0; i < n_tokens; ++i) {
        uint32_t token_id = tokens[i];
        if (token_id >= static_cast<uint32_t>(n_vocab)) {
            throw std::runtime_error("Token ID out of vocabulary range: " +
                std::to_string(token_id) + " >= " + std::to_string(n_vocab));
        }
        const float* token_embed = W + token_id * n_embd;
        float* out_row = out_ptr + i * n_embd;
        // Use backend dispatch for GPU-aware copy
        backend_->dispatch_add(token_embed, out_row, out_row, n_embd);
    }

    LOG_INFO("Token embeddings: %d tokens, vocab=%d, embd=%d",
             n_tokens, n_vocab, n_embd);
}

// ── Positional Embedding Preparation ───────────────────────────────────

void TransformerExecutor::add_positional_embeddings(Tensor& embeddings,
                                                     const std::vector<int32_t>& positions)
{
    int64_t n_tokens = embeddings.shape().dims[0];
    int64_t n_embd = embeddings.shape().dims[1];

    // Sinusoidal positional embeddings (complementary to RoPE).
    Tensor pos_embed = allocate_scratch(embeddings.shape());
    float* pos_ptr = static_cast<float*>(pos_embed.data_ptr());

    for (int64_t t = 0; t < n_tokens; ++t) {
        int32_t pos = positions[t];
        for (int64_t d = 0; d < n_embd; ++d) {
            float freq = 1.0f / std::pow(10000.0f, 2.0f * (d / 2) / n_embd);
            float angle = pos * freq;
            pos_ptr[t * n_embd + d] = (d % 2 == 0) ? std::sin(angle) : std::cos(angle);
        }
    }

    float* embed_ptr = static_cast<float*>(embeddings.data_ptr());
    backend_->dispatch_add(embed_ptr, pos_ptr, embed_ptr, n_tokens * n_embd);

    LOG_INFO("Positional embeddings: %d tokens", n_tokens);
}

// ── Final RMSNorm ──────────────────────────────────────────────────────

void TransformerExecutor::apply_final_rms_norm(Tensor& hidden_states)
{
    int64_t n_tokens = hidden_states.shape().dims[0];
    int64_t n_embd = hidden_states.shape().dims[1];

    float* data_ptr = static_cast<float*>(hidden_states.data_ptr());

    for (int64_t t = 0; t < n_tokens; ++t) {
        const float* row = data_ptr + t * n_embd;
        float* out_row = data_ptr + t * n_embd;
        backend_->dispatch_rms_norm(row, out_row, n_embd);
    }

    // Multiply by learned final-norm weight. GGUF names it "output_norm";
    // some formats use "rms_norm" — try both. (The old code only looked for
    // "rms_norm", so real Llama GGUFs silently skipped the learned final-norm
    // scale -> distorted final hidden state -> wrong logits.)
    const auto* norm_weight = weight_dispatcher_->get_weight("output_norm");
    if (!norm_weight) norm_weight = weight_dispatcher_->get_weight("rms_norm");
    if (norm_weight) {
        // Norm vectors are F32 in real GGUFs; fail loudly on a quantized norm
        // instead of reading a null pointer.
        if (norm_weight->gpu_tensor.device_type() == DeviceType::UNKNOWN) {
            throw std::runtime_error("final rms norm has no FP32 view "
                "(quantized norm weights are not supported)");
        }
        const float* w = static_cast<const float*>(norm_weight->gpu_tensor.data_ptr());
        for (int64_t t = 0; t < n_tokens; ++t) {
            float* row = data_ptr + t * n_embd;
            for (int64_t d = 0; d < n_embd; ++d) {
                row[d] *= w[d];
            }
        }
    }

    LOG_INFO("Final RMSNorm: %d tokens, embd=%d", n_tokens, n_embd);
}

// ── LM Head Projection ─────────────────────────────────────────────────

Tensor TransformerExecutor::project_lm_head(const Tensor& normalized_states)
{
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

    if (n_embd != config_.n_embd) {
        throw std::runtime_error(
            "LM head input dim mismatch: got " + std::to_string(n_embd) +
            " expected " + std::to_string(config_.n_embd));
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

    LOG_INFO("LM head: %d tokens, vocab=%d, embd=%d", n_tokens, n_vocab, n_embd);

    return logits;
}

// ── Scheduler Configuration ────────────────────────────────────────────

void TransformerExecutor::set_scheduler_config(const LayerSchedulerConfig& config) {
    scheduler_config_ = config;
    scheduler_ = create_layer_scheduler(scheduler_config_, backend_, allocator_);
    LOG_INFO("Scheduler config updated");
}

} // namespace tekom
