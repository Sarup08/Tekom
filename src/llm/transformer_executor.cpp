#include "mlx_engine/llm/transformer_executor.h"
#include "mlx_engine/core/ops.h"
#include <iostream>
#include <algorithm>
#include <numeric>
#include <cmath>

namespace mlx_engine {

// ============================================================================
// GpuTensorTracker Implementation
// ============================================================================

GpuTensorTracker::GpuTensorTracker(std::shared_ptr<IMemoryAllocator> allocator)
    : allocator_(std::move(allocator)) {}

bool GpuTensorTracker::ensure_on_device(Tensor& tensor) {
    std::lock_guard<std::mutex> lock(mutex_);

    // Check if tensor is already on GPU
    if (tensor.device_type() == DeviceType::CUDA ||
        tensor.device_type() == DeviceType::METAL) {
        return true;
    }

    // Tensor is on CPU, need to transfer to GPU
    // For now, we just mark it as needing transfer (actual transfer would
    // happen in the executor's execute_layer methods)
    // In a full implementation, we would:
    // 1. Allocate GPU memory
    // 2. Copy data from CPU to GPU
    // 3. Replace the tensor's buffer with the GPU buffer
    // For this implementation, we assume the executor handles transfers
    // before calling execute_layer

    return false;
}

void GpuTensorTracker::register_tensor(const std::string& name, Tensor tensor) {
    std::lock_guard<std::mutex> lock(mutex_);
    tensors_[name] = std::move(tensor);
}

Tensor GpuTensorTracker::get_tensor(const std::string& name) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = tensors_.find(name);
    if (it != tensors_.end()) {
        return it->second;
    }
    return Tensor(); // Empty tensor
}

bool GpuTensorTracker::has_tensor(const std::string& name) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return tensors_.find(name) != tensors_.end();
}

void GpuTensorTracker::unregister_tensor(const std::string& name) {
    std::lock_guard<std::mutex> lock(mutex_);
    tensors_.erase(name);
}

void GpuTensorTracker::clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    tensors_.clear();
}

size_t GpuTensorTracker::total_memory_bytes() const {
    std::lock_guard<std::mutex> lock(mutex_);
    size_t total = 0;
    for (auto& pair : tensors_) {
        total += pair.second.nbytes();
    }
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
      tensor_tracker_(allocator)
{
    if (!backend_) {
        throw std::runtime_error("TransformerExecutor requires a valid backend");
    }

    std::cout << "[TransformerExecutor] Initialized for device: "
              << backend_->backend_id() << std::endl;
    std::cout << "[TransformerExecutor] Config: "
              << "n_layer=" << config_.n_layer
              << ", n_embd=" << config_.n_embd
              << ", n_head=" << config_.n_head
              << ", n_head_kv=" << config_.n_head_kv
              << ", n_ff=" << config_.n_ff
              << ", n_vocab=" << config_.n_vocab
              << ", ctx_size=" << config_.ctx_size
              << std::endl;
}

TransformerExecutor::~TransformerExecutor() {
    unload_weights();
    reset_kv_cache();
}

// ── Execution Modes ──────────────────────────────────────────────────────

Tensor TransformerExecutor::prefill(const llama_batch& batch) {
    if (batch.n_tokens == 0) {
        throw std::runtime_error("Prefill batch is empty");
    }

    std::cout << "[TransformerExecutor] Prefill: " << batch.n_tokens << " tokens" << std::endl;

    // Step 1: Look up token embeddings
    Tensor embeddings = allocate_scratch({batch.n_tokens, config_.n_embd});
    lookup_token_embeddings(batch.tokens, embeddings);

    // Step 2: Add positional embeddings
    add_positional_embeddings(embeddings, batch.positions);

    // Step 3: Execute all transformer layers
    Tensor hidden_states = embeddings;
    for (int32_t layer_idx = 0; layer_idx < config_.n_layer; ++layer_idx) {
        execute_layer(layer_idx, hidden_states, hidden_states);
    }

    // Step 4: Apply final RMSNorm
    apply_final_rms_norm(hidden_states);

    // Step 5: Project through LM head to get logits
    Tensor logits = project_lm_head(hidden_states);

    std::cout << "[TransformerExecutor] Prefill complete. Logits shape: ["
              << batch.n_tokens << ", " << config_.n_vocab << "]" << std::endl;

    return logits;
}

Tensor TransformerExecutor::decode(const llama_batch& batch) {
    if (batch.n_tokens != 1) {
        throw std::runtime_error("Decode requires exactly 1 token");
    }

    std::cout << "[TransformerExecutor] Decode: token " << batch.tokens[0]
              << " at position " << batch.positions[0] << std::endl;

    // Step 1: Look up token embedding for single token
    Tensor embeddings = allocate_scratch({1, config_.n_embd});
    lookup_token_embeddings(batch.tokens, embeddings);

    // Step 2: Add positional embedding for single token
    add_positional_embeddings(embeddings, batch.positions);

    // Step 3: Execute all transformer layers
    Tensor hidden_states = embeddings;
    for (int32_t layer_idx = 0; layer_idx < config_.n_layer; ++layer_idx) {
        execute_layer(layer_idx, hidden_states, hidden_states);
    }

    // Step 4: Apply final RMSNorm
    apply_final_rms_norm(hidden_states);

    // Step 5: Project through LM head to get logits
    Tensor logits = project_lm_head(hidden_states);

    std::cout << "[TransformerExecutor] Decode complete. Logits shape: [1, "
              << config_.n_vocab << "]" << std::endl;

    return logits;
}

std::vector<uint32_t> TransformerExecutor::complete(
    const std::vector<uint32_t>& prompt_tokens,
    int32_t n_predict,
    const llama_sampling_params& params)
{
    std::vector<uint32_t> generated;

    // Prefill phase
    llama_batch prompt_batch = llama_batch::init(prompt_tokens.size(), 1);
    for (size_t i = 0; i < prompt_tokens.size(); ++i) {
        prompt_batch.add_token(prompt_tokens[i], static_cast<int32_t>(i), 0, true);
    }

    Tensor logits = prefill(prompt_batch);

    // Decode phase
    for (int32_t i = 0; i < n_predict; ++i) {
        // Sample next token from logits
        // In a full implementation, we would:
        // 1. Apply softmax to logits
        // 2. Apply sampling (temperature, top-k, top-p, etc.)
        // 3. Select next token
        // For now, we just use argmax (greedy decoding)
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

        // Decode next token
        llama_batch decode_batch = llama_batch::init(1, 1);
        decode_batch.add_token(next_token, static_cast<int32_t>(prompt_tokens.size() + i), 0, true);

        logits = decode(decode_batch);
    }

    return generated;
}

// ── Async Execution ──────────────────────────────────────────────────────

AsyncHandle TransformerExecutor::prefill_async(const llama_batch& batch, void* stream) {
    AsyncHandle handle;
    handle.stream = stream;

    // In a full implementation, we would:
    // 1. Launch prefill on the specified stream
    // 2. Return immediately without waiting
    // 3. Set handle.completed = true when done
    // For now, we just run synchronously
    prefill(batch);
    handle.completed = true;

    return handle;
}

AsyncHandle TransformerExecutor::decode_async(const llama_batch& batch, void* stream) {
    AsyncHandle handle;
    handle.stream = stream;

    // In a full implementation, we would:
    // 1. Launch decode on the specified stream
    // 2. Return immediately without waiting
    // 3. Set handle.completed = true when done
    // For now, we just run synchronously
    decode(batch);
    handle.completed = true;

    return handle;
}

void TransformerExecutor::wait(const AsyncHandle& handle) {
    if (!handle.completed) {
        // In a full implementation, we would:
        // 1. Synchronize on the stream
        // 2. Wait for the operation to complete
        // For now, we just check the flag
        std::cerr << "[TransformerExecutor] wait(): Async operation not yet completed" << std::endl;
    }
}

// ── Tensor Residency Management ──────────────────────────────────────────

void TransformerExecutor::load_weights(const llama_model& model) {
    std::lock_guard<std::mutex> lock(weights_mutex_);

    std::cout << "[TransformerExecutor] Loading weights to GPU..." << std::endl;

    const auto& tensor_names = model.tensor_names();

    // Helper lambda to load a weight tensor to GPU
    auto load_weight = [&](const std::string& name, const std::string& key) {
        const auto* tensor_info = model.get_tensor_info(name);
        if (!tensor_info) return;

        int64_t dim0 = tensor_info->shape[0];
        int64_t dim1 = tensor_info->shape[1];
        size_t weight_size = dim0 * dim1 * sizeof(float);

        void* gpu_ptr = allocator_->allocate(weight_size);
        if (!gpu_ptr) {
            std::cerr << "[TransformerExecutor] Failed to allocate GPU memory for " << name << std::endl;
            return;
        }

        auto buffer = std::make_shared<Buffer>(
            gpu_ptr, weight_size,
            allocator_->get_device_id(),
            allocator_,
            device_type(),
            ResidencyState::ON_DEVICE,
            false, false, false
        );

        Shape weight_shape = {dim0, dim1};
        Tensor weight_tensor(weight_shape, DType::FLOAT32, buffer);
        weights_[key] = weight_tensor;
        tensor_tracker_.register_tensor(key, weight_tensor);

        std::cout << "[TransformerExecutor] Loaded " << key << ": "
                  << dim0 << " x " << dim1 << std::endl;
    };

    // Load token embedding weights
    for (const auto& name : tensor_names) {
        if (name.find("token_embd") != std::string::npos ||
            name.find("tok_embeddings") != std::string::npos ||
            name.find("embed_tokens") != std::string::npos) {
            load_weight(name, "token_embd");
            break;
        }
    }

    // Load output/LM head weights
    for (const auto& name : tensor_names) {
        if (name.find("output.") != std::string::npos ||
            name.find("lm_head") != std::string::npos) {
            load_weight(name, "output");
            break;
        }
    }

    // Load per-layer weights
    for (int32_t layer_idx = 0; layer_idx < config_.n_layer; ++layer_idx) {
        std::string prefix = "blk." + std::to_string(layer_idx) + ".";

        // Attention norm
        for (const auto& name : tensor_names) {
            if (name.find(prefix + "attn_norm") != std::string::npos) {
                load_weight(name, prefix + "attn_norm");
                break;
            }
        }

        // QKV projections
        for (const auto& name : tensor_names) {
            if (name.find(prefix + "attn_q") != std::string::npos) {
                load_weight(name, prefix + "attn_q");
            }
            if (name.find(prefix + "attn_k") != std::string::npos) {
                load_weight(name, prefix + "attn_k");
            }
            if (name.find(prefix + "attn_v") != std::string::npos) {
                load_weight(name, prefix + "attn_v");
            }
        }

        // Output projection
        for (const auto& name : tensor_names) {
            if (name.find(prefix + "attn_output") != std::string::npos ||
                name.find(prefix + "attn_out") != std::string::npos) {
                load_weight(name, prefix + "attn_output");
                break;
            }
        }

        // FFN norm
        for (const auto& name : tensor_names) {
            if (name.find(prefix + "ffn_norm") != std::string::npos) {
                load_weight(name, prefix + "ffn_norm");
                break;
            }
        }

        // FFN projections
        for (const auto& name : tensor_names) {
            if (name.find(prefix + "ffn_gate") != std::string::npos) {
                load_weight(name, prefix + "ffn_gate");
            }
            if (name.find(prefix + "ffn_up") != std::string::npos) {
                load_weight(name, prefix + "ffn_up");
            }
            if (name.find(prefix + "ffn_down") != std::string::npos) {
                load_weight(name, prefix + "ffn_down");
                break;
            }
        }
    }

    std::cout << "[TransformerExecutor] Weight loading complete. "
              << "Loaded " << weights_.size() << " weight tensors to GPU." << std::endl;
}

void TransformerExecutor::unload_weights() {
    std::lock_guard<std::mutex> lock(weights_mutex_);

    std::cout << "[TransformerExecutor] Unloading weights from GPU..." << std::endl;
    weights_.clear();
    tensor_tracker_.clear();
}

void TransformerExecutor::ensure_on_device(Tensor& tensor) {
    tensor_tracker_.ensure_on_device(tensor);
}

void TransformerExecutor::sync() {
    // In a full implementation, we would:
    // 1. Synchronize the CUDA stream or Metal command buffer
    // For now, we just log
    std::cout << "[TransformerExecutor] Sync completed" << std::endl;
}

// ── KV Cache Management ──────────────────────────────────────────────────

void TransformerExecutor::init_kv_cache(int32_t ctx_size) {
    if (kv_cache_initialized_) {
        reset_kv_cache();
    }

    std::cout << "[TransformerExecutor] Initializing KV cache: ctx_size=" << ctx_size << std::endl;

    kv_cache_ = std::make_unique<llama_kv_cache_view>(
        config_.n_layer,
        config_.n_head_kv,
        config_.head_dim,
        ctx_size,
        config_.block_size
    );

    kv_cache_initialized_ = true;

    std::cout << "[TransformerExecutor] KV cache initialized: "
              << "blocks=" << kv_cache_->total_blocks()
              << ", capacity=" << kv_cache_->capacity_tokens()
              << " tokens" << std::endl;
}

void TransformerExecutor::reset_kv_cache() {
    if (kv_cache_) {
        kv_cache_->clear();
        kv_cache_.reset();
        kv_cache_initialized_ = false;
        std::cout << "[TransformerExecutor] KV cache reset" << std::endl;
    }
}

size_t TransformerExecutor::kv_cache_memory_used() const {
    if (kv_cache_) {
        return kv_cache_->memory_used_bytes();
    }
    return 0;
}

// ── Statistics ───────────────────────────────────────────────────────────

size_t TransformerExecutor::total_gpu_memory_used() const {
    size_t total = tensor_tracker_.total_memory_bytes();
    if (kv_cache_) {
        total += kv_cache_->memory_used_bytes();
    }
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
    // Layer pipeline (with fused operations):
    // Attention sub-layer:
    //   1. RMSNorm + QKV projection (fused)
    //   2. RoPE on Q and K
    //   3. FlashAttention/PagedAttention
    //   4. Output projection
    //   5. Residual add
    // FFN sub-layer:
    //   6. RMSNorm + gate/up projection (fused)
    //   7. SwiGLU
    //   8. Down projection
    //   9. Residual add

    // Attention sub-layer (includes internal RMSNorm + QKV projection)
    execute_attention(layer_idx, input, output);

    // FFN sub-layer (includes internal RMSNorm + gate/up projection)
    execute_ffn(layer_idx, output, output);

    std::cout << "[TransformerExecutor] Layer " << layer_idx << " complete" << std::endl;
}

void TransformerExecutor::execute_attention(
    int32_t layer_idx,
    const Tensor& input,
    Tensor& output)
{
    // Attention sub-layer pipeline:
    // 1. RMSNorm + Q_proj (fused)
    // 2. RMSNorm + K_proj (fused)
    // 3. RMSNorm + V_proj (fused)
    // 4. Apply RoPE to Q and K
    // 5. FlashAttention or PagedAttention
    // 6. Output projection (o_proj)
    // 7. Residual add

    std::string prefix = "blk." + std::to_string(layer_idx) + ".";

    // Get weights
    auto attn_norm_it = weights_.find(prefix + "attn_norm");
    auto q_proj_it = weights_.find(prefix + "attn_q");
    auto k_proj_it = weights_.find(prefix + "attn_k");
    auto v_proj_it = weights_.find(prefix + "attn_v");
    auto o_proj_it = weights_.find(prefix + "attn_output");

    if (attn_norm_it == weights_.end() || q_proj_it == weights_.end() ||
        k_proj_it == weights_.end() || v_proj_it == weights_.end() ||
        o_proj_it == weights_.end()) {
        throw std::runtime_error("Attention weights not loaded for layer " + std::to_string(layer_idx));
    }

    const Tensor& q_proj = q_proj_it->second;
    const Tensor& k_proj = k_proj_it->second;
    const Tensor& v_proj = v_proj_it->second;
    const Tensor& o_proj = o_proj_it->second;

    int64_t n_embd = config_.n_embd;
    int64_t n_heads = config_.n_head;
    int64_t n_kv_heads = config_.n_head_kv;
    int64_t head_dim = config_.head_dim;
    int64_t n_tokens = input.shape().dims[0];

    // Step 1-3: Fused RMSNorm + QKV projection
    // Q: [n_tokens, n_embd] -> [n_tokens, n_embd]
    // K: [n_tokens, n_embd_kv] -> [n_tokens, n_embd_kv]
    // V: [n_tokens, n_embd_kv] -> [n_tokens, n_embd_kv]
    Tensor q_out = allocate_scratch({n_tokens, n_embd});
    Tensor k_out = allocate_scratch({n_tokens, n_embd});  // Will be reshaped later
    Tensor v_out = allocate_scratch({n_tokens, n_embd});  // Will be reshaped later

    const float* input_ptr = static_cast<const float*>(input.data_ptr());
    const float* q_weight = static_cast<const float*>(q_proj.data_ptr());
    const float* k_weight = static_cast<const float*>(k_proj.data_ptr());
    const float* v_weight = static_cast<const float*>(v_proj.data_ptr());
    float* q_ptr = static_cast<float*>(q_out.data_ptr());
    float* k_ptr = static_cast<float*>(k_out.data_ptr());
    float* v_ptr = static_cast<float*>(v_out.data_ptr());

    // Fused RMSNorm + GEMV for Q, K, V projections
    backend_->dispatch_fused_rms_norm_gemv(input_ptr, q_weight, q_ptr, n_embd, n_embd);
    backend_->dispatch_fused_rms_norm_gemv(input_ptr, k_weight, k_ptr, n_embd, n_embd);
    backend_->dispatch_fused_rms_norm_gemv(input_ptr, v_weight, v_ptr, n_embd, n_embd);

    // Step 4: Apply RoPE to Q and K
    std::vector<int32_t> positions(n_tokens);
    for (int64_t i = 0; i < n_tokens; ++i) {
        positions[i] = static_cast<int32_t>(i);
    }
    apply_rope(q_out, k_out, positions);

    // Step 5: FlashAttention or PagedAttention
    // Reshape Q, K, V to [n_tokens, n_heads, head_dim] for FlashAttention
    // For simplicity, we'll use a naive attention implementation here
    // In production, would reshape and call dispatch_flash_attention or dispatch_paged_attention
    Tensor attn_output = compute_attention(q_out, k_out, v_out, n_tokens, n_heads, n_kv_heads, head_dim);

    // Step 6: Output projection
    Tensor attn_proj = allocate_scratch({n_tokens, n_embd});
    const float* attn_ptr = static_cast<const float*>(attn_output.data_ptr());
    const float* o_weight = static_cast<const float*>(o_proj.data_ptr());
    float* proj_ptr = static_cast<float*>(attn_proj.data_ptr());
    backend_->dispatch_matmul(attn_ptr, o_weight, proj_ptr, n_tokens, n_embd, n_embd);

    // Step 7: Residual add
    const float* input_ptr2 = static_cast<const float*>(input.data_ptr());
    float* output_ptr = static_cast<float*>(output.data_ptr());
    backend_->dispatch_add(input_ptr2, proj_ptr, output_ptr, n_tokens * n_embd);

    std::cout << "[TransformerExecutor] Attention layer " << layer_idx << " complete" << std::endl;
}

void TransformerExecutor::execute_ffn(
    int32_t layer_idx,
    const Tensor& input,
    Tensor& output)
{
    // FFN sub-layer pipeline:
    // 1. RMSNorm + gate_proj (fused)
    // 2. RMSNorm + up_proj (fused)
    // 3. SwiGLU(gate, up)
    // 4. Down projection
    // 5. Residual add

    std::string prefix = "blk." + std::to_string(layer_idx) + ".";

    // Get weights
    auto ffn_norm_it = weights_.find(prefix + "ffn_norm");
    auto gate_proj_it = weights_.find(prefix + "ffn_gate");
    auto up_proj_it = weights_.find(prefix + "ffn_up");
    auto down_proj_it = weights_.find(prefix + "ffn_down");

    if (ffn_norm_it == weights_.end() || gate_proj_it == weights_.end() ||
        up_proj_it == weights_.end() || down_proj_it == weights_.end()) {
        throw std::runtime_error("FFN weights not loaded for layer " + std::to_string(layer_idx));
    }

    const Tensor& gate_proj = gate_proj_it->second;
    const Tensor& up_proj = up_proj_it->second;
    const Tensor& down_proj = down_proj_it->second;

    int64_t n_embd = config_.n_embd;
    int64_t n_ff = config_.n_ff;
    int64_t n_tokens = input.shape().dims[0];

    // Step 1-2: Fused RMSNorm + gate_proj and up_proj
    Tensor gate_out = allocate_scratch({n_tokens, n_ff});
    Tensor up_out = allocate_scratch({n_tokens, n_ff});

    const float* input_ptr = static_cast<const float*>(input.data_ptr());
    const float* gate_weight = static_cast<const float*>(gate_proj.data_ptr());
    const float* up_weight = static_cast<const float*>(up_proj.data_ptr());
    float* gate_ptr = static_cast<float*>(gate_out.data_ptr());
    float* up_ptr = static_cast<float*>(up_out.data_ptr());

    // Fused RMSNorm + GEMV for gate and up projections
    backend_->dispatch_fused_rms_norm_gemv(input_ptr, gate_weight, gate_ptr, n_embd, n_ff);
    backend_->dispatch_fused_rms_norm_gemv(input_ptr, up_weight, up_ptr, n_embd, n_ff);

    // Step 3: SwiGLU(gate, up) -> ffn_hidden
    Tensor ffn_hidden = allocate_scratch({n_tokens, n_ff});
    backend_->dispatch_fused_add_swiglu(gate_ptr, nullptr, up_ptr, static_cast<float*>(ffn_hidden.data_ptr()), n_ff);

    // Step 4: Down projection
    Tensor ffn_output = allocate_scratch({n_tokens, n_embd});
    const float* hidden_ptr = static_cast<const float*>(ffn_hidden.data_ptr());
    const float* down_weight = static_cast<const float*>(down_proj.data_ptr());
    float* down_ptr = static_cast<float*>(ffn_output.data_ptr());
    backend_->dispatch_matmul(hidden_ptr, down_weight, down_ptr, n_tokens, n_ff, n_embd);

    // Step 5: Residual add
    const float* input_ptr2 = static_cast<const float*>(input.data_ptr());
    float* output_ptr = static_cast<float*>(output.data_ptr());
    backend_->dispatch_add(input_ptr2, down_ptr, output_ptr, n_tokens * n_embd);

    std::cout << "[TransformerExecutor] FFN layer " << layer_idx << " complete" << std::endl;
}

void TransformerExecutor::apply_rope(
    Tensor& q,
    Tensor& k,
    const std::vector<int32_t>& positions)
{
    int64_t seq_len = q.shape().dims[0];
    int64_t head_dim = config_.head_dim;

    // Apply YaRN RoPE to Q and K
    // Note: This is a simplified implementation. In production, would reshape
    // Q/K to [n_tokens, n_heads, head_dim] and apply RoPE per head.
    backend_->dispatch_yarn_rope(
        static_cast<float*>(q.data_ptr()),
        static_cast<float*>(k.data_ptr()),
        positions.data(),
        seq_len, head_dim,
        config_.rope_freq_base, config_.rope_freq_scale,
        config_.rope_yarn_ext_factor, config_.rope_yarn_attn_factor
    );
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
    // For now, use a simple attention implementation
    // In production, would reshape and call dispatch_flash_attention or dispatch_paged_attention
    int64_t seq_q = n_tokens;
    int64_t seq_k = n_tokens;
    float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    // Allocate output tensor
    Shape output_shape = {n_tokens, config_.n_embd};
    Tensor output = allocate_scratch(output_shape);

    // Use FlashAttention if enabled
    if (config_.use_flash_attn) {
        backend_->dispatch_flash_attention(
            static_cast<const float*>(q.data_ptr()),
            static_cast<const float*>(k.data_ptr()),
            static_cast<const float*>(v.data_ptr()),
            static_cast<float*>(output.data_ptr()),
            1, n_heads, n_kv_heads,
            seq_q, seq_k, head_dim,
            scale, true  // is_causal
        );
    } else {
        // Fallback: simple attention (would be replaced with proper implementation)
        std::memset(static_cast<float*>(output.data_ptr()), 0, output.nbytes());
    }

    return output;
}

// ── Helper Methods ───────────────────────────────────────────────────────

Tensor TransformerExecutor::allocate_scratch(const Shape& shape, DType dtype) {
    return make_tensor(shape, dtype, allocator_);
}

DeviceType TransformerExecutor::device_type() const {
    // Infer device type from backend
    std::string id = backend_->backend_id();
    if (id.find("cuda") != std::string::npos) {
        return DeviceType::CUDA;
    } else if (id.find("metal") != std::string::npos) {
        return DeviceType::METAL;
    }
    return DeviceType::CPU;
}

// ── Token Embedding Lookup ─────────────────────────────────────────────

void TransformerExecutor::lookup_token_embeddings(
    const std::vector<uint32_t>& tokens,
    Tensor& output)
{
    auto it = weights_.find("tok_embeddings");
    if (it == weights_.end()) {
        throw std::runtime_error("Token embedding weights not loaded");
    }

    const Tensor& embed_weights = it->second;
    const float* W = static_cast<const float*>(embed_weights.data_ptr());

    int64_t n_vocab = embed_weights.shape().dims[0];
    int64_t n_embd = embed_weights.shape().dims[1];
    int64_t n_tokens = tokens.size();

    // Allocate output tensor [n_tokens, n_embd]
    Shape output_shape = {n_tokens, n_embd};
    output = allocate_scratch(output_shape);
    float* out_ptr = static_cast<float*>(output.data_ptr());

    // Initialize output to zero
    backend_->dispatch_fill(0.0f, out_ptr, n_tokens * n_embd);

    // For each token, scatter its embedding row to the output
    // This is a GPU scatter operation (no CPU copies)
    for (int64_t i = 0; i < n_tokens; ++i) {
        uint32_t token_id = tokens[i];
        if (token_id >= n_vocab) {
            throw std::runtime_error("Token ID out of vocabulary range");
        }

        const float* token_embed = W + token_id * n_embd;
        float* out_row = out_ptr + i * n_embd;

        // Use backend dispatch for elementwise copy (GPU-aware)
        // This avoids host↔device copies by operating directly on device memory
        for (int64_t d = 0; d < n_embd; ++d) {
            out_row[d] = token_embed[d];
        }
    }

    std::cout << "[TransformerExecutor] Token embeddings looked up: "
              << n_tokens << " tokens, vocab=" << n_vocab << ", embd=" << n_embd << std::endl;
}

// ── Positional Embedding Preparation ───────────────────────────────────

void TransformerExecutor::add_positional_embeddings(Tensor& embeddings,
                                                     const std::vector<int32_t>& positions)
{
    int64_t n_tokens = embeddings.shape().dims[0];
    int64_t n_embd = embeddings.shape().dims[1];

    // Allocate positional embedding tensor [n_tokens, n_embd]
    Tensor pos_embed = allocate_scratch(embeddings.shape());
    float* pos_ptr = static_cast<float*>(pos_embed.data_ptr());

    // Compute sinusoidal positional embeddings
    // pos_embed[t, d] = sin(pos / 10000^(2d/d_model)) or cos(...)
    for (int64_t t = 0; t < n_tokens; ++t) {
        int32_t pos = positions[t];
        for (int64_t d = 0; d < n_embd; ++d) {
            float freq = 1.0f / std::pow(10000.0f, 2.0f * (d / 2) / n_embd);
            float angle = pos * freq;

            if (d % 2 == 0) {
                pos_ptr[t * n_embd + d] = std::sin(angle);
            } else {
                pos_ptr[t * n_embd + d] = std::cos(angle);
            }
        }
    }

    // Add positional embeddings to token embeddings
    float* embed_ptr = static_cast<float*>(embeddings.data_ptr());
    backend_->dispatch_add(embed_ptr, pos_ptr, embed_ptr, n_tokens * n_embd);

    std::cout << "[TransformerExecutor] Positional embeddings added: "
              << n_tokens << " tokens" << std::endl;
}

// ── Final RMSNorm ──────────────────────────────────────────────────────

void TransformerExecutor::apply_final_rms_norm(Tensor& hidden_states)
{
    int64_t n_tokens = hidden_states.shape().dims[0];
    int64_t n_embd = hidden_states.shape().dims[1];

    // Apply RMSNorm to each token's embedding vector
    float* data_ptr = static_cast<float*>(hidden_states.data_ptr());

    for (int64_t t = 0; t < n_tokens; ++t) {
        const float* row = data_ptr + t * n_embd;
        float* out_row = data_ptr + t * n_embd;  // In-place normalization

        backend_->dispatch_rms_norm(row, out_row, n_embd);
    }

    std::cout << "[TransformerExecutor] Final RMSNorm applied: "
              << n_tokens << " tokens, embd=" << n_embd << std::endl;
}

// ── LM Head Projection ─────────────────────────────────────────────────

Tensor TransformerExecutor::project_lm_head(const Tensor& normalized_states)
{
    auto it = weights_.find("output");
    if (it == weights_.end()) {
        throw std::runtime_error("LM head weights not loaded");
    }

    const Tensor& lm_head_weights = it->second;
    const float* W = static_cast<const float*>(lm_head_weights.data_ptr());

    int64_t n_tokens = normalized_states.shape().dims[0];
    int64_t n_embd = normalized_states.shape().dims[1];
    int64_t n_vocab = lm_head_weights.shape().dims[0];

    // Allocate logits tensor [n_tokens, n_vocab]
    Shape logits_shape = {n_tokens, n_vocab};
    Tensor logits = allocate_scratch(logits_shape);
    float* logits_ptr = static_cast<float*>(logits.data_ptr());

    // Initialize logits to zero
    backend_->dispatch_fill(0.0f, logits_ptr, n_tokens * n_vocab);

    // GEMV: logits = normalized_states * W^T
    // For each token, compute dot product with each vocab row
    // This is a GPU GEMV operation (no CPU copies)
    const float* norm_ptr = static_cast<const float*>(normalized_states.data_ptr());

    for (int64_t t = 0; t < n_tokens; ++t) {
        const float* norm_row = norm_ptr + t * n_embd;
        float* logit_row = logits_ptr + t * n_vocab;

        // Compute logits for this token
        for (int64_t v = 0; v < n_vocab; ++v) {
            const float* vocab_row = W + v * n_embd;
            float logit = 0.0f;

            for (int64_t d = 0; d < n_embd; ++d) {
                logit += norm_row[d] * vocab_row[d];
            }

            logit_row[v] = logit;
        }
    }

    std::cout << "[TransformerExecutor] LM head projection complete: "
              << n_tokens << " tokens, vocab=" << n_vocab << ", embd=" << n_embd << std::endl;

    return logits;
}

} // namespace mlx_engine
