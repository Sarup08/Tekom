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

    // Allocate input tensor
    Shape input_shape = {1, batch.n_tokens, config_.n_embd};
    Tensor input = allocate_scratch(input_shape);

    // Copy token embeddings to input tensor
    // In a full implementation, we would:
    // 1. Look up token embeddings from the embedding table
    // 2. Copy them to the input tensor
    // For now, we just fill with zeros (placeholder)
    auto* input_ptr = static_cast<float*>(input.data_ptr());
    std::memset(input_ptr, 0, input.nbytes());

    // Execute all layers
    Tensor output = input;
    for (int32_t layer_idx = 0; layer_idx < config_.n_layer; ++layer_idx) {
        execute_layer(layer_idx, output, output);
    }

    // Apply final norm and compute logits
    // In a full implementation, we would:
    // 1. Apply final RMSNorm
    // 2. Multiply by output embedding weights (or use lm_head)
    // 3. Return logits
    // For now, we return the output as-is (placeholder)

    return output;
}

Tensor TransformerExecutor::decode(const llama_batch& batch) {
    if (batch.n_tokens != 1) {
        throw std::runtime_error("Decode requires exactly 1 token");
    }

    std::cout << "[TransformerExecutor] Decode: token " << batch.tokens[0]
              << " at position " << batch.positions[0] << std::endl;

    // Allocate input tensor for single token
    Shape input_shape = {1, 1, config_.n_embd};
    Tensor input = allocate_scratch(input_shape);

    // Copy token embedding to input tensor
    auto* input_ptr = static_cast<float*>(input.data_ptr());
    std::memset(input_ptr, 0, input.nbytes());

    // Execute all layers
    Tensor output = input;
    for (int32_t layer_idx = 0; layer_idx < config_.n_layer; ++layer_idx) {
        execute_layer(layer_idx, output, output);
    }

    return output;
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

    // In a full implementation, we would:
    // 1. Iterate over all model tensors
    // 2. Allocate GPU memory for each tensor
    // 3. Copy data from host to device
    // 4. Register tensors in the tracker
    // For now, we just log the operation
    std::cout << "[TransformerExecutor] Weights loaded: "
              << model.tensor_names().size() << " tensors" << std::endl;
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
    // Layer pipeline:
    // 1. RMSNorm(input) -> normed_input
    // 2. Attention(normed_input) -> attn_output
    // 3. Add residual: output = input + attn_output
    // 4. RMSNorm(output) -> normed_output
    // 5. FFN(normed_output) -> ffn_output
    // 6. Add residual: output = output + ffn_output

    // Step 1: RMSNorm
    Tensor normed_input = allocate_scratch(input.shape());
    auto* input_ptr = static_cast<const float*>(input.data_ptr());
    auto* normed_ptr = static_cast<float*>(normed_input.data_ptr());
    int64_t hidden_dim = config_.n_embd;
    backend_->dispatch_rms_norm(input_ptr, normed_ptr, hidden_dim);

    // Step 2: Attention
    Tensor attn_output = allocate_scratch(input.shape());
    execute_attention(layer_idx, normed_input, normed_input, normed_input, attn_output);

    // Step 3: Add residual
    auto* input_ptr2 = static_cast<const float*>(input.data_ptr());
    auto* attn_ptr = static_cast<const float*>(attn_output.data_ptr());
    auto* output_ptr = static_cast<float*>(output.data_ptr());
    int64_t n_elements = input.num_elements();
    backend_->dispatch_add(input_ptr2, attn_ptr, output_ptr, n_elements);

    // Step 4: RMSNorm
    Tensor normed_output = allocate_scratch(output.shape());
    auto* output_ptr2 = static_cast<const float*>(output.data_ptr());
    auto* normed_out_ptr = static_cast<float*>(normed_output.data_ptr());
    backend_->dispatch_rms_norm(output_ptr2, normed_out_ptr, hidden_dim);

    // Step 5: FFN
    Tensor ffn_output = allocate_scratch(output.shape());
    execute_ffn(layer_idx, normed_output, ffn_output);

    // Step 6: Add residual
    auto* output_ptr3 = static_cast<const float*>(output.data_ptr());
    auto* ffn_ptr = static_cast<const float*>(ffn_output.data_ptr());
    backend_->dispatch_add(output_ptr3, ffn_ptr, output_ptr, n_elements);
}

void TransformerExecutor::execute_attention(
    int32_t /*layer_idx*/,
    const Tensor& q,
    const Tensor& /*k*/,
    const Tensor& /*v*/,
    Tensor& output)
{
    // In a full implementation, we would:
    // 1. Reshape Q, K, V to [batch, n_heads, seq_len, head_dim]
    // 2. Apply RoPE to Q and K
    // 3. Compute attention using FlashAttention or PagedAttention
    // 4. Reshape output back to [batch, seq_len, n_embd]
    // For now, we just copy input to output (placeholder)
    auto* q_ptr = static_cast<const float*>(q.data_ptr());
    auto* output_ptr = static_cast<float*>(output.data_ptr());
    std::memcpy(output_ptr, q_ptr, output.nbytes());
}

void TransformerExecutor::execute_ffn(
    int32_t /*layer_idx*/,
    const Tensor& input,
    Tensor& output)
{
    // In a full implementation, we would:
    // 1. Multiply by up projection weights
    // 2. Apply SwiGLU activation
    // 3. Multiply by down projection weights
    // For now, we just copy input to output (placeholder)
    auto* input_ptr = static_cast<const float*>(input.data_ptr());
    auto* output_ptr = static_cast<float*>(output.data_ptr());
    std::memcpy(output_ptr, input_ptr, output.nbytes());
}

void TransformerExecutor::apply_rope(
    Tensor& q,
    Tensor& k,
    const std::vector<int32_t>& positions)
{
    // In a full implementation, we would:
    // 1. Call backend_->dispatch_yarn_rope() with Q, K, positions
    // For now, we just log
    std::cout << "[TransformerExecutor] apply_rope: " << positions.size() << " positions" << std::endl;
}

Tensor TransformerExecutor::compute_attention(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    const std::vector<int32_t>& /*block_tables*/,
    const std::vector<int32_t>& /*context_lens*/)
{
    // In a full implementation, we would:
    // 1. If use_flash_attn: call backend_->dispatch_flash_attention()
    // 2. If use_paged_attention: call backend_->dispatch_paged_attention()
    // 3. Otherwise: call backend_->dispatch_matmul() for naive attention
    // For now, we just return a zero tensor (placeholder)
    Shape output_shape = q.shape();
    Tensor output = allocate_scratch(output_shape);
    auto* output_ptr = static_cast<float*>(output.data_ptr());
    std::memset(output_ptr, 0, output.nbytes());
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

} // namespace mlx_engine
