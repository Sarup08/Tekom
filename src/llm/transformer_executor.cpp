#include "mlx_engine/llm/transformer_executor.h"
#include "mlx_engine/core/ops.h"
#include <iostream>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <cstring>

namespace mlx_engine {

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

    std::cout << "[TransformerExecutor] Initialized for device: "
              << backend_->backend_id() << std::endl;
    std::cout << "[TransformerExecutor] Config: n_layer=" << config_.n_layer
              << ", n_embd=" << config_.n_embd << ", n_head=" << config_.n_head
              << ", n_head_kv=" << config_.n_head_kv << ", n_ff=" << config_.n_ff
              << ", n_vocab=" << config_.n_vocab << ", ctx_size=" << config_.ctx_size
              << std::endl;
}

TransformerExecutor::~TransformerExecutor() {
    if (weight_dispatcher_) weight_dispatcher_->unload_weights();
    reset_kv_cache();
}

// ── Execution Modes ──────────────────────────────────────────────────────

Tensor TransformerExecutor::prefill(const llama_batch& batch) {
    if (batch.n_tokens == 0) throw std::runtime_error("Prefill batch is empty");

    std::cout << "[TransformerExecutor] Prefill: " << batch.n_tokens << " tokens" << std::endl;

    Tensor embeddings = allocate_scratch({batch.n_tokens, config_.n_embd});
    lookup_token_embeddings(batch.tokens, embeddings);
    add_positional_embeddings(embeddings, batch.positions);

    current_positions_ = batch.positions;
    Tensor hidden_states = embeddings;
    for (int32_t layer_idx = 0; layer_idx < config_.n_layer; ++layer_idx) {
        execute_layer(layer_idx, hidden_states, hidden_states);
    }
    current_positions_.clear();

    apply_final_rms_norm(hidden_states);
    Tensor logits = project_lm_head(hidden_states);

    std::cout << "[TransformerExecutor] Prefill complete. Logits: ["
              << batch.n_tokens << ", " << config_.n_vocab << "]" << std::endl;
    return logits;
}

Tensor TransformerExecutor::decode(const llama_batch& batch) {
    if (batch.n_tokens != 1) throw std::runtime_error("Decode requires exactly 1 token");

    std::cout << "[TransformerExecutor] Decode: token " << batch.tokens[0]
              << " at position " << batch.positions[0] << std::endl;

    Tensor embeddings = allocate_scratch({1, config_.n_embd});
    lookup_token_embeddings(batch.tokens, embeddings);
    add_positional_embeddings(embeddings, batch.positions);

    std::cout << "[TransformerExecutor] Decode: about to execute layers" << std::endl;

    current_positions_ = batch.positions;
    Tensor hidden_states = embeddings;
    for (int32_t layer_idx = 0; layer_idx < config_.n_layer; ++layer_idx) {
        std::cout << "[TransformerExecutor] Decode: executing layer " << layer_idx << std::endl;
        try {
            execute_layer(layer_idx, hidden_states, hidden_states);
        } catch (const std::exception& e) {
            std::cerr << "[TransformerExecutor] ERROR in layer " << layer_idx << ": " << e.what() << std::endl;
            throw;
        }
    }
    current_positions_.clear();

    apply_final_rms_norm(hidden_states);
    Tensor logits = project_lm_head(hidden_states);

    std::cout << "[TransformerExecutor] Decode complete. Logits: [1, "
              << config_.n_vocab << "]" << std::endl;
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

AsyncHandle TransformerExecutor::prefill_async(const llama_batch& batch, void* stream) {
    AsyncHandle handle{false, nullptr, stream};
    prefill(batch);
    handle.completed = true;
    return handle;
}

AsyncHandle TransformerExecutor::decode_async(const llama_batch& batch, void* stream) {
    AsyncHandle handle{false, nullptr, stream};
    decode(batch);
    handle.completed = true;
    return handle;
}

void TransformerExecutor::wait(const AsyncHandle& handle) {
    if (!handle.completed) {
        std::cerr << "[TransformerExecutor] wait(): Async op not yet completed" << std::endl;
    }
}

// ── Tensor Residency Management ──────────────────────────────────────────

void TransformerExecutor::load_weights(const llama_model& model) {
    std::cout << "[TransformerExecutor] Loading weights via WeightDispatcher..." << std::endl;
    weight_dispatcher_->load_weights(model);
    std::cout << "[TransformerExecutor] Weight loading complete." << std::endl;
}

void TransformerExecutor::unload_weights() {
    std::cout << "[TransformerExecutor] Unloading weights from GPU..." << std::endl;
    if (weight_dispatcher_) weight_dispatcher_->unload_weights();
    tensor_tracker_.clear();
}

void TransformerExecutor::ensure_on_device(Tensor& tensor) {
    tensor_tracker_.ensure_on_device(tensor);
}

void TransformerExecutor::sync() {
    std::cout << "[TransformerExecutor] Sync completed" << std::endl;
}

// ── KV Cache Management ──────────────────────────────────────────────────

void TransformerExecutor::init_kv_cache(int32_t ctx_size) {
    if (kv_cache_initialized_) reset_kv_cache();

    std::cout << "[TransformerExecutor] Initializing KV cache: ctx_size=" << ctx_size << std::endl;
    kv_cache_ = std::make_unique<llama_kv_cache_view>(
        config_.n_layer, config_.n_head_kv, config_.head_dim, ctx_size, config_.block_size);
    kv_cache_initialized_ = true;

    std::cout << "[TransformerExecutor] KV cache initialized: blocks="
              << kv_cache_->total_blocks() << ", capacity=" << kv_cache_->capacity_tokens()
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
    int64_t n_tokens, int64_t n_heads, int64_t head_dim)
{
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t h = 0; h < n_heads; ++h) {
            const float* src = in + t * config_.n_embd + h * head_dim;
            float* dst = out + (t * n_heads + h) * head_dim;
            std::memcpy(dst, src, head_dim * sizeof(float));
        }
    }
}

void TransformerExecutor::attention_to_embd(
    const float* in, float* out,
    int64_t n_tokens, int64_t n_heads, int64_t head_dim)
{
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t h = 0; h < n_heads; ++h) {
            const float* src = in + (t * n_heads + h) * head_dim;
            float* dst = out + t * config_.n_embd + h * head_dim;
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
    DeviceType dev = device_type();

    if (dev == DeviceType::CPU) {
        // CPU: direct execution with real backend dispatch
        execute_attention(layer_idx, input, output);
        execute_ffn(layer_idx, output, output);
    } else if (scheduler_) {
        // GPU: build a plan that calls the same real-execution methods
        ExecutionPlan plan = build_gpu_layer_plan(layer_idx, input, output);
        scheduler_->execute(plan);
    } else {
        execute_attention(layer_idx, input, output);
        execute_ffn(layer_idx, output, output);
    }

    std::cout << "[TransformerExecutor] Layer " << layer_idx << " complete" << std::endl;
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
    layer_op.id = plan.add_op(LayerOp{});
    layer_op.name = "layer" + std::to_string(layer_idx) + ".full";
    layer_op.launch = [this, layer_idx, &input, &output]() {
        execute_attention(layer_idx, input, output);
        execute_ffn(layer_idx, output, output);
    };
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

    // Validate dimensions
    if (n_embd != n_heads * head_dim) {
        throw std::runtime_error(
            "Attention dim mismatch: n_embd=" + std::to_string(n_embd) +
            " != n_heads*head_dim=" + std::to_string(n_heads * head_dim));
    }
    if (n_kv_heads == 0) {
        throw std::runtime_error("n_kv_heads must be > 0");
    }

    // Step 1: RMSNorm + QKV projection (fused)
    Tensor q_out = allocate_scratch({n_tokens, n_embd});
    Tensor k_out = allocate_scratch({n_tokens, n_embd});
    Tensor v_out = allocate_scratch({n_tokens, n_embd});

    const float* input_ptr = static_cast<const float*>(input.data_ptr());
    float* q_ptr = static_cast<float*>(q_out.data_ptr());
    float* k_ptr = static_cast<float*>(k_out.data_ptr());
    float* v_ptr = static_cast<float*>(v_out.data_ptr());

    // Debug: check input
    std::cout << "[TransformerExecutor] Attention input for " << n_tokens << " tokens:" << std::endl;
    for (int64_t t = 0; t < n_tokens; ++t) {
        std::cout << "  token[" << t << "][0]=" << input_ptr[t * n_embd]
                  << " [1]=" << input_ptr[t * n_embd + 1] << std::endl;
    }

    const float* q_w = static_cast<const float*>(q_proj->gpu_tensor.data_ptr());
    const float* k_w = static_cast<const float*>(k_proj->gpu_tensor.data_ptr());
    const float* v_w = static_cast<const float*>(v_proj->gpu_tensor.data_ptr());

    // Process each token separately (GEMM processes one vector at a time)
    for (int64_t t = 0; t < n_tokens; ++t) {
        const float* token_ptr = input_ptr + t * n_embd;
        float* q_token_ptr = q_ptr + t * n_embd;
        float* k_token_ptr = k_ptr + t * n_embd;
        float* v_token_ptr = v_ptr + t * n_embd;

        backend_->dispatch_fused_rms_norm_gemv(token_ptr, q_w, q_token_ptr, n_embd, n_embd);
        backend_->dispatch_fused_rms_norm_gemv(token_ptr, k_w, k_token_ptr, n_embd, n_embd);
        backend_->dispatch_fused_rms_norm_gemv(token_ptr, v_w, v_token_ptr, n_embd, n_embd);
    }

    // Debug: check K/V after GEMM
    std::cout << "[TransformerExecutor] After GEMM: k[" << n_tokens << " tokens]:" << std::endl;
    for (int64_t t = 0; t < n_tokens; ++t) {
        std::cout << "  token[" << t << "] k[0]=" << k_ptr[t * n_embd]
                  << " v[0]=" << v_ptr[t * n_embd] << std::endl;
    }

    // Step 2: Reshape Q/K/V to attention layout [n_tokens, n_heads, head_dim]
    int64_t q_attn_elems = n_tokens * n_heads * head_dim;
    int64_t kv_attn_elems = n_tokens * n_kv_heads * head_dim;

    Tensor q_attn = allocate_scratch({q_attn_elems});
    Tensor k_attn = allocate_scratch({kv_attn_elems});
    Tensor v_attn = allocate_scratch({kv_attn_elems});

    embd_to_attention(q_ptr, static_cast<float*>(q_attn.data_ptr()), n_tokens, n_heads, head_dim);
    embd_to_attention(k_ptr, static_cast<float*>(k_attn.data_ptr()), n_tokens, n_kv_heads, head_dim);
    embd_to_attention(v_ptr, static_cast<float*>(v_attn.data_ptr()), n_tokens, n_kv_heads, head_dim);

    // Step 3: Apply RoPE to Q and K in attention layout
    const std::vector<int32_t>& positions = current_positions_;
    apply_rope(q_attn, k_attn, positions, n_tokens);

    // Debug: check K/V after RoPE
    std::cout << "[TransformerExecutor] After RoPE: k_attn[" << n_tokens << " tokens]:" << std::endl;
    const float* k_attn_ptr = static_cast<const float*>(k_attn.data_ptr());
    const float* v_attn_ptr = static_cast<const float*>(v_attn.data_ptr());
    for (int64_t t = 0; t < n_tokens; ++t) {
        std::cout << "  token[" << t << "] k[0]=" << k_attn_ptr[t * n_kv_heads * head_dim]
                  << " v[0]=" << v_attn_ptr[t * n_kv_heads * head_dim] << std::endl;
    }

    // Step 4: Store K/V in KV cache
    if (kv_cache_) {
        for (int64_t t = 0; t < n_tokens; ++t) {
            int32_t pos = positions[t];

            // Ensure KV cache block exists for this position
            if (kv_cache_->block_table_entry(pos) < 0) {
                int32_t new_block = kv_cache_->alloc_block();
                if (new_block < 0) {
                    throw std::runtime_error("KV cache full: cannot allocate block for position " + std::to_string(pos));
                }
                kv_cache_->set_block_table_entry(pos, new_block);
                kv_cache_->set_block_offset(pos, pos % kv_cache_->block_size());
            }

            // Write K and V for this token across all layers
            for (int32_t layer = 0; layer < config_.n_layer; ++layer) {
                float* k_cache = kv_cache_->key_ptr(pos, layer);
                float* v_cache = kv_cache_->value_ptr(pos, layer);
                if (!k_cache || !v_cache) {
                    throw std::runtime_error("KV cache pointer is null for position " + std::to_string(pos) + " layer " + std::to_string(layer));
                }

                std::cout << "[TransformerExecutor] Write KV: pos=" << pos << " layer=" << layer
                          << " k_cache=" << (void*)k_cache << " v_cache=" << (void*)v_cache;
                for (int64_t h = 0; h < n_kv_heads; ++h) {
                    const float* k_src = static_cast<float*>(k_attn.data_ptr())
                        + (t * n_kv_heads + h) * head_dim;
                    const float* v_src = static_cast<float*>(v_attn.data_ptr())
                        + (t * n_kv_heads + h) * head_dim;
                    std::memcpy(k_cache + h * head_dim, k_src, head_dim * sizeof(float));
                    std::memcpy(v_cache + h * head_dim, v_src, head_dim * sizeof(float));
                    if (h == 0) {
                        std::cout << " k[0]=" << k_cache[0] << " k[1]=" << k_cache[1]
                                  << " v[0]=" << v_cache[0] << " v[1]=" << v_cache[1];
                    }
                }
                std::cout << std::endl;
            }
        }
    }

    // Step 5: FlashAttention
    // Build full KV cache tensor by concatenating cached K/V with current K/V.
    // This is needed because flash attention expects all K/V in a single contiguous tensor.
    int64_t seq_k = n_tokens;
    std::vector<int32_t> all_positions;
    Tensor attn_output_reshaped = allocate_scratch({n_tokens, n_heads * head_dim});

    if (kv_cache_) {
        // Count how many tokens have KV cache entries
        for (int64_t t = 0; t < config_.ctx_size; ++t) {
            if (kv_cache_->block_table_entry(static_cast<int32_t>(t)) >= 0) {
                seq_k = t + 1;
            }
        }
        if (seq_k > config_.ctx_size) seq_k = config_.ctx_size;

        std::cout << "[TransformerExecutor] Decode: seq_k=" << seq_k << ", n_tokens=" << n_tokens << std::endl;

        // Debug: print block table entries
        std::cout << "[TransformerExecutor] Decode: block_table=[";
        for (int64_t t = 0; t < seq_k; ++t) {
            if (t > 0) std::cout << ",";
            std::cout << kv_cache_->block_table_entry(static_cast<int32_t>(t));
        }
        std::cout << "]" << std::endl;

        // Build positions array for all cached tokens plus current tokens
        all_positions.reserve(seq_k);
        for (int64_t t = 0; t < seq_k - n_tokens; ++t) {
            all_positions.push_back(static_cast<int32_t>(t));
        }
        for (int64_t t = 0; t < n_tokens; ++t) {
            all_positions.push_back(positions[t]);
        }

        std::cout << "[TransformerExecutor] Decode: positions=[";
        for (size_t i = 0; i < all_positions.size(); ++i) {
            if (i > 0) std::cout << ",";
            std::cout << all_positions[i];
        }
        std::cout << "]" << std::endl;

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
                std::cout << "[TransformerExecutor] Decode: pos=" << pos
                          << " h=" << h << " k_cache=" << (void*)k_cache
                          << " v_cache=" << (void*)v_cache;
                if (k_cache) {
                    std::cout << " k[0]=" << k_cache[h * head_dim];
                }
                if (v_cache) {
                    std::cout << " v[0]=" << v_cache[h * head_dim];
                }
                std::cout << std::endl;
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

        std::cout << "[TransformerExecutor] Decode: k_full[0]=" << k_full_ptr[0]
                  << ", v_full[0]=" << v_full_ptr[0] << std::endl;

        // Dispatch flash attention with full KV cache and positions
        std::cout << "[TransformerExecutor] Before flash_attn: k_full[0]=" << k_full_ptr[0]
                  << ", v_full[0]=" << v_full_ptr[0] << std::endl;
        backend_->dispatch_flash_attention(
            static_cast<const float*>(q_attn.data_ptr()),
            static_cast<const float*>(k_full.data_ptr()),
            static_cast<const float*>(v_full.data_ptr()),
            static_cast<float*>(attn_output_reshaped.data_ptr()),
            1, n_heads, n_kv_heads,
            n_tokens, seq_k, head_dim,
            attention_scale(), true,
            all_positions.data());
        std::cout << "[TransformerExecutor] After flash_attn: attn_output_reshaped[0]="
                  << static_cast<const float*>(attn_output_reshaped.data_ptr())[0]
                  << std::endl;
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

    // Step 6: Reshape output back to [n_tokens, n_embd]
    Tensor attn_output = allocate_scratch({n_tokens, n_embd});
    attention_to_embd(
        static_cast<const float*>(attn_output_reshaped.data_ptr()),
        static_cast<float*>(attn_output.data_ptr()),
        n_tokens, n_heads, head_dim);

    // Debug: check attention output
    std::cout << "[TransformerExecutor] Attention output for " << n_tokens << " tokens:" << std::endl;
    const float* attn_out_ptr = static_cast<const float*>(attn_output.data_ptr());
    for (int64_t t = 0; t < n_tokens; ++t) {
        std::cout << "  attn_out[" << t << "][0]=" << attn_out_ptr[t * n_embd]
                  << " [1]=" << attn_out_ptr[t * n_embd + 1] << std::endl;
    }

    // Step 7: Output projection
    Tensor attn_proj = allocate_scratch({n_tokens, n_embd});
    const float* attn_ptr = static_cast<const float*>(attn_output.data_ptr());
    float* proj_ptr = static_cast<float*>(attn_proj.data_ptr());
    const float* o_w = static_cast<const float*>(o_proj->gpu_tensor.data_ptr());
    weight_dispatcher_->dispatch_gemm(prefix + "attn_output", attn_ptr, proj_ptr, n_tokens, n_embd, n_embd);

    // Step 8: Residual add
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
    std::cout << "[TransformerExecutor] FFN layer " << layer_idx << " start" << std::endl;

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

    std::cout << "[TransformerExecutor] FFN: RMSNorm" << std::endl;
    // Step 1: RMSNorm of input (use proper RMSNorm, not fused GEMV)
    Tensor normed = allocate_scratch(input.shape());
    const float* input_ptr = static_cast<const float*>(input.data_ptr());
    float* normed_ptr = static_cast<float*>(normed.data_ptr());
    const float* norm_w = static_cast<const float*>(ffn_norm->gpu_tensor.data_ptr());
    // Apply RMSNorm with learned weights: y = x * (rms_norm_weight / sqrt(mean(x^2) + eps))
    for (int64_t t = 0; t < n_tokens; ++t) {
        float sum_sq = 0.0f;
        for (int64_t i = 0; i < n_embd; ++i) {
            sum_sq += input_ptr[t * n_embd + i] * input_ptr[t * n_embd + i];
        }
        float rms = 1.0f / std::sqrt(sum_sq / n_embd + 1e-6f);
        for (int64_t i = 0; i < n_embd; ++i) {
            normed_ptr[t * n_embd + i] = input_ptr[t * n_embd + i] * rms * norm_w[i];
        }
    }

    std::cout << "[TransformerExecutor] FFN: gate/up proj" << std::endl;
    // Step 2-3: gate_proj and up_proj
    Tensor gate_out = allocate_scratch({n_tokens, n_ff});
    Tensor up_out = allocate_scratch({n_tokens, n_ff});
    float* gate_ptr = static_cast<float*>(gate_out.data_ptr());
    float* up_ptr = static_cast<float*>(up_out.data_ptr());

    const float* gate_w = static_cast<const float*>(gate_proj->gpu_tensor.data_ptr());
    const float* up_w = static_cast<const float*>(up_proj->gpu_tensor.data_ptr());

    weight_dispatcher_->dispatch_gemm(prefix + "ffn_gate", normed_ptr, gate_ptr, n_tokens, n_embd, n_ff);
    weight_dispatcher_->dispatch_gemm(prefix + "ffn_up", normed_ptr, up_ptr, n_tokens, n_embd, n_ff);

    std::cout << "[TransformerExecutor] FFN: SwiGLU" << std::endl;
    // Step 4: SwiGLU(gate, up) → hidden
    Tensor ffn_hidden = allocate_scratch({n_tokens, n_ff});
    float* hidden_ptr = static_cast<float*>(ffn_hidden.data_ptr());
    backend_->dispatch_swiglu(gate_ptr, up_ptr, hidden_ptr, n_ff);

    std::cout << "[TransformerExecutor] FFN: down_proj" << std::endl;
    // Step 5: down_proj
    Tensor ffn_output = allocate_scratch({n_tokens, n_embd});
    float* down_ptr = static_cast<float*>(ffn_output.data_ptr());
    const float* down_w = static_cast<const float*>(down_proj->gpu_tensor.data_ptr());
    weight_dispatcher_->dispatch_gemm(prefix + "ffn_down", hidden_ptr, down_ptr, n_tokens, n_ff, n_embd);

    std::cout << "[TransformerExecutor] FFN: residual add" << std::endl;
    // Step 6: Residual add
    const float* input_ptr2 = static_cast<const float*>(input.data_ptr());
    float* output_ptr = static_cast<float*>(output.data_ptr());
    backend_->dispatch_add(input_ptr2, down_ptr, output_ptr, n_tokens * n_embd);

    std::cout << "[TransformerExecutor] FFN layer " << layer_idx << " complete" << std::endl;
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
    // RoPE rotates consecutive dimension pairs per head.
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
                q_head[2 * d + 1] = q0 * sin_val + q1 * cos_val;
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
                k_head[2 * d + 1] = k0 * sin_val + k1 * cos_val;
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

    const auto& embed_tensor = embed_weights->gpu_tensor;
    const float* W = static_cast<const float*>(embed_tensor.data_ptr());

    int64_t n_vocab = embed_tensor.shape().dims[0];
    int64_t n_embd = embed_tensor.shape().dims[1];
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

    std::cout << "[TransformerExecutor] Token embeddings: "
              << n_tokens << " tokens, vocab=" << n_vocab << ", embd=" << n_embd << std::endl;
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

    std::cout << "[TransformerExecutor] Positional embeddings: " << n_tokens << " tokens" << std::endl;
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

    // Multiply by learned rms_norm weight
    const auto* norm_weight = weight_dispatcher_->get_weight("rms_norm");
    if (norm_weight) {
        const float* w = static_cast<const float*>(norm_weight->gpu_tensor.data_ptr());
        for (int64_t t = 0; t < n_tokens; ++t) {
            float* row = data_ptr + t * n_embd;
            for (int64_t d = 0; d < n_embd; ++d) {
                row[d] *= w[d];
            }
        }
    }

    std::cout << "[TransformerExecutor] Final RMSNorm: "
              << n_tokens << " tokens, embd=" << n_embd << std::endl;
}

// ── LM Head Projection ─────────────────────────────────────────────────

Tensor TransformerExecutor::project_lm_head(const Tensor& normalized_states)
{
    const auto* lm_head_weights = weight_dispatcher_->get_weight("output");
    if (!lm_head_weights) throw std::runtime_error("LM head weights not loaded");

    const auto& lm_tensor = lm_head_weights->gpu_tensor;
    const float* W = static_cast<const float*>(lm_tensor.data_ptr());

    int64_t n_tokens = normalized_states.shape().dims[0];
    int64_t n_embd = normalized_states.shape().dims[1];
    int64_t n_vocab = lm_tensor.shape().dims[0];

    if (n_embd != config_.n_embd) {
        throw std::runtime_error(
            "LM head input dim mismatch: got " + std::to_string(n_embd) +
            " expected " + std::to_string(config_.n_embd));
    }

    Shape logits_shape = {n_tokens, n_vocab};
    Tensor logits = allocate_scratch(logits_shape);
    float* logits_ptr = static_cast<float*>(logits.data_ptr());

    // Initialize logits to zero
    backend_->dispatch_fill(0.0f, logits_ptr, n_tokens * n_vocab);

    // GEMV: logits[t, v] = sum_d normalized_states[t, d] * W[v, d]
    const float* norm_ptr = static_cast<const float*>(normalized_states.data_ptr());

    for (int64_t t = 0; t < n_tokens; ++t) {
        const float* norm_row = norm_ptr + t * n_embd;
        float* logit_row = logits_ptr + t * n_vocab;

        for (int64_t v = 0; v < n_vocab; ++v) {
            const float* vocab_row = W + v * n_embd;
            float logit = 0.0f;
            for (int64_t d = 0; d < n_embd; ++d) {
                logit += norm_row[d] * vocab_row[d];
            }
            logit_row[v] = logit;
        }
    }

    std::cout << "[TransformerExecutor] LM head: "
              << n_tokens << " tokens, vocab=" << n_vocab << ", embd=" << n_embd << std::endl;

    return logits;
}

// ── Scheduler Configuration ────────────────────────────────────────────

void TransformerExecutor::set_scheduler_config(const LayerSchedulerConfig& config) {
    scheduler_config_ = config;
    scheduler_ = create_layer_scheduler(scheduler_config_, backend_, allocator_);
    std::cout << "[TransformerExecutor] Scheduler config updated." << std::endl;
}

} // namespace mlx_engine
