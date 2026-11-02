#include "tekom/model/llama_context.h"
#include "tekom/model/llama_scheduler.h"
#include "tekom/backend/cpu/cpu_allocator.h"
#include "tekom/backend/backend_factory.h"
#include "tekom/runtime/transformer_executor.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <chrono>
#include <iostream>

namespace tekom {

// ─── llama_kv_cache_view ───────────────────────────────────────────────

llama_kv_cache_view::llama_kv_cache_view(int32_t n_layer, int32_t n_head_kv,
                                          int32_t head_dim, int32_t max_tokens,
                                          int32_t block_size)
    : n_layer_(n_layer), n_head_kv_(n_head_kv), head_dim_(head_dim),
      block_size_(block_size), cache_type_("f16") {
    if (n_layer <= 0) n_layer = 1;
    if (n_head_kv <= 0) n_head_kv = 1;
    if (head_dim <= 0) head_dim = 128;
    if (max_tokens <= 0) max_tokens = 4096;
    if (block_size <= 0) block_size = 16;
    total_blocks_ = (max_tokens + block_size - 1) / block_size;

    int32_t kv_per_token = n_layer_ * n_head_kv_ * head_dim_;
    int32_t kv_per_block = kv_per_token * block_size;

    blocks_.resize(total_blocks_);
    block_table_.resize(max_tokens, -1);
    block_offsets_.resize(max_tokens, 0);

    for (int32_t i = 0; i < total_blocks_; ++i) {
        blocks_[i] = std::make_shared<llama_kv_block>();
        blocks_[i]->key.resize(kv_per_block);
        blocks_[i]->value.resize(kv_per_block);
        // Start in the free pool: mark freed so used_blocks() counts them as
        // available. alloc_block() clears the flag when a block is assigned.
        blocks_[i]->freed = true;
        blocks_[i]->ref_count = 0;
        free_list_.push_back(i);
    }
}

llama_kv_cache_view::~llama_kv_cache_view() {
    clear();
}

int32_t llama_kv_cache_view::kv_elem_per_token_per_layer() const {
    return n_head_kv_ * head_dim_;
}

int32_t llama_kv_cache_view::kv_elem_per_token() const {
    return n_layer_ * n_head_kv_ * head_dim_;
}

int32_t llama_kv_cache_view::alloc_block() {
    if (free_list_.empty()) {
        return -1;
    }
    if (getenv("TEKOM_KV")&&free_list_.size()<8)std::cerr<<"[ALLOC] taking last "<<free_list_.size()<<" free blocks\n";
    int32_t block_idx = free_list_.back();
    free_list_.pop_back();

    blocks_[block_idx]->freed = false;
    blocks_[block_idx]->ref_count = 1;
    return block_idx;
}

void llama_kv_cache_view::free_block(int32_t block_idx) {
    if (block_idx < 0 || block_idx >= total_blocks_) return;
    if (blocks_[block_idx]->ref_count <= 0) return;

    if (blocks_[block_idx]->ref_count == 1) {
        // Zero out the block data
        std::fill(blocks_[block_idx]->key.begin(), blocks_[block_idx]->key.end(), 0.0f);
        std::fill(blocks_[block_idx]->value.begin(), blocks_[block_idx]->value.end(), 0.0f);
        blocks_[block_idx]->freed = true;
        free_list_.push_back(block_idx);
    } else {
        blocks_[block_idx]->ref_count--;
    }
}

void llama_kv_cache_view::inc_ref(int32_t block_idx) {
    if (block_idx >= 0 && block_idx < total_blocks_) {
        blocks_[block_idx]->ref_count++;
    }
}

void llama_kv_cache_view::dec_ref(int32_t block_idx) {
    if (block_idx >= 0 && block_idx < total_blocks_) {
        blocks_[block_idx]->ref_count--;
        if (blocks_[block_idx]->ref_count <= 0) {
            free_block(block_idx);
        }
    }
}

float* llama_kv_cache_view::key_ptr(int32_t token_idx, int32_t layer) {
    int32_t block_idx = block_table_[token_idx];
    if (block_idx < 0) return nullptr;

    int32_t offset = block_offsets_[token_idx];
    int32_t kv_per_token = kv_elem_per_token();
    int32_t kv_per_layer = kv_elem_per_token_per_layer();
    int32_t base = offset * kv_per_token + layer * kv_per_layer;
    return blocks_[block_idx]->key.data() + base;
}

const float* llama_kv_cache_view::key_ptr(int32_t token_idx, int32_t layer) const {
    int32_t block_idx = block_table_[token_idx];
    if (block_idx < 0) return nullptr;

    int32_t offset = block_offsets_[token_idx];
    int32_t kv_per_token = kv_elem_per_token();
    int32_t kv_per_layer = kv_elem_per_token_per_layer();
    int32_t base = offset * kv_per_token + layer * kv_per_layer;
    return blocks_[block_idx]->key.data() + base;
}

float* llama_kv_cache_view::value_ptr(int32_t token_idx, int32_t layer) {
    int32_t block_idx = block_table_[token_idx];
    if (block_idx < 0) return nullptr;

    int32_t offset = block_offsets_[token_idx];
    int32_t kv_per_token = kv_elem_per_token();
    int32_t kv_per_layer = kv_elem_per_token_per_layer();
    int32_t base = offset * kv_per_token + layer * kv_per_layer;
    return blocks_[block_idx]->value.data() + base;
}

const float* llama_kv_cache_view::value_ptr(int32_t token_idx, int32_t layer) const {
    int32_t block_idx = block_table_[token_idx];
    if (block_idx < 0) return nullptr;

    int32_t offset = block_offsets_[token_idx];
    int32_t kv_per_token = kv_elem_per_token();
    int32_t kv_per_layer = kv_elem_per_token_per_layer();
    int32_t base = offset * kv_per_token + layer * kv_per_layer;
    return blocks_[block_idx]->value.data() + base;
}

int32_t llama_kv_cache_view::block_table_entry(int32_t token_idx) const {
    if (token_idx < 0 || token_idx >= static_cast<int32_t>(block_table_.size())) return -1;
    return block_table_[token_idx];
}

int32_t llama_kv_cache_view::used_blocks() const {
    int32_t count = 0;
    for (int32_t i = 0; i < total_blocks_; ++i) {
        if (!blocks_[i]->freed) count++;
    }
    return count;
}

size_t llama_kv_cache_view::memory_used_bytes() const {
    size_t elems_per_token = static_cast<size_t>(n_layer_) * n_head_kv_ * head_dim_ * 2; // key + value
    return static_cast<size_t>(used_blocks()) * block_size_ * elems_per_token * sizeof(float);
}

size_t llama_kv_cache_view::memory_total_bytes() const {
    size_t elems_per_token = static_cast<size_t>(n_layer_) * n_head_kv_ * head_dim_ * 2;
    return static_cast<size_t>(total_blocks_) * block_size_ * elems_per_token * sizeof(float);
}

void llama_kv_cache_view::clear() {
    for (auto& block : blocks_) {
        std::fill(block->key.begin(), block->key.end(), 0.0f);
        std::fill(block->value.begin(), block->value.end(), 0.0f);
        block->freed = true;
        block->ref_count = 1;
    }
    free_list_.clear();
    for (int32_t i = 0; i < total_blocks_; ++i) {
        free_list_.push_back(i);
    }
    std::fill(block_table_.begin(), block_table_.end(), -1);
    std::fill(block_offsets_.begin(), block_offsets_.end(), 0);
    next_block_idx_ = 0;
}

bool llama_kv_cache_view::defrag(float threshold) {
    // Simple defragmentation: move all used blocks to the front
    int32_t write_pos = 0;
    for (int32_t read_pos = 0; read_pos < total_blocks_; ++read_pos) {
        if (!blocks_[read_pos]->freed) {
            if (write_pos != read_pos) {
                blocks_[write_pos] = blocks_[read_pos];
                blocks_[write_pos]->freed = false;
                blocks_[read_pos] = std::make_shared<llama_kv_block>();
                blocks_[read_pos]->freed = true;
            }
            write_pos++;
        }
    }
    free_list_.clear();
    for (int32_t i = write_pos; i < total_blocks_; ++i) {
        free_list_.push_back(i);
    }
    return true;
}

// ─── llama_batch ───────────────────────────────────────────────────────

llama_batch llama_batch::init(int32_t n_tokens_max, int32_t n_seq_max) {
    llama_batch batch;
    batch.tokens.reserve(n_tokens_max);
    batch.positions.reserve(n_tokens_max);
    batch.seq_ids.reserve(n_tokens_max);
    batch.logits.reserve(n_tokens_max);
    batch.n_tokens = 0;
    return batch;
}

void llama_batch::add_token(uint32_t token, int32_t pos, int32_t seq_id, bool logit) {
    tokens.push_back(token);
    positions.push_back(pos);
    seq_ids.push_back(seq_id);
    logits.push_back(logit);
    n_tokens++;
}

void llama_batch::clear() {
    tokens.clear();
    positions.clear();
    seq_ids.clear();
    logits.clear();
    n_tokens = 0;
}

// ─── llama_sampler ─────────────────────────────────────────────────────

llama_sampler::llama_sampler(const llama_sampling_params& params)
    : params_(params), rng_(params_.temperature > 0 ? 42 : 0) {
}

llama_sampler::~llama_sampler() {
}

void llama_sampler::init(const float* logits, int32_t n_vocab) {
    n_vocab_ = n_vocab;
    candidates_.resize(n_vocab);
    for (int32_t i = 0; i < n_vocab; ++i) {
        candidates_[i].id = i;
        candidates_[i].logit = logits[i];
        candidates_[i].p = 0.0f;
    }
}

void llama_sampler::apply_top_k() {
    if (params_.top_k <= 0 || static_cast<int32_t>(candidates_.size()) <= params_.top_k) {
        return;
    }
    int32_t k = std::min(params_.top_k, n_vocab_);

    // Partial sort to find the k-th highest logit
    std::partial_sort(candidates_.begin(), candidates_.begin() + k, candidates_.end(),
        [](const llama_token_data& a, const llama_token_data& b) {
            return a.logit > b.logit;
        });

    float kth_logit = candidates_[k - 1].logit;

    // Zero out everything below the k-th
    for (int32_t i = k; i < n_vocab_; ++i) {
        candidates_[i].logit = -INFINITY;
    }
    candidates_.resize(n_vocab_);
}

void llama_sampler::apply_top_p() {
    if (params_.top_p >= 1.0f) return;

    // Sort by logit descending
    std::sort(candidates_.begin(), candidates_.end(),
        [](const llama_token_data& a, const llama_token_data& b) {
            return a.logit > b.logit;
        });

    // Compute softmax probabilities
    float max_logit = candidates_[0].logit;
    float sum_exp = 0.0f;
    for (auto& c : candidates_) {
        sum_exp += std::exp(c.logit - max_logit);
    }

    float cumulative = 0.0f;
    int32_t cutoff_idx = static_cast<int32_t>(candidates_.size());

    for (int32_t i = 0; i < n_vocab_; ++i) {
        float p = std::exp(candidates_[i].logit - max_logit) / sum_exp;
        cumulative += p;
        if (cumulative > params_.top_p) {
            cutoff_idx = i + 1;
            break;
        }
    }

    // Zero out tokens beyond cutoff
    for (int32_t i = cutoff_idx; i < n_vocab_; ++i) {
        candidates_[i].logit = -INFINITY;
    }
}

void llama_sampler::apply_min_p() {
    if (params_.min_p <= 0.0f) return;

    // Find max logit
    float max_logit = -INFINITY;
    for (auto& c : candidates_) {
        if (c.logit > max_logit) max_logit = c.logit;
    }

    // Compute max probability
    float max_exp = std::exp(max_logit - max_logit); // = 1.0
    float sum_exp = 0.0f;
    for (auto& c : candidates_) {
        sum_exp += std::exp(c.logit - max_logit);
    }
    float min_prob = params_.min_p * max_exp / sum_exp;

    // Filter by min probability threshold
    int32_t write = 0;
    for (int32_t i = 0; i < n_vocab_; ++i) {
        float p = std::exp(candidates_[i].logit - max_logit) / sum_exp;
        if (p >= min_prob) {
            if (write != i) candidates_[write] = candidates_[i];
            write++;
        } else {
            candidates_[i].logit = -INFINITY;
        }
    }
}

void llama_sampler::apply_temperature() {
    if (params_.temperature <= 0.0f) return;
    float inv_temp = 1.0f / params_.temperature;
    for (auto& c : candidates_) {
        c.logit *= inv_temp;
    }
}

void llama_sampler::apply_grammar() {
    if (params_.grammar.empty()) return;
    if (!grammar_.initialized) {
        build_grammar();
    }

    // For each candidate, check if it's allowed by the grammar
    for (auto& c : candidates_) {
        bool allowed = true;
        mask_grammar(c.id, allowed);
        if (!allowed) {
            c.logit = -INFINITY;
        }
    }
}

void llama_sampler::softmax() {
    float max_logit = -INFINITY;
    for (auto& c : candidates_) {
        if (c.logit > max_logit) max_logit = c.logit;
    }

    float sum_exp = 0.0f;
    for (auto& c : candidates_) {
        sum_exp += std::exp(c.logit - max_logit);
    }

    for (auto& c : candidates_) {
        c.p = std::exp(c.logit - max_logit) / sum_exp;
    }
}

uint32_t llama_sampler::sample() {
    apply_top_k();
    apply_top_p();
    apply_min_p();
    apply_temperature();
    apply_grammar();
    softmax();

    // Sample from the distribution
    float r = static_cast<float>(rng_next()) / static_cast<float>(UINT64_MAX);
    float cumulative = 0.0f;

    for (auto& c : candidates_) {
        cumulative += c.p;
        if (r <= cumulative) {
            return c.id;
        }
    }

    // Fallback: return last token
    return candidates_.back().id;
}

void llama_sampler::reset() {
    candidates_.clear();
    prev_tokens_.clear();
    grammar_.stack.clear();
    grammar_.pos = 0;
    grammar_.initialized = false;
}

void llama_sampler::accept(uint32_t token_id) {
    prev_tokens_.push_back(token_id);
    int32_t n_prev = static_cast<int32_t>(prev_tokens_.size());

    // Apply grammar state transition
    if (grammar_.initialized && !params_.grammar.empty()) {
        grammar_.stack.push_back(token_id);
        grammar_.pos++;
    }

    // Apply repetition penalty
    if (params_.penalty_repeat > 1.0f && params_.penalty_range > 0) {
        int32_t start = std::max(0, n_prev - params_.penalty_range);
        for (int32_t i = start; i < n_prev; ++i) {
            if (prev_tokens_[i] == token_id) {
                for (auto& c : candidates_) {
                    if (c.id == token_id) {
                        if (c.logit > 0) {
                            c.logit *= params_.penalty_repeat;
                        } else {
                            c.logit *= (1.0f / params_.penalty_repeat);
                        }
                    }
                }
            }
        }
    }
}

void llama_sampler::build_grammar() {
    // Simplified GBNF parser — builds a basic state machine
    // Full implementation would parse the complete GBNF grammar spec
    grammar_.initialized = true;
    grammar_.stack.clear();
    grammar_.pos = 0;

    // Default: allow all tokens (no constraint active)
    // A full implementation would parse rules like:
    //   root ::= object
    //   object ::= "{" whitespace pair ("," whitespace pair)* "}"
    // and build a finite automaton for token-level validation
}

void llama_sampler::mask_grammar(uint32_t token_id, bool& allowed) {
    // Simplified: in a full implementation, this would check the token
    // against the current state of the GBNF grammar automaton
    allowed = true; // Default: all tokens allowed
}

uint64_t llama_sampler::rng_next() {
    // Simple xorshift64 PRNG
    rng_ ^= rng_ >> 12;
    rng_ ^= rng_ << 25;
    rng_ ^= rng_ >> 27;
    return (rng_ * 0x2545F4914F6CDD1D) >> 33;
}

// ─── llama_context ─────────────────────────────────────────────────────

llama_context::llama_context(std::shared_ptr<llama_model> model, int32_t ctx_size)
    : model_(model), ctx_size_(ctx_size)
{
    // Use defaults if model metadata is unavailable (demo mode)
    int32_t n_layer = model->n_layer();
    int32_t n_head_kv = model->n_head_kv();
    int32_t n_embd = model->n_embd();
    int32_t n_head = model->n_head();

    if (n_layer == 0) n_layer = 1;
    if (n_head_kv == 0) n_head_kv = 1;
    if (n_embd == 0) n_embd = 128;
    if (n_head == 0) n_head = 1;

    int32_t head_dim = n_embd / n_head;
    if (head_dim == 0) head_dim = 128;
    // Some archs (e.g. MiniCPM) use a head_dim such that n_head*head_dim != n_embd:
    // the QKV projection runs in a wider space (q_dim = n_head*head_dim) and the
    // O projection maps it back to n_embd. Deriving head_dim as n_embd/n_head (the
    // standard-Llama assumption) misconfigures QKV widths, RoPE, the attention
    // scale, and the KV-cache size. Instead read the true attention width from the
    // O projection's input dim (attn_output weight is [n_head*head_dim, n_embd],
    // stored innermost-first -> shape[0] = n_head*head_dim) and divide by n_head.
    // Falls back to n_embd/n_head when the tensor is absent (demo/synthetic models).
    const llama_tensor_info* o_info = model->get_tensor_info("blk.0.attn_output.weight");
    if (o_info && o_info->shape.size() >= 1 && n_head > 0 &&
        o_info->shape[0] % n_head == 0 && o_info->shape[0] / n_head > 0) {
        head_dim = static_cast<int32_t>(o_info->shape[0] / n_head);
    }

    // Re-initialize kv_cache_ with computed values
    kv_cache_ = llama_kv_cache_view(n_layer, n_head_kv, head_dim, ctx_size);

    if (model->kv_cache_type() != "f16") {
        kv_cache_.set_cache_type(model->kv_cache_type());
    }

    // ── Initialize the TransformerExecutor for real inference ──
    // The executor loads model weights and executes the full forward pass:
    //   Embedding → Transformer Layers → Final RMSNorm → LM Head → Logits
    // The backend is selected from the BackendFactory based on available
    // hardware (CUDA > Metal > CPU); CPU is the universal fallback.
    try {
        // The executor stores a raw pointer to the backend, so the backend
        // must outlive the executor. The BackendFactory is a process-lifetime
        // singleton, which guarantees this.
        IBackend* backend = BackendFactory::instance().best_backend();
        std::cout << "[llama_context] Selected backend: " << backend->backend_id() << std::endl;

        // Weights and the prefill scratch must land on the backend's own
        // device, so use the backend's allocator. It is non-owning: the
        // factory backend is a process-lifetime singleton, so a shared_ptr
        // with a no-op deleter keeps Buffer's shared_ptr<IMemoryAllocator>
        // working without taking ownership. If the backend reports no device
        // allocator (e.g. Metal unavailable), fall back to a local host
        // allocator.
        IMemoryAllocator* backend_alloc = backend->allocator();
        if (backend_alloc) {
            executor_allocator_ = std::shared_ptr<IMemoryAllocator>(
                backend_alloc, [](IMemoryAllocator*) {});
        } else {
            executor_allocator_ = std::make_shared<CpuMemoryAllocator>();
        }

        TransformerExecutorConfig exec_config;
        exec_config.n_layer = n_layer;
        exec_config.n_embd = n_embd;
        exec_config.n_head = n_head;
        exec_config.n_head_kv = n_head_kv;
        exec_config.n_ff = model->n_ff();
        exec_config.n_vocab = model->n_vocab();
        exec_config.ctx_size = ctx_size;
        exec_config.head_dim = head_dim;
        exec_config.block_size = kv_cache_.block_size();
        exec_config.rope_freq_base = model->rope_freq_base();
        exec_config.rope_freq_scale = model->rope_freq_scale();
        // LFM2 (and similar hybrid archs) use RoPE only — no additive
        // sinusoidal positional embeddings — so suppress them. The shortconv/
        // attention routing inside the executor is by weight presence, so no
        // further arch-specific wiring is needed here.
        exec_config.is_lfm2 = (model->meta().arch_id == llama_arch::LFM2);
        // Positional-embedding policy is driven by the arch, not by "not LFM2":
        // only the classic GPT-2/GPT-J/BLOOM/GPT-bigcode family adds positional
        // embeddings to the token embedding.  Every RoPE-based arch (the entire
        // Llama family, incl. MiniCPM5) derives position from RoPE applied to
        // Q/K inside the attention blocks, so NO additive positional embedding
        // may be added here — doing so corrupts the input (a classic failure:
        // at position 0 the sinusoid is [0,1,0,1,...], silently +1.0 on every
        // odd embedding dim).
        llama_arch arch = model->meta().arch_id;
        exec_config.add_positional_embeddings =
            (arch == llama_arch::GPT2) || (arch == llama_arch::GPTJ) ||
            (arch == llama_arch::BLOOM) || (arch == llama_arch::GPT_BIGCODE);
        if (model->rope_scaling_yarn()) {
            exec_config.rope_scaling_yarn = true;
            exec_config.rope_yarn_ext_factor = model->yarn_ext_factor();
            exec_config.rope_yarn_attn_factor = model->yarn_attn_factor();
            exec_config.rope_yarn_beta_fast = model->yarn_beta_fast();
            exec_config.rope_yarn_beta_slow = model->yarn_beta_slow();
            exec_config.rope_orig_ctx = model->rope_orig_ctx();
        }

        executor_ = std::make_unique<TransformerExecutor>(
            exec_config, backend, executor_allocator_);

        // Load model weights into the executor.
        // The WeightDispatcher maps GGUF tensor names (e.g., "tok_embeddings.weight")
        // to executor-expected names (e.g., "token_embd") automatically.
        executor_->load_weights(*model);
        executor_->init_kv_cache(ctx_size);

        std::cout << "[llama_context] TransformerExecutor initialized with "
                  << n_layer << " layers, " << n_embd << " embd, "
                  << model->n_vocab() << " vocab, " << ctx_size << " ctx_size" << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "[llama_context] Failed to initialize TransformerExecutor: "
                  << e.what() << std::endl;
        // Executor initialization failure is non-fatal; forward_pass() will
        // fall back to generating placeholder logits.
    }
}

llama_context::~llama_context() {
}

Tensor llama_context::encode(const llama_batch& batch) {
    return chunked_prefill(batch);
}

Tensor llama_context::decode(const llama_batch& batch) {
    if (batch.n_tokens == 0) {
        throw std::runtime_error("decode: empty batch");
    }

    int32_t pos = batch.positions[0];
    int32_t seq_id = batch.seq_ids[0];

    // Allocate KV cache blocks for this position.
    // The paged KV cache maps logical token indices to physical blocks,
    // enabling efficient memory management for long sequences.
    for (int32_t i = 0; i < batch.n_tokens; ++i) {
        int32_t token_idx = pos + i;
        int32_t first_in_block = (token_idx / kv_cache_.block_size()) * kv_cache_.block_size();
        int32_t offset_in_block = token_idx % kv_cache_.block_size();

        // Allocate the physical block when entering a new 16-token block.
        if (kv_cache_.block_table_entry(first_in_block) < 0) {
            int32_t new_block = kv_cache_.alloc_block();
            if (new_block >= 0) {
                kv_cache_.set_block_table_entry(first_in_block, new_block);
                kv_cache_.set_block_offset(first_in_block, 0);
            }
        }
        if (kv_cache_.block_table_entry(token_idx) < 0) {
            int32_t leader_block = kv_cache_.block_table_entry(first_in_block);
            if (leader_block >= 0) {
                kv_cache_.set_block_table_entry(token_idx, leader_block);
                kv_cache_.set_block_offset(token_idx, offset_in_block);
            }
        }
    }

    // Apply RoPE to KV cache keys at this position.
    // This must happen BEFORE the forward pass so that attention can use
    // properly rotated keys when computing scores against the new query.
    // For YaRN scaling, we use the extended RoPE variant.
    apply_rope_to_cached_keys(pos);

    // Real inference via TransformerExecutor:
    //   Embedding lookup → Transformer layers → Final RMSNorm → LM head → Logits
    // The executor handles weight dispatch, attention computation, and FFN.
    // KV cache management (block allocation, RoPE) is handled by llama_context.
    Tensor logits;
    if (executor_) {
        llama_batch decode_batch = llama_batch::init(1, 1);
        decode_batch.add_token(batch.tokens[0], pos, seq_id, true);
        logits = executor_->decode(decode_batch);
    } else {
        // Fallback: placeholder logits if executor is unavailable
        int32_t n_vocab = model_->n_vocab();
        if (n_vocab <= 0) n_vocab = 32000;
        Shape logits_shape = {1, n_vocab};
        auto allocator = std::make_shared<CpuMemoryAllocator>();
        auto buffer = std::make_shared<Buffer>(
            std::malloc(logits_shape.size() * sizeof(float)),
            logits_shape.size() * sizeof(float),
            "cpu:0", allocator);
        float* log = static_cast<float*>(buffer->data);
        std::memset(log, 0, logits_shape.size() * sizeof(float));
        logits = Tensor(logits_shape, DType::FLOAT32, buffer);
    }

    // Update sequence stats
    if (seq_stats_.find(seq_id) == seq_stats_.end()) {
        llama_seq_stats stats;
        stats.t_start = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
        seq_stats_[seq_id] = stats;
    }

    auto& stats = seq_stats_[seq_id];
    stats.t_last_token = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();

    return logits;
}

Tensor llama_context::chunked_prefill(const llama_batch& batch) {
    int32_t n_tokens = batch.n_tokens;
    int32_t seq_id = (batch.seq_ids.size() > 0) ? batch.seq_ids[0] : 0;

    // Initialize sequence stats
    if (seq_stats_.find(seq_id) == seq_stats_.end()) {
        llama_seq_stats stats;
        stats.t_start = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
        seq_stats_[seq_id] = stats;
        seq_tokens_[seq_id] = {};
    }

    auto& stats = seq_stats_[seq_id];
    stats.n_tokens_prompt = n_tokens;

    int32_t n_vocab = model_->n_vocab();
    if (n_vocab <= 0) n_vocab = 32000;

    // Process in chunks
    int32_t chunks = (n_tokens + PREFILL_CHUNK_SIZE - 1) / PREFILL_CHUNK_SIZE;
    Tensor final_logits;

    for (int32_t c = 0; c < chunks; ++c) {
        int32_t start = c * PREFILL_CHUNK_SIZE;
        int32_t end = std::min(start + PREFILL_CHUNK_SIZE, n_tokens);
        int32_t chunk_len = end - start;

        // Create chunk batch
        llama_batch chunk = llama_batch::init(chunk_len, 1);
        for (int32_t i = start; i < end; ++i) {
            chunk.add_token(batch.tokens[i], batch.positions[i], seq_id, (i == end - 1));
        }

        // Allocate KV cache blocks for this chunk.
        // One physical block backs block_size tokens: allocate when entering a
        // new block, then share it across all tokens in that block.
        for (int32_t i = start; i < end; ++i) {
            int32_t token_idx = batch.positions[i];
            int32_t block_logical = token_idx / kv_cache_.block_size();
            int32_t first_in_block = block_logical * kv_cache_.block_size();
            if (kv_cache_.block_table_entry(first_in_block) < 0) {
                int32_t new_block = kv_cache_.alloc_block();
                if (new_block < 0) break;
                // Mark the block leader; followers reuse it below.
                kv_cache_.set_block_table_entry(first_in_block, new_block);
                kv_cache_.set_block_offset(first_in_block, 0);
            }
            if (kv_cache_.block_table_entry(token_idx) < 0) {
                int32_t leader_block = kv_cache_.block_table_entry(first_in_block);
                kv_cache_.set_block_table_entry(token_idx, leader_block);
                kv_cache_.set_block_offset(token_idx, token_idx % kv_cache_.block_size());
            }
        }

        // Forward pass for this chunk.
        // The executor handles RoPE internally during attention computation.
        // KV cache block allocation is done above for the paged attention infrastructure.
        final_logits = forward_pass(chunk, start);

        if (c == 0) {
            stats.t_first_token = std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
            stats.ttft_ms = static_cast<double>(stats.t_first_token - stats.t_start) / 1000.0;
        }
    }

    stats.prompt_done = true;
    return final_logits;
}

Tensor llama_context::forward_pass(const llama_batch& batch, int32_t /*position*/) {
    // Real inference via TransformerExecutor:
    //   Embedding lookup → Transformer layers (attention + FFN) → Final RMSNorm → LM head → Logits
    // The executor handles all weight loading, KV cache management, and RoPE internally.
    if (executor_) {
        return executor_->prefill(batch);
    }

    // Fallback: if executor failed to initialize, generate placeholder logits.
    // This preserves backward compatibility for demo/test paths without a model.
    int32_t n_vocab = model_->n_vocab();
    if (n_vocab <= 0) n_vocab = 32000;

    auto allocator = std::make_shared<CpuMemoryAllocator>();
    Shape logits_shape = {batch.n_tokens, n_vocab};
    auto buffer = std::make_shared<Buffer>(
        std::malloc(logits_shape.size() * sizeof(float)),
        logits_shape.size() * sizeof(float),
        "cpu:0", allocator);

    float* logits = static_cast<float*>(buffer->data);
    std::memset(logits, 0, logits_shape.size() * sizeof(float));

    return Tensor(logits_shape, DType::FLOAT32, buffer);
}

std::vector<uint32_t> llama_context::complete(
    const std::vector<uint32_t>& prompt_tokens,
    int32_t n_predict,
    const llama_sampling_params& params) {

    std::vector<uint32_t> generated;

    // Create prompt batch
    llama_batch prompt_batch = llama_batch::init(static_cast<int32_t>(prompt_tokens.size()), 1);
    for (size_t i = 0; i < prompt_tokens.size(); ++i) {
        prompt_batch.add_token(prompt_tokens[i], static_cast<int32_t>(i), 0, (i == prompt_tokens.size() - 1));
    }

    // Encode prompt (chunked prefill)
    Tensor logits = encode(prompt_batch);

    // Autoregressive decode
    llama_sampler sampler(params);
    int32_t n_vocab = model_->n_vocab();
    if (n_vocab <= 0) n_vocab = 32000; // Default vocab size for demo mode

    // Prefill/decode logits are [n_tokens, n_vocab] but llama_sampler::init
    // expects a single row of n_vocab logits. The next token is predicted from
    // the LAST position, so hand the sampler the last row. (Passing the raw
    // tensor pointer made it read row 0 — the first prompt position's logits —
    // so generation started from the wrong distribution regardless of how
    // correct the forward pass was.)
    auto last_logits_row = [&](const Tensor& t) -> const float* {
        const auto sh = t.shape();
        int64_t nv = sh.dims.back();
        int64_t n_rows = sh.size() / nv;
        return static_cast<const float*>(t.data_ptr()) + (n_rows - 1) * nv;
    };
    sampler.init(last_logits_row(logits), n_vocab);

    for (int32_t i = 0; i < n_predict; ++i) {
        uint32_t next_token = sampler.sample();
        generated.push_back(next_token);

        if (next_token == 0) break; // EOS

        // Decode this token at its position; init the next sampler pass.
        llama_batch decode_batch = llama_batch::init(1, 1);
        decode_batch.add_token(next_token, static_cast<int32_t>(prompt_tokens.size() + i), 0, true);

        Tensor decode_logits = decode(decode_batch);
        sampler.init(last_logits_row(decode_logits), n_vocab);
        sampler.accept(next_token);
    }

    return generated;
}

const llama_seq_stats& llama_context::seq_stats(int32_t seq_id) const {
    static llama_seq_stats empty_stats;
    auto it = seq_stats_.find(seq_id);
    if (it != seq_stats_.end()) {
        return it->second;
    }
    return empty_stats;
}

void llama_context::reset_sequence(int32_t seq_id) {
    seq_stats_.erase(seq_id);
    seq_tokens_.erase(seq_id);
}

void llama_context::reset_all() {
    seq_stats_.clear();
    seq_tokens_.clear();
    kv_cache_.clear();
    prefill_chunk_pos_ = 0;
}

void llama_context::emergency_purge() {
    std::cout << "[emergency_purge] Clearing KV cache and freeing memory" << std::endl;
    kv_cache_.clear();
    reset_all();
}

void llama_context::apply_rope(float* key_data, int32_t position, int32_t n_head, int32_t head_dim) const {
    // Consecutive-pair RoPE (must match TransformerExecutor::apply_rope —
    // the llama.cpp LLM_ARCH_LLAMA/MINICPM convention): dimension 2d pairs
    // with 2d+1, both rotated by the same angle.
    float freq = model_->rope_freq_base();
    for (int32_t h = 0; h < n_head; ++h) {
        float* head = key_data + h * head_dim;
        for (int32_t d = 0; d < head_dim / 2; ++d) {
            float inv_freq = std::pow(freq, -2.0f * d / head_dim);
            float angle = position * inv_freq;
            float cos_val = std::cos(angle);
            float sin_val = std::sin(angle);

            float x0 = head[2 * d];
            float x1 = head[2 * d + 1];
            head[2 * d] = x0 * cos_val - x1 * sin_val;
            head[2 * d + 1] = x1 * cos_val + x0 * sin_val;
        }
    }
}

void llama_context::apply_rope_yarn(float* key_data, int32_t position, int32_t n_head, int32_t head_dim) const {
    // YaRN RoPE: scaled RoPE for extended context
    float base_freq = model_->rope_freq_base();
    float ext_factor = model_->yarn_ext_factor();
    float attn_factor = model_->yarn_attn_factor();
    float beta_fast = model_->yarn_beta_fast();
    float beta_slow = model_->yarn_beta_slow();
    int32_t orig_ctx = model_->rope_orig_ctx();

    if (orig_ctx <= 0) orig_ctx = 4096;

    // Dynamic scale factor computation (simplified YaRN)
    float scale = static_cast<float>(position) / orig_ctx;
    if (scale > 1.0f) {
        float dim = static_cast<float>(head_dim);
        float low_freq_dim = dim * (1.0f - (std::log(scale) / std::log(orig_ctx)));
        float high_freq_dim = dim - low_freq_dim;

        if (ext_factor >= 0) {
            low_freq_dim *= ext_factor;
        }
        if (attn_factor != 1.0f) {
            low_freq_dim *= attn_factor;
        }

        scale = std::max(1.0f, scale);
    }

    for (int32_t h = 0; h < n_head; ++h) {
        float* head = key_data + h * head_dim;
        for (int32_t d = 0; d < head_dim / 2; ++d) {
            float dim_ratio = static_cast<float>(d) / (head_dim / 2);
            float freq;
            if (dim_ratio < (1.0f - scale / (scale + 1.0f))) {
                freq = base_freq * std::pow(scale, -(2.0f * d) / head_dim) / scale;
            } else {
                freq = base_freq * std::pow(scale, -(2.0f * d) / head_dim);
            }
            float angle = position * freq;
            float cos_val = std::cos(angle);
            float sin_val = std::sin(angle);

            // Consecutive-pair RoPE (see apply_rope above).
            float x0 = head[2 * d];
            float x1 = head[2 * d + 1];
            head[2 * d] = x0 * cos_val - x1 * sin_val;
            head[2 * d + 1] = x1 * cos_val + x0 * sin_val;
        }
    }
}

void llama_context::apply_rope_to_cached_keys(int32_t position) {
    // Apply RoPE to all cached KV cache keys at the given position.
    // This ensures that when the scheduler or other components read the
    // cached keys, they are in the rotated coordinate frame expected by
    // the attention mechanism.
    //
    // Note: The TransformerExecutor also applies RoPE internally during
    // attention computation. This method handles the cache consistency
    // layer for components outside the executor.
    // The KV cache view holds the true head_dim (derived from the O
    // projection at context setup); n_embd/n_head is wrong for archs where
    // n_head*head_dim != n_embd (e.g. MiniCPM5: 16*128=2048 != 1536).
    int32_t head_dim = kv_cache_.head_dim();
    for (int32_t layer = 0; layer < kv_cache_.n_layer(); ++layer) {
        for (int32_t h = 0; h < kv_cache_.n_head_kv(); ++h) {
            float* key = kv_cache_.key_ptr(position, layer);
            if (key) {
                if (model_->rope_scaling_yarn()) {
                    apply_rope_yarn(key + h * head_dim, position, 1, head_dim);
                } else {
                    apply_rope(key + h * head_dim, position, 1, head_dim);
                }
            }
        }
    }
}

// ─── llama_scheduler ───────────────────────────────────────────────────

llama_scheduler::llama_scheduler(std::shared_ptr<llama_context> ctx, int32_t n_parallel)
    : ctx_(ctx), n_parallel_(n_parallel) {
}

llama_scheduler::~llama_scheduler() {
    stop();
}

void llama_scheduler::submit(llama_request req) {
    std::lock_guard<std::mutex> lock(mutex_);
    req.submitted_at = std::chrono::steady_clock::now();
    queue_.push(std::move(req));
    cv_.notify_one();
}

void llama_scheduler::start() {
    if (running_) return;
    running_ = true;
    worker_thread_ = std::thread(&llama_scheduler::scheduler_loop, this);
}

void llama_scheduler::stop() {
    if (!running_) return;
    running_ = false;
    cv_.notify_all();
    if (worker_thread_.joinable()) {
        worker_thread_.join();
    }
}

void llama_scheduler::step() {
    std::lock_guard<std::mutex> lock(mutex_);

    // Move queued requests into active (up to n_parallel)
    while (!queue_.empty() && static_cast<int32_t>(active_.size()) < n_parallel_) {
        active_.push_back(std::move(queue_.front()));
        queue_.pop();
    }

    // Process active requests
    auto it = active_.begin();
    while (it != active_.end()) {
        if (it->type == request_type::PREFILL) {
            process_prefill(*it);
            if (it->completed) {
                it = active_.erase(it);
            } else {
                ++it;
            }
        } else if (it->type == request_type::DECODE) {
            process_decode(*it);
            if (it->completed) {
                auto t_now = std::chrono::steady_clock::now();
                auto dt = std::chrono::duration_cast<std::chrono::microseconds>(
                    t_now - it->submitted_at).count() / 1000.0;
                total_itl_ms_ += dt;
                n_itl_samples_++;
                it = active_.erase(it);
            } else {
                ++it;
            }
        } else {
            // COMPLETE: run full sequence
            int32_t seq_id = ctx_->n_sequences();
            it->seq_id = seq_id;

            auto result = ctx_->complete(it->prompt_tokens, it->n_predict, it->sampling);
            it->completed = true;
            if (it->callback) {
                it->callback(result);
            }
            it = active_.erase(it);
        }
    }

    // Move completed to list
    completed_.clear();
}

void llama_scheduler::scheduler_loop() {
    while (running_) {
        step();
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

void llama_scheduler::process_prefill(llama_request& req) {
    if (prefill_states_.find(req.seq_id) == prefill_states_.end()) {
        prefill_state state;
        state.tokens = req.prompt_tokens;
        state.chunk_idx = 0;
        static constexpr int32_t CHUNK_SIZE = 512;
        state.n_chunks = (static_cast<int32_t>(req.prompt_tokens.size()) + CHUNK_SIZE - 1) / CHUNK_SIZE;
        prefill_states_[req.seq_id] = state;

        auto t_start = std::chrono::steady_clock::now();

        // Run chunked prefill
        llama_batch batch = llama_batch::init(static_cast<int32_t>(req.prompt_tokens.size()), 1);
        for (size_t i = 0; i < req.prompt_tokens.size(); ++i) {
            batch.add_token(req.prompt_tokens[i], static_cast<int32_t>(i), req.seq_id, true);
        }
        ctx_->encode(batch);

        auto t_end = std::chrono::steady_clock::now();
        auto dt = std::chrono::duration_cast<std::chrono::microseconds>(t_end - t_start).count() / 1000.0;
        total_ttft_ms_ += dt;
        n_ttft_samples_++;

        req.completed = true;
    }
}

void llama_scheduler::process_decode(llama_request& req) {
    llama_sampler sampler(req.sampling);
    int32_t n_vocab = ctx_->model()->n_vocab();
    if (n_vocab <= 0) n_vocab = 32000;

    // Build decode batch for the next token in the sequence.
    // The position is prompt_length + number of previously generated tokens.
    llama_batch batch = llama_batch::init(1, 1);
    int32_t pos = static_cast<int32_t>(req.prompt_tokens.size() + req.sampling.prev_tokens.size());
    uint32_t token = req.sampling.prev_tokens.empty() ? 0 : req.sampling.prev_tokens.back();
    batch.add_token(token, pos, req.seq_id, true);

    // Decode produces real logits from the TransformerExecutor (via llama_context).
    Tensor result = ctx_->decode(batch);
    sampler.init(static_cast<float*>(result.data_ptr()), n_vocab);
    uint32_t next = sampler.sample();

    req.sampling.prev_tokens.push_back(next);
    if (static_cast<int32_t>(req.sampling.prev_tokens.size()) >= req.n_predict) {
        req.completed = true;
    }
}

int32_t llama_scheduler::active_requests() const {
    return static_cast<int32_t>(active_.size());
}

int32_t llama_scheduler::queued_requests() const {
    return static_cast<int32_t>(queue_.size());
}

double llama_scheduler::avg_ttft_ms() const {
    if (n_ttft_samples_ == 0) return 0.0;
    return total_ttft_ms_ / n_ttft_samples_;
}

double llama_scheduler::avg_itl_ms() const {
    if (n_itl_samples_ == 0) return 0.0;
    return total_itl_ms_ / n_itl_samples_;
}

void llama_scheduler::handle_sigint() {
    std::cout << "[scheduler] SIGINT received — triggering emergency VRAM purge" << std::endl;
}

} // namespace tekom
