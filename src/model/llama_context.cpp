#include "tekom/model/llama_context.h"
#include "tekom/model/llama_scheduler.h"
#include "tekom/model/model_graph_builder.h"
#include "tekom/backend/cpu/cpu_allocator.h"
#include "tekom/backend/backend_factory.h"
#include "tekom/core/quant_block.h"
#include "tekom/runtime/transformer_executor.h"
#include "tekom/tokenizer/tokenizer_base.h"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <random>
#include <chrono>
#include <iostream>

namespace tekom {

// Name (case-insensitive) -> cache type. Throws for anything outside the
// supported set: f32, f16, bf16, q8_0, q4_0, q5_0, q4_1, q5_1.
static QuantType kv_cache_type_from_name(const std::string& name) {
    std::string n;
    n.reserve(name.size());
    for (char c : name) n.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    if (n == "f32" || n == "fp32") return QuantType::FP32;
    if (n == "f16" || n == "fp16") return QuantType::F16;
    if (n == "bf16") return QuantType::BF16;
    if (n == "q8_0") return QuantType::Q8_0;
    if (n == "q4_0") return QuantType::Q4_0;
    if (n == "q5_0") return QuantType::Q5_0;
    if (n == "q4_1") return QuantType::Q4_1;
    if (n == "q5_1") return QuantType::Q5_1;
    throw std::runtime_error("Unsupported KV cache type '" + name +
        "' (supported: f32, f16, bf16, q8_0, q4_0, q5_0, q4_1, q5_1)");
}

// ─── llama_kv_cache_view ───────────────────────────────────────────────

llama_kv_cache_view::llama_kv_cache_view(int32_t n_layer, int32_t n_head_kv,
                                          int32_t head_dim, int32_t max_tokens,
                                          int32_t block_size)
    : n_layer_(n_layer), n_head_kv_(n_head_kv), head_dim_(head_dim),
      block_size_(block_size), cache_type_name_("f32"), cache_quant_type_(QuantType::FP32) {
    if (n_layer <= 0) n_layer = 1;
    if (n_head_kv <= 0) n_head_kv = 1;
    if (head_dim <= 0) head_dim = 128;
    if (max_tokens <= 0) max_tokens = 4096;
    if (block_size <= 0) block_size = 16;
    total_blocks_ = (max_tokens + block_size - 1) / block_size;

    size_t kv_per_block = kv_bytes_per_block();

    blocks_.resize(static_cast<size_t>(total_blocks_));
    block_table_.resize(static_cast<size_t>(max_tokens), -1);
    block_offsets_.resize(static_cast<size_t>(max_tokens), 0);

    for (size_t i = 0; i < static_cast<size_t>(total_blocks_); ++i) {
        blocks_[i] = std::make_shared<llama_kv_block>();
        blocks_[i]->key.assign(kv_per_block, 0);
        blocks_[i]->value.assign(kv_per_block, 0);
        // Start in the free pool: mark freed so used_blocks() counts them as
        // available. alloc_block() clears the flag when a block is assigned.
        blocks_[i]->freed = true;
        blocks_[i]->ref_count = 0;
        free_list_.push_back(static_cast<int32_t>(i));
    }
}

llama_kv_cache_view::~llama_kv_cache_view() {
    clear();
}

size_t llama_kv_cache_view::kv_bytes_per_token_layer() const {
    QuantLayout layout = quant_layout(cache_quant_type_);
    if (layout.qk <= 0) {
        throw std::runtime_error("KV cache type " + cache_type_name_ + " has no known layout");
    }
    if (layout.qk == 1) {
        return static_cast<size_t>(n_head_kv_) * static_cast<size_t>(head_dim_) *
               static_cast<size_t>(layout.block_bytes);
    }
    // Block types (qk=32): each head_dim row is head_dim/qk blocks
    if (head_dim_ % layout.qk != 0) {
        throw std::runtime_error("KV cache type " + cache_type_name_ +
            " requires head_dim divisible by " + std::to_string(layout.qk) +
            ", got " + std::to_string(head_dim_));
    }
    return static_cast<size_t>(n_head_kv_) * static_cast<size_t>(head_dim_ / layout.qk) *
           static_cast<size_t>(layout.block_bytes);
}

size_t llama_kv_cache_view::kv_bytes_per_block() const {
    return static_cast<size_t>(block_size_) * static_cast<size_t>(n_layer_) * kv_bytes_per_token_layer();
}

size_t llama_kv_cache_view::kv_block_base(int32_t offset, int32_t layer) const {
    return (static_cast<size_t>(offset) * static_cast<size_t>(n_layer_) + static_cast<size_t>(layer)) *
           kv_bytes_per_token_layer();
}

int32_t llama_kv_cache_view::alloc_block() {
    if (free_list_.empty()) {
        return -1;
    }
    int32_t block_idx = free_list_.back();
    free_list_.pop_back();

    blocks_[static_cast<size_t>(block_idx)]->freed = false;
    blocks_[static_cast<size_t>(block_idx)]->ref_count = 1;
    return block_idx;
}

void llama_kv_cache_view::free_block(int32_t block_idx) {
    if (block_idx < 0 || block_idx >= total_blocks_) return;
    if (blocks_[static_cast<size_t>(block_idx)]->ref_count <= 0) return;

    if (blocks_[static_cast<size_t>(block_idx)]->ref_count == 1) {
        // Zero out the block data
        std::fill(blocks_[static_cast<size_t>(block_idx)]->key.begin(),
                  blocks_[static_cast<size_t>(block_idx)]->key.end(), 0.0f);
        std::fill(blocks_[static_cast<size_t>(block_idx)]->value.begin(),
                  blocks_[static_cast<size_t>(block_idx)]->value.end(), 0.0f);
        blocks_[static_cast<size_t>(block_idx)]->freed = true;
        free_list_.push_back(block_idx);
    } else {
        blocks_[static_cast<size_t>(block_idx)]->ref_count--;
    }
}

void llama_kv_cache_view::inc_ref(int32_t block_idx) {
    if (block_idx >= 0 && block_idx < total_blocks_) {
        blocks_[static_cast<size_t>(block_idx)]->ref_count++;
    }
}

void llama_kv_cache_view::dec_ref(int32_t block_idx) {
    if (block_idx >= 0 && block_idx < total_blocks_) {
        blocks_[static_cast<size_t>(block_idx)]->ref_count--;
        if (blocks_[static_cast<size_t>(block_idx)]->ref_count <= 0) {
            free_block(block_idx);
        }
    }
}

// Shared bounds check for store_*/load_*: token and layer must be in
// range and the token's block must be a valid, non-negative index.
bool llama_kv_cache_view::kv_ptr_in_range(int32_t token_idx, int32_t layer) const {
    if (token_idx < 0 || token_idx >= static_cast<int32_t>(block_table_.size())) return false;
    if (layer < 0 || layer >= n_layer_) return false;
    int32_t block_idx = block_table_[token_idx];
    return block_idx >= 0 && block_idx < total_blocks_;
}

void llama_kv_cache_view::set_cache_type(const std::string& type) {
    QuantType q = kv_cache_type_from_name(type);
    if (used_blocks() != 0) {
        throw std::runtime_error("set_cache_type: cannot change the KV cache type while blocks are in use");
    }
    cache_quant_type_ = q;
    cache_type_name_ = type;
    // Re-lay-out every block's storage for the new type.
    size_t per_block = kv_bytes_per_block();  // throws if head_dim is incompatible
    for (auto& block : blocks_) {
        block->key.assign(per_block, 0);
        block->value.assign(per_block, 0);
    }
}

void llama_kv_cache_view::store_key(int32_t token_idx, int32_t layer, const float* src) {
    if (!kv_ptr_in_range(token_idx, layer)) {
        throw std::runtime_error("store_key: out of range (token=" + std::to_string(token_idx) +
            ", layer=" + std::to_string(layer) + ")");
    }
    QuantLayout layout = quant_layout(cache_quant_type_);
    uint8_t* dst = blocks_[block_table_[token_idx]]->key.data() +
                   kv_block_base(block_offsets_[token_idx], layer);
    if (layout.qk == 1) {
        int64_t n = static_cast<int64_t>(n_head_kv_) * head_dim_;
        for (int64_t i = 0; i < n; ++i) {
            quantize_block(cache_quant_type_, src + i, dst + i * layout.block_bytes);
        }
        return;
    }
    for (int32_t h = 0; h < n_head_kv_; ++h) {
        for (int32_t b = 0; b < head_dim_ / layout.qk; ++b) {
            quantize_block(cache_quant_type_, src + (h * head_dim_ + b * layout.qk),
                           dst + ((h * head_dim_) / layout.qk + b) * layout.block_bytes);
        }
    }
}

void llama_kv_cache_view::store_value(int32_t token_idx, int32_t layer, const float* src) {
    if (!kv_ptr_in_range(token_idx, layer)) {
        throw std::runtime_error("store_value: out of range (token=" + std::to_string(token_idx) +
            ", layer=" + std::to_string(layer) + ")");
    }
    QuantLayout layout = quant_layout(cache_quant_type_);
    uint8_t* dst = blocks_[block_table_[token_idx]]->value.data() +
                   kv_block_base(block_offsets_[token_idx], layer);
    if (layout.qk == 1) {
        int64_t n = static_cast<int64_t>(n_head_kv_) * head_dim_;
        for (int64_t i = 0; i < n; ++i) {
            quantize_block(cache_quant_type_, src + i, dst + i * layout.block_bytes);
        }
        return;
    }
    for (int32_t h = 0; h < n_head_kv_; ++h) {
        for (int32_t b = 0; b < head_dim_ / layout.qk; ++b) {
            quantize_block(cache_quant_type_, src + (h * head_dim_ + b * layout.qk),
                           dst + ((h * head_dim_) / layout.qk + b) * layout.block_bytes);
        }
    }
}

bool llama_kv_cache_view::load_key(int32_t token_idx, int32_t layer, float* dst) const {
    if (!kv_ptr_in_range(token_idx, layer)) return false;  // sparse prefix: no entry
    QuantLayout layout = quant_layout(cache_quant_type_);
    const uint8_t* src = blocks_[block_table_[token_idx]]->key.data() +
                         kv_block_base(block_offsets_[token_idx], layer);
    if (layout.qk == 1) {
        int64_t n = static_cast<int64_t>(n_head_kv_) * head_dim_;
        for (int64_t i = 0; i < n; ++i) {
            dst[i] = dequant_element(cache_quant_type_, src + i * layout.block_bytes, 0);
        }
        return true;
    }
    int64_t n = static_cast<int64_t>(n_head_kv_) * head_dim_;
    for (int64_t i = 0; i < n; ++i) {
        const uint8_t* blk = src + (i / layout.qk) * layout.block_bytes;
        dst[i] = dequant_element(cache_quant_type_, blk, i % layout.qk);
    }
    return true;
}

bool llama_kv_cache_view::load_value(int32_t token_idx, int32_t layer, float* dst) const {
    if (!kv_ptr_in_range(token_idx, layer)) return false;  // sparse prefix: no entry
    QuantLayout layout = quant_layout(cache_quant_type_);
    const uint8_t* src = blocks_[block_table_[token_idx]]->value.data() +
                         kv_block_base(block_offsets_[token_idx], layer);
    if (layout.qk == 1) {
        int64_t n = static_cast<int64_t>(n_head_kv_) * head_dim_;
        for (int64_t i = 0; i < n; ++i) {
            dst[i] = dequant_element(cache_quant_type_, src + i * layout.block_bytes, 0);
        }
        return true;
    }
    int64_t n = static_cast<int64_t>(n_head_kv_) * head_dim_;
    for (int64_t i = 0; i < n; ++i) {
        const uint8_t* blk = src + (i / layout.qk) * layout.block_bytes;
        dst[i] = dequant_element(cache_quant_type_, blk, i % layout.qk);
    }
    return true;
}

const uint8_t* llama_kv_cache_view::raw_key_row(int32_t token_idx, int32_t layer) const {
    if (!kv_ptr_in_range(token_idx, layer)) return nullptr;  // sparse prefix: no entry
    return blocks_[block_table_[token_idx]]->key.data() +
           kv_block_base(block_offsets_[token_idx], layer);
}

const uint8_t* llama_kv_cache_view::raw_value_row(int32_t token_idx, int32_t layer) const {
    if (!kv_ptr_in_range(token_idx, layer)) return nullptr;  // sparse prefix: no entry
    return blocks_[block_table_[token_idx]]->value.data() +
           kv_block_base(block_offsets_[token_idx], layer);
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
    return static_cast<size_t>(used_blocks()) * 2 * kv_bytes_per_block(); // key + value
}

size_t llama_kv_cache_view::memory_total_bytes() const {
    return static_cast<size_t>(total_blocks_) * 2 * kv_bytes_per_block();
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
    // Simple defragmentation: move all used blocks to the front. Tokens map to
    // blocks via block_table_, so every move must remap the tokens that point
    // at the source slot (they now live at the destination slot).
    std::vector<int32_t> remap(static_cast<size_t>(total_blocks_), -1);
    int32_t write_pos = 0;
    for (int32_t read_pos = 0; read_pos < total_blocks_; ++read_pos) {
        if (!blocks_[read_pos]->freed) {
            if (write_pos != read_pos) {
                blocks_[write_pos] = blocks_[read_pos];
                blocks_[write_pos]->freed = false;
                // Re-size the vacated slot: a later alloc + store writes
                // kv_bytes_per_block() bytes into it (empty storage would
                // overflow the vector).
                blocks_[read_pos] = std::make_shared<llama_kv_block>();
                blocks_[read_pos]->key.assign(kv_bytes_per_block(), 0);
                blocks_[read_pos]->value.assign(kv_bytes_per_block(), 0);
                blocks_[read_pos]->freed = true;
                remap[read_pos] = write_pos;
            }
            write_pos++;
        }
    }
    for (int32_t t = 0; t < static_cast<int32_t>(block_table_.size()); ++t) {
        if (block_table_[t] >= 0 && remap[block_table_[t]] != -1) {
            block_table_[t] = remap[block_table_[t]];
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

llama_sampler::llama_sampler(const llama_sampling_params& params, const ITokenizer* tok)
    : params_(params), rng_(params_.temperature > 0 ? 42 : 0), tokenizer_(tok) {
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
    if (!grammar_) {
        build_grammar();
    }
    if (token_text_.empty()) {
        // ITokenizer has no single-token id->text API; build the full-vocab
        // table once per request (decode({id}) is one vocab lookup each).
        token_text_.resize(static_cast<size_t>(n_vocab_));
        for (int32_t i = 0; i < n_vocab_; ++i) {
            token_text_[static_cast<size_t>(i)] =
                tokenizer_->decode({static_cast<uint32_t>(i)});
        }
    }

    // EoG (end-of-generation) = token 0 and the tokenizer's eos (complete()'s
    // stop condition). Reference semantics: EoG is allowed only once the
    // grammar is complete; non-EoG tokens with empty text (control tokens)
    // are never allowed.
    const bool done = grammar_->complete(grammar_state_);
    const uint32_t eos = static_cast<uint32_t>(tokenizer_->eos_token_id());
    bool any_allowed = false;
    for (auto& c : candidates_) {
        const bool eog = (c.id == 0) || (c.id == eos);
        bool allowed;
        if (eog) {
            allowed = done;
        } else if (token_text_[c.id].empty()) {
            allowed = false;
        } else {
            allowed = grammar_->accepts(grammar_state_, token_text_[c.id]);
        }
        if (!allowed) {
            c.logit = -INFINITY;
        } else {
            any_allowed = true;
        }
    }
    // Fail loud instead of softmax-over-all-(-INFINITY) -> NaN.
    if (!any_allowed) {
        throw std::runtime_error(
            "grammar: no token allowed at the current state "
            "(grammar unsatisfiable for this vocabulary?)");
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
    // Grammar first: it defines the feasible token set; top_k/top_p/min_p
    // mask into -INFINITY and would otherwise be able to cut the only
    // grammar-allowed token (all-(-INFINITY) softmax -> NaN). No-op reorder
    // when no grammar is set (apply_grammar early-returns).
    apply_grammar();
    apply_top_k();
    apply_top_p();
    apply_min_p();
    apply_temperature();
    softmax();

    // Sample from the distribution. Zero-probability (masked, -INFINITY
    // logit) candidates are skipped: at r == 0 the cumulative test
    // `r <= cumulative` would otherwise pick the first masked token, which
    // would violate a grammar constraint (B4).
    float r = static_cast<float>(rng_next()) / static_cast<float>(UINT64_MAX);
    float cumulative = 0.0f;
    uint32_t chosen = UINT32_MAX;
    for (auto& c : candidates_) {
        if (c.p <= 0.0f) continue;
        cumulative += c.p;
        if (r <= cumulative) {
            chosen = c.id;
            break;
        }
    }
    if (chosen == UINT32_MAX) {
        // Fallback: first live candidate (rounding can leave the cumulative
        // just under 1.0); the last resort is the historical one.
        for (auto& c : candidates_) {
            if (c.p > 0.0f) {
                chosen = c.id;
                break;
            }
        }
        if (chosen == UINT32_MAX) chosen = candidates_.back().id;
    }

    // Commit the grammar state on pick: the chosen token's text is a valid
    // continuation by construction (apply_grammar masked the rest), so the
    // advance here always yields a non-empty state.
    if (grammar_) {
        grammar_state_ = grammar_->advance(grammar_state_, token_text_[chosen]);
    }
    return chosen;
}

void llama_sampler::reset() {
    candidates_.clear();
    prev_tokens_.clear();
    grammar_state_ = {};
    grammar_.reset();
    token_text_.clear();
}

void llama_sampler::accept(uint32_t token_id) {
    prev_tokens_.push_back(token_id);
    int32_t n_prev = static_cast<int32_t>(prev_tokens_.size());

    // The grammar state is committed in sample() on pick; accept() only
    // carries the repetition-penalty history.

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
    if (tokenizer_ == nullptr) {
        throw std::runtime_error(
            "grammar: a tokenizer is required for constrained decoding "
            "(llama_sampler was constructed without one)");
    }
    try {
        grammar_ = std::make_unique<gbnf::grammar>(gbnf::grammar::parse(params_.grammar));
    } catch (const gbnf::error& e) {
        throw std::runtime_error(std::string("grammar: parse error: ") + e.what());
    }
    grammar_state_ = grammar_->initial();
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
    // ── Initialize the TransformerExecutor for real inference ──
    // The executor loads model weights and executes the full forward pass:
    //   Embedding → Transformer Layers → Final RMSNorm → LM Head → Logits
    // The backend is selected from the BackendFactory based on available
    // hardware (CUDA > Metal > CPU); CPU is the universal fallback.
    try {
        // Build the model graph first: its specs drive the KV cache shape,
        // the executor dims, and per-layer routing (block kind, QK norm,
        // gate, rope params). Demo-mode defaults (a metadata-less model ->
        // a runnable 1-layer graph) live in the builder.
        ModelGraph graph = build_model_graph(*model);

        // The context owns the paged KV cache; the executor attaches to it
        // below (one view / block table / allocation for the whole request).
        kv_cache_ = std::make_unique<llama_kv_cache_view>(
            static_cast<int32_t>(graph.layers.size()) * graph.loop_factor,
            graph.layers.empty() ? 0 : graph.layers[0].attn.n_head_kv,
            graph.layers.empty() ? 0 : graph.layers[0].attn.head_dim,
            ctx_size);

        // The cache type is real storage, not a label: apply whatever the
        // model config asks for (default "f32" = FP32-resident, the historical
        // behavior). Unsupported types throw and the context ctor propagates.
        kv_cache_->set_cache_type(model->kv_cache_type());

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

        executor_ = std::make_unique<TransformerExecutor>(
            graph, ctx_size, kv_cache_->block_size(), backend, executor_allocator_);

        // Load model weights into the executor.
        // Per-arch GGUF→executor name renames (e.g., GPT-2 position_embd and
        // the X.bias norm biases) come from graph.name_map, filled by the
        // builder; the dispatcher applies them after the ".weight" strip.
        executor_->load_weights(*model);
        // Share the context's KV cache with the executor (non-owning).
        // Without this the executor would keep a second, private cache of
        // the same size — 2x KV memory, and the context-side block table
        // would never match what attention actually reads.
        executor_->attach_kv_cache(kv_cache_.get());

        std::cout << "[llama_context] TransformerExecutor initialized with "
                  << graph.layers.size() << " layers, " << graph.embed.n_embd << " embd, "
                  << model->n_vocab() << " vocab, " << ctx_size << " ctx_size" << std::endl;
    } catch (const std::exception& e) {
        // A real model was requested (arch metadata present or any tensor
        // loaded). Swallowing the failure here would leave executor_ null, so
        // decode()/forward_pass() emit all-zero placeholder logits and
        // complete() samples uniform pseudo-text with no error reaching the
        // caller. Propagate it instead (A2) so the caller — the server start
        // path — reports the cause and aborts rather than serving garbage.
        if (model_ && (model_->n_layer() > 0 || !model_->tensor_names().empty())) {
            throw std::runtime_error(
                std::string("llama_context: failed to initialize TransformerExecutor for a "
                            "loaded model: ") + e.what());
        }
        // No model content (n_layer 0 and no tensors): keep the non-fatal
        // placeholder fallback so degenerate/demo contexts without a runnable
        // executor still construct.
        std::cerr << "[llama_context] Failed to initialize TransformerExecutor: "
                  << e.what() << std::endl;
    }

    // A5: the weights are now resident on the device — the WeightDispatcher owns
    // its own copies (device buffers + the shared dequant scratch). Release the
    // model's host-side tensor data (quantized raw_data + FP32 weight_data_) so a
    // large quantized model does not keep a second full copy in host RAM on top of
    // the device upload. meta_ (dims/vocab/rope) and the tokenizer are untouched,
    // and the GGUF file itself was already unmapped by the parser (transient
    // mmap). Reached only on successful or degenerate init: a loaded model whose
    // executor fails rethrows above (A2) before getting here.
    if (model_) model_->free();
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

    // Real inference via TransformerExecutor:
    //   Embedding lookup → Transformer layers → Final RMSNorm → LM head → Logits
    // The executor handles weight dispatch, attention computation, and FFN,
    // and it owns KV-cache block allocation + RoPE-at-write-time on the
    // shared view (see execute_attention) — no duplicate allocation or
    // second RoPE pass here.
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

        // Forward pass for this chunk. The executor handles KV-cache block
        // allocation and RoPE internally on the shared view
        // (execute_attention), so no allocation happens here.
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

    // complete() is a self-contained request (prompt + n_predict). A previous
    // request on this context leaves its KV blocks allocated and the block
    // table pointing at them; the executor derives seq_k from the cache
    // occupancy, so without this clear it would attend over the stale keys of
    // the earlier request.
    kv_cache_->clear();

    std::vector<uint32_t> generated;

    // Create prompt batch
    llama_batch prompt_batch = llama_batch::init(static_cast<int32_t>(prompt_tokens.size()), 1);
    for (size_t i = 0; i < prompt_tokens.size(); ++i) {
        prompt_batch.add_token(prompt_tokens[i], static_cast<int32_t>(i), 0, (i == prompt_tokens.size() - 1));
    }

    // Encode prompt (chunked prefill)
    Tensor logits = encode(prompt_batch);

    // Autoregressive decode
    // The tokenizer drives grammar-constrained decoding (token texts + the
    // EoG set); null for a model without one.
    llama_sampler sampler(params, model_->tokenizer());
    int32_t n_vocab = model_->n_vocab();
    if (n_vocab <= 0) n_vocab = 32000; // Default vocab size for demo mode

    // Real EOS id from the model's tokenizer (learned from GGUF metadata or a
    // sidecar). 0 = unset; the loop still stops on token 0 either way (fallback).
    const ITokenizer* eos_tok = model_->tokenizer();
    const uint32_t eos = eos_tok ? static_cast<uint32_t>(eos_tok->eos_token_id()) : 0u;

    // Prefill/decode logits are [n_tokens, n_vocab] but llama_sampler::init
    // expects a single row of n_vocab logits. The next token is predicted from
    // the LAST position, so hand the sampler the last row. (Passing the raw
    // tensor pointer made it read row 0 — the first prompt position's logits —
    // so generation started from the wrong distribution regardless of how
    // correct the forward pass was.)
    auto last_logits_row = [&](const Tensor& t) -> const float* {
        const auto sh = t.shape();
        if (sh.dims.empty() || sh.dims.back() <= 0 || sh.size() <= 0) {
            throw std::runtime_error("complete(): empty logits tensor");
        }
        int64_t nv = sh.dims.back();
        int64_t n_rows = sh.size() / nv;
        if (n_rows <= 0) {
            throw std::runtime_error("complete(): logits tensor has no rows");
        }
        return static_cast<const float*>(t.data_ptr()) + (n_rows - 1) * nv;
    };
    sampler.init(last_logits_row(logits), n_vocab);

    for (int32_t i = 0; i < n_predict; ++i) {
        uint32_t next_token = sampler.sample();
        generated.push_back(next_token);

        if (next_token == 0 || next_token == eos) break; // EOS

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
    kv_cache_->clear();
    prefill_chunk_pos_ = 0;
}

void llama_context::emergency_purge() {
    std::cout << "[emergency_purge] Clearing KV cache and freeing memory" << std::endl;
    kv_cache_->clear();
    reset_all();
}

// ─── llama_scheduler ───────────────────────────────────────────────────

llama_scheduler::llama_scheduler(std::shared_ptr<llama_context> ctx, int32_t n_parallel)
    : ctx_(ctx), n_parallel_(n_parallel) {
}

llama_scheduler::~llama_scheduler() {
    stop();
}

bool llama_scheduler::submit(llama_request req) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!running_) return false;  // stopped: reject, don't strand the waiter
    req.submitted_at = std::chrono::steady_clock::now();
    queue_.push(std::move(req));
    cv_.notify_one();
    return true;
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
    // D6: requests queued but never admitted must not strand their waiters
    // (promise-based HTTP workers would block forever on a stopped loop) —
    // settle them with the error callback. In-flight (active) requests
    // already completed inside the joined thread's last step.
    std::lock_guard<std::mutex> lock(mutex_);
    while (!queue_.empty()) {
        auto req = std::move(queue_.top());
        queue_.pop();
        if (req.error_callback) {
            req.error_callback("server shutting down");
        }
    }
}

void llama_scheduler::step() {
    std::lock_guard<std::mutex> lock(mutex_);

    // Move queued requests into active (up to n_parallel)
    while (!queue_.empty() && static_cast<int32_t>(active_.size()) < n_parallel_) {
        active_.push_back(std::move(queue_.top()));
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
