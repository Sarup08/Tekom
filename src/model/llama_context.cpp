#include "tekom/model/llama_context.h"
#include "tekom/model/llama_scheduler.h"
#include "tekom/model/model_graph_builder.h"
#include "tekom/backend/cpu/cpu_allocator.h"
#include "tekom/backend/backend_factory.h"
#include "tekom/core/quant_block.h"
#include "tekom/core/turbo_quant.h"
#include "tekom/runtime/transformer_executor.h"
#include "tekom/runtime/speculative_decode.h"
#include "tekom/tokenizer/tokenizer_base.h"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <random>
#include <unordered_map>
#include <chrono>
#include <iostream>
#include <atomic>
#include <cerrno>

#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <fcntl.h>
#include <unistd.h>

namespace tekom {

// Name (case-insensitive) -> cache type. Throws for anything outside the
// supported set: f32, f16, bf16, q8_0, q4_0, q5_0, q4_1, q5_1, turbo, nvfp4.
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
    if (n == "turbo" || n == "turboq" || n == "turboquant") return QuantType::TURBO;
    if (n == "nvfp4" || n == "fp4") return QuantType::NVFP4_KV;
    throw std::runtime_error("Unsupported KV cache type '" + name +
        "' (supported: f32, f16, bf16, q8_0, q4_0, q5_0, q4_1, q5_1, turbo, nvfp4)");
}

// ─── kv_pool_storage (SSD-tiered KV pools, ADR 0020) ───────────────────
//
// ponytail: the statvfs headroom check is creation-time best-effort — a disk
// that fills MID-RUN still SIGBUSes on writeback (uncatchable). Upgrade path:
// Phase-2 Splash-style admission/quota (reference/splash docs/internals.md
// "Disk tier"). No msync/fsync by design: the page cache is the only copy;
// the file is ephemeral (unlinked at open), KV dies with the process and is
// regenerable by re-prefill.

namespace {

std::atomic<int> kv_file_seq{0};

// TEKOM_KV_STORAGE: unset/"file" -> file-backed pools in $TMPDIR (default:
// pressure-activated tiering — the page cache IS the hot/cold manager); a
// directory path -> file-backed there; "ram" -> the historical RAM vector
// pool (the byte-identity oracle). Read per view construction (precedent:
// is_zero_copy_enabled, llama_model.cpp).
std::string kv_storage_dir() {
    const char* v = getenv("TEKOM_KV_STORAGE");
    if (v == nullptr || *v == '\0' || std::strcmp(v, "file") == 0) {
        const char* t = getenv("TMPDIR");
        return (t != nullptr && *t != '\0') ? std::string(t) : std::string("/tmp");
    }
    if (std::strcmp(v, "ram") == 0) return {};
    return std::string(v);
}

constexpr uint64_t kKvStorageMinFree = 256ull << 20;  // "effectively full" floor

}  // namespace

kv_pool_storage::kv_pool_storage(const std::string& dir) {
    if (dir.empty()) return;  // RAM mode — today's behavior, byte for byte
    file_ = true;
    struct statvfs sv;
    if (statvfs(dir.c_str(), &sv) != 0) {
        throw std::runtime_error("KV storage: statvfs('" + dir + "') failed: " + strerror(errno));
    }
    const uint64_t free_bytes = static_cast<uint64_t>(sv.f_bavail) * sv.f_frsize;
    if (free_bytes < kKvStorageMinFree) {
        throw std::runtime_error("KV storage: '" + dir + "' has " + std::to_string(free_bytes) +
            " B free (< " + std::to_string(kKvStorageMinFree) +
            " B floor); refusing file-backed KV pools — free disk space or set TEKOM_KV_STORAGE=ram");
    }
    std::string d = dir;
    if (d.back() != '/') d += '/';
    const std::string path = d + "tekom-kv-" + std::to_string(static_cast<long>(::getpid())) +
                             "-" + std::to_string(kv_file_seq.fetch_add(1)) + ".tmp";
    fd_ = ::open(path.c_str(), O_RDWR | O_CREAT | O_EXCL, 0600);
    if (fd_ < 0) {
        throw std::runtime_error("KV storage: cannot create '" + path + "': " + strerror(errno));
    }
    if (::unlink(path.c_str()) != 0) {  // no directory entry; blocks freed at close
        const int e = errno;
        ::close(fd_);
        fd_ = -1;
        throw std::runtime_error("KV storage: cannot unlink '" + path + "': " + strerror(e));
    }
}

kv_pool_storage::~kv_pool_storage() {
    if (base_ != nullptr) ::munmap(base_, cap_);
    if (fd_ >= 0) ::close(fd_);  // unlink-at-open: the last close frees the blocks
}

void kv_pool_storage::grow_file(size_t n) {
    const size_t page = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
    size_t new_cap = ((n + page - 1) / page) * page;   // page-rounded n
    if (new_cap < cap_ * 2) new_cap = cap_ * 2;         // geometric: no per-block remaps
    if (::ftruncate(fd_, static_cast<off_t>(new_cap)) != 0) {
        throw std::runtime_error("KV storage: ftruncate(" + std::to_string(new_cap) +
                                 ") failed: " + strerror(errno));
    }
    void* p = ::mmap(nullptr, new_cap, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
    if (p == MAP_FAILED) {
        throw std::runtime_error("KV storage: mmap(" + std::to_string(new_cap) +
                                 ") failed: " + strerror(errno));
    }
    if (base_ != nullptr) ::munmap(base_, cap_);  // only after the new mapping exists
    base_ = p;
    cap_ = new_cap;
}

void kv_pool_storage::resize(size_t n, uint8_t v) {
    if (!file_) { ram_.resize(n, v); return; }
    if (n > cap_) grow_file(n);
    if (n > size_ && n > 0) ::memset(static_cast<uint8_t*>(base_) + size_, v, n - size_);
    size_ = n;
}

void kv_pool_storage::assign(size_t n, uint8_t v) {
    if (!file_) { ram_.assign(n, v); return; }
    if (n > cap_) grow_file(n);
    if (n > 0) ::memset(base_, v, n);
    size_ = n;
}

void kv_pool_storage::advise(size_t off, size_t len, bool cold) {
    if (!file_ || len == 0) return;  // RAM mode: no page cache to steer
    // Demotion hint. Linux has MADV_COLD (write back + demote, mapping
    // intact); macOS does NOT — its data-safe equivalent for file-backed
    // shared mappings is MADV_DONTNEED, which invalidates this mapping's
    // pages after writeback (spike-verified on XNU: .tmp/kv_madvise_spike —
    // mapping/disk/outside all intact, write-after coherent, 8 cycles
    // stable, residency actually drops). Anonymous MADV_DONTNEED would
    // zero-fill, but this path only ever runs file-backed.
#ifdef MADV_COLD
    const int demote = MADV_COLD;
#else
    const int demote = MADV_DONTNEED;
#endif
    // Advisory and best-effort: a failure (or an unsupported hint) just
    // leaves the page cache to its own management.
    ::madvise(static_cast<uint8_t*>(base_) + off, len, cold ? demote : MADV_WILLNEED);
}

// ─── llama_kv_cache_view ───────────────────────────────────────────────

llama_kv_cache_view::llama_kv_cache_view(int32_t n_layer, int32_t n_head_kv,
                                          int32_t head_dim, int32_t max_tokens,
                                          int32_t block_size, int32_t n_slots)
    : n_layer_(n_layer), n_head_kv_(n_head_kv), head_dim_(head_dim),
      block_size_(block_size), n_slots_(1), total_blocks_(0), pool_cap_(0),
      cache_type_name_("f32"), cache_quant_type_(QuantType::FP32),
      k_pool_(kv_storage_dir()), v_pool_(kv_storage_dir()) {
    if (n_layer <= 0) n_layer = 1;
    if (n_head_kv <= 0) n_head_kv = 1;
    if (head_dim <= 0) head_dim = 128;
    if (max_tokens <= 0) max_tokens = 4096;
    if (block_size <= 0) block_size = 16;
    if (n_slots <= 0) n_slots = 1;
    n_slots_ = n_slots;
    total_blocks_ = (max_tokens + block_size - 1) / block_size;
    pool_cap_ = n_slots_ * total_blocks_;

    // Phase-2 hot-tier budget in bytes (TEKOM_KV_HOT_BUDGET). Unset, 0 or
    // unparseable = off (the emergent page-cache behavior). Parsed once per
    // view — the env is process-wide config, not per-call state.
    if (const char* budget_env = std::getenv("TEKOM_KV_HOT_BUDGET")) {
        hot_budget_ = std::strtoull(budget_env, nullptr, 10);
    }

    block_table_.assign(static_cast<size_t>(n_slots_),
                        std::vector<int32_t>(static_cast<size_t>(max_tokens), -1));
    block_offsets_.assign(static_cast<size_t>(n_slots_),
                          std::vector<int32_t>(static_cast<size_t>(max_tokens), 0));

    // The pool starts EMPTY and grows on demand (push_free_block in
    // alloc_block), bounded by pool_cap_ = n_slots_ * total_blocks_. The
    // ctor used to preallocate one slot's worth — a construction-time
    // zero-fill of blocks × kv_bytes_per_block × 2 pools (tens of GB at
    // 1M-ctx geometry) paid even by short runs; vector growth is amortized
    // and alloc_block already handles the empty free list. (F4, KV-cycle
    // review 2026-12-06.)
}

void llama_kv_cache_view::push_free_block() {
    const size_t per_block = kv_bytes_per_block();
    auto block = std::make_shared<llama_kv_block>();
    // Start in the free pool: mark freed so used_blocks() counts it as
    // available. alloc_block() clears the flag when a block is assigned.
    block->freed = true;
    block->ref_count = 0;
    blocks_.push_back(std::move(block));
    // Grow the contiguous pools by one block (resize zero-fills the new tail —
    // the historical per-block zeroing).
    k_pool_.resize(k_pool_.size() + per_block, 0);
    v_pool_.resize(v_pool_.size() + per_block, 0);
    free_list_.push_back(static_cast<int32_t>(blocks_.size() - 1));
}

llama_kv_cache_view::~llama_kv_cache_view() {
    clear();
}

size_t llama_kv_cache_view::kv_bytes_per_token_layer() const {
    if (cache_quant_type_ == QuantType::TURBO) {
        // One codebook row per kv head; turbo_row_bytes throws if head_dim
        // isn't a power of two (the Walsh-Hadamard requirement).
        return static_cast<size_t>(n_head_kv_) * static_cast<size_t>(turbo_row_bytes(head_dim_));
    }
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

// ─── Phase-2 hot-tier residency (ADR 0020 Phase 2, TEKOM_KV_HOT_BUDGET) ───
//
// mark_fetched is called by the QSA-gather decode path with the selection
// window — the only place a fetch set is a strict subset of the pool (dense
// decode fetches everything, so there is nothing selective to manage).
// Effects are ADVISORY madvise hints only; pool content and outputs never
// change.

void llama_kv_cache_view::mark_fetched(int32_t slot, const int32_t* positions, int64_t n) {
    // Off unless the knob is set, the pools are file-backed, and there is
    // work (RAM mode has no page cache to steer).
    if (hot_budget_ == 0 || positions == nullptr || n <= 0) return;
    if (!k_pool_.file_backed()) return;
    if (slot < 0 || slot >= n_slots_) return;
    const std::vector<int32_t>& table = block_table_[static_cast<size_t>(slot)];
    if (block_stamp_.size() < blocks_.size()) {
        // Lazy sizing: the pool grows geometrically (alloc_block).
        block_stamp_.resize(blocks_.size(), 0);
        block_state_.resize(blocks_.size(), 0);
    }
    const uint32_t step = ++fetch_step_;
    const size_t per_block = kv_bytes_per_block();
    for (int64_t i = 0; i < n; ++i) {
        const int32_t p = positions[i];
        if (p < 0 || p >= static_cast<int32_t>(table.size())) continue;
        const int32_t b = table[static_cast<size_t>(p)];
        if (b < 0 || static_cast<size_t>(b) >= blocks_.size()) continue;
        if (block_state_[static_cast<size_t>(b)] != 1) {
            // Unknown -> hot (first fetch) or cold -> hot (re-heat): prefetch
            // the block's pages before the kernel reads them.
            advise_block(b, /*cold=*/false);
            hot_bytes_ += per_block;
            ++hot_blocks_;
            block_state_[static_cast<size_t>(b)] = 1;
        }
        block_stamp_[static_cast<size_t>(b)] = step;
    }
    // Enforcement runs only while over budget — each pass demotes back down
    // to it, so the scan is self-limiting. A budget below one call's fetch
    // set is a misconfiguration: the current fetch set is protected and
    // simply stays resident.
    if (hot_bytes_ > hot_budget_) enforce_hot_budget();
}

void llama_kv_cache_view::enforce_hot_budget() {
    // Demote (the storage advise's cold hint) the least-recently-fetched
    // hot blocks down to the budget. Blocks stamped by the CURRENT
    // mark_fetched call (stamp == fetch_step_) are never demoted, so a live
    // fetch set is protected.
    // ponytail: full O(pool_blocks) candidate scan per enforcing call; a
    // (stamp, block) heap is the upgrade path if enforcement ever shows in
    // a profile.
    std::vector<int32_t> candidates;
    for (size_t b = 0; b < block_state_.size(); ++b) {
        if (block_state_[b] == 1 && block_stamp_[b] < fetch_step_) {
            candidates.push_back(static_cast<int32_t>(b));
        }
    }
    // Demote until the WHOLE hot set (candidates + the protected current
    // fetch set) fits the budget — not just the candidates.
    const size_t keep = static_cast<size_t>(hot_budget_ / kv_bytes_per_block());
    if (hot_blocks_ <= keep) return;  // fits; nothing to demote
    size_t cut = static_cast<size_t>(hot_blocks_) - keep;
    if (cut > candidates.size()) cut = candidates.size();  // the current fetch
    // set alone exceeds the budget (misconfiguration): demote everything
    // eligible and let the excess stay resident.
    std::nth_element(candidates.begin(), candidates.begin() + static_cast<std::ptrdiff_t>(cut),
                     candidates.end(), [this](int32_t a, int32_t b) {
                         return block_stamp_[static_cast<size_t>(a)] <
                                block_stamp_[static_cast<size_t>(b)];
                     });
    const size_t per_block = kv_bytes_per_block();
    for (size_t i = 0; i < cut; ++i) {
        const size_t b = static_cast<size_t>(candidates[i]);
        advise_block(candidates[i], /*cold=*/true);
        block_state_[b] = 2;  // cold
        hot_bytes_ -= per_block;
        --hot_blocks_;
    }
}

void llama_kv_cache_view::advise_block(int32_t block, bool cold) {
    const size_t per_block = kv_bytes_per_block();
    const size_t off = static_cast<size_t>(block) * per_block;
    const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    // Page-align outward: madvise requires a page-aligned address and block
    // strides aren't page multiples, so a hint can bleed into the adjacent
    // block's edge pages (a demote may spuriously cold a hot neighbour —
    // cost is one refault; the hints are advisory). Clamp the tail to the
    // pool size so the last block's range stays inside the mapping.
    // ponytail: page-aligned block layout (Splash's 4 KiB pages, MFlashKV)
    // would remove the bleed; not worth re-laying-out the pools for hints.
    size_t end = ((off + per_block + page - 1) / page) * page;
    if (end > k_pool_.size()) end = k_pool_.size();
    const size_t start = (off / page) * page;
    if (end <= start) return;
    k_pool_.advise(start, end - start, cold);
    v_pool_.advise(start, end - start, cold);
}

bool llama_kv_cache_view::block_hot(int32_t block) const {
    return block >= 0 && static_cast<size_t>(block) < block_state_.size() &&
           block_state_[static_cast<size_t>(block)] == 1;
}

void llama_kv_cache_view::reset_hot_tier() {
    std::fill(block_state_.begin(), block_state_.end(), 0);
    std::fill(block_stamp_.begin(), block_stamp_.end(), 0);
    hot_bytes_ = 0;
    hot_blocks_ = 0;
}

int32_t llama_kv_cache_view::alloc_block() {
    if (free_list_.empty()) {
        if (static_cast<int32_t>(blocks_.size()) >= pool_cap_) {
            return -1;  // pool exhausted (every slot at capacity) — caller throws
        }
        push_free_block();  // bounded on-demand pool growth (D6)
    }
    int32_t block_idx = free_list_.back();
    free_list_.pop_back();

    blocks_[static_cast<size_t>(block_idx)]->freed = false;
    blocks_[static_cast<size_t>(block_idx)]->ref_count = 1;
    return block_idx;
}

void llama_kv_cache_view::free_block(int32_t block_idx) {
    // Bound = blocks_.size(), NOT total_blocks_: the pool grows on demand to
    // pool_cap_ = n_slots * total_blocks_ (alloc_block/push_free_block), so
    // in multi-slot configs valid blocks exist beyond total_blocks_ — the old
    // bound silently leaked every grown block (free became a no-op; clear_slot
    // reset the table but the pool never recovered). Self-guard on the freed
    // flag + ref_count zeroing: the double-free invariant used to live in the
    // callers (clear_slot dedupes via the flag); a second free would push the
    // block onto free_list_ twice and hand it to two owners.
    if (block_idx < 0 || block_idx >= static_cast<int32_t>(blocks_.size())) return;
    llama_kv_block& blk = *blocks_[static_cast<size_t>(block_idx)];
    if (blk.freed || blk.ref_count <= 0) return;

    if (blk.ref_count > 1) {
        // Shared block (inc_ref'd): dropping one reference, not freeing.
        blk.ref_count--;
        return;
    }
    // Last reference: zero out the block's pool slice, mark freed, recycle.
    const size_t per_block = kv_bytes_per_block();
    const size_t base = static_cast<size_t>(block_idx) * per_block;
    std::fill(k_pool_.begin() + base, k_pool_.begin() + base + per_block, 0);
    std::fill(v_pool_.begin() + base, v_pool_.begin() + base + per_block, 0);
    // Drop hot-tier state with the block: it may be recycled, and the
    // accounting must not carry a freed block's bytes.
    if (static_cast<size_t>(block_idx) < block_state_.size() &&
        block_state_[static_cast<size_t>(block_idx)] == 1) {
        block_state_[static_cast<size_t>(block_idx)] = 0;
        hot_bytes_ -= per_block;
        --hot_blocks_;
    }
    blk.freed = true;
    blk.ref_count = 0;
    free_list_.push_back(block_idx);
}

void llama_kv_cache_view::inc_ref(int32_t block_idx) {
    if (block_idx >= 0 && block_idx < static_cast<int32_t>(blocks_.size())) {
        auto& blk = *blocks_[static_cast<size_t>(block_idx)];
        if (!blk.freed) blk.ref_count++;
    }
}

void llama_kv_cache_view::dec_ref(int32_t block_idx) {
    if (block_idx >= 0 && block_idx < static_cast<int32_t>(blocks_.size())) {
        auto& blk = *blocks_[static_cast<size_t>(block_idx)];
        if (blk.freed || blk.ref_count <= 0) return;
        if (blk.ref_count > 1) {
            blk.ref_count--;
        } else {
            // Last reference: hand to free_block (which frees at ref_count==1).
            // The old code decremented to 0 first, and free_block's `<= 0`
            // guard then rejected it — dec_ref'd blocks were never recycled.
            free_block(block_idx);
        }
    }
}

// Shared bounds check for store_*/load_*: slot, token and layer must be in
// range and the token's block must be a valid, non-negative index.
bool llama_kv_cache_view::kv_ptr_in_range(int32_t slot, int32_t token_idx, int32_t layer) const {
    if (slot < 0 || slot >= n_slots_) return false;
    const std::vector<int32_t>& table = block_table_[static_cast<size_t>(slot)];
    if (token_idx < 0 || token_idx >= static_cast<int32_t>(table.size())) return false;
    if (layer < 0 || layer >= n_layer_) return false;
    int32_t block_idx = table[static_cast<size_t>(token_idx)];
    return block_idx >= 0 && block_idx < static_cast<int32_t>(blocks_.size());
}

void llama_kv_cache_view::set_block_table_entry(int32_t slot, int32_t token_idx, int32_t block_idx) {
    // F6 (2026-12-06): an out-of-range slot/token was a SILENT no-op — a
    // caller bug surfacing later as corrupt attention reads. Fail loud like
    // store_key. block_idx itself stays unconstrained: -1 is the legal
    // "hole" marker (kv_ptr_in_range rejects it on load).
    if (slot < 0 || slot >= n_slots_) {
        throw std::runtime_error("set_block_table_entry: slot out of range (slot=" +
            std::to_string(slot) + ", n_slots=" + std::to_string(n_slots_) + ")");
    }
    std::vector<int32_t>& table = block_table_[static_cast<size_t>(slot)];
    if (token_idx < 0 || token_idx >= static_cast<int32_t>(table.size())) {
        throw std::runtime_error("set_block_table_entry: token out of range (token=" +
            std::to_string(token_idx) + ", table_size=" + std::to_string(table.size()) + ")");
    }
    table[static_cast<size_t>(token_idx)] = block_idx;
}

void llama_kv_cache_view::set_block_offset(int32_t slot, int32_t token_idx, int32_t offset) {
    // F6 (2026-12-06): fail loud on an out-of-range slot/token (was a
    // silent no-op); see set_block_table_entry.
    if (slot < 0 || slot >= n_slots_) {
        throw std::runtime_error("set_block_offset: slot out of range (slot=" +
            std::to_string(slot) + ", n_slots=" + std::to_string(n_slots_) + ")");
    }
    std::vector<int32_t>& offsets = block_offsets_[static_cast<size_t>(slot)];
    if (token_idx < 0 || token_idx >= static_cast<int32_t>(offsets.size())) {
        throw std::runtime_error("set_block_offset: token out of range (token=" +
            std::to_string(token_idx) + ", table_size=" + std::to_string(offsets.size()) + ")");
    }
    offsets[static_cast<size_t>(token_idx)] = offset;
}

void llama_kv_cache_view::set_cache_type(const std::string& type) {
    QuantType q = kv_cache_type_from_name(type);
    if (used_blocks() != 0) {
        throw std::runtime_error("set_cache_type: cannot change the KV cache type while blocks are in use");
    }
    cache_quant_type_ = q;
    cache_type_name_ = type;
    // Re-lay-out the pool storage for the new type (same re-zero as the old
    // per-block re-assign, over the contiguous pools).
    const size_t per_block = kv_bytes_per_block();  // throws if head_dim is incompatible
    k_pool_.assign(blocks_.size() * per_block, 0);
    v_pool_.assign(blocks_.size() * per_block, 0);
}

void llama_kv_cache_view::store_key(int32_t slot, int32_t token_idx, int32_t layer, const float* src) {
    if (!kv_ptr_in_range(slot, token_idx, layer)) {
        throw std::runtime_error("store_key: out of range (slot=" + std::to_string(slot) +
            ", token=" + std::to_string(token_idx) + ", layer=" + std::to_string(layer) + ")");
    }
    const std::vector<int32_t>& table = block_table_[static_cast<size_t>(slot)];
    const std::vector<int32_t>& offsets = block_offsets_[static_cast<size_t>(slot)];
    QuantLayout layout = quant_layout(cache_quant_type_);
    uint8_t* dst = k_pool_.data() +
                   static_cast<size_t>(table[static_cast<size_t>(token_idx)]) * kv_bytes_per_block() +
                   kv_block_base(offsets[static_cast<size_t>(token_idx)], layer);
    if (cache_quant_type_ == QuantType::TURBO) {  // one codebook row per kv head
        const int rb = turbo_row_bytes(head_dim_);
        for (int32_t h = 0; h < n_head_kv_; ++h)
            turbo_encode(src + h * head_dim_, head_dim_, dst + h * rb);
        return;
    }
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

void llama_kv_cache_view::store_value(int32_t slot, int32_t token_idx, int32_t layer, const float* src) {
    if (!kv_ptr_in_range(slot, token_idx, layer)) {
        throw std::runtime_error("store_value: out of range (slot=" + std::to_string(slot) +
            ", token=" + std::to_string(token_idx) + ", layer=" + std::to_string(layer) + ")");
    }
    const std::vector<int32_t>& table = block_table_[static_cast<size_t>(slot)];
    const std::vector<int32_t>& offsets = block_offsets_[static_cast<size_t>(slot)];
    QuantLayout layout = quant_layout(cache_quant_type_);
    uint8_t* dst = v_pool_.data() +
                   static_cast<size_t>(table[static_cast<size_t>(token_idx)]) * kv_bytes_per_block() +
                   kv_block_base(offsets[static_cast<size_t>(token_idx)], layer);
    if (cache_quant_type_ == QuantType::TURBO) {  // one codebook row per kv head
        const int rb = turbo_row_bytes(head_dim_);
        for (int32_t h = 0; h < n_head_kv_; ++h)
            turbo_encode(src + h * head_dim_, head_dim_, dst + h * rb);
        return;
    }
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

bool llama_kv_cache_view::load_key(int32_t slot, int32_t token_idx, int32_t layer, float* dst) const {
    if (!kv_ptr_in_range(slot, token_idx, layer)) return false;  // sparse prefix: no entry
    const std::vector<int32_t>& table = block_table_[static_cast<size_t>(slot)];
    const std::vector<int32_t>& offsets = block_offsets_[static_cast<size_t>(slot)];
    QuantLayout layout = quant_layout(cache_quant_type_);
    const uint8_t* src = k_pool_.data() +
                         static_cast<size_t>(table[static_cast<size_t>(token_idx)]) * kv_bytes_per_block() +
                         kv_block_base(offsets[static_cast<size_t>(token_idx)], layer);
    if (cache_quant_type_ == QuantType::TURBO) {  // one codebook row per kv head
        const int rb = turbo_row_bytes(head_dim_);
        for (int32_t h = 0; h < n_head_kv_; ++h)
            turbo_decode(src + h * rb, head_dim_, dst + h * head_dim_);
        return true;
    }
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

bool llama_kv_cache_view::load_value(int32_t slot, int32_t token_idx, int32_t layer, float* dst) const {
    if (!kv_ptr_in_range(slot, token_idx, layer)) return false;  // sparse prefix: no entry
    const std::vector<int32_t>& table = block_table_[static_cast<size_t>(slot)];
    const std::vector<int32_t>& offsets = block_offsets_[static_cast<size_t>(slot)];
    QuantLayout layout = quant_layout(cache_quant_type_);
    const uint8_t* src = v_pool_.data() +
                         static_cast<size_t>(table[static_cast<size_t>(token_idx)]) * kv_bytes_per_block() +
                         kv_block_base(offsets[static_cast<size_t>(token_idx)], layer);
    if (cache_quant_type_ == QuantType::TURBO) {  // one codebook row per kv head
        const int rb = turbo_row_bytes(head_dim_);
        for (int32_t h = 0; h < n_head_kv_; ++h)
            turbo_decode(src + h * rb, head_dim_, dst + h * head_dim_);
        return true;
    }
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

const uint8_t* llama_kv_cache_view::raw_key_row(int32_t slot, int32_t token_idx, int32_t layer) const {
    if (!kv_ptr_in_range(slot, token_idx, layer)) return nullptr;  // sparse prefix: no entry
    const std::vector<int32_t>& table = block_table_[static_cast<size_t>(slot)];
    const std::vector<int32_t>& offsets = block_offsets_[static_cast<size_t>(slot)];
    return k_pool_.data() +
           static_cast<size_t>(table[static_cast<size_t>(token_idx)]) * kv_bytes_per_block() +
           kv_block_base(offsets[static_cast<size_t>(token_idx)], layer);
}

const uint8_t* llama_kv_cache_view::raw_value_row(int32_t slot, int32_t token_idx, int32_t layer) const {
    if (!kv_ptr_in_range(slot, token_idx, layer)) return nullptr;  // sparse prefix: no entry
    const std::vector<int32_t>& table = block_table_[static_cast<size_t>(slot)];
    const std::vector<int32_t>& offsets = block_offsets_[static_cast<size_t>(slot)];
    return v_pool_.data() +
           static_cast<size_t>(table[static_cast<size_t>(token_idx)]) * kv_bytes_per_block() +
           kv_block_base(offsets[static_cast<size_t>(token_idx)], layer);
}

int32_t llama_kv_cache_view::block_table_entry(int32_t slot, int32_t token_idx) const {
    if (slot < 0 || slot >= n_slots_) return -1;
    const std::vector<int32_t>& table = block_table_[static_cast<size_t>(slot)];
    if (token_idx < 0 || token_idx >= static_cast<int32_t>(table.size())) return -1;
    return table[static_cast<size_t>(token_idx)];
}

void llama_kv_cache_view::clear_slot(int32_t slot) {
    if (slot < 0 || slot >= n_slots_) return;
    std::vector<int32_t>& table = block_table_[static_cast<size_t>(slot)];
    // Free each distinct block the slot owns (v1: no cross-slot sharing —
    // the scheduler assigns one block table per sequence). A block already
    // freed earlier in this pass is skipped via its freed flag.
    for (size_t t = 0; t < table.size(); ++t) {
        int32_t b = table[t];
        table[t] = -1;
        if (b < 0 || blocks_[static_cast<size_t>(b)]->freed) continue;
        free_block(b);
    }
    std::fill(block_offsets_[static_cast<size_t>(slot)].begin(),
              block_offsets_[static_cast<size_t>(slot)].end(), 0);
}

void llama_kv_cache_view::rollback_from(int32_t slot, int32_t from_pos) {
    if (slot < 0 || slot >= n_slots_) return;
    std::vector<int32_t>& table = block_table_[static_cast<size_t>(slot)];
    const int32_t n = static_cast<int32_t>(table.size());
    // Negative from_pos is a caller bug — a no-op, NOT a clamp to 0 (that
    // would silently clear the whole slot; clear_slot owns that job).
    if (from_pos < 0 || from_pos >= n) return;

    // Blocks still referenced by the committed prefix survive (a 16-token
    // block can straddle the accept boundary).
    std::vector<uint8_t> alive(static_cast<size_t>(blocks_.size()), 0);
    for (int32_t p = 0; p < from_pos; ++p) {
        const int32_t b = table[static_cast<size_t>(p)];
        if (b >= 0 && b < static_cast<int32_t>(blocks_.size()))
            alive[static_cast<size_t>(b)] = 1;
    }
    // Hole the rejected region; free each block only it referenced (once —
    // the alive mark doubles as the dedupe, mirroring clear_slot's freed-flag).
    for (int32_t p = from_pos; p < n; ++p) {
        const int32_t b = table[static_cast<size_t>(p)];
        table[static_cast<size_t>(p)] = -1;
        if (b >= 0 && b < static_cast<int32_t>(blocks_.size()) &&
            !alive[static_cast<size_t>(b)]) {
            alive[static_cast<size_t>(b)] = 1;
            free_block(b);
        }
    }
}

int32_t llama_kv_cache_view::used_blocks() const {
    int32_t count = 0;
    for (size_t i = 0; i < blocks_.size(); ++i) {
        if (!blocks_[i]->freed) count++;
    }
    return count;
}

size_t llama_kv_cache_view::memory_used_bytes() const {
    return static_cast<size_t>(used_blocks()) * 2 * kv_bytes_per_block(); // key + value
}

size_t llama_kv_cache_view::memory_total_bytes() const {
    return static_cast<size_t>(pool_cap_) * 2 * kv_bytes_per_block();
}

void llama_kv_cache_view::clear() {
    std::fill(k_pool_.begin(), k_pool_.end(), 0);
    std::fill(v_pool_.begin(), v_pool_.end(), 0);
    for (auto& block : blocks_) {
        block->freed = true;
        block->ref_count = 1;
    }
    free_list_.clear();
    for (size_t i = 0; i < blocks_.size(); ++i) {
        free_list_.push_back(static_cast<int32_t>(i));
    }
    for (auto& table : block_table_) {
        std::fill(table.begin(), table.end(), -1);
    }
    for (auto& offsets : block_offsets_) {
        std::fill(offsets.begin(), offsets.end(), 0);
    }
    next_block_idx_ = 0;
    reset_hot_tier();
}

bool llama_kv_cache_view::defrag(float threshold) {
    // Defrag MOVES blocks — every stamp/state index goes stale; restart the
    // hot-tier tracking from unknown (conservative; everything is advisory).
    reset_hot_tier();
    // Simple defragmentation: move all used blocks to the front. Tokens map to
    // blocks via the per-slot block tables, so every move must remap the tokens
    // that point at the source block (they now live at the destination block).
    int32_t n_blocks = static_cast<int32_t>(blocks_.size());
    std::vector<int32_t> remap(static_cast<size_t>(n_blocks), -1);
    int32_t write_pos = 0;
    for (int32_t read_pos = 0; read_pos < n_blocks; ++read_pos) {
        if (!blocks_[static_cast<size_t>(read_pos)]->freed) {
            if (write_pos != read_pos) {
                // Move the block's data: pool slice memcpy (the pools are
                // block-indexed, so the slot identity moves with the data).
                const size_t per_block = kv_bytes_per_block();
                const size_t w = static_cast<size_t>(write_pos) * per_block;
                const size_t r = static_cast<size_t>(read_pos) * per_block;
                std::memcpy(k_pool_.data() + w, k_pool_.data() + r, per_block);
                std::memcpy(v_pool_.data() + w, v_pool_.data() + r, per_block);
                blocks_[static_cast<size_t>(write_pos)] = blocks_[static_cast<size_t>(read_pos)];
                blocks_[static_cast<size_t>(write_pos)]->freed = false;
                // Fresh metadata for the vacated slot; zero its pool slice (a
                // later alloc + store assumes a clean, zeroed block).
                blocks_[static_cast<size_t>(read_pos)] = std::make_shared<llama_kv_block>();
                blocks_[static_cast<size_t>(read_pos)]->freed = true;
                std::fill(k_pool_.begin() + r, k_pool_.begin() + r + per_block, 0);
                std::fill(v_pool_.begin() + r, v_pool_.begin() + r + per_block, 0);
                remap[static_cast<size_t>(read_pos)] = write_pos;
            }
            write_pos++;
        }
    }
    for (auto& table : block_table_) {
        for (size_t t = 0; t < table.size(); ++t) {
            if (table[t] >= 0 && remap[static_cast<size_t>(table[t])] != -1) {
                table[t] = remap[static_cast<size_t>(table[t])];
            }
        }
    }
    free_list_.clear();
    for (int32_t i = write_pos; i < n_blocks; ++i) {
        free_list_.push_back(i);
    }
    return true;
}

// ─── llama_batch ───────────────────────────────────────────────────────

llama_batch llama_batch::init(int32_t n_tokens_max, int32_t n_seq_max) {
    llama_batch batch;
    batch.tokens.reserve(static_cast<size_t>(n_tokens_max));
    batch.positions.reserve(static_cast<size_t>(n_tokens_max));
    batch.seq_ids.reserve(static_cast<size_t>(n_tokens_max));
    batch.logits.reserve(static_cast<size_t>(n_tokens_max));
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
    image_patches.clear();
    n_tokens = 0;
}

// ─── patch carry for chunked prefill ───────────────────────────────────

VisionImagePatch carry_patch_for_chunk(const VisionImagePatch& patch,
                                       int32_t chunk_start, int32_t chunk_end) {
    const size_t slots = patch.placeholder_indices.size();
    if (slots == 0 || patch.rows.size() % slots != 0) {
        throw std::runtime_error("chunked_prefill: malformed image patch");
    }
    const size_t n_embd = patch.rows.size() / slots;
    VisionImagePatch sub;
    for (size_t i = 0; i < slots; ++i) {
        const int32_t slot = patch.placeholder_indices[i];
        if (slot < chunk_start || slot >= chunk_end) continue;
        sub.placeholder_indices.push_back(slot - chunk_start);
        const size_t off = i * n_embd;
        sub.rows.insert(sub.rows.end(), patch.rows.begin() + off, patch.rows.begin() + off + n_embd);
    }
    return sub;
}

// ─── llama_sampler ─────────────────────────────────────────────────────

// 0 = auto: draw from the OS RNG so concurrent requests get UNCORRELATED
// sequences (the old fixed seed 42 made every stochastic sampler in the
// process start from the same state). An explicit seed makes a request's
// sampling reproducible (tests, debugging). xorshift64 has a fixed point at
// 0 — never seed with zero.
static uint64_t sampler_rng_seed(uint32_t seed) {
    if (seed != 0) return seed;
    std::random_device rd;
    uint64_t s = 0;
    for (int i = 0; i < 8; ++i) s = (s << 8) | static_cast<uint64_t>(rd());
    return s ? s : 0x9E3779B97F4A7C15ULL;
}

llama_sampler::llama_sampler(const llama_sampling_params& params, const ITokenizer* tok)
    : params_(params), rng_(sampler_rng_seed(params_.seed)), tokenizer_(tok) {
}

llama_sampler::~llama_sampler() {
}

void llama_sampler::init(const float* logits, int32_t n_vocab) {
    n_vocab_ = n_vocab;
    candidates_.resize(static_cast<size_t>(n_vocab));
    for (size_t i = 0; i < static_cast<size_t>(n_vocab); ++i) {
        candidates_[i].id = static_cast<uint32_t>(i);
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

    float kth_logit = candidates_[static_cast<size_t>(k - 1)].logit;

    // Zero out everything below the k-th
    for (size_t i = static_cast<size_t>(k); i < static_cast<size_t>(n_vocab_); ++i) {
        candidates_[i].logit = -INFINITY;
    }
    candidates_.resize(static_cast<size_t>(n_vocab_));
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
    size_t cutoff_idx = candidates_.size();

    for (size_t i = 0; i < candidates_.size(); ++i) {
        float p = std::exp(candidates_[i].logit - max_logit) / sum_exp;
        cumulative += p;
        if (cumulative > params_.top_p) {
            cutoff_idx = i + 1;
            break;
        }
    }

    // Zero out tokens beyond cutoff
    for (size_t i = cutoff_idx; i < candidates_.size(); ++i) {
        candidates_[i].logit = -INFINITY;
    }
}

void llama_sampler::apply_min_p() {
    if (params_.min_p <= 0.0f) return;

    // Find max logit
    float max_logit = -INFINITY;
    for (const auto& c : candidates_) {
        if (c.logit > max_logit) max_logit = c.logit;
    }

    // Keep tokens with p_i >= min_p * p_max. After the max-logit shift,
    // p_i = exp(logit_i - max)/sum_exp and p_max = 1/sum_exp, so sum_exp
    // cancels: keep iff exp(logit_i - max) >= min_p.
    // MASK ONLY — the old version compacted survivors to the front, leaving
    // a survivor's original slot live and double-counting it in the final
    // softmax (C2).
    for (auto& c : candidates_) {
        if (std::exp(c.logit - max_logit) < params_.min_p) {
            c.logit = -INFINITY;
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
    // Reference chain order (llama.cpp): temperature, then top_k, top_p,
    // min_p. top_k is invariant to the order (positive scaling preserves
    // ranking); top_p/min_p cutoffs are taken over the temperature-scaled
    // softmax (the old order filtered on the unscaled distribution).
    apply_temperature();
    apply_top_k();
    apply_top_p();
    apply_min_p();

    uint32_t chosen;
    if (params_.temperature <= 0.0f) {
        // Greedy (temperature 0): argmax of the filtered logits — the
        // documented convention. Explicit argmax also removes any dependence
        // on candidate order: the old code fell through to a random draw
        // (r ~ 0) that landed on the FIRST live entry — token 0 when no
        // sorting filter had run (C2). Filters can never mask the argmax, so
        // they need no special-casing here.
        size_t best = 0;
        for (size_t i = 1; i < candidates_.size(); ++i) {
            if (candidates_[i].logit > candidates_[best].logit) best = i;
        }
        chosen = candidates_[best].id;
    } else {
        softmax();

        // Sample from the distribution. Zero-probability (masked, -INFINITY
        // logit) candidates are skipped: at r == 0 the cumulative test
        // `r <= cumulative` would otherwise pick the first masked token,
        // which would violate a grammar constraint (B4).
        // Uniform draw in [0,1) from the top 24 bits (float precision).
        const float r = std::ldexp(static_cast<float>(rng_next() >> 40), -24);
        float cumulative = 0.0f;
        chosen = UINT32_MAX;
        for (auto& c : candidates_) {
            if (c.p <= 0.0f) continue;
            cumulative += c.p;
            if (r <= cumulative) {
                chosen = c.id;
                break;
            }
        }
        if (chosen == UINT32_MAX) {
            // Fallback: first live candidate (rounding can leave the
            // cumulative just under 1.0); the last resort is the historical
            // one.
            for (auto& c : candidates_) {
                if (c.p > 0.0f) {
                    chosen = c.id;
                    break;
                }
            }
            if (chosen == UINT32_MAX) chosen = candidates_.back().id;
        }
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

    // Apply repetition penalty to the just-accepted token (k occurrences in
    // the window -> k-fold suppression). Direction is llama.cpp's: positive
    // logits are DIVIDED by the penalty, negative ones multiplied — the old
    // code did the reverse and BOOSTED repeats. It was unreachable until the
    // server penalty wiring exposed it (penalty_range defaulted to 0 and
    // nothing set it). Scope note: only the accepted token is suppressed
    // here (anti-immediate-repeat); count-based suppression is the frequency
    // penalty's job, below.
    if (params_.penalty_repeat > 1.0f && params_.penalty_range > 0) {
        int32_t start = std::max(0, n_prev - params_.penalty_range);
        for (int32_t i = start; i < n_prev; ++i) {
            if (prev_tokens_[static_cast<size_t>(i)] == token_id) {
                for (auto& c : candidates_) {
                    if (c.id == token_id) {
                        if (c.logit > 0) {
                            c.logit /= params_.penalty_repeat;
                        } else {
                            c.logit *= params_.penalty_repeat;
                        }
                    }
                }
            }
        }
    }

    // Frequency/presence penalties (OpenAI-style additive logit biases,
    // llama.cpp penalties.cpp): every candidate that appears in the history
    // loses freq × count, plus present once if it appeared at all. The
    // history is GENERATED tokens only — the sampler never sees prompt ids —
    // a documented gap vs OpenAI's full-context counting. Gated on non-zero:
    // requests that omit the params pay nothing.
    if ((params_.penalty_freq != 0.0f || params_.penalty_present != 0.0f) && n_prev > 0) {
        std::unordered_map<uint32_t, int32_t> counts;
        for (int32_t i = 0; i < n_prev; ++i) {
            ++counts[prev_tokens_[static_cast<size_t>(i)]];
        }
        for (auto& c : candidates_) {
            auto it = counts.find(c.id);
            if (it == counts.end()) continue;
            c.logit -= params_.penalty_freq * static_cast<float>(it->second);
            c.logit -= params_.penalty_present;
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
    // xorshift64 state advance + splitmix64-style finalizer, FULL 64 bits —
    // the caller maps to [0,1). The old version returned (product >> 33)
    // (31 bits) which sample() divided by UINT64_MAX, so every draw was
    // < 1.2e-10 and "stochastic" sampling secretly always picked the first
    // live candidate (C2).
    rng_ ^= rng_ >> 12;
    rng_ ^= rng_ << 25;
    rng_ ^= rng_ >> 27;
    return rng_ * 0x2545F4914F6CDD1DULL;
}

float llama_sampler::uniform01() {
    // The same 24-bit uniform in [0,1) that sample() draws (top 24 bits).
    return std::ldexp(static_cast<float>(rng_next() >> 40), -24);
}

// ─── llama_context ─────────────────────────────────────────────────────

llama_context::llama_context(std::shared_ptr<llama_model> model, int32_t ctx_size, int32_t n_slots)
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
        // n_slots sizes the paged cache for continuous batching (D6): one
        // block table per concurrent sequence, one shared on-demand pool.
        // gemma4 (Track 3): only the owning layers (0 .. n_layer_kv_from_start-1)
        // store KV — shared-KV layers read the reused slot. The cache is typed by
        // the MAX head_dim across layers so flash/kernel geometry is uniform
        // (SWA layers zero-pad their real heads up to it — see execute_attention).
        int32_t kv_layers = static_cast<int32_t>(graph.layers.size()) * graph.loop_factor;
        int32_t kv_head_dim = graph.layers.empty() ? 0 : graph.layers[0].attn.head_dim;
        if (graph.gemma4.active && graph.gemma4.n_layer_kv_from_start > 0) {
            kv_layers = graph.gemma4.n_layer_kv_from_start;
            kv_head_dim = 0;
            for (const LayerSpec& l : graph.layers) {
                kv_head_dim = std::max(kv_head_dim, l.attn.head_dim);
            }
        }
        // Qwen3.5/Qwen4 (Track 3): recurrent layers carry no KV cache — the
        // full layers are sparse (every 4th) and get a dense 0..N-1 kv_slot,
        // so the cache view holds one slot per full-attention layer. The
        // cache is typed by the MAX head_dim across those layers.
        // (qwen4 previously fell through to the default branch with
        // layers[0] = SSM → head_dim/n_head_kv 0 → a zero-size pool: the
        // server path was silently broken for qwen4; the executor's
        // init_kv_cache always had this branch, the ctor didn't. The MTP
        // block adds its own slot — ADR 0012.)
        int32_t kv_head_kv = graph.layers.empty() ? 0 : graph.layers[0].attn.n_head_kv;
        if (graph.qwen35.active || graph.qwen4.active) {
            kv_layers = 0;
            kv_head_dim = 0;
            kv_head_kv = 0;
            for (const LayerSpec& l : graph.layers) {
                if (l.attn.kind == AttentionSpec::Kind::Softmax &&
                    l.attn.kv_slot >= 0) {
                    kv_layers = std::max(kv_layers, l.attn.kv_slot + 1);
                    kv_head_dim = std::max(kv_head_dim, l.attn.head_dim);
                    kv_head_kv = std::max(kv_head_kv, l.attn.n_head_kv);
                }
            }
            if (graph.qwen4.mtp) {
                kv_layers = std::max(kv_layers, graph.qwen4.mtp_spec.attn.kv_slot + 1);
                kv_head_dim = std::max(kv_head_dim, graph.qwen4.mtp_spec.attn.head_dim);
                kv_head_kv = std::max(kv_head_kv, graph.qwen4.mtp_spec.attn.n_head_kv);
            }
        }
        kv_cache_ = std::make_unique<llama_kv_cache_view>(
            kv_layers,
            kv_head_kv,
            kv_head_dim,
            ctx_size, 16, n_slots);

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

    // Host-RAM release (A5) is WeightDispatcher's job, not ours: load_weights
    // releases each eager tensor's host raw bytes right after its device upload
    // and deliberately KEEPS borrowed (zero-copy) references, so the model stays
    // reloadable. The ctor must NOT free the model — it does not own it: the
    // server keeps model_ alive, and a second llama_context on the same model
    // (probe, test, set_model re-entry) must still work. model->free() also
    // clears tensor_names_/tensor_infos_, which made the model single-use: a
    // second context loaded 0 tensors and its first embedding lookup threw
    // "Token embedding weights not loaded" (real-model repro: two contexts on a
    // zero-copy inkling model). Trade-off: F32-type tensors keep their host
    // FP32 copies (norms/scales for quantized models — small; pure-F32 models
    // keep a full copy — they are small fixtures/encoders here).
}

llama_context::~llama_context() {
}

void llama_context::enable_dflash2_draft(const std::string& draft_model_path) {
    if (!executor_) {
        throw std::runtime_error("enable_dflash2_draft: no executor");
    }
    // The same backend the executor uses (the factory singleton outlives
    // every context); the drafter mirrors the target's slot count so
    // injections and blocks for any admitted slot stay in bounds.
    IBackend* backend = BackendFactory::instance().best_backend();
    dflash2_ = std::make_unique<DFlash2Drafter>(*executor_, draft_model_path, backend,
                                                ctx_size_, kv_cache_->n_slots());
}

void llama_context::dflash2_inject(const llama_batch& batch) {
    if (!dflash2_ || !executor_) return;
    const Tensor& rows = executor_->dflash2_h_rows();
    const Shape& sh = rows.shape();
    // Capture fills [n_tokens, n_cap, n_embd] on single-stream inkling
    // forwards and clears it otherwise (multi-slot batches) — the layout is
    // already what inject() expects (ids ascending == target_layer_ids
    // order == the fusion input's column blocks).
    if (sh.dims.size() != 3 || sh.dims[0] == 0) return;
    const int32_t slot = batch.seq_ids.empty() ? 0 : batch.seq_ids[0];
    dflash2_->inject(static_cast<const float*>(rows.data_ptr()), sh.dims[0], slot,
                     batch.positions.data());
}

int32_t llama_context::sampling_vocab() const {
    if (executor_) {
        const EmbedSpec& e = executor_->graph().embed;
        // Inkling trims LM-head logits to the unpadded (tokenizer) vocab —
        // the sampler must run at the width the executor actually produces.
        if (e.n_vocab_unpadded > 0) return e.n_vocab_unpadded;
    }
    const int32_t v = model_->n_vocab();
    return v > 0 ? v : 32000;  // demo-mode placeholder (the old call sites' default)
}

void llama_context::clear_slot(int32_t slot) {
    kv_cache_->clear_slot(slot);
    if (executor_) executor_->clear_recurrent_state(slot);
    if (dflash2_) dflash2_->clear_slot(slot);
}

Tensor llama_context::encode(const llama_batch& batch) {
    return chunked_prefill(batch);
}

Tensor llama_context::decode(const llama_batch& batch) {
    if (batch.n_tokens == 0) {
        throw std::runtime_error("decode: empty batch");
    }

    // D6 continuous batching: the batch may hold one token PER active slot
    // (each at its own position / seq_id). The executor runs them in ONE
    // forward pass; execute_attention groups the tokens by slot so no
    // sequence attends across another's KV rows.
    int32_t seq_id = (batch.seq_ids.size() > 0) ? batch.seq_ids[0] : 0;

    // Real inference via TransformerExecutor:
    //   Embedding lookup → Transformer layers → Final RMSNorm → LM head → Logits
    // The executor handles weight dispatch, attention computation, and FFN,
    // and it owns KV-cache block allocation + RoPE-at-write-time on the
    // shared view (see execute_attention) — no duplicate allocation or
    // second RoPE pass here.
    Tensor logits;
    if (executor_) {
        logits = executor_->decode(batch);
        // DFlash2 process() hook (ADR 0013): the draft KV receives this
        // forward's captured target features at the batch's own positions —
        // verify rows included, rejected rows included (upstream parity).
        dflash2_inject(batch);
    } else {
        // Fallback: placeholder logits if executor is unavailable
        int32_t n_vocab = model_->n_vocab();
        if (n_vocab <= 0) n_vocab = 32000;
        Shape logits_shape = {batch.n_tokens, n_vocab};
        auto allocator = std::make_shared<CpuMemoryAllocator>();
        const size_t nbytes = static_cast<size_t>(logits_shape.size()) * sizeof(float);
        auto buffer = std::make_shared<Buffer>(std::malloc(nbytes), nbytes, "cpu:0", allocator);
        float* log = static_cast<float*>(buffer->data);
        std::memset(log, 0, nbytes);
        logits = Tensor(logits_shape, DType::FLOAT32, buffer);
    }

    // Update sequence stats (batched decode: stats are per-seq scalars,
    // recorded for the first seq in the batch)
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
            chunk.add_token(batch.tokens[static_cast<size_t>(i)],
                            batch.positions[static_cast<size_t>(i)], seq_id, (i == end - 1));
        }
        // Carry image patches whose slots fall inside this chunk; re-index
        // each slot relative to the chunk.
        for (const auto& patch : batch.image_patches) {
            VisionImagePatch sub = carry_patch_for_chunk(patch, start, end);
            if (!sub.placeholder_indices.empty()) chunk.image_patches.push_back(std::move(sub));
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
        Tensor logits = executor_->prefill(batch);
        // DFlash2 process() hook (ADR 0013): per prefill CHUNK — each chunk's
        // captured rows are injected at that chunk's positions.
        dflash2_inject(batch);
        return logits;
    }

    // Fallback: if executor failed to initialize, generate placeholder logits.
    // This preserves backward compatibility for demo/test paths without a model.
    int32_t n_vocab = model_->n_vocab();
    if (n_vocab <= 0) n_vocab = 32000;

    auto allocator = std::make_shared<CpuMemoryAllocator>();
    Shape logits_shape = {batch.n_tokens, n_vocab};
    const size_t nbytes = static_cast<size_t>(logits_shape.size()) * sizeof(float);
    auto buffer = std::make_shared<Buffer>(std::malloc(nbytes), nbytes, "cpu:0", allocator);

    float* logits = static_cast<float*>(buffer->data);
    std::memset(logits, 0, nbytes);

    return Tensor(logits_shape, DType::FLOAT32, buffer);
}

std::vector<uint32_t> llama_context::complete(
    const std::vector<uint32_t>& prompt_tokens,
    int32_t n_predict,
    const llama_sampling_params& params) {

    // Encoder-only models (BERT track, M7) generate nothing — the prefill
    // output IS the CLS embedding. Fail loud instead of argmaxing an
    // [n_embd] vector as if it were a vocabulary.
    {
        llama_arch arch = model_->meta().arch_id;
        if (arch == llama_arch::BERT || arch == llama_arch::NOMIC_BERT) {
            throw std::runtime_error("complete(): encoder-only model (BERT track) — "
                                     "call encode() and read the CLS embedding "
                                     "(row 0) from its output");
        }
    }

    // complete() is a self-contained request (prompt + n_predict). A previous
    // request on this context leaves its KV blocks allocated and the block
    // table pointing at them; the executor derives seq_k from the cache
    // occupancy, so without this clear it would attend over the stale keys of
    // the earlier request.
    kv_cache_->clear();
    // Same for the draft KV: a second complete() on this context must not
    // draft over the previous request's injected rows.
    if (dflash2_) dflash2_->clear_kv();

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
    // The executor's effective logit width (inkling trims to the unpadded
    // vocab; demo mode keeps the 32000 placeholder default).
    const int32_t n_vocab = sampling_vocab();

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

    // MTP speculative decoding (ADR 0012): when the model carries the nextn
    // block, the decode loop becomes draft→verify rounds — the committed
    // token sequence is invariant to speculation (same tokens, same order).
    // TEKOM_MTP=0 at graph-build time disables the path entirely.
    if (executor_ && executor_->mtp_available()) {
        MtpSpecDecoder spec(*this);
        int32_t pos = static_cast<int32_t>(prompt_tokens.size());
        uint32_t carry = MtpSpecDecoder::kMtpNoCarry;
        while (static_cast<int32_t>(generated.size()) < n_predict) {
            const int32_t budget = n_predict - static_cast<int32_t>(generated.size());
            const auto r = spec.run_round(sampler, 0, pos, budget, eos, carry);
            for (uint32_t t : r.tokens) generated.push_back(t);
            pos = r.next_pos;
            carry = r.carry;
            if (r.eos) break;
        }
        return generated;
    }

    // DFlash2 two-model speculative decoding (ADR 0013): when a drafter is
    // attached, the decode loop becomes block-draft→verify rounds — the
    // committed sequence is invariant to speculation (same acceptance math
    // as MTP). The draft-walk RNG is per-request: request seed ^ 0x85ebca6b
    // (upstream parity), 0 = OS entropy.
    if (dflash2_) {
        DFlash2SpecDecoder spec(*this, *dflash2_);
        std::random_device rd;
        std::mt19937 walk_rng(params.seed != 0 ? (params.seed ^ 0x85ebca6b) : rd());
        int32_t pos = static_cast<int32_t>(prompt_tokens.size());
        uint32_t carry = DFlash2SpecDecoder::kNoCarry;
        while (static_cast<int32_t>(generated.size()) < n_predict) {
            const int32_t budget = n_predict - static_cast<int32_t>(generated.size());
            const auto r = spec.run_round(sampler, 0, pos, budget, eos, carry, walk_rng);
            for (uint32_t t : r.tokens) generated.push_back(t);
            pos = r.next_pos;
            carry = r.carry;
            if (r.eos) break;
        }
        return generated;
    }

    for (int32_t i = 0; i < n_predict; ++i) {
        uint32_t next_token = sampler.sample();
        generated.push_back(next_token);

        if (next_token == 0 || next_token == eos) break; // EOS

        // Decode this token at its position; init the next sampler pass.
        llama_batch decode_batch = llama_batch::init(1, 1);
        decode_batch.add_token(next_token,
                               static_cast<int32_t>(prompt_tokens.size() + static_cast<size_t>(i)),
                               0, true);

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
    if (dflash2_) dflash2_->clear_kv();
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
    if (!ctx_) return;

    const int32_t n_vocab = ctx_->sampling_vocab();
    const int32_t n_slots = ctx_->kv_cache().n_slots();
    int32_t max_active = std::min(n_parallel_, n_slots);
    // Inkling-2 runs concurrently like every other arch since ADR 0018: its
    // per-visit state is [visit][seq], so concurrent requests keep independent
    // KV/conv columns (the old ADR 0016 max_active=1 serialization is gone).
    const ITokenizer* eos_tok = ctx_->model()->tokenizer();
    const uint32_t eos = eos_tok ? static_cast<uint32_t>(eos_tok->eos_token_id()) : 0u;

    // Admit queued requests (priority order) while a KV slot is free.
    // Each admitted request gets its own slot and a persistent sampler;
    // its prompt is prefilled into the slot's KV rows right now.
    while (!queue_.empty() && static_cast<int32_t>(active_.size()) < max_active) {
        auto req = std::move(queue_.top());
        queue_.pop();

        // Caller-pinned slot (seq_id) wins if in range, else first free.
        int32_t slot = (req.seq_id >= 0 && req.seq_id < n_slots)
                           ? req.seq_id
                           : first_free_slot();
        if (slot < 0 || slot_in_use(slot)) {
            // Fail loudly — never strand a promise-backed waiter.
            if (req.error_callback) {
                req.error_callback(slot < 0 ? "no free KV slot"
                                            : "KV slot " + std::to_string(slot) + " is in use");
            } else if (req.callback) {
                req.callback({});
            }
            continue;
        }
        if (req.prompt_tokens.empty()) {
            if (req.error_callback) {
                req.error_callback("empty prompt");
            } else if (req.callback) {
                req.callback({});
            }
            continue;
        }

        active_seq aseq;
        aseq.req = std::move(req);
        aseq.slot = slot;
        aseq.pos = static_cast<int32_t>(aseq.req.prompt_tokens.size());

        Tensor logits;
        try {
            auto t_start = std::chrono::steady_clock::now();
            llama_batch batch = llama_batch::init(aseq.pos, 1);
            for (size_t i = 0; i < aseq.req.prompt_tokens.size(); ++i) {
                batch.add_token(aseq.req.prompt_tokens[i], static_cast<int32_t>(i), slot,
                                i + 1 == aseq.req.prompt_tokens.size());
            }
            logits = ctx_->encode(batch);
            aseq.prefill_end = std::chrono::steady_clock::now();
            total_ttft_ms_ += static_cast<double>(
                                  std::chrono::duration_cast<std::chrono::microseconds>(
                                      aseq.prefill_end - t_start)
                                      .count()) /
                              1000.0;
            n_ttft_samples_++;
        } catch (const std::exception& e) {
            // A request that doesn't fit (prompt beyond the KV pool) fails
            // loud per request — and the loop survives. The slot may hold
            // partially-written rows from the failed prefill; clear it so the
            // next occupant starts from an empty table.
            ctx_->clear_slot(slot);
            if (aseq.req.error_callback) {
                aseq.req.error_callback(std::string("prefill failed: ") + e.what());
            } else if (aseq.req.callback) {
                aseq.req.callback({});
            }
            continue;
        }

        aseq.sampler = std::make_unique<llama_sampler>(aseq.req.sampling, eos_tok);
        if (ctx_->dflash2_available()) {
            // Per-request draft-walk RNG (upstream parity: request seed ^
            // 0x85ebca6b; seed 0 = OS entropy so concurrent requests are
            // uncorrelated).
            std::random_device rd;
            const uint32_t s = aseq.req.sampling.seed;
            aseq.dflash2_rng.seed(s != 0 ? (s ^ 0x85ebca6b) : rd());
        }
        // The prediction row is the LAST row of the returned prefill logits —
        // mirroring complete()'s last_logits_row. The generic executor path
        // compacts prefill logits to the flagged rows (exactly the last token
        // of each chunk is flagged -> one row here, so last == row 0), but
        // inkling returns ALL rows: its output stage runs before compaction
        // (the dflash2 capture needs every position). Row 0 there is the
        // FIRST prompt position — sampling from it corrupts the entire
        // continuation (pre-fix bug: server text garbled from token one).
        const int64_t n_logits_rows =
            static_cast<int64_t>(logits.shape().size()) / n_vocab;
        const float* last_row = static_cast<const float*>(logits.data_ptr()) +
                                (n_logits_rows - 1) * n_vocab;
        aseq.sampler->init(last_row, n_vocab);
        active_.push_back(std::move(aseq));
    }

    // MTP speculative rounds (ADR 0012): when the model carries the nextn
    // block AND exactly one request is pending, that request's step becomes a
    // draft→verify round. Single-stream only — the QSA kpool cell↔position
    // mapping is single-stream (ADR 0009 ceiling); steps with >1 pending
    // request keep the batched path below (the pre-MTP behavior).
    size_t n_pending_requests = 0;
    for (const auto& a : active_) {
        if (!a.finished && a.n_generated < a.req.n_predict) ++n_pending_requests;
    }
    if (ctx_->dflash2_available() && n_pending_requests == 1) {
        // DFlash2 rounds (ADR 0013): the two-model block-diffusion draft →
        // verify loop. Single-stream only — same gate shape as MTP below;
        // steps with >1 pending request keep the batched path (their forwards
        // skip capture, so the draft KV simply misses those positions —
        // acceptance keeps the output exact, the drafts just go stale).
        DFlash2SpecDecoder spec(*ctx_, *ctx_->dflash2_draft());
        for (auto& a : active_) {
            if (a.finished) continue;
            if (a.n_generated >= a.req.n_predict) {
                a.finished = true;
                continue;
            }
            const int32_t budget = a.req.n_predict - a.n_generated;
            const auto r = spec.run_round(*a.sampler, a.slot, a.pos, budget, eos,
                                          a.dflash2_carry, a.dflash2_rng);
            for (uint32_t t : r.tokens) {
                a.generated.push_back(t);
                ++a.n_generated;
            }
            a.pos = r.next_pos;
            a.dflash2_carry = r.carry;
            if (r.eos) a.finished = true;
        }
    } else if (ctx_->executor().mtp_available() && n_pending_requests == 1) {
        MtpSpecDecoder spec(*ctx_);
        for (auto& a : active_) {
            if (a.finished) continue;
            if (a.n_generated >= a.req.n_predict) {
                a.finished = true;
                continue;
            }
            const int32_t budget = a.req.n_predict - a.n_generated;
            const auto r = spec.run_round(*a.sampler, a.slot, a.pos, budget, eos,
                                          a.mtp_carry);
            for (uint32_t t : r.tokens) {
                a.generated.push_back(t);
                ++a.n_generated;
            }
            a.pos = r.next_pos;
            a.mtp_carry = r.carry;
            if (r.eos) a.finished = true;
        }
    } else {
        // Sample one token per active request, then run ALL pending tokens
        // through ONE batched decode: the executor stores K/V per (slot, pos)
        // and groups attention per slot, so the rows stay independent.
        struct pending {
            size_t idx;
            uint32_t token;
        };
        std::vector<pending> decode_batch;
        for (size_t i = 0; i < active_.size(); ++i) {
            active_seq& a = active_[i];
            if (a.finished) continue;
            if (a.n_generated >= a.req.n_predict) {
                a.finished = true;
                continue;
            }
            uint32_t tok = a.sampler->sample();
            a.generated.push_back(tok);
            a.n_generated++;
            if (tok == 0 || tok == eos) {
                a.finished = true;
                continue;
            }
            decode_batch.push_back({i, tok});
        }
        if (!decode_batch.empty()) {
            llama_batch batch = llama_batch::init(static_cast<int32_t>(decode_batch.size()), 1);
            for (const auto& p : decode_batch) {
                batch.add_token(p.token, active_[p.idx].pos, active_[p.idx].slot, true);
                active_[p.idx].pos++;
            }
            bool decoded = false;
            Tensor logits;
            try {
                logits = ctx_->decode(batch);
                decoded = true;
            } catch (const std::exception& e) {
                // A failed batched decode (e.g., a sequence outgrew the KV pool)
                // leaves the pending slots with partially-written rows. The rows
                // are interleaved in one pass, so salvage is per-batch, not
                // per-request: error-settle the pending requests and clear their
                // slots; requests that sampled nothing this step stay active.
                for (const auto& p : decode_batch) {
                    active_[p.idx].finished = true;
                    active_[p.idx].error = e.what();
                    ctx_->clear_slot(active_[p.idx].slot);
                }
            }
            if (decoded) {
                const float* rows = static_cast<const float*>(logits.data_ptr());
                for (size_t j = 0; j < decode_batch.size(); ++j) {
                    // init then accept — same order as complete(): init resets
                    // the candidate state for the fresh logits, accept feeds the
                    // sampled token into the penalty/grammar state for the NEXT
                    // step.
                    active_[decode_batch[j].idx].sampler->init(
                        rows + static_cast<int64_t>(j) * n_vocab, n_vocab);
                    active_[decode_batch[j].idx].sampler->accept(decode_batch[j].token);
                }
            }
        }
    }

    // Finish completed requests: callback, then free their KV slot.
    auto it = active_.begin();
    while (it != active_.end()) {
        if (!it->finished) {
            ++it;
            continue;
        }
        auto t_end = std::chrono::steady_clock::now();
        if (it->n_generated > 0) {
            double ms = static_cast<double>(
                            std::chrono::duration_cast<std::chrono::microseconds>(
                                t_end - it->prefill_end)
                                .count()) /
                        1000.0;
            total_itl_ms_ += ms / static_cast<double>(it->n_generated);
            n_itl_samples_++;
        }
        if (!it->error.empty()) {
            if (it->req.error_callback) {
                it->req.error_callback(it->error);
            } else if (it->req.callback) {
                it->req.callback(it->generated);  // don't strand a waiter
            }
        } else if (it->req.callback) {
            it->req.callback(it->generated);
        }
        ctx_->clear_slot(it->slot);
        it = active_.erase(it);
    }
}

void llama_scheduler::scheduler_loop() {
    while (running_) {
        step();
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

bool llama_scheduler::slot_in_use(int32_t slot) const {
    for (const auto& a : active_) {
        if (a.slot == slot) return true;
    }
    return false;
}

int32_t llama_scheduler::first_free_slot() const {
    int32_t n_slots = ctx_ ? ctx_->kv_cache().n_slots() : 0;
    for (int32_t s = 0; s < n_slots; ++s) {
        if (!slot_in_use(s)) return s;
    }
    return -1;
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
