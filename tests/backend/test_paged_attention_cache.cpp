// Coverage:
//   paged_attention_v2 — the decode paged-attention kernel over the
//   llama_kv_cache_view's contiguous FP32 pools (Q2). One query token per
//   slot at the tail of its context, attending to every cached token with no
//   mask (the cache holds exactly the causal prefix).
//
//   The tests drive the REAL llama_kv_cache_view (store_key/store_value into
//   the pool, per-token block tables), so the layout under test is the
//   production one. Each case compares against a plain CPU reference.
//
// Run: ctest --output-on-failure -R paged_attention_cache
#include "tekom/test/test_common.h"

#ifdef HAVE_METAL
#include "tekom/backend/metal/metal_backend.h"
#endif
#include "tekom/model/llama_context.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

using namespace tekom;
using namespace tekom::test;

// Deterministic value tables (small, well-scaled inputs keep the softmax
// away from overflow so CPU/GPU rounding is the only difference).
static float kv_k(int t, int h, int d) {
    return 0.125f * (static_cast<float>((t * 7 + h * 13 + d * 29) % 17) - 8.0f) / 8.0f;
}
static float kv_v(int t, int h, int d) {
    return 0.125f * (static_cast<float>((t * 11 + h * 3 + d * 5) % 19) - 9.0f) / 9.0f;
}
static float q_val(int h, int d) {
    return 0.25f * (static_cast<float>((h * 17 + d * 31) % 13) - 6.0f) / 6.0f;
}

// CPU reference: one query head attends to tokens 0..ctx-1 of kv_head's
// cached rows; the row value tables are the same functions the cache was
// filled with.
static std::vector<float> reference_attention(
    int n_heads, int n_kv_heads, int head_dim, int ctx, float scale)
{
    std::vector<float> out(static_cast<size_t>(n_heads) * head_dim, 0.0f);
    for (int h = 0; h < n_heads; ++h) {
        int kv = h / (n_heads / n_kv_heads);
        float scores[64];
        int used = ctx;
        for (int t = 0; t < used; ++t) {
            float s = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                s += q_val(h, d) * kv_k(t, kv, d);
            }
            scores[t] = s * scale;
        }
        float m = -3.4028235e+38f;
        for (int t = 0; t < used; ++t) m = std::max(m, scores[t]);
        float sum = 0.0f;
        for (int t = 0; t < used; ++t) sum += std::exp(scores[t] - m);
        for (int d = 0; d < head_dim; ++d) {
            float acc = 0.0f;
            for (int t = 0; t < used; ++t) {
                acc += std::exp(scores[t] - m) * kv_v(t, kv, d) / sum;
            }
            out[static_cast<size_t>(h) * head_dim + d] = acc;
        }
    }
    return out;
}

static void fill_cache_tokens(llama_kv_cache_view& view, int32_t slot, int32_t layer,
                              int32_t n_head_kv, int32_t head_dim, int32_t n_tokens) {
    const int32_t bs = view.block_size();
    // One allocated block per chunk; tokens follow the chunk they fall in
    // (the executor's own table/offset rule: offset = pos % block_size).
    for (int32_t t = 0; t < n_tokens; ++t) {
        if (t % bs == 0) {
            int32_t b = view.alloc_block();
            REQUIRE(b >= 0);
            view.set_block_table_entry(slot, t, b);
            view.set_block_offset(slot, t, 0);
        } else {
            view.set_block_table_entry(slot, t,
                                       view.block_table_entry(slot, t - 1));
            view.set_block_offset(slot, t, t % bs);
        }
        std::vector<float> krow(static_cast<size_t>(n_head_kv) * head_dim);
        std::vector<float> vrow(static_cast<size_t>(n_head_kv) * head_dim);
        for (int32_t h = 0; h < n_head_kv; ++h) {
            for (int32_t d = 0; d < head_dim; ++d) {
                krow[static_cast<size_t>(h) * head_dim + d] = kv_k(t, h, d);
                vrow[static_cast<size_t>(h) * head_dim + d] = kv_v(t, h, d);
            }
        }
        view.store_key(slot, t, layer, krow.data());
        view.store_value(slot, t, layer, vrow.data());
    }
}

#ifdef HAVE_METAL

// GQA 8:2, head_dim 64, ctx 50 across 4 blocks, on a NON-FIRST layer (layer
// 1 of 3) — exercises the (offset * n_layers + layer) row math and a
// context longer than one block.
TEST(paged_attention_cache_gqa_multi_block) {
    if (!MetalBackend::is_available()) {
        std::cout << "  SKIP: Metal not available on this machine" << std::endl;
        return;
    }
    constexpr int n_layers = 3, n_kv = 2, hd = 64, ctx = 50, layer = 1;
    llama_kv_cache_view view(n_layers, n_kv, hd, 64, 16, 1);
    fill_cache_tokens(view, 0, layer, n_kv, hd, ctx);

    // Lazy pool (F4): the first fill allocates ASCENDING (0,1,2,3) — the old
    // non-sequential scatter was an artifact of the ctor pre-pushing one
    // slot's worth of blocks (LIFO pop). What the multi-block coverage needs
    // is that consecutive chunks land in DISTINCT physical blocks, so the
    // (offset * n_layers + layer) row math is exercised across blocks; pin
    // that instead (a collapse onto one block would silently stop exercising
    // multi-block addressing).
    std::vector<int32_t> used;
    for (int32_t t = 0; t < ctx; t += 16) used.push_back(view.block_table_entry(0, t));
    REQUIRE(used.size() == 4);  // ctx 50 / block_size 16
    bool distinct = true;
    for (size_t i = 0; i + 1 < used.size(); ++i) {
        if (used[i + 1] == used[i]) distinct = false;
    }
    REQUIRE(distinct);

    MetalBackend metal;
    std::vector<float> q(static_cast<size_t>(8) * hd);
    for (int h = 0; h < 8; ++h)
        for (int d = 0; d < hd; ++d) q[static_cast<size_t>(h) * hd + d] = q_val(h, d);
    std::vector<float> out(static_cast<size_t>(8) * hd, -123.0f);
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    int32_t ctx_len = ctx;
    metal.dispatch_paged_attention_cache(
        q.data(), view.key_pool(), view.value_pool(), out.data(),
        view.block_table(0), view.block_offset_table(0), &ctx_len,
        1, 8, n_kv, hd, view.block_size(), view.table_tokens(),
        n_layers, layer, view.pool_blocks(), scale);

    std::vector<float> ref = reference_attention(8, n_kv, hd, ctx, scale);
    float max_err = 0.0f;
    for (size_t i = 0; i < out.size(); ++i) {
        max_err = std::max(max_err, std::fabs(out[i] - ref[i]));
    }
    std::cout << "  GQA 8:2 multi-block (ctx=50, layer 1/3, shuffled blocks): max_err="
              << max_err << std::endl;
    REQUIRE(max_err < 1e-3f);
}

// MHA (n_kv == n_heads), partial first block (ctx 5 < block_size 16).
TEST(paged_attention_cache_mha_partial_block) {
    if (!MetalBackend::is_available()) {
        std::cout << "  SKIP: Metal not available on this machine" << std::endl;
        return;
    }
    constexpr int n_layers = 1, n_kv = 8, hd = 64, ctx = 5, layer = 0;
    llama_kv_cache_view view(n_layers, n_kv, hd, 32, 16, 1);
    fill_cache_tokens(view, 0, layer, n_kv, hd, ctx);

    MetalBackend metal;
    std::vector<float> q(static_cast<size_t>(8) * hd);
    for (int h = 0; h < 8; ++h)
        for (int d = 0; d < hd; ++d) q[static_cast<size_t>(h) * hd + d] = q_val(h, d);
    std::vector<float> out(static_cast<size_t>(8) * hd, -123.0f);
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    int32_t ctx_len = ctx;
    metal.dispatch_paged_attention_cache(
        q.data(), view.key_pool(), view.value_pool(), out.data(),
        view.block_table(0), view.block_offset_table(0), &ctx_len,
        1, 8, n_kv, hd, view.block_size(), view.table_tokens(),
        n_layers, layer, view.pool_blocks(), scale);

    std::vector<float> ref = reference_attention(8, n_kv, hd, ctx, scale);
    float max_err = 0.0f;
    for (size_t i = 0; i < out.size(); ++i) {
        max_err = std::max(max_err, std::fabs(out[i] - ref[i]));
    }
    std::cout << "  MHA partial block (ctx=5): max_err=" << max_err << std::endl;
    REQUIRE(max_err < 1e-3f);
}

// Empty context: the kernel must write exactly zero (no l_i division blowup).
TEST(paged_attention_cache_empty_ctx) {
    if (!MetalBackend::is_available()) {
        std::cout << "  SKIP: Metal not available on this machine" << std::endl;
        return;
    }
    constexpr int hd = 64;
    llama_kv_cache_view view(2, 4, hd, 64, 16, 1);
    MetalBackend metal;
    std::vector<float> q(static_cast<size_t>(8) * hd, 0.5f);
    std::vector<float> out(static_cast<size_t>(8) * hd, -1.0f);
    int32_t ctx_len = 0;
    metal.dispatch_paged_attention_cache(
        q.data(), view.key_pool(), view.value_pool(), out.data(),
        view.block_table(0), view.block_offset_table(0), &ctx_len,
        1, 8, 4, hd, view.block_size(), view.table_tokens(),
        2, 0, view.pool_blocks(), 0.125f);
    for (float v : out) {
        REQUIRE(v == 0.0f);
    }
    std::cout << "  empty ctx: output is exactly zero" << std::endl;
}

// A gap in the middle of the context (table entry -1): the kernel stops at
// the first empty slot — document that semantics.
TEST(paged_attention_cache_gap_stops_at_first_empty) {
    if (!MetalBackend::is_available()) {
        std::cout << "  SKIP: Metal not available on this machine" << std::endl;
        return;
    }
    constexpr int n_layers = 1, n_kv = 2, hd = 64, ctx = 10, layer = 0;
    llama_kv_cache_view view(n_layers, n_kv, hd, 64, 16, 1);
    fill_cache_tokens(view, 0, layer, n_kv, hd, ctx);
    view.set_block_table_entry(0, 7, -1);  // punch a hole at token 7

    MetalBackend metal;
    std::vector<float> q(static_cast<size_t>(8) * hd);
    for (int h = 0; h < 8; ++h)
        for (int d = 0; d < hd; ++d) q[static_cast<size_t>(h) * hd + d] = q_val(h, d);
    std::vector<float> out(static_cast<size_t>(8) * hd, -123.0f);
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    int32_t ctx_len = ctx;
    metal.dispatch_paged_attention_cache(
        q.data(), view.key_pool(), view.value_pool(), out.data(),
        view.block_table(0), view.block_offset_table(0), &ctx_len,
        1, 8, n_kv, hd, view.block_size(), view.table_tokens(),
        n_layers, layer, view.pool_blocks(), scale);

    // Effective context is tokens 0..6 (the kernel breaks at the gap).
    std::vector<float> ref = reference_attention(8, n_kv, hd, 7, scale);
    float max_err = 0.0f;
    for (size_t i = 0; i < out.size(); ++i) {
        max_err = std::max(max_err, std::fabs(out[i] - ref[i]));
    }
    std::cout << "  gap at token 7 (ctx=10, effective 7): max_err=" << max_err << std::endl;
    REQUIRE(max_err < 1e-3f);
}

// Realistic magnitudes: the production failure mode. Q/K elements ~N(0,1)
// (post-RoPE, no QK-norm), head_dim 128, MHA 12:12, decode-like ctx 11 —
// scores reach the tens, so the online softmax must not lose precision where
// the small-value cases above cannot.
TEST(paged_attention_cache_realistic_magnitudes) {
    if (!MetalBackend::is_available()) {
        std::cout << "  SKIP: Metal not available on this machine" << std::endl;
        return;
    }
    constexpr int n_layers = 24, n_kv = 12, hd = 128, ctx = 11, layer = 3;
    llama_kv_cache_view view(n_layers, n_kv, hd, 64, 16, 1);
    // Fill the cache with ~N(0,1) values (Box–Muller off a fixed LCG).
    uint64_t st = 0x12345678ull;
    auto nrand = [&st]() -> float {
        st = st * 6364136223846793005ull + 1442695040888963407ull;
        double u1 = (double)((st >> 11) % 100000) / 100000.0 + 1e-9;
        double u2 = (double)((st >> 21) % 100000) / 100000.0;
        return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) *
                                  std::cos(2.0 * 3.14159265358979 * u2));
    };
    const int32_t bs = view.block_size();
    for (int32_t t = 0; t < ctx; ++t) {
        if (t % bs == 0) {
            int32_t b = view.alloc_block();
            REQUIRE(b >= 0);
            view.set_block_table_entry(0, t, b);
            view.set_block_offset(0, t, 0);
        } else {
            view.set_block_table_entry(0, t, view.block_table_entry(0, t - 1));
            view.set_block_offset(0, t, t % bs);
        }
        std::vector<float> krow(static_cast<size_t>(n_kv) * hd), vrow(static_cast<size_t>(n_kv) * hd);
        for (auto& v : krow) v = nrand();
        for (auto& v : vrow) v = nrand();
        view.store_key(0, t, layer, krow.data());
        view.store_value(0, t, layer, vrow.data());
    }

    MetalBackend metal;
    std::vector<float> q(static_cast<size_t>(n_kv) * hd);
    for (auto& v : q) v = nrand();
    std::vector<float> out(q.size(), -123.0f);
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    int32_t ctx_len = ctx;
    metal.dispatch_paged_attention_cache(
        q.data(), view.key_pool(), view.value_pool(), out.data(),
        view.block_table(0), view.block_offset_table(0), &ctx_len,
        1, n_kv, n_kv, hd, view.block_size(), view.table_tokens(),
        n_layers, layer, view.pool_blocks(), scale);

    // Reference reads the cache rows back through the view (same bytes the
    // kernel saw).
    std::vector<float> kref(static_cast<size_t>(ctx) * n_kv * hd);
    std::vector<float> vref(static_cast<size_t>(ctx) * n_kv * hd);
    for (int t = 0; t < ctx; ++t) {
        REQUIRE(view.load_key(0, t, layer, kref.data() + static_cast<size_t>(t) * n_kv * hd));
        REQUIRE(view.load_value(0, t, layer, vref.data() + static_cast<size_t>(t) * n_kv * hd));
    }
    float max_err = 0.0f;
    for (int h = 0; h < n_kv; ++h) {
        float scores[16];
        for (int t = 0; t < ctx; ++t) {
            float s = 0.0f;
            for (int d = 0; d < hd; ++d) {
                s += q[static_cast<size_t>(h) * hd + d] *
                     kref[(static_cast<size_t>(t) * n_kv + h) * hd + d];
            }
            scores[t] = s * scale;
        }
        float m = -3.4028235e+38f;
        for (int t = 0; t < ctx; ++t) m = std::max(m, scores[t]);
        float sum = 0.0f;
        for (int t = 0; t < ctx; ++t) sum += std::exp(scores[t] - m);
        for (int d = 0; d < hd; ++d) {
            float acc = 0.0f;
            for (int t = 0; t < ctx; ++t) {
                acc += std::exp(scores[t] - m) *
                       vref[(static_cast<size_t>(t) * n_kv + h) * hd + d] / sum;
            }
            max_err = std::max(max_err,
                               std::fabs(out[static_cast<size_t>(h) * hd + d] - acc));
        }
    }
    std::cout << "  realistic magnitudes (N(0,1) Q/K/V, hd=128, MHA 12:12, ctx=11): max_err="
              << max_err << std::endl;
    REQUIRE(max_err < 1e-3f);
}

// Two slots with different contexts in one dispatch.
TEST(paged_attention_cache_multi_slot) {
    if (!MetalBackend::is_available()) {
        std::cout << "  SKIP: Metal not available on this machine" << std::endl;
        return;
    }
    constexpr int n_layers = 1, n_kv = 2, hd = 64, layer = 0;
    constexpr int ctx0 = 10, ctx1 = 20;
    llama_kv_cache_view view(n_layers, n_kv, hd, 64, 16, 2);
    fill_cache_tokens(view, 0, layer, n_kv, hd, ctx0);
    fill_cache_tokens(view, 1, layer, n_kv, hd, ctx1);

    MetalBackend metal;
    // The kernel reads [slot][token] tables from ONE contiguous buffer; the
    // view keeps per-slot vectors, so a multi-slot caller stages them (the
    // executor always dispatches one slot at a time and needs no staging).
    const int max_tokens = view.table_tokens();
    std::vector<int32_t> tables(static_cast<size_t>(2) * max_tokens);
    std::vector<int32_t> offsets(static_cast<size_t>(2) * max_tokens);
    std::copy(view.block_table(0), view.block_table(0) + max_tokens, tables.data());
    std::copy(view.block_table(1), view.block_table(1) + max_tokens, tables.data() + max_tokens);
    std::copy(view.block_offset_table(0), view.block_offset_table(0) + max_tokens, offsets.data());
    std::copy(view.block_offset_table(1), view.block_offset_table(1) + max_tokens, offsets.data() + max_tokens);
    std::vector<int32_t> ctxs = {ctx0, ctx1};
    std::vector<float> q(static_cast<size_t>(2) * 8 * hd);
    for (int s = 0; s < 2; ++s)
        for (int h = 0; h < 8; ++h)
            for (int d = 0; d < hd; ++d) {
                q[(static_cast<size_t>(s) * 8 + h) * hd + d] =
                    q_val(h + s * 3, d);  // different Q per slot
            }
    std::vector<float> out(static_cast<size_t>(2) * 8 * hd, -123.0f);
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    metal.dispatch_paged_attention_cache(
        q.data(), view.key_pool(), view.value_pool(), out.data(),
        tables.data(), offsets.data(), ctxs.data(),
        2, 8, n_kv, hd, view.block_size(), view.table_tokens(),
        n_layers, layer, view.pool_blocks(), scale);

    std::vector<float> ref0 = reference_attention(8, n_kv, hd, ctx0, scale);
    float max_err = 0.0f;
    for (size_t i = 0; i < ref0.size(); ++i) {
        max_err = std::max(max_err, std::fabs(out[i] - ref0[i]));
    }
    std::vector<float> ref1 = reference_attention(8, n_kv, hd, ctx1, scale);
    for (size_t i = 0; i < ref1.size(); ++i) {
        max_err = std::max(max_err, std::fabs(out[static_cast<size_t>(8) * hd + i] - ref1[i]));
    }
    std::cout << "  multi-slot (ctx 10 + 20, staged tables): max_err=" << max_err << std::endl;
    REQUIRE(max_err < 1e-3f);
}

#else

TEST(paged_attention_cache_metal_unavailable) {
    std::cout << "  SKIP: no Metal build" << std::endl;
}

#endif

// F4 (2026-12-06): the pool is lazy — construction allocates nothing; the
// first alloc_block grows it on demand. (The ctor used to zero-fill one
// slot's worth of blocks — tens of GB at 1M-ctx geometry — even for short
// runs.)
TEST(kv_view_lazy_pool_growth) {
    llama_kv_cache_view view(1, 1, 128, 1 << 20, 16, 1);  // 65536 blocks' worth
    REQUIRE(view.free_blocks() == 0);
    int32_t b = view.alloc_block();
    REQUIRE(b == 0);
    REQUIRE(view.free_blocks() == 0);
    view.free_block(b);
    REQUIRE(view.free_blocks() == 1);
}

// F6 (2026-12-06): the setters fail loud on an out-of-range slot/token
// (silent no-ops before); in-range writes — including the -1 hole marker —
// must NOT throw.
TEST(kv_view_setters_throw_on_oob) {
    llama_kv_cache_view view(1, 1, 128, 64, 16, 1);
    bool threw = false;
    try { view.set_block_table_entry(5, 0, 0); } catch (const std::exception&) { threw = true; }
    REQUIRE(threw);
    threw = false;
    try { view.set_block_table_entry(0, 64, 0); } catch (const std::exception&) { threw = true; }
    REQUIRE(threw);
    threw = false;
    try { view.set_block_offset(0, -1, 0); } catch (const std::exception&) { threw = true; }
    REQUIRE(threw);
    threw = false;
    try { view.set_block_offset(-1, 0, 0); } catch (const std::exception&) { threw = true; }
    REQUIRE(threw);
    int32_t b = view.alloc_block();
    REQUIRE(b >= 0);
    view.set_block_table_entry(0, 3, b);
    view.set_block_table_entry(0, 4, -1);  // the hole marker stays legal
    view.set_block_offset(0, 3, 0);
    REQUIRE(view.block_table_entry(0, 3) == b);
    REQUIRE(view.block_table_entry(0, 4) == -1);
}

TEST_MAIN()
