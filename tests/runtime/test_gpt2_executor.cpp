// Coverage:
//   GPT-2 end-to-end through the builder + executor: fused attn_qkv,
//   LayerNorm (gamma+beta), plain GELU FFN with biases, learned position
//   table, no RoPE. Checks: finite + non-degenerate logits, position
//   sensitivity (the learned table is GPT-2's only position signal),
//   decode/prefill KV-cache consistency, CPU<->Metal parity.
//   (LayerNorm/GELU numerics and the fused==split identity test live in
//   tests/core/test_transformer_executor.cpp.)
//
// Run: ctest --output-on-failure
#include <algorithm>
#include <iostream>
#include <vector>
#include <cmath>
#include <random>
#include <memory>

#include "tekom/core/tensor.h"
#include "tekom/model/llama_model.h"
#include "tekom/model/llama_context.h"
#include "tekom/model/model_graph_builder.h"
#include "tekom/runtime/transformer_executor.h"
#include "tekom/backend/cpu/cpu_backend.h"
#include "tekom/backend/cpu/cpu_allocator.h"
#include "tekom/test/test_common.h"
#ifdef HAVE_METAL
#include "tekom/backend/metal/metal_backend.h"
#endif

using namespace tekom;

namespace {

// GPT-2-shaped model (arch gpt2, MHA): fused attn_qkv [e, 3e], GELU FFN with
// biases, LayerNorm gamma+beta pairs, learned position table, LM head.
// Deterministic (seed 1234) so CPU/Metal runs use identical weights.
std::shared_ptr<llama_model> make_gpt2_model(int32_t n_layer, int32_t n_embd,
                                             int32_t n_head, int32_t n_ff,
                                             int32_t n_vocab, int32_t max_pos) {
    auto model = std::make_shared<llama_model>(llama_model_config{});
    llama_model_meta meta;
    meta.architecture = "gpt2";
    meta.arch_id = llama_arch::GPT2;
    meta.n_vocab = n_vocab;
    meta.n_embd = n_embd;
    meta.n_layer = n_layer;
    meta.n_head = n_head;
    meta.n_head_kv = n_head;  // GPT-2 is MHA (kv_dim == q_dim == n_embd)
    meta.n_ff = n_ff;
    meta.norm_eps = 1e-5f;
    model->set_meta(meta);

    std::mt19937_64 rng(1234);
    auto fill = [&](const std::string& name, std::vector<int64_t> shape,
                    float center, float std_dev) {
        std::normal_distribution<float> dist(center, std_dev);
        int64_t n = 1;
        for (auto d : shape) n *= d;
        std::vector<float> data(static_cast<size_t>(n));
        for (auto& v : data) v = dist(rng);
        model->set_weight_data(name, shape, std::move(data));
    };

    fill("tok_embeddings.weight", {n_embd, n_vocab}, 0.0f, 0.02f);
    fill("position_embeddings.weight", {n_embd, max_pos}, 0.0f, 0.02f);
    fill("output_norm", {n_embd}, 1.0f, 0.02f);
    fill("output_norm_b", {n_embd}, 0.0f, 0.02f);
    fill("output.weight", {n_embd, n_vocab}, 0.0f, 0.02f);

    for (int32_t i = 0; i < n_layer; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        fill(p + "attn_norm", {n_embd}, 1.0f, 0.02f);
        fill(p + "attn_norm_b", {n_embd}, 0.0f, 0.02f);
        // GGUF shapes are innermost-first: [n_embd, 3*n_embd] (MHA: Q|K|V =
        // n_embd each).
        fill(p + "attn_qkv", {n_embd, 3 * n_embd}, 0.0f, 0.02f);
        fill(p + "attn_qkv.bias", {3 * n_embd}, 0.0f, 0.02f);
        fill(p + "attn_output", {n_embd, n_embd}, 0.0f, 0.02f);
        fill(p + "attn_output.bias", {n_embd}, 0.0f, 0.02f);
        fill(p + "ffn_norm", {n_embd}, 1.0f, 0.02f);
        fill(p + "ffn_norm_b", {n_embd}, 0.0f, 0.02f);
        fill(p + "ffn_up", {n_ff, n_embd}, 0.0f, 0.02f);
        fill(p + "ffn_up.bias", {n_ff}, 0.0f, 0.02f);
        fill(p + "ffn_down", {n_embd, n_ff}, 0.0f, 0.02f);
        fill(p + "ffn_down.bias", {n_embd}, 0.0f, 0.02f);
    }
    return model;
}

bool all_finite(const float* p, int64_t n) {
    for (int64_t i = 0; i < n; ++i) {
        if (!std::isfinite(p[i])) return false;
    }
    return true;
}

float array_max_abs(const float* p, int64_t n) {
    float m = 0.0f;
    for (int64_t i = 0; i < n; ++i) m = std::max(m, std::abs(p[i]));
    return m;
}

}  // namespace

// ============================================================================
// GPT-2 prefill: finite, non-degenerate, position-sensitive logits, and
// decode (KV cache) must match the same token from a longer prefill.
// ============================================================================

TEST(gpt2_prefill_decode) {
    const int32_t n_layer = 2, n_embd = 32, n_head = 4, n_ff = 64, n_vocab = 100;
    auto model = make_gpt2_model(n_layer, n_embd, n_head, n_ff, n_vocab, 64);
    ModelGraph graph = build_model_graph(*model);
    CHECK(graph.embed.add_positional_embeddings);
    CHECK(graph.final_norm.kind == NormKind::LayerNorm);
    CHECK(graph.norm_eps == 1e-5f);

    auto allocator = std::make_shared<CpuMemoryAllocator>();
    CpuBackend backend;
    TransformerExecutor executor(graph, 64, 8, &backend, allocator);
    executor.load_weights(*model);
    executor.init_kv_cache(64);

    // Prefill 3 tokens: finite + non-degenerate logits.
    std::vector<float> prefill3;
    {
        llama_batch batch = llama_batch::init(3, 1);
        batch.add_token(7, 0, 0, true);
        batch.add_token(8, 1, 0, true);
        batch.add_token(9, 2, 0, true);
        Tensor logits = executor.prefill(batch);
        const float* p = static_cast<const float*>(logits.data_ptr());
        CHECK(all_finite(p, 3 * n_vocab));
        CHECK(array_max_abs(p, 3 * n_vocab) > 0.01f);
        prefill3.assign(p, p + 3 * n_vocab);
    }

    // Position sensitivity: the same tokens at different positions must give
    // different logits — the learned table is GPT-2's only position signal
    // (no RoPE, no ALiBi), so an unused/broken gather would make them equal.
    {
        executor.reset_kv_cache();
        llama_batch a = llama_batch::init(2, 1);
        a.add_token(7, 0, 0, true);
        a.add_token(8, 1, 0, true);
        Tensor la = executor.prefill(a);
        std::vector<float> pa(static_cast<const float*>(la.data_ptr()),
                              static_cast<const float*>(la.data_ptr()) + 2 * n_vocab);
        executor.reset_kv_cache();
        llama_batch b = llama_batch::init(2, 1);
        b.add_token(7, 5, 0, true);
        b.add_token(8, 6, 0, true);
        Tensor lb = executor.prefill(b);
        const float* pb = static_cast<const float*>(lb.data_ptr());
        bool differ = false;
        for (int64_t i = 0; i < 2 * n_vocab; ++i) {
            if (std::abs(pa[i] - pb[i]) > 1e-5f) differ = true;
        }
        CHECK(differ);
    }

    // KV-cache consistency: prefill [7,8] + decode 9 == prefill [7,8,9] at
    // the last position. reset_kv_cache() detaches the cache entirely
    // (subsequent calls run cacheless, so the continuation would only see
    // its own token) — re-init it for a fresh, cache-backed sequence.
    {
        executor.reset_kv_cache();
        executor.init_kv_cache(64);
        llama_batch batch = llama_batch::init(2, 1);
        batch.add_token(7, 0, 0, true);
        batch.add_token(8, 1, 0, true);
        executor.prefill(batch);
        llama_batch dbatch = llama_batch::init(1, 1);
        dbatch.add_token(9, 2, 0, true);
        Tensor dlogits = executor.decode(dbatch);
        const float* dp = static_cast<const float*>(dlogits.data_ptr());
        CHECK(all_finite(dp, n_vocab));
        float max_diff = 0.0f;
        const float* ref = &prefill3[2 * n_vocab];
        for (int64_t i = 0; i < n_vocab; ++i) {
            max_diff = std::max(max_diff, std::abs(dp[i] - ref[i]));
        }
        std::cout << "  decode/prefill max logit diff: " << max_diff << std::endl;
        CHECK(max_diff < 1e-4f);
    }
}

// ============================================================================
// CPU <-> Metal parity on the same GPT-2 model (skipped when no Metal).
// ============================================================================

TEST(gpt2_cpu_metal_parity) {
#ifdef HAVE_METAL
    if (!MetalBackend::is_available()) {
        std::cout << "  Metal not available; skipping parity check" << std::endl;
        return;
    }
#endif

    const int32_t n_layer = 2, n_embd = 32, n_head = 4, n_ff = 64, n_vocab = 100;
    auto model = make_gpt2_model(n_layer, n_embd, n_head, n_ff, n_vocab, 64);
    ModelGraph graph = build_model_graph(*model);

    std::vector<float> cpu_ref;
    {
        auto allocator = std::make_shared<CpuMemoryAllocator>();
        CpuBackend backend;
        TransformerExecutor executor(graph, 64, 8, &backend, allocator);
        executor.load_weights(*model);
        executor.init_kv_cache(64);
        llama_batch batch = llama_batch::init(3, 1);
        batch.add_token(7, 0, 0, true);
        batch.add_token(8, 1, 0, true);
        batch.add_token(9, 2, 0, true);
        Tensor logits = executor.prefill(batch);
        const float* p = static_cast<const float*>(logits.data_ptr());
        cpu_ref.assign(p, p + 3 * n_vocab);
    }

#ifdef HAVE_METAL
    {
        MetalBackend metal;
        IMemoryAllocator* backend_alloc = metal.allocator();
        CHECK(backend_alloc != nullptr);
        // Non-owning: the backend (below, on this stack) outlives the executor.
        auto allocator = std::shared_ptr<IMemoryAllocator>(backend_alloc, [](IMemoryAllocator*) {});
        TransformerExecutor executor(graph, 64, 8, &metal, allocator);
        executor.load_weights(*model);
        executor.init_kv_cache(64);
        llama_batch batch = llama_batch::init(3, 1);
        batch.add_token(7, 0, 0, true);
        batch.add_token(8, 1, 0, true);
        batch.add_token(9, 2, 0, true);
        Tensor logits = executor.prefill(batch);
        const float* p = static_cast<const float*>(logits.data_ptr());
        CHECK(all_finite(p, 3 * n_vocab));
        float max_diff = 0.0f;
        for (int64_t i = 0; i < 3 * n_vocab; ++i) {
            max_diff = std::max(max_diff, std::abs(p[i] - cpu_ref[i]));
        }
        std::cout << "  CPU<->Metal max logit diff: " << max_diff << std::endl;
        CHECK(max_diff < 1e-5f);
    }
#else
    std::cout << "  Metal not compiled in; skipping parity check" << std::endl;
#endif
}

TEST_MAIN();
