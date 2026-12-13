// Coverage:
//   BERT/encoder track (M7): non-causal attention, embedding post-stage
//   (segment + embedding LayerNorm), no final norm, pooler/CLS head —
//   synthetic 1-layer BERT through the real builder + executor, plus a
//   real-model fixture (bge-small-en-v1.5, CPU + Metal parity).
// Run: ctest --output-on-failure
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "tekom/core/tensor.h"
#include "tekom/model/llama_context.h"
#include "tekom/model/llama_model.h"
#include "tekom/model/model_graph_builder.h"
#include "tekom/runtime/transformer_executor.h"
#include "tekom/backend/cpu/cpu_backend.h"
#include "tekom/backend/cpu/cpu_allocator.h"
#include "tekom/test/test_common.h"
#ifdef HAVE_METAL
#include "tekom/backend/metal/metal_backend.h"
#endif
#ifdef __APPLE__
#include <sys/sysctl.h>
#include <unistd.h>
#endif

using namespace tekom;

namespace {

// ── Synthetic BERT model (GGUF/BGE tensor names, end-to-end through the
//    builder's name_map) ───────────────────────────────────────────────
// n_embd 8, n_vocab 16, 1 layer, n_head 2, n_head_kv 2, n_ff 16, ctx 64.
// Weights are random (fixed seed) so every stage actually changes the
// numbers — zero weights would make attention/FFN vanish.

std::shared_ptr<llama_model> make_bert_model(bool with_pooler) {
    auto model = std::make_shared<llama_model>(llama_model_config{});
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    auto rnd = [&](size_t n) {
        std::vector<float> v(n);
        for (auto& x : v) x = dist(rng);
        return v;
    };
    const int32_t E = 8, V = 16, F = 16, MAXPOS = 64;

    // Embedding stage (GGUF/BGE names).
    model->set_weight_data("token_embd", {E, V}, rnd(static_cast<size_t>(E) * V));
    model->set_weight_data("position_embd", {E, MAXPOS}, rnd(static_cast<size_t>(E) * MAXPOS));
    model->set_weight_data("token_types", {E, 2}, rnd(static_cast<size_t>(E) * 2));
    model->set_weight_data("token_embd_norm", {E}, rnd(static_cast<size_t>(E)));
    model->set_weight_data("token_embd_norm.bias", {E}, rnd(static_cast<size_t>(E)));

    // One BERT layer: split QKV with biases, the two per-layer norms under
    // their BGE names (attn_output_norm / layer_output_norm), GELU FFN with
    // biases.
    const std::string p = "blk.0.";
    model->set_weight_data(p + "attn_norm", {E}, rnd(static_cast<size_t>(E)));
    model->set_weight_data(p + "attn_norm_b", {E}, rnd(static_cast<size_t>(E)));
    model->set_weight_data(p + "attn_q", {E, E}, rnd(static_cast<size_t>(E) * E));
    model->set_weight_data(p + "attn_q.bias", {E}, rnd(static_cast<size_t>(E)));
    model->set_weight_data(p + "attn_k", {E, E}, rnd(static_cast<size_t>(E) * E));
    model->set_weight_data(p + "attn_k.bias", {E}, rnd(static_cast<size_t>(E)));
    model->set_weight_data(p + "attn_v", {E, E}, rnd(static_cast<size_t>(E) * E));
    model->set_weight_data(p + "attn_v.bias", {E}, rnd(static_cast<size_t>(E)));
    model->set_weight_data(p + "attn_output", {E, E}, rnd(static_cast<size_t>(E) * E));
    model->set_weight_data(p + "attn_output.bias", {E}, rnd(static_cast<size_t>(E)));
    model->set_weight_data(p + "ffn_norm", {E}, rnd(static_cast<size_t>(E)));
    model->set_weight_data(p + "ffn_norm_b", {E}, rnd(static_cast<size_t>(E)));
    model->set_weight_data(p + "ffn_up", {F, E}, rnd(static_cast<size_t>(F) * E));
    model->set_weight_data(p + "ffn_up.bias", {F}, rnd(static_cast<size_t>(F)));
    model->set_weight_data(p + "ffn_down", {E, F}, rnd(static_cast<size_t>(E) * F));
    model->set_weight_data(p + "ffn_down.bias", {E}, rnd(static_cast<size_t>(E)));

    if (with_pooler) {
        model->set_weight_data("pooler", {E, E}, rnd(static_cast<size_t>(E) * E));
        model->set_weight_data("pooler.bias", {E}, rnd(static_cast<size_t>(E)));
    }

    llama_model_meta meta;
    meta.arch_id = llama_arch::BERT;
    meta.n_vocab = V;
    meta.n_embd = E;
    meta.n_layer = 1;
    meta.n_head = 2;
    meta.n_head_kv = 2;
    meta.n_ff = F;
    model->set_meta(meta);
    return model;
}

std::vector<float> run_synthetic_bert(const std::shared_ptr<llama_model>& model,
                                      bool causal_override) {
    ModelGraph graph = build_model_graph(*model);
    if (graph.layers.empty()) throw std::runtime_error("empty graph");
    if (causal_override) {
        for (auto& l : graph.layers) l.attn.causal = true;
    }
    auto kv = std::make_unique<llama_kv_cache_view>(
        static_cast<int32_t>(graph.layers.size()) * graph.loop_factor,
        graph.layers[0].attn.n_head_kv, graph.layers[0].attn.head_dim, 64, 16, 1);
    CpuBackend backend;
    auto allocator = std::make_shared<CpuMemoryAllocator>();
    TransformerExecutor executor(graph, 64, kv->block_size(), &backend, allocator);
    executor.load_weights(*model);
    executor.attach_kv_cache(kv.get());

    // Logits on token 0 (CLS): the row causal vs non-causal attention
    // actually disagree on — at the last token both masks cover all keys.
    llama_batch b = llama_batch::init(3, 1);
    b.add_token(1, 0, 0, true);
    b.add_token(2, 1, 0, false);
    b.add_token(3, 2, 0, false);
    Tensor out = executor.prefill(b);
    const int64_t d0 = out.shape().dims[0];
    const int64_t d1 = out.shape().dims[1];
    const float* p = static_cast<const float*>(out.data_ptr());
    return {p, p + d0 * d1};
}

// ── Real-model fixture (bge-small-en-v1.5) ─────────────────────────────
// No built-in default (local model caches don't travel between machines):
// set TEKOM_BERT_MODEL to enable this test.
const char* kDefaultBertModelPath = "";
const char* kBertPrompt = "The quick brown fox jumps over the lazy dog.";
const int32_t kBertCtxSize = 512;

// AGENTS.md step 9 memory gate, sized to this model: bge-small is 64M
// (~200MB peak with the Metal copy) — the shared C1 10%-of-RAM gate
// (tekom::enough_memory_to_load_model in test_common.h) is calibrated for
// GB-scale loads and trips at idle on a 48GiB machine.
// The scripts/memory_watcher.sh backstop still runs around any ctest run.
// Deliberately NOT named like the shared gate: a same-named definition in
// this TU would be ambiguous against the tekom:: one at the call site.
bool enough_memory_to_load_bert() {
#ifdef __APPLE__
    long long physical = 0;
    size_t len = sizeof(physical);
    if (sysctlbyname("hw.memsize", &physical, &len, nullptr, 0) != 0) {
        return true;
    }
    double free_p = 0, inactive_p = 0, purge_p = 0;
    FILE* fp = popen("vm_stat", "r");
    if (!fp) return true;
    char line[256];
    while (fgets(line, sizeof(line), fp)) {
        double v;
        if (sscanf(line, "Pages free: %lf", &v) == 1) {
            free_p = v;
        } else if (sscanf(line, "Pages inactive: %lf", &v) == 1) {
            inactive_p = v;
        } else if (sscanf(line, "Purgeable pages: %lf", &v) == 1) {
            purge_p = v;
        }
    }
    pclose(fp);
    double available = (free_p + inactive_p + purge_p) * static_cast<double>(getpagesize());
    return available > 1.0 * 1024.0 * 1024.0 * 1024.0;  // 1 GiB
#else
    return true;
#endif
}

std::shared_ptr<llama_model> load_bert_model(const std::string& path) {
    llama_model_config cfg;
    cfg.model_path = path;
    auto model = std::make_shared<llama_model>(cfg);
    try {
        model->load();
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string("model load failed: ") + e.what());
    }
    if (!model->load_tokenizer(path)) {
        throw std::runtime_error("tokenizer load failed");
    }
    if (model->n_vocab() <= 0 || model->n_layer() <= 0) {
        throw std::runtime_error("model metadata empty (vocab/layer)");
    }
    return model;
}

// Prefills the prompt and returns the CLS embedding row ([1, n_embd] — the
// BERT head of project_lm_head).
std::vector<float> run_bert_backend(IBackend* backend, IMemoryAllocator* backend_alloc,
                                    const std::shared_ptr<llama_model>& model) {
    ModelGraph graph = build_model_graph(*model);
    if (graph.layers.empty() || graph.head.use_lm_head) {
        throw std::runtime_error("not an encoder-only graph");
    }
    auto kv = std::make_unique<llama_kv_cache_view>(
        static_cast<int32_t>(graph.layers.size()) * graph.loop_factor,
        graph.layers[0].attn.n_head_kv, graph.layers[0].attn.head_dim,
        kBertCtxSize, 16, 1);
    kv->set_cache_type(model->kv_cache_type());
    std::shared_ptr<IMemoryAllocator> allocator;
    if (backend_alloc) {
        allocator = std::shared_ptr<IMemoryAllocator>(backend_alloc, [](IMemoryAllocator*) {});
    } else {
        allocator = std::make_shared<CpuMemoryAllocator>();
    }
    TransformerExecutor executor(graph, kBertCtxSize, kv->block_size(), backend, allocator);
    executor.load_weights(*model);
    executor.attach_kv_cache(kv.get());

    const ITokenizer* tok = model->tokenizer();
    if (!tok) throw std::runtime_error("no tokenizer");
    std::vector<uint32_t> prompt = tok->encode(kBertPrompt);
    if (prompt.empty()) throw std::runtime_error("prompt encoded to zero tokens");

    // CLS pooling (position 0) — BGE's default sentence representation.
    llama_batch b = llama_batch::init(static_cast<int32_t>(prompt.size()), 1);
    for (size_t i = 0; i < prompt.size(); ++i) {
        b.add_token(prompt[i], static_cast<int32_t>(i), 0, i == 0);
    }
    Tensor out = executor.prefill(b);
    const int64_t d0 = out.shape().dims[0];
    const int64_t d1 = out.shape().dims[1];
    if (d0 != 1 || d1 <= 0) {
        throw std::runtime_error("unexpected CLS embedding shape: " +
                                 std::to_string(d0) + " x " + std::to_string(d1));
    }
    const float* p = static_cast<const float*>(out.data_ptr());
    return {p, p + d1};
}

}  // namespace

// ── Synthetic: the encoder head is [1, n_embd], deterministic ──────────
TEST(bert_encoder_output_shape_and_determinism) {
    auto model = make_bert_model(false);
    std::vector<float> a = run_synthetic_bert(model, false);
    std::vector<float> b = run_synthetic_bert(make_bert_model(false), false);
    CHECK(a.size() == 8);  // [1, n_embd], NOT [n_tokens, n_vocab]
    bool finite = true, nonzero = false;
    for (float v : a) {
        finite = finite && std::isfinite(v);
        nonzero = nonzero || std::abs(v) > 1e-6f;
    }
    CHECK(finite);
    CHECK(nonzero);
    CHECK(a == b);  // same weights, same input -> same embedding
}

// The flash kernel's causal mask is position-based (M7): in the PREFILL
// layout (seq_q == seq_k, positions [0,1,2]) row 0 must attend to key 0
// only under causal, and to all keys under non-causal. This is the layout
// BERT prefill uses — pinning it catches any regression in the
// positions[seq_k - seq_q + i] query-position mapping.
TEST(flash_attention_prefill_causal_mask) {
    CpuBackend cpu;
    // q_i = e_i, k_j = e_j -> score(i,j) = (i==j); v_j = j*e0.
    float q[12] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
    float k[12] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
    float v[12] = {0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0};
    float out_c[12] = {0}, out_f[12] = {0};
    int32_t pos[3] = {0, 1, 2};
    cpu.dispatch_flash_attention(q, k, v, out_c, 1, 1, 1, 3, 3, 4, 1.0f, true, pos);
    cpu.dispatch_flash_attention(q, k, v, out_f, 1, 1, 1, 3, 3, 4, 1.0f, false, pos);
    // Causal: row0 sees only key0 -> v0=0; noncausal: row0 sees keys 0,1,2
    // with scores [1,0,0] -> softmax weights [0.576, 0.212, 0.212] -> 0.636.
    CHECK(out_c[0] == 0.0f);
    CHECK(std::abs(out_f[0] - 0.635825f) < 1e-4);
    // Row 2 is the last position: both modes see all keys.
    CHECK(std::abs(out_c[8] - out_f[8]) < 1e-6);
}

// ── Synthetic: the causal flag actually reaches the mask ───────────────
TEST(bert_noncausal_differs_from_causal) {
    auto model = make_bert_model(false);
    std::vector<float> full = run_synthetic_bert(model, false);   // causal=false (BERT)
    std::vector<float> caus = run_synthetic_bert(model, true);    // causal=true
    bool differ = false;
    for (size_t i = 0; i < full.size(); ++i) {
        differ |= std::abs(full[i] - caus[i]) > 1e-5f;
    }
    // CLS (token 0) attends to tokens 1..2 only in bidirectional mode; with
    // random weights the two modes must disagree.
    CHECK(differ);
}

// ── Synthetic: pooler math — tanh(W @ h0 + b) over the CLS row ─────────
TEST(bert_pooler_math) {
    const int32_t E = 8;
    auto model_pool = make_bert_model(true);
    auto model_plain = make_bert_model(false);

    const std::vector<float> h0 = run_synthetic_bert(model_plain, false);
    const std::vector<float> out = run_synthetic_bert(model_pool, false);
    CHECK(out.size() == static_cast<size_t>(E));

    const auto* pw = model_pool->get_weight("pooler");
    const auto* pb = model_pool->get_weight("pooler.bias");
    REQUIRE(pw != nullptr && pb != nullptr);
    const float* W = pw->data();
    const float* B = pb->data();
    double max_err = 0.0;
    for (int32_t d = 0; d < E; ++d) {
        double acc = B[d];
        for (int32_t e = 0; e < E; ++e) {
            acc += static_cast<double>(W[d * E + e]) * static_cast<double>(h0[e]);
        }
        const double expected = std::tanh(acc);
        max_err = std::max(max_err, std::abs(expected - static_cast<double>(out[d])));
    }
    std::cout << "  pooler max err: " << max_err << std::endl;
    CHECK(max_err < 1e-4);
}

// ── Real model: bge-small-en-v1.5 (skips without the file) ─────────────
TEST(bert_bge_small_real_model) {
    const char* env = std::getenv("TEKOM_BERT_MODEL");
    const std::string path = env ? env : kDefaultBertModelPath;
    FILE* probe = std::fopen(path.c_str(), "rb");
    if (!probe) {
        std::cout << "  SKIP: model file not found (" << path
                  << "); set TEKOM_BERT_MODEL to run this test" << std::endl;
        return;
    }
    std::fclose(probe);

    REQUIRE(enough_memory_to_load_bert());

    std::vector<float> cpu;
    {
        CpuBackend backend;
        try {
            auto model = load_bert_model(path);
            cpu = run_bert_backend(&backend, backend.allocator(), model);
        } catch (const std::exception& e) {
            std::cout << "  CPU run failed: " << e.what() << std::endl;
            CHECK(false);
            return;
        }
    }

    // 1. Finite, non-degenerate embedding (a dead forward pass gives an
    //    all-zero or constant vector).
    bool finite = true;
    double mean = 0;
    for (float v : cpu) {
        finite = finite && std::isfinite(v);
        mean += static_cast<double>(v);
    }
    mean /= static_cast<double>(cpu.size());
    double var = 0;
    for (float v : cpu) {
        const double dv = static_cast<double>(v) - mean;
        var += dv * dv;
    }
    const double stddev = std::sqrt(var / static_cast<double>(cpu.size()));
    std::cout << "  CPU CLS embedding: " << cpu.size() << " dims, stddev "
              << stddev << std::endl;
    CHECK(finite);
    CHECK(stddev > 0.05);

    // 2. Print + pin the first 16 dims (CPU is bit-reproducible; the pin
    //    catches any change in the encoder path: mask, norms, biases, head).
    std::cout << "  first 16 dims: ";
    for (int i = 0; i < 16; ++i) {
        std::printf("%.9g%s", static_cast<double>(cpu[i]), i == 15 ? "\n" : " ");
    }
    // CPU pin: first 16 dims of the CLS embedding, bge-small-en-v1.5-f16,
    // prompt "The quick brown fox jumps over the lazy dog." — derived from
    // the first (verified) run. CPU is bit-reproducible.
    const double kPinned[16] = {
        0.558673441,  0.980167389,  1.22464287,  1.8925612,   -0.753170252,
        0.560667396,  0.968287408,  -0.907726169, 0.826691747, -0.521985412,
        4.40907049,   1.36709809,   -1.30989027, -1.80878615, -1.33374298,
        0.899714708};
    for (int i = 0; i < 16; ++i) {
        CHECK(std::abs(static_cast<double>(cpu[i]) - kPinned[i]) < 1e-5);
    }

    // 3. CPU<->Metal parity.
#ifdef HAVE_METAL
    if (MetalBackend::is_available()) {
        try {
            MetalBackend metal;
            auto model = load_bert_model(path);
            std::vector<float> mt = run_bert_backend(&metal, metal.allocator(), model);
            double max_abs = 0;
            for (size_t i = 0; i < cpu.size() && i < mt.size(); ++i) {
                max_abs = std::max(max_abs,
                                   std::abs(static_cast<double>(mt[i]) -
                                            static_cast<double>(cpu[i])));
            }
            std::cout << "  CPU<->Metal max abs diff: " << max_abs << std::endl;
            // Measured 3.1e-05 on first run (f16-resident weights); 1e-3
            // gate = ~30x headroom.
            CHECK(max_abs < 1e-3);
        } catch (const std::exception& e) {
            std::cout << "  Metal run failed: " << e.what() << std::endl;
            CHECK(false);
        }
    } else {
        std::cout << "  Metal not available; skipping parity check" << std::endl;
    }
#else
    std::cout << "  Metal not compiled in; skipping parity check" << std::endl;
#endif
}

TEST_MAIN();
