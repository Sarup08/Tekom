// Coverage:
//   Real-GGUF end-to-end smoke for the qwen3_5 text arch (Track 3):
//   MRoPE (NeoX pairing over the first 64 dims) + gated-delta-net recurrent
//   layers (fused [Q|K|V] conv, per-v-head delta recurrence, z-gated output)
//   + fused Q+gate full-attention layers (QK RMS norms, MRoPE, sigmoid gate,
//   dense SwiGLU FFN, post_attention_norm as the FFN stage norm). Loads
//   Qwen3.5-4B (or $TEKOM_QWEN35_MODEL) on CPU and, when Metal is available, on
//   Metal as well; prefills a fixed prompt and decodes 16 greedy tokens on
//   each backend. Checks: builder sanity (32 trunk layers, 24 recurrent /
//   8 full layers, fused Q+gate, NeoX rope n_rot=64, ssm shapes), finite +
//   non-uniform prefill logits, first 16 CPU tokens equal the pinned greedy
//   prefix, CPU<->Metal prefill logit parity and early-token identity. Skips
//   (passes) when the model file is absent so CTest stays green on machines
//   without the fixture.
//
// Run: ctest --output-on-failure
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <memory>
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

// The pinned oracle: Qwen3.5-4B-UD-Q4_K_XL, raw prompt encode (NO chat
// template — the prefix was produced that way), temperature 0 / top_k 1,
// greedy from the last prefill row. SELF-CAPTURED on this machine (CPU,
// release-1, 2026-11-30): not independently verified against llama.cpp —
// the pin exists to catch regressions in tekom's own numerics, not to
// certify agreement with the reference.
const char* kDefaultModelPath =
    "/Users/sarup/.cache/huggingface/hub/models--unsloth--Qwen3.5-4B-MTP-GGUF/"
    "snapshots/86835bf9949e4d14d6860f7910b1340ad4f271a9/Qwen3.5-4B-UD-Q4_K_XL.gguf";
const char* kPrompt = "Explain what a black hole is in one sentence.";
// Greedy continuation (captured 2026-12-05, AFTER the gated-delta-net modulo
// head-sharing fix 80904fa — the 2026-11-30 pin was self-captured from the
// BUGGY division mapping and is degenerate: 271 248068 271 248069 271 ...).
// New continuation is coherent: "\n\n<think>\nThinking Process:\n\n1.  **Analyze
// the Request:**" — the same <think>-block structure the upstream d4adfb478
// oracle emits for this prompt. Still self-captured (regression pin on tekom's
// own numerics); the prefill logit VECTOR was verified against upstream at
// r=0.9974 / top-32 32/32 after the fix.
const uint32_t kPinnedPrefix[16] = {
    271, 248068, 198, 90700, 8340, 25, 271, 16,
    13, 220, 2972, 2014, 53983, 279, 5952, 64700};
const int32_t kCtxSize = 2048;
const int kDecodeSteps = 16;

// AGENTS.md step 9: never load a multi-GB model when the machine is close to
// OOM. Mirrors scripts/memory_watcher.sh's kill condition (available < 10% of
// physical RAM). ponytail: a single snapshot, not a live watcher — the model
// load is the risk window and it starts right after this check.
bool enough_memory_to_load_model() {
#ifdef __APPLE__
    long long physical = 0;
    size_t len = sizeof(physical);
    if (sysctlbyname("hw.memsize", &physical, &len, nullptr, 0) != 0) {
        return true; // can't measure — don't block the test on it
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
    return available > 0.10 * static_cast<double>(physical);
#else
    return true;
#endif
}

std::shared_ptr<llama_model> load_real_model(const std::string& path) {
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

// Builder sanity: 32 trunk layers (block_count 33 - 1 MTP), 24 gated-delta-net
// recurrent layers (i not in {3,7,11,15,19,23,27,31}) + 8 full-attention layers
// (every 4th), fused Q+gate, NeoX rope (n_rot=64), ssm shapes unchanged.
void check_graph_sanity(const ModelGraph& g) {
    CHECK(g.qwen35.active);
    CHECK(g.qwen35.rope_dimension_count == 64);
    CHECK(g.qwen35.full_attention_interval == 4);
    CHECK(g.qwen35.key_length == 256);
    CHECK(g.qwen35.value_length == 256);
    CHECK(g.qwen35.rope_sections.size() == 4);
    CHECK(g.qwen35.rope_sections[0] == 11);
    CHECK(g.qwen35.rope_sections[1] == 11);
    CHECK(g.qwen35.rope_sections[2] == 10);
    CHECK(g.qwen35.rope_sections[3] == 0);
    CHECK(g.layers.size() == 32);
    CHECK(std::abs(g.head.logit_softcap - 0.0f) < 1e-6f);
    CHECK(g.embed.scale == 1.0f);
    CHECK(g.embed.n_embd == 2560);
    CHECK(g.embed.n_vocab == 248320);

    const auto want_full_layers = {3, 7, 11, 15, 19, 23, 27, 31};
    int recr = 0, full = 0;
    int32_t max_kv_slot = -1;
    for (size_t i = 0; i < g.layers.size(); ++i) {
        const auto& L = g.layers[i];
        const bool is_full = std::find(want_full_layers.begin(),
                                       want_full_layers.end(),
                                       static_cast<int>(i)) != want_full_layers.end();
        if (is_full) {
            CHECK(L.attn.kind == AttentionSpec::Kind::Softmax);
            CHECK(L.attn.fused_q_gate);
            CHECK(L.attn.head_dim == 256);
            CHECK(L.attn.n_head == 16);
            CHECK(L.attn.n_head_kv == 4);
            CHECK(L.attn.kv_slot >= 0);
            CHECK(L.attn.kv_slot <= 7);
            CHECK(L.attn.kv_slot == static_cast<int32_t>(full));
            CHECK(L.attn.full_attn);
            CHECK(L.qk_norm.kind == NormKind::RMS);
            CHECK(L.rope.n_rot == 64);
            CHECK(L.rope.neox_pairs);
            CHECK(std::abs(L.rope.base - 1.0e7f) < 1e-3f);
            CHECK(L.ffn.act == FFNSpec::Act::SwiGLU);
            CHECK(std::abs(L.attn.scale - 0.0f) < 1e-6f);
            max_kv_slot = std::max(max_kv_slot, L.attn.kv_slot);
            ++full;
        } else {
            CHECK(L.attn.kind == AttentionSpec::Kind::Qwen35Recr);
            CHECK(!L.attn.full_attn);
            CHECK(L.attn.recr_k_heads == 16);
            CHECK(L.attn.recr_v_heads == 32);
            CHECK(L.attn.recr_head_dim == 128);
            CHECK(L.attn.recr_conv_k == 4);
            CHECK(L.attn.kv_slot == -1);
            CHECK(L.qk_norm.kind == NormKind::None);
            CHECK(L.attn.fused_q_gate == false);
            CHECK(L.rope.kind == RopeSpec::Kind::None);
            CHECK(L.ffn.act == FFNSpec::Act::SwiGLU);
            ++recr;
        }
        CHECK(L.ffn.n_ff == 9216);
        CHECK(L.pre_norm.kind == NormKind::RMS);
    }
    CHECK(full == 8);
    CHECK(recr == 24);
    CHECK(max_kv_slot == 7);
    std::cout << "  graph: " << g.layers.size() << " layers, " << recr
              << " recurrent / " << full << " full, kv slots " << max_kv_slot + 1
              << std::endl;
}

struct BackendRun {
    std::vector<float> prefill_logits; // last prefill row, [n_vocab]
    std::vector<uint32_t> tokens;
};

// Builds the executor the way the llama_context ctor does (graph -> paged KV
// cache -> executor -> load_weights -> attach), then prefills the pinned
// prompt and decodes kDecodeSteps greedy tokens. For qwen3.5 the KV cache is
// sized for the 8 full-attention layers (kv_slot 0..7); the recurrent layers
// keep their own host-side state and never touch the cache.
BackendRun run_backend(IBackend* backend, IMemoryAllocator* backend_alloc,
                       const std::shared_ptr<llama_model>& model) {
    ModelGraph graph = build_model_graph(*model);
    if (graph.layers.empty()) {
        throw std::runtime_error("empty model graph");
    }
    int32_t kv_layers = 0, kv_head_dim = 0, kv_head_kv = 0;
    for (const auto& l : graph.layers) {
        if (l.attn.kind == AttentionSpec::Kind::Softmax && l.attn.kv_slot >= 0) {
            kv_layers = std::max(kv_layers, l.attn.kv_slot + 1);
            kv_head_dim = std::max(kv_head_dim, l.attn.head_dim);
            kv_head_kv = std::max(kv_head_kv, l.attn.n_head_kv);
        }
    }
    auto kv = std::make_unique<llama_kv_cache_view>(
        kv_layers, kv_head_kv, kv_head_dim, kCtxSize, 16, 1);
    kv->set_cache_type(model->kv_cache_type());

    std::shared_ptr<IMemoryAllocator> allocator;
    if (backend_alloc) {
        // Non-owning: the backend (stack-local in the caller) outlives the executor.
        allocator = std::shared_ptr<IMemoryAllocator>(backend_alloc, [](IMemoryAllocator*) {});
    } else {
        allocator = std::make_shared<CpuMemoryAllocator>();
    }

    TransformerExecutor executor(graph, kCtxSize, kv->block_size(), backend, allocator);
    executor.load_weights(*model);
    executor.attach_kv_cache(kv.get());

    const ITokenizer* tok = model->tokenizer();
    if (!tok) throw std::runtime_error("no tokenizer");
    std::vector<uint32_t> prompt = tok->encode(kPrompt);
    if (prompt.empty()) throw std::runtime_error("prompt encoded to zero tokens");
    const int32_t prompt_len = static_cast<int32_t>(prompt.size());

    llama_batch b = llama_batch::init(prompt_len, 1);
    for (size_t i = 0; i < prompt.size(); ++i) {
        b.add_token(prompt[i], static_cast<int32_t>(i), 0, i + 1 == prompt.size());
    }
    Tensor logits = executor.prefill(b);

    const int32_t n_vocab = model->n_vocab();
    const int64_t nv = static_cast<int64_t>(n_vocab);
    const int64_t n_rows = logits.shape().size() / nv;
    if (n_rows < 1 || nv <= 0) throw std::runtime_error("unexpected prefill logits shape");
    const float* last = static_cast<const float*>(logits.data_ptr()) + (n_rows - 1) * nv;
    std::vector<float> prefill_row(last, last + nv);

    llama_sampling_params params;
    params.temperature = 0.0f;
    params.top_k = 1;
    params.top_p = 1.0f;
    params.min_p = 0.0f;

    std::vector<uint32_t> tokens;
    Tensor dl;  // kept alive across iterations — cur points into its buffer
    const float* cur = last;
    for (int i = 0; i < kDecodeSteps; ++i) {
        llama_sampler s(params);
        s.init(cur, n_vocab);
        uint32_t next = s.sample();
        tokens.push_back(next);
        llama_batch d = llama_batch::init(1, 1);
        d.add_token(next, prompt_len + i, 0, true);
        dl = executor.decode(d); // 1 token -> 1 row
        cur = static_cast<const float*>(dl.data_ptr());
    }
    return {std::move(prefill_row), std::move(tokens)};
}

}  // namespace

TEST(qwen35_smoke) {
    const char* env = std::getenv("TEKOM_QWEN35_MODEL");
    const std::string path = env ? env : kDefaultModelPath;
    FILE* probe = std::fopen(path.c_str(), "rb");
    if (!probe) {
        std::cout << "  SKIP: model file not found (" << path
                  << "); set TEKOM_QWEN35_MODEL to run this test" << std::endl;
        return;
    }
    std::fclose(probe);

    REQUIRE(enough_memory_to_load_model());

    // CPU leg — also the reference for the pinned prefix and Metal parity.
    BackendRun cpu;
    {
        CpuBackend backend;
        try {
            auto model = load_real_model(path);
            CHECK(model->n_vocab() == 248320);
            check_graph_sanity(build_model_graph(*model));
            cpu = run_backend(&backend, backend.allocator(), model);
        } catch (const std::exception& e) {
            std::cout << "  CPU run failed: " << e.what() << std::endl;
            CHECK(false);
            return;
        }
    }

    // 1. Prefill logits: finite and non-uniform.
    for (float v : cpu.prefill_logits) {
        CHECK(std::isfinite(v));
    }
    {
        const double n = static_cast<double>(cpu.prefill_logits.size());
        double mean = 0;
        for (float v : cpu.prefill_logits) mean += static_cast<double>(v);
        mean /= n;
        double var = 0;
        for (float v : cpu.prefill_logits) {
            const double dv = static_cast<double>(v) - mean;
            var += dv * dv;
        }
        const double stddev = std::sqrt(var / n);
        std::cout << "  CPU prefill: " << cpu.prefill_logits.size()
                  << " logits, stddev " << stddev << std::endl;
        CHECK(stddev > 0.1);
    }

    // 2. Fixed-prompt prefix: the first 16 greedy tokens are pinned. The
    //    pin set by this test was captured from the CPU run (self-captured);
    //    it exists to catch regressions in tekom's numerics, not to certify
    //    agreement with llama.cpp.
    {
        std::cout << "  first 16 tokens: ";
        for (uint32_t t : cpu.tokens) std::cout << t << " ";
        std::cout << std::endl;
        for (size_t i = 0; i < 16; ++i) {
            CHECK(cpu.tokens[i] == kPinnedPrefix[i]);
        }
    }

    // 3. CPU<->Metal parity (skipped when Metal is unavailable/absent).
#ifdef HAVE_METAL
    if (MetalBackend::is_available()) {
        try {
            MetalBackend metal;
            auto model = load_real_model(path);
            BackendRun mt = run_backend(&metal, metal.allocator(), model);

            double max_abs = 0;
            for (size_t i = 0; i < cpu.prefill_logits.size(); ++i) {
                max_abs = std::max(max_abs, std::abs((double)mt.prefill_logits[i] -
                                                    (double)cpu.prefill_logits[i]));
            }
            std::cout << "  CPU<->Metal max absolute prefill diff: " << max_abs
                      << std::endl;
            CHECK(max_abs < 1e-3);

            size_t match = 0;
            while (match < mt.tokens.size() && match < cpu.tokens.size() &&
                   mt.tokens[match] == cpu.tokens[match]) {
                ++match;
            }
            std::cout << "  CPU<->Metal first " << match << " tokens identical"
                      << std::endl;
            CHECK(match >= 8);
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

TEST_MAIN()
