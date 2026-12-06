// Coverage:
//   Real-GGUF end-to-end smoke for the qwen4 (qwen4exp) arch: HyperConnections
//   wide residual (4 streams) + hybrid gated-delta-net recurrent layers +
//   QSA full-attention layers (indexer -> top-k block mask -> masked dense
//   attention) + fused Q+gate + 256-expert top-8 MoE with a shared expert +
//   the PLE n-gram engram gather (layer 1). Loads Qwen4-35B-A3B UD-IQ1_S
//   (or $TEKOM_QWEN4_MODEL) with zero_copy=true — the recorded engram policy:
//   the 11 GiB per_layer_token_embd table is borrowed from the mmap at parse
//   (never host-duplicated) and the PLE path gathers/dequantizes rows on
//   demand. NOTE: the WeightDispatcher still uploads every tensor to the
//   device, so the CPU leg materializes the table; true disk residency (a
//   borrowed device buffer) is a recorded follow-up. Prefills a fixed prompt
//   and decodes 16 greedy tokens on CPU; the Metal leg (when available) runs
//   the same with honest drift reporting.
//
//   Checks: builder sanity against the real GGUF (40 trunk layers, 30
//   recurrent / 10 full at {3,7,..39} ALL with qsa_compress=4, kv slots 0..9,
//   GQA 16:2 head_dim 256, NeoX MRoPE n_rot=64, MoE 256/top-8/shared-512 on
//   every layer, PLE layer 1 with 16 heads, HC 4x256), finite + non-uniform
//   prefill logits, and the 16-token greedy pin below.
//
//   The pin (2026-12-05, after the two real-model fixes 80904fa modulo
//   head-sharing + the per-token HC re-seed) is UPSTREAM-VERIFIED: the
//   continuation " Paris. The capital of France is not Lyon. The capital of
//   France is not" matches the llama.cpp d4adfb478 oracle's output for this
//   prompt token-for-token (the oracle's own repetition loop included). It
//   also pins tekom's numerics: prefill logits correlate r=0.9978 with the
//   oracle's full 248320-vector, and the teacher-forced incremental path
//   (.tmp/q4tf pattern) is bit-exact vs single-shot prefill.
//
//   Skips (passes) when the model file is absent so CTest stays green on
//   machines without the fixture. Run the binary directly (with the memory
//   watcher per AGENTS.md step 9) to exercise the real model.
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

const char* kDefaultModelPath =
    "/Users/sarup/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/"
    "snapshots/85a51187d937d87d799be9a10fa30732ee31432c/UD-IQ1_S/"
    "Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf";
const char* kPrompt = "The capital of France is";
const int32_t kCtxSize = 2048;
const int kDecodeSteps = 16;
// Greedy continuation, upstream-verified (see header): " Paris. The capital
// of France is not Lyon. The capital of France is not" — token-for-token
// equal to the llama.cpp d4adfb478 oracle's 16 greedy tokens.
const uint32_t kPinnedPrefix[16] = {
    11751, 13, 561, 6511, 314, 9338, 369, 524,
    53347, 13, 561, 6511, 314, 9338, 369, 524};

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
    // The engram policy: quantized tensors borrow the file's bytes at parse
    // (RawBytes.borrowed + the mmap owner), so the 11 GiB table is never
    // host-duplicated. The upload below still copies to the device; see the
    // file header.
    cfg.zero_copy = true;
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

// Builder sanity against the real GGUF (facts probed from the shipped file,
// 2026-12-05): 40 trunk layers (block_count 41 - 1 MTP), recurrent_layers
// metadata marks 30 gated-delta-net layers; the 10 full-attention layers
// {3,7,...,39} ALL carry compress_ratio 4 (QSA) and dense kv slots 0..9.
void check_graph_sanity(const ModelGraph& g) {
    CHECK(g.qwen4.active);
    CHECK(g.qwen4.hc_count == 4);
    CHECK(g.qwen4.hc_low_rank == 256);
    CHECK(g.qwen4.indexer_head_count == 4);
    CHECK(g.qwen4.indexer_key_length == 128);
    CHECK(g.qwen4.indexer_top_k == 2048);
    CHECK(g.qwen4.compress_ratio == 4);
    CHECK(g.qwen4.ple_ngram_size == 3);
    CHECK(g.qwen4.ple_heads_per_ngram == 8);
    CHECK(g.qwen4.ple_n_heads == 16);
    CHECK(g.qwen4.ple_head_dim == 128);
    CHECK(g.qwen4.ple_conv_kernel == 4);
    REQUIRE(g.qwen4.ple_layers.size() == 1);
    CHECK(g.qwen4.ple_layers[0] == 1);
    CHECK(g.qwen4.rope_dimension_count == 64);
    CHECK(g.qwen4.rope_sections.size() == 4);
    CHECK(g.qwen4.rope_sections[0] == 11);
    CHECK(g.qwen4.rope_sections[1] == 11);
    CHECK(g.qwen4.rope_sections[2] == 10);
    CHECK(g.qwen4.rope_sections[3] == 0);
    CHECK(g.qwen4.full_attention_interval == 4);
    CHECK(g.qwen4.key_length == 256);
    CHECK(g.qwen4.value_length == 256);
    CHECK(g.layers.size() == 40);
    CHECK(g.embed.n_embd == 2048);
    CHECK(g.embed.n_vocab == 248320);
    CHECK(std::abs(g.head.logit_softcap - 0.0f) < 1e-6f);
    CHECK(g.loop_factor == 1);

    int recr = 0, full = 0, qsa = 0;
    for (size_t i = 0; i < g.layers.size(); ++i) {
        const auto& L = g.layers[i];
        // Every layer: 256-expert top-8 MoE with a 512-wide shared expert.
        CHECK(L.ffn.kind == FFNSpec::Kind::MoE);
        CHECK(L.ffn.n_experts == 256);
        CHECK(L.ffn.top_k == 8);
        CHECK(L.ffn.shared_width == 512);
        CHECK(L.ffn.route_softmax);
        CHECK(L.ffn.act == FFNSpec::Act::SwiGLU);
        const bool want_full = (i % 4 == 3);
        if (want_full) {
            CHECK(L.attn.kind == AttentionSpec::Kind::Softmax);
            CHECK(L.attn.qsa_compress == 4);  // all 10 full layers are QSA
            CHECK(L.attn.head_dim == 256);
            CHECK(L.attn.n_head == 16);
            CHECK(L.attn.n_head_kv == 2);
            CHECK(L.attn.fused_q_gate);
            CHECK(L.attn.kv_slot == static_cast<int32_t>((i - 3) / 4));
            CHECK(L.qk_norm.kind == NormKind::RMS);
            CHECK(L.rope.n_rot == 64);
            CHECK(L.rope.neox_pairs);
            CHECK(std::abs(L.rope.base - 1.0e7f) < 1e-3f);
            ++full;
            ++qsa;
        } else {
            CHECK(L.attn.kind == AttentionSpec::Kind::Qwen4Recr);
            CHECK(L.attn.recr_k_heads == 16);
            CHECK(L.attn.recr_v_heads == 32);
            CHECK(L.attn.recr_head_dim == 128);
            CHECK(L.attn.recr_conv_k == 4);
            CHECK(L.attn.kv_slot == -1);
            CHECK(L.rope.kind == RopeSpec::Kind::None);
            CHECK(L.qk_norm.kind == NormKind::None);
            ++recr;
        }
    }
    CHECK(full == 10);
    CHECK(recr == 30);
    CHECK(qsa == 10);
    std::cout << "  graph: " << g.layers.size() << " layers, " << recr
              << " recurrent / " << full << " full (all QSA, ratio 4), kv slots "
              << full << ", MoE 256/top-8 + shared on every layer, PLE layer 1"
              << std::endl;
}

struct BackendRun {
    std::vector<float> prefill_logits; // last prefill row, [n_vocab]
    std::vector<uint32_t> tokens;
    std::string text;
};

// Builds the executor the way the llama_context ctor does (graph -> paged KV
// cache -> executor -> load_weights -> attach), prefills the prompt and decodes
// kDecodeSteps greedy tokens. The KV cache is sized for the 10 full-attention
// layers (kv_slot 0..9, GQA 2, head_dim 256); the recurrent layers keep their
// own host-side state and never touch the cache.
BackendRun run_backend(IBackend* backend, IMemoryAllocator* backend_alloc,
                       const std::shared_ptr<llama_model>& model,
                       const ITokenizer* tok) {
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
    // The MTP block (ADR 0012) carries its own KV slot beyond the trunk's —
    // its attention stores into slot kv_slot(n) like any full-attn layer.
    if (graph.qwen4.mtp) {
        kv_layers = std::max(kv_layers, graph.qwen4.mtp_spec.attn.kv_slot + 1);
        kv_head_dim = std::max(kv_head_dim, graph.qwen4.mtp_spec.attn.head_dim);
        kv_head_kv = std::max(kv_head_kv, graph.qwen4.mtp_spec.attn.n_head_kv);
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
    // decode BEFORE moving tokens (list-init evaluates left-to-right)
    std::string text = tok->decode(tokens);
    return {std::move(prefill_row), std::move(tokens), std::move(text)};
}

// Finite + non-uniform: a real LM head over a real prompt is far from uniform;
// an all-same row means a dead forward pass.
void check_logits_sane(const char* leg, const std::vector<float>& row) {
    for (float v : row) CHECK(std::isfinite(v));
    const double n = static_cast<double>(row.size());
    double mean = 0;
    for (float v : row) mean += static_cast<double>(v);
    mean /= n;
    double var = 0;
    for (float v : row) {
        const double dv = static_cast<double>(v) - mean;
        var += dv * dv;
    }
    const double stddev = std::sqrt(var / n);
    std::cout << "  " << leg << " prefill: " << row.size()
              << " logits, stddev " << stddev << std::endl;
    CHECK(stddev > 0.1);
}

}  // namespace

TEST(qwen4_smoke) {
    const char* env = std::getenv("TEKOM_QWEN4_MODEL");
    const std::string path = env ? env : kDefaultModelPath;
    FILE* probe = std::fopen(path.c_str(), "rb");
    if (!probe) {
        std::cout << "  SKIP: model file not found (" << path
                  << "); set TEKOM_QWEN4_MODEL to run this test" << std::endl;
        return;
    }
    std::fclose(probe);

    REQUIRE(enough_memory_to_load_model());

    // CPU leg — also the reference for the Metal parity report.
    BackendRun cpu;
    {
        CpuBackend backend;
        try {
            auto model = load_real_model(path);
            CHECK(model->n_vocab() == 248320);
            check_graph_sanity(build_model_graph(*model));
            cpu = run_backend(&backend, backend.allocator(), model, model->tokenizer());
        } catch (const std::exception& e) {
            std::cout << "  CPU run failed: " << e.what() << std::endl;
            CHECK(false);
            return;
        }
    }

    check_logits_sane("CPU", cpu.prefill_logits);
    std::cout << "  prompt: \"" << kPrompt << "\"\n  continuation: \"" << cpu.text
              << "\"" << std::endl;
    std::cout << "  tokens: ";
    for (uint32_t t : cpu.tokens) std::cout << t << " ";
    std::cout << std::endl;
    // The upstream-verified pin: all 16 greedy tokens.
    REQUIRE(cpu.tokens.size() == 16);
    for (int i = 0; i < 16; ++i) {
        if (cpu.tokens[static_cast<size_t>(i)] != kPinnedPrefix[i]) {
            std::cout << "  token " << i << ": got " << cpu.tokens[static_cast<size_t>(i)]
                      << " want " << kPinnedPrefix[i] << std::endl;
            CHECK(false);
        }
    }

    // Metal leg: the first real-model run of the masked QSA attention kernel
    // on Metal. Honest gates (inkling precedent): finite + non-uniform are
    // hard; the drift and token identity are REPORTED, not gated — QSA
    // selection is knife-edge (argmax flips on near-ties) and this leg has
    // no oracle yet.
#ifdef HAVE_METAL
    if (MetalBackend::is_available()) {
        try {
            MetalBackend metal;
            auto model = load_real_model(path);
            BackendRun mt = run_backend(&metal, metal.allocator(), model,
                                        model->tokenizer());
            check_logits_sane("Metal", mt.prefill_logits);

            double max_abs = 0, sum_sq = 0;
            for (size_t i = 0; i < cpu.prefill_logits.size(); ++i) {
                const double d = std::abs((double)mt.prefill_logits[i] -
                                          (double)cpu.prefill_logits[i]);
                if (d > max_abs) max_abs = d;
                sum_sq += d * d;
            }
            std::cout << "  CPU<->Metal max absolute prefill diff: " << max_abs
                      << "  RMS diff: " << std::sqrt(sum_sq / cpu.prefill_logits.size())
                      << std::endl;
            size_t match = 0;
            while (match < mt.tokens.size() && match < cpu.tokens.size() &&
                   mt.tokens[match] == cpu.tokens[match]) {
                ++match;
            }
            std::cout << "  CPU<->Metal first " << match << " tokens identical"
                      << std::endl;
            std::cout << "  metal continuation: \"" << mt.text << "\"" << std::endl;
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