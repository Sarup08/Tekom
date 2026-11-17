// Coverage:
//   Real-GGUF end-to-end smoke (the C1 keystone — no other test loads a real
//   model and checks output). Loads MiniCPM5-1B-Q8_0 (or $TEKOM_REAL_MODEL) on
//   CPU and, when Metal is available, on Metal as well; prefills a fixed
//   prompt and decodes 16 greedy tokens on each backend. Checks: finite +
//   non-uniform prefill logits, first 16 CPU tokens equal the pinned
//   true-greedy prefix, CPU<->Metal prefill logit parity (max absolute diff)
//   and early-token identity. Skips (passes) when the model file is absent
//   so CTest stays green on machines without the fixture.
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

// The pinned oracle: MiniCPM5-1B-Q8_0, raw prompt encode (NO chat template —
// the prefix was produced that way), temperature 0 / top_k 1, sampled from the
// LAST prefill row (the correct row). Text: "[A] It is a region of space where
// light cannot escape. [B".
// NOTE: the earlier D6 A/B oracle pinned `5 7 242 38 ...` ("1. A black hole
// is ...") — that sequence came from sampling PREFILL ROW 0 (position 0's
// logits), the bug documented at llama_context.cpp:984-989. It is a valid
// bit-identity check between code versions (both legs shared the artifact)
// but not the model's true greedy output; this prefix supersedes it.
const char* kDefaultModelPath =
    "/Users/sarup/.omlx/gguf/MiniCPM5-1B-Q8_0-995f66734ca7/MiniCPM5-1B-Q8_0.gguf";
const char* kPrompt = "Explain what a black hole is in one sentence.";
const uint32_t kPinnedPrefix[16] = {591, 54, 82, 861, 357, 280, 4447, 304,
                                    2735, 1156, 2251, 3209, 11204, 35, 591, 55};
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

struct BackendRun {
    std::vector<float> prefill_logits; // last prefill row, [n_vocab]
    std::vector<uint32_t> tokens;
};

// Builds the executor exactly like the llama_context ctor (graph -> paged KV
// cache -> executor -> load_weights -> attach) minus the final model->free(),
// then prefills the pinned prompt and decodes kDecodeSteps greedy tokens. The
// sampler's init() copies its row, so only the prefill's last row is kept.
BackendRun run_backend(IBackend* backend, IMemoryAllocator* backend_alloc,
                       const std::shared_ptr<llama_model>& model) {
    ModelGraph graph = build_model_graph(*model);
    if (graph.layers.empty()) {
        throw std::runtime_error("empty model graph");
    }
    auto kv = std::make_unique<llama_kv_cache_view>(
        static_cast<int32_t>(graph.layers.size()) * graph.loop_factor,
        graph.layers[0].attn.n_head_kv,
        graph.layers[0].attn.head_dim,
        kCtxSize, 16, 1);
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
    const float* cur = last;
    for (int i = 0; i < kDecodeSteps; ++i) {
        llama_sampler s(params);
        s.init(cur, n_vocab);
        uint32_t next = s.sample();
        tokens.push_back(next);
        llama_batch d = llama_batch::init(1, 1);
        d.add_token(next, prompt_len + i, 0, true);
        Tensor dl = executor.decode(d); // 1 token -> 1 row
        cur = static_cast<const float*>(dl.data_ptr());
    }
    return {std::move(prefill_row), std::move(tokens)};
}

} // namespace

TEST(real_gguf_smoke) {
    const char* env = std::getenv("TEKOM_REAL_MODEL");
    const std::string path = env ? env : kDefaultModelPath;
    FILE* probe = std::fopen(path.c_str(), "rb");
    if (!probe) {
        std::cout << "  SKIP: model file not found (" << path
                  << "); set TEKOM_REAL_MODEL to run this test" << std::endl;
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
            cpu = run_backend(&backend, backend.allocator(), model);
        } catch (const std::exception& e) {
            std::cout << "  CPU run failed: " << e.what() << std::endl;
            CHECK(false);
            return;
        }
    }

    // 1. Prefill logits: finite and non-uniform (a real LM head over a real
    //    prompt is far from uniform; an all-same row means a dead forward pass).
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

    // 2. Fixed-prompt prefix: the first 16 true-greedy tokens are pinned
    //    (see kPinnedPrefix for the provenance + the superseded row-0
    //    sequence). Any change in the inference path (kernels, scheduler, KV,
    //    sampler) that moves this sequence is a behavior change, visible here.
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

            // Absolute prefill diff over the whole row (130560 logits): the
            // relative metric is meaningless here (it blows up on near-zero
            // logits). Measured 6.5e-5 on this machine (Q8 dequant is
            // bit-exact; the diff is FP32 add-order over 24 layers). 1e-3
            // leaves 15x headroom and still catches any kernel-level bug.
            double max_abs = 0;
            for (size_t i = 0; i < cpu.prefill_logits.size(); ++i) {
                max_abs = std::max(max_abs, std::abs((double)mt.prefill_logits[i] -
                                                     (double)cpu.prefill_logits[i]));
            }
            std::cout << "  CPU<->Metal max absolute prefill diff: " << max_abs << std::endl;
            CHECK(max_abs < 1e-3);

            // Token identity across backends is exact only where the argmax
            // is not knife-edge: 11-16 tokens match observed across runs
            // (Metal is reproducible to ~1e-5, not bit-identical), and the
            // flips happen at token 12+ on sub-1e-4 logit noise. Check the
            // first 8 (3+ of headroom) — a real kernel bug diverges in the
            // first 1-2 tokens (D3).
            size_t match = 0;
            while (match < mt.tokens.size() && match < cpu.tokens.size() &&
                   mt.tokens[match] == cpu.tokens[match]) {
                ++match;
            }
            std::cout << "  CPU<->Metal first " << match << " tokens identical" << std::endl;
            for (size_t i = 0; i < mt.tokens.size(); ++i) {
                std::cout << "  metal token " << i << ": " << mt.tokens[i] << std::endl;
            }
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

TEST_MAIN();
