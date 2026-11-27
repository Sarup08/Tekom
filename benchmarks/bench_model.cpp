// bench_model.cpp — wall-time benchmark for a real model through the engine.
//
// Standalone (own main, no test harness), mirroring bench_gemv/bench_tokenize:
// loads a real GGUF ($TEKOM_BENCH_MODEL, else the MiniCPM5-1B-Q8_0 C1 keystone)
// and, on CPU and (when available) Metal, prefills a fixed prompt and decodes
// N greedy tokens, iterating a few times and reporting the median. Prints, per
// backend:
//   - prefill: ms (median of the iterations)
//   - decode:  total ms (median), tok/s over the full decode, ms/token (median)
//   - the continuation text (coherency spot-check)
// Timing is std::chrono wall-clock around prefill and each decode step — honest
// and portable; the unwired GPUProfiler would add an in-kernel view the caller
// cannot act on. The corpus is fixed (the same prompt every iteration) so the
// numbers are comparable across runs of this machine.
//
// Skips (exits 0) when the model file is absent or memory is tight, so `make
// bench` never gates CI. One model load per backend (load_weights releases raw
// bytes per-tensor, so a model cannot be re-loaded twice); the same executor is
// reused across iterations with the KV cache cleared between them.
//
// Build: make bench_model  (binary -> build/benchmarks/bench_model)

#include "tekom/model/llama_context.h"
#include "tekom/model/llama_model.h"
#include "tekom/model/model_graph_builder.h"
#include "tekom/runtime/transformer_executor.h"
#include "tekom/backend/cpu/cpu_backend.h"
#include "tekom/backend/cpu/cpu_allocator.h"
#ifdef HAVE_METAL
#include "tekom/backend/metal/metal_backend.h"
#endif
#ifdef __APPLE__
#include <sys/sysctl.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

using namespace tekom;
using Clock = std::chrono::high_resolution_clock;

// ── Defaults ────────────────────────────────────────────────────────────────
// The C1 keystone (pinned true-greedy prefix, passes the real-model smoke):
// a stable, known-good baseline so the benchmark is meaningful out of the box.
const char* kDefaultModelPath =
    "/Users/sarup/.omlx/gguf/MiniCPM5-1B-Q8_0-995f66734ca7/MiniCPM5-1B-Q8_0.gguf";
const char* kPrompt = "Explain what a black hole is in one sentence.";
const int32_t kCtxSize = 2048;
const int kDecodeSteps = 32;
const int kIterations = 3;

// Same OOM guard as the smoke tests: refuse to start a multi-GB load when
// available memory is under 10% of physical RAM. Single snapshot (the load is
// the risk window, it starts right after this check).
bool enough_memory_to_load_model() {
#ifdef __APPLE__
    long long physical = 0;
    size_t len = sizeof(physical);
    if (sysctlbyname("hw.memsize", &physical, &len, nullptr, 0) != 0) return true;
    double free_p = 0, inactive_p = 0, purge_p = 0;
    FILE* fp = popen("vm_stat", "r");
    if (!fp) return true;
    char line[256];
    while (fgets(line, sizeof(line), fp)) {
        double v;
        if (sscanf(line, "Pages free: %lf", &v) == 1) free_p = v;
        else if (sscanf(line, "Pages inactive: %lf", &v) == 1) inactive_p = v;
        else if (sscanf(line, "Purgeable pages: %lf", &v) == 1) purge_p = v;
    }
    pclose(fp);
    double available = (free_p + inactive_p + purge_p) * static_cast<double>(getpagesize());
    return available > 0.10 * static_cast<double>(physical);
#else
    return true;
#endif
}

// One timed iteration: prefill + kDecodeSteps greedy decode steps.
struct Iteration {
    double prefill_ms = 0.0;
    double decode_total_ms = 0.0;
    double decode_median_ms = 0.0;
    std::vector<uint32_t> tokens;
    std::string text;
};

static Iteration one_iteration(TransformerExecutor& executor, llama_kv_cache_view& kv,
                               const std::vector<uint32_t>& prompt_ids,
                               const ITokenizer* tok, int decode_steps, int64_t nv) {
    kv.clear();  // fresh sequence: previous iteration's KV blocks are stale

    const int32_t prompt_len = static_cast<int32_t>(prompt_ids.size());
    llama_batch b = llama_batch::init(prompt_len, 1);
    for (int32_t i = 0; i < prompt_len; ++i) {
        b.add_token(prompt_ids[static_cast<size_t>(i)], i, 0, i + 1 == prompt_len);
    }

    const auto t_prefill0 = Clock::now();
    Tensor logits = executor.prefill(b);
    const auto t_prefill1 = Clock::now();

    const int64_t n_rows = logits.shape().size() / nv;
    if (n_rows < 1) throw std::runtime_error("prefill produced no rows");
    const float* last = static_cast<const float*>(logits.data_ptr()) + (n_rows - 1) * nv;

    llama_sampling_params params;
    params.temperature = 0.0f;
    params.top_k = 1;
    params.top_p = 1.0f;
    params.min_p = 0.0f;

    std::vector<uint32_t> tokens;
    std::vector<double> step_ms;
    Tensor dl;
    for (int i = 0; i < decode_steps; ++i) {
        const float* cur = (i == 0) ? last : static_cast<const float*>(dl.data_ptr());
        llama_sampler s(params);
        s.init(cur, static_cast<int32_t>(nv));
        uint32_t next = s.sample();
        tokens.push_back(next);
        llama_batch d = llama_batch::init(1, 1);
        d.add_token(next, prompt_len + i, 0, true);
        const auto t0 = Clock::now();
        dl = executor.decode(d);
        const auto t1 = Clock::now();
        step_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }

    Iteration it;
    it.prefill_ms = std::chrono::duration<double, std::milli>(t_prefill1 - t_prefill0).count();
    it.decode_total_ms = 0.0;
    for (double ms : step_ms) it.decode_total_ms += ms;
    std::vector<double> sorted = step_ms;
    std::sort(sorted.begin(), sorted.end());
    it.decode_median_ms = sorted[sorted.size() / 2];
    it.tokens = tokens;
    it.text = tok->decode(tokens);
    return it;
}

// Load the model, build the executor, and iterate it kIterations times.
static void bench_leg(const char* name, IBackend* backend, IMemoryAllocator* backend_alloc,
                      const std::string& path, const std::string& prompt) {
    llama_model_config cfg;
    cfg.model_path = path;
    auto model = std::make_shared<llama_model>(cfg);
    model->load();
    if (!model->load_tokenizer(path)) {
        std::printf("bench_model: %s — tokenizer load failed — skipping\n", name);
        return;
    }
    if (model->n_vocab() <= 0 || model->n_layer() <= 0) {
        std::printf("bench_model: %s — model metadata empty — skipping\n", name);
        return;
    }

    ModelGraph graph = build_model_graph(*model);
    const int64_t nv = graph.embed.n_vocab_unpadded > 0 ? graph.embed.n_vocab_unpadded
                                                        : graph.embed.n_vocab;
    auto kv = std::make_unique<llama_kv_cache_view>(
        static_cast<int32_t>(graph.layers.size()) * graph.loop_factor,
        graph.layers[0].attn.n_head_kv, graph.layers[0].attn.head_dim, kCtxSize, 16, 1);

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
    std::vector<uint32_t> prompt_ids = tok->encode(prompt);
    if (prompt_ids.empty()) throw std::runtime_error("prompt encoded to zero tokens");

    std::vector<double> pf, dt, dm;
    std::string text;
    std::vector<uint32_t> tokens;
    for (int i = 0; i < kIterations; ++i) {
        Iteration it = one_iteration(executor, *kv, prompt_ids, tok, kDecodeSteps, nv);
        pf.push_back(it.prefill_ms);
        dt.push_back(it.decode_total_ms);
        dm.push_back(it.decode_median_ms);
        text = it.text;
        tokens = it.tokens;
    }

    auto median_of = [](std::vector<double>& v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    const double mp = median_of(pf), md = median_of(dt), mmed = median_of(dm);
    const double decode_tps = kDecodeSteps / (md / 1000.0);

    std::printf("%-9s  %-10.1f  %-10.1f  %-10.1f  %-9.1f  %s\n",
                name, mp, md, decode_tps, mmed, text.substr(0, 60).c_str());
    (void)tokens;
}

int main() {
    const char* env = std::getenv("TEKOM_BENCH_MODEL");
    const std::string path = env && env[0] ? env : kDefaultModelPath;
    std::ifstream probe(path, std::ios::binary);
    if (!probe.good()) {
        std::printf("bench_model: model file not found (%s) — skipping\n", path.c_str());
        std::printf("  set TEKOM_BENCH_MODEL=/path/to/model.gguf to point at a model\n");
        return 0;
    }
    probe.close();

    if (!enough_memory_to_load_model()) {
        std::printf("bench_model: available memory under the 10%% floor — skipping\n");
        return 0;
    }

    std::printf("bench_model: %s\n", path.c_str());
    std::printf("  prompt: \"%s\"\n", kPrompt);
    std::printf("  %d decode steps/iter x %d iters (median)\n\n", kDecodeSteps, kIterations);
    std::printf("%-9s  %-10s  %-10s  %-10s  %-9s  %s\n", "backend", "prefill_ms",
                "decode_ms", "decode_tok/s", "ms/tok", "continuation");
    std::printf("---------  ----------  ----------  ------------  ---------  ---------\n");

    try {
        CpuBackend cpu;
        bench_leg("cpu", &cpu, cpu.allocator(), path, kPrompt);
#ifdef HAVE_METAL
        if (MetalBackend::is_available()) {
            MetalBackend metal;
            bench_leg("metal", &metal, metal.allocator(), path, kPrompt);
        }
#endif
    } catch (const std::exception& e) {
        std::printf("bench_model: %s\n", e.what());
        return 1;
    }

    std::printf("(median of %d iterations; mileage is wall-clock over prefill + %d greedy tokens)\n",
                kIterations, kDecodeSteps);
    return 0;
}
