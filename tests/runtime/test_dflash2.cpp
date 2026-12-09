// Coverage:
//   DFlash2 block-diffusion draft model (two-model speculative decoding):
//   builder spec from dflash.* metadata (variant gate, softcap placement,
//   n_vocab codebook fallback, unimplemented-head rejection), the host
//   Markov lattice walk (greedy/p_min/n_min/sample determinism), and the
//   dual-mode executor end-to-end on a synthetic model: injection decode
//   (fc → enc norm → per-layer K/V store) followed by a block decode whose
//   non-causal windowed attention reads the injected rows (context-visible
//   logits differ from the no-injection run) + lattice sanity.
//   The math bar is the phase-4 upstream oracle (a synthetic in-test
//   reference is self-consistent — the inkling lesson); this file pins the
//   wiring, the index arithmetic (ASan lane), and the walk semantics.
// Run: ctest --output-on-failure
#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>

#include "tekom/core/tensor.h"
#include "tekom/model/llama_context.h"
#include "tekom/model/llama_model.h"
#include "tekom/model/model_graph_builder.h"
#include "tekom/runtime/transformer_executor.h"
#include "tekom/runtime/speculative_decode.h"
#include "tekom/core/log.h"
#include "tekom/backend/cpu/cpu_backend.h"
#include "tekom/backend/cpu/cpu_allocator.h"
#include "tekom/test/test_common.h"

using namespace tekom;

namespace {

// ── Synthetic DFlash2 model (2 layers, tiny dims) ─────────────────────────
// n_embd=16, n_head=2, n_head_kv=1, head_dim=4 (q_dim=8, kv_dim=4), vocab=16,
// n_ff=8, block_size=4, conv kernel=2 group=4 (projected=16), selector
// rank=4 top_k=3, target_layer_ids={2,5,7,9} → fusion input 64 wide.
const int64_t kE = 16;
const int64_t kV = 16;
const int64_t kNL = 2;
const int64_t kH = 2;
const int64_t kHkv = 1;
const int64_t kHD = 4;
const int64_t kNff = 8;
const int64_t kBlock = 4;
const int64_t kRank = 4;
const int64_t kTopK = 3;
const int64_t kKernel = 2;
const int64_t kGroup = 4;
const int64_t kWindow = 8;  // ≥ block span so the whole injected context is visible
const float kEps = 1e-6f;
const float kSoftcap = 30.0f;

struct DflashOpts {
    bool softcap_post = true;   // selector caps the scores (real GGUF) vs the logits
    int32_t meta_n_vocab = 0;   // 0 → the builder falls back to the codebook width
    int64_t codebook_vocab = kV;
    bool with_selector = true;  // false → unimplemented-head rejection
    bool with_conv = true;
    bool with_embd_head = true; // false → no token_embd/output (the borrow test;
                                // rng consumption stays identical so every other
                                // weight is bit-identical to the full fixture)
};

std::shared_ptr<llama_model> make_dflash2_model(const DflashOpts& o = DflashOpts{}) {
    auto model = std::make_shared<llama_model>(llama_model_config{});
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-0.3f, 0.3f);
    auto rnd = [&](size_t n) {
        std::vector<float> v(n);
        for (auto& x : v) x = dist(rng);
        return v;
    };
    const int64_t q_dim = kH * kHD;
    const int64_t kv_dim = kHkv * kHD;
    const int64_t projected = 2 * kKernel * (kE / kGroup);
    const int64_t n_embd_inp = 4 * kE;  // 4 target layers

    if (o.with_embd_head) {
        model->set_weight_data("token_embd", {kE, o.codebook_vocab},
                               rnd(static_cast<size_t>(kE * o.codebook_vocab)));
        model->set_weight_data("output", {kE, o.codebook_vocab},
                               rnd(static_cast<size_t>(kE * o.codebook_vocab)));
    } else {
        // Consume the draws without storing them (rng alignment — see DflashOpts).
        rnd(static_cast<size_t>(kE * o.codebook_vocab));
        rnd(static_cast<size_t>(kE * o.codebook_vocab));
    }
    model->set_weight_data("token_embd_norm", {kE}, rnd(static_cast<size_t>(kE)));
    model->set_weight_data("enc.output_norm", {kE}, rnd(static_cast<size_t>(kE)));
    model->set_weight_data("output_norm", {kE}, rnd(static_cast<size_t>(kE)));
    model->set_weight_data("fc", {n_embd_inp, kE},
                           rnd(static_cast<size_t>(n_embd_inp * kE)));
    if (o.with_selector) {
        model->set_weight_data("selector_hidden", {kE, kRank},
                               rnd(static_cast<size_t>(kE * kRank)));
        // Codebooks: [rank, vocab] innermost-first — token t's row is t*rank.
        model->set_weight_data("selector_predecessor", {kRank, o.codebook_vocab},
                               rnd(static_cast<size_t>(kRank * o.codebook_vocab)));
        model->set_weight_data("selector_successor", {kRank, o.codebook_vocab},
                               rnd(static_cast<size_t>(kRank * o.codebook_vocab)));
    }
    for (int64_t i = 0; i < kNL; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        model->set_weight_data(p + "attn_norm", {kE}, rnd(static_cast<size_t>(kE)));
        model->set_weight_data(p + "attn_q", {kE, q_dim},
                               rnd(static_cast<size_t>(kE * q_dim)));
        model->set_weight_data(p + "attn_k", {kE, kv_dim},
                               rnd(static_cast<size_t>(kE * kv_dim)));
        model->set_weight_data(p + "attn_v", {kE, kv_dim},
                               rnd(static_cast<size_t>(kE * kv_dim)));
        model->set_weight_data(p + "attn_output", {q_dim, kE},
                               rnd(static_cast<size_t>(q_dim * kE)));
        model->set_weight_data(p + "attn_q_norm", {kHD}, rnd(static_cast<size_t>(kHD)));
        model->set_weight_data(p + "attn_k_norm", {kHD}, rnd(static_cast<size_t>(kHD)));
        model->set_weight_data(p + "ffn_norm", {kE}, rnd(static_cast<size_t>(kE)));
        model->set_weight_data(p + "ffn_gate", {kE, kNff},
                               rnd(static_cast<size_t>(kE * kNff)));
        model->set_weight_data(p + "ffn_up", {kE, kNff},
                               rnd(static_cast<size_t>(kE * kNff)));
        model->set_weight_data(p + "ffn_down", {kNff, kE},
                               rnd(static_cast<size_t>(kNff * kE)));
        if (o.with_conv) {
            model->set_weight_data(p + "attn_conv_base", {kE, kKernel, 2},
                                   rnd(static_cast<size_t>(kE * kKernel * 2)));
            model->set_weight_data(p + "attn_conv_proj", {kE, projected},
                                   rnd(static_cast<size_t>(kE * projected)));
            model->set_weight_data(p + "ffn_conv_base", {kE, kKernel, 2},
                                   rnd(static_cast<size_t>(kE * kKernel * 2)));
            model->set_weight_data(p + "ffn_conv_proj", {kE, projected},
                                   rnd(static_cast<size_t>(kE * projected)));
        }
    }

    llama_model_meta meta;
    meta.arch_id = llama_arch::DFLASH2;
    meta.architecture = "dflash";
    meta.n_vocab = o.meta_n_vocab;  // 0 exercises the codebook fallback
    meta.n_embd = kE;
    meta.n_layer = kNL;
    meta.n_head = kH;
    meta.n_head_kv = kHkv;
    meta.n_ff = kNff;
    meta.sliding_window = kWindow;
    meta.freq_base = 10000.0f;
    meta.norm_eps = kEps;
    meta.key_length = kHD;
    meta.value_length = kHD;
    meta.dflash_block_size = kBlock;
    meta.dflash_conv_kernel = kKernel;
    meta.dflash_conv_group = kGroup;
    meta.dflash_selector_rank = kRank;
    meta.dflash_selector_top_k = kTopK;
    meta.dflash_selector_softcap_post = o.softcap_post;
    meta.dflash_causal = false;
    meta.dflash_swa_pattern = {1, 1};
    meta.dflash_target_layers = {2, 5, 7, 9};
    meta.dflash_mask_token_id = 15;
    meta.final_logit_softcapping = kSoftcap;
    model->set_meta(meta);
    return model;
}

// A hand-built lattice for the walk tests: top_k=3, 4 rows (anchor + 3).
// Row t: [ids][scores, predecessor-major]. Greedy path by construction:
// pos1 reads a=0 → best b=1 (id 11); pos2 reads a=1 → best b=0 (id 20);
// pos3 reads a=0 → best b=2 (id 32).
std::vector<float> make_test_lattice() {
    const int64_t row_w = kTopK + kTopK * kTopK;  // 12
    std::vector<float> lat(static_cast<size_t>(4 * row_w), 0.0f);
    auto set_row = [&](int64_t t, const int32_t* ids, int64_t a, const float* s) {
        float* row = lat.data() + static_cast<size_t>(t * row_w);
        for (int64_t b = 0; b < kTopK; ++b) row[b] = static_cast<float>(ids[b]);
        for (int64_t b = 0; b < kTopK; ++b) {
            row[static_cast<size_t>(kTopK + a * kTopK + b)] = s[b];
        }
    };
    const int32_t ids1[3] = {10, 11, 12};
    const float s1[3] = {0.5f, 2.0f, 1.0f};
    set_row(1, ids1, 0, s1);
    const int32_t ids2[3] = {20, 21, 22};
    const float s2[3] = {3.0f, 0.1f, 0.2f};
    set_row(2, ids2, 1, s2);
    const int32_t ids3[3] = {30, 31, 32};
    const float s3[3] = {0.1f, 0.2f, 3.0f};
    set_row(3, ids3, 0, s3);
    return lat;
}

}  // namespace

// ── Builder spec ──────────────────────────────────────────────────────────

TEST(dflash2_builder_spec) {
    auto model = make_dflash2_model();
    ModelGraph graph = build_model_graph(*model);

    CHECK(graph.dflash2.active == true);
    CHECK(graph.dflash2.block_size == kBlock);
    CHECK(graph.dflash2.conv_kernel == kKernel);
    CHECK(graph.dflash2.conv_group == kGroup);
    CHECK(graph.dflash2.selector_rank == kRank);
    CHECK(graph.dflash2.selector_top_k == kTopK);
    CHECK(graph.dflash2.selector_softcap_post == true);
    CHECK(graph.dflash2.mask_token_id == 15);
    const std::vector<int32_t> want_tgt = {2, 5, 7, 9};
    CHECK(graph.dflash2.target_layer_ids == want_tgt);
    CHECK(graph.dflash2.n_embd_inp == 4 * kE);
    CHECK(graph.dflash2.logit_softcap == kSoftcap);
    // softcap lands on the lattice scores (post), NOT the logits.
    CHECK(graph.head.logit_softcap == 0.0f);
    // The draft GGUF has no vocab_size → the codebook width is the vocab.
    CHECK(graph.embed.n_vocab == kV);
    CHECK(graph.embed.embed_norm == NormKind::RMS);
    CHECK(graph.final_norm.kind == NormKind::RMS);
    CHECK(graph.layers.size() == static_cast<size_t>(kNL));
    for (const auto& layer : graph.layers) {
        CHECK(layer.attn.kind == AttentionSpec::Kind::Softmax);
        CHECK(layer.attn.causal == false);       // block-diffusion
        CHECK(layer.attn.window == kWindow);     // pattern all-1 → windowed
        CHECK(layer.attn.n_head == kH);
        CHECK(layer.attn.n_head_kv == kHkv);
        CHECK(layer.attn.head_dim == kHD);       // from the O tensor, not n_embd/n_head
        CHECK(layer.qk_norm.kind == NormKind::RMS);
        CHECK(layer.rope.kind == RopeSpec::Kind::RoPE);
        CHECK(layer.ffn.kind == FFNSpec::Kind::Dense);
        CHECK(layer.ffn.act == FFNSpec::Act::SwiGLU);
        CHECK(layer.ffn.n_ff == kNff);
        CHECK(layer.dflash_conv == true);
    }

    // Variant: softcap_post=false → the cap lands on the logits.
    DflashOpts o2;
    o2.softcap_post = false;
    CHECK(build_model_graph(*make_dflash2_model(o2)).head.logit_softcap == kSoftcap);

    // Variant: no selector tensors → loud rejection (unimplemented head).
    DflashOpts o3;
    o3.with_selector = false;
    bool threw = false;
    try {
        build_model_graph(*make_dflash2_model(o3));
    } catch (const std::exception&) {
        threw = true;
    }
    CHECK(threw == true);

    // Variant: no conv tensors → dflash_conv false on every layer.
    DflashOpts o4;
    o4.with_conv = false;
    ModelGraph g4 = build_model_graph(*make_dflash2_model(o4));
    CHECK(g4.layers[0].dflash_conv == false);
}

// ── Lattice walk (pure) ───────────────────────────────────────────────────

TEST(dflash2_walk_greedy) {
    const std::vector<float> lat = make_test_lattice();
    std::mt19937 rng(1);
    DFlash2WalkOut out = dflash2_walk(lat.data(), 4, kTopK, 1.0f, false, rng, 0.0f, 1);
    CHECK(out.discarded == false);
    const std::vector<uint32_t> want_tokens = {11u, 20u, 32u};
    CHECK(out.tokens == want_tokens);
    CHECK(out.q.empty());  // greedy emits no proposals
}

TEST(dflash2_walk_pmin_ndiscard) {
    const std::vector<float> lat = make_test_lattice();
    std::mt19937 rng(1);
    // pos 1's top prob ≈ 1/1.83 ≈ 0.55 < 0.9 → the walk stops immediately and
    // the empty draft is discarded (n_min=1).
    DFlash2WalkOut out = dflash2_walk(lat.data(), 4, kTopK, 1.0f, false, rng, 0.9f, 1);
    CHECK(out.discarded == true);
    CHECK(out.tokens.empty());
    // n_min beyond the walk length discards an otherwise good draft.
    DFlash2WalkOut out2 = dflash2_walk(lat.data(), 4, kTopK, 1.0f, false, rng, 0.0f, 5);
    CHECK(out2.discarded == true);
}

TEST(dflash2_walk_sample_deterministic) {
    const std::vector<float> lat = make_test_lattice();
    std::mt19937 rng_a(7), rng_b(7);
    DFlash2WalkOut a = dflash2_walk(lat.data(), 4, kTopK, 1.0f, true, rng_a, 0.0f, 1);
    DFlash2WalkOut b = dflash2_walk(lat.data(), 4, kTopK, 1.0f, true, rng_b, 0.0f, 1);
    CHECK(a.discarded == false);
    CHECK(a.tokens == b.tokens);
    CHECK(a.tokens.size() == 3);
    // One q row per position: 3 proposals, probabilities summing to 1, ids
    // drawn from that row's candidate set.
    CHECK(a.q.size() == 3);
    const int32_t row_ids[3][3] = {{10, 11, 12}, {20, 21, 22}, {30, 31, 32}};
    for (int64_t i = 0; i < 3; ++i) {
        CHECK(a.q[static_cast<size_t>(i)].size() == static_cast<size_t>(kTopK));
        float sum = 0.0f;
        for (const auto& e : a.q[static_cast<size_t>(i)]) {
            sum += e.prob;
            bool known = false;
            for (int64_t b = 0; b < kTopK; ++b) {
                if (e.id == static_cast<uint32_t>(row_ids[i][b])) known = true;
            }
            CHECK(known == true);
        }
        CHECK(std::fabs(sum - 1.0f) < 1e-4f);
    }
    // Every drawn token is its position's candidate.
    for (int64_t i = 0; i < 3; ++i) {
        bool known = false;
        for (int64_t b = 0; b < kTopK; ++b) {
            if (a.tokens[static_cast<size_t>(i)] == static_cast<uint32_t>(row_ids[i][b])) {
                known = true;
            }
        }
        CHECK(known == true);
    }
}

// ── Executor: injection + block decode end-to-end ─────────────────────────

TEST(dflash2_inject_block_smoke) {
    auto model = make_dflash2_model();
    ModelGraph graph = build_model_graph(*model);

    CpuBackend backend;
    auto allocator = std::make_shared<CpuMemoryAllocator>();
    TransformerExecutor executor(graph, 64, 16, &backend, allocator);
    executor.load_weights(*model);
    executor.init_kv_cache(64);

    const int64_t row_w = kTopK + kTopK * kTopK;

    // Block decode WITHOUT injection first (empty context): the attention runs
    // over the block rows only.
    const std::vector<uint32_t> block = {7, 15, 15, 15};  // id_last + mask×3
    const std::vector<int32_t> block_pos = {4, 5, 6, 7};
    std::vector<float> lat_a(static_cast<size_t>(kBlock * row_w), 0.0f);
    Tensor logits_a = executor.execute_dflash2_block(block, 0, block_pos, lat_a.data());
    CHECK(logits_a.shape().dims[0] == kBlock);
    CHECK(logits_a.shape().dims[1] == kV);

    // Injection: 4 rows of fused target features at positions 0..3.
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> dist(-0.3f, 0.3f);
    std::vector<float> features(static_cast<size_t>(4 * 4 * kE));
    for (auto& x : features) x = dist(rng);
    const std::vector<int32_t> inject_pos = {0, 1, 2, 3};
    executor.execute_dflash2_inject(features.data(), 4, 0, inject_pos.data());

    // Block decode WITH the injected context: same rows, same weights — the
    // attention now reads the injected K/V, so the logits must differ.
    std::vector<float> lat_b(static_cast<size_t>(kBlock * row_w), 0.0f);
    Tensor logits_b = executor.execute_dflash2_block(block, 0, block_pos, lat_b.data());
    const float* pa = static_cast<const float*>(logits_a.data_ptr());
    const float* pb = static_cast<const float*>(logits_b.data_ptr());
    bool finite = true, any_nonzero = false, differs = false;
    for (int64_t i = 0; i < kBlock * kV; ++i) {
        if (!std::isfinite(pb[i])) { finite = false; break; }
        if (pb[i] != 0.0f) any_nonzero = true;
        if (pa[i] != pb[i]) differs = true;
    }
    CHECK(finite == true);
    CHECK(any_nonzero == true);
    CHECK(differs == true);  // the injection reached the block attention

    // Lattice sanity: row 0 (anchor) is zeros; every later row holds distinct
    // in-range candidate ids and softcap-bounded scores; the greedy walk on
    // the lattice yields in-range tokens.
    bool row0_zero = true;
    for (int64_t i = 0; i < row_w; ++i) {
        if (lat_b[static_cast<size_t>(i)] != 0.0f) row0_zero = false;
    }
    CHECK(row0_zero == true);
    bool lattice_ok = true;
    for (int64_t t = 1; t < kBlock; ++t) {
        const float* row = lat_b.data() + static_cast<size_t>(t * row_w);
        for (int64_t b = 0; b < kTopK; ++b) {
            if (row[b] < 0.0f || row[b] >= static_cast<float>(kV)) lattice_ok = false;
            for (int64_t b2 = b + 1; b2 < kTopK; ++b2) {
                if (row[b] == row[b2]) lattice_ok = false;  // distinct candidates
            }
            for (int64_t a = 0; a < kTopK; ++a) {
                const float s = row[static_cast<size_t>(kTopK + a * kTopK + b)];
                if (!std::isfinite(s) || std::fabs(s) > kSoftcap + 1e-3f) lattice_ok = false;
            }
        }
    }
    CHECK(lattice_ok == true);
    std::mt19937 rng_w(5);
    DFlash2WalkOut walk = dflash2_walk(lat_b.data(), kBlock, kTopK, 1.0f, false, rng_w, 0.0f, 1);
    CHECK(walk.tokens.size() == static_cast<size_t>(kBlock - 1));
    for (uint32_t tok : walk.tokens) CHECK(tok < static_cast<uint32_t>(kV));

    executor.unload_weights();
}

// ── Borrowed embeddings/head (ADR 0013: the drafter GGUF ships neither —
//    upstream's ctx_other equivalent) ─────────────────────────────────────

TEST(dflash2_borrowed_embd_head) {
    // Donor: the full fixture. Borrower: the SAME model minus token_embd/output
    // (rng-aligned — every other weight is bit-identical). Without a donor the
    // borrower must fail loud; with set_borrowed_weights the inject+block
    // must produce bit-identical logits AND lattice to the donor's.
    auto model_full = make_dflash2_model();
    DflashOpts no_embd;
    no_embd.with_embd_head = false;
    auto model_borrow = make_dflash2_model(no_embd);

    const std::vector<uint32_t> block = {7, 15, 15, 15};
    const std::vector<int32_t> block_pos = {4, 5, 6, 7};
    const int64_t row_w = kTopK + kTopK * kTopK;

    CpuBackend backend_full, backend_borrow;
    auto alloc_full = std::make_shared<CpuMemoryAllocator>();
    auto alloc_borrow = std::make_shared<CpuMemoryAllocator>();
    TransformerExecutor donor(build_model_graph(*model_full), 64, 16, &backend_full, alloc_full);
    TransformerExecutor borrower(build_model_graph(*model_borrow), 64, 16, &backend_borrow, alloc_borrow);
    donor.load_weights(*model_full);
    borrower.load_weights(*model_borrow);
    donor.init_kv_cache(64);
    borrower.init_kv_cache(64);

    // No donor → loud failure (the real drafter GGUF has neither tensor).
    bool threw = false;
    try {
        std::vector<float> lat_x(static_cast<size_t>(kBlock * row_w), 0.0f);
        Tensor lx = borrower.execute_dflash2_block(block, 0, block_pos, lat_x.data());
    } catch (const std::exception&) { threw = true; }
    CHECK(threw == true);

    borrower.set_borrowed_weights(donor);

    // Same features → same injected context on both sides.
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> dist(-0.3f, 0.3f);
    std::vector<float> features(static_cast<size_t>(4 * 4 * kE));
    for (auto& x : features) x = dist(rng);
    const std::vector<int32_t> inject_pos = {0, 1, 2, 3};
    donor.execute_dflash2_inject(features.data(), 4, 0, inject_pos.data());
    borrower.execute_dflash2_inject(features.data(), 4, 0, inject_pos.data());

    std::vector<float> lat_f(static_cast<size_t>(kBlock * row_w), 0.0f);
    std::vector<float> lat_b(static_cast<size_t>(kBlock * row_w), 0.0f);
    Tensor lf = donor.execute_dflash2_block(block, 0, block_pos, lat_f.data());
    Tensor lb = borrower.execute_dflash2_block(block, 0, block_pos, lat_b.data());
    const float* pf = static_cast<const float*>(lf.data_ptr());
    const float* pb = static_cast<const float*>(lb.data_ptr());
    bool same = true;
    for (int64_t i = 0; i < kBlock * kV; ++i) {
        if (pf[i] != pb[i]) { same = false; break; }
    }
    for (int64_t i = 0; same && i < kBlock * row_w; ++i) {
        if (lat_f[static_cast<size_t>(i)] != lat_b[static_cast<size_t>(i)]) same = false;
    }
    CHECK(same == true);

    donor.unload_weights();
    borrower.unload_weights();
}

// ── spec_accept_row: the shared acceptance decision (MTP + DFlash2 rounds) ──

namespace {
llama_token_data spec_cand(uint32_t id, float p) { return llama_token_data{id, 0.0f, p}; }
} // namespace

TEST(spec_accept_greedy) {
    // temp ≤ 0 → sample-and-match; the draw source is never called.
    std::vector<llama_token_data> p{spec_cand(1, 0.9f), spec_cand(2, 0.1f)};
    std::vector<llama_token_data> q;
    int draws = 0;
    SpecAcceptOut a1 = spec_accept_row(p, 7, q, 7, 0.0f, [&draws] { ++draws; return 0.5f; });
    CHECK(a1.accepted == true);
    CHECK(a1.commit == 7);
    SpecAcceptOut a2 = spec_accept_row(p, 9, q, 7, 0.0f, [&draws] { ++draws; return 0.5f; });
    CHECK(a2.accepted == false);
    CHECK(a2.commit == 9);  // the corrected token
    CHECK(draws == 0);
}

TEST(spec_accept_rejection) {
    std::vector<llama_token_data> p{spec_cand(1, 0.9f), spec_cand(2, 0.1f)};
    std::vector<llama_token_data> q{spec_cand(1, 0.4f), spec_cand(3, 0.6f)};
    // draft 1: p=0.9 >= q=0.4 → accept WITHOUT a draw.
    SpecAcceptOut a1 = spec_accept_row(p, 2, q, 1, 0.8f, [] { return 0.99f; });
    CHECK(a1.accepted == true);
    CHECK(a1.commit == 1);
    // draft 3: p=0 (outside the target support) < q=0.6 → the draw 0.9 fails;
    // the residual keeps id1 (0.9-0.4=0.5) and id2 (0.1); u=0.5*0.6=0.3
    // lands on id1.
    int draws = 0;
    SpecAcceptOut a2 = spec_accept_row(p, 2, q, 3, 0.8f,
                                       [&draws] { return draws++ == 0 ? 0.9f : 0.5f; });
    CHECK(a2.accepted == false);
    CHECK(a2.commit == 1);
    CHECK(draws == 2);
}

TEST(spec_accept_boundary_degenerate) {
    std::vector<llama_token_data> p{spec_cand(5, 0.3f)};
    std::vector<llama_token_data> q{spec_cand(5, 0.6f)};
    // strict <: u == p/q (0.5) → reject; the residual is empty (0.3-0.6 < 0)
    // → keep the target's own sample.
    SpecAcceptOut b1 = spec_accept_row(p, 6, q, 5, 0.8f, [] { return 0.5f; });
    CHECK(b1.accepted == false);
    CHECK(b1.commit == 6);
    // u just under p/q → accept.
    SpecAcceptOut b2 = spec_accept_row(p, 6, q, 5, 0.8f, [] { return 0.49f; });
    CHECK(b2.accepted == true);
    CHECK(b2.commit == 5);
    // fully q-covered residual (sum == 0) → the target's own sample, rejected.
    SpecAcceptOut b3 = spec_accept_row(p, 8, q, 5, 0.8f, [] { return 0.99f; });
    CHECK(b3.accepted == false);
    CHECK(b3.commit == 8);
}

TEST_MAIN();