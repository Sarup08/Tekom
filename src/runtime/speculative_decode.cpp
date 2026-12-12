// MTP speculative-decoding round driver (qwen4, ADR 0012). See the header
// for the round contract; the reference flow is llama.cpp's draft-mtp
// (common/speculative.cpp common_speculative_impl_draft_mtp) + the
// sample-and-match / rejection acceptance (common/sampling.cpp
// common_sampler_sample_and_accept_n[_rejection]).
#include "tekom/runtime/speculative_decode.h"

#include "tekom/runtime/transformer_executor.h"
#include "tekom/model/llama_context.h"
#include "tekom/model/model_graph_builder.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <random>
#include <utility>

namespace tekom {

namespace {
// Greedy mode (temp ≤ 0) has no proposal support; spec_accept_row never
// reads this (draft_q is only populated at temp > 0).
const std::vector<llama_token_data> kNoQ;
} // namespace

MtpSpecDecoder::MtpSpecDecoder(llama_context& ctx, int32_t n_draft_max)
    : ctx_(ctx), n_draft_max_(n_draft_max) {}

MtpSpecDecoder::RoundResult MtpSpecDecoder::run_round(
    llama_sampler& sampler, int32_t slot, int32_t pos, int32_t budget, uint32_t eos,
    uint32_t carry_in)
{
    RoundResult r;
    TransformerExecutor& exec = ctx_.executor();
    llama_kv_cache_view& kv = ctx_.kv_cache();
    const int64_t n_vocab = exec.graph().embed.n_vocab;
    const int64_t hc_dim = static_cast<int64_t>(exec.graph().qwen4.hc_count) *
                           exec.graph().embed.n_embd;
    const float temp = sampler.params().temperature;
    const auto is_eog = [eos](uint32_t t) { return t == 0 || t == eos; };

    // ── 1. t0: the token at `pos` — the previous round's carry (already
    //       committed AND accepted there — no re-sample, no re-accept) or a
    //       fresh sample. ──
    uint32_t t0;
    if (carry_in != kMtpNoCarry) {
        t0 = carry_in;
    } else {
        t0 = sampler.sample();
        r.tokens.push_back(t0);
        sampler.accept(t0);
    }
    r.next_pos = pos + 1;
    if (is_eog(t0)) { r.eos = true; return r; }  // nothing decoded; nothing to roll back

    // ── 2. Draft budget. Worst-case commits this round = 1 (t0) + K + 1
    //       (corrected/bonus) ≤ budget, so K ≤ budget - 2. ──
    const int32_t K = std::min(n_draft_max_, std::max<int32_t>(0, budget - 2));
    if (K == 0) {
        // Degenerated to a plain single-token step: decode() catches the MTP
        // state up itself (its single-token path), so this is bookkeeping only.
        llama_batch b = llama_batch::init(1, 1);
        b.add_token(t0, pos, slot, true);
        const Tensor logits = ctx_.decode(b);  // via the context: seq stats
        sampler.init(static_cast<const float*>(logits.data_ptr()),
                     static_cast<int32_t>(n_vocab));
        return r;  // tokens=[t0] (fresh) or [] (carry), next_pos=pos+1
    }

    // ── 3. Draft loop: K recursive MTP steps ──
    // Draft sampler: the target's stochastic chain minus grammar/penalties
    // (upstream: the draft chain is top-k only; the rejection formula holds
    // for ANY proposal q, and a q closer to p accepts more often). Grammar
    // violations in drafts are handled by the verify side: the target's
    // masked candidates give them p = 0 → rejected.
    std::unique_ptr<llama_sampler> draft_sampler;
    if (temp > 0.0f) {
        llama_sampling_params dp = sampler.params();
        dp.grammar.clear();
        dp.penalty_range = 0;
        dp.penalty_freq = 0.0f;
        dp.penalty_present = 0.0f;
        dp.dry_multiplier = 0;
        draft_sampler = std::make_unique<llama_sampler>(dp, nullptr);
    }

    // Step 0's h: the slot's pending trunk h (zeros when absent — a
    // sequence's first token pairs with an empty history). Copied locally:
    // the round's end overwrites the executor's per-slot entry.
    const std::vector<float> pending = exec.mtp_h_pending(slot);
    std::vector<uint32_t> drafts;
    std::vector<std::vector<llama_token_data>> draft_q;
    drafts.reserve(static_cast<size_t>(K));
    draft_q.reserve(static_cast<size_t>(K));

    uint32_t cur_tok = t0;
    int32_t cur_pos = pos;
    Tensor h_cur = exec.mtp_h_input(
        pending.size() == static_cast<size_t>(hc_dim) ? pending.data() : nullptr,
        pending.size() == static_cast<size_t>(hc_dim) ? 1 : 0);
    for (int32_t i = 0; i < K; ++i) {
        llama_batch b = llama_batch::init(1, 1);
        b.add_token(cur_tok, cur_pos, slot, true);
        Tensor logits, h_next;
        exec.execute_mtp(b, h_cur, logits, h_next);
        const float* row = static_cast<const float*>(logits.data_ptr());
        uint32_t d;
        if (temp <= 0.0f) {
            // Greedy draft: argmax of the raw MTP logits.
            d = 0;
            float best = -INFINITY;
            for (int64_t v = 0; v < n_vocab; ++v) {
                if (row[v] > best) { best = row[v]; d = static_cast<uint32_t>(v); }
            }
        } else {
            draft_sampler->init(row, static_cast<int32_t>(n_vocab));
            d = draft_sampler->sample();
            draft_q.push_back(draft_sampler->candidates());
        }
        drafts.push_back(d);
        cur_tok = d;
        ++cur_pos;
        h_cur = std::move(h_next);  // the recursion: this block's t_h_nextn
    }
    r.spec_used = true;

    // ── 4. Verify: ONE trunk decode of [t0 @ pos, d_0..d_{K-1}] ──
    // Snapshot the trunk's per-position state first: the pass pollutes the
    // SSM scan states / PLE conv windows for the rejected rows, and only a
    // snapshot undoes that (the QSA kpools truncate instead — step 6).
    const TransformerExecutor::SpecStateSnapshot trunk_snap = exec.snapshot_spec_state(slot);

    llama_batch vb = llama_batch::init(K + 1, 1);
    vb.add_token(t0, pos, slot, true);
    for (int32_t i = 0; i < K; ++i) vb.add_token(drafts[static_cast<size_t>(i)], pos + 1 + i, slot, true);
    // Via the context (not the raw executor): seq stats bookkeeping.
    const Tensor vlogits = ctx_.decode(vb);
    const float* vrows = static_cast<const float*>(vlogits.data_ptr());
    // The trunk's t_h_nextn rows for the verify batch [K+1, hc_dim] (a member
    // of the executor — untouched by execute_mtp, so valid through step 6).
    const float* vh = static_cast<const float*>(exec.mtp_h_rows().data_ptr());

    // ── 5. Accept ──
    // The decision itself is the shared spec_accept_row (the DFlash2 round
    // driver uses the same helper); the sampler bookkeeping stays here.
    int32_t j = 0;
    bool stopped = false;
    for (int32_t i = 0; i < K && !stopped; ++i) {
        sampler.init(vrows + static_cast<int64_t>(i) * n_vocab,
                     static_cast<int32_t>(n_vocab));
        const uint32_t s_i = sampler.sample();
        const SpecAcceptOut acc = spec_accept_row(
            sampler.candidates(), s_i,
            temp > 0.0f ? draft_q[static_cast<size_t>(i)] : kNoQ,
            drafts[static_cast<size_t>(i)], temp,
            [&sampler] { return sampler.uniform01(); });
        r.tokens.push_back(acc.commit);
        sampler.accept(acc.commit);
        r.carry = acc.commit;  // committed + accepted HERE; processed in the next round's row 0
        if (acc.accepted) ++j;
        if (is_eog(acc.commit)) { r.eos = true; stopped = true; }  // trailing EOG: accepted, then stop
        else if (!acc.accepted) stopped = true;  // mismatch → the corrected token ended the round
    }
    r.n_accepted = j;
    r.next_pos = pos + j + 1;

    // All K accepted (and not EOG-stopped): the bonus from the last row —
    // committed + accepted here, carried into the next round (never re-sampled).
    if (!stopped && j == K) {
        sampler.init(vrows + static_cast<int64_t>(K) * n_vocab,
                     static_cast<int32_t>(n_vocab));
        const uint32_t bonus = sampler.sample();
        r.tokens.push_back(bonus);
        sampler.accept(bonus);
        r.carry = bonus;
        if (is_eog(bonus)) r.eos = true;
    }

    // ── 6. Rollback ──
    if (j < K) {
        exec.restore_spec_state(trunk_snap);
        kv.rollback_from(slot, pos + j + 1);
        // The snapshot restore undoes EVERY verify fold — including the
        // COMMITTED rows' folds (positions pos..pos+j), which the next round
        // must see. (Real model: the missing committed folds diverged the
        // greedy tokens from position 11 on, 2026-12-12.) Replay the
        // committed prefix [t0@pos .. d_{j-1}@pos+j] through the trunk —
        // the same committed-prefix replay DFlash2SpecDecoder::run_round
        // does for inkling state. Deterministic: same tokens, positions and
        // entering state → same hidden states → same KV/kpool/hist writes
        // (idempotent overwrites). Truncate the pools to `pos` first so the
        // replay re-pushes the committed cells cleanly; a single-row replay
        // also runs decode()'s internal MTP catch-up, whose MTP cells the
        // truncate below discards before step 7 re-pushes. vh is re-fetched:
        // the replay reassigns mtp_h_rows_ (rows 0..j carry the same values;
        // the pointer may move).
        exec.spec_kpool_rollback(pos, pos);
        llama_batch rb = llama_batch::init(j + 1, 1);
        rb.add_token(t0, pos, slot, true);
        for (int32_t i = 0; i < j; ++i)
            rb.add_token(drafts[static_cast<size_t>(i)], pos + 1 + i, slot, true);
        ctx_.decode(rb);  // replay: logits discarded, state is the point
        vh = static_cast<const float*>(exec.mtp_h_rows().data_ptr());
    }
    // QSA kpools: the trunk's committed cells (verify computed them from the
    // correct `cur`) stay — truncate away the rejected positions'; the MTP
    // pool's draft-h cells are wrong for every position → truncate to `pos`
    // (step 7 re-pushes the committed rows with target-h values).
    exec.spec_kpool_rollback(pos + j + 1, pos);

    // ── 7. Catch-up: the MTP block over the COMMITTED rows ──
    // Row r pairs with the trunk h at pos+r-1: row 0 with the pending h,
    // rows ≥ 1 with verify_h row r-1. This rewrites the MTP KV at the
    // committed positions and re-pushes the MTP kpool cells.
    const int64_t rows = static_cast<int64_t>(j) + 1;
    std::vector<float> hbuf(static_cast<size_t>(rows) * static_cast<size_t>(hc_dim), 0.0f);
    if (pending.size() == static_cast<size_t>(hc_dim))
        std::memcpy(hbuf.data(), pending.data(),
                    static_cast<size_t>(hc_dim) * sizeof(float));
    for (int64_t rr = 1; rr < rows; ++rr) {
        const size_t dst_off = static_cast<size_t>(rr) * static_cast<size_t>(hc_dim);
        std::memcpy(hbuf.data() + dst_off,
                    vh + (dst_off - static_cast<size_t>(hc_dim)),
                    static_cast<size_t>(hc_dim) * sizeof(float));
    }
    llama_batch cb = llama_batch::init(static_cast<int32_t>(rows), 1);
    cb.add_token(t0, pos, slot, true);
    for (int32_t i = 0; i < j; ++i)
        cb.add_token(drafts[static_cast<size_t>(i)], pos + 1 + i, slot, true);
    Tensor mtp_logits, h_out;
    exec.execute_mtp(cb, exec.mtp_h_input(hbuf.data(), rows), mtp_logits, h_out);

    // The next round's pending h = the trunk h at the last committed position
    // (= verify_h row j; j ≤ K so min(j, K) == j — upstream accept()'s row).
    exec.set_mtp_h_pending(slot, std::vector<float>(
        vh + static_cast<int64_t>(j) * hc_dim,
        vh + static_cast<int64_t>(j + 1) * hc_dim));
    return r;
}

SpecAcceptOut spec_accept_row(const std::vector<llama_token_data>& p_cand,
                              uint32_t s_i,
                              const std::vector<llama_token_data>& q,
                              uint32_t draft_id, float temp,
                              const std::function<float()>& uniform) {
    if (temp <= 0.0f) {
        // Sample-and-match: a match commits the identical token; a mismatch
        // commits the target's corrected sample.
        return {s_i, s_i == draft_id};
    }
    // Rejection sampling: accept with prob min(1, p/q), else draw from
    // norm(max(0, p−q)) over the target's post-filter candidates.
    float p_x = 0.0f, q_x = 0.0f;
    for (const auto& c : p_cand) if (c.id == draft_id) { p_x = c.p; break; }
    for (const auto& c : q) if (c.id == draft_id) { q_x = c.p; break; }
    if (q_x > 0.0f && (p_x >= q_x || uniform() < p_x / q_x)) {
        return {draft_id, true};
    }
    // Residual: tokens outside q's support keep all of p.
    std::vector<std::pair<uint32_t, float>> resid;
    float sum = 0.0f;
    for (const auto& c : p_cand) {
        if (c.p <= 0.0f) continue;
        float qv = 0.0f;
        for (const auto& e : q) if (e.id == c.id) { qv = e.p; break; }
        const float rk = c.p - qv;
        if (rk > 0.0f) { resid.emplace_back(c.id, rk); sum += rk; }
    }
    if (sum > 0.0f) {
        float u = uniform() * sum;
        uint32_t commit = resid.back().first;
        for (const auto& e : resid) {
            u -= e.second;
            if (u <= 0.0f) { commit = e.first; break; }
        }
        return {commit, false};
    }
    // sum == 0 (degenerate) → keep the target's own sample.
    return {s_i, false};
}

// ── DFlash2 candidate-lattice walk ───────────────────────────────────────

DFlash2WalkOut dflash2_walk(const float* lattice, int64_t n_rows, int64_t top_k,
                            float temp, bool sample, std::mt19937& rng,
                            float p_min, int64_t n_min) {
    DFlash2WalkOut out;
    if (!lattice || top_k <= 0) return out;
    const int64_t row_w = top_k + top_k * top_k;
    int64_t predecessor = 0;  // position 1's predecessor is the anchor (index 0)
    for (int64_t i = 1; i < n_rows; ++i) {
        const float* row = lattice + static_cast<size_t>(i) * static_cast<size_t>(row_w);
        const float* scores = row + static_cast<size_t>(top_k) +
                              static_cast<size_t>(predecessor) * static_cast<size_t>(top_k);
        int64_t best = 0;
        for (int64_t b = 1; b < top_k; ++b) {
            if (scores[static_cast<size_t>(b)] > scores[static_cast<size_t>(best)]) best = b;
        }
        predecessor = best;
        if (p_min > 0.0f || sample) {
            // softmax over the predecessor's score slice (greedy keeps temp 1 —
            // upstream), checked at the argmax probability.
            std::vector<float> probs(static_cast<size_t>(top_k));
            float sum = 0.0f;
            for (int64_t b = 0; b < top_k; ++b) {
                probs[static_cast<size_t>(b)] = std::exp(
                    (scores[static_cast<size_t>(b)] - scores[static_cast<size_t>(best)]) / temp);
                sum += probs[static_cast<size_t>(b)];
            }
            if (1.0f / sum < p_min) break;
            for (int64_t b = 0; b < top_k; ++b) probs[static_cast<size_t>(b)] /= sum;
            if (sample) {
                // A round-off overshoot keeps the argmax (whose q > 0).
                double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
                int64_t drawn = best;
                for (int64_t b = 0; b < top_k; ++b) {
                    u -= static_cast<double>(probs[static_cast<size_t>(b)]);
                    if (u < 0.0) { drawn = b; break; }
                }
                predecessor = drawn;
                std::vector<DFlash2DraftQ> qrow;
                qrow.reserve(static_cast<size_t>(top_k));
                for (int64_t b = 0; b < top_k; ++b) {
                    qrow.push_back({static_cast<uint32_t>(row[static_cast<size_t>(b)]),
                                    scores[static_cast<size_t>(b)],
                                    probs[static_cast<size_t>(b)]});
                }
                out.q.push_back(std::move(qrow));
            }
        }
        out.tokens.push_back(static_cast<uint32_t>(row[static_cast<size_t>(predecessor)]));
    }
    if (static_cast<int64_t>(out.tokens.size()) < n_min) {
        out.tokens.clear();
        out.q.clear();
        out.discarded = true;
    }
    return out;
}

// ── DFlash2 drafter (ADR 0013) ─────────────────────────────────────────

DFlash2Drafter::DFlash2Drafter(TransformerExecutor& target, const std::string& draft_model_path,
                               IBackend* backend, int32_t ctx_size, int32_t n_slots) {
    llama_model_config cfg;
    cfg.model_path = draft_model_path;
    model_ = std::make_shared<llama_model>(cfg);
    model_->load();
    graph_ = build_model_graph(*model_);
    if (!graph_.dflash2.active) {
        throw std::runtime_error("DFlash2Drafter: draft model is not DFLASH2: " + draft_model_path);
    }

    // ── Target contract (phase-3 ceilings, loud) ──
    const ModelGraph& tgt = target.graph();
    if (!tgt.inkling.active) {
        throw std::runtime_error("DFlash2Drafter: inkling2 target required (the "
                                 "hidden-state export IS the inkling capture)");
    }
    const int64_t n_cap = static_cast<int64_t>(graph_.dflash2.target_layer_ids.size());
    if (graph_.dflash2.n_embd_inp != n_cap * tgt.embed.n_embd) {
        throw std::runtime_error("DFlash2Drafter: fusion width " +
                                 std::to_string(graph_.dflash2.n_embd_inp) + " != " +
                                 std::to_string(n_cap) + " target layers x " +
                                 std::to_string(tgt.embed.n_embd));
    }
    // The target's logical layer count (upstream n_slot = n_phys +
    // (n_passes-1)·core) is the highest valid capture id — the post-loop
    // final — and it must be among target_layer_ids (the injection needs it).
    const int64_t n_logical = static_cast<int64_t>(tgt.layers.size()) +
        (static_cast<int64_t>(tgt.inkling.n_passes) - 1) *
            static_cast<int64_t>(tgt.inkling.loop_end - tgt.inkling.loop_start);
    int32_t max_id = -1;
    for (int32_t id : graph_.dflash2.target_layer_ids) {
        if (id < 0 || id > n_logical) {
            throw std::runtime_error("DFlash2Drafter: target layer id " + std::to_string(id) +
                                     " out of range [0, " + std::to_string(n_logical) + "]");
        }
        max_id = std::max(max_id, id);
    }
    if (max_id != n_logical) {
        throw std::runtime_error("DFlash2Drafter: target_layer_ids must include the final id " +
                                 std::to_string(n_logical) + " (max given: " +
                                 std::to_string(max_id) + ")");
    }
    // Draft token ids index the BORROWED target embedding table. The draft
    // GGUF carries no vocab_size — its effective vocab is the selector
    // codebook width (unpadded space); compare against the target's
    // EFFECTIVE sampling width (inkling trims LM-head logits to
    // n_vocab_unpadded; the padded embedding width is not what drafts see).
    const int64_t tgt_vocab = tgt.embed.n_vocab_unpadded > 0
                                  ? tgt.embed.n_vocab_unpadded
                                  : tgt.embed.n_vocab;
    if (graph_.embed.n_vocab != tgt_vocab) {
        throw std::runtime_error("DFlash2Drafter: draft vocab " +
                                 std::to_string(graph_.embed.n_vocab) + " != target vocab " +
                                 std::to_string(tgt_vocab));
    }
    if (graph_.dflash2.mask_token_id < 0 ||
        static_cast<uint32_t>(graph_.dflash2.mask_token_id) >=
            static_cast<uint32_t>(graph_.embed.n_vocab)) {
        throw std::runtime_error("DFlash2Drafter: mask_token_id " +
                                 std::to_string(graph_.dflash2.mask_token_id) +
                                 " outside the borrowed vocab [0, " +
                                 std::to_string(graph_.embed.n_vocab) + ")");
    }

    // ── Executor: own weights + internal KV, borrowed embd/head ──
    IMemoryAllocator* backend_alloc = backend->allocator();
    if (!backend_alloc) {
        throw std::runtime_error("DFlash2Drafter: backend has no device allocator");
    }
    // Non-owning: the factory backend is a process-lifetime singleton (the
    // context uses the same pattern); the device matches the target's by
    // construction — the borrowed FP32 views are device-local.
    std::shared_ptr<IMemoryAllocator> alloc(backend_alloc, [](IMemoryAllocator*) {});
    exec_ = std::make_unique<TransformerExecutor>(graph_, ctx_size, 16, backend, alloc);
    exec_->load_weights(*model_);
    exec_->set_borrowed_weights(target);
    // n_slots mirrors the target's: injections and blocks arrive at the
    // target's slot ids (any admitted slot, incl. caller-pinned ones).
    exec_->init_kv_cache(ctx_size, "f32", n_slots);
    model_->free();  // release host copies after upload (the smoke pattern)

    // The context hook feeds every injection from the target's capture:
    // enable it with OUR layer ids (final id included — validated above).
    target.set_dflash2_capture(graph_.dflash2.target_layer_ids);
}

void DFlash2Drafter::inject(const float* features, int64_t n_rows, int32_t slot,
                            const int32_t* positions) {
    exec_->execute_dflash2_inject(features, n_rows, slot, positions);
}

Tensor DFlash2Drafter::block(const std::vector<uint32_t>& tokens, int32_t slot,
                             const std::vector<int32_t>& positions, float* lattice_out) {
    return exec_->execute_dflash2_block(tokens, slot, positions, lattice_out);
}

// ── DFlash2 round driver (ADR 0013) ───────────────────────────────────────

DFlash2SpecDecoder::DFlash2SpecDecoder(llama_context& ctx, DFlash2Drafter& drafter)
    : ctx_(ctx), drafter_(drafter) {}

DFlash2SpecDecoder::RoundResult DFlash2SpecDecoder::run_round(
    llama_sampler& sampler, int32_t slot, int32_t pos, int32_t budget, uint32_t eos,
    uint32_t carry_in, std::mt19937& rng)
{
    RoundResult r;
    TransformerExecutor& exec = ctx_.executor();
    // The sampler runs at the width the executor's logits actually are:
    // inkling trims to the unpadded (tokenizer) vocab.
    const int64_t n_vocab = exec.graph().embed.n_vocab_unpadded > 0
                                ? exec.graph().embed.n_vocab_unpadded
                                : exec.graph().embed.n_vocab;
    const float temp = sampler.params().temperature;
    const auto is_eog = [eos](uint32_t t) { return t == 0 || t == eos; };

    // ── 1. t0: the previous round's carry (already committed AND accepted
    //       there — no re-sample, no re-accept) or a fresh sample. ──
    uint32_t t0;
    if (carry_in != kNoCarry) {
        t0 = carry_in;
    } else {
        t0 = sampler.sample();
        r.tokens.push_back(t0);
        sampler.accept(t0);
    }
    r.next_pos = pos + 1;
    if (is_eog(t0)) { r.eos = true; return r; }  // nothing decoded; nothing to roll back

    // ── 2. Draft budget. Worst-case commits this round = 1 (t0) + K + 1
    //       (corrected/bonus) ≤ budget, so K ≤ budget - 2. ──
    const int32_t K = std::min(drafter_.spec().block_size - 1,
                               std::max<int32_t>(0, budget - 2));
    if (K == 0) {
        // Degenerated to a plain single-token step; the decode's inject hook
        // still feeds t0's target features to the draft KV.
        llama_batch b = llama_batch::init(1, 1);
        b.add_token(t0, pos, slot, true);
        const Tensor logits = ctx_.decode(b);  // via the context: seq stats + hook
        sampler.init(static_cast<const float*>(logits.data_ptr()),
                     static_cast<int32_t>(n_vocab));
        return r;  // tokens=[t0] (fresh) or [] (carry), next_pos=pos+1
    }

    // ── 3. Draft: ONE block forward [t0 @ pos, mask×K @ pos+1..pos+K], then
    //       the Markov walk over its selector lattice. t0's own target
    //       features are NOT needed here — the block embeds t0 via the
    //       borrowed table; the window (< pos) was fed by earlier injections. ──
    const DFlash2Spec& s2 = drafter_.spec();
    std::vector<uint32_t> block_tokens;
    std::vector<int32_t> block_pos;
    block_tokens.reserve(static_cast<size_t>(K) + 1);
    block_pos.reserve(static_cast<size_t>(K) + 1);
    block_tokens.push_back(t0);
    block_pos.push_back(pos);
    for (int32_t i = 1; i <= K; ++i) {
        block_tokens.push_back(static_cast<uint32_t>(s2.mask_token_id));
        block_pos.push_back(pos + i);
    }
    const int64_t top_k = s2.selector_top_k;
    std::vector<float> lattice(static_cast<size_t>(K + 1) *
                               static_cast<size_t>(drafter_.lattice_row_width()));
    drafter_.block(block_tokens, slot, block_pos, lattice.data());
    // p_min 0 / n_min 1: phase-3 constants (the upstream defaults) — no
    // early stop, and an empty walk degenerates to a plain step below.
    const DFlash2WalkOut walk = dflash2_walk(lattice.data(), K + 1, top_k,
                                             temp > 0.0f ? temp : 1.0f,
                                             temp > 0.0f, rng, 0.0f, 1);
    const int32_t Kd = static_cast<int32_t>(walk.tokens.size());
    if (Kd == 0) {
        llama_batch b = llama_batch::init(1, 1);
        b.add_token(t0, pos, slot, true);
        const Tensor logits = ctx_.decode(b);
        sampler.init(static_cast<const float*>(logits.data_ptr()),
                     static_cast<int32_t>(n_vocab));
        return r;
    }
    r.spec_used = true;

    // Rejection support: the walk's per-position top-k (sample mode only;
    // greedy acceptance is sample-and-match and ignores q). logit is unused
    // by spec_accept_row (it reads id + p only).
    std::vector<std::vector<llama_token_data>> qs;
    if (temp > 0.0f) {
        qs.reserve(walk.q.size());
        for (const auto& qrow : walk.q) {
            std::vector<llama_token_data> row;
            row.reserve(qrow.size());
            for (const auto& e : qrow) row.push_back({e.id, 0.0f, e.prob});
            qs.push_back(std::move(row));
        }
    }

    // ── 4. Verify: ONE trunk decode of [t0 @ pos, d_0..d_{Kd-1}] ──
    // Row i's logits predict the token at pos+i+1, i.e. they verify d_i.
    // The context's inject hook feeds every verify row's captured target
    // features into the draft KV (rejected rows included — upstream's
    // process()); snapshot the inkling conv tails + row counts first — the
    // pass appends a KV row and pushes the conv for EVERY one of its rows.
    const TransformerExecutor::InklingRollbackState snap = exec.snapshot_inkling_rollback(slot);
    llama_batch vb = llama_batch::init(Kd + 1, 1);
    vb.add_token(t0, pos, slot, true);
    for (int32_t i = 0; i < Kd; ++i) {
        vb.add_token(walk.tokens[static_cast<size_t>(i)], pos + 1 + i, slot, true);
    }
    const Tensor vlogits = ctx_.decode(vb);
    const float* vrows = static_cast<const float*>(vlogits.data_ptr());

    // ── 5. Accept (the shared spec_accept_row; sampler bookkeeping here) ──
    int32_t j = 0;
    bool stopped = false;
    for (int32_t i = 0; i < Kd && !stopped; ++i) {
        sampler.init(vrows + static_cast<int64_t>(i) * n_vocab,
                     static_cast<int32_t>(n_vocab));
        const uint32_t s_i = sampler.sample();
        const SpecAcceptOut acc = spec_accept_row(
            sampler.candidates(), s_i,
            temp > 0.0f ? qs[static_cast<size_t>(i)] : kNoQ,
            walk.tokens[static_cast<size_t>(i)], temp,
            [&sampler] { return sampler.uniform01(); });
        r.tokens.push_back(acc.commit);
        sampler.accept(acc.commit);
        r.carry = acc.commit;  // committed + accepted HERE; next round's row 0
        if (acc.accepted) ++j;
        if (is_eog(acc.commit)) { r.eos = true; stopped = true; }  // trailing EOG: accepted, then stop
        else if (!acc.accepted) stopped = true;  // mismatch → the corrected token ended the round
    }
    r.n_accepted = j;
    r.next_pos = pos + j + 1;

    // All accepted (and not EOG-stopped): the bonus from the last row —
    // committed + accepted here, carried into the next round.
    if (!stopped && j == Kd) {
        sampler.init(vrows + static_cast<int64_t>(Kd) * n_vocab,
                     static_cast<int32_t>(n_vocab));
        const uint32_t bonus = sampler.sample();
        r.tokens.push_back(bonus);
        sampler.accept(bonus);
        r.carry = bonus;
        if (is_eog(bonus)) r.eos = true;
    }

    // ── 6. Rollback (partial acceptance only) ──
    // Inkling's persistent state IS the per-slot KV/conv vectors, and the
    // verify pass appends a row + pushes the conv for EVERY one of its Kd+1
    // rows. Restoring the pre-verify snapshot alone would drop the rows the
    // round just committed (the first real-model run diverged from the
    // no-drafter baseline at exactly the second round), so the committed
    // prefix is replayed through the trunk afterwards: it rewrites k/v and
    // the conv tails at the committed positions and nothing else. The draft
    // KV needs no rollback: rows injected at rejected positions are ≥ the
    // next pos0 (outside every later window) and the next block overwrites
    // its own positions before any read.
    if (j < Kd) {
        exec.rollback_inkling_to(snap);
        llama_batch rb = llama_batch::init(j + 1, 1);
        rb.add_token(t0, pos, slot, true);
        for (int32_t i = 0; i < j; ++i) {
            rb.add_token(walk.tokens[static_cast<size_t>(i)], pos + 1 + i, slot, true);
        }
        ctx_.decode(rb);  // replay: logits discarded, state is the point
    }
    return r;
}

} // namespace tekom