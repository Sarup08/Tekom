#pragma once

#include <cstdint>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "tekom/runtime/transformer_executor.h"

namespace tekom {

class llama_context;
class llama_sampler;
struct llama_token_data;

/**
 * @brief MTP speculative-decoding round driver (qwen4, ADR 0012).
 *
 * One round for ONE single-stream sequence (the QSA kpool cell↔position
 * mapping is single-stream — ADR 0009 — so every forward here is one slot):
 *
 *   1. t0 = sampler.sample() — the token at `pos` (the sampler holds its
 *      distribution); committed to the output before any drafting. An EOG t0
 *      ends the round immediately (nothing decoded, nothing to roll back).
 *   2. Draft: up to n_draft_max recursive MTP steps (execute_mtp). Step i
 *      processes (token @ pos+i, h = the previous step's t_h_nextn; step 0's
 *      h = the slot's pending trunk h). Draft sampling: argmax at temp ≤ 0;
 *      at temp > 0 the target's stochastic chain minus grammar/penalties,
 *      keeping each step's post-filter candidate distribution q.
 *   3. Verify: ONE trunk decode of [t0 @ pos, d_0 @ pos+1, ..., d_{K-1}].
 *      Row i's logits predict the token at pos+i+1, i.e. they verify d_i.
 *   4. Accept: temp ≤ 0 → sample-and-match (the target chain samples row i;
 *      d_i is accepted iff it equals the sample). temp > 0 → rejection
 *      sampling: accept d_i with prob min(1, p/q), else draw from
 *      norm(max(0, p−q)) over the target's post-filter candidates (draws come
 *      from the target sampler's RNG — upstream parity). The first mismatch
 *      commits the corrected/residual token and ends the loop; all-accepted
 *      commits a bonus token sampled from the last row. An EOG commit ends
 *      the request (no drafts are accepted after EOG; a trailing EOG is
 *      itself accepted — upstream semantics).
 *   5. Catch-up: execute_mtp over the COMMITTED rows [t0, d_0..d_{j-1}] with
 *      h = [pending, verify_h row 0, ..., verify_h row j-1] — the MTP
 *      block's KV/kpool then hold target-h values at exactly the committed
 *      positions (the draft loop's draft-h cells are truncated away first).
 *   6. Rollback (partial acceptance only): the trunk SSM/PLE state is
 *      restored from a pre-verify snapshot; the trunk QSA kpools truncate to
 *      the committed cell count (verify's cells for committed positions are
 *      exact and stay); the MTP kpool truncates to `pos`; the KV block table
 *      holes + frees positions pos+j+1..pos+K.
 *
 * The caller owns the per-request state (position, sampler, generated
 * tokens); the driver is stateless between rounds. Output is invariant to
 * speculation: with any acceptance pattern the committed token sequence
 * equals what the plain autoregressive loop produces under the same sampler
 * state (greedy: exact; stochastic: the rejection scheme preserves the
 * target distribution exactly).
 */
class MtpSpecDecoder {
public:
    // The context supplies the executor (MTP forward + state snapshots), the
    // KV view (rollback) and decode() (the verify pass, with its seq stats).
    explicit MtpSpecDecoder(llama_context& ctx, int32_t n_draft_max = 3);

    struct RoundResult {
        std::vector<uint32_t> tokens;  // committed this round: t0 (when freshly
                                       // sampled) + accepted drafts + corrected/bonus
        int32_t n_accepted = 0;        // accepted draft tokens (j)
        int32_t next_pos = 0;          // position of the next round's t0 (= pos + j + 1)
        // The next round's t0: the corrected/residual/bonus token just
        // sampled (committed + accepted HERE, processed in the next round's
        // row 0). Feed it back via run_round's carry_in — never re-sample it
        // (that duplicates the token; the greedy invariance test caught it).
        uint32_t carry = kMtpNoCarry;
        bool eos = false;              // last committed token is EOG/0 → finish the request
        bool spec_used = false;        // false = degenerated to a plain single-token step
    };

    // run_round's carry_in sentinel: no token carried (the round samples its
    // own t0 from the sampler state).
    static constexpr uint32_t kMtpNoCarry = UINT32_MAX;

    /**
     * @brief Run one draft→verify→accept→catch-up round.
     * @param sampler The request's target sampler. On exit it holds the
     *        distribution for `next_pos` and every token committed this
     *        round went through accept() exactly once (penalty/grammar
     *        state advanced once per token).
     * @param slot KV slot (= batch seq_id) of the single stream.
     * @param pos Position of the round's t0.
     * @param budget Tokens the request may still generate; the round caps
     *        its draft count so the worst case never overshoots.
     * @param eos The request's end-of-generation token (0 = unknown; token 0
     *        is always treated as EOG).
     * @param carry_in The previous round's corrected/bonus token (kMtpNoCarry
     *        = none): taken as this round's t0 WITHOUT sampling or accepting
     *        (the previous round committed both).
     */
    RoundResult run_round(llama_sampler& sampler, int32_t slot, int32_t pos,
                          int32_t budget, uint32_t eos,
                          uint32_t carry_in = kMtpNoCarry);

private:
    llama_context& ctx_;
    int32_t n_draft_max_;
};

// ── DFlash2 candidate-lattice walk (block-diffusion drafting) ────────────
// One proposal distribution over the top-k candidate lattice of a block
// position: the candidate id, its raw transition score, and its post-softmax
// probability (the rejection-sampling q support).
struct DFlash2DraftQ {
    uint32_t id;
    float score;
    float prob;
};

struct DFlash2WalkOut {
    std::vector<uint32_t> tokens;               // drafted tokens (empty when discarded)
    std::vector<std::vector<DFlash2DraftQ>> q;  // per-position proposals (sample mode)
    bool discarded = false;                     // drafted fewer than n_min → throw away
};

/**
 * @brief Markov walk over a packed DFlash2 selector lattice.
 *
 * `lattice` holds n_rows packed rows of width top_k + top_k*top_k (what
 * TransformerExecutor::execute_dflash2_block fills): row 0 is the anchor (never
 * read); row t ≥ 1 starts with the top_k candidate ids as floats, followed by
 * the top_k×top_k transition scores PREDECESSOR-MAJOR — the score for
 * (predecessor candidate a, candidate b) sits at row + top_k + a*top_k + b.
 *
 * The walk starts at predecessor index 0 (the anchor) and steps through
 * positions 1..n_rows-1: read the score slice of the current predecessor, take
 * its argmax (greedy — softmax at temp 1 is order-isomorphic to argmax), or in
 * sample mode draw from softmax(scores/temp) with `rng` (the caller reseeds per
 * request; upstream mixes the seed with 0x85ebca6b). tekom's lattice order is
 * deterministic (top-k sorted by score), so the packed order is walked
 * directly — upstream sorts candidates by id only to stabilize ggml_top_k's
 * unspecified ordering. A position whose max probability < p_min ends the walk;
 * a draft shorter than n_min is discarded entirely (upstream semantics).
 *
 * @param lattice Packed rows (n_rows × (top_k + top_k*top_k) floats)
 * @param n_rows  Block rows including the anchor row 0
 * @param top_k   Candidates per position (selector_top_k)
 * @param temp    Sampling temperature (sample mode; greedy passes 1.0)
 * @param sample  false = greedy argmax, true = softmax draw + q output
 * @param rng     Draw source (sample mode)
 * @param p_min   Early-stop threshold on the top probability (0 = never)
 * @param n_min   Minimum draft length before the walk result is kept
 */
DFlash2WalkOut dflash2_walk(const float* lattice, int64_t n_rows, int64_t top_k,
                            float temp, bool sample, std::mt19937& rng,
                            float p_min, int64_t n_min);

// ── Shared acceptance decision (one draft row) ─────────────────────────
// Used by BOTH round drivers: MTP (ADR 0012) and DFlash2 (ADR 0013). The
// proposal q is the draft-side candidate distribution (MTP: the target's
// stochastic chain minus grammar/penalties; DFlash2: the lattice walk's
// per-position top-k); p_cand is the target's post-filter candidates for the
// row (sampler.candidates() after sample()).

struct SpecAcceptOut {
    uint32_t commit;  // token to commit: the draft (when accepted) or the
                      // corrected/residual draw
    bool accepted;    // whether the draft passed acceptance
};

/**
 * @brief Acceptance decision for one draft row (upstream parity:
 * common_sampler_sample_and_accept_n[_rejection]).
 *
 * temp ≤ 0 → sample-and-match: accept the draft iff the target chain sampled
 * it (commit = the target's own sample either way). temp > 0 → rejection
 * sampling: accept with prob min(1, p/q), else draw from norm(max(0, p−q))
 * over the target's post-filter candidates (tokens outside q's support keep
 * all of p); an empty residual (degenerate) keeps the target's own sample.
 * `uniform` supplies [0,1) draws from the request's RNG (upstream parity:
 * the target sampler's uniform01); it is never called in greedy mode nor
 * when p ≥ q.
 */
SpecAcceptOut spec_accept_row(const std::vector<llama_token_data>& p_cand,
                              uint32_t s_i,
                              const std::vector<llama_token_data>& q,
                              uint32_t draft_id, float temp,
                              const std::function<float()>& uniform);

// ── DFlash2 drafter: the second model (ADR 0013) ───────────────────────

/**
 * @brief DFlash2 drafter: the block-diffusion draft model with its own
 * executor + KV cache, borrowing the target's token_embd/LM-head (upstream's
 * ctx_other equivalent — the drafter GGUF ships neither). Draft-KV positions
 * mirror the target's: injected target features land at the target positions
 * (the context hook after every inkling forward), block rows at the
 * consecutive positions after them. NO draft-side rollback exists by design
 * (upstream's accept() is a noop: rejected rows are mask-invisible — the
 * window reads only < pos0 and block-local reads its own freshly-stored rows
 * — and are overwritten by the next block/injection before any read).
 *
 * Phase-3 ceilings, enforced loud at construction: inkling2 target only (the
 * hidden-state export IS the inkling capture), draft vocab == target vocab
 * (draft ids index the BORROWED embedding table), fusion width ==
 * target_layer_ids.size() × target n_embd, and target_layer_ids must span
 * [0..n_logical] with the final id (the post-loop hidden) included. The
 * backend is the process-lifetime factory singleton — the same device as the
 * target's by construction (the borrowed FP32 views are device-local).
 */
class DFlash2Drafter {
public:
    // n_slots mirrors the TARGET's slot count: the context injects every
    // single-stream forward at that batch's slot, so the drafter's private
    // KV view must have an entry per target slot (lazy pool — unused slots
    // cost nothing).
    DFlash2Drafter(TransformerExecutor& target, const std::string& draft_model_path,
                   IBackend* backend, int32_t ctx_size, int32_t n_slots = 1);

    /**
     * @brief One injection pass: fused target features [n_rows, n_embd_inp]
     * (the captured hidden states in target_layer_ids order) → draft K/V at
     * `positions`. No attention/FFN runs — the drafter's context memory is
     * purely injected target features.
     */
    void inject(const float* features, int64_t n_rows, int32_t slot,
                const int32_t* positions);

    /**
     * @brief One block forward: [id_last, mask×(n-1)] tokens at `positions`
     * (consecutive; non-causal in-block + SWA window over the committed
     * context) → logits [n, n_vocab] + the packed selector lattice (n ×
     * lattice_row_width() floats into `lattice_out`; row 0 = the zero
     * anchor). Walk it with dflash2_walk().
     */
    Tensor block(const std::vector<uint32_t>& tokens, int32_t slot,
                 const std::vector<int32_t>& positions, float* lattice_out);

    const ModelGraph& graph() const { return graph_; }
    const DFlash2Spec& spec() const { return graph_.dflash2; }
    int64_t lattice_row_width() const {
        const int64_t k = graph_.dflash2.selector_top_k;
        return k + k * k;
    }

    /// Reset one slot's (or the whole) draft KV — the context calls these on
    /// slot release / request start so a reused slot never drafts over a
    /// previous occupant's injected rows.
    void clear_slot(int32_t slot) { exec_->clear_kv_slot(slot); }
    void clear_kv() { exec_->clear_kv(); }

private:
    std::shared_ptr<llama_model> model_;
    ModelGraph graph_;
    std::unique_ptr<TransformerExecutor> exec_;
};

// ── DFlash2 round driver (block-diffusion drafting) ─────────────────────

/**
 * @brief DFlash2 two-model speculative round driver (ADR 0013).
 *
 * One round for ONE single-stream sequence, mirroring MtpSpecDecoder's
 * contract (same carry/accept/rollback semantics; the committed token
 * sequence is invariant to speculation under the same sampler state):
 *
 *   1. t0 = the carry or a fresh sample at `pos`. An EOG t0 ends the round.
 *   2. Draft: ONE block forward [t0 @ pos, mask×K @ pos+1..pos+K] over the
 *      drafter, then the Markov walk (dflash2_walk) over its selector
 *      lattice. The walk's RNG is the caller's per-request stream (seeded
 *      upstream-style: request seed ^ 0x85ebca6b; 0 = OS entropy).
 *   3. Verify: ONE trunk decode of [t0 @ pos, d_0..d_{K-1}]. The context's
 *      inject hook feeds every verify row's captured target features into
 *      the draft KV at the target's own positions — rejected rows included
 *      (upstream's process()), which is why there is NO catch-up step and
 *      NO draft-KV rollback: rejected rows are outside every later window
 *      and the next block overwrites its own positions before any read.
 *   4. Accept: the shared spec_accept_row — sample-and-match at temp ≤ 0,
 *      rejection min(1, p/q) with the walk's per-position top-k as q at
 *      temp > 0. First mismatch commits the corrected token; all-accepted
 *      commits a bonus from the last row.
 *   5. Rollback (partial acceptance only): the slot's inkling k/v/conv
 *      vectors (the paged view is a placeholder for inkling — MTP's
 *      kpool/SSM machinery does not apply).
 */
class DFlash2SpecDecoder {
public:
    explicit DFlash2SpecDecoder(llama_context& ctx, DFlash2Drafter& drafter);

    struct RoundResult {
        std::vector<uint32_t> tokens;  // committed this round: t0 (when freshly
                                       // sampled) + accepted drafts + corrected/bonus
        int32_t n_accepted = 0;        // accepted draft tokens (j)
        int32_t next_pos = 0;          // position of the next round's t0 (= pos + j + 1)
        // The next round's t0: the corrected/residual/bonus token just
        // committed (never re-sample it — same contract as MTP's carry).
        uint32_t carry = kNoCarry;
        bool eos = false;              // last committed token is EOG/0 → finish the request
        bool spec_used = false;        // false = degenerated to a plain single-token step
    };

    /// run_round's carry sentinel: no token carried (UINT32_MAX is never a
    /// token id — every vocab in the repo is far below it).
    static constexpr uint32_t kNoCarry = UINT32_MAX;

    /**
     * @brief Run one draft→verify→accept round.
     * @param sampler The request's target sampler. On exit it holds the
     *        distribution for `next_pos` and every committed token went
     *        through accept() exactly once.
     * @param slot KV slot (= batch seq_id) of the single stream.
     * @param pos Position of the round's t0.
     * @param budget Tokens the request may still generate; the round caps
     *        its draft count so the worst case never overshoots.
     * @param eos The request's end-of-generation token (0 = unknown).
     * @param carry_in The previous round's corrected/bonus token (kNoCarry
     *        = none): taken as this round's t0 WITHOUT sampling.
     * @param rng The request's draft-walk RNG (sample mode only).
     */
    RoundResult run_round(llama_sampler& sampler, int32_t slot, int32_t pos,
                          int32_t budget, uint32_t eos, uint32_t carry_in,
                          std::mt19937& rng);

private:
    llama_context& ctx_;
    DFlash2Drafter& drafter_;
};

} // namespace tekom
