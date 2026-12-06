// Coverage:
//   qsa_lightning_scores + qsa_build_mask (QSA step 4) against a brute-force
//   host reference written from the qsa_selection.h contract, plus
//   hand-computed ground-truth pins for the tricky cases: the prefill
//   visibility ramp (no pools before the first block completes), top-k
//   saturation, the tie-to-lower-index rule, the incomplete tail, and the
//   causality invariant (a token never keeps a cell past its own).
//
// Run: ctest --output-on-failure -R qsa_selection
#include "tekom/test/test_common.h"
#include "tekom/runtime/qsa_selection.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

using namespace tekom;
using namespace tekom::test;

static const float NEG_INF = -std::numeric_limits<float>::infinity();

// ── scores ───────────────────────────────────────────────────────────────

TEST(qsa_scores_match_brute_force) {
    const int T = 3, H = 2, D = 4, P = 5;
    std::vector<float> q(static_cast<size_t>(T * H * D));
    std::vector<float> pooled(static_cast<size_t>(P * D));
    for (size_t i = 0; i < q.size(); ++i)
        q[i] = 0.37f * static_cast<float>((static_cast<int>(i) * 7) % 11 - 5);
    for (size_t i = 0; i < pooled.size(); ++i)
        pooled[i] = 0.61f * static_cast<float>((static_cast<int>(i) * 5) % 13 - 6);

    // Brute force straight from the contract: Σ_h relu(dot)·(1/sqrt(D)).
    const float w = 1.0f / std::sqrt(static_cast<float>(D));
    std::vector<float> want(static_cast<size_t>(P * T), 0.0f);
    for (int p = 0; p < P; ++p)
        for (int t = 0; t < T; ++t) {
            float acc = 0.0f;
            for (int h = 0; h < H; ++h) {
                float dot = 0.0f;
                for (int d = 0; d < D; ++d)
                    dot += q[static_cast<size_t>((t * H + h) * D + d)] *
                           pooled[static_cast<size_t>(p * D + d)];
                acc += std::max(dot, 0.0f) * w;
            }
            want[static_cast<size_t>(p * T + t)] = acc;
        }

    std::vector<float> got(static_cast<size_t>(P * T), 0.0f);
    qsa_lightning_scores(q.data(), pooled.data(), T, H, D, P, got.data());
    for (size_t i = 0; i < got.size(); ++i) {
        const float err = std::fabs(got[i] - want[i]);
        REQUIRE(err < 1e-6f);
    }
    // relu-then-sum: a q head with an all-negative dot must not subtract —
    // every score is >= 0.
    for (size_t i = 0; i < got.size(); ++i) REQUIRE(got[i] >= 0.0f);
}

// ── mask: brute-force comparator (contract transcription) ────────────────

static std::vector<float> brute_mask(int64_t first_cell, int T, int n_kv, int kpool,
                                     int top_k, int n_pool,
                                     const std::vector<float>& scores) {
    std::vector<float> m(static_cast<size_t>(T) * static_cast<size_t>(n_kv), NEG_INF);
    for (int t = 0; t < T; ++t) {
        const int64_t cell = first_cell + t;
        const int64_t vis = std::min((cell + 1) / kpool, static_cast<int64_t>(n_pool));
        const int64_t n_top = std::min(vis, static_cast<int64_t>(top_k / kpool));
        std::vector<int> idx(static_cast<size_t>(vis));
        for (int p = 0; p < vis; ++p) idx[static_cast<size_t>(p)] = p;
        std::sort(idx.begin(), idx.end(), [&](int a, int b) {
            const float sa = scores[static_cast<size_t>(a) * T + t];
            const float sb = scores[static_cast<size_t>(b) * T + t];
            if (sa != sb) return sa > sb;
            return a < b;
        });
        for (int i = 0; i < n_top; ++i) {
            const int64_t p = idx[static_cast<size_t>(i)];
            for (int k = 0; k < kpool; ++k) {
                const int64_t c = p * kpool + k;
                if (c < n_kv) m[static_cast<size_t>(t) * n_kv + c] = 0.0f;
            }
        }
        for (int64_t c = vis * kpool; c <= cell && c < n_kv; ++c)
            m[static_cast<size_t>(t) * n_kv + c] = 0.0f;
    }
    return m;
}

static void check_mask_eq(const char* name, const std::vector<float>& got,
                          const std::vector<float>& want) {
    REQUIRE(got.size() == want.size());
    for (size_t i = 0; i < got.size(); ++i) {
        const bool same = (std::isinf(got[i]) && std::isinf(want[i])) ?
            (got[i] < 0.0f) == (want[i] < 0.0f) : got[i] == want[i];
        if (!same) {
            std::cout << "  " << name << ": mismatch at " << i << " got=" << got[i]
                      << " want=" << want[i] << std::endl;
        }
        REQUIRE(same);
    }
    std::cout << "  " << name << ": OK" << std::endl;
}

// ── mask: hand-computed ground truth ─────────────────────────────────────

// kpool=2, top_k=2 (n_top <= 1), 4-token prefill from cell 0:
//   t0 (cell0): no complete pool -> tail {0}
//   t1 (cell1): pool0 complete, n_top=1 -> {0,1}, tail empty
//   t2 (cell2): pool0 -> {0,1} + tail {2}
//   t3 (cell3): pools 0,1 complete; s1 > s0 -> pool1 {2,3}
TEST(qsa_mask_hand_computed_ramp) {
    const int T = 4, n_kv = 4, kpool = 2, top_k = 2, n_pool = 2;
    std::vector<float> scores(static_cast<size_t>(n_pool * T), 1.0f);
    scores[static_cast<size_t>(1 * T + 3)] = 9.0f;  // pool 1 wins at t3

    std::vector<float> got(static_cast<size_t>(T * n_kv));
    qsa_build_mask(0, T, n_kv, kpool, top_k, n_pool, scores.data(), got.data());

    const std::vector<float> want = {
        /* t0 */ 0.0f, NEG_INF, NEG_INF, NEG_INF,
        /* t1 */ 0.0f, 0.0f,    NEG_INF, NEG_INF,
        /* t2 */ 0.0f, 0.0f,    0.0f,    NEG_INF,
        /* t3 */ NEG_INF, NEG_INF, 0.0f, 0.0f,
    };
    check_mask_eq("ramp", got, want);
}

// Saturation + tie-to-lower-index + tail: kpool=2, first_cell=6, T=1,
// top_k=4 (n_top <= 2), 3 pools with scores p0=1, p1=5, p2=1 (tie p0/p2):
//   cell 6 -> vis=3, pick p1 {2,3} + p0 {0,1} (tie broken downward),
//   tail {6} -> keep {0,1,2,3,6}, drop {4,5}.
TEST(qsa_mask_hand_computed_topk_tie) {
    const int T = 1, n_kv = 8, kpool = 2, top_k = 4, n_pool = 3;
    std::vector<float> scores(static_cast<size_t>(n_pool * T), 0.0f);
    scores[0] = 1.0f;  // p0
    scores[1] = 5.0f;  // p1
    scores[2] = 1.0f;  // p2 (ties p0 -> lower index wins)

    std::vector<float> got(static_cast<size_t>(T * n_kv));
    qsa_build_mask(6, T, n_kv, kpool, top_k, n_pool, scores.data(), got.data());

    const std::vector<float> want = {
        0.0f, 0.0f, 0.0f, 0.0f, NEG_INF, NEG_INF, 0.0f, NEG_INF,
    };
    check_mask_eq("topk-tie", got, want);
}

// ── mask: brute-force comparison over growing/decode shapes ──────────────

TEST(qsa_mask_matches_brute_force) {
    // Prefill ramp: 13 tokens from cell 0, 3 pools stored, top_k=8 (n_top<=2).
    {
        const int T = 13, n_kv = 16, kpool = 4, top_k = 8, n_pool = 3;
        std::vector<float> scores(static_cast<size_t>(n_pool * T));
        for (size_t i = 0; i < scores.size(); ++i)
            scores[i] = 0.11f * static_cast<float>((static_cast<int>(i) * 13) % 17);
        std::vector<float> got(static_cast<size_t>(T * n_kv));
        qsa_build_mask(0, T, n_kv, kpool, top_k, n_pool, scores.data(), got.data());
        check_mask_eq("prefill ramp", got, brute_mask(0, T, n_kv, kpool, top_k, n_pool, scores));

        // Causality invariant: token t keeps no cell past its own.
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < n_kv; ++c)
                if (got[static_cast<size_t>(t * n_kv + c)] == 0.0f)
                    REQUIRE(c <= t);
    }
    // Mid-sequence chunk: 5 tokens starting at cell 100 (decode-ish), the
    // n_pool cap binding for early tokens is impossible here — but the
    // visibility formula must count from the absolute cell.
    {
        const int T = 5, n_kv = 110, kpool = 4, top_k = 16, n_pool = 27;
        std::vector<float> scores(static_cast<size_t>(n_pool * T));
        for (size_t i = 0; i < scores.size(); ++i)
            scores[i] = 0.29f * static_cast<float>((static_cast<int>(i) * 7) % 23);
        std::vector<float> got(static_cast<size_t>(T * n_kv));
        qsa_build_mask(100, T, n_kv, kpool, top_k, n_pool, scores.data(), got.data());
        check_mask_eq("chunk@100", got, brute_mask(100, T, n_kv, kpool, top_k, n_pool, scores));
    }
    // Decode: single token at cell 1000, 250 pools, top_k=2048 (n_top<=512).
    {
        const int T = 1, n_kv = 1001, kpool = 4, top_k = 2048, n_pool = 250;
        std::vector<float> scores(static_cast<size_t>(n_pool * T));
        for (int p = 0; p < n_pool; ++p) scores[p] = static_cast<float>((p * 37) % 101);
        std::vector<float> got(static_cast<size_t>(T * n_kv));
        qsa_build_mask(1000, T, n_kv, kpool, top_k, n_pool, scores.data(), got.data());
        check_mask_eq("decode@1000", got, brute_mask(1000, T, n_kv, kpool, top_k, n_pool, scores));
        // Exactly n_top pools' cells + the tail are kept.
        int kept = 0;
        for (int c = 0; c < n_kv; ++c)
            if (got[static_cast<size_t>(c)] == 0.0f) ++kept;
        const int vis = std::min((1000 + 1) / kpool, n_pool);
        REQUIRE(kept == std::min(vis, top_k / kpool) * kpool + ((1000 + 1) % kpool == 0 ? 0 : (1000 + 1) % kpool));
    }
}

// ── sel: gather selection (single-query decode) ───────────────────────────

// Brute-force comparator for qsa_build_sel — an independent transcription of
// the contract (the same independence rule as brute_mask): the kept set is
// the cells of the top min(visible, top_k/kpool) pools (ties → lower pool)
// plus the incomplete tail, ascending. scores is [n_pool, 1] (single query).
static std::vector<int32_t> brute_sel(int64_t first_cell, int n_kv, int kpool,
                                      int top_k, int n_pool,
                                      const std::vector<float>& scores) {
    std::vector<int32_t> kept;
    const int64_t cell = first_cell;
    const int64_t vis = std::min((cell + 1) / kpool, static_cast<int64_t>(n_pool));
    const int64_t n_top = std::min(vis, static_cast<int64_t>(top_k / kpool));
    std::vector<int> idx(static_cast<size_t>(vis));
    for (int p = 0; p < vis; ++p) idx[static_cast<size_t>(p)] = p;
    std::sort(idx.begin(), idx.end(), [&](int a, int b) {
        const float sa = scores[static_cast<size_t>(a)];
        const float sb = scores[static_cast<size_t>(b)];
        if (sa != sb) return sa > sb;
        return a < b;
    });
    for (int i = 0; i < n_top; ++i) {
        const int64_t p = idx[static_cast<size_t>(i)];
        for (int k = 0; k < kpool; ++k) {
            const int64_t c = p * kpool + k;
            if (c < n_kv) kept.push_back(static_cast<int32_t>(c));
        }
    }
    for (int64_t c = vis * kpool; c <= cell && c < n_kv; ++c)
        kept.push_back(static_cast<int32_t>(c));
    std::sort(kept.begin(), kept.end());
    return kept;
}

TEST(qsa_sel_matches_brute_force) {
    struct Case { int64_t first_cell, n_kv, kpool, top_k, n_pool; };
    const Case cases[] = {
        {0, 1, 2, 2, 0},     // first token: tail only, no pools
        {4, 5, 2, 2, 2},     // n_top=1 of 2 + tail — score ranking decides
        {12, 13, 4, 4, 3},   // n_top=1 of 3 — pruning live
        {7, 8, 3, 100, 2},   // top_k above context: every pool + tail
        {9, 10, 4, 8, 2},    // n_top=2 = all pools + tail
    };
    for (const Case& c : cases) {
        // Deterministic score pattern forcing non-trivial rankings.
        std::vector<float> scores(static_cast<size_t>(c.n_pool));
        for (int64_t p = 0; p < c.n_pool; ++p)
            scores[static_cast<size_t>(p)] =
                static_cast<float>((p * 37 + 11) % 7) - 3.0f;
        std::vector<int32_t> got;
        qsa_build_sel(c.first_cell, c.n_kv, c.kpool, c.top_k, c.n_pool,
                      c.n_pool > 0 ? scores.data() : nullptr, &got);
        const std::vector<int32_t> want =
            brute_sel(c.first_cell, c.n_kv, c.kpool, c.top_k, c.n_pool, scores);
        std::cout << "  sel cell=" << c.first_cell << " n_kv=" << c.n_kv
                  << " kpool=" << c.kpool << " top_k=" << c.top_k << ": kept "
                  << got.size() << "/" << c.n_kv << std::endl;
        REQUIRE(got == want);
        for (size_t i = 0; i < got.size(); ++i) {
            REQUIRE(got[i] >= 0);
            REQUIRE(got[i] < c.n_kv);
            if (i > 0) REQUIRE(got[i] > got[i - 1]);  // ascending, no duplicates
        }
    }
    std::cout << "  qsa_sel_matches_brute_force: OK" << std::endl;
}

TEST_MAIN();