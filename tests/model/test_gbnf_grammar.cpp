// Coverage:
//   grammar/gbnf.h | GBNF parser (JSON GBNF, escapes, classes, repeats,
//   grouping, error cases), NFA matcher (tokens spanning elements/rules,
//   repeats, eps alternatives, completion), llama_sampler grammar
//   integration (masking, EoG gating, deterministic constrained sequence)
// Run: ctest --output-on-failure
#include "tekom/grammar/gbnf.h"
#include "tekom/model/llama_context.h"

#include <cmath>
#include <iostream>
#include <string>
#include <vector>

#include "tekom/test/test_common.h"

using namespace tekom;

// ─── stub tokenizer (fixed id->text table; no model) ───────────────────────

struct stub_tokenizer : ITokenizer {
    std::vector<std::string> texts;
    int32_t eos = 0;

    std::vector<uint32_t> encode(const std::string&) const override { return {}; }
    std::string decode(const std::vector<uint32_t>& tokens) const override {
        return (tokens.empty() || tokens[0] >= texts.size()) ? "" : texts[tokens[0]];
    }
    std::string type() const override { return "stub"; }
    size_t vocab_size() const override { return texts.size(); }
    int32_t eos_token_id() const override { return eos; }
};

// Deterministic sampling params: temperature 0 + top_k = vocab-1 forces the
// logit sort (top_k >= vocab early-returns unsorted) so the pick is the
// argmax over the grammar-allowed set; top_p/min_p disabled.
llama_sampling_params constrained_params(int32_t vocab, const std::string& grammar) {
    llama_sampling_params p;
    p.temperature = 0.0f;
    p.top_k = vocab - 1;
    p.top_p = 1.0f;
    p.min_p = 0.0f;
    p.grammar = grammar;
    return p;
}

// ─── Group: parser ──────────────────────────────────────────────────────────

// The canonical JSON GBNF (llama.cpp grammars/json.gbnf, embedded verbatim —
// reference/ is gitignored so the file cannot be read at test time). It
// exercises: leading-| empty alternative (ws), escapes in literals and
// classes, escaped range endpoints (\x00-\x1F), [..]+ with {0,15}/{0,20},
// grouping with ?/* applied to a group, and a comment.
static const char* kJsonGbnf = R"GBNF(
root   ::= object
value  ::= object | array | string | number | ("true" | "false" | "null") ws

object ::=
  "{" ws (
            string ":" ws value
    ("," ws string ":" ws value)*
  )? "}" ws

array  ::=
  "[" ws (
            value
    ("," ws value)*
  )? "]" ws

string ::=
  "\"" (
    [^"\\\x7F\x00-\x1F] |
    "\\" (["\\bfnrt] | "u" [0-9a-fA-F]{4}) # escapes
  )* "\"" ws

number ::= ("-"? ([0-9] | [1-9] [0-9]{0,15})) ("." [0-9]+)? ([eE] [-+]? [0-9] [1-9]{0,15})? ws

ws ::= | " " | "\n" [ \t]{0,20}
)GBNF";

TEST(parse_json_gbnf) {
    auto g = gbnf::grammar::parse(kJsonGbnf);
    CHECK(g.n_rules() > 8);  // named rules + synthesized repeat/group rules

    // "{}" is the shortest valid JSON document: root -> object -> "{" ws? "}"
    auto s0 = g.initial();
    CHECK(!g.complete(s0));
    auto s1 = g.advance(s0, "{");
    CHECK(!s1.empty());
    auto s2 = g.advance(s1, "}");
    CHECK(!s2.empty());
    CHECK(g.complete(s2));
    // Trailing whitespace is still valid (object ends with ws); "x" is not.
    CHECK(g.accepts(s2, " "));
    CHECK(g.complete(g.advance(s2, " ")));
    CHECK(!g.accepts(s2, "x"));
}

TEST(parse_forward_reference) {
    auto g = gbnf::grammar::parse("a ::= \"x\"\nroot ::= a");
    auto s = g.initial();
    CHECK(g.accepts(s, "x"));
    CHECK(g.complete(g.advance(s, "x")));
}

TEST(parse_errors) {
    EXPECT_THROW(gbnf::grammar::parse("a ::= \"x\""), gbnf::error);  // no root
    EXPECT_THROW(gbnf::grammar::parse("root ::= \"a\" b"), gbnf::error);  // undefined ref
    EXPECT_THROW(gbnf::grammar::parse("root ::= \"a\\qb\""), gbnf::error);  // bad escape
    EXPECT_THROW(gbnf::grammar::parse("root ::= \"abc"), gbnf::error);  // unterminated literal
    EXPECT_THROW(gbnf::grammar::parse("root ::= [a-z"), gbnf::error);  // unterminated class
    EXPECT_THROW(gbnf::grammar::parse("root ::= [z-a]"), gbnf::error);  // reversed range
    EXPECT_THROW(gbnf::grammar::parse("root ::= []"), gbnf::error);  // empty class
    EXPECT_THROW(gbnf::grammar::parse("root ::= root \"a\""), gbnf::error);  // left recursion
    EXPECT_THROW(gbnf::grammar::parse("root ::= a\na ::= b\nb ::= a"), gbnf::error);  // mutual
    EXPECT_THROW(gbnf::grammar::parse("root ::= <[1]>"), gbnf::error);  // token element
    EXPECT_THROW(gbnf::grammar::parse("root ::= \"a\"{x}"), gbnf::error);  // bad repetition
    EXPECT_THROW(gbnf::grammar::parse("root ::= \"a\"{5,2}"), gbnf::error);  // min > max
    EXPECT_THROW(gbnf::grammar::parse("root ::= *"), gbnf::error);  // no preceding element
    EXPECT_THROW(gbnf::grammar::parse("root ::= \"a\" @"), gbnf::error);  // stray char
}

// ─── Group: engine (NFA matching) ───────────────────────────────────────────

TEST(engine_string_literal) {
    auto g = gbnf::grammar::parse("root ::= \"a\" \"b\" \"c\"");
    auto s0 = g.initial();
    CHECK(g.accepts(s0, "a"));
    CHECK(!g.accepts(s0, "z"));
    // A token may span several elements: "ab" consumes two literals.
    auto s1 = g.advance(s0, "ab");
    CHECK(!s1.empty());
    CHECK(g.accepts(s1, "c"));
    // And a single token may consume the whole rule.
    CHECK(g.accepts(s0, "abc"));
    CHECK(g.complete(g.advance(s0, "abc")));
    CHECK(!g.complete(s0));
    // A token may end mid-literal; the rest must follow.
    auto s2 = g.advance(s0, "a");
    CHECK(g.accepts(s2, "bc"));
    CHECK(!g.accepts(s2, "bd"));
}

TEST(engine_multibyte_and_escapes) {
    // "é" is U+00E9 (two UTF-8 bytes): literals and classes match codepoints.
    auto g = gbnf::grammar::parse("root ::= \"\xC3\xA9\" \"A\"");
    auto s0 = g.initial();
    CHECK(g.accepts(s0, "\xC3\xA9"));
    CHECK(!g.accepts(s0, "e"));
    auto s1 = g.advance(s0, "\xC3\xA9");
    CHECK(g.accepts(s1, "A"));
    CHECK(!g.accepts(s1, "a"));

    // \xHH escapes in literals.
    auto h = gbnf::grammar::parse("root ::= \"\\x41\"");
    auto h0 = h.initial();
    CHECK(h.accepts(h0, "A"));
    CHECK(!h.accepts(h0, "B"));
}

TEST(engine_char_classes) {
    auto g = gbnf::grammar::parse("root ::= [a-z] [0-9]+");
    auto s0 = g.initial();
    CHECK(g.accepts(s0, "x"));
    CHECK(!g.accepts(s0, "X"));
    auto s1 = g.advance(s0, "x");
    CHECK(g.accepts(s1, "42"));  // a token spanning the class and its repeat
    CHECK(!g.accepts(s1, "4a"));
    CHECK(g.complete(g.advance(s1, "42")));

    // Negation.
    auto n = gbnf::grammar::parse("root ::= [^0-9]");
    auto n0 = n.initial();
    CHECK(n.accepts(n0, "a"));
    CHECK(!n.accepts(n0, "5"));

    // '.' matches any codepoint, including multi-byte.
    auto d = gbnf::grammar::parse("root ::= . .");
    auto d0 = d.initial();
    CHECK(d.accepts(d0, "a"));
    auto d1 = d.advance(d0, "\xC3\xA9");
    CHECK(!d1.empty());
    CHECK(d.accepts(d1, "b"));
}

TEST(engine_repeats) {
    // "a"* : eps is a valid completion from the start.
    auto star = gbnf::grammar::parse("root ::= \"a\"*");
    auto s0 = star.initial();
    CHECK(star.complete(s0));
    CHECK(star.accepts(s0, "a"));
    auto s1 = star.advance(s0, "aa");
    CHECK(star.complete(s1));
    CHECK(!star.accepts(s0, "b"));

    // "a"+ : not complete before the first "a".
    auto plus = gbnf::grammar::parse("root ::= \"a\"+");
    auto p0 = plus.initial();
    CHECK(!plus.complete(p0));
    CHECK(plus.accepts(p0, "a"));
    CHECK(plus.complete(plus.advance(p0, "a")));
    CHECK(!plus.accepts(p0, "b"));

    // "a"? : optional.
    auto opt = gbnf::grammar::parse("root ::= \"a\"?");
    auto o0 = opt.initial();
    CHECK(opt.complete(o0));
    CHECK(opt.accepts(o0, "a"));
    CHECK(!opt.accepts(o0, "b"));

    // "a"{2,3} : exactly 2 or 3.
    auto range = gbnf::grammar::parse("root ::= \"a\"{2,3}");
    auto r0 = range.initial();
    CHECK(!range.complete(r0));
    auto r1 = range.advance(r0, "a");
    CHECK(!range.complete(r1));
    CHECK(range.accepts(r1, "a"));
    auto r2 = range.advance(r1, "a");
    CHECK(range.complete(r2));
    CHECK(range.accepts(r2, "a"));  // the third copy is still allowed
    auto r3 = range.advance(r2, "a");
    CHECK(range.complete(r3));
    CHECK(!range.accepts(r3, "a"));  // four is too many

    // "a"{,2} : 0, 1, or 2.
    auto max2 = gbnf::grammar::parse("root ::= \"a\"{,2}");
    auto m0 = max2.initial();
    CHECK(max2.complete(m0));
    CHECK(max2.accepts(m0, "aa"));
    CHECK(!max2.accepts(m0, "aaa"));
}

TEST(engine_groups_and_refs) {
    // Grouping, with a token spanning the group boundary and the next element.
    auto g = gbnf::grammar::parse("root ::= (\"a\" | \"b\") \"c\"");
    auto s0 = g.initial();
    CHECK(g.accepts(s0, "ac"));
    CHECK(g.accepts(s0, "bc"));
    CHECK(!g.accepts(s0, "cc"));

    // Eps alternative: after "a" the rule is BOTH complete (ws = eps) and
    // continuable (ws = " ").
    auto w = gbnf::grammar::parse("ws ::= | \" \"\nroot ::= \"a\" ws");
    auto w0 = w.initial();
    CHECK(w.accepts(w0, "a"));
    auto w1 = w.advance(w0, "a");
    CHECK(w.complete(w1));
    CHECK(w.accepts(w1, " "));
    CHECK(w.complete(w.advance(w1, " ")));
}

TEST(engine_token_spanning_rule) {
    // A token may cross a rule reference boundary (and an eps ref).
    auto g = gbnf::grammar::parse("a ::= \"x\"\nroot ::= a b\nb ::= \"y\"");
    auto s0 = g.initial();
    CHECK(g.accepts(s0, "xy"));
    CHECK(g.complete(g.advance(s0, "xy")));
}

// ─── Group: sampler integration ─────────────────────────────────────────────

// Vocab: 0 "" (EoG fallback), 1 "1", 2 "+", 3 "2", 4 "\n", 5 " ", 6 "x",
// 7 "" (the eos token).
static const char* kExprGbnf =
    "root ::= expr \"\\n\"\n"
    "expr  ::= term (\"+\" term)*\n"
    "term  ::= [0-9]+";

TEST(sampler_expression_sequence) {
    stub_tokenizer tok;
    tok.texts = {"", "1", "+", "2", "\n", " ", "x", ""};
    tok.eos = 7;

    llama_sampler sampler(constrained_params(8, kExprGbnf), &tok);

    // Step 1: unconstrained argmax is "x" (forbidden) -> grammar forces "1".
    std::vector<float> l1 = {5, 10, 11, 5, 5, 12, 13, 5};
    sampler.init(l1.data(), 8);
    CHECK(sampler.sample() == 1);

    // Step 2 (driven exactly like complete(): init then accept): after "1"
    // only "+" or "\n" may follow; argmax among those is "+".
    std::vector<float> l2 = {5, 15, 17, 5, 16, 18, 19, 5};
    sampler.init(l2.data(), 8);
    CHECK(sampler.sample() == 2);
    sampler.accept(1);

    // Step 3: a term is due; "2" beats "1" in the forced logits.
    std::vector<float> l3 = {5, 18, 5, 19, 5, 5, 5, 5};
    sampler.init(l3.data(), 8);
    CHECK(sampler.sample() == 3);
    sampler.accept(2);

    // Step 4: after "2" the repeat may end -> "\n" (it beats "+").
    std::vector<float> l4 = {5, 5, 20, 5, 21, 5, 5, 5};
    sampler.init(l4.data(), 8);
    CHECK(sampler.sample() == 4);
    sampler.accept(3);

    // Step 5: grammar complete -> only EoG ({0, 7}) is allowed; the model's
    // favorite "1" is masked and eos wins. (candidates() is position-ordered
    // after the sort, so look id 1 up by id.)
    std::vector<float> l5 = {5, 24, 5, 5, 5, 5, 5, 23};
    sampler.init(l5.data(), 8);
    CHECK(sampler.sample() == 7);
    bool one_masked = false;
    for (const auto& c : sampler.candidates()) {
        if (c.id == 1) one_masked = (c.logit == -INFINITY);
    }
    CHECK(one_masked);  // "1" masked after completion
}

TEST(sampler_eog_gating) {
    stub_tokenizer tok;
    tok.texts = {"", "a", ""};
    tok.eos = 2;

    llama_sampler sampler(constrained_params(3, "root ::= \"a\""), &tok);

    // Incomplete: EoG (0 and eos=2) masked even at very high logits; "a" wins.
    // (candidates() is position-ordered after the sort, so look up by id.)
    std::vector<float> l1 = {100, 1, 100};
    sampler.init(l1.data(), 3);
    CHECK(sampler.sample() == 1);
    auto logit_of = [&](uint32_t id) {
        for (const auto& c : sampler.candidates()) if (c.id == id) return c.logit;
        return 0.0f;
    };
    CHECK(logit_of(0) == -INFINITY);
    CHECK(logit_of(2) == -INFINITY);
    CHECK(logit_of(1) == 1.0f);

    // Complete: "a" is now forbidden; eos is allowed and (at higher logit
    // than the other EoG token) wins.
    std::vector<float> l2 = {1, 100, 5};
    sampler.init(l2.data(), 3);
    CHECK(sampler.sample() == 2);
}

TEST(sampler_masked_token_never_picked) {
    // temperature 0 without a logit sort would positionally pick the first
    // candidate (id 0) even when it is masked; the pick loop skips
    // zero-probability candidates, so the constraint holds.
    stub_tokenizer tok;
    tok.texts = {"", "b", "a"};
    tok.eos = 0;

    llama_sampling_params p;
    p.temperature = 0.0f;
    p.top_k = 0;  // disabled: no sort -> candidates stay in id order
    p.top_p = 1.0f;
    p.min_p = 0.0f;
    p.grammar = "root ::= \"a\"";

    llama_sampler sampler(p, &tok);
    std::vector<float> logits = {100, 1, 1};  // id 0 (EoG, masked) has the max
    sampler.init(logits.data(), 3);
    CHECK(sampler.sample() == 2);
}

TEST(sampler_unsatisfiable_throws) {
    stub_tokenizer tok;
    tok.texts = {"", "a", ""};
    tok.eos = 2;

    llama_sampler sampler(constrained_params(3, "root ::= \"zzz\""), &tok);
    std::vector<float> logits = {1, 1, 1};
    sampler.init(logits.data(), 3);
    EXPECT_THROW(sampler.sample(), std::runtime_error);
}

TEST(sampler_parse_error_throws) {
    stub_tokenizer tok;
    tok.texts = {"", "a"};

    llama_sampler sampler(constrained_params(2, "root ::= a"), &tok);  // a undefined
    std::vector<float> logits = {1, 1};
    sampler.init(logits.data(), 2);
    EXPECT_THROW(sampler.sample(), std::runtime_error);
}

TEST(sampler_no_grammar_unchanged) {
    // Regression guard for the grammar-first reorder + zero-p skip: without a
    // grammar the sampler behaves exactly as before (argmax under the sort).
    // Temperature 0 pins the greedy argmax path — the default temperature
    // (0.8) makes sample() a stochastic draw (C2), which would flake this
    // check ~1/3 of runs.
    stub_tokenizer tok;
    tok.texts = {"a", "b", "c"};

    llama_sampling_params p;  // no grammar, no tokenizer
    p.temperature = 0.0f;
    llama_sampler sampler(p);
    std::vector<float> logits = {0.0f, 1.0f, 2.0f};
    sampler.init(logits.data(), 3);
    CHECK(sampler.sample() == 2);
}

TEST_MAIN();
