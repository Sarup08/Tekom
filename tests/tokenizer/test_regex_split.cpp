// RegexSplitter vs the Python `regex` oracle (leftmost-first PCRE).
//
// Coverage:
//   - fuzz: the 5896 oracle cases in tests/tokenizer/fixtures/regex_cases.json
//     (parsed at runtime with tekom/tokenizer/json_parser.h — a C array this
//     size takes hours to compile), oracle-generated (pattern, input,
//     byte-spans) triples covering the
//     Qwen / Cyber-Tiel / GPT-2 / cl100k / o200k / llama.cpp preset patterns:
//     alternation, (?i:) + unscoped (?i), lookaheads, greedy + lazy +
//     possessive quantifiers, ^/$ anchors, \p{L}\p{N}\p{M}\p{Lu}\p{Lt}\p{Lm}
//     \p{Ll}\p{Lo}\p{P}\p{S}\s\S + \P classes, NFD unicode, exotic
//     whitespace, empty input.
//   - Isolated/Removed split behavior (pieces + gaps reassemble the input).
//   - synthetic: trailing empty matches (finditer end-of-string semantics),
//     case-insensitive scope, {n,m} quantifiers, lazy/possessive/anchors,
//     unsupported-construct errors.
//
// Regenerate the oracle fixture:
//   /opt/anaconda3/bin/python3 tests/tokenizer/fixtures/gen_regex_cases.py

#include "tekom/test/test_common.h"
#include "tekom/tokenizer/json_parser.h"
#include "tekom/tokenizer/regex_split.h"

#include <cstddef>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using namespace tekom;
using tekom::tokenizer::RegexSplitter;
using tekom::tokenizer::SplitBehavior;

using Span = std::pair<std::size_t, std::size_t>;
using Spans = std::vector<Span>;

namespace {

struct RegexCase {
    std::string pattern_name;
    std::string pattern;
    std::string input;
    Spans spans;
};

std::string read_file(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) return "";
    std::ostringstream buffer;
    buffer << file.rdbuf();
    return buffer.str();
}

// Committed fixture, relative to the CWD (repo root or build/).
std::string fixture_path(const std::string& name) {
    const char* candidates[] = {"tests/tokenizer/fixtures",
                                "../tests/tokenizer/fixtures"};
    for (const char* dir : candidates) {
        const std::string path = std::string(dir) + "/" + name;
        if (!read_file(path).empty()) return path;
    }
    return "";
}

std::vector<RegexCase> load_regex_cases() {
    const std::string path = fixture_path("regex_cases.json");
    if (path.empty()) return {};
    const JsonValue root = JsonParser::parse(read_file(path));
    std::vector<RegexCase> out;
    for (const auto& c : root["cases"].as_array()) {
        RegexCase rc;
        rc.pattern_name = c["pattern_name"].as_string();
        rc.pattern = c["pattern"].as_string();
        rc.input = c["input"].as_string();
        for (const auto& p : c["spans"].as_array()) {
            rc.spans.emplace_back(static_cast<std::size_t>(p[0].as_int()),
                                  static_cast<std::size_t>(p[1].as_int()));
        }
        out.push_back(std::move(rc));
    }
    return out;
}

}  // namespace

TEST(hf_split_oracle_fuzz) {
    const std::vector<RegexCase> cases = load_regex_cases();
    if (cases.empty()) {
        std::cout << "[SKIP] hf_split_oracle_fuzz: regex_cases.json missing"
                  << std::endl;
        return;
    }
    // 5896 cases (22 patterns x 268 inputs, pattern-major); reuse one
    // compiled splitter per distinct pattern string.
    const RegexCase* last = nullptr;
    RegexSplitter splitter("");
    bool have = false;
    size_t checked = 0;
    for (const auto& c : cases) {
        if (!have || last->pattern != c.pattern) {
            splitter = RegexSplitter(c.pattern);
            last = &c;
            have = true;
        }
        const auto spans = splitter.find(c.input);
        if (spans != c.spans) {
            std::cerr << "pattern=" << c.pattern_name << "\ninput=" << c.input
                      << "\nexpected:";
            for (const auto& p : c.spans) std::cerr << " " << p.first << "-" << p.second;
            std::cerr << "\ngot:";
            for (const auto& p : spans) std::cerr << " " << p.first << "-" << p.second;
            std::cerr << std::endl;
            CHECK(false);
            continue;
        }
        // Isolated pieces are exactly the matched spans.
        CHECK(splitter.split(c.input, SplitBehavior::Isolated) == c.spans);
        // Removed pieces are the gaps; isolated + removed reassemble input.
        const auto removed = splitter.split(c.input, SplitBehavior::Removed);
        std::string reassembled;
        size_t p_is = 0, p_re = 0, cursor = 0;
        while (p_is < c.spans.size() || p_re < removed.size()) {
            const bool take_isolated =
                p_is < c.spans.size() &&
                (p_re >= removed.size() ||
                 c.spans[p_is].first < removed[p_re].first);
            const Span s = take_isolated ? c.spans[p_is++] : removed[p_re++];
            REQUIRE(s.first == cursor);
            reassembled.append(c.input, s.first, s.second - s.first);
            cursor = s.second;
        }
        CHECK(cursor == c.input.size());
        CHECK(reassembled == c.input);
        ++checked;
    }
    CHECK(checked == cases.size());
}

TEST(hf_split_trailing_empty_match) {
    // finditer yields the empty match at end-of-string for patterns that
    // can match empty: "x*" over "ab" -> (0,0), (1,1), (2,2).
    // (CHECK is an object-like macro: only parentheses/brackets/angle
    // brackets shield commas, so expected spans are built via push_back.)
    Spans exp;
    exp.push_back({0, 0});
    exp.push_back({1, 1});
    exp.push_back({2, 2});
    RegexSplitter r("x*");
    CHECK(r.find("ab") == exp);

    // Non-empty pattern: no match at end-of-string.
    RegexSplitter r2("x+");
    CHECK(r2.find("ab").empty());
    Spans exp2;
    exp2.push_back({0, 2});
    CHECK(r2.find("xx") == exp2);
}

TEST(hf_split_case_and_quantifiers) {
    // (?i:) scope: ASCII case folding on literals.
    Spans exp;
    exp.push_back({0, 2});
    exp.push_back({5, 7});
    RegexSplitter r("(?i:ab|cd)");
    CHECK(r.find("aB x CD") == exp);

    // {n}, {n,}, {n,m} quantifiers (greedy).
    Spans exp2;
    exp2.push_back({0, 2});
    exp2.push_back({5, 8});  // greedy: takes 3
    RegexSplitter r2("a{2,3}");
    CHECK(r2.find("aa b aaa c a") == exp2);

    Spans exp3;
    exp3.push_back({0, 4});
    exp3.push_back({7, 9});
    RegexSplitter r3("a{2,}");
    CHECK(r3.find("aaaa b aa") == exp3);

    // Quantifier backtracking inside a sequence: (a+)(a) over "aa" -> "aa".
    Spans exp4;
    exp4.push_back({0, 2});
    RegexSplitter r4("(a+)(a)");
    CHECK(r4.find("aa") == exp4);

    // Lookahead: \s+(?!\S) = space runs NOT followed by a non-space.
    // "a  b \t": run at 1-2 (backtracks to 1 space, next is space) and
    // run at 4-5 (followed by end-of-string).
    Spans exp5;
    exp5.push_back({1, 2});
    exp5.push_back({4, 6});
    RegexSplitter r5("\\s+(?!\\S)");
    CHECK(r5.find("a  b \t") == exp5);
}

TEST(hf_split_unicode_class) {
    // \p{M} vs \p{L}: NFD "e" + U+0308.
    Spans exp;
    exp.push_back({0, 6});
    RegexSplitter with_mark("[\\p{L}\\p{M}]+");
    CHECK(with_mark.find("cafe\u0308") == exp);

    Spans exp2;
    exp2.push_back({0, 4});
    RegexSplitter letter_only("\\p{L}+");
    CHECK(letter_only.find("cafe\u0308") == exp2);

    // \p{N} includes non-ASCII digits (U+0663) and numbers (U+00BD).
    Spans exp3;
    exp3.push_back({1, 3});
    exp3.push_back({4, 6});
    RegexSplitter num("\\p{N}+");
    CHECK(num.find("a\u0663b\u00bd") == exp3);

    // Emoji is \p{L} (Lo) in Unicode: "a😀b" -> letter runs "a" and "b".
    Spans exp4;
    exp4.push_back({0, 1});
    exp4.push_back({5, 6});
    CHECK(letter_only.find("a\U0001F600b") == exp4);
}

TEST(hf_split_new_syntax) {
    // Lazy quantifiers: fewest repetitions first, expand on failure.
    Spans exp;
    exp.push_back({0, 4});
    CHECK(RegexSplitter("a+?b").find("aaab") == exp);
    Spans exp2;
    exp2.push_back({0, 1});
    exp2.push_back({1, 2});
    exp2.push_back({2, 3});
    CHECK(RegexSplitter("x{1,2}?").find("xxx") == exp2);

    // Possessive: accepted, behaves as greedy here (a*+b over "aaab" ->
    // consumes all a's, then b).
    CHECK(RegexSplitter("a*+b").find("aaab") == exp);

    // Anchors: ^ at start only; $ at end, and before a final newline.
    Spans exp3;
    exp3.push_back({0, 1});
    CHECK(RegexSplitter("^a").find("abc") == exp3);
    CHECK(RegexSplitter("^a").find("bac").empty());
    CHECK(RegexSplitter("a$").find("a\n") == exp3);
    CHECK(RegexSplitter("a$").find("ab").empty());
    CHECK(RegexSplitter("a$").find("a\nb").empty());

    // Unscoped (?i): case-insensitivity for the rest of the pattern.
    Spans exp4;
    exp4.push_back({0, 3});
    CHECK(RegexSplitter("(?i)abc").find("aBc") == exp4);
    Spans exp5;
    exp5.push_back({1, 4});
    CHECK(RegexSplitter("(?i)abc").find("xabc") == exp5);

    // Property subclasses (o200k letter classes, llama.cpp punct/symbol).
    Spans exp6;
    exp6.push_back({0, 3});
    CHECK(RegexSplitter("[\\p{Lu}]+").find("ABCabc") == exp6);
    Spans exp7;
    exp7.push_back({3, 6});
    CHECK(RegexSplitter("[\\p{Ll}]+").find("ABCabc") == exp7);
    Spans exp8;
    exp8.push_back({1, 2});
    CHECK(RegexSplitter("[\\p{P}]+").find("a,b") == exp8);
    CHECK(RegexSplitter("[\\p{S}]+").find("a+b") == exp8);

    // \P{...} negated property: the comma and the space are non-letters.
    Spans exp9;
    exp9.push_back({1, 2});
    exp9.push_back({3, 4});
    CHECK(RegexSplitter("\\P{L}+").find("a,b c") == exp9);
}

TEST(hf_split_unsupported_throws) {
    // Dot wildcard, empty class, inverted any, inverted range, multiple
    // repeat, unsupported flag. (Lazy, possessive, (?i), \P and ^/$ are now
    // supported — see hf_split_new_syntax.)
    EXPECT_THROW(RegexSplitter r("a."), std::runtime_error);
    EXPECT_THROW(RegexSplitter r("[]"), std::runtime_error);
    EXPECT_THROW(RegexSplitter r("[^]"), std::runtime_error);
    EXPECT_THROW(RegexSplitter r("[z-a]"), std::runtime_error);
    EXPECT_THROW(RegexSplitter r("a**"), std::runtime_error);
    EXPECT_THROW(RegexSplitter r("(?m)a"), std::runtime_error);
}

TEST_MAIN()
