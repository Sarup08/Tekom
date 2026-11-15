// GBNF grammar parser + NFA matcher.
//
// Reference semantics: llama.cpp's GBNF implementation (reference/llama.cpp/
// src/llama-grammar.cpp). String literals are expanded at parse time into one
// char element per codepoint, char classes hold codepoint ranges (leading '^'
// negates), repetitions are rewritten into anonymous recursive rules, and
// matching runs a set of pushdown stacks over the token's codepoints — an
// empty stack marks a derivation that finished the root rule.
#include "tekom/grammar/gbnf.h"

#include "tekom/tokenizer/utf8.h"

#include <algorithm>
#include <functional>
#include <map>
#include <utility>

namespace tekom {
namespace gbnf {

namespace {

// Caps for pathological grammars (mirrors llama.cpp's sanity thresholds): a
// single {n,m} repeat may synthesize at most this many rules, and a grammar
// at most this many rules in total.
constexpr uint32_t kMaxRepeatRules = 4096;
constexpr uint32_t kMaxTotalRules = 65536;
constexpr int kMaxNesting = 64;

// Accumulates the grammar storage while parsing. Named rules are registered
// at first mention (reference or definition), so forward references work;
// validation afterwards rejects names that were only referenced.
struct builder {
    std::vector<grammar::alt> alts;
    std::vector<std::vector<uint32_t>> rule_alts;
    std::map<std::string, uint32_t> ids;
    std::string last_rule;  // error context

    uint32_t get_id(const std::string& name) {
        auto it = ids.find(name);
        if (it != ids.end()) {
            return it->second;
        }
        uint32_t id = static_cast<uint32_t>(rule_alts.size());
        ids.emplace(name, id);
        rule_alts.push_back({});
        return id;
    }

    uint32_t anon_id() {
        uint32_t id = static_cast<uint32_t>(rule_alts.size());
        rule_alts.push_back({});
        return id;
    }

    uint32_t add_alt(uint32_t rule) {
        uint32_t a = static_cast<uint32_t>(alts.size());
        alts.emplace_back();
        rule_alts[rule].push_back(a);
        return a;
    }
};

class parser {
public:
    parser(const std::string& src, builder& b) : src_(src), b_(b) {}

    void run() {
        while (!at_end()) {
            parse_rule();
        }
    }

private:
    using element = grammar::element;

    bool at_end() const { return pos_ >= src_.size(); }
    char peek() const { return at_end() ? '\0' : src_[pos_]; }
    char peek_at(size_t i) const { return pos_ + i < src_.size() ? src_[pos_ + i] : '\0'; }

    [[noreturn]] void fail(const std::string& msg) const {
        throw error(msg + " (rule '" + b_.last_rule + "', at offset " + std::to_string(pos_) + ")");
    }

    static bool is_word_char(char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
               c == '_' || c == '-';
    }

    // Skips spaces, tabs, and '#' comments (to end of line); newlines only
    // when newline_ok (i.e. inside a '(' ')' group).
    void skip_space(bool newline_ok) {
        while (true) {
            if (at_end()) return;
            char c = peek();
            if (c == ' ' || c == '\t' || c == '\r' || (newline_ok && c == '\n')) {
                ++pos_;
            } else if (c == '#') {
                while (!at_end() && peek() != '\n' && peek() != '\r') ++pos_;
            } else {
                return;
            }
        }
    }

    std::string parse_name() {
        size_t start = pos_;
        while (!at_end() && is_word_char(peek())) ++pos_;
        if (pos_ == start) fail("expecting a name");
        return src_.substr(start, pos_ - start);
    }

    uint32_t parse_hex(int n) {
        uint32_t v = 0;
        for (int i = 0; i < n; ++i) {
            char c = peek_at(2 + static_cast<size_t>(i));  // skip the backslash + x/u/U
            int d;
            if (c >= '0' && c <= '9') d = c - '0';
            else if (c >= 'a' && c <= 'f') d = c - 'a' + 10;
            else if (c >= 'A' && c <= 'F') d = c - 'A' + 10;
            else {
                fail("expecting " + std::to_string(n) + " hex digits in escape");
            }
            v = (v << 4) | static_cast<uint32_t>(d);
        }
        pos_ += 2 + static_cast<size_t>(n);
        return v;
    }

    // Decodes one codepoint: an escape sequence or a raw UTF-8 char.
    // Returns false (and leaves pos_ at the bad char) on an unknown escape or
    // invalid UTF-8; the caller fails with context.
    bool parse_char(uint32_t& cp) {
        if (at_end()) return false;
        char c = peek();
        if (c != '\\') {
            size_t p = pos_;
            bool valid = true;
            uint32_t v = utf8_decode(src_, p, valid);
            if (!valid || p == pos_) return false;
            cp = v;
            pos_ = p;
            return true;
        }
        char e = peek_at(1);
        switch (e) {
            case 'x': cp = parse_hex(2); return true;
            case 'u': cp = parse_hex(4); return true;
            case 'U': cp = parse_hex(8); return true;
            case 't': pos_ += 2; cp = '\t'; return true;
            case 'r': pos_ += 2; cp = '\r'; return true;
            case 'n': pos_ += 2; cp = '\n'; return true;
            case '\\':
            case '"':
            case '[':
            case ']':
            case '-':
                pos_ += 2;
                cp = static_cast<uint32_t>(static_cast<unsigned char>(e));
                return true;
            default:
                return false;  // unknown escape (or a trailing backslash)
        }
    }

    void parse_literal(uint32_t alt) {
        ++pos_;  // opening quote
        while (peek() != '"') {
            if (at_end()) fail("unterminated string literal");
            uint32_t cp;
            if (!parse_char(cp)) fail("bad escape in string literal");
            b_.alts[alt].elements.push_back({element::char_cp, cp, {}, false});
        }
        ++pos_;  // closing quote
    }

    void parse_class(uint32_t alt) {
        ++pos_;  // '['
        bool neg = (peek() == '^');
        if (neg) ++pos_;
        element el;
        el.kind = element::char_class;
        while (peek() != ']') {
            if (at_end()) fail("unterminated char class");
            uint32_t lo;
            if (!parse_char(lo)) fail("bad escape in char class");
            if (peek() == '-' && peek_at(1) != ']') {
                ++pos_;
                uint32_t hi;
                if (!parse_char(hi)) fail("bad escape in char class range");
                if (hi < lo) fail("reversed range in char class");
                el.ranges.push_back({lo, hi});
            } else {
                el.ranges.push_back({lo, lo});
            }
        }
        ++pos_;  // ']'
        if (el.ranges.empty()) fail("empty char class");
        el.negated = neg;
        b_.alts[alt].elements.push_back(std::move(el));
    }

    // Parses the element sequence of one alternative, stopping at '|' (the
    // caller branches), ')' (caller closes the group), a newline (top level),
    // or end of input.
    void parse_sequence(uint32_t alt, int depth) {
        const bool is_nested = depth > 0;
        while (true) {
            skip_space(is_nested);
            if (at_end()) {
                if (is_nested) fail("unexpected end of input in a group");
                return;
            }
            char c = peek();
            if (c == '|' || c == '\n' || c == '\r') return;
            if (c == ')') {
                if (!is_nested) fail("unexpected ')'");
                return;
            }

            // Start of the current element: repetitions below rewrite from
            // this index onward (a literal is several char elements).
            size_t elem_start = b_.alts[alt].elements.size();

            if (c == '"') {
                parse_literal(alt);
            } else if (c == '[') {
                parse_class(alt);
            } else if (c == '.') {
                b_.alts[alt].elements.push_back({element::char_any, 0, {}, false});
                ++pos_;
            } else if (c == '(') {
                if (depth + 1 > kMaxNesting) fail("grammar nesting too deep");
                ++pos_;
                skip_space(true);
                uint32_t sub = b_.anon_id();
                uint32_t a2 = b_.add_alt(sub);
                parse_sequence(a2, depth + 1);
                while (peek() == '|') {
                    ++pos_;
                    skip_space(true);
                    a2 = b_.add_alt(sub);
                    parse_sequence(a2, depth + 1);
                }
                if (peek() != ')') fail("expecting ')'");
                ++pos_;
                b_.alts[alt].elements.push_back({element::rule_ref, sub, {}, false});
            } else if (is_word_char(c)) {
                std::string name = parse_name();
                b_.alts[alt].elements.push_back({element::rule_ref, b_.get_id(name), {}, false});
            } else if (c == '<' || c == '!') {
                fail("token elements are not supported (GBNF core is text-based)");
            } else {
                fail("unexpected character");
            }

            // A repetition applies to the element just parsed.
            skip_space(is_nested);
            if (at_end()) {
                if (is_nested) fail("unexpected end of input in a group");
                return;
            }
            char r = peek();
            if (r == '?' || r == '*' || r == '+' || r == '{') {
                ++pos_;
                uint64_t min_t = 0, max_t = UINT64_MAX;
                if (r == '+') min_t = 1;
                if (r == '{') {
                    // Bounded read (<= 9 digits): a longer count is past the
                    // sane-limit cap by construction.
                    auto read_uint = [&]() -> uint64_t {
                        size_t s = pos_;
                        int nd = 0;
                        while (!at_end() && peek() >= '0' && peek() <= '9' && nd < 9) {
                            ++pos_;
                            ++nd;
                        }
                        if (!at_end() && peek() >= '0' && peek() <= '9') {
                            fail("repetition count exceeds sane limits");
                        }
                        return nd ? std::stoull(src_.substr(s, static_cast<size_t>(nd))) : 0;
                    };
                    skip_space(is_nested);
                    min_t = read_uint();
                    skip_space(is_nested);
                    char e = peek();
                    if (e == '}') {
                        max_t = min_t;
                        ++pos_;
                    } else if (e == ',' ) {
                        ++pos_;
                        skip_space(is_nested);
                        max_t = read_uint();
                        if (peek() != '}') fail("expecting '}' in repetition");
                        ++pos_;
                    } else {
                        fail("expecting ',' or '}' in repetition");
                    }
                }
                handle_repetition(alt, elem_start, min_t, max_t);
            }
        }
    }

    // Rewrites a repetition over the elements in [elem_start, end) of the
    // alt, following llama.cpp's expansion:
    //   S* -> S' ::= S S' | eps          S+ -> S S',  S' ::= S S' | eps
    //   S? -> S' ::= S | eps             S{m,} -> S^m S', S' ::= S S' | eps
    //   S{m} -> S^m                      S{m,n} -> S^m R, R ::= S R | eps (n-m)
    void handle_repetition(uint32_t alt, size_t elem_start, uint64_t min_t, uint64_t max_t) {
        auto& elems = b_.alts[alt].elements;
        if (elem_start >= elems.size()) fail("repetition with no preceding element");
        if (min_t > kMaxRepeatRules) fail("repetition count exceeds sane limits");
        if (max_t != UINT64_MAX && (max_t > kMaxRepeatRules || max_t < min_t)) {
            fail("repetition count exceeds sane limits");
        }

        // Copy the repeated elements out first: add_alt() below may
        // reallocate b_.alts, invalidating any reference into it (including
        // `elems` and the synthesized alt's own elements).
        std::vector<element> prev(elems.begin() + static_cast<long>(elem_start), elems.end());
        elems.resize(elem_start);
        // Unroll the required min copies (min, not min-1: S+ = S S'). Safe
        // while no add_alt has run yet.
        for (uint64_t i = 0; i < min_t; ++i) {
            elems.insert(elems.end(), prev.begin(), prev.end());
        }

        uint64_t n_opt = (max_t == UINT64_MAX) ? 1 : (max_t - min_t);
        if (n_opt == 0) return;
        if (n_opt > kMaxRepeatRules ||
            b_.rule_alts.size() + n_opt > kMaxTotalRules) {
            fail("repetition would synthesize too many rules");
        }
        uint32_t last = 0;
        for (uint64_t i = 0; i < n_opt; ++i) {
            uint32_t rid = b_.anon_id();
            uint32_t ra = b_.add_alt(rid);
            auto& rec = b_.alts[ra].elements;  // valid until the next add_alt
            rec = prev;
            if (max_t == UINT64_MAX || i > 0) {
                rec.push_back({element::rule_ref, (max_t == UINT64_MAX) ? rid : last, {}, false});
            }
            b_.add_alt(rid);  // the empty (eps) alternative
            last = rid;
        }
        b_.alts[alt].elements.push_back({element::rule_ref, last, {}, false});
    }

    void parse_rule() {
        // Skip blank lines and comments between rules.
        skip_space(true);
        if (at_end()) return;
        std::string name = parse_name();
        skip_space(false);
        b_.last_rule = name;
        if (!(peek() == ':' && peek_at(1) == ':' && peek_at(2) == '=')) fail("expecting ':='");
        pos_ += 3;
        skip_space(true);

        uint32_t rule = b_.get_id(name);
        uint32_t a = b_.add_alt(rule);
        parse_sequence(a, 0);
        while (peek() == '|') {
            ++pos_;
            skip_space(true);
            a = b_.add_alt(rule);
            parse_sequence(a, 0);
        }

        if (at_end()) return;
        char c = peek();
        if (c != '\n' && c != '\r') fail("expecting a newline or end of input after a rule");
        if (c == '\r' && peek_at(1) == '\n') ++pos_;
        ++pos_;
    }

    const std::string& src_;
    builder& b_;
    size_t pos_ = 0;
};

void push_dedup(std::vector<grammar::stack>& out, const grammar::stack& s) {
    if (std::find(out.begin(), out.end(), s) == out.end()) {
        out.push_back(s);
    }
}

}  // namespace

// ─── grammar ────────────────────────────────────────────────────────────────

grammar grammar::parse(const std::string& src) {
    builder b;
    parser p(src, b);
    p.run();

    auto root_it = b.ids.find("root");
    if (root_it == b.ids.end()) {
        throw error("grammar has no 'root' rule");
    }
    // A rule name that was referenced but never defined has no alternatives.
    auto rule_name = [&b](uint32_t r) -> std::string {
        for (const auto& kv : b.ids) {
            if (kv.second == r) return kv.first;
        }
        return "<anon " + std::to_string(r) + ">";
    };
    for (size_t r = 0; r < b.rule_alts.size(); ++r) {
        if (b.rule_alts[r].empty()) {
            throw error("undefined rule identifier '" + rule_name(static_cast<uint32_t>(r)) + "'");
        }
    }

    // Left recursion (a rule reachable from itself along a path of elements
    // that can all derive the empty string) makes the reference expansion in
    // normalize() diverge, so reject it — llama.cpp runs the same check.
    {
        uint32_t n = static_cast<uint32_t>(b.rule_alts.size());
        std::vector<bool> may_be_empty(n, false), in_progress(n, false), done(n, false);
        for (uint32_t r = 0; r < n; ++r) {
            for (uint32_t a : b.rule_alts[r]) {
                if (b.alts[a].elements.empty()) {
                    may_be_empty[r] = true;
                    break;
                }
            }
        }
        std::function<bool(uint32_t)> detect = [&](uint32_t r) -> bool {
            if (in_progress[r]) return true;
            in_progress[r] = true;
            for (uint32_t a : b.rule_alts[r]) {
                bool follow = true;  // reset per alternative (llama.cpp's END)
                for (const auto& el : b.alts[a].elements) {
                    if (el.kind == element::rule_ref && follow) {
                        if (detect(el.value)) return true;
                        follow = may_be_empty[el.value];
                    } else {
                        follow = false;
                    }
                }
            }
            in_progress[r] = false;
            done[r] = true;
            return false;
        };
        for (uint32_t r = 0; r < n; ++r) {
            if (!done[r] && detect(r)) {
                throw error("left recursion in rule '" + rule_name(r) + "'");
            }
        }
    }

    uint32_t root_rule = root_it->second;
    return grammar(std::move(b.alts), std::move(b.rule_alts), root_rule);
}

bool grammar::match(const element& el, uint32_t cp) const {
    switch (el.kind) {
        case element::char_cp:
            return el.value == cp;
        case element::char_any:
            return true;
        case element::char_class: {
            bool in = false;
            for (const auto& r : el.ranges) {
                if (cp >= r.first && cp <= r.second) {
                    in = true;
                    break;
                }
            }
            return in != el.negated;
        }
        case element::rule_ref:
            return false;  // never the top of a normalized stack
    }
    return false;
}

// Expands rule references and pops exhausted alternatives until the top of
// the stack is a terminal (or the stack is empty = a derivation finished the
// root). Mirrors llama_grammar_advance_stack.
std::vector<grammar::stack> grammar::normalize(const stack& st) const {
    std::vector<stack> todo = {st};
    std::vector<stack> out;
    while (!todo.empty()) {
        stack s = std::move(todo.back());
        todo.pop_back();
        while (!s.empty() && s.back().index >= alts_[s.back().alt].elements.size()) {
            s.pop_back();  // this alternative is done: return to the caller frame
        }
        if (s.empty()) {
            push_dedup(out, s);
            continue;
        }
        const element& el = alts_[s.back().alt].elements[s.back().index];
        if (el.kind == element::rule_ref) {
            pos cont{s.back().alt, s.back().index + 1};
            for (uint32_t a : rule_alts_[el.value]) {
                stack ns(s.begin(), s.end() - 1);
                ns.push_back(cont);
                if (!alts_[a].elements.empty()) {
                    ns.push_back({a, 0});
                }
                todo.push_back(std::move(ns));
            }
            continue;
        }
        push_dedup(out, s);
    }
    return out;
}

grammar::state grammar::initial() const {
    state out;
    for (uint32_t a : rule_alts_[root_rule_]) {
        stack st;
        if (!alts_[a].elements.empty()) {
            st.push_back({a, 0});
        }
        for (const stack& m : normalize(st)) {
            push_dedup(out, m);
        }
    }
    return out;
}

grammar::state grammar::advance(const state& s, const std::string& token) const {
    state out;
    for (const stack& st0 : s) {
        if (st0.empty()) {
            push_dedup(out, st0);  // completed derivation: sticky across tokens
            continue;
        }
        std::vector<stack> cur = {st0};
        size_t p = 0;
        bool dead = false;
        while (p < token.size()) {
            size_t q = p;
            bool valid = true;
            uint32_t cp = utf8_decode(token, q, valid);
            if (!valid || q == p) {
                dead = true;  // token text is not valid UTF-8: no derivation matches
                break;
            }
            std::vector<stack> nxt;
            for (const stack& st : cur) {
                if (st.empty()) continue;  // a completed stack consumes no more of this token
                const element& el = alts_[st.back().alt].elements[st.back().index];
                if (match(el, cp)) {
                    stack ns = st;
                    ns.back().index++;
                    for (const stack& m : normalize(ns)) {
                        push_dedup(nxt, m);
                    }
                }
            }
            cur = std::move(nxt);
            p = q;
            if (cur.empty()) {
                dead = true;
                break;
            }
        }
        if (!dead) {
            for (const stack& c : cur) {
                push_dedup(out, c);
            }
        }
    }
    return out;
}

bool grammar::accepts(const state& s, const std::string& token) const {
    // Advance the live stacks only: a carried empty stack (a derivation that
    // completed on an earlier token) must not by itself accept a new token.
    state live;
    for (const stack& st : s) {
        if (!st.empty()) push_dedup(live, st);
    }
    return !advance(live, token).empty();
}

bool grammar::complete(const state& s) const {
    for (const stack& st : s) {
        if (st.empty()) return true;
    }
    return false;
}

}  // namespace gbnf
}  // namespace tekom
