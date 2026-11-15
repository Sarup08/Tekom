// RegexSplitter — see include/tekom/tokenizer/regex_split.h.
//
// Parser: recursive descent over the pattern. Matcher: a leftmost-first
// backtracking VM over an explicit stack; greedy quantifiers commit each
// repetition to the child's first match (see the shortcut note on
// first_match).
//
#include "tekom/tokenizer/regex_split.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "tekom/tokenizer/unicode_classes.h"

namespace tekom::tokenizer {

namespace {

using tekom::unicode::is_letter;
using tekom::unicode::is_lowercase;
using tekom::unicode::is_mark;
using tekom::unicode::is_modifier_letter;
using tekom::unicode::is_number;
using tekom::unicode::is_other_letter;
using tekom::unicode::is_punct;
using tekom::unicode::is_space;
using tekom::unicode::is_symbol;
using tekom::unicode::is_titlecase;
using tekom::unicode::is_upper_letter;
using tekom::unicode::utf8_next;

// ---------------------------------------------------------------------------
// AST
// ---------------------------------------------------------------------------

enum class K { End, Zero, Lit, Class, Alt, Seq, Quant, Lookahead, Anchor };

// A character-class member: a code point, a range, or a property class.
struct CMem {
    enum T { Cp, Range, UClass } t = T::Cp;
    uint32_t a = 0;
    uint32_t b = 0;
    int ucls = -1;      // 0=L 1=N 2=M 3=space 4=Lu 5=Lt 6=Lm 7=Ll 8=Lo 9=P 10=S
    bool ucls_neg = false;  // \S = negated space class
};

struct Node {
    K kind = K::End;
    Node* cont = nullptr;  // what runs after this node has matched
    uint32_t cp = 0;       // Lit
    bool ci = false;       // case-insensitive scope (Lit + Class)
    bool negated = false;  // Class
    std::vector<CMem> members;   // Class
    std::vector<Node*> branches;  // Alt (owned by the pool)
    std::vector<Node*> items;     // Seq
    Node* child = nullptr;  // Quant / Lookahead
    unsigned min = 1;
    unsigned max = 0xFFFFFFFFu;  // Quant
    bool lazy = false;   // Quant: fewest repetitions first
    bool possessive = false;  // Quant: commit to max, never give back
    bool neg = false;  // Lookahead: (?!...)
    bool dollar = false;  // Anchor: $ (false = ^)
};

}  // namespace

// The pimpl definition lives here so the AST types above stay private to
// this translation unit.
struct RegexSplitter::Impl {
    std::string pattern;
    std::vector<std::unique_ptr<Node>> pool;
    Node* root = nullptr;
};

namespace {

// ---------------------------------------------------------------------------
// Matching
// ---------------------------------------------------------------------------

// ASCII-only case fold. shortcut: full Unicode case folding is not
// implemented; the HF pre-tokenizer patterns only need (?i:) over ASCII
// contractions, and \p{L}/\p{N}/\s are closed under ASCII folding.
uint32_t fold_cp(uint32_t cp) {
    if (cp >= 'A' && cp <= 'Z') return cp + static_cast<uint32_t>('a' - 'A');
    return cp;
}

// Property-class indices (kept in sync with the table order in
// unicode_classes.cpp): 0=L 1=N 2=M 3=space 4=Lu 5=Lt 6=Lm 7=Ll 8=Lo 9=P 10=S.
bool ucls_has(int ucls, uint32_t cp) {
    switch (ucls) {
        case 0: return is_letter(cp);
        case 1: return is_number(cp);
        case 2: return is_mark(cp);
        case 3: return is_space(cp);
        case 4: return is_upper_letter(cp);
        case 5: return is_titlecase(cp);
        case 6: return is_modifier_letter(cp);
        case 7: return is_lowercase(cp);
        case 8: return is_other_letter(cp);
        case 9: return is_punct(cp);
        case 10: return is_symbol(cp);
    }
    return false;
}

bool member_has(const CMem& m, uint32_t cp) {
    switch (m.t) {
        case CMem::T::Cp: return cp == m.a;
        case CMem::T::Range: return cp >= m.a && cp <= m.b;
        case CMem::T::UClass: return m.ucls_neg ? !ucls_has(m.ucls, cp) : ucls_has(m.ucls, cp);
    }
    return false;
}

bool class_base(const Node* n, uint32_t cp) {
    for (const auto& m : n->members) {
        if (member_has(m, cp)) return true;
    }
    return false;
}

bool class_match(const Node* n, uint32_t cp) {
    bool in = class_base(n, cp) ||
              (n->ci && fold_cp(cp) != cp && class_base(n, fold_cp(cp)));
    return n->negated ? !in : in;
}

bool lit_match(const Node* n, uint32_t cp) {
    return (n->ci ? fold_cp(cp) == fold_cp(n->cp) : cp == n->cp);
}

// Leftmost-first: returns true and sets pos_out to the end of the first
// (highest-preference) match of `node` starting at `pos`.
//
// shortcut: a quantified child with internal alternatives commits each
// repetition to the child's first match, which can diverge from full PCRE
// backtracking on deep paths (e.g. `(a|ab)+c`). The HF pre-tokenizer
// patterns (Qwen / Cyber-Tiel / GPT-2) quantify character classes only,
// where this is exact; the committed regex_cases.json fuzz guards that.
// Upgrade to a full backtracking VM if a quantified-alternation pattern
// ever needs to be supported.
//
// Backtracking budget for one find()/split() call. The VM's work is
// quadratic on hostile pattern×text combos (a*b over N a's with no b:
// find() retries every start position, and each retry re-runs the eager
// O(N) quantifier loop); Python's re just hangs there instead. Legit
// tokenizer patterns (class quantifiers) do O(n) work, so fail loudly when
// the work exceeds base + per-codepoint × input length — and hard-cap it —
// so a bad client request becomes a 500 after ~a second of CPU, not a
// wedged server thread.
constexpr size_t kBacktrackBudgetBase = 100000;
constexpr size_t kBacktrackBudgetPerCp = 200;
constexpr size_t kBacktrackBudgetAbsMax = 50000000;

bool first_match(const Node* node, size_t pos, const std::vector<uint32_t>& cps,
                 size_t& pos_out, size_t* work = nullptr) {
    struct Task {
        const Node* n;
        size_t p;
    };
    std::vector<Task> stack;
    stack.push_back({node, pos});
    const size_t cap = std::min(kBacktrackBudgetBase + kBacktrackBudgetPerCp * cps.size(),
                                kBacktrackBudgetAbsMax);
    while (!stack.empty()) {
        if (work) {
            if (++(*work) > cap) {
                throw std::runtime_error("regex backtracking budget exceeded");
            }
        }
        const Task t = stack.back();
        stack.pop_back();
        const Node* n = t.n;
        const size_t p = t.p;
        switch (n->kind) {
            case K::End:
                pos_out = p;
                return true;
            case K::Zero:
                stack.push_back({n->cont, p});
                break;
            case K::Anchor: {
                // $ matches end-of-string and, as in Python, just before a
                // final newline; ^ matches start only (no MULTILINE).
                const bool ok = n->dollar
                    ? (p == cps.size() ||
                       (p == cps.size() - 1 && cps[p] == '\n'))
                    : (p == 0);
                if (ok) stack.push_back({n->cont, p});
                break;
            }
            case K::Lit:
                if (p < cps.size() && lit_match(n, cps[p])) stack.push_back({n->cont, p + 1});
                break;
            case K::Class:
                if (p < cps.size() && class_match(n, cps[p])) stack.push_back({n->cont, p + 1});
                break;
            case K::Alt:
                for (auto it = n->branches.rbegin(); it != n->branches.rend(); ++it) {
                    stack.push_back({*it, p});
                }
                break;
            case K::Seq:
                // Items form a linear chain via `cont`; seed only the first.
                // Pushing all items would make each an independent path and
                // produce phantom matches from items that can match empty.
                stack.push_back({n->items.front(), p});
                break;
            case K::Lookahead: {
                size_t q = p;
                const bool ok = first_match(n->child, p, cps, q, work);
                if (n->neg ? !ok : ok) stack.push_back({n->cont, p});
                break;
            }
            case K::Quant: {
                // Forward pass: match the child up to `max` times, recording a
                // checkpoint after each successful repetition.
                std::vector<size_t> checks;
                size_t cur = p;
                unsigned k = 0;
                while (k < n->max) {
                    size_t next = cur;
                    if (!first_match(n->child, cur, cps, next, work)) break;
                    ++k;
                    checks.push_back(next);  // == cur for a zero-width child
                    // A zero-width child (lookahead, anchor) cannot advance:
                    // one repetition satisfies min and the loop stops. This
                    // is how (?=a)+ matches empty, as in Python.
                    if (next == cur) break;
                    cur = next;
                }
                if (checks.size() < n->min) break;
                const size_t lo = (n->min == 0) ? 0 : n->min - 1;
                // Continuations in preference order on the LIFO stack:
                // greedy = most repetitions first; lazy = fewest first
                // (empty match runs first when min == 0).
                if (n->lazy) {
                    for (size_t idx = checks.size(); idx-- > lo;) {
                        stack.push_back({n->cont, checks[idx]});
                    }
                    if (n->min == 0) stack.push_back({n->cont, p});
                } else if (n->possessive) {
                    // Possessive: commit to the maximum repetition count; no
                    // give-back checkpoints (a++a does not match "aa").
                    stack.push_back({n->cont, checks.empty() ? p : checks.back()});
                } else {
                    if (n->min == 0) stack.push_back({n->cont, p});
                    for (size_t idx = lo; idx < checks.size(); ++idx) {
                        stack.push_back({n->cont, checks[idx]});
                    }
                }
                break;
            }
        }
    }
    return false;
}

// Links the `cont` pointers the matcher follows. `cont` is what runs after
// `n` completes; `terminal` is the single End node every chain ends at.
// Quant/Lookahead children are matched via first_match(child, ...), which
// only succeeds at `terminal`, so their chains terminate there directly.
void link_cont(Node* n, Node* cont, Node* terminal) {
    switch (n->kind) {
        case K::End:
            break;  // terminal reached; matcher returns here, cont unused
        case K::Zero:
        case K::Lit:
        case K::Class:
        case K::Anchor:
            n->cont = cont;
            break;
        case K::Alt:
            for (Node* b : n->branches) link_cont(b, cont, terminal);
            break;
        case K::Seq:
            for (size_t k = 0; k < n->items.size(); ++k) {
                link_cont(n->items[k],
                          k + 1 < n->items.size() ? n->items[k + 1] : cont,
                          terminal);
            }
            break;
        case K::Quant:
        case K::Lookahead:
            n->cont = cont;
            link_cont(n->child, terminal, terminal);
            break;
    }
}

// ---------------------------------------------------------------------------
// Parser
// ---------------------------------------------------------------------------

struct Parser {
    const std::string& p;
    RegexSplitter::Impl* impl;
    size_t i = 0;
    bool ci = false;

    Parser(const std::string& pattern, RegexSplitter::Impl* im)
        : p(pattern), impl(im) {}

    [[noreturn]] void fail(const std::string& what) const {
        const size_t n = std::min<std::size_t>(8, p.size() - i);
        throw std::runtime_error("RegexSplitter: " + what + " (pattern: " + p +
                                 " ...at: " + p.substr(i, n) + ")");
    }

    Node* make_node(K kind) {
        auto node = std::make_unique<Node>();
        node->kind = kind;
        Node* raw = node.get();
        impl->pool.push_back(std::move(node));
        return raw;
    }

    static CMem cm_cp(uint32_t cp) {
        CMem m;
        m.t = CMem::T::Cp;
        m.a = cp;
        return m;
    }

    static CMem cm_ucls(int ucls, bool neg) {
        CMem m;
        m.t = CMem::T::UClass;
        m.ucls = ucls;
        m.ucls_neg = neg;
        return m;
    }

    // Parses "\\p{NAME}" with p[open] == '{'; returns (ucls, index just past
    // the closing '}').
    std::pair<int, size_t> parse_ucls_term(size_t open) {
        size_t j = open + 1;
        std::string name;
        while (j < p.size() && p[j] != '}') name.push_back(p[j++]);
        if (j >= p.size()) fail("unterminated \\p{...}");
        ++j;  // past '}'
        if (name == "L") return {0, j};
        if (name == "N") return {1, j};
        if (name == "M") return {2, j};
        if (name == "Lu") return {4, j};
        if (name == "Lt") return {5, j};
        if (name == "Lm") return {6, j};
        if (name == "Ll") return {7, j};
        if (name == "Lo") return {8, j};
        if (name == "P") return {9, j};
        if (name == "S") return {10, j};
        fail("only \\p{L}, \\p{N}, \\p{M}, \\p{Lu}, \\p{Lt}, \\p{Lm}, \\p{Ll}, "
             "\\p{Lo}, \\p{P}, \\p{S} are supported");
        return {-1, j};
    }

    Node* uclass_node(int ucls, bool negated) {
        auto node = make_node(K::Class);
        node->ci = ci;
        node->members.push_back(cm_ucls(ucls, negated));
        return node;
    }

    Node* parse_top() {
        Node* root = parse_alt();
        if (i < p.size()) fail("trailing characters after pattern");
        return root;
    }

    Node* parse_alt() {
        std::vector<Node*> branches;
        branches.push_back(parse_seq());
        while (i < p.size() && p[i] == '|') {
            ++i;
            branches.push_back(parse_seq());
        }
        if (branches.size() == 1) return branches[0];
        auto node = make_node(K::Alt);
        node->branches = std::move(branches);
        return node;
    }

    Node* parse_seq() {
        std::vector<Node*> items;
        while (i < p.size() && p[i] != '|' && p[i] != ')') {
            items.push_back(parse_repeat());
        }
        if (items.empty()) return make_node(K::End);
        if (items.size() == 1) return items[0];
        auto node = make_node(K::Seq);
        node->items = std::move(items);
        return node;
    }

    Node* parse_repeat() {
        // A quantifier-start char at atom position means the previous
        // quantifier was doubled ("a**", "a?*", ...): invalid.
        if (i < p.size() && std::strchr("?*+{", p[i]) != nullptr) {
            fail("multiple repeat");
        }
        Node* atom = parse_atom();
        if (i >= p.size()) return atom;
        const char c = p[i];
        unsigned min = 1;
        unsigned max = 1;
        bool quant = false;
        if (c == '?') {
            min = 0;
            max = 1;
            quant = true;
            ++i;
        } else if (c == '*') {
            min = 0;
            max = 0xFFFFFFFFu;
            quant = true;
            ++i;
        } else if (c == '+') {
            min = 1;
            max = 0xFFFFFFFFu;
            quant = true;
            ++i;
        } else if (c == '{') {
            size_t j = i + 1;
            unsigned lo = 0;
            unsigned hi = 0;
            bool ok = false;
            while (j < p.size() && p[j] >= '0' && p[j] <= '9') {
                lo = lo * 10 + static_cast<unsigned>(p[j] - '0');
                ++j;
            }
            if (j < p.size() && p[j] == '}') {
                hi = lo;
                ok = true;
            } else if (j < p.size() && p[j] == ',') {
                ++j;
                if (j < p.size() && p[j] == '}') {
                    hi = 0xFFFFFFFFu;
                    ok = true;
                } else {
                    while (j < p.size() && p[j] >= '0' && p[j] <= '9') {
                        hi = hi * 10 + static_cast<unsigned>(p[j] - '0');
                        ++j;
                    }
                    if (j < p.size() && p[j] == '}') ok = true;
                }
            }
            if (!ok || (hi != 0xFFFFFFFFu && hi < lo)) fail("bad {n,m} quantifier");
            min = lo;
            max = hi;
            quant = true;
            i = j + 1;
        }
        if (!quant) return atom;
        bool lazy = false;
        bool possessive = false;
        if (i < p.size() && p[i] == '?') {
            lazy = true;
            ++i;
        } else if (i < p.size() && p[i] == '+') {
            possessive = true;  // a++ / a*+ / a{2,}+ : no give-back
            ++i;
        }
        if (i < p.size() && std::strchr("?*+{", p[i]) != nullptr) {
            fail("multiple repeat");
        }
        auto node = make_node(K::Quant);
        node->child = atom;
        node->min = min;
        node->max = max;
        node->lazy = lazy;
        node->possessive = possessive;
        return node;
    }

    Node* parse_atom() {
        if (i >= p.size()) fail("unexpected end of pattern");
        const char c = p[i];
        if (c == '(') return parse_group();
        if (c == '[') return parse_class();
        if (c == '\\') return parse_escape();
        if (c == '^' || c == '$') {
            auto node = make_node(K::Anchor);
            node->dollar = (c == '$');
            ++i;
            return node;
        }
        if (c == '.' ) fail("the '.' wildcard is not supported");
        if (c == ')' || c == '|' || c == ']') fail("unexpected '" + std::string(1, c) + "'");
        size_t n = i;
        const uint32_t cp = utf8_next(p, n);
        i = n;
        auto node = make_node(K::Lit);
        node->cp = cp;
        node->ci = ci;
        return node;
    }

    Node* parse_group() {
        ++i;  // '('
        if (i >= p.size() || p[i] != '?') {
            Node* body = parse_alt();
            return finish_group(body);
        }
        if (i + 1 >= p.size()) fail("unterminated group");
        const char d = p[i + 1];
        if (d == ':') {
            i += 2;
            return finish_group(parse_alt());
        }
        if (d == '=') {
            i += 2;
            return parse_lookahead(false);
        }
        if (d == '!') {
            i += 2;
            return parse_lookahead(true);
        }
        if (d == 'i') {
            if (i + 2 < p.size() && p[i + 2] == ':') {
                i += 3;
                const bool saved = ci;
                ci = true;
                Node* body = parse_alt();
                ci = saved;
                return finish_group(body);
            }
            if (i + 2 < p.size() && p[i + 2] == ')') {
                // Unscoped (?i): case-insensitivity for the rest of the
                // pattern (the parser carries `ci` across branches).
                i += 3;
                ci = true;
                return make_node(K::Zero);
            }
            fail("unsupported (?i...) group; use (?i) or (?i:...)");
        }
        fail("unsupported group extension");
        return nullptr;
    }

    Node* finish_group(Node* body) {
        if (i >= p.size() || p[i] != ')') fail("missing ')'");
        ++i;
        // An empty group body parses to an End node, but End is the matcher's
        // "match complete" terminal — only right at top level or as an empty
        // alternation branch. Inside a group it must continue into the
        // pattern tail (a(?:)b still has to match the b).
        if (body->kind == K::End) body = make_node(K::Zero);
        return body;
    }

    Node* parse_lookahead(bool negative) {
        Node* body = parse_alt();
        if (i >= p.size() || p[i] != ')') fail("missing ')' in lookahead");
        ++i;
        auto node = make_node(K::Lookahead);
        node->child = body;
        node->neg = negative;
        return node;
    }

    // Escape outside a character class -> a Lit node.
    Node* parse_escape() {
        ++i;  // '\\'
        if (i >= p.size()) fail("dangling backslash");
        const char c = p[i];
        uint32_t lit = 0;
        bool have_lit = false;
        switch (c) {
            case 'n': lit = '\n'; have_lit = true; break;
            case 'r': lit = '\r'; have_lit = true; break;
            case 't': lit = '\t'; have_lit = true; break;
            case 'f': lit = '\f'; have_lit = true; break;
            case 'v': lit = '\v'; have_lit = true; break;
            case '\\': lit = '\\'; have_lit = true; break;
            case 's':
                ++i;
                return uclass_node(3, false);
            case 'S':
                ++i;
                return uclass_node(3, true);
            case 'p':
                if (i + 1 < p.size() && p[i + 1] == '{') {
                    const auto [ucls, end] = parse_ucls_term(i + 1);
                    i = end;
                    return uclass_node(ucls, false);
                }
                fail("unsupported \\p escape");
            case 'P':
                if (i + 1 < p.size() && p[i + 1] == '{') {
                    const auto [ucls, end] = parse_ucls_term(i + 1);
                    i = end;
                    return uclass_node(ucls, true);
                }
                fail("unsupported \\P escape");
            default:
                break;
        }
        if (have_lit) {
            ++i;
            auto node = make_node(K::Lit);
            node->cp = lit;
            node->ci = ci;
            return node;
        }
        // Backslash before an ordinary character = the character itself.
        size_t n = i;
        const uint32_t cp = utf8_next(p, n);
        i = n;
        auto node = make_node(K::Lit);
        node->cp = cp;
        node->ci = ci;
        return node;
    }

    // One class member (literal, range endpoint, or property class).
    CMem parse_member() {
        if (i >= p.size()) fail("unterminated character class");
        const char c = p[i];
        if (c == '\\') {
            ++i;
            if (i >= p.size()) fail("dangling backslash");
            const char e = p[i];
            switch (e) {
                case 'n': ++i; return cm_cp('\n');
                case 'r': ++i; return cm_cp('\r');
                case 't': ++i; return cm_cp('\t');
                case 'f': ++i; return cm_cp('\f');
                case 'v': ++i; return cm_cp('\v');
                case '\\': ++i; return cm_cp('\\');
                case ']': ++i; return cm_cp(']');
                case '^': ++i; return cm_cp('^');
                case '-': ++i; return cm_cp('-');
                case 's': ++i; return cm_ucls(3, false);
                case 'S': ++i; return cm_ucls(3, true);
                case 'p':
                    if (i + 1 < p.size() && p[i + 1] == '{') {
                        const auto [ucls, end] = parse_ucls_term(i + 1);
                        i = end;
                        return cm_ucls(ucls, false);
                    }
                    fail("unsupported \\p escape");
                case 'P':
                    if (i + 1 < p.size() && p[i + 1] == '{') {
                        const auto [ucls, end] = parse_ucls_term(i + 1);
                        i = end;
                        return cm_ucls(ucls, true);
                    }
                    fail("unsupported \\P escape");
                default: {
                    size_t n = i;
                    const uint32_t cp = utf8_next(p, n);
                    i = n;
                    return cm_cp(cp);
                }
            }
        }
        size_t n = i;
        const uint32_t cp = utf8_next(p, n);
        i = n;
        return cm_cp(cp);
    }

    Node* parse_class() {
        ++i;  // '['
        auto node = make_node(K::Class);
        node->ci = ci;
        if (i < p.size() && p[i] == '^') {
            node->negated = true;
            ++i;
        }
        bool first = true;
        while (i < p.size() && p[i] != ']') {
            CMem m = parse_member();
            // A '-' after the first member opens a range — unless it is the
            // last character (a literal '-') or the first member was itself a
            // literal '-' (range start, e.g. "-z").
            const bool range_open =
                (i < p.size() && p[i] == '-' && i + 1 < p.size() && p[i + 1] != ']') ||
                (first && m.t == CMem::T::Cp && m.a == '-' && i < p.size() &&
                 p[i] != ']' && p[i] != '-');
            if (range_open) {
                if (p[i] == '-') ++i;
                CMem m2 = parse_member();
                if (m.t == CMem::T::UClass || m2.t == CMem::T::UClass) {
                    fail("ranges involving \\p or \\s classes are not supported");
                }
                if (m2.a < m.a) fail("inverted character-class range");
                m.t = CMem::T::Range;
                m.b = m2.a;
            }
            node->members.push_back(m);
            first = false;
        }
        if (i >= p.size()) fail("unterminated character class");
        ++i;  // ']'
        if (node->members.empty()) fail("empty character class");
        return node;
    }
};

}  // namespace

// ---------------------------------------------------------------------------
// RegexSplitter
// ---------------------------------------------------------------------------

RegexSplitter::~RegexSplitter() = default;

RegexSplitter::RegexSplitter(RegexSplitter&&) noexcept = default;
RegexSplitter& RegexSplitter::operator=(RegexSplitter&&) noexcept = default;

RegexSplitter::RegexSplitter(std::string pattern) : impl_(std::make_unique<Impl>()) {
    impl_->pattern = std::move(pattern);
    Parser parser(impl_->pattern, impl_.get());
    impl_->root = parser.parse_top();
    // One shared terminal End node; every cont chain ends at it.
    auto terminal = std::make_unique<Node>();
    Node* term_raw = terminal.get();
    impl_->pool.push_back(std::move(terminal));
    link_cont(impl_->root, term_raw, term_raw);
}

std::vector<std::pair<std::size_t, std::size_t>> RegexSplitter::find(
    const std::string& text) const {
    std::vector<uint32_t> cps;
    std::vector<std::size_t> byte_of;
    cps.reserve(text.size());
    byte_of.reserve(text.size());
    for (size_t i = 0; i < text.size();) {
        size_t n = i;
        cps.push_back(utf8_next(text, n));
        byte_of.push_back(i);
        i = n;
    }

    std::vector<std::pair<std::size_t, std::size_t>> out;
    const auto byte_at = [&](size_t pos) {
        return (pos < byte_of.size()) ? byte_of[pos] : text.size();
    };
    size_t search = 0;
    size_t work = 0;
    // `start` may reach cps.size(): finditer also yields the empty match at
    // the end of the string (e.g. "x*" over "ab" matches at 0, 1, and 2).
    while (search <= cps.size()) {
        bool found = false;
        for (size_t start = search; start <= cps.size(); ++start) {
            size_t end = 0;
            if (first_match(impl_->root, start, cps, end, &work)) {
                if (end == start) {
                    out.push_back({byte_at(start), byte_at(start)});
                    search = start + 1;  // empty match: advance one code point
                } else {
                    out.push_back({byte_at(start), byte_at(end)});
                    search = end;
                }
                found = true;
                break;
            }
        }
        if (!found) break;
        if (search > cps.size()) break;  // trailing empty match consumed
    }
    return out;
}

std::vector<std::pair<std::size_t, std::size_t>> RegexSplitter::split(
    const std::string& text, SplitBehavior behavior) const {
    const auto spans = find(text);
    if (behavior == SplitBehavior::Isolated) return spans;
    std::vector<std::pair<std::size_t, std::size_t>> out;
    size_t prev = 0;
    for (const auto& [s, e] : spans) {
        if (s > prev) out.push_back({prev, s});
        prev = e;
    }
    if (prev < text.size()) out.push_back({prev, text.size()});
    return out;
}

}  // namespace tekom::tokenizer
