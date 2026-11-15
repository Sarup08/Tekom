#pragma once
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace tekom {
namespace gbnf {

/**
 * @brief GBNF grammar parse/match error.
 *
 * The message carries the rule name and source offset of the failure.
 */
class error : public std::runtime_error {
public:
    explicit error(std::string what) : std::runtime_error(std::move(what)) {}
};

/**
 * @brief A parsed GBNF grammar plus the NFA matcher for constrained decoding.
 *
 * Semantics follow llama.cpp's GBNF implementation (reference/llama.cpp/src/
 * llama-grammar.cpp): a grammar is a set of rules, each a list of alternatives,
 * each alternative a sequence of elements. Matching advances a set of pushdown
 * stacks one codepoint at a time over a token's decoded text; a token is a
 * valid continuation iff at least one stack survives consuming it. An empty
 * stack in a state marks a derivation that fully consumed the root rule
 * (grammar complete) — the caller may then offer its end-of-generation token.
 *
 * Supported syntax:
 *   rule  := symbol ':=' alt ('|' alt)*     (a rule ends at a newline)
 *   alt   := sequence of elements
 *   element :=
 *       '"' literal '"'    escapes \" \\ \n \t \r \xXX \uXXXX \UXXXXXXXX \[ \] \-
 *     | '[' class ']'      codepoints; '-' ranges; leading '^' negates
 *     | '.'                any codepoint
 *     | symbol             rule reference (name: [A-Za-z0-9_-]+)
 *     optionally followed by a repetition: ? * + {n} {n,m} {n,} {,m}
 *   '|' inside a sequence; '(' grouping ')'; '#' line comments. Newlines are
 *   only allowed inside '(' ')'. Token-id elements (<[id]>, <name>) are not
 *   supported (the GBNF core is text-based); they throw.
 *
 * A grammar is parsed once and treated as immutable. States reference
 * alternatives by index into this grammar, so the grammar must outlive every
 * state derived from it.
 */
class grammar {
public:
    /** A match position: element index within an alternative. */
    struct pos {
        uint32_t alt = 0;
        uint32_t index = 0;
        bool operator==(const pos& o) const {
            return alt == o.alt && index == o.index;
        }
    };
    /** A pushdown stack: the element to match next is at the back. */
    using stack = std::vector<pos>;
    /** A matcher state: the deduplicated set of live stacks. */
    using state = std::vector<stack>;

    /**
     * @brief Parse a GBNF grammar.
     * @throws error (rule name + offset) on bad syntax, an undefined rule
     *         reference, or a missing 'root' rule.
     */
    static grammar parse(const std::string& src);

    /** Initial state: the root rule's alternatives at their first element. */
    state initial() const;

    /**
     * @brief Advance the state by one token's decoded text (valid UTF-8).
     *
     * Empty result = the token is not a valid continuation of any live
     * derivation. Stacks that already completed the root rule are carried
     * through unchanged, so completion is sticky across sampling steps.
     */
    state advance(const state& s, const std::string& token) const;

    /**
     * True iff some live derivation in the state fully consumes the token
     * (ending at a continuation or completing the root). Derivations that
     * already completed before this token (carried empty stacks) do not
     * count — they only mark completion, they consume nothing.
     */
    bool accepts(const state& s, const std::string& token) const;

    /** True iff some stack in the state has fully consumed the root rule. */
    bool complete(const state& s) const;

    /** Number of rules (named + synthesized), for diagnostics. */
    uint32_t n_rules() const { return static_cast<uint32_t>(rule_alts_.size()); }

    // Element storage. Public (not friended) so the parser/builder in
    // gbnf.cpp can accumulate the grammar before construction.
    struct element {
        enum kind_t : uint8_t { char_cp, char_class, char_any, rule_ref };
        kind_t kind = char_cp;
        uint32_t value = 0;  // codepoint (char_cp) or rule id (rule_ref)
        std::vector<std::pair<uint32_t, uint32_t>> ranges;  // char_class
        bool negated = false;  // char_class
    };
    struct alt {
        std::vector<element> elements;
    };

private:
    grammar(std::vector<alt> alts, std::vector<std::vector<uint32_t>> rule_alts,
            uint32_t root_rule)
        : alts_(std::move(alts)), rule_alts_(std::move(rule_alts)), root_rule_(root_rule) {}

    bool match(const element& el, uint32_t cp) const;
    std::vector<stack> normalize(const stack& st) const;

    std::vector<alt> alts_;
    std::vector<std::vector<uint32_t>> rule_alts_;  // rule id -> alternative ids
    uint32_t root_rule_ = 0;
};

}  // namespace gbnf
}  // namespace tekom
