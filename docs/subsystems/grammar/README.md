# Grammar subsystem (GBNF)

**Files:**

| File | Responsibility |
|------|----------------|
| `include/tekom/grammar/gbnf.h` | `tekom::gbnf::grammar` — parsed GBNF grammar + NFA matcher API |
| `src/grammar/gbnf.cpp` | GBNF parser, rule-reference normalization, pushdown-stack matcher, left-recursion check |

Built as the `tekom_grammar` static lib (links `tekom_tokenizer` for `utf8_decode`);
`tekom_model` links it. Consumed by `llama_sampler::apply_grammar()` (B4 — GBNF
constrained decoding, see `model/README.md`).

## Purpose

Parse a GBNF (GGML BNF) grammar and track, during token generation, whether the
generated text so far is a valid prefix of the grammar — so the sampler can mask
logits down to the tokens that keep it valid. Semantics follow llama.cpp's GBNF
implementation (`reference/llama.cpp/src/llama-grammar.cpp` — gitignored reference
checkout):

- **State** = a deduplicated set of pushdown stacks. A stack is a chain of
  `(alternative, element-index)` frames; the frame to match next is at the back.
  **An empty stack marks a derivation that fully consumed the root rule** — a
  state with any empty stack is *complete*, and the caller may then offer its
  end-of-generation token.
- **Parse** (once, immutable): rules are `name ::= alt ('|' alt)*` ending at a
  newline; elements are string literals (escaped, expanded to one char element
  per codepoint), char classes (codepoint ranges, leading `^` negates), `.` (any
  codepoint), and rule references (`[A-Za-z0-9_-]+`). Repetitions `? * + {n} {n,m}
  {n,} {,m}` are rewritten at parse time into anonymous recursive rules
  (`S*` → `S' ::= S S' | ε`, `S+` → `S S'`, `S?` → `S' ::= S | ε`, bounded
  unroll for `{m,n}`). `#` comments, leading-`|` empty alternatives (`ws ::= | " "`),
  and `(` `)` grouping (newlines allowed only inside a group) are supported.
  Parse failures — bad syntax, unknown escape, reversed/empty class, an
  undefined rule reference, a missing `root` rule, and **left recursion** (which
  would make the reference expansion below diverge; detected with llama.cpp's
  may-derive-empty + in-progress scan) — throw `gbnf::error` with rule name and
  offset.
- **Match**: rule references are expanded lazily by `normalize()` (pop exhausted
  alternatives, branch on each alternative of a referenced rule — empty
  alternatives are ε), so matching never pre-expands the grammar. `advance(state,
  token)` walks the token's codepoints (valid UTF-8 — tekom's token texts are
  always well-formed, so there is no partial-UTF-8 state) against the top element
  of each live stack; a token is a valid continuation iff at least one stack
  survives. A token may consume any number of elements and cross rule-reference
  boundaries. Stacks that already completed are carried through unchanged, so
  completion is sticky across sampling steps; `accepts()` therefore advances the
  live (non-empty) stacks only — a carried empty stack marks completion, it does
  not by itself accept a new token.
- **Sanity caps** (mirroring the reference): 4096 rules per `{n,m}`, 65536 total
  rules, 64 group-nesting levels, 9-digit repeat counts.

## API

```cpp
auto g = gbnf::grammar::parse(src);        // throws gbnf::error
auto s = g.initial();                      // root rule's first elements
s = g.advance(s, token_text);              // empty result = token not allowed
g.accepts(s, token_text);                  // live derivations only
g.complete(s);                             // any derivation finished the root
```

## Gaps / caveats

- **No memoization**: each `accepts`/`advance` re-normalizes from scratch; cost
  per decode step is roughly `vocab × (live stacks × token codepoints)`. Fine for
  real grammars (the JSON GBNF's live-stack count stays small); if it ever shows
  up in a profile, cache `(state, token) → allowed/post-state`.
- **Token elements unsupported**: `<[id]>` / `<name>` grammar elements (llama.cpp
  also parses these against a tokenizer) throw — the GBNF core here is
  text-based, and tekom's token texts are the match target.
- **No lazy triggers / mid-generation rule switches**, and **user grammars are not
  prefilled** (generation starts from the root; matches the reference's handling
  of user-supplied grammars).
- **Sampler-side, not grammar-side**: the EoG rule (token `0` + the tokenizer's
  `eos_token_id()` allowed only when complete) and the full-vocab token-text
  table live in `llama_sampler` (`model/`), since they need the tokenizer.
