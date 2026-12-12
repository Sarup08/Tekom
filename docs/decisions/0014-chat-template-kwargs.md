# 0014. chat_template_kwargs passthrough (per-request template context)

**Status:** Accepted
**Date:** 2026-12-10
**Deciders:** Sarup (request), Claude (implementation)
**Note:** numbered 0014 — 0013 is taken by the DFlash2 ADR on
`feat/dflash2-speculative` (merged to release-1 2026-12-12); this branch was
cut from release-1 before that merge.

## Context

tekom's chat-template renderer (`chat_template.h/.cpp`, the Jinja2-3.1.6-semantics
port) exposed exactly three context variables: `messages`,
`add_generation_prompt`, `add_special_tokens`. Real model templates expect more.
The Inkling-2 GGUF template (extracted during the DFlash2 phase-4 verification)
reads `reasoning_effort` — a string key of an effort map or a float, defaulting
to 0.9 when undefined — and optionally `tools`. Upstream llama.cpp solves this
with a per-request passthrough:

- `tools/server/server-common.cpp` (`oaicompat_chat_params_parse`): the request
  field `"chat_template_kwargs"` (a JSON object) lands in
  `inputs.chat_template_kwargs`; values are kept as JSON text and re-parsed at
  apply time. The `enable_thinking` kwarg additionally overrides the server's
  thinking flag (a string value throws).
- `common/chat.cpp` (`common_chat_templates_apply_jinja` +
  `common_chat_template_direct_apply_impl`): the template context is built as
  `{messages, bos_token, eos_token, enable_thinking, tools?, add_generation_prompt?,
  ...extra_context}` where `extra_context` starts as `{datetime, date_string}` and
  every kwarg is merged in **over** the built-ins (`json::parse`d).

The Anthropic route passes the field through too
(`server-chat.cpp`, `convert_anthropic_to_oai`). Without this, tekom could not
reproduce the Inkling pin input under a non-default `reasoning_effort`, and any
template variable beyond the three built-ins silently resolved to `undefined`.

## Decision

Mirror the upstream contract with the minimum surface that fits this codebase:

1. **Raw JSON-object text is the carrier.** `render_chat_template` and
   `build_chat_prompt` gain a trailing `const std::string& template_kwargs_json = ""`
   parameter. The server extracts the request's `"chat_template_kwargs": {...}`
   substring verbatim and forwards it; the renderer parses it. Chosen over a
   typed-variant API because it keeps full JSON fidelity (arrays/objects — e.g.
   a `tools` list — survive, matching upstream's `json::parse` per member), puts
   the parsing next to the renderer's own `Value` model, and keeps the server
   change to one small extractor.
2. **Strict parse, loud failure at the trust boundary.** The renderer's JSON
   parser accepts exactly JSON: objects, arrays, strings (with `\uXXXX` incl.
   surrogate pairs), `true`/`false`/`null`, numbers (integral → INT, otherwise
   DOUBLE; integrals beyond int64 fall back to DOUBLE rather than misreporting
   valid JSON as malformed). Recursion is depth-capped (64) — request bodies
   are untrusted input and unbounded nesting would be a stack-overflow vector.
   Malformed JSON, a non-object top level, or trailing garbage throws
   `std::runtime_error`. `build_chat_prompt` keeps its never-throws contract: a
   throw there falls back to the legacy `role: content\n` format (same documented
   behavior as unsupported template syntax).
3. **Merge order: extras override built-ins.** kwargs are defined after
   `messages`/`add_generation_prompt`/`add_special_tokens`, so a same-named kwarg
   wins — upstream's `extra_context`-over-context order.
4. **Server extraction is lenient, matching the file's style.** One file-local
   `extract_json_object(body, key)` (balanced-brace scan, string/escape aware)
   runs in both `parse_chat_request` and `parse_anthropic_request`; missing field,
   non-object value, or unbalanced braces yield "" (no kwargs). Both chat-prompt
   call sites (`handle_chat_completions`, `handle_messages`) forward it.
   `/v1/completions` renders no template, so the field has no effect there.
5. **No server-side `enable_thinking`/`reasoning_effort` special cases.** Upstream
   special-cases them to drive its reasoning *parsing* (reasoning_content
   splitting), which tekom does not implement yet; the generic passthrough covers
   both knobs for templates. Deliberately out of scope, recorded as a gap.

## Consequences

**Positive**

- Per-request control of template variables (`reasoning_effort`,
  `enable_thinking`, future `tools`) — the Inkling pin input becomes
  reproducible under any effort level.
- Full JSON fidelity means a `tools`-style kwargs list works the moment
  server-side tools land; no API change needed then.
- The renderer's JSON contract is unit-tested directly (tests 17–24 in
  `tests/tokenizer/test_chat_template.cpp`) and verified against the real
  Inkling-2 GGUF template: byte-identical to python jinja2 3.1.6 across six
  cases (default 0.9, "low", "none" → 0, numeric 0.5, null → default, unknown
  key → both engines raise).

**Costs / limits (accepted)**

- `extract_json_object` is find-key style like every extractor in
  `server.cpp`: a literal `"chat_template_kwargs":` inside message *content*
  could misfire. Pre-existing weakness class of the naive parser, not new.
- The extractor has no unit-test seam (file-local static; the test server runs
  model-less, where kwargs are unobservable). Coverage is the renderer's JSON
  tests + review of the 20-line brace scanner.
- A kwargs object containing `"role":` could be picked up by the message
  scanner (it scans the whole body) — same pre-existing class as above.
- `bos_token`/`eos_token` (model-derived upstream) are still not supplied;
  templates reading them get `undefined`. No template in current scope does.
- Per-message extra keys (`reasoning_content`, `name`, `tool_calls`,
  `tool_call_id`) are still not passed — `ChatTemplateMessage` remains
  role+content. Inkling's template guards them with `is defined`, so rendering
  is correct; assistant-history replay with reasoning is a separate gap.

## Alternatives considered

- **Typed variant kwargs (`map<string, variant<bool,double,string>>`)** —
  rejected: drops arrays/objects (upstream fidelity), adds a type to the public
  header, and still needs scanning on the server side.
- **Server parses kwargs into pairs, renderer takes `map<string,string>` of JSON
  scalars** — rejected: pair-scanning on the server is the same work as the
  brace scan, with less fidelity (scalars only) and JSON parsing split across
  two subsystems.
- **HTTP 400 on malformed kwargs** — rejected: diverges from this file's
  lenient parse style and from `build_chat_prompt`'s documented fallback; the
  renderer still fails loudly where it matters (direct API + tests), and the
  fallback path is the established behavior for bad template input.
- **First-class `enable_thinking`/`reasoning_effort` request fields** —
  rejected for now (upstream maps them onto its reasoning parser, which tekom
  lacks); the generic passthrough already carries them. Revisit with the
  reasoning-parsing track.

## Verification

- `tests/tokenizer/test_chat_template.cpp` tests 17–24: scalars (string/int/
  float/negative/bool/null), `is defined` guard shape, nested arrays/objects,
  `\uXXXX` + surrogate-pair decoding (+ literal UTF-8 passthrough), built-in
  override, malformed/non-object/lone-surrogate/bad-escape/trailing-garbage
  throws + `build_chat_prompt` fallback, the Inkling effort-template shape
  (string key via map+trim, numeric via `float` filter, undefined/null → 0.9),
  and `build_chat_prompt` forwarding.
- Real-template parity: `.tmp/kwargs_parity.cpp` renders the extracted Inkling
  GGUF template (6868 B) against `.tmp/jinja2_parity.py` (python jinja2 3.1.6,
  `generation` tag swapped for an equivalent whitespace-control comment,
  `raise_exception` registered) — six cases byte-identical, THROW marker
  engine-agnostic.
- Full suite via `ctest -E smoke`; sanitizer lanes per the standing gate.