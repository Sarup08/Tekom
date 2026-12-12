# 0015. Server reasoning-content split (Inkling family)

**Status:** Accepted
**Date:** 2026-12-10
**Deciders:** Sarup (request), Claude (implementation)
**Note:** numbered 0015 — 0013/0014 are taken by ADRs on unmerged branches
(`feat/dflash2-speculative`, `feat/jinja-template-kwargs`); this branch was
cut from release-1 (which reaches 0012) before those merges.

## Context

tekom's server returned the raw detokenized continuation, so Inkling-family
models leaked their structural special tokens into `content` (phase-4
observation: `'.  Answer the ​\n\n<|content_thinking|>The user asks: ...'`
where upstream split the same generation into a `reasoning_content` field).
Upstream llama.cpp does the split with a per-family PEG parser
(`common/parsers/inkling.cpp`): an Inkling assistant turn is a list of blocks,
each closed by `<|end_message|>` —

```
<|message_model|><|content_thinking|>...<|end_message|>   -> reasoning
<|message_model|><|content_text|>...<|end_message|>       -> content
<|message_model|>NAME<|content_invoke_tool_json|>{...}<|end_message|> -> tool call
```

with `thinking_start_tag = <|content_thinking|>`, `thinking_end_tags =
{<|end_message|>}`, and the response exposing `reasoning_content` (message
field + SSE delta). This was recorded as a DFlash2 phase-4 follow-up
("reasoning-content parsing").

## Decision

A minimal, marker-based split — no PEG machinery:

1. **Header-only splitter** `include/tekom/server/reasoning_split.h`:
   `split_reasoning_content(text) -> {reasoning, content, found_markers}`.
   The marker set is hardcoded for the Inkling family (same per-family
   approach as upstream). A stream containing NEITHER `<|content_thinking|>`
   NOR `<|content_text|>` passes through untouched (`found_markers=false`) —
   every other model's response stays byte-identical to the pre-split
   behavior. An unterminated thinking span (generation truncated by
   max_tokens) takes the rest of the stream as reasoning. Structural tokens
   and tool blocks are dropped once markers are found (tekom's server has no
   tool support).
2. **`/v1/chat/completions` non-streaming:** `content` = the split content;
   `reasoning_content` is added to the message ONLY when markers were found
   and reasoning is non-empty (field absence keeps existing clients' shape).
3. **Streaming:** reasoning deltas (delta field `reasoning_content`) first,
   then content deltas; `build_stream_chunk` gained a `delta_field` parameter
   (default `"content"` — existing callers unchanged). Streaming is already
   post-generation (4-char slices of the full text), so the split is exact —
   no marker can straddle a chunk boundary.
4. **`/v1/messages` (Anthropic):** a `{"type":"thinking","thinking":...}`
   block precedes the text block when reasoning is present (Anthropic-native
   shape).
5. **`/v1/completions`:** no split — upstream keeps that endpoint raw too.
6. The demo-mode artifact heuristic runs BEFORE the split (demo text never
   contains markers; no interaction).

## Consequences

**Positive**

- Inkling-family generations present clean `content` + `reasoning_content`
  (message and SSE), matching the upstream contract clients expect.
- Marker-free streams are provably unaffected (pass-through) — the full
  existing suite (server tests, pins) stays green by construction.
- Header-only + unit-testable without a model; the response wiring is small
  and local.

**Costs / limits (accepted)**

- Tool-call blocks are DROPPED when markers are present (no tool support in
  tekom's server; a stream of only tool blocks has no think/text markers and
  passes through raw — documented inconsistency at an out-of-scope corner).
- Multiple thinking blocks concatenate into one `reasoning` string (no block
  boundaries); upstream's PEG parser keeps them as parts.
- Marker families are hardcoded per family (Inkling now; upstream does the
  same — other families would need their own constant sets or, better, a
  template-driven autoparser if tekom ever grows tool/thinking support
  broadly).
- The split is string-level on detokenized text: a model emitting the literal
  marker strings inside ordinary content would be misparsed — the same
  exposure upstream's parser has (special tokens are atomic at the tokenizer
  level, so this cannot happen for real special-token output).

## Alternatives considered

- **Full PEG/autoparser port** (upstream's machinery) — rejected: a large
  subsystem for one family's three markers; tekom has no tool support to
  parse into anyway.
- **Tokenizer-level stripping in `complete()`/detokenize** — rejected: the
  raw token stream is the engine's contract (scheduler, specs, tests pin
  tokens); output shaping belongs in the server's response layer.
- **Template-driven marker detection** (parse `tokenizer.chat_template` for
  reasoning markers, upstream-autoparser style) — rejected for now: heavier,
  and marker-in-stream detection is already model-specific enough; revisit
  with a second reasoning family.
- **Always emit `reasoning_content` (null when empty)** — rejected: changes
  the response shape for every model; conditional field keeps non-Inkling
  responses byte-identical.

## Verification

- 6 unit tests in `tests/server/test_server_tokenizer.cpp` (pass-through,
  thinking+text, text-only, interleaved concatenation, unterminated thinking,
  structural/tool dropping).
- Real-model e2e (tekom server + Inkling, chat + streaming): EXECUTED
  2026-12-12 (during the server-garble investigation) on Inkling-2-Mini
  UD-IQ1_M — the run surfaced two server-path bugs (scheduler row-0 admission
  6c14bff, SSE emit stride 9a43eb2, both fixed) and verified the split
  end-to-end (`reasoning_content` 187 tokens / `content` "Paris").