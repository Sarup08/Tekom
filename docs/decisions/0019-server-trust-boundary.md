# 0019. Server trust-boundary validation + request timeout

**Status:** Accepted
**Date:** 2026-12-12
**Deciders:** Sarup (request), Claude (implementation)

## Context

The three POST inference routes (`/v1/chat/completions`, `/v1/completions`,
`/v1/messages`) parsed bodies with string search and no validation:
`messages.empty()` was the only structural check. Two holes were demonstrated
in source:

1. A well-formed but mistyped body slipped through —
   `{"messages":[{"role":"user","content":123},{"role":"user","content":"hi"}]}`:
   the content extractor's find-quote ran wild onto the NEXT message's quote
   and accepted garbage content → **200 with a corrupted prompt**.
2. `/v1/completions` with neither `prompt` nor `messages` generated from an
   empty prompt → **200 with nonsense**.

Separately, `timeout_seconds` (config, default 300; `--timeout` flag) was
parsed but never applied: `run_inference`'s scheduler path blocked forever on
`fut.get()`, so a request queued behind a long generation could wedge a pool
worker indefinitely.

## Decision

1. **Trust-boundary gate** (`validate_request_body`, called from
   `handle_request` for the three POST routes only): the body must parse as a
   well-formed JSON **object** (reusing the tokenizer subsystem's `JsonParser`
   — recursive descent, throws on syntax errors, depth-capped at 256 against
   hostile nesting), and if it carries `messages`, that field must be an
   array of objects with string `role` and string `content`. A throw becomes
   **400** carrying the parser's message. The field extraction itself stays
   lenient by design — the gate is the validator, so the tested parse paths
   are untouched.
   - Text-only server: non-string `content` (e.g. Anthropic's
     array-of-blocks form) is now a loud 400 instead of being silently
     dropped mid-conversation.
2. **`/v1/completions` requires a prompt**: neither `prompt` nor a usable
   first message → **400** "No prompt or messages provided".
3. **Request timeout on the scheduler path**: `run_inference` waits on the
   completion future with `fut.wait_for(config_.timeout_seconds)`; expiry
   throws `server_timeout_error` → **504** in all three handlers. `timeout ≤ 0`
   disables the wait (unbounded, as before).

### Ceilings (deliberate)

- The timeout releases the **worker**; it does **not cancel** the queued
  request — the scheduler still runs it to completion and settles a promise
  nobody reads. A timed-out request therefore keeps occupying its KV slot
  until the scheduler reaches it.
- The direct path (`ctx_->complete()` when the scheduler is not running, e.g.
  `set_model` before `start`) has no seam and cannot be interrupted; the
  timeout guards the scheduler path only. Demo mode returns instantly.
- Trailing garbage after a valid JSON object is not rejected (the lenient
  extraction searches for known keys; harmless).

## Consequences

- Garbage, non-object, and mistyped bodies fail loudly with a useful 400
  instead of silently parsing to defaults or corrupted prompts.
- Anthropic clients sending array-form `content` get a clear 400 ("text-only
  server") instead of a conversation silently missing messages. Accepting and
  extracting text blocks from the array form is a feature, not hardening —
  it would land with vision/multimodal support on the chat path.
- Pool workers no longer wedge indefinitely behind a slow queue; clients get
  a retryable 504 at the configured deadline.
- No thread-architecture change; no new dependencies (`JsonParser` already
  ships in the repo and is linked into the server lib).

## Alternatives

- **Rewrite `parse_chat_request`/`parse_anthropic_request` on `JsonValue`**
  (type-check every field at extraction): rejected for now — larger blast
  radius on tested parse paths for coverage the demonstrated holes don't
  reach. Upgrade path if strictness beyond the messages shape is ever needed.
- **Scheduler-side request cancellation** for the timeout: rejected — a real
  architectural change (cancel API, slot release, batch-removal mid-decode);
  the `wait_for` ceiling covers the wedge without it.
- **Per-route validation inside each handler**: rejected — one gate in
  `handle_request` covers all three routes with one try/catch, and keeps the
  handlers focused on parsing what the gate already vetted.

## Verification

- `tests/server/test_server_validation.cpp` (10 cases, demo mode): gate
  rejects malformed JSON, non-object bodies, non-string/missing content,
  `messages` not an array, and the Anthropic route; valid chat/anthropic/
  completions requests still pass; completions requires prompt-or-messages.
  **RED×2 pre-gate** (the numeric-content two-message body and the
  prompt-less completions request both returned 200) → GREEN.
- Full suite 98/98 (`ctest -E smoke`).
- The timeout path itself has no live test: it needs a running scheduler with
  a deliberately stalled request, which has no synthetic seam — the code is a
  `wait_for` + throw, and the ceilings above are documented in source.