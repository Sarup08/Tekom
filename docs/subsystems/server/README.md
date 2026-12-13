# Server Subsystem

Embedded HTTP server exposing an OpenAI/Anthropic-compatible API on top of the runtime, plus a static web chat UI.

## Where the code lives

| File | Responsibility |
|------|----------------|
| `src/server/server.cpp` | `llama_server` — HTTP layer, routing, request parsing, response builders, tokenization, SSE streaming |
| `src/server/main_server.cpp` | `main()` entry point + CLI flag parsing |
| `src/server/web_ui.cpp` | Embedded web chat UI (HTML/CSS/JS) served at `GET /` |
| `include/tekom/server/server.h` | Public interface: `http_request`, `http_response`, `chat_completion_request`, `llama_server`, `server_config` |
| `include/tekom/server/web_ui.h` | `WebUI` static HTML accessor |

## Build

- Library target: `tekom_server` (STATIC) — links `tekom_runtime`.
- `main_server.cpp` (its own `main()`) is compiled into both `tekom_server` and the umbrella `tekom` lib.
- Executable target: `run_server` — `add_executable(run_server src/server/main_server.cpp)` linking the umbrella `tekom` lib, output to `build/bin/run_server`. Produced by the standard `cmake .. && make` flow. Run `build/bin/run_server -m <model.gguf>` to load a real model and serve; with no `-m` it runs in demo mode (synthetic logits, no real inference).

## Architecture

```
                    ┌──────────────────────────────────────┐
    main_server CLI │  llama_server (server_config)         │
    (getopt_long)   │   ├─ model_/ctx_/scheduler_ (runtime) │
                     │   ├─ http request/response handlers   │
                     │   ├─ tokenize()/detokenize()         │
                     │   │     │ real_tokenizer()           │
                     │   │     ├─ model tokenizer (loaded)  │
                     │   │     └─ identity/demo fallback    │
                     │   └─ set_model()                     │
                     └───────────────┬──────────────────────┘
                                    │ start()/server_loop()
                        raw bytes ← │ socket(AF_INET, SOCK_STREAM)
                                    │ non-blocking accept + read_full_request()
                                 ┌──┴────────────┐
                                 │ parse_http    │
                                 │ request()     │
                                 └──┬────────────┘
                                    │ handle_request()
                    ┌───────────────┼───────────────────────────────────────┐
                    │  /           │  /health  │ /v1/models  │ routing        │
                    │              │           │             │                │
              handle_root()     handle_health() handle_models()
                    │           (text "OK")   (models list)
              WebUI::get_html()
                    │
              handle_chat_completions() ─── ctx_->complete() (runtime)
              handle_completions()         parse_chat_request / parse_anthropic_request
              handle_messages()            build_* response helpers
                    │
                 SSE / JSON text
```

### Request lifecycle

1. `start_async()` loads the model (`llama_model::load()`), then `llama_model::load_tokenizer()` (so the server's `tokenize()`/`detokenize()` route through the real tokenizer), creates `llama_context` and `llama_scheduler`, then launches `server_loop()` on a dedicated thread. A vocab-size warning is emitted if the tokenizer vocab differs from `n_vocab`.
2. `server_loop()` sets up a non-blocking `AF_INET`/SOCK_STREAM socket (`SO_REUSEADDR`, `listen(128)`), then loops `accept()`ing connections and enqueues each fd on a bounded queue (`MAX_QUEUED_CONNECTIONS` = 64 — a full queue answers `503` and closes, so a request flood can't grow the in-process queue without bound).
3. A worker pool (`n_http_threads` workers, default 4) picks each fd: `accept_connection()` → `read_full_request()` → `parse_http_request()`. Inference endpoints (`/v1/chat/completions`, `/v1/completions`, `/v1/messages`) go through `run_inference()`, which submits a `COMPLETE` request to the `llama_scheduler` and blocks the worker on a promise-backed callback — the scheduler thread is the sole `ctx_` consumer, so no lock is needed; every other route is lock-free, so `/health` responds promptly while a generation is in flight (D6).
4. `handle_request()` → auth check → route → one of the `handle_*` methods → `resp.to_raw()` → `send()`.

### Networking (hand-rolled, no library)

- **`read_full_request()`** — loops `recv()` until headers (`\r\n\r\n`) and a `Content-Length`-bounded body are present. Enforces `MAX_REQUEST_SIZE` both up front (a `Content-Length` over the cap is rejected as 413 before the body is read) and on the buffered size. Each `recv()` has a `SO_RCVTIMEO` deadline and the whole request a wall-clock deadline, so a stalled or drip-feeding client can't wedge the single-threaded accept loop. Negative `Content-Length` is rejected (it used to cast to `SIZE_MAX`). Any throw from the read/handler path becomes a 413/500 response instead of escaping the server thread.
- **`parse_http_request()`** — splits request line → `method` + `path` (ignores HTTP version), parses header lines on `:`, extracts body after the header terminator.
- **Concurrent connections (D6):** the accept loop only accepts — each connection is handled by one of the `n_http_threads` pool workers (default 4) from the bounded queue. `stop()` order: close the listen socket → close queued fds → stop the scheduler (in-flight requests finish inside its loop; queued ones are error-settled via `error_callback`, so no worker blocks on a future forever) → join the workers. `parallel` sizes the `llama_scheduler` (admission cap) and the KV slot count, which the server starts at model load; concurrent inference requests queue there (priority-ordered) while their HTTP workers wait, and admitted ones run batched (D6-P3).

### Routing

| Route | Method | Handler | Output |
|-------|--------|---------|--------|
| `/` | GET | `handle_root` | Web UI HTML (`WebUI::get_html()`) |
| `/health` | GET | `handle_health` | `200` text `"OK"` |
| `/v1/models` | GET | `handle_models` | OpenAI model-list JSON |
| `/v1/chat/completions` | POST | `handle_chat_completions` | OpenAI chat completion (SSE or JSON) |
| `/v1/completions` | POST | `handle_completions` | OpenAI completions JSON |
| `/v1/messages` | POST | `handle_messages` | Anthropic messages JSON |

### Auth

`check_auth()` — if `api_key` is empty, auth is disabled (server runs open — logged as a warning at startup). Otherwise the `authorization` header (matched case-sensitively) must be `Bearer <key>` or the bare key.

### Request validation (trust boundary)

Before routing, the three POST inference bodies pass `validate_request_body` (2026-12-12, ADR 0019): the body must parse as a well-formed JSON **object** (the tokenizer subsystem's `JsonParser` — depth-capped against hostile nesting), and a `messages` field must be an array of objects with string `role` and string `content`. A violation is a **400** carrying the parser's message. The handlers' string-search extraction stays lenient by design — the gate is the validator. `/v1/completions` additionally 400s when neither a `prompt` nor a usable message is present. Pinned by `tests/server/test_server_validation.cpp`.

### Tokenization (real tokenizer, with demo fallback)

`tokenize()` / `detokenize()` route through the model's real tokenizer when one is loaded:

- `real_tokenizer()` returns `llama_model::tokenizer()` (an `ITokenizer` — the BPE/WordPiece/Unigram `Tokenizer`) when a model with a loaded tokenizer is present, else `null`.
- `tokenize()` — if `real_tokenizer()` is non-null it calls `encode(text)`; if a model is loaded but its tokenizer is unavailable it **throws** `std::runtime_error("Model loaded but tokenizer unavailable")` (never silently reverts); otherwise it falls back to the simplified identity/hash tokenizer.
- `detokenize()` / `tokens_to_text()` — same policy: `real_tokenizer()->decode()` when available, else the simplified fallback.

**Demo/identity fallback** (used only when no model is loaded):

- `init_vocab()` builds a synthetic vocabulary: `n_vocab_ = 32000` placeholder tokens `[token:N]` plus a handful of special tokens (`<s>`, `</s>`, `\n`, ` `).
- `tokenize()` — splits on whitespace, looks each word up in `vocab_`; unknown words fall back to a **hash** `std::hash<std::string>(word) % (n_vocab_-100) + 100`. Empty input → `[<s>]`.
- `detokenize()` / `tokens_to_text()` — reverse-map ids; generic ids degrade to `(id % 94) + 32` ASCII chars. Empty result → `"Hello! I am ready to assist you."`.

The fallback exists so the server still runs without a model/tokenizer file, but the real `Tokenizer` (`src/tokenizer/`) is the source of truth whenever a model is loaded.

### Streaming (SSE)

`build_stream_chunk()` emits `data: <json>\r\n\r\n` chunks; `handle_chat_completions()` sends a role chunk, then 4-char content chunks, then a `finish_reason: "stop"` chunk and `data: [DONE]`. Content type is `text/event-stream`.

## How a chat completion flows

```
POST /v1/chat/completions
  handle_request gate: validate_request_body()   (ADR 0019: 400 on garbage /
    non-object / mistyped message fields, before any parsing)
  parse_chat_request()            (also parse_anthropic_request for /v1/messages)
    └─ build prompt_text from messages (chat template via build_chat_prompt
       when the model carries one — embedded tokenizer.chat_template or a
       sibling tokenizer_config.json — else the hardcoded "role: content\n";
       the request's chat_template_kwargs object is forwarded as extra
       template context vars; on a template rendering failure the legacy
       format is used)
  tokenize(prompt_text)           (real tokenizer if model loaded; else identity/demo)
  build llama_sampling_params    (temperature/top_p/top_k/min_p/grammar/penalties — GBNF, enforced by the sampler; sampling defaults resolved from server_config, see below)
  run_inference(prompt_tokens, max_tokens, sampling)
    ├─ no model:  synthetic tokens from std::mt19937(42)   (demo mode)
    ├─ scheduler stopped (set_model before start): direct ctx_->complete()
    └─ scheduler running: submit COMPLETE request, block on promise-backed
       future; shutdown drain settles it with an error → 500
  tokens_to_text(generated)     (real decode if model loaded; else identity/demo)
  [post-process: if output is >70% repeated chars or contains "77",
     replace with a canned "tekom engine" success string (demo mode only)]
  stream? → SSE chunks : JSON chat.completion
```

`/v1/completions` (legacy) uses the same `parse_chat_request()`: a top-level
`"prompt"` string field sets the prompt, else the first message's content.

Chat prompt building is shared by `/v1/chat/completions` and `/v1/messages`: when the
model carries a chat template it is rendered (via `build_chat_prompt`,
`add_generation_prompt=true`) — this is the correct chat-message format and applies
both the model's own special-token layout and the template's generation-prompt tail.
When the template is absent, or fails to render (e.g. an unsupported structural
tag such as `{% include %}`, or a malformed expression), the server falls back to
the legacy hardcoded `role: content\n` format, so the server stays usable on
models whose templates are outside the supported subset.

Both endpoints accept a llama.cpp-style `"chat_template_kwargs"` JSON object
(2026-12-10, ADR 0014): its members are exposed to the template as extra context
variables (`reasoning_effort`, `enable_thinking`, `tools`, …) with full JSON
fidelity (scalars, arrays, objects). Extraction is lenient — missing field,
non-object value or unbalanced braces mean "no kwargs", matching this server's
find-key parse style — while malformed JSON inside the object makes the renderer
throw, which lands in the documented legacy fallback above. `/v1/completions`
renders no template, so the field has no effect there.

Output parsing (2026-12-10, ADR 0015): Inkling-family generations
(`<|content_thinking|>`/`<|content_text|>`/`<|end_message|>` markers) are
split into `reasoning_content` (chat `message` field; SSE delta field, emitted
before content deltas) and clean `content`; `/v1/messages` prepends a
`{"type":"thinking"}` block. Streams without those markers pass through
byte-identical to the old behavior, and `/v1/completions` stays raw (upstream
parity). Tool blocks are dropped when markers are present (no tool support).

`/v1/messages` uses `parse_anthropic_request()`, which tracks each
message's role/content by position (an N-message body yields N distinct
messages). Array-form `"content"` blocks (Anthropic's block list) are
rejected by the trust-boundary gate with a 400 (2026-12-12, ADR 0019) —
this server is text-only, and a clear 400 beats silently dropping messages
mid-conversation; they used to be skipped.

Sampling defaults (2026-12-12): both parse functions take the server's
`server_config` as defaults — the CLI flags (`--temp`/`--top-k`/`--top-p`/
`--min-p`/`--repeat-penalty`) fill in whatever field the request omits, and
request-level JSON values override. The Anthropic route's sampling surface
is temperature/top_p/top_k (the API defines no min_p or penalty fields) and
it applies the same clamps as chat (temperature [0,2], top_p [0,1],
top_k [1,1000], max_tokens [1,4096] — it previously clamped nothing).
`/v1/completions` copies
the full sampling set (temperature/top_p/top_k/min_p + penalties). Pinned
by `tests/server/test_sampling_defaults.cpp`.

If no `--model` is given, the server runs in **demo mode**: `ctx_` is null, generation is synthetic (seeded RNG), and responses are the placeholder tokens. When a model is loaded, `tokenize()`/`detokenize()` go through the model's real `Tokenizer`, so prompt lengths and generated text reflect the model's actual vocabulary.

## CLI flags

`main_server.cpp` parses reference-implementation-style flags (via `getopt_long`): model path (`-m`), alias (`-M`), LoRA (`-L`/`-S`), `--draft-model` (DFlash2 block-diffusion drafter GGUF for an inkling2 target — two-model speculative decoding, output-identical; attached before the scheduler starts, a geometry violation fails startup loudly), host/port, `--ctx-size`, `--n-gpu-layers`, batch/ubatch sizes, threads, `--flash-attn`, `--kv-cache-type`, `--no-mmap`/`--zero-copy`/`--kv-storage` (KV pool placement — sugar over `TEKOM_KV_STORAGE`: directory, `file` = `$TMPDIR` (default), `ram` = in-RAM, ADR 0020)/`--mlock`, `--api-key`, `--path` (web root), `--timeout`, `--threads-http`, `--parallel`, sampling flags (`--temp`/`--top-k`/`--top-p`/`--min-p`/`--repeat-penalty` — server-wide defaults applied when a request omits the field; request-level values override, see "Sampling defaults" above), `--log-level`/`-v`. Installs a SIGINT handler that calls `g_server->stop()`.

## Integration

- **Model/runtime**: `llama_server` owns `shared_ptr<llama_model>`, `shared_ptr<llama_context>`, `shared_ptr<llama_scheduler>` (see `runtime/README.md`). Inference goes through the scheduler (started at model load): its loop calls `ctx_->complete()` — the only call that pushes into the inference graph.
- **Web UI**: `WebUI` serves a Tailwind-CDN + vanilla-JS chat interface; only `get_html()` and `content_type()` are used.

## Gaps / caveats

- **Concurrent inference is truly batched** (D6-P3): concurrent completions queue on the `llama_scheduler` (admitted up to `parallel` at a time, priority-ordered) and then run TOGETHER — each admitted request owns a KV slot, and every scheduler step decodes all in-flight requests in ONE executor pass (one token per slot). `parallel` is therefore both the admission cap and the KV slot count (`llama_context` is built with `n_slots = config.parallel`). The real-model A/B oracle (MiniCPM5-1B-Q8_0, 40-token greedy) is token-identical for a single request and for two concurrent requests vs the serial path. Recurrent (stateful) models are covered too: the SSM/shortconv/LinearLa/KDA/qwen35-Recr and Inkling-2 states are per KV slot (`[layer][slot]` / `[visit][seq]`, ADR 0018), so concurrent prefill+decode streams never corrupt each other — inkling previously serialized under ADR 0016 (clamp dropped), and the other recurrent families were silently corrupting before ADR 0018. **qwen4 interim caveat:** still single-stream — its QSA kpool/PLE-conv state is batch-global; QSA layers throw loudly on multi-slot batches, and a qwen4 variant WITHOUT QSA layers is not protected (pre-existing).
- **Health check is trivial**: `/health` returns `200 "OK"` regardless of model/inference state.
- **Real tokenizer now integrated**: `tokenize()`/`detokenize()` route through the model's `Tokenizer` when a model is loaded; the identity/hash tokenizer is retained only as a demo-mode fallback (no model). Remaining follow-ups: vocab-size mismatch is warned (not reconciled), and `llama_context::complete()` still hardcodes EOS as token 0.
- ~~No timeout enforcement~~ **RESOLVED 2026-12-12 (ADR 0019)**: `timeout_seconds` (`--timeout`) now bounds the scheduler wait in `run_inference` — expiry throws → **504**. Ceilings: the worker is released but the queued request is NOT cancelled (the scheduler still runs it on); the direct `ctx_->complete()` path has no seam and cannot be interrupted.
- ~~Prompt leak / no validation~~ **RESOLVED 2026-12-12 (ADR 0019)**: POST inference bodies pass a trust-boundary gate (`validate_request_body`, reusing the tokenizer's `JsonParser`) — well-formed JSON object + `messages` shaped as an array of objects with string `role`/`content`; violations are a loud **400**. `/v1/completions` additionally requires a prompt or messages (it used to generate from an empty prompt). The field extraction itself stays lenient by design; the gate is the validator.
- **Demo-mode hack**: if generated text is mostly repeated characters or contains `"77"`, it's overwritten with a canned success message — masks real generation failures.
- **Simplified JSON**: response bodies are hand-built string streams; `escape_json_string` handles `"\ \n \r \t` only (not full JSON string escaping).
- **One-shot per connection**: `accept_connection` reads one request and closes the socket; no HTTP keep-alive despite `Connection: keep-alive` in SSE headers.
- **`handle_messages` (Anthropic)**: duplicates the same prompt→generate flow with a different response envelope; no `x-api-key`/`anthropic-version` validation.
- **KV pools are file-backed by default (SSD tier, ADR 0020)**: the context's KV pools are `mmap(MAP_SHARED)` of an unlink-at-open temp file in `$TMPDIR` — the OS page cache manages hot/cold (cold KV writes back to SSD and faults back under memory pressure; outputs are byte-identical to the RAM path, pinned by `tests/model/test_kv_tiering.cpp`). Opt out with `--kv-storage ram` (or `TEKOM_KV_STORAGE=ram`); relocate with `--kv-storage <dir>` / `TEKOM_KV_STORAGE=<dir>`. Ceilings: the disk-headroom guard is creation-time (a disk filling mid-run can still SIGBUS); co-tenant page-cache churn can evict hot KV (fault-in latency, not corruption); no explicit hot budget — Phase 2 (Splash-style admission/quota) is the upgrade path.
