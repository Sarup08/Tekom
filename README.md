# Tekom

A high-performance C++ inference engine for large language models, with
pluggable CPU, CUDA, and Metal backends.

Tekom is built around one principle:

> **Every directory has one responsibility.**

Keep that in mind and the layout becomes obvious.

---

## What it does

In one sentence: **Tekom loads a language model and runs it to generate text.**

That simple task splits into a handful of concerns, each living in its own
subsystem:

| Subsystem | What it does |
|-----------|--------------|
| **Core** | Foundation: tensors, memory planning, batching, autograd, quantization. |
| **IR** | Loads model files (GGUF, Safetensors, ONNX) into an executable graph. |
| **Tokenizer** | Turns text into tokens (BPE, WordPiece, Unigram); renders chat templates. |
| **Model** | Holds the model's weights and the inference context (KV cache). |
| **Backend** | The compute engines: CPU, CUDA, and Metal. |
| **Runtime** | Orchestrates one forward pass — attention, feed-forward, scheduling, speculative decoding. |
| **Grammar** | Constrained decoding: GBNF grammars for structured output. |
| **Server** | Serves the model over HTTP (OpenAI/Anthropic-compatible API) with a web UI. |
| **Vision** | Multimodal input: PNG/JPEG and PDF decoding, vision encoders. |
| **Util** | Small shared helpers. |

Each subsystem has a detailed write-up under `docs/subsystems/`.

## What it supports

- **Models** — 31 architectures from GGUF and Safetensors files (Qwen,
  Granite, LFM, Gemma, DeepSeek, Inkling families; BERT-style encoders).
- **KV cache** — 10 cache types, from FP32 down to NVFP4 (4.5 bits/element)
  and TurboQuant (~3 bits/element). Pools are file-backed mmap by default —
  the OS page cache is the tier manager — with an optional bounded hot tier
  (`TEKOM_KV_HOT_BUDGET`).
- **Speculative decoding** — MTP heads and DFlash2 two-model drafting
  (draft-then-verify; output-identical).
- **Constrained decoding** — GBNF grammars.
- **Chat templates** — a Jinja2-compatible renderer with per-request
  `chat_template_kwargs` passthrough.
- **Vision** — image and PDF input through the gemma4v / qwen3vl encoders.
- **Server** — OpenAI- and Anthropic-compatible HTTP API, SSE streaming, API
  keys, parallel request slots, embedded web UI.

## Build & Run

Tekom is a CMake C++17 project.

```bash
cd build && cmake .. && make
```

Then run one of the examples:

```bash
./examples/hello_tensor    # tensor basics
./examples/tokenize        # tokenization
./examples/load_model      # load a model from disk (Safetensors / GGUF)
./examples/chat_completion # chat with the model
./examples/streaming       # streaming generation
./examples/custom_backend  # plug your own backend in
```

Enable CUDA with `cmake -DENABLE_CUDA=ON ..` (needs the CUDA toolkit). Metal
is auto-detected on Apple hardware.

### Run the server

```bash
./build/bin/run_server -m /path/to/model.gguf --port 9000
```

That exposes the OpenAI-compatible routes (`/v1/chat/completions`,
`/v1/completions`) and the Anthropic-compatible `/v1/messages`, plus the
embedded web UI at `/`. `run_server --help` lists every knob (KV cache type,
GPU layers, sampling defaults, LoRA, draft models, …).

### Tests

```bash
cd build && ctest --output-on-failure
```

The suite is self-contained (synthetic fixtures, no model files needed). The
real-model smoke tests skip unless you point them at a model — e.g.
`TEKOM_QWEN4_MODEL=/path/to/model.gguf ctest -R qwen4` — and
`ctest -E smoke` skips them all.

### Install & package

To **install** the server, the unified static library, and the public headers
into a prefix:

```bash
cmake --install build --prefix /usr/local   # or any directory
run_server -m models/mistral-7b.gguf --port 9000
```

To produce source + binary TGZ/ZIP archives:
`./scripts/package_release.py <version> [output-dir]` (output-dir defaults to
`release`; it builds a clean Release tree under `<output-dir>/build`, then
runs CPack).

### Homebrew

```bash
brew tap Sarup08/Tekom https://github.com/Sarup08/Tekom
brew install Sarup08/Tekom/tekom          # builds from source (minutes)
brew install --HEAD Sarup08/Tekom/tekom   # or track the development branch
```

The formula lives at [`Formula/tekom.rb`](Formula/tekom.rb) and ships with
the repo. (The repo is not named `homebrew-*`, so the tap needs the explicit
URL — the one-argument `brew tap Sarup08/Tekom` only resolves repos named
`homebrew-<name>`.) The stable URL activates when the release checksum is
filled in; `--HEAD` works as soon as the repo is pushed.

---

## Go deeper

- `docs/` — architecture, per-subsystem guides, decisions, and API docs.
- `examples/` — runnable programs that show each subsystem in action.

Start with the subsystem READMEs under `docs/subsystems/`; they answer most
questions before you open a single source file.

---

## License

Apache-2.0 — see [LICENSE](LICENSE).