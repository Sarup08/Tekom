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
| **Tokenizer** | Turns text into tokens (BPE, WordPiece, Unigram). |
| **Model** | Holds the model's weights and the inference context (KV cache). |
| **Backend** | The compute engines: CPU, CUDA, and Metal. |
| **Runtime** | Orchestrates one forward pass — attention, feed-forward, scheduling. |
| **Server** | Serves the model over HTTP (OpenAI/Anthropic-compatible API) with a web UI. |
| **Util** | Small shared helpers. |

Each subsystem has a detailed write-up under `docs/subsystems/`.

---

## Build & Run

Tekom is a CMake C++17 project.

```bash
cd build && cmake .. && make
```

Then run one of the examples:

```bash
./examples/hello_tensor   # tensor basics
./examples/tokenize       # tokenization
./examples/load_model     # load a model from disk (Safetensors / GGUF)
./examples/chat_completion# chat with the model
./examples/streaming      # streaming generation
```

Enable CUDA with `cmake -DENABLE_CUDA=ON ..` (needs the CUDA toolkit). Metal is
auto-detected on Apple hardware.

To **install** the server, the unified static library, and the public headers
into a prefix:

```bash
cmake --install build --prefix /usr/local   # or any directory
run_server -m models/mistral-7b.gguf --port 9000
```

To produce source + binary TGZ/ZIP archives:
`./scripts/package_release.py <version> <output-dir>` (a clean Release tree
under `<output-dir>/build`, then CPack).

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

- `repo_map.md` — the full map of what lives where.
- `PRD.md` — the product requirements and design intent.
- `docs/` — architecture, per-subsystem guides, decisions, and API docs.
- `examples/` — runnable programs that show each subsystem in action.

Start with `repo_map.md` and `PRD.md`; they answer most questions before you
open a single source file.

---

## License

Apache-2.0 — see [LICENSE](LICENSE).
