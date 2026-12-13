# Changelog

All notable changes to tekom are documented in this file. The format is
based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the
project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-13

First release. tekom is a C++17 inference engine for LLMs with CPU, CUDA,
and Metal backends, a paged KV cache with SSD tiering, and an
OpenAI/Anthropic-compatible HTTP server. Every directory has one
responsibility; subsystem docs live in `docs/subsystems/` and architectural
decisions in `docs/decisions/` (ADRs 0001–0024).

### Engines & backends

- **CPU** (default): multithreaded GEMV/GEMM with fused quant kernels,
  parallel dequant, and prefill logits restricted to flagged rows
  (ADR 0011 — the prefill throughput rework).
- **Metal** (Apple Silicon, auto-detected): fused attention/GEMM/vision
  kernels, no-copy KV pools over `mmap` (the paged-attention kernel binds
  the pool mappings directly, ADR 0020), and opt-in zero-copy weight
  borrowing (`--zero-copy` / `TEKOM_ZERO_COPY_WEIGHTS`).
- **CUDA** (optional, `-DENABLE_CUDA=ON`; requires the CUDA toolkit).

### Model support

- 31 GGUF target architectures detected and routed (`general.architecture`),
  from `llama`/`falcon`/`gpt2`/`phi-3`/`mistral`/`deepseek2`/`gpt-oss`
  through the SSM/hybrid families: `granitehybrid` (Mamba2), `lfm2`,
  `minimax-01`, `kimi_linear`, `qwen3.5` (MRoPE + gated delta net), and
  `qwen4` (HC residual + SSM + MoE + PLE engram + QSA sparse attention,
  ADR 0010). Plus `bert`/`nomic-bert` encoder models and the `dflash`
  block-diffusion drafter.
- Recurrent per-slot concurrency: true concurrent prefill + decode across
  slots for all SSM families (ADR 0018).
- Vision: portable hand-rolled PNG/JPEG/PDF decoding; gemma4v / qwen3vl /
  minicpmv encoder paths with Metal acceleration (ADR 0006).

### KV cache

- PagedAttention: 16-token physical blocks, per-slot block tables,
  refcounted shared prefixes.
- Ten cache types: `f32`, `f16`, `bf16`, `q8_0`, `q4_0`, `q5_0`, `q4_1`,
  `q5_1`, `turbo` (TurboQuant codebook, ~3.1 bpw), and `nvfp4` (NVFP4
  compressed KV, 4.5 bpw, the vLLM/SGLang COMPRESSED_KV convention,
  ADR 0021).
- **SSD tiering, default on** (ADR 0020): the pools are `mmap(MAP_SHARED)`
  of ephemeral files — the OS page cache is the hot/cold manager
  (pressure-activated, zero planner code), outputs byte-identical to the
  RAM path. Opt out with `TEKOM_KV_STORAGE=ram` or `--kv-storage ram`.
- **Bounded hot tier, opt-in** (ADR 0022): `TEKOM_KV_HOT_BUDGET` steers
  the page cache with advisory `madvise` prefetch/demote hints on the QSA
  sparse-attention decode path — the one place the fetch set is a strict
  subset of the pool.

### Speculative decoding

- DFlash2 block-diffusion drafter: two-model speculative decoding,
  output-identical to the target alone (ADR 0015/0016).
- MTP for qwen4 with exact state rollback (ADR 0012).
- QSA sparse-attention gather for qwen4 decode (ADR 0009).

### Server

- HTTP server with OpenAI-compatible routes (`/health`, `/v1/models`,
  `/v1/chat/completions`, `/v1/completions`) and an Anthropic-style
  `/v1/messages`; SSE streaming; server-wide sampling defaults with
  per-request overrides; API-key auth; request timeouts; parallel slots
  (ADR 0019).
- Embedded web chat UI served at `/` (self-contained HTML/JS).
- CLI robustness: numeric options validate their values (a clean usage
  error instead of a crash on garbage), and `--n-gpu-layers` warns that
  per-layer offload is not yet consumed (backend selection is
  all-or-nothing; `TEKOM_BACKEND` pins it).

### Tokenizer & constrained decoding

- Full Jinja2 3.1.6 chat-template renderer port (oracle-matched against
  CPython), `chat_template_kwargs` passthrough, GGUF-embedded or HF
  sidecar tokenizers.
- GBNF grammar-constrained sampling.

### Packaging & install

- `cmake --install` places `run_server`, the unified `libtekom.a`, and the
  public headers into a standard prefix (ADR 0023).
- CPack packaging (`-DENABLE_PACKAGING=ON`): TGZ/ZIP source **and** binary
  archives; `scripts/package_release.py` drives the clean release build and
  produces both.
- Homebrew formula (`Formula/tekom.rb`, ADR 0024): `brew install
  Sarup08/Tekom/tekom` builds from source; `--HEAD` tracks `main`.

### Quality posture

- 101-test CTest suite (real-model smokes excluded from the default gate);
  green on both KV storage modes, under ASan+UBSan and TSan, and under
  `leaks --atExit`.
- Real-model verification against upstream oracles on seven model families
  (incl. qwen4 decode token-for-token identical to `llama.cpp`, prefill
  logit correlation r = 0.9978).

### Known issues

- `deepseek-llm`: the GGUF-embedded tokenizer fallback rejects its vocab
  (`not byte-level`) — supply the sidecar `tokenizer_config.json`.
- SSD tiering: the disk-headroom guard is creation-time only; a disk
  filling **mid-run** can still SIGBUS on writeback.
- The hot tier is QSA-gather-only and opt-in; dense decode relies on the
  page cache (which measurements show is near-optimal there).
- NVFP4 KV: real-model generation quality is not yet pinned (synthetic
  end-to-end cos > 0.98 vs f32 is the bar); in-kernel dequant is deferred
  (the type stages via the FP32-build attention path).