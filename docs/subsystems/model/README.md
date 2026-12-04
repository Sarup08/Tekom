# Model Subsystem

Model loading, the KV cache + inference context, token sampling, and the batched inference scheduler. This is the layer the runtime and server build on.

## Where the code lives

| File | Responsibility |
|------|----------------|
| `include/tekom/model/llama_model.h` | `llama_model`, `llama_model_config`, `llama_model_meta`, `llama_quant_type`, `llama_arch` |
| `src/model/llama_model.cpp` | GGUF / safetensors / format-detector loading, metadata extraction, architecture detection, tokenizer loading |
| `include/tekom/ir/raw_bytes.h` | `RawBytes` — owned-vs-borrowed raw weight bytes (zero-copy path); shared by the parser IR graph, `llama_tensor_info`, and the WeightDispatcher |
| `include/tekom/model/llama_context.h` | `llama_context`, `llama_kv_cache_view`, `llama_batch`, `llama_sampler`, `llama_sampling_params`, `llama_token_data`, `llama_seq_stats` |
| `src/model/llama_context.cpp` | All three classes above — KV cache, forward pass, sampling, RoPE, **and** `llama_scheduler` |
| `include/tekom/model/llama_scheduler.h` | `llama_scheduler` interface, `llama_request`, `request_type` |
| `include/tekom/model/model_graph.h` | `ModelGraph` + spec types (`EmbedSpec`, `LayerSpec`, `AttentionSpec`, `FFNSpec`, `RopeSpec`, `NormSpec`, `HeadSpec`) — the typed layer stack the executor runs as |
| `include/tekom/model/model_graph_builder.h` + `src/model/model_graph_builder.cpp` | `build_model_graph()` — builds a `ModelGraph` from GGUF metadata + tensor presence (QK-norm, attention gate, shortconv, head_dim, YaRN params, MoE FFN, MLA attention) |

> Note: `llama_scheduler` is **declared** in `llama_scheduler.h` but **implemented** in `llama_context.cpp` (lines 1049–1310). There is no separate `llama_scheduler.cpp`.

## Build

- Library target: `tekom_model` (STATIC) — links `tekom_ir`, `tekom_backend`, `tekom_core`.
- Tests (each links `tekom`): `model_test_sampling` — exercises the `llama_sampler`; `model_test_model_metadata` — GGUF metadata loading; `model_test_inference_e2e` — `llama_context::complete` loop on a synthetic model.
- `test_real_model` is a file-based integration test skipped in CTest (needs a GGUF file arg).
- `model_test_real_gguf_smoke` (C1, the real-model keystone): loads MiniCPM5-1B-Q8_0 (or `$TEKOM_REAL_MODEL`) on CPU and — when Metal is available — Metal, prefills a fixed prompt, decodes 16 greedy tokens. Checks: prefill logits finite + non-uniform; the CPU's first 16 tokens equal the pinned **true-greedy** prefix; CPU↔Metal prefill max ABSOLUTE diff ≤ 1e-3 (measured 6.5e-5 — Q8 dequant is bit-exact, the residual is FP32 add-order) with the first 8 tokens identical (argmax knife-edges beyond that are float noise, not bugs; a kernel bug diverges in the first 1–2 tokens). CPU is bit-reproducible across runs; Metal is reproducible to ~1e-5 but not bit-identical run-to-run, so the exact match count past the stable prefix varies (11–16 observed) — the ≤1e-3 prefill-diff check is the real parity gate, the token prefix is the cheap early-divergence tripwire. Skips (passes) when the model file is absent. The prefix is sampled from the LAST prefill row — the older D6 A/B oracle pinned the row-0 sequence (`5 7 242 …`, "1. A black hole is …"), an artifact of sampling prefill row 0 (the bug documented at `llama_context.cpp:984-989`); it remains a valid bit-identity check between versions, but this true-greedy prefix supersedes it as the output baseline.

## Architecture

```
                        llama_model (weights + metadata)
  ┌──────────────────────────────────────────────────────────────┐
  │  llama_model::load()                                          │
  │   .gguf  → GgufParser (get_metadata + parse → IRGraph)        │
  │   .st/.saf/safetensors → ModelLoader::load                    │
  │   else → ModelLoader::load (format auto-detect)               │
  │   GGUF: float → FP32 weight_data_; quantized → raw_data only  │
  │   safetensors: FP32 weight_data_ (no quant support)           │
  │   lora_path set → apply_lora() (fold adapter into the weights)│
  └──────────────────────────────────────────────────────────────┘
                                          │  shared_ptr
                                          ▼
  llama_context ──────────────────────────────────────────────┐
  │  ctor: kv_cache_ = llama_kv_cache_view(...)                │
  │       backend = BackendFactory::instance().best_backend()  │
  │         (CUDA > Metal > CPU; logs the chosen backend_id)   │
  │      graph = build_model_graph(*model)                     │
  │      executor_ = TransformerExecutor(graph,                │
  │          ctx_size, block_size, backend,                    │
  │          backend allocator (CPU fallback))                 │
  │       executor_->load_weights(*model);                     │
  │       executor_->attach_kv_cache(kv_cache_.get())          │
  │       (one shared paged KV view: context owns it,          │
  │        executor uses it non-owning)                        │
  │                                                            │
  │  complete(prompt, n, params)                               │
  │   └─ kv_cache_->clear()   (fresh request; no stale blocks) │
  │   └─ encode(chunked_prefill) → forward_pass → executor     │
  │   └─ loop: decode() → sampler.init → sampler.sample()      │
  │                                                            │
  │  decode() → executor_->decode() (or placeholder logits);   │
  │  the executor owns block allocation and RoPE-at-write-time │
  │                                                            │
  │  RoPE: applied by the executor inside execute_attention    │
  └──────────────────────────────────────────────────────────────┘
                                          │  shared_ptr
                                          ▼
  llama_scheduler ── submit()/start()/step()/stop()
   queue → admit (≤ n_parallel KV slots, priority) → prefill into slot
   → sample per request → ONE batched decode (one token per slot)
   → EOS/n_predict: callback + free slot
   scheduler_loop thread: step() every 1 ms
```

## llama_model — loading & storage

- `load()` dispatches on file signature:
  - `.gguf` → `parse_gguf()` (`GgufParser::get_metadata` + `GgufParser::parse`).
  - `.st` / `.saf` / path containing `safetensors` → `parse_safetensors()` (`ModelLoader::load`).
  - otherwise → `ModelLoader::load()` for format auto-detection.
 - `extract_metadata()` maps GGUF keys to `llama_model_meta` using **architecture-prefixed alias lookup** (F8b): for each field it tries `{arch}.{alias}` first (e.g. `lfm2.block_count`, `qwen35.embedding_length`), then the bare key (`block_count`), then llama.cpp / HuggingFace aliases (`num_hidden_layers`, `hidden_size`, …). This handles both real GGUFs (arch-prefixed only) and older llama.cpp files (bare keys). Per-block arrays (e.g. LFM2.5's `attention.head_count_kv = [0,0,8,…]`) are scalarized to the max with a warning. `n_vocab` falls back to the embedding tensor shape when no metadata key exists (e.g. `qwen35` Ornith files). MoE routing fields use the same alias pairs: `expert_count`/`n_routed_experts`, `expert_used_count`/`num_experts_per_tok`, `expert_ff`/`moe_intermediate_size`, `expert_shared_count`/`n_shared_experts`, `leading_dense_block_count` (DeepSeek-V2's block-0 dense FFN). A per-layer sliding-window width (`attention.sliding_window`, gpt-oss) is captured into `sliding_window` (0 = no window).
- `detect_architecture()` maps architecture strings (`llama`, `qwen2`, `mistral`, `phi-3`, `deepseek2`, …) to `llama_arch` enums; unknown → `OTHER`.
- **Quantized GGUF tensors are preserved raw.** `parse_gguf()` stores float tensors (F32/F16/BF16) as FP32 in `weight_data_`, and quantized tensors as their raw bytes in `tensor_info.raw_data` with the real `llama_quant_type` (no eager FP32 copy — the 4x-memory fix; the `WeightDispatcher` dequantizes on demand). The safetensors path still records `quant = F32` for every tensor (no quant support there).
- **Zero-copy weight loading (opt-in, 2026-12-01):** `llama_model_config.zero_copy` (or env `TEKOM_ZERO_COPY_WEIGHTS=1`, or the server's `--zero-copy` flag) keeps the GGUF mmap alive and borrows each quantized tensor's raw bytes (`RawBytes::borrowed` → `shared_ptr`-held file mapping) instead of copying ~one-file-size of bytes into anonymous host RAM at parse time. The eager path (default) is byte-identical to before — `RawBytes` is the shared representation for both, and `models load` works unchanged. Peak-RSS comparison on gemma-4-E2B-it (3.03 GB raw, 601 tensors): eager parse ~6.4 GB, zero-copy parse ~0.36 GB. `RawBytes` supports both backing modes (owned vs borrowed); `llama_context`/`WeightDispatcher` consumers are unchanged — they read `raw_data.data()`/`size()` and copy to the device at upload time as before (a device upload is still an explicit full copy). FP32-resident tensors stay eager in both modes (small). Borrowed slices keep the owned file mapping alive via the `owner` pointer inside each `RawBytes`; `free()` drops the references. EAGER PARSE (default): `GgufParser::parse(path, zero_copy=false)`.

- Storage: `weight_data_` (name → `vector<float>`) and `tensor_infos_` (name → shape/quant). Accessors: `get_weight`, `get_weight_data`, `get_tensor_info`, `tensor_names`.
- **Testing hooks** (no file I/O): `inject_weights`, `set_weight_data`, `set_tensor_quant`, `set_meta` populate weights/quant/meta, and `set_tokenizer` installs a tokenizer directly (used by the inference-loop EOS test) — the WeightDispatcher tests use the former group.
- `load_tokenizer()` finds a tokenizer file alongside the model (`ModelLoader::find_tokenizer_file`) and loads it via `Tokenizer::from_file`; records `tokenizer_vocab_size_`. With no sidecar and a `.gguf` path it falls back to the GGUF-embedded tokenizer (`Tokenizer::from_gguf_file` — see the tokeniser README).
- **Chat template (A2b)**: `meta_.chat_template` is parsed from the GGUF metadata (`tokenizer.chat_template` — bare or arch-prefixed, same lookup as other metadata), with a sibling `tokenizer_config.json` fallback (HF convention) when the embedded key is absent. Empty = no template (the server uses the hardcoded `role: content\n` format).
- **LoRA adapters (B5)**: when `config_.lora_path` is set (server flags `--lora` / `--lora-scaled`), `load()` ends with `apply_lora()`, which folds the adapter GGUF into the loaded weights. Adapter tensors are named `<base>.lora_a` / `<base>.lora_b` (llama.cpp adapter convention, with `general.type = "adapter"`, `adapter.type = "lora"`, optional `adapter.lora.alpha`); each pair adds `s · (BᵀAᵀ)` to the base weight in FP32 — `W@x + s·B(Ax)`, the llama.cpp graph semantics — with the transposed arrangement for embedding targets. `s = lora_scales[path]` (default 1.0) × `alpha/rank` when alpha is non-zero. Quantized base tensors are dequantized on demand, folded, then **re-quantized back into `raw_data`** (the device keeps quantized weights as raw bytes only) via the `quant_layout`/`quantize_block` reference types (F16/BF16/Q4_0/Q4_1/Q5_0/Q5_1/Q8_0); other quant types throw. Fail-loud: unknown base tensor, unpaired A/B, rank/shape mismatch, non-LoRA adapter type. Pinned by `model_test_lora` (hand-computed linear + embedding folds, scale, alpha-absent, error paths, Q8_0 re-quantization round-trip).

## llama_context — inference context

- Owns the paged KV cache (`llama_kv_cache_view`) and a `TransformerExecutor` on the `BackendFactory` best backend (CUDA > Metal > CPU). The executor is **graph-driven**: the ctor builds a `ModelGraph` via `build_model_graph(*model)` (per-layer attention/FFN/RoPE specs — QK-norm and the Qwen3 attention gate by tensor presence, YaRN params from GGUF `rope_scaling.*`, head_dim from the O projection), then constructs the executor as `(graph, ctx_size, block_size, backend, allocator)`; the KV cache is shaped from the graph's layer 0 attention spec. The executor then does the real forward pass the graph describes: Embedding → Transformer layers → Final RMSNorm → LM head → Logits.
  - **GPT-2 (arch `gpt2`)**: per-layer **LayerNorm** (γ+β, host) instead of RMS, **fused QKV** (`attn_qkv` + bias, split executor-side), **GELU** FFN with up/down biases, **learned positional table** (row-gather by position; GPT-2's only position signal), RoPE off, and per-arch `name_map` renames for the GGUF spellings (`position_embd` → `position_embeddings`, norm biases `X.bias` → `X_b`). Verified against a torch reference on the original HF weights (GPT-2-124M, 40-token greedy token-identical — see runtime/README).
  - **BERT track (arch `bert` / `nomic-bert`, M7)** — encoder-only graphs: **non-causal** attention (every layer `attn.causal = false`; the executor passes the flag to the flash-attention dispatches, where the kernels' position-based mask honors it), **no final norm** (`final_norm.kind = None`; the executor guards `kind != None` — BertModel has no norm after the stack), and **no LM head** (`head.use_lm_head = false`) — `project_lm_head` returns **row 0 (CLS)** of the final hidden state, routed through the pooler `tanh(W@h0 + b)` when `pooler`/`pooler.bias` weights are present; the output is the `[1, n_embd]` sentence embedding, not `[n_tokens, n_vocab]` logits. The embedding stage adds the **segment embedding** (`token_types` row 0) and applies **embedding LayerNorm** (`token_embd_norm` γ+β, XLM-R/BGE style) via `apply_embedding_post_stage` (presence-gated, no-op for every other arch). Per-layer structure mirrors GPT-2 (LayerNorm, GELU + biases) with **split Q/K/V + biases** (`attn_q/k/v.bias` added host-side after the projections), RoPE off — except `nomic-bert` keeps RoPE. `name_map` renames the BGE spellings (`attn_output_norm` → `attn_norm`, `layer_output_norm` → `ffn_norm`, their biases → `*_b`; `position_embd` → `position_embeddings`). `llama_context::complete()` **throws** for encoder-only archs — call `encode()` and read row 0 of its output (the BERT head of `project_lm_head` pins CLS regardless of the batch's logits flags). Verified by `tests/model/test_bert_encoder.cpp`: synthetic 1-layer BERT (random fixed-seed weights, GGUF names end-to-end through the builder) — shape/determinism, non-causal-vs-causal divergence on the CLS row, pooler math to 1e-7, plus `builder_bert_spec` (graph shape + name_map) — and the real bge-small-en-v1.5 (64M, f16) fixture: 16-dim CPU embedding pin, CPU↔Metal max abs diff measured 3.1e-05 (gate 1e-3). The bge-small file has **no pooler tensors** (tied head), so the real run exercises the CLS pass-through; the pooler path is pinned by the synthetic test.
   - **MoE FFN (M5/M6, shared):** a block whose FFN stores 3D expert tensors (`ffn_gate_exps` `[K, N, E]` innermost-first — **expert-major**, so expert `e` is a contiguous `[N, K]` slice at offset `e·N·K`) gets `FFNSpec.kind = MoE`: `n_experts` from the tensor's third dim, `n_ff` = **per-expert** width (the metadata `n_ff` then only matters for leading dense blocks, `leading_dense_block_count`), `top_k` from `expert_used_count`, and `shared_width` from `ffn_gate_shexp` when present. The routed experts are 3D; the router (`ffn_gate_inp`) and the shared experts (`ffn_*_shexp`, possibly several fused into one wide tensor) are 2D. See `runtime/README.md` (`execute_ffn_moe`, `dispatch_gemm_expert`). Pinned by `tests/model/test_moe_ffn.cpp` (synthetic 4-expert top-2 + shared model vs an in-test reference: routing, weighted sum, shared add, residual, M=1 and M>1, determinism).
    - **MLA attention (M6, DeepSeek-V2):** a block that stores `attn_kv_a_mqa` (2D) gets `AttentionSpec::kind = Mla`, with every dim shape-derived from the tensors (innermost-first; no new meta fields): `head_dim` = `attn_q.shape[1]/n_head` (the q/k width — KV cache row width and the flash `d_qk`), `v_dim` = `attn_output.shape[0]/n_head`, `qk_nope_dim` = `attn_kv_b.shape[1]/n_head − v_dim`, `qk_rope_dim` = `head_dim − qk_nope_dim`, `kv_lora_rank` = `attn_kv_a_mqa.shape[1] − qk_rope_dim`; `n_head_kv = n_head` (MQA-style — all heads share the one rotated k-rope, and the executor materializes full-width K/V rows, so the paged KV cache and flash paths are unchanged). Pinned by `tests/model/test_mla.cpp` (synthetic 2-head MLA vs an independent in-test reference: M=1 and M>1 to 1e-7; paged-KV decode-after-prefill bit-identical to full prefill) and the real-model smoke `tests/model/test_deepseek_mla_smoke.cpp` (pinned true-greedy prefix + CPU↔Metal parity; skips when the model is absent or the machine has under ~12 GiB of headroom — the 9.5G load peaks near 11 GiB). The GGUF's `pre='deepseek-llm'` is now a supported preset (`gguf_bpe_preset` — the llama.cpp `DEEPSEEK_LLM` six-regex set, added 2026-11-28), so the tokenizer half of the smoke loads far enough to run.
    - **granitehybrid (M5, granite-4.0-h-tiny):** 40 blocks — 36 Mamba2 SSM + 4 GQA attention (blocks 5/15/25/35) — every block all-MoE (64 experts, top-6, per-expert width 512, shared width 1024). An SSM block is detected by `ssm_in` presence (mirrors the shortconv test); all dims are shape-derived, innermost-first: `ssm_inner` = `ssm_norm.shape[0]`, `ssm_dt_rank` = `ssm_dt.bias.shape[0]` (mamba_n_heads; `d_head = ssm_inner/ssm_dt_rank` at run time), `ssm_conv_k` = `ssm_conv1d.shape[0]`, `ssm_state` = (`ssm_conv1d.shape[1] − ssm_inner`) / (2·`ssm_groups`) with groups from meta `ssm_group_count` (default 1). Per-block overrides: **no RoPE** anywhere (`RopeSpec::Kind::None`), `ffn.route_softmax = true` (top-k on raw router logits, softmax over the selected — the HF convention; llama.cpp softmaxes over all experts first and is deliberately different, so exact llama.cpp token matches are impossible), and the GQA attention scale from meta `attention_scale` (1/128; 0 = default). The sublayer outputs are scaled by the model's residual multiplier (0.22) before the residual add, and the embedding lookup is scaled ×12. Pinned by `tests/model/test_granite_hybrid_smoke.cpp` (pinned 16-token true-greedy prefix + CPU↔Metal prefill parity; skips when the model is absent or memory is tight) and `tests/model/test_ssm.cpp` (synthetic SSM block vs an in-test reference: conv/scan recurrence, decode-after-prefill state, determinism, top-k routing).
    - **gpt-oss (arch `gpt-oss`, openai gpt-oss-20b/120b):** 24-layer all-MoE decoder — GQA (64 heads : 8 kv, head_dim 64, `q_dim = 4096 ≠ n_embd = 2880`), **full RoPE + YaRN** (freq_base 150000, factor 32, orig_ctx 4096), and all-MoE FFN (32 experts, top-4, **no shared**). Per-arch builder overrides: `ffn.act = SwiGLU_OAI` (gate capped at 7 through `x/(1+e^{-1.702x})`, up clamped to ±7 then +1 — see `runtime/README.md`), `ffn.route_softmax = true` (top-k on raw router logits, softmax over the selected — the openai-moe `SOFTMAX_WEIGHT` convention), per-head **attention sinks** (`attn_sinks`, presence-gated → `attn.has_sinks`), and **period-2 sliding window** (`attn.window = sliding_window` on even layers, 0/global on odd — the reference `load_swa_pattern(2)`: even layers windowed, odd layers full context), the window width from meta `attention.sliding_window`. Biases sit on the router and all three expert tensors (`ffn_gate_inp_b`, `ffn_gate/up/down_exps_b`) and on Q/K/V/O; the GGUF spells the pre-FFN norm `post_attention_norm` (mapped to `ffn_norm`) and the MoE biases `X.bias` (mapped to `X_b` — attention biases keep the literal `.bias` since the executor fetches them by name). Pinned by `tests/model/test_gpt_oss.cpp` (full 2-layer synthetic forward — GQA + windowed/sinked attention + RoPE + swiglu_oai MoE — CPU↔Metal to ~1e-7 vs an in-test reference; the builder sets the spec from the arch with no manual override) and `builder_gpt_oss_spec` in `tests/model/test_model_graph_builder.cpp`.
    - **MiniMax-01 (arch `minimax-01` / `minimax-text01`, Q7):** hybrid
      Lightning (linear) + full-GQA attention, all-MoE. Routed by tensor
      presence — a layer storing a fused `attn_qkv` gets
      `AttentionSpec::kind = LinearLa` with `rope.kind = None` and
      `la_head_dim = attn_qkv.shape[1] / (3·n_head)` (the per-head width `d`;
      the fused output is `[Q|K|V]` per head = `3·n_head·d`); layers without it
      are full softmax GQA + RoPE (every 8th layer in the real 456B model).
      **Non-standard norm-residual:** the arch sets `residual_is_normed = true`
      + `residual_scale` from meta, so BOTH the attention and the MoE sublayer
      add the **scaled stage-normed input** to the projection (`out = proj +
      s·normed`) — the raw input is dropped entirely (see `runtime/README.md`,
      `execute_linear_la` + the `residual_is_normed` branch in
      `execute_attention`/`execute_ffn_moe`). Every MoE uses `route_softmax`
      (top-k on raw router logits, softmax over the selected). Pinned by
      `tests/model/test_minimax_01.cpp` (2-layer hybrid — full-attn layer +
      LinearLa layer — synthetic forward vs an in-test reference: 4-token
      prefill + 1-token + decode-after-prefill state round-trip, CPU↔Metal to
      ~1e-7; the builder sets the spec from the arch with no manual override).
    - **Kimi-Linear (arch `kimi_linear` / `KimiLinearForCausalLM`, Q7):**
      hybrid KDA (Kimi Delta Attention — a gated delta-net linear attention) +
      no-RoPE MLA; the leading blocks are a dense FFN, the rest MoE. Routed by
      tensor presence — a layer storing `ssm_f_a` gets
      `AttentionSpec::kind = Kda` with `rope.kind = None`,
      `kda_head_dim = attn_qkv.shape[1] / (3·n_head)` (the per-head width `d`;
      the fused output is `[Q|K|V]` per head = `3·n_head·d`) and `kda_conv_k`
      from the `ssm_conv1d_q` kernel; layers storing `attn_kv_a_mqa` are MLA
      (`kind` already set to Mla by the presence block, RoPE forced to None).
      **Standard residual** (NOT the MiniMax-01 norm-residual). MoE layers use
      `route_softmax = false` (sigmoid over all router logits, top-k, selected
      normalized to sum 1) with the routed-expert sum scaled by
      `expert_weights_scale` (GGUF `routed_scaling_factor`, Kimi = 2.446; shared
      experts unscaled). Pinned by `tests/model/test_kimi_linear.cpp` (2-layer
      hybrid — an MLA layer + a KDA layer — synthetic forward vs an in-test
      reference: 4-token prefill + 1-token + decode-after-prefill state
      round-trip, CPU↔Metal to ~1e-7; the builder sets the spec from the arch
      with no manual override).
    - **Inkling-2 (arch `inkling2_loop`, 01.AI, 2026-11):** looped hybrid
      conv-augmented no-RoPE GQA (SWA or full) + situ-beta MoE. 24 physical
      layers; the core band [loop_start, loop_end) (6,18) is re-run loop_count
      times (3) over 48 cache slots (n_phys + (n_passes-1)·(end-start)) —
      layers share weights, each slot keeps its own KV+conv state. The builder
      routes every layer to `AttentionSpec::Kind::Inkling` (no RoPE, gated);
      full-attention layers are routed by the presence of `attn_k_conv_proj`
      (the dynamic conv taps) — the same convention as the sliding_window_pattern
      in the GGUF. The FFN is a fused-gate_up Situ MoE (`ffn.act = Situ`, sigmoid
      gating with `exp_probs_b` shifting SELECTION only, top-k, unbiased-sigmoid
      weights normalized by Σ+1e-20, scaled by `expert_weights_scale` = 8.0).
      The executor owns its own stack + output stage (`run_inkling_forward`):
      depth-mix (attn_res/ffn_res are softmax over the block-residual stack,
      RMS-normed, last-first + cur — the executor pushes `cur_in` at block
      boundaries `ip % attn_res_block_size == 0`, which replaces the naive
      residual), per-pass cross-pass control (`loop_*_ctrl_*`, (1−forget)·cur +
      gain·message over a mix of the previous pass's block-bank + output),
      the causal short convs (K/V convs, attn-post, ffn-post — recurrent state,
      6656-channel buffer, offsets K=0, V=n_embd_k_gqa, post-attn=2·n_embd_k_gqa,
      post-ffn=2·n_embd_k_gqa+n_embd), relative-bias table + zero-sink causal
      attention, sigmoid output gate, embed RMS norm (`token_embd_norm`),
      output depth-mix (`output_res_query`) + `output_norm` + LM head + logit
      softcap (`final_logit_softcapping` = 30) + padded-vocab drop. Pinned by
      `tests/model/test_inkling.cpp` (synthetic full-arch forward vs an
      independent in-test reference: CPU max err 1.04e-06 over 8 layers/4
      tokens/3 passes — includes the situ-beta MoE, the looped passes, the
      relative-bias table, clip/tau, and the conv subsystem — plus the builder
      spec test). NOTE: an earlier fix (2026-11-27) corrected the `convolve`
      lambda's `const int64_t scale` (truncated `1/sqrt(n_conv+1)` to 0, zeroing
      every conv output), but the continuation stayed garbage. The REAL root
      cause (fixed 2026-12-04) was the **missing per-expert MoE weight scale**:
      the GGUF stores `ffn_gate_up_exps.scale` / `ffn_down_exps.scale`
      ([n_experts] FP32), applied upstream as the expert GEMM weight scale
      (`ggml_mul_mat_id_ext` w_s). Without them the raw IQ1_S/Q2_0 expert dequant
      is ~20000x too large (mean|w| ~300 vs ~0.015), the situ saturates, and the
      MoE output blows up to ~1e6 — which the output RMS-norm renormalizes,
      hiding the corruption behind plausible-looking but wrong logits (the old
      smoke's finite stddev ~5 + non-coherent text; the earlier "fp32 drift
      amplified by the loop" diagnosis was WRONG). `execute_ffn_moe` now applies
      both per-expert scales — gate_up before the (nonlinear) situ, down before
      the scatter-add — found via a per-phase activation dump (attention/conv/norm
      all ~O(1); only the MoE expert gemm blew up). With the fix the real model
      is COHERENT: greedy "The capital of France is" -> " Paris. The capital of
      the..." (top-1 " Paris"), matching the upstream oracle (llama.cpp master
      d4adfb478 -> "The capital of France is Paris..."). The synthetic test (CPU
      ~5e-07) remains the correctness bar. The fix is host-side
      (backend-agnostic) — CONFIRMED on Metal: a Metal-only probe gave the
      IDENTICAL coherent continuation (" Paris. The capital of the", top-1
      " Paris" logit 27.26, bit-matching CPU). The old ~23.5 CPU<->Metal logit
      divergence was a symptom of the blowup (activations ~1e6 amplified
      per-kernel fp32 drift into huge logit gaps), not inherent fp32 drift —
      with sane O(1) activations CPU and Metal agree.
  - **gemma4 (arch `gemma4`, Track 3, 2026-11-29):** SWA/full hybrid attention + PLE (per-layer embeddings) + shared-KV layers + proportional rope + weightless V RMS-norm + attn/ffn post-norms + layer-out scale + final logit softcap. Routed by the `llama_arch::GEMMA4` enum (`detect_architecture`). Arch-wide spec: `embed.scale = sqrt(n_embd)`, `head.logit_softcap = final_logit_softcapping`, `gemma4.ple_dim = embedding_length_per_layer_input`, `gemma4.n_layer_kv_from_start = n_layer - shared_kv_layers`. Per-layer spec: SWA from the `attention.sliding_window_pattern` array (1 = sliding-window layer); head_dim from `key_length_swa` (SWA) / `rope_dimension_count` (full); rope base from `rope_freq_base_swa` (SWA) / `freq_base` (full); `attn.scale = 1.0` (NOT 1/sqrt(head_dim)); `attn.window` = `sliding_window` on SWA layers; `v_norm`, `proportional_rope` on full layers, `attn_post_norm`/`ffn_post_norm` (RMS + learned weight), per-layer FFN width from `feed_forward_length`, GEGLU (gelu(gate) ⊙ up). The executor runs gemma4 on the synchronous path: `compute_gemma4_ple` builds the PLE inputs once per batch (row-gather of the raw PLE table — never FP32-materialized; the `dequant_rows` helper dequants only the tokens' rows), then per layer: attn → FFN → `execute_gemma4_ple_layer` (gelu(inp_gate @ pe_in) ⊙ ple slice → `per_layer_proj` → `per_layer_post_norm` → residual add → `out_scale` multiply). Shared-KV layers (≥ `n_layer_kv_from_start`) store nothing and flash through the owning layer's cached rows (`n_layer_kv_from_start - 2` SWA / `- 1` full). The KV cache allocates only the owning layers and is typed by the **max head_dim** (SWA layers zero-pad to it; the O-projection input is sliced back to the real width — zero dims contribute nothing). The builder renames the gemma4 spellings via `name_map` (`post_attention_norm` → `attn_post_norm`, `post_ffw_norm` → `ffn_post_norm`, `layer_output_scale` → `out_scale`, `inp_gate` → `per_layer_inp_gate`, `proj` → `per_layer_proj`, `post_norm` → `per_layer_post_norm`). **Tokenizer**: gemma4 is an SPM-style raw-UTF-8 BPE (`tokenizer.ggml.model = gemma4`): spaces are escaped to U+2581 by a pre-tokenizer normalizer, the pre-tokenizer splits on newlines only (`[^\n]+|[\n]+`), merges always run over raw UTF-8 (no GPT-2 byte encoding — new `raw_utf8` mode on `BPEOptions`), decode re-escapes ▁ → space. A placeholder `tokenizer.ggml.scores` array (all -1000.0) is ignored (the BPE merge loop uses ranks only). Pinned by `tests/model/test_gemma4.cpp` (synthetic 5-layer E2B-mirror fixture: builder spec, prefill + decode vs an independent in-test reference covering PLE, SWA/full, shared-KV reuse, proportional rope, V-norm, post-norms, layer_scalar, softcap — CPU max err ~3e-07) and the real-model smoke `tests/model/test_gemma4_smoke.cpp` (E2B: 35-layer 28 SWA / 7 full split, PLE=256, kv_from_start=15, finite/non-uniform logits (stddev 2.40), self-captured 16-token greedy prefix (CPU-captured, NOT llama.cpp-verified), CPU↔Metal prefill abs diff 0.00031, 16/16 tokens identical across backends). The synthetic in-test reference crucially models shared-KV semantics (owning layers compute/store K/V; shared layers attend to the owning layer's rows, using their own Q projection and own rope) — the earlier reference computed each layer's own K/V, which was wrong.
  - **qwen3_5 (arch `qwen35`, Track 3, 2026-11-30):** MRoPE + hybrid gated-delta-net recurrent layers + full-attention layers (fused Q+gate) + dense SILU FFN. Routed by the `llama_arch::QWEN35` enum; trunk-only graphs (block_count 33 = 32 trunk + 1 nextn — nextn detected but never run). Arch-wide spec (`ModelGraph::qwen35`): `rope_dimension_count` (n_rot), `rope_sections` [11,11,10,0], `full_attention_interval`, `key_length`, `value_length`. Per-layer spec: recurrent vs full by weight presence (`ssm_conv1d` → recurrent); recurrent layers route to `AttentionSpec::Kind::Qwen35Recr` with `recr_k_heads`/`recr_v_heads`/`recr_head_dim`/`recr_conv_k` from metadata (16/32/128/4 in Qwen3.5-4B), `rope.kind = None`, `qk_norm = None`, `kv_slot = -1`; full layers use the Softmax path with `fused_q_gate = true` (per-head [Q(head_dim)|gate(head_dim)]; the gate is applied to the attention output, sigmoid-multiply, before the O projection), head_dim from `attention.key_length` (256), `qk_norm = RMS`, `rope.n_rot = 64` + `neox_pairs = true` (rotate only the first 64 dims, pairing (j, j+n_rot/2), angle pos·base^(−2j/n_rot)), `kv_slot` dense 0..N−1 across full layers only, `full_attn = true`. `name_map` renames `post_attention_norm` → `ffn_norm` (the FFN stage norm — its residual base is the attn-residual). `llama_context.cpp` / `init_kv_cache()` size the KV cache from the full-layer specs only (recurrent layers never allocate). Executor: `execute_qwen35_recr` (host-side sequential scan, like KDA — persistent per-layer `qwen35_states_[l]` [v_heads × hd × hd] FP32 + `qwen35_conv_tails_[l]` (conv_k−1) × conv_channels, reset on batch min position 0) — stage norm → fused attn_qkv / attn_gate / ssm_beta / ssm_alpha projections → per-v-head gate = softplus(alpha+dt_bias)·ssm_a, beta = sigmoid(ssm_beta) → causal depthwise conv over the fused buffer + siLU → L2-norm q/k rows → gated delta-net recurrence (s *= exp(gate); sk = sᵀk; d = (v−sk)·beta; s += k·dᵀ; o = sᵀq/sqrt(hd)) → z-gated output (rms(o, ssm_norm)·silu(z)) → ssm_out projection → residual. **conv-tail note:** the tail buffer holds `conv_k − 1` rows; the shift loop must run `[0, conv_k−2)` and the append must write row `conv_k−2` — an earlier draft shifted `[0, conv_k−1)` (reading the nonexistent 4th row) and appended at `conv_k−1` (past the 3-row tail), corrupting adjacent heap and every token after the first. Fixed 2026-11-30. **Tokenizer**: unchanged (raw-UTF-8 BPE, as gemma4). Pinned by `tests/model/test_qwen35.cpp` (synthetic 2-layer fixture: builder spec + prefill + decode vs an independent in-test reference — recurrent + full layers — max abs err ~9e-08) and the real-model smoke `tests/model/test_qwen35_smoke.cpp` (32 trunk layers: 24 recurrent / 8 full, MRoPE n_rot=64, ssm shapes, finite/non-uniform logits, self-captured 16-token greedy prefix, CPU↔Metal parity; skips without model / tight memory). The smoke prefix was re-captured after the conv-tail fix (2026-11-30).
  - **Residual-add in the bias branches (M7 fix):** `execute_attention`'s O-bias branch and `execute_ffn`'s down-bias (GELU) branch computed `proj = x@W + b` but were missing the residual `input + proj` add — every arch with O/FFN biases (GPT-2, BERT) silently passed the input straight through, **both sublayers no-ops**. Found when M7's non-causal/causal synthetic test returned bit-identical CLS rows (the causal-mask difference was dropped by the missing add). Fixed by adding the missing `dispatch_add` to both branches; bias-less causal archs are unaffected (C1 oracle pin re-verified green), and GPT-2/BERT behavior changes with the fix (their attention/FFN now actually apply).
- `encode()` = `chunked_prefill()` (splits prompts into 512-token chunks, `PREFILL_CHUNK_SIZE`).
- `decode()` allocates paged KV blocks for the position, applies RoPE to cached keys, then `executor_->decode()`.
- `complete()` = chunked prefill + autoregressive decode loop. Each step: `decode()` → `sampler.init(logits)` → `sampler.sample()`. Stops on token 0 **or** the model tokenizer's real EOS id (A4) — read from `ITokenizer::eos_token_id()` (learned from GGUF `tokenizer.ggml.eos_token_id` / the sidecar `eos_token_id`); with no tokenizer loaded it falls back to stopping on token 0 only.
- **Fallback**: `forward_pass`/`decode` return **zero-filled placeholder logits** of shape `{n_tokens, n_vocab}` (32000 when the model reports no vocab size) only when the executor is null. For a loaded model, executor-init failure is **fatal** — the ctor rethrows (A2), so a real model never silently degrades to placeholder logits; the no-content (n_layer 0, no tensors) degenerate case is the only fallback.
- **Host tensor data is released after upload (A5)**: after successful init (or the degenerate fallback), the ctor calls `model->free()`, clearing `weight_data_` + `tensor_infos_` + `tensor_names_` — the weights are resident on the device (the WeightDispatcher owns the device buffers + shared dequant scratch; see `runtime/README.md`), so a large quantized model does not keep a second full copy in host RAM. `meta_` (dims/vocab/rope) and the tokenizer stay on the model, and the GGUF file is unmapped on `llama_model` teardown (the eager path never mapped it beyond the parse; the zero-copy path keeps the mmap alive inside each borrowed slice until `free()` drops the last reference). A failed init rethrows (A2) before the release, so the model's data is still inspectable on error.

### KV cache

`llama_kv_cache_view` implements PagedAttention memory management:
- Virtualizes cache into physical blocks (`block_size`, default 16 tokens). Per-slot block tables map token index → physical block; offsets track the position within a block (`block_table(slot)`/`block_offset_table(slot)` expose the raw per-token arrays; `table_tokens()` their length).
- Storage is ONE contiguous key pool + ONE contiguous value pool per view (`k_pool_`/`v_pool_`, exposed via `key_pool()`/`value_pool()`/`pool_blocks()`); block b's slice is at `pool + b * kv_bytes_per_block()` and `llama_kv_block` is metadata-only (`freed`, `ref_count`). Contiguity is what lets the Metal `paged_attention_v2` decode kernel bind the pools directly (Q2); the historical per-block vectors were scattered allocations the GPU could not address. defrag moves pool slices (memcpy) and the per-token tables, not per-block vectors.
- `alloc_block` / `free_block` / `inc_ref` / `dec_ref` (reference counting for shared prefixes); `defrag`; usage accounting (`memory_used_bytes`, `capacity_tokens`).
- Physical layout: `BlockTable[floor(i/B)] * B + (i mod B)`.
- **KV cache quantization is real storage**: `cache_type` is `f32` (default), `f16`, `bf16`, `q8_0`, `q4_0`, `q5_0`, `q4_1`, `q5_1`, or `turbo`. The first eight are scalar quants — K/V rows (per head_dim row, 32-element blocks for the block types) are quantized at store (`store_key`/`store_value`) and dequantized at load (`load_key`/`load_value`), via the shared `quantize_block`/`dequant_element` pair; block types require `head_dim % 32 == 0`. `turbo` is a codebook *vector* quant (per head_dim row) and is stored/decoded via `turbo_quant.{h,cpp}` instead — `quantize_block`/`dequant_element` throw for it. `set_cache_type` throws on unknown types, a cache with blocks in use, or a non-power-of-two `head_dim` for `turbo`. `llama_context` applies `model->kv_cache_type()` at init (default `f32` = the historical FP32-resident cache); memory accounting (`memory_used_bytes`/`memory_total_bytes`) is per-type. Pinned by `tests/runtime/test_kv_quant.cpp` (round-trip per type, memory, e2e prefill+decode vs the f32 baseline) and `tests/runtime/test_turbo_kv.cpp` (the `turbo` codebook type).
 - **Turbo quant (D3)**: the server exposes the friendly subset as `--turbo-quant <bf16|fp16|f16|int8|int4>` (int8→q8_0, int4→q4_0; case-insensitive; unknown values fail loudly; f32 stays the no-flag default and `--turbo-quant` + `--kv-cache-type` are mutually exclusive). It maps onto the same KV cache type. Prefill attention consumes K/V in the cache type: the executor's step 5 reads every row — cached prefix and the current chunk (just quantized at store) — back from the cache **as raw rows** (`raw_key_row`/`raw_value_row`) into one compact staging buffer and dispatches `dispatch_flash_attention_quant`, so the given quant is in the prefill math, not just the storage: CPU dequants the staging into FP32 and runs the FP32 kernel; Metal's `flash_attention_quant` dequants on the fly inside the kernel (no FP32 K/V build). Backends without the `flash_attention_quant` capability (CUDA) keep the old dequant-to-FP32 build + `dispatch_flash_attention`. f32 is bit-identical to the historical FP32 path on both. Rows are built only from positions that have entries (a cache starting at a non-zero position has no phantom prefix to attend to). Pinned by `turbo_prefill_uses_cache_type` (f32 == no-cache FP32 bit-for-bit; int8/int4 finite + cos>0.99 + provably different), `tests/server/test_turbo_quant.cpp` (flag mapping), and `tests/runtime/test_quantized_flash_attention.cpp` (all 8 cache types bit-exact vs the FP32 dispatch through the real paged view, CPU + Metal).
 - **TurboQuant codebook (`--kv-cache-type turbo`)**: a *vector* quant, distinct from the scalar types above. Each head_dim row (one kv head's K or V vector, length `d = head_dim`, **must be a power of two** — the Walsh-Hadamard requirement) stores an f16 per-row scale `s = ‖x‖₂` plus 3-bit codebook indices of the rotated, norm-normalized row: `u = x/s`, `y = FWHT(u)` (unnormalized Walsh-Hadamard, `O(d log d)`), each `yᵢ` quantized to the nearest of a **fixed N(0,1) Lloyd-Max 8-centroid codebook** (computed once at init). There is no per-dataset calibration: the rotation is a deterministic, seed-free Hadamard and the codebook is the Lloyd-Max optimum for the standard normal. That works out to **3 bits/elem + a 2-byte/d scale** — ~3.125 bpw at `d=128`, the smallest cache type (vs q8_0 ≈ 8.5, f16 = 16, f32 = 32). The codec lives in `core/turbo_quant.{h,cpp}`. The executor's step 5 gates the on-the-fly `dispatch_flash_attention_quant` path **off** for turbo (its kernel expects a scalar layout and `dequant_element` throws for TURBO), so turbo takes the shared FP32-build path (`load_key`/`load_value` → `turbo_decode` → FP32 → `dispatch_flash_attention`), which is identical on CPU and Metal. Storage compression is fully realized (the pool holds the compact codebook rows); the D3 dequant-in-kernel bandwidth win for turbo is a follow-up. Pinned by `tests/runtime/test_turbo_kv.cpp` (codec round-trip + codebook sanity, KV-view round-trip, compression, type validation, e2e prefill+decode cos≈1.0 vs f32, CPU↔Metal parity ≤1e-6).

### RoPE

- **Convention: llama.cpp "normal RoPE"** — consecutive dimension pairs `(2d, 2d+1)`, both rotated by `position * base^(-2d/head_dim)` (llama.cpp's `LLM_ARCH_LLAMA` / `LLM_ARCH_MINICPM`: "normal RoPE, operating on pairs of consecutive head values"). This is NOT the HF-style `rotate_half` pairing (`d` with `d + head_dim/2`): that pairing kept MiniCPM5-1B's single-key (pos-0) row exact — a single-key softmax is RoPE-blind — while corrupting every multi-key score (" Paris" rank ~28k). The consecutive-pair convention matches llama.cpp v0.4.1 top-20 logprobs on all 5 prefill rows within 0.003 (verified 2026-11-02; pinned by the `rope_numerical` unit test). The Metal flash-attention layout fix below was also required for coherent e2e output.
- RoPE lives in the executor (`execute_attention` step 3): `build_rope_freqs`
precomputes the per-pair frequency table + magnitude scale on the host from the
layer's `RopeSpec` (one table per layer, no per-token pow), then the backend
`dispatch_yarn_rope` rotates Q/K in attention layout (`[n_tokens, n_heads,
head_dim]` token-major; Q and K launched separately for GQA) using the
consecutive-pair convention above. Backends that advertise `yarn_rope` (CPU,
Metal) run the kernel; others (CUDA) fall back to the host `apply_rope`, which
is the reference loop (the CPU dispatch is bit-identical to it). Keys stored in
the shared KV cache are already rotated at write time, so no separate
cache-rotation pass exists on `llama_context` (the former
`apply_rope_to_cached_keys` rotated a second, unread view and was removed). The
KV view holds the true `head_dim` (derived from the O projection at context
setup — `n_embd/n_head` is wrong where `n_head*head_dim != n_embd`, e.g.
MiniCPM5: 16×128=2048 ≠ 1536).
- **YaRN** is implemented in the executor's host `build_rope_freqs` table
  builder (consumed by both the host `apply_rope` fallback and the backend
  `dispatch_yarn_rope` kernels; same consecutive-pair rotation): when the layer's `RopeSpec::scaling == YaRN`, each
  pair's frequency blends the interpolated (`freq_scale`·base^(-2d/head_dim)) and
  unscaled extrapolation frequencies through a linear ramp between `corr_low` /
  `corr_high` (from `beta_fast`/`beta_slow`/`orig_ctx`), and cos/sin are scaled by
  `mscale = attn_factor·(1 + 0.1·ln(1/scale))` — the llama.cpp `rope_yarn`
  reference. Params come from GGUF `rope_scaling.*` via the builder; standard
  scaling is bit-identical to pre-YaRN (pinned by `rope_yarn_numerical`).
- Backend dispatch is pinned by `runtime_test_rope_backend` (CPU bit-exact vs an independently re-derived reference; Metal ≤1e-4 across standard/NTK/YaRN/GQA/MQA/single-token-decode configs). The MiniCPM5-1B-Q8_0 40-token-greedy real-model A/B (both binaries memory-watched) is the e2e oracle: the sequence is token-identical pre- and post-change, and the logits-level A/B agrees on the top-8 token set at every step with a max logit delta of ≤6e-5 (MSL cos/sin vs libm ulp). The IR executor path (`src/ir/ir_executor.cpp`) also calls `dispatch_yarn_rope` with placeholder params.
- **No RoPE archs**: the builder sets `rope.kind = None` for GPT-2 and `apply_rope` early-returns; position comes from the learned `position_embeddings` table instead.

## llama_sampler — token sampling

`llama_sampler` (in `llama_context.cpp`):
- `sample()` applies, in order: `apply_grammar` → `apply_temperature` → `apply_top_k` → `apply_top_p` → `apply_min_p` → then either an **explicit argmax** (temperature ≤ 0, no RNG, no softmax — C2: greedy is candidate-order-independent) or `softmax()` + a categorical draw from the per-sampler xorshift64 PRNG. This is the reference (llama.cpp) chain order: temperature first, so the top_p/min_p cutoffs act on the temperature-scaled probabilities (the old top_k→top_p→min_p→temperature order cut the nucleus on the unscaled distribution). Grammar still runs first: it defines the feasible token set, and a later top_k/top_p mask to `−∞` could otherwise cut the only grammar-allowed token (all-`−∞` softmax → NaN). With no grammar set it early-returns — a no-op reorder.
- `apply_top_k()` — partial_sort to keep the k highest logits, rest → `-∞`.
- `apply_top_p()` — nucleus filter on cumulative softmax probability.
- `apply_min_p()` — keep tokens whose probability ≥ `min_p * max_prob` (equivalently, after the max-logit shift, `exp(logit − max) ≥ min_p`). Mask-only: losers go to `−∞` in place — no compaction, which would double-count a survivor that stayed in its original slot (C2 bug).
- `apply_temperature()` — scale logits by `1/temperature` (no-op when temperature ≤ 0, which routes `sample()` to the greedy argmax path above).
- `apply_grammar()` — GBNF constrained decoding (B4, implemented). The grammar is parsed once by `build_grammar()` (first `sample()`; `tekom::gbnf::grammar`, see `grammar/README.md`); a full-vocab token-text table is built once per request (ITokenizer has no single-token id→text API). A candidate is allowed iff the token's text keeps some live derivation of the root rule — except EoG tokens (`0` and the tokenizer's `eos_token_id()`, matching `complete()`'s stop condition), which are allowed only once the grammar is complete. Disallowed tokens and non-EoG empty-text (control) tokens are masked to `−∞`; if nothing is allowed the sample throws (unsatisfiable grammar for this vocabulary) instead of NaN-softmaxing. The chosen token's grammar state is committed inside `sample()` on pick.
- `accept()` — pushes token to history and applies repetition penalty (`penalty_repeat`, `penalty_range`) by rescaling matching logits. (The grammar state is committed in `sample()`, so `accept()` no longer touches it.)
- PRNG: `rng_next()` is a xorshift64 returning the full 64-bit state (C2: the old `>> 33` made the categorical draw `r < 1.2e-10` always, so "stochastic" sampling silently returned the first live candidate). Seeded from `llama_sampling_params::seed` — 0 (default) draws a per-sampler seed from the OS RNG, so concurrent requests are uncorrelated; a nonzero seed makes a request's sampling reproducible. (C2: the old implicit seed was the constant 42 for every sampler in the process.) Pinned by `model_test_sampling` — empirical distributions match the analytic softmax/min_p/top_p values, and seeds are reproducible.

## llama_scheduler — continuous batching

`llama_scheduler` (declared `llama_scheduler.h`, implemented in `llama_context.cpp`) runs true continuous batching (D6, P3): up to `n_parallel` requests in flight, each with its own KV-cache slot, sampled and decoded together in ONE pass per step.
- `request_type`: `PREFILL`, `DECODE`, `COMPLETE`. Only `COMPLETE` is driven by the server; `step()` treats every admitted request uniformly (prompt → prefill → autoregressive decode) — the type is kept for API compatibility.
- `submit()` queues a `llama_request` and returns `false` (without queueing) once the scheduler is stopped; `start()` launches a `scheduler_loop()` worker thread (`step()` every 1 ms); `is_running()` reports the loop state; `stop()` joins the thread, then drains any remaining queued requests through their `error_callback` (so promise-based waiters — e.g. the server's HTTP workers — never hang on a shutdown).
- `step()` —
  1. **Admit** queued → active up to `min(n_parallel_, kv_slots)`, priority-ordered (`llama_request::priority` desc, FIFO among ties; the queue is a `std::priority_queue`). Each request gets its own KV slot (its `seq_id` if in range, else the first free slot) and a persistent `llama_sampler` (penalty/grammar state survives across steps). Its prompt is prefilled into the slot's KV rows via `ctx_->encode()` (TTFT tracked). A prompt that doesn't fit the KV pool settles that request via `error_callback` ("KV cache full …") and the loop survives.
  2. **Sample + one batched decode**: each active request samples one token (EOS / `n_predict` ends it), and all pending tokens go through a SINGLE `ctx_->decode()` call — one row per request, at its own position and slot. The executor stores K/V per (slot, pos) and groups attention per slot, so concurrent sequences never attend across each other.
  3. **Finish**: completed requests fire their callback with the generated tokens and free their KV slot (`clear_slot`); a failed decode step error-settles the pending requests the same way.
- The server's inference endpoints submit requests and block on a promise-backed callback — the scheduler thread is the sole `ctx_` consumer (D6).
- Tracks avg TTFT/ITL; `handle_sigint()` is a stub (prints a message, does nothing).
- **KV slots** (`llama_kv_cache_view`): per-slot block tables over one shared on-demand physical block pool. The pool preallocates ONE slot's worth (the historical single-stream footprint) and grows to `n_slots × blocks-per-slot` on demand; exhaustion returns -1 and the executor throws (fail-loud). `llama_context(model, ctx_size, n_slots)` sizes it — the server passes `config.parallel`.
- Pinned by `model_test_continuous_batching`: two concurrent requests at temp 0 are token-identical to the same two runs serial (Metal + CPU); slots stay isolated across sequential reuse; exhaustion fails loud without killing the loop.

## Integration

- **Server** (`server/README.md`): `llama_server` owns `llama_model` + `llama_context` + `llama_scheduler`; inference handlers submit `COMPLETE` requests to the scheduler (started at model load) and block on promise-backed callbacks — the scheduler thread is the sole `ctx_` consumer.
- **Runtime** (`runtime/README.md`): `TransformerExecutor` (created inside `llama_context`) is the actual compute; `WeightDispatcher` applies the graph's `name_map` (GGUF names → executor names).
- **Grammar** (`grammar/README.md`): `tekom::gbnf::grammar` — the GBNF parser + NFA matcher behind `apply_grammar()` (B4).
- **Tests**: `model_test_sampling` (sampling), `model_test_gbnf_grammar` (GBNF parser/engine + constrained sampling), `model_test_model_metadata` (loading), `model_test_inference_e2e` (context), `model_test_continuous_batching` (D6-P3: batched-vs-serial token identity, slot isolation, exhaustion), `model_test_real_gguf_smoke` (C1: real-GGUF smoke — pinned true-greedy prefix, CPU↔Metal parity), `test_real_model` (integration, manual).

## Gaps / caveats

- **LoRA re-quantization is reference-types-only**: `apply_lora()` re-encodes folded quantized targets with `quantize_block` (F16/BF16/Q4_0/Q4_1/Q5_0/Q5_1/Q8_0); a target in any other GGUF quant (Q4_K, IQ*, TQ*, MX/NVFP4, …) throws at load rather than leaving the device's raw bytes stale. Even on supported types the fold pays one extra quantize/dequantize round on the base (the dequantized values are re-quantized), adding quantization-step-level noise to those weights.
- **Per-block GQA arrays are scalarized**: LFM2.5's `attention.head_count_kv` is a per-block array `[0,0,8,0,0,8,…]` — 0 on the 10 shortconv (conv) blocks, 8 on the 6 attention blocks. `extract_metadata` takes the max (8), which is exactly the attention blocks' KV head count; the shortconv blocks allocate no KV rows at all, so the scalarization is harmless for LFM2. (The array was originally misread as "SSM-only blocks" — LFM2 has no Mamba2/SSM at any variant; its non-attention blocks are shortconv, which the executor implements.)
- **Per-arch name renames are data, and the list is small**: `ModelGraph::name_map` (filled by the builder; applied by the dispatcher after the `.weight` strip, with block-relative suffix matching for `blk.<i>.*` tensors) currently holds the base rule `tok_embeddings` → `token_embd` plus the GPT-2 spellings (`position_embd` → `position_embeddings`, norm biases `X.bias` → `X_b`). A GGUF whose embedding tensor uses any other name (e.g. the `qwen35`-arch files) loads every other weight but the executor throws `Token embedding weights not loaded` — add a `name_map` entry in the builder for that arch.
- **Placeholder logits are demo/degenerate-only (A2)**: `forward_pass`/`decode` return all-zero logits only when the executor is unavailable. Since A2, a loaded model whose executor fails to initialize throws at context construction (fail-loud), so a broken real model no longer silently "works" and `complete()` can no longer sample uniform pseudo-output from a failed load — only a no-content (n_layer 0, no tensors) context still degrades to placeholder logits.
- **Grammar state persists on the scheduler path** (resolved by D6-P3): each admitted request carries ONE `llama_sampler` for its whole lifetime (admission → completion), so repetition-penalty and GBNF grammar state survive across decode steps — the old per-step fresh sampler (and its state loss) is gone.
- **GBNF token elements unsupported**: `<[id]>` / `<name>` grammar elements (token-id based, from llama.cpp's grammar parser) throw at parse time — tekom's GBNF core is text-based. Lazy grammar triggers (`root` variants that switch mid-generation) and prompt prefilling of user grammars are also not implemented (user grammars are not prefilled, matching the reference).
- **RoPE math** (resolved by D4, 2026-11-15): the executor's host `build_rope_freqs` builds the per-pair freqs + mscale table from the graph's `RopeSpec` (standard/NTK/YaRN; pinned by `rope_yarn_numerical`, standard scaling bit-identical to pre-YaRN) and the backends only do cos/sin + rotation. The CPU `dispatch_yarn_rope` is bit-identical to the host loop; the Metal kernel is verified to 1e-4 by `runtime_test_rope_backend`, and the llama path runs it whenever the backend advertises `yarn_rope` (the MiniCPM5-1B-Q8_0 40-token-greedy real-model A/B is token-identical pre- and post-change — top-8 logits agree to ≤6e-5, both binaries memory-watched).
- **CUDA RoPE**: the old `yarn_rope_kernel` (cross-rotated Q and K element-wise, `base^(-dim/head_dim)` per dimension) was broken and was removed (D4). CUDA no longer advertises the `yarn_rope` capability and its `dispatch_yarn_rope` throws — the executor's host `apply_rope` fallback is used instead.
- **Metal flash-attention layout (fixed 2026-11-01)**: `flash_attention_v2` indexed head-major `[b, H, seq, dim]` while the executor builds token-major `[b, seq, H, dim]` buffers — coincident only at `seq_q==1 && seq_k==1`, so prefill and multi-token decode were wrong on Metal (MiniCPM5-1B multi-token output needed both this fix and the consecutive-pair RoPE convention above). The kernel now mirrors the CPU reference (token-major) with the causal mask on logical positions, and the contract is pinned by `flash_attention_token_major_contract` in `tests/core/test_transformer_executor.cpp` (numeric CPU parity).
- **Continuous batching is per-slot-group, not a varlen kernel** (D6-P3): `execute_attention` groups the batch's tokens by slot and runs the EXISTING single-stream flash-attention dispatch once per group (staging that slot's KV rows). One group — every single-stream prefill/decode — takes the byte-identical direct path; multi-slot groups gather/scatter Q and output around staging. `ponytail` ceiling: `B × KV` staging memcpys per layer for `B` concurrent slots. Upgrade path: one varlen flash-attention kernel (per-query slot/length descriptors) — not needed until `B` is large enough to matter.
- **KV pool is shared, not per-slot-reserved**: the `n_slots × blocks-per-slot` pool is one on-demand pool, so a single long sequence can grow past its own nominal block budget as long as the pool has headroom (a sibling request that is not yet active leaves blocks free). Exhaustion still fails loud ("KV cache full"). Per-slot hard caps would be the upgrade if that over-commit is ever a problem.
- **`handle_sigint` does nothing** beyond printing a message.
- **`llama_scheduler` impl lives in `llama_context.cpp`**, which is unusual and makes the two files tightly coupled.
