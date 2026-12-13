# PROJECT-GAPS.md — repo-wide flagged-work inventory

Swept 2026-12-12 (release-1 @ 3dac3de); **refreshed 2026-12-13 (release-1 @
e550592)**: §B/§F counts re-censused, build&packaging brought current
(ADRs 0023/0024), repo-hygiene flags + a state synthesis added, hygiene
cleanup applied (e550592). Sources:
every `TODO`/`FIXME` in code, all `ponytail:` markers (cross-checked against
`PONYTAIL-DEBT.md`), the "Gaps / caveats" + "Known limitations" sections of
all 11 subsystem READMEs, deferred/follow-up entries in every ADR,
`.plan.md`, and git state (unmerged branches, stashes, unpushed commits).

## State synthesis (2026-12-13) — the one-screen map

Detail lives in the sections below + the subsystem READMEs + the ADRs.
Verification posture as of this refresh: suite **101/101** on both storage
lanes, ASan/TSan/leaks green, qwen4 decode oracle-verified against
upstream, packaging + brew formula verified end-to-end.

- **Backends** — CUDA: no device on this machine (everything CUDA-side is
  unverified HERE, not necessarily wrong); FP8/INT8 paged-attn stubs;
  quantized gemv throws → FP32 fallback; naive matmul; head-major
  flash-attn "needs a different fix". Metal: dequant fallback holds a 4×
  FP32 copy (cached); reference kernels (no MPS). CPU: host dequant for 8
  legacy types; host-serialized RoPE.
- **Models** — 31 archs route; LoRA re-quant is reference-types-only;
  small per-arch name_map (late throw on unknown embedding names); qwen4
  single-stream interim (MTP-on still SLOWER than MTP-off — perf follow-up,
  correctness oracle-verified); DFlash2 inkling2-only; deepseek2 needs the
  tokenizer sidecar (embedded fallback rejects its vocab); MiniCPM-V-4.x +
  full gemma4 port deferred (ADRs 0002/0004); MLA V zero-padded to 192
  (~33% extra KV bytes); FP32 embeddings (~4 GB @ 248k vocab).
- **KV cache** — tiering: creation-time headroom guard only (mid-run
  disk-full → SIGBUS), no admission/quota (Splash parity = north star);
  NVFP4: no in-kernel dequant, real-model quality unpinned; hot tier:
  opt-in, QSA-gather-only, macOS-DONTNEED fault tradeoff, page-boundary
  bleed, insulation benefit unproven (eviction curves deferred); QSA
  gather decode-only; KV staging rebuilds per attention (except the Metal
  decode fast path).
- **IR / grammar / core** — RoPE GPU-only with hardcoded defaults;
  paged-attn placeholder tables assume MHA; simplified ONNX parser; graph
  output = last-weight-tensor convention; grammar: no memoization, some
  elements throw; GradientTape FP32 handful-of-ops; MemoryPlanner dead
  reuse path; no pinned staging memory; Q8_1 dequant a tekom addition
  (golden-pinned).
- **Server** — /health always 200; EOS hardcoded token 0; **demo-mode hack
  masks real generation failures**; hand-built JSON (limited escaping); no
  keep-alive; /v1/messages lacks x-api-key/anthropic-version validation;
  timeout releases the worker but doesn't cancel the queue.
- **Tokenizer** — hand-rolled LLAMA3-regex-equivalent pre-tokenizer
  (oracle-fuzzed) + PCRE-subset splitter; tiktoken GGUF-embedded path
  incomplete; normalizer/clean_spaces ignored on the BPE path; 1-token
  streaming lag; unigram best-path only; json_parser complexity ≥ 18.
- **Vision** — MiniCPM-V unverified (no local fixture); PDF codec coverage
  limited, no OCR; qwen3vl parity opt-in, outside this machine's gate.
- **Build / release** — install surface minimal by design; CPack TGZ/ZIP
  only; Version.cmake dead/unwired; Homebrew source-only (no bottles;
  sha placeholder until release; Linux unverified — OBJCXX suspect);
  release act pending (tag → merge → push → draft, gated on GO).
- **Repo hygiene** — cleaned 2026-12-13 (e550592): AIEF→tekom rebrand (banner,
  Web UI, demo string), internal specs/ + Improvement-suggestions docs removed,
  compile_commands.json untracked + ignored, test/bench model paths
  env-var-only. Remaining: `.venv` 133 MB untracked & not gitignored; stray
  `Testing/`; ~12 untracked scripts; stale backup branch + 3 stashes await
  decision; release-1 134 ahead of origin/release-1.
- **Debt** — 13 ponytail markers, all triaged (PONYTAIL-DEBT.md).

**Honest weak spots** (no trigger, no owner): anything CUDA (no device);
Linux builds; NVFP4 real-model quality; hot-tier insulation under real
co-tenant churn; the server demo-mode hack. Everything else is either
documented-as-designed or trigger-gated.

This is a dated snapshot, not a live ledger — `PONYTAIL-DEBT.md` remains the
canonical marker ledger; the subsystem READMEs remain the canonical per-file
gap docs. Items marked **ACTIONABLE** have no trigger and no owner; the rest
are documented limitations or trigger-gated deferrals (leave alone).

## A. Code TODOs (7)

- `src/backend/cuda/cuda_backend.cpp:521,532` — FP8 / INT8 paged-attention
  dispatch bodies are stubs logging "not yet implemented".
- `src/backend/metal/metal_dispatch_attn.mm:29,40` — same two stubs (Metal).
- `src/backend/gpu_backend.cpp:11` — `dispatch_add`: TODO launch CUDA/Metal
  kernel (falls back to host add).
- `src/core/observability.mm:512` — TODO: use `[device totalMemory]` when the
  SDK supports it (macOS 13.0+).
- `src/core/observability.mm:533` — TODO: VRAM tracking via
  MetalMemoryAllocator buffer accounting (unimplemented).

All other "unsupported" hits under `src/` are legitimate `fail()`/throw
validation at trust boundaries — not debt.

## B. `ponytail:` markers — 13 remaining, all triaged (PONYTAIL-DEBT.md)

- **6 healthy — leave**: `src/runtime/qsa_selection.cpp:83` (per-token host
  sort), `src/backend/metal/metal_backend.mm:111` (wrap_buffer exact-base),
  `src/backend/metal/metal_shaders.mm:217` + `include/tekom/backend/cpu/cpu_backend.h:926`
  (block-scale re-reads, profiler-triggered), `src/core/quantization.cpp:88`
  (1-byte scale caps block_max at 7.0), `src/core/turbo_quant.cpp:107`
  (per-row heap buffer, profiler-triggered).
- **3 with tightened measurable triggers**:
  `include/tekom/runtime/transformer_executor.h:371` (spec-rollback snapshot
  copies ~60 MB/round — trigger: MTP-round profiling shows it hot),
  `src/runtime/executor_attention.cpp:653` (B×KV staging memcpy per layer —
  trigger: concurrent slots > ~4 or profiled),
  `src/runtime/executor_ffn.cpp:141` (one round-trip per row — trigger:
  dispatch count dominates prefill).
- **1 canonical memory gate**: `include/tekom/test/test_common.h:63`
  (one-shot snapshot, real trigger — replaced the 7 untriggered copies).
- **3 added 2026-12-13** (KV work): `src/model/llama_context.cpp:52`
  (KV-pool creation-time statvfs ceiling — mid-run disk-full can still
  SIGBUS; upgrade: admission/quota + write budget), `:308` (hot-tier
  enforcement full O(pool_blocks) scan per enforcing call; upgrade: a
  (stamp, block) heap if it ever shows in a profile), `:349` (madvise range
  bleeds across page boundaries — block strides aren't page multiples; a
  demote can spuriously cold one hot neighbour, cost = one refault; upgrade:
  page-aligned block layout, Splash's 4 KiB pages / MFlashKV).
- Observation (not a marker): 3 copies of the memory-measure body remain
  (`test_bert_encoder.cpp`, `test_deepseek_mla_smoke.cpp`, `test_common.h`)
  — shared helper optional if a fourth appears.

## C. Subsystem README gaps (canonical sections; one line each)

### backend/cuda
- Quantized `dispatch_gemv` not implemented / not advertised (only direct
  `gemv_fp8_e5m2` wired); `dispatch_matmul` naive (cuBLAS/tiled in production);
  flash attention loops head-by-head with a fixed `seq_k > 2048` split
  heuristic.
- **CUDA `dispatch_flash_attention` indexes head-major and "needs a different
  fix" (per-head gather/transpose) — unverified, no CUDA device here.**
  (runtime README)

### backend/metal
- `dispatch_gemv` dequant fallback holds a full `n_rows × n_cols` FP32 copy
  per matrix (4× raw size, cached for the backend's lifetime).
- `matmul_kernel` + attention kernels are reference implementations (no MPS).
- ~~`paged_attention_v1` is dead code~~ **REMOVED 2026-12-12**
  (`chore/remove-dead-paged-attention-v1`): the interface virtual, both
  backends' implementations, the MSL shader, the CUDA kernel, and the
  write-only `caps.paged_attention` flag are gone; the IR placeholder path
  now reports "not implemented" like its CPU branch always did.

### core
- `GradientTape` is FP32-only, handful of ops (not autodiff).
- `MemoryPlanner` scratch sizes hardcoded; `try_reuse_buffer` is a documented
  dead path (`buffer_slots_` never populated).
- Staging buffers fall back to the regular allocator (no real pinned/shared
  memory).
- Off-CPU quantized GEMV is partial: CUDA `dispatch_gemv` throws — all quant
  types fall back to FP32 matmul there.
- Q8_1 dequant (`qs*d`) is a tekom addition (no reference scalar dequant);
  covered by the golden byte-exact test.

### grammar
- No memoization (`accepts`/`advance` re-normalize from scratch).
- Token elements `<[id]>` / `<name>` throw; no lazy triggers / mid-generation
  rule switches; user grammars not prefilled.

### ir
- RoPE GPU-only with hardcoded defaults; CPU fallback logs "not implemented".
- PagedAttention uses placeholder block tables/context lens, assumes MHA
  (`n_kv_heads == n_heads`); CPU fallback unimplemented.
- ONNX parser is a simplified hand-rolled decoder, not ONNX-runtime.
- Graph output = last weight tensor (convention, not a termination rule).

### model
- LoRA re-quantization is reference-types-only; other quants throw at load;
  supported types pay an extra quantize/dequantize round (step-level noise).
- Per-arch `name_map` is small — a GGUF with an unknown embedding-tensor name
  loads everything else then throws `Token embedding weights not loaded`.
- `handle_sigint` does nothing beyond printing.
- `llama_scheduler` impl lives in `llama_context.cpp` (tight coupling).
- KV pool SSD tiering (ADR 0020) ceilings: the `fstatvfs` headroom guard is
  creation-time only (a disk filling mid-run can still SIGBUS on writeback),
  and co-tenant page-cache churn can evict hot KV (fault-in latency, not
  corruption). A bounded opt-in hot tier exists (ADR 0022:
  `TEKOM_KV_HOT_BUDGET`, QSA-gather decode only; dense paths stay on the
  emergent page-cache management); Splash-style admission/quota remains
  future work. Opt-out: `TEKOM_KV_STORAGE=ram`.
- NVFP4 KV (ADR 0021): in-kernel dequant deferred — the type is excluded
  from the on-the-fly `dispatch_flash_attention_quant` path (the MSL kernel
  has no NVFP4 case), so attention stages via the FP32-build path; storage
  compression is fully realized. Real-model generation quality unverified
  (codec is a verbatim port of the published format; synthetic e2e cos>0.98
  vs f32 is the pinned bar).

### runtime
- M>1 dequant runs on host for the 8 legacy/unkernelled types and all
  non-Metal backends; embedding table stays FP32 (~4 GB @ 248k vocab);
  norm weights assumed F32 (quantized norm throws).
- RoPE is a host computation, serialized with the layer.
- QSA gather is decode-only; prefill stays masked-dense (varlen gather kernel
  would be needed; MoE-GEMM-dominated anyway).
- **MTP speculative decoding: single-active-request, qwen4-only. Real-model
  verification EXECUTED 2026-12-12 (unwatched) — found a bug, then fixed
  it**: upstream `llama-server --spec-type draft-mtp` on the same GGUF+prompt
  reproduces the pinned text exactly; tekom MTP-off (`TEKOM_MTP=0`) matches
  the pin exactly; tekom MTP-on DIVERGED at token 7. Root cause: the
  partial-acceptance rollback restored the pre-verify SSM/PLE snapshot,
  erasing the COMMITTED rows' folds too — later rounds ran on state missing
  committed positions (synthetic tests couldn't see it: the random-weight
  SSM contribution is too weak to flip any argmax). Fix (`ed36c0d`, ADR 0012
  addendum): the rollback now replays the committed prefix through
  `ctx_.decode` — the same committed-prefix replay DFlash2's driver already
  had. Verified: K=1/2/3 + gather-off all reproduce the pin byte-identical
  on the real model; regression test
  `qwen4_mtp_partial_round_preserves_committed_state` RED→GREEN; suite
  97/97. (MTP-on is still slower than MTP-off on this model — low draft
  acceptance is a perf follow-up, not correctness.)
- **DFlash2: single-active-request, inkling2-only.** ~~README still says "not
  yet real-model verified / phase 4"~~ **STALE — CORRECTED 2026-12-12**: the
  README bullet now records ADR 0013 phase-4 verification (draft-on ==
  draft-off token-for-token, 2026-12-10; the real-model gate caught two
  rollback bugs the synthetic lanes cannot see). (ADR 0013)
- GPU "plan" is a single op — no kernel-launch overlap (effectively
  synchronous execute).
- KV staging rebuilt per attention (O(ctx) work) except the Metal decode
  fast path; KV writes host-side per token per KV head.
- GEMM transposes on host for CUDA + CPU uncovered-type paths (bounded by
  reusable scratch buffers).
- MLA K/V rows are full-width: V zero-padded to 192 (~33% extra KV bytes);
  latent-width native MLA cache/kernel would cut it.

### server
- `/health` returns 200 regardless of state; vocab-size mismatch warned, not
  reconciled; `llama_context::complete()` hardcodes EOS as token 0.
- ~~No timeout enforcement~~ **RESOLVED 2026-12-12 (ADR 0019)**:
  `timeout_seconds` bounds the scheduler wait → 504 on expiry. Ceiling: the
  worker is released but the queued request is not cancelled; the direct
  `ctx_->complete()` path has no seam.
- ~~Request bodies parsed by string search — no JSON validation~~
  **RESOLVED 2026-12-12 (ADR 0019)**: trust-boundary gate (tokenizer
  `JsonParser`) — well-formed JSON object + string role/content messages,
  else 400; `/v1/completions` requires prompt-or-messages. Extraction stays
  lenient by design; the gate is the validator. Pinned by
  `tests/server/test_server_validation.cpp`.
- Demo-mode hack: repeated-character / `"77"` output overwritten with a
  canned success message — masks real generation failures.
- JSON responses hand-built; `escape_json_string` handles only `"\ \n \r \t`.
- One request per connection (no keep-alive despite the SSE header);
  `handle_messages` has no `x-api-key` / `anthropic-version` validation.
- qwen4 interim caveat: single-stream (QSA kpool/PLE-conv batch-global;
  QSA multi-slot throws loudly; a qwen4 variant WITHOUT QSA layers is
  unprotected — pre-existing, ADR 0018-recorded).

### tokeniser
- BPE pre-tokenizer is a hand-rolled LLAMA3-regex equivalent (validated on
  the 5896-case oracle fuzz); `RegexSplitter` is a PCRE subset (unsupported
  constructs throw).
- tiktoken GGUF-embedded path: o200k pattern + per-model special ids not
  wired (cl100k constant only); HF `tokenizer.json` path is complete.
- `tokenizer.ggml.normalizer` ignored on the BPE path; `clean_spaces` not
  applied.
- Streaming decode holds the final fed token (output can lag one token).
- Unigram is deterministic best-path only (no NBest/sampling); SentencePiece
  engine covers BPE only.
- `Precompiled` normalizer is per-code-point, not per-grapheme-cluster.
- `json_parser.h` known high-complexity hotspot (cognitive complexity ≥ 18).
- One documented oracle divergence (0.22.2 fold-optimized BPE lossy case);
  tekom follows canonical lossless BPE, corpus carries the correction.
- `test_hf_corpus.cpp` self-skips when real tokenizer files are absent.

### util
- Util sources double-compiled into both `tekom_util` and `tekom` static libs
  (harmless today; matters only if ever linked together with differing defs).

### vision
- MiniCPM-V: no local fixture; encoder best-effort; Metal path documented
  unverified.

- PDF: no full-page rasterizer; JBIG2/CCITT/JPX images, raw-Flate PNG-style
  predictors, indexed/ICC color spaces, ToUnicode mapping all throw with
  context; no OCR.
- `qwen3vl_metal_parity` opt-in (~4 min, memory-heavy) — excluded from this
  machine's ctest gate.

### build & packaging (bridged for v0.1.0, 2026-12-13 — ADRs 0023/0024)
- Install surface is deliberately minimal: `run_server` + the unified
  `libtekom.a` + `include/tekom/**` (`.DS_Store` excluded). Examples stay
  in-repo (dev tools, run from the build tree); the sub-libraries
  (tekom_core etc.) are NOT installed — the unified `tekom` target is
  self-contained, and eight archives would only make users guess.
- CPack generators narrowed to TGZ/ZIP (the verified surface): DEB/RPM need
  dpkg/rpmbuild toolchains, DragNDrop wants an .app bundle — add them when
  someone actually ships those formats. `package_release.py` now works
  (clean tree under `<output>/build`, packaging ON, binary + source cpack).
- `cmake/Version.cmake` is STILL never included by the root CMakeLists (dead
  infra; `project(tekom VERSION 0.1.0)` is the single source of truth) —
  wire or delete before the two can drift.
- Homebrew (ADR 0024): source-build formula only — NO bottles (needs CI +
  published release), no dedicated `homebrew-tekom` tap repo (users need
  the two-argument tap URL because the repo is not named `homebrew-*`).
  Stable-formula sha256 is a placeholder until release time. **Linux build
  unverified from this machine** — `project()` requests OBJCXX
  unconditionally; that is the suspect if a Linux configure breaks (one-line
  fix — OBJCXX behind `if(APPLE)` — waits for evidence).
- Repo hygiene (flagged 2026-12-13; partially addressed by e550592 —
  AIEF→tekom rebrand, specs/ + Improvement-suggestions removal,
  compile_commands.json untracked+ignored, test/bench model paths
  de-localized): remaining — `.venv/` (133 MB, untracked, NOT in .gitignore),
  stray `Testing/` at the repo root (ctest leftover), ~12 other `scripts/*`
  files untracked (only the release-critical ones are committed;
  `package_release.py` was force-added from `.git/info/exclude`).

## D. ADR-recorded follow-ups & deferred verification

- **0018** (2026-12-12): qwen4 per-slot kpool = the follow-up if qwen4
  concurrency is ever wanted; qwen4-without-QSA unprotected under multi-slot
  (pre-existing).
- **0012**: MTP real-model smoke + oracle deferred (memory-blocked) — see C.
- **0009**: quantized pooled keys (f16) deferred, not rejected (FP32 first).
- **0011**: row-parallel matmul deferred until re-measurement.
- **0017**: output-stage throughput follow-up deferred (must run after the
  dflash2 stage).
- **0002**: MiniCPM-V-4.x architecture explicitly deferred; full-page PDF
  rasterization deferred.
- **0004**: full llama.cpp-style gemma4 port deferred (MoE shared-expert…).
- ~~Likely-stale claims (ACTIONABLE: verify + update)~~ **DONE 2026-12-12**:
  all four verified against evidence and corrected in place — 0008:115-120
  (engram disk-resident by design + smoke verified 12-05/re-passed 12-12),
  runtime-README DFlash2 bullet (ADR 0013 phase-4 GREEN 2026-12-10; the ADR
  itself was already current), 0014:6 (0013 merged 2026-12-12), 0015:108
  (server e2e executed 2026-12-12 — garble investigation, `.tmp/garble4_server.log`).

## E. Test hygiene

- ~~`tests/parser/test_gguf_min.cpp` writes hardcoded `/tmp` files without
  checking the write~~ **FIXED 2026-12-12** (`fix/gguf-min-tmp-writes`):
  writes now go to `../.tmp/test_gguf_min_t{1,2}.gguf` (created on demand,
  open + post-close failure REQUIRE-checked); 20-parallel + 10-sequential
  stress runs, 0 failures.

## F. Git-level

- **release-1 is 132 commits ahead of origin/release-1 (230 ahead of
  origin/main) — NOT pushed** (push only on explicit ask; the v0.1.0
  release act — tag → FF-merge main → push → gh release draft — is staged
  and gated on the user's GO, head 49cdfbf).
- Unmerged branch: `backup-pre-rebase-release-1` (stale pre-rebase backup —
  deletion candidate, confirm before removing).
- 3 stashes: two GitHub Desktop backups
  (`backup-pre-rebase-release-1`, `main`) + "user gitignore tweaks
  pre-consolidation 2026-11-07" on `feat/tokenizer-hf-support`.

## Actionable summary (no trigger, no owner)

1. ~~Root-cause + fix the real-model MTP spec-round bug~~ **DONE 2026-12-12**
   (`ed36c0d` on fix/mtp-realmodel-invariance): the partial-acceptance
   rollback now replays the committed prefix (the fold-erasure root cause +
   evidence trail in the runtime gap entry above and `.tmp/mtp_verification_evidence.log`).
   Remaining perf follow-up (not correctness): draft acceptance is low —
   MTP-on 24.4s vs MTP-off 10.4s for 16 tokens; draft quality (the MTP
   block's quantized weights / h-input chain) is the next optimization
   target if MTP speed matters. Tooling that works: `.tmp/mtp_oracle_driver.cpp`
   (complete(), prints MTP_AVAILABLE/tokens/text/time), `.tmp/mtp_round_probe.cpp`
   (per-round dump), `.tmp/run_upstream_mtp.sh` (llama-server /completion —
   NOTE: llama-cli b12964 enters interactive chat mode with -p and blocks on
   stdin; never use it unattended).
2. ~~`test_gguf_min.cpp` → `.tmp/` + write verification~~ **DONE 2026-12-12**
   (`fix/gguf-min-tmp-writes`; stress-verified, see the Test-hygiene entry).
3. ~~Fix or delete dead `paged_attention_v1`~~ **DONE 2026-12-12**
   (`chore/remove-dead-paged-attention-v1` — fully removed; see the
   backend/metal gap entry).
4. ~~Verify + update the four stale doc claims in D~~ **DONE 2026-12-12**
   (all four verified against evidence + corrected in place; see D).
5. ~~Server input-validation / timeout hardening~~ **DONE 2026-12-12**
   (`fix/server-trust-boundary`, ADR 0019 — gate + 400s + scheduler-path
   timeout; see the C/server entries for the ceilings). Remaining server
   gaps (demo-mode hack, hand-built JSON, no keep-alive) are unchanged.
6. Decide the fate of `backup-pre-rebase-release-1` + the three stashes.