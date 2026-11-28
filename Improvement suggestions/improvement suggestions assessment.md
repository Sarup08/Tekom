# Improvement-Suggestion Assessment (2026-11-27)

Record of the honest feasibility/worth ranking of the two files in this folder:
`prefill improvements.md` and `decode improvements.md`.

## Framing

**The two source files are not engineering documents.** They are AI-drafted
speculation with heavy hype and unverifiable claims: fake/uncheckable
citations, guaranteed speedups ("8×", "90%", "massive"), and techniques gated
to hardware tekom doesn't target. Treat every number as a direction, not a
promise.

**tekom context** (the context for every score): a C++17 engine with CPU +
Metal (+CUDA-ish secondary) backends, developed and verified primarily on
Apple Silicon (Metal + CPU). The engine already has: fused dequant+matmul
kernels, native per-quant GEMV kernels (decode M==1), batched matmuls, Metal
GPU timestamps (unwired), and a wall-time benchmark (added 2026-11-27).

## Prefill improvements — ranked

| # | Technique | Feasibility (0-10) | Work | Worth | tekom fit |
|---|---|---|---|---|---|
| 1 | Epilogue fusion (activation + quant scale in matmul accumulator) | 4 | Large | Med | Real but hard; extend fused dequant+matmul; Metal `simdgroup_matrix` (M3/M4) tractable; PTX per-generation is a rabbit hole |
| 2 | Token Clustering / Redundancy Pruning | 3 | Large | Low | Accuracy-risky (silent context loss); requires a new early-similarity subsystem |
| 3 | Monokernel (persistent all-layer kernel) | 1 | Massive | No | Not viable on Apple/Metal (no cooperative-grid guarantee; TDR timeout) |
| 4 | Final-Layer Sequence Dropping | 2 | Large | Low | Accuracy-degrading; warp divergence; structural rewrite for the 48-slot hybrid |
| 5 | Sub-Byte Native UMMA (FP2/FP3/E2M1) | 1 | Massive | No | NVIDIA Blackwell / CDNA4 only; Metal has no sub-byte hardware |
| 6 | Intra-warptime SRAM pipelining (double-buffered KV writes) | 5 | Large | Med | Genuine but deep kernel rewrite; not currently the bottleneck |

**Prefill verdict:** only epilogue fusion (Metal M3/M4+) is worth prototyping;
large, arch-specific, multi-month. Overall worth ~3/10.

## Decode improvements — ranked

| # | Technique | Feasibility (0-10) | Work | Worth | tekom fit |
|---|---|---|---|---|---|
| 1 | **Channel-Last / Coalesced quantized weight layout** | **8** | Small-med | High | Passive memory-layout change; portable; tekom's 3D expert tensors `[K,N,E]` (expert-major) are the natural re-block target; no algorithm change |
| 2 | **Prompt Suffix Lookup** (lookahead without a draft model) | **7** | Medium | Med-High | Host-side prompt-repetition scan + verification; no draft model, no weights, no hardware |
| 3 | Double-buffered weight streaming (async prefetch) | 6 | Large | Med | Real, portable; substantial cross-backend rewiring of executor buffer discipline |
| 4 | KV-Cache Pre-Fetching (predictive page walker) | 5 | Medium | Med | Portable-ish; tekom's 48-slot looped KV is not a clean "page" abstraction; L2-pollution risk |
| 5 | Speculative KV-Cache Forking (Copy-on-Write) | 6 | Large | Med (with draft model) | Host-side, portable; only matters once a draft/MTP path is built (not yet) |
| 6 | TMEM / AGPR register pinning | 1 | Massive | No | NVIDIA Blackwell / AMD CDNA only; hardware missing on Metal/Apple |
| 7 | Warp-Slicing Co-Execution | 1 | Massive | No | Requires draft model + hardware partitioning; Metal scheduler can't hold it |
| 8 | Huffman KV-cache decompression (Ecco-style) | 2 | Massive | Low | High register pressure; no empirical backing; tekom stores fp32 KV |
| 9 | Dynamic Speculation Depth | 2 | Large | No (yet) | Needs a draft model — deferred |
| 10 | Tree-Attention Masking (FlashInfer) | 1 | Massive | No | Requires draft model + deep index bookkeeping |

**Decode verdict:** Channel-Last layout (#1) and Prompt Suffix Lookup (#2) are
the two worth building — tekom-compatible, host/loader-level, portable.
Everything else either needs a draft model (deferred) or targets hardware
tekom doesn't run on. Overall worth ~6.5/10 for the two worthwhile ones.

## Summary ranking (by genuine value for THIS engine)

| Rank | Technique | Score |
|---|---|---|
| 1 | Channel-Last / coalesced weight layouts | 8/10 — small work, high value, portable |
| 2 | Prompt Suffix Lookup (lookahead, no draft) | 7/10 — medium work, med-high value |
| 3 | Epilogue fusion (Metal M3/M4+) | 5/10 — real but arch-specific + large |
| 4 | Double-buffered weight streaming | 5/10 — real but touches every backend |
| 5 | KV-cache pre-fetching | 4/10 — plausible, some L2-pollution risk |
| 6 | Token clustering | 3/10 — research bet, accuracy risk |
| 7 | Final-layer sequence dropping | 2/10 — accuracy + structural rewrite |
| 8 | Speculative KV forking | 3/10 — only with a draft model |
| 9 | Huffman KV decompression | 2/10 — complexity ≫ gain |
| 10 | Dynamic speculation depth / tree-attention | 2/10 — needs draft model |
| 11 | TMEM/AGPR pinning, Warp-Slicing | 1/10 — hardware tekom doesn't target |
| 12 | Monokernel, Sub-Byte UMMA | 1/10 — not viable on Apple/Metal |
| 13 | Intra-warptime SRAM pipelining | 4/10 — real but deep kernel rewrite |

**Caveat to the whole file set:** the files are full of confident-but-
unverifiable numbers. The most honest benchmark observation from what was
actually measured (2026-11-27): the CPU leg (~1.4 tok/s) is ~10× slower than
Metal (~13.1 tok/s) on the same 1B model — the CPU-path gap (dequant + host
matmul) is the thing actually worth profiling before any of this.

**Recommendation:** build (1) Channel-Last layout and (2) Prompt Suffix
Lookup; profile; then revisit epilogue fusion on Metal only if the profile
says it matters.
