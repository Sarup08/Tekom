# Tekom  Repository Map

## Purpose

This repository is organized around a single principle:

> **Every directory has one responsibility.**

Every feature follows the same lifecycle:

```
Idea
    ↓
Task
    ↓
Architecture
    ↓
Public Interface
    ↓
Implementation
    ↓
Tests
    ↓
Benchmarks
    ↓
Examples
    ↓
Documentation
```

If a file does not match the responsibility of a directory, it probably belongs somewhere else.

---

# Repository Layout

```text
tekom/
├── README.md
├── AGENTS.md
├── PRD.md
├── repo_map.md
│
├── CMakeLists.txt
├── main.cpp   # legacy entry point (mlx_engine); not a CMake target
│
├── cmake/
│   ├── CompilerOptions.cmake
│   ├── Warnings.cmake
│   ├── Dependencies.cmake
│   ├── CUDA.cmake
│   ├── Metal.cmake
│   ├── Testing.cmake
│   ├── Packaging.cmake
│   ├── Version.cmake
│   └── version.h.in          # version macros for configure_file
│
├── docs/
│   ├── architecture/                              # empty (planned, not yet written)
│   ├── subsystems/
│   │   ├── backend/
│   │   │   ├── cuda/
│   │   │   │   └── README.md
│   │   │   └── metal/
│   │   │       └── README.md
│   │   ├── core/
│   │   │   └── README.md
│   │   ├── grammar/
│   │   │   └── README.md
│   │   ├── ir/
│   │   │   └── README.md
│   │   ├── model/
│   │   │   └── README.md
│   │   ├── runtime/
│   │   │   └── README.md
│   │   ├── server/
│   │   │   └── README.md
│   │   ├── tokeniser/
│   │   │   └── README.md
│   │   ├── util/
│   │   │   └── README.md
│   │   └── vision/
│   │       └── README.md
│   ├── contracts/                                 # empty
│   ├── api/                                       # empty
│   ├── development/                               # empty
│   ├── performance/                               # empty
│   ├── decisions/
│   │   ├── 0001-quant-decode-module.md
│   │   ├── 0002-vision-track-decode-metal-textarch.md
│   │   └── 0003-gemma4-audio-track.md
│   ├── diagnostics/
│   │   └── phase-6.11.10-ffn-rmsnorm.md
│   └── reports/
│       ├── inference_path_report.md
│       ├── phase_5_final_report.md
│       ├── PHASE_6.15_REPORT.md
│       ├── PHASE_6.15_REPORT2.md
│       ├── phase_616_final_report.md
│       ├── phase_617_final_report.md
│       └── phase-6.11.11-gpu-native-rmsnorm.md
│
├── include/
│   └── tekom/
│       ├── core/
│       │   ├── batching.h             # InferenceRequest + continuous-batch scheduler
│       │   ├── gradient_tape.h        # automatic-diff tape
│       │   ├── log.h                  # log levels + logger
│       │   ├── memory_planner.h       # scratch-buffer planning (ScratchBuffer/ScratchType)
│       │   ├── memory.h               # IMemoryAllocator interface + Buffer handle
│       │   ├── observability.h        # Metrics, trace spans, trace collector
│       │   ├── operation.h            # IOperation interface
│       │   ├── ops.h                  # concrete ops (Add/Mul/Fill/...)
│       │   ├── program.h              # executable op program
│       │   ├── quant_block.h          # quantized block layout (QuantLayout)
│       │   ├── quant_tables.h         # auto-generated IQ codebook tables
│       │   ├── quantization.h         # QuantScheme/QuantParams/QuantizedTensor
│       │   ├── tensor.h               # Tensor: shape, dtype, data, quantized storage
│       │   └── types.h                # Shape, DType, QuantType
│       ├── backend/
│       │   ├── backend.h              # IBackend interface, KernelCapability, Backend
│       │   ├── backend_factory.h      # factory routing to CUDA/Metal/CPU backends
│       │   ├── gpu_backend.h          # GpuBackend wrapper (stub)
│       │   ├── cpu/
│       │   │   ├── cpu_allocator.h    # CpuMemoryAllocator
│       │   │   └── cpu_backend.h      # CpuBackend (IBackend)
│       │   ├── cuda/
│       │   │   ├── cuda_backend.h     # CudaBackend, CudaStream, CudaMemoryAllocator
│       │   │   └── cuda_kernels.h     # CUDA kernel declarations (fused/quantized GEMV)
│       │   └── metal/
│       │       └── metal_backend.h    # MetalBackend (IBackend)
│       ├── ir/
│       │   ├── ir.h                   # IRLayer/IRGraph
│       │   ├── ir_executor.h          # IRExecutor + GraphOptimizer
│       │   ├── model_loader.h         # ModelLoader (weight-load entry)
│       │   ├── gguf_parser.h          # GGUF file parser
│       │   ├── safetensors_parser.h   # safetensors file parser
│       │   ├── onnx_parser.h          # ONNX file parser
│       │   └── hf_cache_resolver.h    # HuggingFace cache path resolver
│       ├── grammar/
│       │   └── gbnf.h                 # GBNF grammar parser + NFA matcher (constrained decoding)
│       ├── model/
│       │   ├── llama_model.h          # LlamaModel: arch/quant enums, weight load
│       │   ├── llama_context.h        # sampling state (llama_token_data/params)
│       │   └── llama_scheduler.h      # request scheduling (llama_request/scheduler)
│       ├── runtime/
│       │   ├── transformer_executor.h # transformer forward-pass executor
│       │   ├── kpool_cache.h          # QSA indexer k-pool state (ADR 0009)
│       │   ├── qsa_selection.h        # QSA lightning scores + selection mask
│       │   ├── speculative_decode.h   # MtpSpecDecoder — qwen4 MTP draft→verify rounds (ADR 0012)
│       │   ├── layer_scheduler.h      # LayerExecutionScheduler base + LayerOp
│       │   ├── cuda_layer_scheduler.h # CUDA layer scheduler
│       │   ├── metal_layer_scheduler.h # Metal layer scheduler
│       │   └── weight_dispatcher.h    # WeightDispatcher (quantized weights)
│       ├── server/
│       │   ├── server.h               # HTTP server + chat-completion request structs
│       │   └── web_ui.h               # WebUI
│       ├── tokenizer/
│       │   ├── tokenizer_base.h       # ITokenizer interface
│       │   ├── tokenizer.h            # Tokenizer (default ITokenizer impl)
│       │   ├── bpe_tokenizer.h        # byte-level GPT-2 BPE (llama-bpe parity + HF BPEOptions)
│       │   ├── added_token_scan.h     # shared added-token scan (trie + boundary flags)
│       │   ├── unigram_tokenizer.h    # SentencePiece unigram tokenizer
│       │   ├── unigram_viterbi.h      # probability unigram Viterbi (HF Unigram core)
│       │   ├── sentencepiece.h        # SPM .model binary reader + SPM BPE core
│       │   ├── wordpiece_tokenizer.h  # WordPiece tokenizer
│       │   ├── regex_split.h          # RegexSplitter (PCRE-subset engine, HF Split stage)
│       │   ├── normalizer.h           # text normalization (INormalizer/...)
│       │   ├── pretokenizer.h         # pre-tokenization splits
│       │   ├── json_parser.h          # JsonValue/JsonParser (vocab JSON, \u surrogate pairs)
│       │   ├── unicode_classes.h      # unicode ranges
│       │   ├── unicode_normalization.h # NFC/NFKC (CPython-algorithm port, generated tables)
│       │   └── utf8.h                 # UTF-8 decode/encode helpers
│       ├── util/
│       │   └── inflate.h              # zlib/deflate inflate (shared core; PNG/PDF)
│       ├── vision/
│       │   ├── vision.h               # VisionModel/VisionEncoder + preprocessing helpers
│       │   ├── image_decode.h         # PNG/JPEG decode (magic-detect decode_image)
│       │   └── pdf_decode.h           # PDF decode (per-page text + images)
│       └── test/
│           ├── test_common.h          # shared test framework (TestRegistry)
│           └── synthetic_model.h      # SyntheticModel for tests/benchmarks
│
├── src/
│   ├── core/
│   │   ├── batching.cpp               # continuous-batch scheduler impl
│   │   ├── gradient_tape.cpp          # gradient tape impl
│   │   ├── log.cpp                    # logging impl
│   │   ├── memory_planner.cpp         # scratch planning impl
│   │   ├── observability.mm           # metrics/traces impl (ObjC++)
│   │   ├── quant_block.cpp            # quant-block dequant math
│   │   └── quantization.cpp           # quantization/dequant impl
│   ├── backend/
│   │   ├── gpu_backend.cpp            # GpuBackend stub (placeholder kernels)
│   │   ├── cpu/
│   │   │   ├── cpu_allocator.cpp      # CPU allocator impl
│   │   │   └── cpu_backend.cpp        # CPU backend impl
│   │   ├── cuda/
│   │   │   ├── cuda_backend.cpp       # CUDA backend impl
│   │   │   └── cuda_kernels.cu        # CUDA kernel impls
│   │   └── metal/
│   │       ├── metal_backend.mm       # Metal backend core (device, pipelines, scopes)
│   │       ├── metal_dispatch_attn.mm # attention dispatch (flash + paged + quant-KV)
│   │       ├── metal_dispatch_gemv.mm # quantized GEMV + dequant-transpose dispatch
│   │       ├── metal_dispatch_ops.mm  # elementwise/matmul/norm/swiglu/rope dispatch
│   │       ├── metal_internal.h       # shared internals (queue/allocator, wrap_buffer, IQ offsets)
│   │       └── metal_shaders.mm       # embedded MSL sources + pipeline registry
│   ├── ir/
│   │   ├── gguf_parser.cpp            # GGUF parser impl
│   │   ├── hf_cache_resolver.cpp      # HF cache resolver impl
│   │   ├── ir_executor.cpp            # IR executor impl
│   │   ├── model_loader.cpp           # model loader impl
│   │   ├── onnx_parser.cpp            # ONNX parser impl
│   │   └── safetensors_parser.cpp     # safetensors parser impl
│   ├── grammar/
│   │   └── gbnf.cpp                   # GBNF parser + pushdown-stack matcher
│   ├── model/
│   │   ├── llama_context.cpp          # sampling context impl
│   │   └── llama_model.cpp            # model load + arch handling
│   ├── runtime/
│   │   ├── cuda_layer_scheduler.cpp   # CUDA scheduler impl
│   │   ├── executor_attention.cpp     # executor: attention (rope, flash, MLA)
│   │   ├── executor_common.cpp        # executor: shared helpers (norms, scratch, weights)
│   │   ├── executor_embeddings.cpp    # executor: embeddings + final norm + LM head
│   │   ├── executor_ffn.cpp           # executor: dense FFN + MoE
│   │   ├── executor_gemma4.cpp        # executor: Gemma-4 PLE
│   │   ├── executor_inkling.cpp       # executor: Inkling-2 looped layer
│   │   ├── executor_qwen4.cpp         # executor: Qwen4 layer (HC + SSM + MoE + PLE)
│   │   ├── executor_recurrent.cpp     # executor: recurrent layers (SSM/KDA/GDN/shortconv)
│   │   ├── layer_scheduler.cpp        # scheduler base impl
│   │   ├── metal_layer_scheduler_factory.mm # table-driven Metal device init
│   │   ├── metal_layer_scheduler.mm   # Metal scheduler impl
│   │   ├── transformer_executor.cpp   # executor driver (prefill/decode/async, KV cache)
│   │   ├── kpool_cache.cpp            # QSA indexer k-pool state impl (ADR 0009)
│   │   ├── qsa_selection.cpp          # QSA lightning scores + selection impl
│   │   ├── speculative_decode.cpp     # MtpSpecDecoder round driver impl (ADR 0012)
│   │   └── weight_dispatcher.cpp      # weight dispatcher impl
│   ├── server/
│   │   ├── main_server.cpp            # server executable main()
│   │   ├── server.cpp                 # HTTP server impl
│   │   └── web_ui.cpp                 # WebUI impl
│   ├── tokenizer/
│   │   ├── bpe_tokenizer.cpp          # BPE tokenizer impl (legacy + HF BPEOptions)
│   │   ├── normalizer.cpp             # normalizer impl
│   │   ├── pretokenizer.cpp           # pretokenizer impl
│   │   ├── regex_split.cpp            # RegexSplitter impl (matcher + link_cont)
│   │   ├── sentencepiece.cpp          # SPM .model reader + SPM BPE core
│   │   ├── tokenizer.cpp              # Tokenizer impl (HF auto-detect, parse_from_hf)
│   │   ├── unicode_classes.cpp        # unicode class tables impl
│   │   ├── unicode_normalization.cpp  # NFC/NFKC tables impl
│   │   ├── unigram_tokenizer.cpp      # unigram tokenizer impl
│   │   ├── unigram_viterbi.cpp        # probability unigram Viterbi impl
│   │   ├── utf8.cpp                   # UTF-8 codec impl
│   │   └── wordpiece_tokenizer.cpp    # WordPiece tokenizer impl
│   ├── util/
│   │   ├── util.cpp                   # empty placeholder
│   │   └── inflate.cpp                # zlib/deflate inflate core
│   ├── vision/
│   │   ├── vision.cpp                 # VisionModel (load) + VisionEncoder (encode gemma4v/qwen3vl/minicpmv)
│   │   ├── image_decode.cpp           # hand-rolled PNG + baseline JPEG decode
│   │   └── pdf_decode.cpp             # hand-rolled PDF decode (per-page text + images)
│   └── apps/                          # empty
│
├── tests/
│   ├── vision/
│   │   ├── test_vision.cpp             # vision encoders (gemma4v/qwen3vl smokes) + executor interleave + resize/normalize unit checks
│   │   ├── test_image_decode.cpp       # PNG/JPEG decode (color/palette/16-bit/filters, defensive throws, synthetic JPEG, magic-detect)
│   │   └── test_pdf_decode.cpp         # PDF decode (text/TJ extraction, raw Flate + DCTDecode images, multi-page, defensive throws)
│   ├── core/
│   │   ├── test_batching.cpp          # ContinuousBatchScheduler: priority order/results, collect wakes on completion
│   │   ├── test_bool.cpp              # bool dtype test
│   │   ├── test_gguf_parser.cpp       # GGUF parser test
│   │   ├── test_gguf_stderr.cpp       # GGUF stderr behavior
│   │   ├── test_json_parser.cpp       # JSON parser test
│   │   ├── test_rope_asan.cpp         # RoPE under ASan
│   │   ├── test_simple.cpp            # minimal smoke test
│   │   ├── test_str.cpp               # string ops test
│   │   ├── test_transformer_executor.cpp # transformer executor test
│   │   ├── test_trunc.cpp             # truncation test
│   │   └── test_utf8.cpp              # UTF-8 codec test
│   ├── backend/
│   │   └── test_paged_attention_cache.cpp # paged_attention_v2 vs CPU reference (GQA/MHA/empty/gap/magnitudes/multi-slot)
│   ├── parser/
│   │   ├── test_gguf_debug.cpp        # GGUF debug test
│   │   ├── test_gguf_min.cpp          # minimal GGUF test
│   │   ├── test_gguf_parser.cpp       # GGUF parser test
│   │   ├── test_gguf_shards.cpp       # split GGUF: resolve_shards/parse_shards + llama_model e2e
│   │   ├── test_gguf_simple.cpp       # simple GGUF test
│   │   ├── test_gguf_stderr.cpp       # GGUF stderr behavior
│   │   └── test_json_parser.cpp       # JSON parser test
│   ├── model/
│   │   ├── test_bert_encoder.cpp      # M7: BERT/encoder track (synthetic BERT through builder+executor; bge-small fixture: CLS pin, CPU<->Metal parity, non-causal vs causal, pooler math; skips without model)
│   │   ├── test_continuous_batching.cpp # D6-P3: two concurrent temp-0 runs == serial, slot isolation, exhaustion
│   │   ├── test_deepseek_mla_smoke.cpp  # M6: real-GGUF DeepSeek-V2-Lite smoke (MLA + MoE; finite/non-uniform logits, pinned greedy prefix, CPU<->Metal parity; skips without model / <~12 GiB headroom)
│   │   ├── test_gemma4.cpp              # Track 3: gemma4 text arch (synthetic E2B-mirror fixture: builder spec, prefill + decode vs independent in-test reference — PLE, SWA/full hybrid, shared-KV reuse, proportional rope, V-norm, post-norms, layer_scalar, softcap)
│   │   ├── test_gemma4_smoke.cpp       # Track 3: real-GGUF gemma-4-E2B smoke (35-layer SWA/full split, PLE=256, kv_from_start=15, finite/non-uniform logits, self-captured 16-token greedy prefix, CPU<->Metal parity; skips without model / tight memory)
│   │   ├── test_qwen35.cpp              # Track 3: qwen3_5 text arch (synthetic 2-layer fixture — recurrent gated delta-net + full fused-Q+gate attention, vs independent in-test reference)
│   │   ├── test_qwen35_smoke.cpp        # Track 3: real-GGUF Qwen3.5-4B smoke (24 recurrent/8 full split, MRoPE n_rot=64, ssm shapes, finite/non-uniform logits, self-captured 16-token greedy prefix, CPU<->Metal parity; skips without model / tight memory)
│   │   ├── test_gbnf_grammar.cpp      # GBNF parser/engine + constrained sampling
│   │   ├── test_granite_hybrid_smoke.cpp  # M5: real-GGUF granite-4.0-h-tiny smoke (Mamba2 SSM + GQA + all-MoE; finite/non-uniform logits, pinned 16-token greedy prefix, CPU<->Metal prefill parity; skips without model / tight memory)
│   │   ├── test_inference_e2e.cpp     # end-to-end inference test
│   │   ├── test_lora.cpp              # B5: LoRA adapter folding (linear/emb targets, scale, re-quant) vs hand-computed
│   │   ├── test_mla.cpp               # M6: MLA attention (synthetic 2-head latent attention vs in-test reference: M=1/M>1 to 1e-7, paged-KV decode == prefill bit-identical)
│   │   ├── test_model_metadata.cpp    # model metadata test
│   │   ├── test_moe_ffn.cpp           # M5/M6: MoE FFN (synthetic 4-expert top-2 + shared vs in-test reference: routing/weighted-sum/shared/residual, M=1 and M>1, determinism)
 │   │   ├── test_real_gguf_smoke.cpp   # C1: real-GGUF smoke (finite/non-uniform logits, pinned prefix, CPU<->Metal parity; skips without model)
│   │   ├── test_sampling.cpp          # sampling test
│   │   └── test_ssm.cpp               # M5: Mamba2 SSM block (synthetic vs in-test reference: causal conv + selective-scan recurrence, decode-after-prefill state, determinism, top-k routing)
│   ├── tokenizer/
│   │   ├── test_b4_flags.cpp          # B4: added-token boundary flags (single_word/lstrip/rstrip) vs oracle corpus
│   │   ├── test_b5_fixlen.cpp         # B5: FixedLength (CLM) pre-tokenizer vs oracle fixtures
│   │   ├── test_b6_pair.cpp           # B6: HF post-processor templates (Roberta/Template) vs oracle corpus
│   │   ├── test_b7_merge.cpp          # B7: BPE merge loop (min-heap) vs oracle fixtures
│   │   ├── test_decode_stream.cpp     # item 14: decode_stream begin/append/finish — any chunking = whole decode
│   │   ├── test_decode_whitespace.cpp # item 11: decode whitespace round-trip (whitespace carried in tokens)
│   │   ├── test_encode_cache.cpp      # item 13: LRU encode cache (1024 entries, normalized-text key)
│   │   ├── test_gguf_embedded.cpp     # B11: GGUF-embedded tokenizer (from_gguf, byte-BPE presets, WPM, vocab_only)
│   │   ├── test_hf_corpus.cpp         # HF tokenizer.json cross-validation (real Qwen/Cyber, self-skip)
│   │   ├── test_normalizer_pretokenizer.cpp # normalizer + pretokenizer test
│   │   ├── test_regex_split.cpp       # RegexSplitter oracle fuzz (5896 cases)
│   │   ├── test_spm_bpe.cpp           # B8: SentencePiece BPE .model vs oracle fixtures
│   │   ├── test_tiktoken.cpp          # tiktoken-style BPE (byte_fallback:false) vs oracle fixtures
│   │   ├── test_tokenizer.cpp         # Tokenizer test
│   │   ├── test_tokenizers.cpp        # all tokenizers test
│   │   ├── test_unicode_normalization.cpp # NFC/NFKC normalization vs oracle case file
│   │   ├── test_unigram_viterbi.cpp   # Unigram-Viterbi (HF `type:"Unigram"`) vs oracle fixtures
│   │   ├── test_unigram.cpp           # unigram tokenizer test
│   │   ├── test_wordpiece_json_fixes.cpp # T1.1 UNK code-point advance + T1.2 surrogate pairs
│   │   └── fixtures/                  # 68 files: oracle corpora, synthetic tokenizers, gen_*.py generators
│   │       ├── gen_regex_cases.py     # regex oracle fuzz generator (regex_cases.json)
│   │       ├── gen_hf_corpus.py       # HF corpus generator (tokenizers 0.22.2 oracle)
│   │       ├── regex_cases.json       # 5896 (pattern, input, spans) triples, runtime-parsed
│   │       ├── hf_qwen3.8-27b_corpus.json # 195 encode/decode cases
│   │       └── hf_cyber-tiel_corpus.json  # 195 encode/decode cases
│   ├── runtime/
│   │   ├── golden_data.h              # golden reference values (quant tests)
│   │   ├── test_async_transformer_executor.cpp # async transformer executor test
│   │   ├── test_gemv_routing.cpp      # GEMV routing test
│   │   ├── test_gpu_validation.cpp    # GPU validation test
│   │   ├── test_kvcache.cpp           # paged KV-cache test
│   │   ├── test_lfm2_shortconv.cpp    # LFM2 short-conv test
│   │   ├── test_memory_planner.cpp    # memory planner test
│   │   ├── test_metal_gemm.mm         # Metal GEMM test (ObjC++)
│   │   ├── test_metal_quant_gemv.cpp  # Metal quant GEMV test
│   │   ├── test_metal_transformer.cpp # Metal transformer test
│   │   ├── test_quant_e2e.cpp         # quant end-to-end test
│   │   ├── test_quant_gemv_kernel.cpp # quant GEMV kernel test
│   │   ├── test_quant_gemv_kernel_k.cpp # quant GEMV kernel (K) test
│   │   ├── test_quant_gemv_kernel_q51.cpp # quant GEMV kernel (Q5_1) test
│   │   ├── test_quant_golden.cpp      # quant golden-data test
│   │   ├── test_quantization.cpp      # quantization test
│   │   ├── test_rms_norm_with_weights.cpp # RMSNorm (with weights) test
│   │   ├── test_rope_asan.cpp         # RoPE under ASan
│   │   ├── test_rope_backend.cpp      # backend dispatch_yarn_rope vs reference (CPU bit-exact, Metal ≤1e-4)
│   │   ├── test_transformer_executor.cpp # transformer executor test
│   │   └── test_weight_memory.cpp     # weight memory test
│   ├── server/
│   │   ├── test_concurrency.cpp       # D6-P1: /health <2s while a request is stalled; parallel completions; restart
│   │   └── test_server_tokenizer.cpp  # server tokenizer test
│   ├── integration/
│   │   └── test_real_model.cpp        # real-model test (multi-GB GGUF; not a CTest gate)
│   └── test_data/                     # empty
│
├── benchmarks/
│   ├── bench_gemv.cpp                 # GEMV microbenchmark (-O2; not a CTest gate)
│   ├── core/                          # empty
│   ├── backend/                       # empty
│   ├── runtime/                       # empty
│   ├── tokenizer/
│   │   └── bench_tokenize.cpp         # tokenization wall-time benchmark (standalone; not a CTest gate)
│   ├── model/                         # empty
│   ├── end_to_end/                    # empty
│   └── results/                       # empty
│
├── examples/
│   ├── hello_tensor/
│   │   ├── main.cpp                   # tensor smoke demo
│   │   └── README.md                  # demo walkthrough
│   ├── load_model/
│   │   ├── main.cpp                   # model-load demo (safetensors/gguf)
│   │   └── README.md                  # demo walkthrough
│   ├── tokenize/
│   │   ├── main.cpp                   # tokenize demo
│   │   └── README.md                  # demo walkthrough
│   ├── chat_completion/
│   │   ├── main.cpp                   # chat-completion demo
│   │   └── README.md                  # demo walkthrough
│   ├── streaming/
│   │   ├── main.cpp                   # streaming demo
│   │   └── README.md                  # demo walkthrough
│   └── custom_backend/
│       └── main.cpp                   # custom-backend demo
│
├── scripts/
│   ├── build.sh
│   ├── configure.sh
│   ├── clean.sh
│   ├── format.sh
│   ├── lint.sh
│   ├── run_tests.sh
│   ├── run_benchmarks.sh
│   ├── profile_cpu.sh
│   ├── profile_cuda.sh
│   ├── generate_docs.py
│   ├── download_models.py
│   ├── download_test_data.py
│   ├── package_release.py
│   └── memory_watcher.sh              # kills model run if free RAM <10% or swap grows >3GiB
│
├── standards/
│   ├── audit_format.md                # audit report format
│   ├── benchmark_format.md            # benchmark report format
│   ├── plan_format.md                 # plan (.plan.md) format
│   ├── report_format.md               # report format
│   ├── review_format.md               # review format
│   └── test_format.md                 # test report format
│
├── specs/
│   ├── state.yaml                     # current project state
│   ├── some docs.md                   # Phase 9 spec (OpenAI/Anthropic-compatible serving)
│   ├── test.md                        # scratch notes
│   ├── diagnostic/
│   │   ├── kv_cache_diagnostic_report.md # diagnostic report
│   │   ├── phase_6.11.6_diagnostic_report.md # diagnostic report
│   │   ├── phase_6.11.8_diagnostic_report.md # diagnostic report
│   │   └── src_vs_include_tekom_analysis.md # src-vs-include analysis
│   ├── final/
│   │   ├── phase_6.11.5_final_report.md # final report
│   │   ├── phase_6.11.7_final_report.md # final report
│   │   └── phase_6.11.9_final_report.md # final report
│   ├── plans/
│   │   ├── GGUF_PARSER_FIX_PLAN.md    # implementation plan
│   │   ├── HF_MODEL_LOADING_PLAN.md   # implementation plan
│   │   ├── LLAMA_CPP_FLAGS_PLAN.md    # implementation plan
│   │   ├── SECURITY_OOM_REMEDIATION_PLAN.md # implementation plan
│   │   ├── TEST_FRAMEWORK_PLAN.md     # implementation plan
│   │   ├── TOKENIZER_IMPLEMENTATION_PLAN.md # implementation plan
│   │   └── WEB_UI_PLAN.md             # implementation plan
│   └── tech-architecture/
│       ├── conv.txt                   # conversation transcript
│       └── tech-stack.md              # tech-stack overview
│
├── Improvement suggestions/
│   ├── decode improvements.md         # decode-path improvement ideas
│   └── prefill improvements.md        # prefill-path improvement ideas
│
└── templates/
    ├── audit_template.md              # audit report template
    ├── benchmark_template.md          # benchmark report template
    ├── plan_template.md               # plan template
    ├── report_template.md             # report template
    ├── review_template.md             # review template
    └── test_template.cpp
```

---

# Directory Responsibilities

## docs/

**Purpose**

Explains **why** the engine is designed the way it is.

**Contains**

* Subsystem READMEs (why + known gaps)
* Architecture
* Design decisions
* Diagnostics
* Reports
* Contracts
* API documentation
* Development guides

**Does NOT contain**

* Source code
* Tests
* Benchmarks

**Related**

```
include/
src/
standards/
```

---

## include/

**Purpose**

Defines the engine's public interfaces.

**Contains**

* Public headers
* Abstract interfaces
* Public data structures

**Does NOT contain**

* Implementations
* Private helpers
* Build logic

**Mirrors**

```
src/
```

---

## src/

**Purpose**

Implements the engine.

**Contains**

* Production source code only

**Does NOT contain**

* Documentation
* Tests
* Benchmarks
* Scripts

Each subsystem should build as its own library.

Example:

```
tekom_core
tekom_backend
tekom_ir
tekom_runtime
tekom_model
tekom_tokenizer
tekom_server
tekom_util
tekom  (unified: compiles all of the above)
```

---

## tests/

**Purpose**

Verify correctness.

Every subsystem should have matching tests.

```
src/runtime/
↓

tests/runtime/
```

Tests answer:

> Is it correct?

They should never measure performance.

---

## benchmarks/

**Purpose**

Measure performance.

Benchmarks answer:

> Is it fast?

Benchmarks are **not** tests.

A benchmark should measure things such as:

* tensor operations
* scheduler throughput
* tokenizer speed
* model loading
* inference latency
* tokens/sec
* GPU utilization

Every performance-critical subsystem should have a benchmark.

---

## examples/

**Purpose**

Executable documentation.

Each example should demonstrate exactly one concept.

Examples should be simple enough to copy into another project.

Examples are written for users, not engine developers.

---

## scripts/

**Purpose**

Repository automation.

Contains:

* build scripts
* formatting
* linting
* profiling
* memory monitoring
* release packaging
* documentation generation

Should never contain production engine code.

---

## standards/

**Purpose**

Defines repository-wide conventions.

These are project rules, not suggestions.

Examples:

* plan format
* test format
* review format
* audit format
* benchmark format
* report format

---

## specs/

**Purpose**

Working documents: plans, diagnostics, final reports, and tech-architecture notes.

Unlike `docs/`, specs are process artifacts, not canonical documentation.

---

## templates/

**Purpose**

Reusable starting points.

Examples:

* plans
* tests
* reviews
* audits
* benchmarks
* reports

This keeps every new addition consistent.

---


# Repository Relationships

Every major subsystem should exist across the repository like this:

```
Model

docs/subsystems/model/README.md
        ↓
include/tekom/model/llama_model.h
        ↓
src/model/llama_model.cpp
        ↓
tests/model/test_model_metadata.cpp
        ↓
benchmarks/model/
        ↓
examples/load_model/
```

The same pattern applies to every subsystem.

---

# Development Workflow

Every feature should follow the same path:

```
Task
    ↓
Architecture
    ↓
Public API
    ↓
Implementation
    ↓
Tests
    ↓
Benchmarks
    ↓
Examples
    ↓
Documentation
    ↓
Complete
```

No feature is considered complete until all relevant stages are complete.

---

# Reading Order

New contributors (human or AI) should read the repository in this order:

1. README.md
2. AGENTS.md
3. repo_map.md
4. PRD.md
5. standards/
6. docs/architecture/
7. docs/subsystems/

Only then should implementation begin.

---

# Golden Rules

* Every directory has one responsibility.
* Every subsystem has a matching implementation, interface, documentation, and tests.
* Benchmarks measure performance, never correctness.
* Examples teach users, not developers.
* Documentation explains *why*.
* Source code implements *how*.
* Standards define the rules.
* Plans (.plan.md) define the work.
* AGENTS.md defines how contributors and AI agents collaborate.

---

# Repository Dependency Graph

The repository is layered. Directories may only depend on layers below them unless explicitly stated.

```text
                         ┌────────────────────┐
                         │      README        │
                         └─────────┬──────────┘
                                   │
                                   ▼
                         ┌────────────────────┐
                         │     repo_map.md    │
                         └─────────┬──────────┘
                                   │
                                   ▼
                         ┌────────────────────┐
                         │     AGENTS.md      │
                         └─────────┬──────────┘
                                   │
                                   ▼
                         ┌────────────────────┐
                         │    standards/      │
                         └─────────┬──────────┘
                                   │
                                   ▼
                         ┌────────────────────┐
                         │       docs/        │
                         └─────────┬──────────┘
                                   │
                         defines architecture
                                   │
                                   ▼
                         ┌────────────────────┐
                         │     include/       │
                         └─────────┬──────────┘
                                   │
                          public interfaces
                                   │
                                   ▼
                         ┌────────────────────┐
                         │       src/         │
                         └─────────┬──────────┘
                                   │
            ┌──────────────┬───────┼───────────────┐
            ▼              ▼       ▼               ▼
      tests/        benchmarks/  examples/     scripts/
```

---

# Allowed Dependencies

## Documentation Layer

```text
README
    ↓
repo_map
    ↓
AGENTS
    ↓
standards
    ↓
docs
```

These define the project.

Nothing below them should modify them automatically.

---

## Public API Layer

```text
include/
```

May depend on:

* C++ Standard Library
* External public libraries

Must NOT depend on:

* src/
* tests/
* benchmarks/
* examples/

---

## Implementation Layer

```text
src/
```

May depend on:

```text
include/
```

Must NOT depend on:

```text
tests/
benchmarks/
examples/
docs/
```

---

## Validation Layer

```text
tests/
```

May depend on:

```text
include/
src/
test_data/
```

Must NOT be used by production code.

---

## Performance Layer

```text
benchmarks/
```

May depend on:

```text
include/
src/
```

Benchmarks should never verify correctness.

Their only responsibility is performance measurement.

---

## User Layer

```text
examples/
```

May depend on:

```text
include/
```

Should avoid internal headers whenever possible.

Examples demonstrate the public API.

---

## Automation Layer

```text
scripts/
```

May invoke:

```text
cmake
tests
benchmarks
documentation generators
packaging
```

Should never contain engine logic.

---

# Subsystem Mapping

Every subsystem should follow the same structure.

```text
Subsystem
│
├── docs/
│   └── subsystems/<subsystem>/README.md
│
├── include/
│   └── tekom/<subsystem>/
│
├── src/
│   └── <subsystem>/
│
├── tests/
│   └── <subsystem>/
│
├── benchmarks/
│   └── <subsystem>/
│
└── examples/
    └── <subsystem>/
```

Example:

```text
Tokenizer
│
├── docs/subsystems/tokeniser/README.md
├── include/tekom/tokenizer/
├── src/tokenizer/
├── tests/tokenizer/
├── benchmarks/tokenizer/
└── examples/tokenize/
```

Every major subsystem should mirror this structure.

---

# Development Checklist

Every feature should complete the following checklist before it is considered finished.

```text
Planning
────────
☐ Task created
☐ Architecture documented
☐ Design reviewed

Implementation
──────────────
☐ Public interface added
☐ Source implementation completed
☐ CMake updated

Verification
────────────
☐ Unit tests written
☐ Integration tests added
☐ Performance benchmark added

Documentation
─────────────
☐ Subsystem documentation updated
☐ API documentation updated
☐ Example added
☐ ADR added (if architecture changed)

Completion
──────────
☐ Task moved to completed
☐ Progress log updated
☐ CHANGELOG updated (if applicable)
```

---

# Repository Rules

## One Responsibility

Every directory exists for exactly one reason.

If a file fits multiple directories, it is probably in the wrong place.

---

## Public Before Private

Every new public feature begins in:

```text
include/
```

before implementation begins.

---

## Documentation First

Architecture should be documented before large implementation work starts.

Implementation should never become the documentation.

---

## Test Everything

Every production subsystem should have:

```text
src/<subsystem>/

↓

tests/<subsystem>/
```

---

## Benchmark Performance-Critical Code

Whenever performance matters, add:

```text
benchmarks/<subsystem>/
```

Performance regressions should be detectable.

---

## Examples Are Documentation

Examples should:

* compile
* stay minimal
* demonstrate one concept
* avoid internal APIs

---

## Standards Are Law

Anything placed in:

```text
standards/
```

is considered a repository-wide convention.

If a rule changes, update the standard—not just the implementation.

---

## Plans Drive Development

Large work should never begin without:

```text
.plan.md
```

The plan becomes the source of truth for implementation.

---

## AI Workflow

Every AI agent should follow this order:

```text
README
    ↓
repo_map
    ↓
AGENTS
    ↓
standards
    ↓
docs/architecture
    ↓
docs/subsystems
    ↓
PRD
    ↓
include
    ↓
src
    ↓
tests
    ↓
benchmarks
    ↓
examples
```

No implementation should begin before understanding the repository structure and architectural rules.

---

# Philosophy

The repository is intentionally symmetrical.

Every subsystem grows through the same lifecycle:

```text
Idea
    ↓
Task
    ↓
Architecture
    ↓
Public Interface
    ↓
Implementation
    ↓
Tests
    ↓
Benchmarks
    ↓
Examples
    ↓
Documentation
    ↓
Release
```

Following this structure keeps tekom scalable, discoverable, and consistent for both human contributors and AI-assisted development.

# Ownership Matrix

| Directory | Primary Owner | Responsibility |
|---|---|---|
| docs/ | Architecture | Design and architecture |
| include/ | API | Public interfaces |
| src/ | Engine | Production implementation |
| tests/ | Quality | Correctness verification |
| benchmarks/ | Performance | Performance validation |
| examples/ | Developer Experience | Usage demonstrations |
| scripts/ | DevOps | Automation |
| cmake/ | Build | Build system |
| standards/ | Architecture | Conventions |
| templates/ | Repository | Reusable templates |
| specs/ | Planning | Working specs, plans, reports |

# Engine Module Dependency Graph

```text
Applications
    ↓
Server
    ↓
Runtime
 ┌──┴──────┐
Tokenizer Model
      ↓
      IR
      ↓
   Backend
  CPU CUDA Metal
      ↓
     Core
```

Higher layers may depend on lower layers. Lower layers must never depend on higher layers.

# Library Boundaries

- tekom_core → no internal deps.
- tekom_backend → core
- tekom_ir → core, backend
- tekom_model → ir, backend, core
- tekom_tokenizer → core
- tekom_runtime → core, backend, model, tokenizer
- tekom_server → runtime
- tekom_util → no internal deps.
- tekom → all of the above (unified build)

Every library builds independently. Circular dependencies are prohibited.

# Adding a New Subsystem

1. Create task
2. Add subsystem documentation
3. Add public interface
4. Add implementation
5. Register CMake target
6. Add tests
7. Add benchmarks
8. Add examples
9. Update documentation
10. Complete task

# Repository Invariants

1. Every public header has exactly one implementation.
2. Every subsystem has documentation.
3. Every subsystem has tests.
4. Performance-critical code has benchmarks.
5. Every library builds independently.
6. Production code never depends on tests.
7. Examples only use public APIs.
8. Benchmarks never verify correctness.
9. Architecture changes require an ADR.
10. Public API changes require documentation updates.
11. Repository structure remains symmetrical.
12. No subsystem bypasses public interfaces.

# Repository Growth Policy

Create a new top-level directory only if it has a unique responsibility, cannot fit an existing directory, will contain multiple related files, and is expected to exist for the lifetime of the project.

# What Not To Do

- Never include src/ directly.
- Never expose private headers.
- Never include tests in production.
- Never benchmark Debug builds.
- Never modify third_party directly.
- Never introduce circular dependencies.
- Never bypass public interfaces.

# Release Workflow

Task → Implementation → Tests → Benchmarks → Documentation → Examples → Version → CHANGELOG → Tag → Release
