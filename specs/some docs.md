# Phase 9: LLM-Specific Features & Private OpenAI/Anthropic Compatible Serving Engine (`mlx_engine`)

This comprehensive, production-grade specification and step-by-step implementation plan outlines Phase 9 for `mlx_engine`. It bridges high-performance CUDA and Apple Silicon (MLX/Metal) backends, adopts the reference implementation's naming conventions for maximal API adoptability, incorporates best-in-class innovations from `vllm`, `sglang`, `mlx-lm`, and the reference implementation, and specifies a private OpenAI & Anthropic compatible HTTP server with one-line launchers for local applications (`opencode`, `pi`, `claude code`, `hermes`, `open claw`, etc.).

---

## Executive Summary & Architectural Decisions

### 1. Selected Optimal Prefill Strategy for CUDA & MLX
To eliminate the quadratic attention bottleneck ($O(N^2)$) and VRAM memory bandwidth throttling across both NVIDIA Dedicated GPUs and Apple Unified Memory architectures, Phase 9 standardizes on:
- **Chunked Prefill with Dual-Batch Interleaving**: Slices incoming long prompts into manageable 512–2048 token chunks, interleaving prefill computation with ongoing decode steps to maintain low Time-to-First-Token (TTFT) and flat Inter-Token Latency (ITL).
- **Split-K Attention & FlashAttention Kernel Fusion**: Parallelizes long-context attention reduction across hardware thread blocks (CUDA warps / Metal SIMDgroups) without materializing the giant $[N, N]$ attention matrix.
- **Online FP8 (E5M2) KV Cache Quantization with Block-Wise Dynamic Scaling**: Dynamically downcasts Key and Value caches to packed FP8 (E5M2 format for long-context dynamic range preservation) with block-wise RMS scaling, saving 50–75% VRAM bandwidth and avoiding underflow across 100k+ context windows.
- **Asynchronous CPU-GPU Pipeline Double-Buffering**: Decouples CPU tokenization and chunk queueing from GPU tensor execution.

### 2. Naming Conventions (Reference-implementation Compatibility)
To ensure seamless integration and intuitive adoptability, all core public C++ classes and structs follow the reference implementation's naming scheme:
- `llama_model`: Holds model weights, quantization metadata, and layer configurations.
- `llama_context`: Manages KV cache state, active prompt sessions, and PagedAttention memory tables.
- `llama_batch`: Batch container for token arrays, sequence IDs, and logits request flags.
- `llama_sampler`: Temperature, top-p, top-k, min-p, and GBNF grammar samplers.
- `llama_decode()` / `llama_encode()`: Execution functions for generation and chunked prefill.

---

## Part 1: Core Memory Architecture & KV Cache Management

### 1. PagedAttention (`llama_context` memory allocator)
- **Mathematical Foundation**: Virtualizes KV cache into physical blocks of size $B$ (e.g., 16 tokens). Maps logical token indices to physical block tables via page table redirection: $\text{Physical\_Addr} = \text{BlockTable}[\lfloor i/B \rfloor] \times B + (i \pmod B)$.
- **Implementation (CUDA & Metal)**:
  - `llama_kv_cache_view`: Manages free block lists, reference counting for shared prefixes, and zero-fragmentation pool allocation.
  - PagedAttention decoding kernel fetches non-contiguous KV pages directly into SRAM/registers during attention dot products.

### 2. Automatic Prefix Caching (APC) / RadixAttention
- **Foundations**: Maintains a trie of cached token sequences in the KV cache. When a new prompt arrives, the engine traverses the Radix tree to match existing system prompts or document prefixes, instantly attaching pre-computed KV cache block references with $0\text{ms}$ prefill latency.

### 3. FP8 (E5M2) KV Cache Quantization
- **Foundations**: E5M2 is selected over E4M3 for long contexts ($>16\text{k}$ tokens) because its 5-bit exponent preserves the wide dynamic range needed for tail attention scores without underflowing to zero.
- **Metal MSL Unpacking & CUDA Tensor Core Integration**:
  - Packed `uchar` bytes in VRAM are unpacked on-the-fly to `half` (FP16) inside Metal SIMDgroups or processed natively on NVIDIA Hopper/Blackwell Tensor Cores.

---

## Part 2: Attention & Token Generation Pipeline

### 1. Chunked Prefill & In-Flight Batching
- Slices prompt tokens into 512-token chunks. The scheduler interleaves 1 chunk of prefill with 1 step of token generation across active concurrent requests, flattening TTFT spikes.

### 2. Speculative Decoding
- Integrates a lightweight Draft Model (e.g., 1B parameter model) to speculatively generate $K$ candidate tokens, verified in a single parallel forward pass by the Target Model (e.g., 70B model).

### 3. Grammar-Based Constrained Decoding (GBNF)
- `llama_sampler` applies state-machine validation to output logits, masking out non-compliant token indices before sampling (enforcing valid JSON, Markdown, or schema outputs).

### 4. Rotary Position Embedding (RoPE) YaRN / Linear Scaling
- Extends context length dynamically by scaling base frequencies: $\theta'_i = \theta_i s^{-2/(d-2)}$ where $s$ is the scale factor, supporting 128k+ contexts natively.

---

## Part 3: OpenAI & Anthropic Compatible HTTP Server

Following the reference implementation's server architecture (`llama-server`), `mlx_engine` embeds a high-performance C++ HTTP server supporting:
- **OpenAI Endpoints**:
  - `POST /v1/chat/completions` (Streaming via Server-Sent Events [SSE], JSON body with `model`, `messages`, `temperature`, `max_tokens`, `stream`).
  - `POST /v1/completions`
  - `GET /v1/models`
- **Anthropic Endpoints**:
  - `POST /v1/messages` (Compatible with Claude Code and native Anthropic SDK clients, converting message arrays to model-specific prompt templates).
- **Server CLI Flags (reference-implementation naming scheme)**:
  - `--host <ip>` (default: `127.0.0.1`)
  - `--port <port>` (default: `8080`)
  - `-m, --model <path>` (Path to GGUF/Safetensors model)
  - `--ctx-size <n>` (Context size, default: 4096)
  - `--n-gpu-layers <n>` (Number of layers to offload to GPU/Metal)
  - `--flash-attn` (Enable FlashAttention v2/v3 kernels)
  - `--kv-cache-type <type>` (f16, q8_0, q4_0, fp8_e5m2)
  - `--parallel <n>` (Concurrent request slots for continuous batching)

---

## Part 4: One-Line Launch Commands for Local Apps

```bash
# 1. Launch mlx_engine server (CUDA or Apple Metal auto-detected)
mlx-server -m models/llama-3-8b-instruct.gguf --ctx-size 16384 --flash-attn --kv-cache-type fp8_e5m2 --port 8080 &

# 2. OpenCode Launcher
alias opencode="OPENAI_API_BASE=http://localhost:8080/v1 OPENAI_API_KEY=not-needed opencode"

# 3. Pi Assistant Launcher
alias pi="PI_API_BASE=http://localhost:8080/v1 pi --model local-model"

# 4. Claude Code Launcher (using Anthropic compatible /v1/messages endpoint)
alias claude-code="ANTHROPIC_BASE_URL=http://localhost:8080 ANTHROPIC_API_KEY=not-needed claude-code"

# 5. Hermes Agent Launcher
alias hermes="HERMES_ENDPOINT=http://localhost:8080/v1 hermes-cli"

# 6. Open Claw Launcher
alias openclaw="OPENCLAW_API_BASE=http://localhost:8080/v1 openclaw"
```

---

## Part 5: Step-by-Step Implementation Roadmap

### Phase 9.1: Core reference-implementation API Struct & Memory Foundations
- Implement `llama_model`, `llama_context`, `llama_batch`, and `llama_sampler` headers and structs in `include/mlx_engine/core/`.
- Implement PagedAttention virtual memory manager (`llama_kv_cache_view`) supporting block allocation and zero-copy slicing.

### Phase 9.2: Dual-Backend Attention & Prefill Kernels (CUDA & Metal)
- **CUDA**: Implement Split-K attention and FlashAttention-2/3 kernels with FP8 E5M2 KV cache support.
- **Metal (MLX)**: Implement MSL SIMDgroup attention kernels with bitwise FP8 unpacking and unified memory zero-copy buffers.
- Implement Chunked Prefill scheduler with asynchronous CPU-GPU queueing and OS `SIGINT` VRAM emergency purge protection.

### Phase 9.3: Advanced Quantization & Samplers
- Integrate GGUF block dequantization routines (`Q4_0`, `Q4_K_M`, `Q5_K_M`, `Q8_0`, `IQ4_NL`).
- Implement GBNF grammar state-machine constraint validation inside `llama_sampler`.
- Implement Rotary Position Embedding YaRN dynamic scaling.

### Phase 9.4: HTTP Server & Client Compatibility Layer
- Build lightweight embedded HTTP server implementing OpenAI (`/v1/chat/completions`) and Anthropic (`/v1/messages`) APIs with SSE streaming.
- Wire server flags matching the reference implementation's CLI conventions.

### Phase 9.5: Verification & End-to-End Testing
- Rebuild engine, execute integration demos, verify OpenAI/Anthropic endpoint compliance with `curl`, and test local app launchers.
