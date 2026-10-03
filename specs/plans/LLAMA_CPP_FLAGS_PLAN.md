# Reference-implementation CLI Flags Implementation Plan

This document provides a comprehensive plan to align `mlx_engine`'s server and model configuration with standard reference-implementation (`llama-server`) command-line arguments and flags.

---

## 1. Flag Taxonomy & Mapping

### A. Model & Path Flags
| Reference Flag | Engine Config Property | Description |
|----------------|------------------------|-------------|
| `-m`, `--model <path>` | `model_path` | Path to GGUF/Safetensors model file |
| `--model-alias <name>` | `model_alias` | Display name for the model in API responses |
| `--lora <path>` | `lora_path` | Apply LoRA adapter(s) to the model |
| `--lora-scaled <path,scale>` | `lora_scales` | Apply scaled LoRA adapters |

### B. Hardware, Context & Memory Flags
| Reference Flag | Engine Config Property | Description |
|----------------|------------------------|-------------|
| `-c`, `--ctx-size <n>` | `ctx_size` | Text context size (tokens, default: 4096) |
| `-ngl`, `--n-gpu-layers <n>` | `n_gpu_layers` | Number of layers to offload to GPU (CUDA/Metal) |
| `-b`, `--batch-size <n>` | `batch_size` | Logical batch size for prompt processing (default: 512) |
| `-ub`, `--ubatch-size <n>` | `ubatch_size` | Physical micro-batch size for evaluation |
| `-t`, `--threads <n>` | `n_threads` | Number of CPU threads to use during generation |
| `-tb`, `--threads-batch <n>` | `n_threads_batch` | Number of CPU threads to use during batch processing |
| `-fa`, `--flash-attn` | `flash_attn` | Enable FlashAttention optimization (`true`/`false`) |
| `--kv-cache-type <t>` | `kv_cache_type` | KV cache data type (`f16`, `q8_0`, `q4_0`, `fp8_e5m2`) |
| `--no-mmap` | `no_mmap` | Do not memory-map model file (load entirely into RAM) |
| `--mlock` | `mlock` | Lock model in RAM, preventing OS swapping |

### C. Server Network & Security Flags
| Reference Flag | Engine Config Property | Description |
|----------------|------------------------|-------------|
| `--host <ip>` | `host` | IP address to listen on (default: `127.0.0.1`) |
| `--port <port>` | `port` | Port number to listen on (default: `8080`) |
| `--api-key <key>` | `api_key` | Require Authorization Bearer token key |
| `--path <dir>` | `web_root` | Serve static web files from custom directory |
| `--timeout <s>` | `timeout_seconds` | Request timeout in seconds |
| `--threads-http <n>` | `n_http_threads` | Number of background worker threads for HTTP handling |

### D. Sampling & Generation Default Flags
| Reference Flag | Engine Config Property | Description |
|----------------|------------------------|-------------|
| `--temp <f>` | `temperature` | Default sampling temperature (default: 0.8) |
| `--top-k <n>` | `top_k` | Default top-k sampling (default: 40) |
| `--top-p <f>` | `top_p` | Default top-p sampling (default: 0.95) |
| `--min-p <f>` | `min_p` | Default min-p sampling (default: 0.05) |
| `--repeat-penalty <f>` | `repeat_penalty` | Default repetition penalty (default: 1.1) |

---

## 2. Implementation Architecture

### 2.1 Config Struct Expansion (`server_config` & `llama_model_config`)
* **Target Files:** 
  - `include/mlx_engine/server/server.h`
  - `include/mlx_engine/llama/llama_model.h`
* **Changes:** Add all missing fields listed in the tables above to `server_config` and `llama_model_config`.

### 2.2 CLI Argument Parser (`main.cpp` / Server Entrypoint)
* **Target Files:** 
  - `src/server/main_server.cpp` (or `main.cpp`)
* **Implementation:**
  - Parse `argc`/`argv` robustly supporting both short (`-m`, `-c`, `-t`) and long (`--model`, `--ctx-size`, `--n-gpu-layers`, `--flash-attn`, etc.) flags.
  - Print a comprehensive help usage summary when `--help` or `-h` is passed.

---

## 3. Verification Strategy

1. **Dry Run Flag Parsing Test:**
   - Execute the server binary with various flag combinations:
     ```bash
     ./build/mlx_demo --server --port 9090 --ctx-size 8192 --n-gpu-layers 33 --flash-attn --kv-cache-type q4_0 --api-key secret123
     ```
2. **Endpoint Validation:**
   - Verify that `/v1/models` reflects the custom model alias and parameters.
   - Verify authentication correctly blocks requests missing the API key when `--api-key` is set.
