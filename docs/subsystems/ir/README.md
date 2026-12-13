# IR Subsystem

The IR (intermediate representation) subsystem decouples *model format* from
*execution*. Parsers convert on-disk model files (GGUF, ONNX, Safetensors) into a
single in-memory computational graph (`IRGraph`); an executor lowers that graph to
engine `Program`s and runs them on whichever backend is available (GPU first, CPU
fallback). Because every format collapses to the same `IRGraph`, the rest of the
engine never cares which format it was given.

## Where the code lives

| File | Role |
| --- | --- |
| `include/tekom/ir/ir.h` | `IRLayer` / `IRGraph` — the internal graph representation. |
| `src/ir/gguf_parser.cpp` | GGUF parser (mmap + header parse + dequantize). |
| `src/ir/onnx_parser.cpp` | ONNX parser (raw protobuf wire format, no protobuf dep). |
| `src/ir/safetensors_parser.cpp` | Safetensors parser (JSON header + raw tensor bytes). |
| `src/ir/hf_cache_resolver.cpp` | Hugging-Face cache discovery and path resolution. |
| `src/ir/model_loader.cpp` | Unified loader: format detection + dispatch. |
| `src/ir/ir_executor.cpp` | `IRExecutor` (graph → Program) and `GraphOptimizer` (fusion). |
| `include/tekom/ir/*.h` | Public declarations. |

## Build

The IR subsystem is its own `tekom_ir` static library (also compiled into the
unified `tekom` library) and is always compiled. It
depends on `tekom/core` (`Tensor`, `Buffer`, `Shape`, `DType`, `IMemoryAllocator`,
`Program`) and on the backend interface (`IBackend`, `CpuBackend`). No external
format libraries are linked — GGUF/ONNX/Safetensors are parsed by hand.

## Architecture

The subsystem is a pipeline in two stages: **load** (parsers + loader) then
**execute** (optimizer + executor).

### 1. The IR itself (`ir.h`)

`IRGraph` is a flat list of `IRLayer`s plus input/output tensor names and a
`shape_bindings` map. Each `IRLayer` records an `OpType`, its input/output tensor
names, free-form attributes, and optional symbolic shape hints:

- `WEIGHT` — a pre-computed weight tensor loaded from the model file.
- Basic ops — `ADD`, `MUL`, `MATMUL`, `RELU`, `LINEAR`, `CONV2D`, `RESHAPE`,
  `TRANSPOSE`, `CONCAT`, `IDENTITY`.
- Phase-2 ops — `RMS_NORM`, `SWIGLU`, `ROPE`, `PAGED_ATTENTION`.
- Fused ops — `FUSED_RMSNORM_GEMV`, `FUSED_SWIGLU` (produced by the optimizer).

Dynamic shapes are expressed as symbolic names (e.g. `"batch"`, `"hidden"`) and
resolved to concrete values at runtime.

### 2. Parsers → `IRGraph`

Each parser reads a specific format and emits the same `IRGraph`:

- **GGUF** (`gguf_parser.cpp`) — memory-maps the file and walks a small binary
  parser (magic `0x46554747`, version, tensor/metadata counts). All metadata KVs
  are stored as strings: scalars (u8/i8/u16/i16/u32/i32/f32/bool/u64/i64/f64) are
  formatted with `to_string` / `%.9g` / `%.17g`, strings verbatim, arrays as
  JSON-like lists (`[1,2,3]`). Per the GGUF spec each tensor's table `offset` is
  **relative to the tensor-data section** (the end of the header + tensor-info
  table, padded up to `general.alignment`, default 32) — **not** to the file
  start. `parse_header` records that boundary as `ParsedGguf::tensor_data_start`
  and `parse` reads tensor bytes at `file_bytes + tensor_data_start + offset`.
  Each tensor becomes a `WEIGHT` layer: float types
  (F32/F16/BF16) are dequantized to FP32 eagerly; quantized types keep their raw
  bytes only (no per-tensor FP32 copy — the 4×-memory fix; the
  `WeightDispatcher` dequantizes on demand). Tensor bytes ride through the graph as
  `RawBytes` (`ir/raw_bytes.h`): the default eager path owns them in a vector
  (byte-identical to the pre-zero-copy representation); the opt-in zero-copy path
  (`--zero-copy` / `TEKOM_ZERO_COPY_WEIGHTS=1`, ADR 0007) borrows them straight
  from the live mmap — no parse-time copy, the mapping kept alive by an owner
  handle. Dequant is a single uniform block loop
  over the shared `core/quant_block` module (`quant_layout` for byte geometry +
  `dequant_element` for the per-element decode; byte-exact vs the reference).
  Decodable: F32, F16, BF16, I8, I16, I32, I64, F64, Q8_0,
  Q4_0, Q4_1, Q5_0, Q5_1, Q8_1, Q1_0_LEGACY, Q2_0_LEGACY, Q2_0, Q2_1, Q3_0, Q3_1, Q6_0, Q2_K,
Q3_K, Q4_K,
  Q5_K, Q6_K, Q8_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL,
  IQ4_XS, IQ8_S, FP8_E4M3, FP8_E5M2 (scalar E5M2 decode), MXFP4, NVFP4, TQ1_0, TQ2_0,
   Q1_0. Output is set to
   the last
  tensor (logits).
  **Split files:** a model larger than one file ships as sibling shards
  `<prefix>-<NNNNN>-of-<NNNNN>.gguf`; shard 1 carries the metadata (often
  metadata-only, 0 tensors) and each later shard lists only its own tensors —
  every shard parses standalone. `GgufParser::resolve_shards(path)` resolves a
  shard (or a single file — returned as-is) to the full set in index order and
  fails loudly when a sibling is missing; `GgufParser::parse_shards(path)`
  merges the set into one graph (tensors concatenated in shard order, first
  shard wins on metadata keys, duplicate tensor names throw). `llama_model::load`
  and `ModelLoader::load` both go through it, so any shard of the set is a valid
  entry point; the embedded-tokenizer fallback reads shard 1. Pinned by
  `tests/parser/test_gguf_shards.cpp`.
  **Enum values are aligned to the reference implementation** (real types carry the GGUF tensor-type codes;
  tekom-proprietary Q1_0_LEGACY/Q2_0_LEGACY/Q2_1/Q3_0/Q3_1/Q6_0 and IQ8_S/FP8_E4M3/FP8_E5M2 sit at
  100+ to avoid colliding with the reference implementation's legacy/float slots).
- **ONNX** (`onnx_parser.cpp`) — parses the protobuf wire format directly (hand-rolled
  field decoding, no protobuf dependency) for the common ops listed above.
- **Safetensors** (`safetensors_parser.cpp`) — reads a JSON header (parsed with a
  file-local minimal `JsonParser`) describing each tensor's dtype/shape, then maps the
  following raw bytes into weight layers.

### 3. Model discovery

- **`HfCacheResolver`** resolves Hugging-Face repo IDs (and the
  `org/repo:file` form) to a local cache path, handling the `models--org--repo`
  directory layout, `snapshot/` → `blob/` symlinks, and best-GGUF auto-selection.
  Cache location honors `HF_HOME` / `HUGGINGFACE_HUB_CACHE` / `~/.cache/huggingface/hub`.
- **`ModelLoader`** is the unified entry point. `resolve_path()` strips an `hf://`
  scheme, tries the HF cache, then falls back to a direct file path. `detect_format()`
  uses the file extension (`.onnx`/`.gguf`/`.safetensors`/`.pt`) and falls back to
  magic-byte detection. `load()` then dispatches to the right parser.
  `find_tokenizer_file()` locates `tokenizer.json` / `vocab.json` / `tokenizer.model`
  next to the model.

### 4. Execution (`ir_executor.cpp`)

`IRExecutor::compile(graph)` produces a `Program`:

1. **Optimize** — `fuse_irgraph_layers()` scans for two fusion patterns and rewrites
   them in place:
   - `RMS_NORM` → `MATMUL` becomes `FUSED_RMSNORM_GEMV`.
   - `ADD` → `SWIGLU` becomes `FUSED_SWIGLU` (a bias, if present, is carried as a
     third input).
2. **Bind shapes** — merge the graph's `shape_bindings` and resolve symbolic hints
   (`resolve_shape`) to concrete `Shape`s.
3. **Lower each layer** — basic ops call the `tekom/core/ops.h` helpers
   (`add`/`mul`/`matmul`/`relu`/`transpose`); `LINEAR` lowers to `matmul`+`add` and
   `RESHAPE`/`CONCAT`/`IDENTITY` are direct copies; `WEIGHT` materializes a float32
   `Buffer` (it throws for quantized tensors, which keep raw bytes only — the IR
   path has no dequant step yet); `CONV2D` has no lowering case (it hits the silent
   `default: break`); and `RMS_NORM` / `SWIGLU` / `ROPE` / `PAGED_ATTENTION` / the
   two `FUSED_*` ops dispatch straight through the active backend (`IBackend`),
   which is the GPU set via `set_backend()` or the built-in `CpuBackend`.

`GraphOptimizer::fuse_ops(Program&)` is a thin marker no-op kept for API
compatibility; the actual pattern matching lives in the executor.

## How a computation flows

```
model file (.gguf / .onnx / .safetensors)
      │  ModelLoader::load(spec)
      ▼
detect_format → <parser>::parse  →  IRGraph   (WEIGHT + op layers, symbolic shapes)
      │  IRExecutor::compile(graph)
      ▼
fuse_irgraph_layers        # RMS_NORM+MATMUL → FUSED_RMSNORM_GEMV, ADD+SWIGLU → FUSED_SWIGLU
      │  resolve_shape / bind_shape
      ▼
Program                    # lowered: ops.h helpers + backend dispatch
      │  IRExecutor::set_input / get_output
      ▼
IBackend::dispatch_*       # GPU (CUDA/Metal) or CpuBackend fallback
```

## Gaps / caveats

- **RoPE** runs only on a GPU backend, and with hardcoded defaults (`base=10000`,
  `scale=1.0`, fixed low/high-freq factors) and a dummy positions array; the CPU
  fallback just logs "not implemented".
- **PagedAttention** uses placeholder `block_tables`/`context_lens` and assumes
  multi-head attention (`n_kv_heads == n_heads`); CPU fallback is unimplemented.
- The **ONNX** parser is a simplified hand-rolled decoder for common ops, not a full
  ONNX-runtime implementation.
- GGUF metadata is stored as strings (scalars formatted, strings verbatim,
  arrays as JSON-like lists). The `GgufParser::parse` path coerces them to
  `int64_t` for `shape_bindings` (non-numeric entries are skipped there), but
  `GgufParser::get_metadata` returns the full string map, which is what
  `llama_model::extract_metadata` consumes for architecture-prefixed dimension
  lookup (F8b).
- Safetensors parsing uses a file-local minimal JSON parser (flat key→string map)
  in `safetensors_parser.cpp`, not the tokenizer's `JsonParser`.
- The parsers set the graph output to the last weight tensor (GGUF: last tensor in
  file order; safetensors: last key in the header map), which works for logits but
  is a convention, not a general graph-termination rule.
- **GGUF tensor offsets are data-section-relative** (see above). The parser used
  to treat them as absolute file offsets, which silently read the file header for
  the first tensor (offset 0) and a wrong region for the rest — dequant produced
  ~600-scale values and NaN. Synthetic test files must pad the header+tensor-info
  region to alignment and write tensor data at `align32(...) + offset`; the
  `write_gguf_one_tensor` / `write_minimal_gguf` helpers do this. Regression guard:
  `output.weight` / `token_embd.weight` must dequant to small (~0.01) values,
  never the `GGUF` magic bytes or NaN.

## Integration

`IRExecutor` is the bridge from `IRGraph`s to the compute engine: `compile` lowers
a parsed graph to a `Program`, `bind_shape` resolves dynamic shapes, and
`set_input`/`get_output` run it. Fused layers skip straight to the backend's
`dispatch_fused_*` methods, so the optimizer directly reduces the number of kernels
the backends must run. It is not yet in the main inference path (PRD risk R-1): the
model layer loads weights through `GgufParser`/`ModelLoader` and runs the forward
pass via `TransformerExecutor` + `WeightDispatcher`.
