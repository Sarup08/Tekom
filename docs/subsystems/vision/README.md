# Vision Subsystem (mmproj)

Vision / mmproj modality: parse an `mmproj-*.gguf` file, encode an image through
the model's vision encoder, project the result into the text model's embedding
space, and interleave the rows with text tokens in the executor.

Added 2026-11-28 (full mmproj pass). Scope: **gemma4v + qwen3vl + minicpmv** encoder
graphs on CPU (FP32 loops, the CPU path is the reference), with the executor's
embedding-interleave wired end to end. PNG/JPEG and PDF decoding are
implemented (Tracks 1 + 2, 2026-11-29). **gemma4 text arch (Track 3, 2026-11-29)**
landed: builder branch + executor + KV-cache geometry + raw-UTF-8 BPE tokenizer +
real-model smoke (see `docs/subsystems/model/README.md`, `docs/decisions/0004`).
**Metal vision kernels (Track 4, 2026-12-01)** landed: the heavy loops of all three
encoders (patch-embed conv, Q/K/V + O projections, unmasked attention, FFN,
projector) dispatch onto MetalBackend when the encoder is constructed with
`use_metal=true` (opt-in, capability-gated; CPU default is byte identical).
qwen3_5 text arch (Track 3, 2026-11-30) also landed.

## Where the code lives

| File | Responsibility |
|------|----------------|
| `include/tekom/vision/vision.h` + `src/vision/vision.cpp` | `VisionModel` (load + spec), `VisionEncoder` (encode), `resize_bilinear` / `normalize_image`. |
| `include/tekom/model/llama_context.h` | `VisionImagePatch` + `llama_batch::image_patches` (executor-side payload). |
| `src/runtime/transformer_executor.cpp` | `compute_embeddings()` — token lookup → image interleave → positional → post-stage. |
| `src/model/llama_context.cpp` | `chunked_prefill` carries `image_patches` across chunk boundaries (re-indexed + split rows). |
| `tests/vision/test_vision.cpp` | Unit checks + real-model smoke + executor interleave. |
| `include/tekom/vision/image_decode.h` + `src/vision/image_decode.cpp` | Hand-rolled PNG / baseline JPEG decode → (uint8 RGB, w, h). Magic-detect `decode_image`. |
| `include/tekom/vision/pdf_decode.h` + `src/vision/pdf_decode.cpp` | Hand-rolled PDF decode → per-page text + decoded images. Full-page-image pages handed to the vision pipeline. |
| `include/tekom/util/inflate.h` + `src/util/inflate.cpp` | Shared zlib/deflate inflate (RFC 1950/1951); used by the PNG and PDF decoders. |

## Pipeline

```
mmproj-*.gguf ──VisionModel::load──▶ VisionSpec + FP32 tensors
                                    │
PNG/JPEG bytes ──▶ decode_image ──▶ in-memory RGB buffer ──▶ resize_bilinear ──▶ normalize_image
PDF bytes ──▶ decode_pdf ──▶ per-page text + decoded images (full-page-image pages → vision pipeline)
                                    │
                  ┌─────────────────▼──────────────────┐
                  │  VisionEncoder::encode()            │
                  │   gemma4v / qwen3vl / minicpmv      │
                  │   → [output_tokens, projection_dim] │
                  └─────────────────┬──────────────────┘
                                    │
                  VisionImagePatch{placeholder_indices, rows}
                                    │
                                    ▼
llama_batch.image_patches ──▶ TransformerExecutor::compute_embeddings()
                                    (placeholder rows overwritten with image rows)
                                    │
                                    ▼
                       positional embeddings + post-stage + layers
```

## API

```cpp
auto model = tekom::VisionModel::load(path);   // throws on failure
const tekom::VisionSpec& s = model.spec();
auto& tensor = model.tensor("v.patch_embd.weight");

tekom::VisionEncoder encoder(model);                    // pure CPU (default)
// tekom::VisionEncoder encoder_metal(model, /*use_metal=*/true);  // opt-in Metal
std::vector<float> out;                                 // [n_tokens * projection_dim] FP32
int n_tokens = encoder.encode(rgb, w, h, out);          // output_tokens() == n_tokens
```

`use_metal=true` routes the encoder's heavy loops onto MetalBackend (capability-gated:
Metal unavailable → pure-CPU fallback with a stderr warning; the CPU path is byte
identical either way).

`decode_image()` (magic-detect) / `decode_image_file()` / `decode_png()` /
`decode_jpeg()` turn raw PNG/JPEG bytes into a `DecodedImage{ width, height, rgb }`
(row-major uint8 RGB). PNG: color types 0/2/3/4/6, 8/16-bit (alpha dropped, 16-bit
keeps the high byte); JPEG: baseline DCT (SOF0, Huffman), 8-bit, Y/Cb/Cr sub-sampled.
The two formats are defensive-parsed (magic bytes, bounds-checked) and throw
`std::runtime_error` with context on malformed input.

`decode_pdf()` / `decode_pdf_file()` parse a PDF into a `PdfDocument`: per-page
text (TJ/Tj content-stream extraction, literal strings — no ToUnicode font
mapping, no OCR) and decoded embedded images (FlateDecode raw samples for
DeviceRGB/Gray/CMYK, or DCTDecode JPEG via the Track-1 decoder). A page with no
extracted text and at least one decoded image is a full-page-image (scanned) page;
`pdf_page_image()` returns its largest image for the vision pipeline. JBIG2/
CCITT/JPX/`Predictor`/Indexed-color images throw with context.

The encoder is deterministic (no RNG) and FP32-resident. On the default pure-CPU path it
allocates no GPU memory; with `use_metal=true` it routes the heavy ops onto the Metal
device (all kernels are `dispatch_*`-style calls that commit + wait synchronously).

## Encoder families (all reference-verified where a fixture exists)

| Family | Verified against | Coverage |
|--------|------------------|----------|
| gemma4v | llama.cpp `mtmd/models/gemma4v.cpp` | Full: patch conv → 2×1.5×1 im2col → 2D NEOX rope → RMS ViT (unscaled QK-attn, per-head q/k_norm, V rms-norm) → avg-pool 3×3 → sqrt(embd) scale → std-norm → pre-proj RMSNorm → clamped linear. Projector: `mm.input_projection.weight` (with Gemma4ClippableLinear clamps). **Real-model smoke PASS** (16 tokens × 1536). |
| qwen3vl | llama.cpp `mtmd/models/qwen3vl.cpp` | Full: temporal conv (w0+w1) → window-major tokens → learned pos-emb → m-rope (VISION, sections [16,16,16,16]) → LayerNorm ViT (fused QKV, GELU FFN) → post-LN → pixel-shuffle → MLP `mm.0`→`mm.2`. **Real-model smoke PASS** (576 tokens × 2560). Opt-in in CTest (~3.6 min/encode on CPU). |
| minicpmv | llama.cpp `mtmd/models/minicpmv.cpp` | Partial: single-conv patch embed → LayerNorm ViT (separate q/k/v, un-gated FFN) → resampler (LayerNorm-q/kv + sinusoidal pos-embed → attention → o_proj → post norm → `resampler.proj.weight`). **NOT verified** — no local MiniCPM-V fixture, and the current reference checkout has a windowed-merger variant that this path does not cover. Synthetic-fixture pending. |

## Interleave contract (executor)

The batch carries `image_patches`: one patch per image. Each patch holds
`placeholder_indices` (the batch slots of the placeholder tokens) and
`rows` (`n_slots * n_embd` FP32 — the same width the text model expects).
The executor substitutes the placeholder rows **after the token lookup but
before the positional add and the post-stage**, so image rows participate in
the same downstream math as text rows.

`chunked_prefill` re-indexes image patches across chunk boundaries (re-slice
the rows and shift the placeholder indices).

## Tests

- `vision_test_pdf_decode` (CTest, always on): 7 tests — text extraction (literal Tj,
  TJ array, multi-page), raw FlateDecode image, DCTDecode JPEG image, full-page-image
  detection + `pdf_page_image`, defensive-parse throws.
- `vision_test_vision` (CTest, always on): bilinear-resize + normalize unit checks;
  missing-file throw test; gemma4v real-model smoke (shapes/finiteness/non-uniform/
  image-dependence/determinism); executor interleave (placeholder rows overwritten,
  other rows real, bit-identical); chunked-prefill carry (slot re-indexed + rows
  split across the 512-token boundary, sentinel rows).
- qwen3vl real-model smoke: **opt-in** via `TEKOM_VISION_QWEN3VL_SLOW=1`
  (one encode is ~3.6 min on CPU — 24 layers × 2304 patches).
- `gemma4v_metal_parity` (CTest, always on): CPU vs Metal gemma4v encode of the same
  image must agree (rms ~9e-4, max_abs ~6e-3 observed; tolerance 1e-2) — the Metal
  path's shared primitives (matmul/clamped-matmul/flash-attention/weighted RMS-norm)
  are exercised end to end.
- `qwen3vl_metal_parity`: same check for qwen3vl, also opt-in via the same env var
  (memory-heavy — excluded from this machine's ctest gate).
- `vision_test_image_decode` (CTest, always on): PNG color/palette decode,
  defensive-parse throws (bad magic, truncated, empty), synthetic JPEG fixture
  (64x64, PIL quality 95), magic-detect correct decoder selection, JPEG
  defensive-parse throws.

The real-model smokes are the honest verification bar for the encoders (the
synthetic text-model interleave is the mechanism check, not an encoder check).

## Known limitations (honest, not hidden)

- **Text-side text arch**: gemma4 and qwen3_5 are implemented (builder + executor +
  KV-cache geometry + real-model smoke — see `docs/subsystems/model/README.md` and
  ADR 0004/0005).
- **MiniCPM-V**: no local fixture; encoder is best-effort (see table).
- **Metal vision kernels**: built (Track 4). Heavy ops (patch-embed conv, Q/K/V + O
  projections, unmasked attention, FFN, projector, weighted RMS-norms) dispatch onto
  MetalBackend kernels when `use_metal=true`; host ops (im2col build, rope, LayerNorm,
  elementwise GELU/GeGLU, pixel-shuffle, avg-pool, sinusoidal pos-embed) stay on host.
  CPU behavior is byte-identical (the pure-CPU path is unchanged). Opt-in + capability-gated:
  with Metal unavailable the encoder falls back to the pure-CPU path with a stderr warning.
  Parity is pinned in tests (tolerance-based, same pattern as the executor's Metal tests):
  `gemma4v_metal_parity` (always on), `qwen3vl_metal_parity` (opt-in, ~4 min, memory-heavy —
  excluded from this machine's ctest gate; qwen3vl smoke is likewise opt-in).
  MiniCPM-V (no local fixture) is documented unverified for the Metal path too — the
  shared primitives are pinned by gemma4v parity, but the minicpmv-specific ops are not
  fixture-verified here.
- **PDF decode**: no full-page rasterizer (a page with no text and at least one
  decoded image is a full-page-image page; its largest image is handed to the
  vision pipeline). JBIG2/CCITT/JPX embedded images, raw FlateDecode with
  PNG-style predictors, indexed/ICC-based color spaces, and ToUnicode font
  mapping all throw with context (no silent wrong output). No OCR.
- **Chunked prefill with image patches**: supported (slot re-indexed + rows
  split) and covered by a dedicated test
  (`chunked_prefill_carry_reindexes_and_splits_rows`). The carry logic is
  exposed as `carry_patch_for_chunk` so the contract is directly unit-testable.

## How to run

```bash
# Default ctest (fast, gemma4v smoke included)
ctest -R vision
# (includes vision_test_image_decode + vision_test_pdf_decode)

# Opt-in qwen3vl real-model smoke (~7 min)
TEKOM_VISION_QWEN3VL_SLOW=1 ctest -R vision

# Manual real-model smokes through the memory watcher
.tmp/vision_smoke <path/to/mmproj-BF16.gguf>
```

Real-model runs through the engine must be launched under `scripts/memory_watcher.sh`
(AGENTS.md step 9), same as any other model load.
