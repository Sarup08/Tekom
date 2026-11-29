# ADR 0002: Vision track — text arch, Metal vision kernels, PNG/JPEG + PDF decode

**Status:** Accepted
**Date:** 2026-11-29
**Deciders:** tekom

## Context

The vision modality (mmproj) landed in bb87568 with two honest gaps: (1) no
`gemma4`/`qwen3_5` text-arch support, (2) no Metal path for the vision encoders,
(3) no image decode and (4) no PDF decode. Today the VisionEncoder is CPU-only FP32
loops; images are in-memory RGB buffers produced procedurally in tests; PDF is not
mentioned anywhere in the engine. The user chose the bar for each track on
2026-11-29.

## Decision

1. **gemma4/qwen3_5 text arch (`llama_arch` + graph builder + executor).**
   Builder support **and real-model verification** against the local gemma-4-E2B
   (2B Q4_K) and Qwen3.5-4B (4B) GGUFs, run under `scripts/memory_watcher.sh` — not
   synthetic-only. Real-model smokes are the acceptance bar.
2. **Metal vision kernels for all three encoders** (gemma4v, qwen3vl, minicpmv).
   Heavy loops (patch-embed conv, Q/K/V + O projections, unmasked attention,
   FFN, projector) dispatch onto Metal; pure-CPU default behavior stays byte
   identical (encoders keep a pure-CPU path; Metal is opt-in / capability-gated).
   CPU vs Metal parity is pinned in tests (tolerance-based, same pattern as the
   executor's Metal tests).
3. **PNG/JPEG decode — hand-rolled, portable, zero package dependencies.**
   tekom must not depend on packages (no libpng/libjpeg/zlib/ImageIO/stb). A
   dependency-free pure-C++ decoder that feeds the vision preprocessing path
   (RGB buffer in, FP32 output) — portable across backends, not macOS-only.
4. **PDF decode — page text AND page images.** Parse PDF, extract per-page text
   (content-stream text operators) and embedded images. If a page is itself a
   full-page image (scanned document), hand the page image to the vision pipeline
   (vision encode — the VLM reads the text in the image). No full-page
   rasterizer in this scope.
5. **MiniCPM-V-4.x architecture — explicitly deferred.** The committed old-family
   encoder stays, documented as unverified (no local fixture). Not part of this
   track; revisited later.

## Consequences

**Positive**

- Full end-to-end document vision: PDF (text pages + scanned pages) → text or
  images → gemma4/qwen3_5 VLMs via gemma4v/qwen3vl/minicpmv encoders, on CPU or
  Metal.
- One source of truth per concern: decode (images/PDF), encoders (Metal), text
  archs (builder).
- Real-model verification (not just synthetic fixtures) for the two text archs.

**Negative / accepted risks**

- Hand-rolled PNG/JPEG/PDF parsers are new, self-maintained surface
  (inflate + unfilter for PNG; baseline DCT/Huffman for JPEG; PDF xref + content
  streams + filters). No full PDF viewer — no full-page rasterization; text-only
  and image-only pages are handled, JBIG2/JPX/CCITT embedded images and full
  ToUnicode font-mapping are out of scope (loud error).
- Metal vision kernels must stay numerically close to the CPU reference (tolerance
  tests, not bit-exact) for all three encoders.
- gemma4/qwen3_5 real-model smokes are memory-heavy; they run under the watcher.
- Accepted inconsistency: old-family minicpmv encoder remains best-effort/
  unverified while 4.x is deferred (see decision 5).

## Alternatives considered

- **Native/macOS-only decode (ImageIO)** — rejected: tekom must be portable across
  backends and not depend on packages.
- **Dependency-based PNG/JPEG/PDF libs** — rejected per the same constraint.
- **Builder support without real-model verification for the text archs** —
  rejected: the user explicitly chose real-model verification.
- **Metal for gemma4v only** — rejected: the user chose all three encoders.
- **Full-page PDF rasterization** — deferred: out of scope; the VLM reads
  embedded images instead.
- **OCR of text in image-only pages** — rejected: out of scope; the vision encoder
  hands the page image to the VLM, which reads the text in the image.
