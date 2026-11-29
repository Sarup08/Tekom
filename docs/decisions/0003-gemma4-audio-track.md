# ADR 0003: Gemma4 audio encoder (audio track)

**Status:** Accepted
**Date:** 2026-11-29
**Deciders:** tekom

## Context

Gemma4 models carry an audio tower alongside the vision tower. The local
gemma-4-E2B mmproj (`.omlx/gguf/gemma-4-E2B-it-UD-Q4_K_XL-*/mmproj-BF16.gguf`)
contains `clip.has_audio_encoder` and `clip.audio.*` metadata:
`projection_dim`, `embedding_length`, `feed_forward_length`, `block_count`,
`attention.head_count`, `projector_type`, `num_mel_bins`,
`attention.layer_norm_epsilon`. The reference has `clip_graph_gemma4a`
(`reference/llama.cpp/tools/mtmd/models/gemma4a.cpp`, 285 lines): a **Conformer**
audio encoder — 2 symmetric-pad 2x/2x subsampling convs (LayerNorm+ReLU), chunked
local attention (12-frame chunks, 13-position sinusoidal RPE), dual half-step
FFN (RMS + SILU), depthwise light conv, output projection. This is a **different**
encoder family from gemma4v/qwen3vl/minicpmv — no shared helpers. It also needs an
audio input pipeline (waveform → mel filterbank → spectrogram features) upstream
of the encoder.

## Decision

The audio tower is a **fifth track** in the vision track. Scope (mirrors the vision
track bar):

- Parse `clip.has_audio_encoder` + `clip.audio.*` metadata (extend VisionModel or
  add a sibling audio-encoder model — decide at implement time, keeping the
  one-responsibility-per-directory rule).
- Build an audio input pipeline: waveform → mel filterbank → spectrogram features.
- Implement the gemma4a Conformer encoder + projector on CPU (FP32) with a
  **real-model smoke** against the local gemma-4-E2B mmproj audio tower.
- Metal vision kernels cover the vision encoders (ADR 0002); audio Metal is out
  of scope for this pass unless asked.
- Placeholder/interleave contract for audio: same shape as vision (audio embeddings
  interleaved with text tokens) — exact mechanism TBD at implement time.

## Consequences

**Positive**

- Full gemma4 modality support (text + vision + audio) with real-model verification.

**Negative / accepted risks**

- New large track: Conformer encoder + mel/FFT pipeline. Genuine scope addition.
- Audio input pipeline (mel filterbank) is new surface area with no reference
  exemplar in tekom today.

## Alternatives considered

- **Skip audio entirely** — rejected: the user explicitly chose to implement it.
- **Audio encoder without a real-model smoke** — rejected: same bar as vision.
