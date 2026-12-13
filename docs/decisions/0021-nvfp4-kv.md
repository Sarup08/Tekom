# 0021. NVFP4 KV cache type (4.5 bpw compressed KV)

**Status:** Accepted
**Date:** 2026-12-13
**Deciders:** Sarup (request — "do those 2 as well", the recorded gated
follow-up), Claude (implementation)

## Context

With the KV pools file-backed (ADR 0020), the remaining memory lever is the
**pool size itself**: every bit per weight shrinks the working set the page
cache must manage. The published compressed-KV convention for this is NVFP4
(vLLM/SGLang `COMPRESSED_KV`), and the co-tenant engine already ships it
(`reference/splash/runtime/metal/kernels/common/kv_nvfp4.h`): 4 bits per
value on the E2M1 grid plus one shared UE4M3 scale per 16-value block —
**9 B/16 = 4.5 bpw**, 7.1× smaller than f32, between turbo (~3.125 bpw) and
q8_0 (8.5 bpw).

The companion follow-up "INT8 KV" needed no new type: `q8_0` **is** int8 KV
at 8.5 bpw. This ADR covers the NVFP4 half.

tekom's GGUF weight type `NVFP4 = 40` is a *different* layout ({d[4] UE4M3;
qs[32]} 36 B/64, scale-first, j/j+8 nibble pairing) that must keep mirroring
the GGUF code exactly — the KV format could not reuse it without either
breaking that mirror or corrupting live GGUF tensors.

## Decision

Add a tekom-specific, KV-only quant type **`QuantType::NVFP4_KV = 110`**
(isolated in the 100+ range after `TURBO = 109`, never a live GGUF type),
with `quant_layout = {qk: 16, block_bytes: 9}`:

- **Block layout** (Splash/vLLM convention): 8 E2M1 code bytes — dim `2j` in
  byte `j`'s LOW nibble, `2j+1` in the HIGH — plus 1 UE4M3 scale byte at
  offset 8.
- **Scale**: `clamp(amax/6, 2^-9, 448)` rounded nearest-even to its binade's
  quantum `2^(e-3)` (`e ≥ -6`) — host port of `splash_nvfp4_scale`. Stored
  byte = `float_to_f16(scale/256) >> 7`, exact for every grid value (the
  4-bit mantissa fits f16's 11; subnormals down to the 2^-9 floor verified).
- **Codes**: midpoint table {0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0} × scale
  with asymmetric ties (odd midpoint index → `>=`, even → `>`); sign bit 3
  for nonzero codes with `signbit(v)`. Host port of `splash_nvfp4_code`.
- **Non-finite blocks**: any NaN/Inf in a block stores scale byte `0x7F`
  and every element of that block decodes NaN (Splash convention — a
  non-finite block reads back non-finite, like a BF16 page's would).
- **Decode** reuses the existing doubled-codebook helpers:
  `kvalues_fp4[code] × ue4m3_to_float(scale_byte)` = (2×E2M1)×(0.5×S), the
  exact true value.
- **View wiring is zero-change**: `{16, 9}` flows through the generic block
  loop in `kv_bytes_per_token_layer`, so `head_dim % 16` validation and all
  pool accounting come free. Names `nvfp4`/`fp4` (case-insensitive) via
  `kv_cache_type_from_name` → `--kv-cache-type` / `set_cache_type`.
- **Executor**: excluded from the D3 `dispatch_flash_attention_quant` fast
  path exactly like TURBO — the MSL kernel has no NVFP4 dequant case — so it
  takes the FP32-build path (cache readback → FP32 → shared flash kernel),
  identical on CPU and Metal. Storage compression is fully realized; only
  the dequant-in-kernel bandwidth win is deferred.

## Consequences

- KV pools 7.1× smaller than f32 (1.9× vs q8_0); composes with the SSD tier
  (ADR 0020) — a smaller working set for the page cache to manage, and the
  same format on both storage modes.
- Compression ordering pinned by test: turbo < nvfp4 < q8_0 < f16 < f32.
- Quality: e2e synthetic prefill+decode cos > 0.98 vs f32 and provably
  not-identical; **real-model generation quality unverified** (recorded
  follow-up — the format is published and the codec is a verbatim port, but
  no long-context real-model run has pinned it yet).
- Follow-ups (recorded, not built): in-kernel dequant (MSL kernel case +
  CPU staging) for the prefill bandwidth win; real-model quality pin.

## Alternatives

- **Reuse weight `NVFP4 = 40`**: rejected — its `% 64` alignment rejects
  real head_dims (80/96/112), its byte order/NaN semantics differ from the
  published KV format, and KV must not couple to weight-format changes.
- **New "INT8 KV" type**: unnecessary — `q8_0` is int8 KV at 8.5 bpw.
- **FP8 KV (E4M3/E5M2)**: plausible future lever (tekom has the weight
  types 107/108); not requested, not built.

## Verification

`tests/runtime/test_nvfp4_kv.cpp` (7/7): codec golden blocks hand-computed
from the reference algorithm (all-zero → scale byte 0x01; 1.0 spike → 0x23,
decode 1.03125 exact; all −6.0 → 0x38, −6.0 exact; saturation 100.0 → 0x58,
96.0 exact; NaN/Inf → 0x7F marker, all-NaN decode); 64-block random
round-trip (cos > 0.98 + per-element error bound 0.25·amax + 2⁻⁸); KV-view
round-trip; exact memory accounting (`2·blocks·16·layers·heads·72 B`) +
compression ordering; type aliases + `head_dim % 16` guard; e2e
prefill+decode vs f32 (finite, cos > 0.98, not identical); CPU↔Metal
parity max-abs 1.19e-07. Full suite **100/100** file-backed default and
**100/100** `TEKOM_KV_STORAGE=ram`.