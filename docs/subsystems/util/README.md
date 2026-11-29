# Util Subsystem

The util subsystem is the home for shared, framework-agnostic helper functions
(namespacing under `tekom::util`). As of this writing it contains one
implementation: the zlib/deflate inflate core used by the image decoder (PNG
IDAT) and the PDF decoder (FlateDecode streams).

## Where the code lives

| File | Role |
| --- | --- |
| `include/tekom/util/inflate.h` | Public header — `tekom::util::inflate_zlib()`. |
| `src/util/inflate.cpp` | zlib/deflate inflate (RFC 1950/1951): stored + fixed + dynamic blocks, canonical Huffman decode. Shared by the PNG/PDF decoders. |
| `src/util/util.cpp` | Empty stub (reserved). |
| `CMakeLists.txt:186` | `add_library(tekom_util STATIC src/util/util.cpp src/util/inflate.cpp)`. |
| `CMakeLists.txt:242` | Both util sources are **also** listed in the main `tekom` library. |

## Build

`tekom_util` is a `STATIC` library built from `src/util/util.cpp` and
`src/util/inflate.cpp`. Both files are compiled twice: once into `tekom_util` and
once into the unified `tekom` library. The namespace `tekom::util` is used by
inflate.

## Architecture

`inflate.cpp` implements the zlib inflate core:

- LSB-first bit packing (RFC 1951 §7) with a single persistent `BitReader`.
- Stored blocks (byte-aligned), fixed Huffman blocks, dynamic Huffman blocks.
- Canonical Huffman decode (built by length order) with a table-driven lookup.
- Length/distance code tables per RFC 1951 §3.2.5.

It is dependency-free (no zlib package) and throws `std::runtime_error` with a
useful message on malformed input (magic check, checksum mismatch, truncation).

`util.cpp` is the reserved stub for future shared helpers.

## Gaps / caveats

- **Double compilation.** Because both util sources are listed in both
  `tekom_util` and the main `tekom` library, they are compiled into two static
  libraries. This is harmless today (the symbols are namespace-scoped and the
  same definitions exist in both) but is worth knowing before the two libraries
  are ever linked into the same executable with differing definitions.

## Integration

`tekom::util::inflate_zlib` is consumed by the vision image decoder
(`src/vision/image_decode.cpp`) for PNG IDAT streams. The PDF decoder (Track 2)
will reuse the same core for FlateDecode streams.
