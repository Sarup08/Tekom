#!/usr/bin/env python3
"""Regenerate src/tokenizer/unicode_classes.cpp (single pass, all categories).

Oracle: Python `regex` module (2026.5.9) — same semantics the committed
tables were generated with. One scan of 0x0000..0x10FFFF with all patterns
compiled up front. Surrogates never match (skipped).
"""

import regex as rx

CATS = [
    ("kLetterRanges", r"\p{L}"),
    ("kNumberRanges", r"\p{N}"),
    ("kMarkRanges", r"\p{M}"),
    ("kUpperLetterRanges", r"\p{Lu}"),
    ("kTitleCaseRanges", r"\p{Lt}"),
    ("kModifierLetterRanges", r"\p{Lm}"),
    ("kLowerLetterRanges", r"\p{Ll}"),
    ("kOtherLetterRanges", r"\p{Lo}"),
    ("kPunctRanges", r"\p{P}"),
    ("kSymbolRanges", r"\p{S}"),
]

comps = [(name, rx.compile(pat)) for name, pat in CATS]
open_start = [None] * len(CATS)
ranges = [[] for _ in CATS]

for cp in range(0x110000):
    if 0xD800 <= cp <= 0xDFFF:
        continue
    ch = chr(cp)
    for k, (name, rxo) in enumerate(comps):
        hit = rxo.match(ch) is not None
        if hit and open_start[k] is None:
            open_start[k] = cp
        elif not hit and open_start[k] is not None:
            ranges[k].append((open_start[k], cp - 1))
            open_start[k] = None
for k in range(len(CATS)):
    if open_start[k] is not None:
        ranges[k].append((open_start[k], 0x10FFFF))

for (name, _), r in zip(CATS, ranges):
    print(f"# {name}: {len(r)} ranges; first {r[0]}; last {r[-1]}")

HEADER = """// Unicode general-category range tables used by the regex splitter.
//
// GENERATED FILE -- do not edit by hand. Each table is the exact set of
// code points the Python `regex` module (2026.5.9) matches for its property
// class; that module vendors the Unicode tables the HF pre-tokenizer and
// tiktoken/llama.cpp preset regexes rely on. One scan of 0x0000..0x10FFFF
// (surrogates excluded) with all classes compiled at once:
//
//   import regex as rx
//   cats = {"kLetterRanges": r"\\p{L}", "kNumberRanges": r"\\p{N}",
//           "kMarkRanges": r"\\p{M}", "kUpperLetterRanges": r"\\p{Lu}",
//           "kTitleCaseRanges": r"\\p{Lt}", "kLowerLetterRanges": r"\\p{Ll}",
//           "kModifierLetterRanges": r"\\p{Lm}",
//           "kOtherLetterRanges": r"\\p{Lo}", "kPunctRanges": r"\\p{P}",
//           "kSymbolRanges": r"\\p{S}"}
//   ... (see gen script: single cp loop, per-class open-range tracking)
//
// Lookups are binary searches over (first, last) ranges.

#include "tekom/tokenizer/unicode_classes.h"

namespace tekom::unicode {
"""

FOOTER = """
}  // namespace tekom::unicode
"""

lines = []
for (name, pat), r in zip(CATS, ranges):
    if name == "kLetterRanges":
        cmt = "// \\p{L} -- Unicode letters (Lu, Ll, Lt, Lm, Lo)."
    elif name == "kNumberRanges":
        cmt = "// \\p{N} -- Unicode numbers (Nd, Nl, No)."
    elif name == "kMarkRanges":
        cmt = "// \\p{M} -- Unicode marks (Mn, Mc, Me). Needed by HF pre-tokenizer regexes (e.g. the Cyber-Tiel pattern uses [\\p{L}\\p{M}]+)."
    elif name == "kUpperLetterRanges":
        cmt = "// \\p{Lu} -- uppercase letters (o200k / FLINT / GPT4O pre-tokenizer letter classes)."
    elif name == "kTitleCaseRanges":
        cmt = "// \\p{Lt} -- titlecase letters."
    elif name == "kLowerLetterRanges":
        cmt = "// \\p{Ll} -- lowercase letters (o200k pre-tokenizer letter classes)."
    elif name == "kModifierLetterRanges":
        cmt = "// \\p{Lm} -- modifier letters."
    elif name == "kOtherLetterRanges":
        cmt = "// \\p{Lo} -- other letters (incl. CJK, emoji)."
    elif name == "kPunctRanges":
        cmt = "// \\p{P} -- punctuation (llama.cpp default / DeepSeek-3 / Spark2.5 presets)."
    elif name == "kSymbolRanges":
        cmt = "// \\p{S} -- symbols (llama.cpp DeepSeek-3 / Spark2.5 presets)."
    lines.append(cmt)
    lines.append(f"const Range {name}[] = {{")
    body = ", ".join(f"{{0x{a:05X}, 0x{b:05X}}}" for a, b in r)
    # wrap at ~120 cols, 6 per line
    entries = [f"{{0x{a:05X}, 0x{b:05X}}}" for a, b in r]
    per = 6
    out = []
    for i in range(0, len(entries), per):
        out.append(
            "    "
            + ", ".join(entries[i : i + per])
            + ("," if i + per < len(entries) else "")
        )
    lines.extend(out)
    lines.append("};")
    # count symbol drops the trailing s: kLetterRanges -> kLetterRangeCount
    lines.append(f"const std::size_t {name[:-1]}Count = sizeof({name}) / sizeof({name}[0]);")
    lines.append("")

with open("src/tokenizer/unicode_classes.cpp", "w") as f:
    f.write(HEADER + "\n".join(lines) + FOOTER)
print("wrote src/tokenizer/unicode_classes.cpp")
