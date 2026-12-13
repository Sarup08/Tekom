#!/usr/bin/env python3
"""Generate src/tokenizer/unicode_normalization.cpp.

Tables from CPython's unicodedata (same UCD the `regex` module uses):
  - kCanonicalDecompose: cp -> canonical (NFD) decomposition components,
    for cps that decompose canonically. Hangul syllables (AC00-D7A3) are
    EXCLUDED: they decompose/compose by the LVT formula in C++ (live-oracle
    pin: T jamo U+11A8..U+11C2 are T index 1..27; index 0 = filler, no jamo).
  - kCompatDecompose: cp -> compatibility (NFKD) components, only for cps
    whose compatibility decomposition differs from the canonical one.
  - kComposeNfc / kComposeNfk: (a, b) -> c. Derived empirically: for every
    c whose (canon / NFKD) 2-component decomposition is [a, b], include the
    pair iff unicodedata.normalize('NFC'/'NFKC', a+b) == c. This captures
    the Canonical_Composition_Exclusions and NoBreak rules exactly.
  - kCcc: cp -> canonical combining class (nonzero only) for the
    canonical-reordering rule.
"""

import unicodedata
from pathlib import Path

N = 0x110000
SILL_LO, SILL_HI = 0xAC00, 0xD7A3


def _raw_comps(d):
    """First-level components of a decomposition mapping string, or None.
    CPython formats: canonical = bare hex ('0065 0301'); compatibility =
    '<marker> 0041 0300' where marker is one of noBreak/compat/super/
    fraction/sub/font/circle/wide/vertical/square/isolated/final/initial/
    medial/small/narrow."""
    if not d:
        return None
    if d.startswith("<"):
        toks = d.split()
        return [int(x, 16) for x in toks[1:]] if len(toks) >= 2 else None
    return [int(x, 16) for x in d.split()]


def canonical_comps(cp):
    """Canonical decomposition (one level: canonical components are
    already fully decomposed). None when cp has none."""
    d = unicodedata.decomposition(chr(cp))
    if d.startswith("<"):
        return None  # compatibility-only
    return _raw_comps(d)


def nfkd_comps(cp):
    """Fully expanded compatibility decomposition (full closure)."""
    c = _raw_comps(unicodedata.decomposition(chr(cp)))
    if c is None:
        return [cp]
    out = []
    for x in c:
        out.extend(nfkd_comps(x))
    return out


canon = {}
nfkd = {}
for cp in range(N):
    if 0xD800 <= cp <= 0xDFFF or SILL_LO <= cp <= SILL_HI:
        continue
    c = canonical_comps(cp)
    if c is not None:
        canon[cp] = c
    k = nfkd_comps(cp)
    if k != [cp]:
        nfkd[cp] = k

compat = {cp: k for cp, k in nfkd.items() if canon.get(cp) != k}


def compose_table(nf):
    # NFKC also performs canonical composition, so candidate pairs come
    # from both the canonical and the NFKD 2-component decompositions.
    # The empirical normalize() check applies the exclusion/NoBreak rules
    # exactly (and drops canonical pairs whose first member is a
    # compatibility cp, e.g. 00A8, which NFKC decomposes first).
    out = {}
    pairs = [(comp, c) for c, comp in canon.items() if len(comp) == 2]
    if nf == "NFKC":
        pairs += [(comp, c) for c, comp in nfkd.items() if len(comp) == 2]
    for (a, b), c in pairs:
        if SILL_LO <= c <= SILL_HI:
            continue  # LVT handled by formula
        if unicodedata.normalize(nf, chr(a) + chr(b)) != chr(c):
            continue
        if out.get((a, b)) not in (None, c):
            raise SystemExit("compose collision for %04X %04X" % (a, b))
        out[(a, b)] = c
    return out


compose_nfc = compose_table("NFC")
compose_nfk = compose_table("NFKC")

ccc = {}
for cp in range(N):
    if 0xD800 <= cp <= 0xDFFF:
        continue
    v = unicodedata.combining(chr(cp))
    if v:
        ccc[cp] = v

out = []
out.append("// Unicode normalization tables (NFC / NFKC) used by the HF")
out.append("// normalizer (src/tokenizer/unicode_normalization.cpp consumer:")
out.append("// include/tekom/tokenizer/unicode_normalization.h).")
out.append("//")
out.append("// GENERATED FILE -- do not edit by hand. Produced from CPython's")
out.append("// unicodedata (the same UCD as the `regex` module tables):")
out.append("//   kCanonicalDecompose: cp -> canonical (NFD) components")
out.append("//   kCompatDecompose:    cp -> NFKD components (only when they")
out.append("//       differ from the canonical ones)")
out.append("//   kComposeNfc/kComposeNfk: (a,b) -> c, derived empirically so")
out.append("//       Canonical_Composition_Exclusions + NoBreak apply exactly")
out.append("//   kCcc: cp -> canonical combining class (nonzero only)")
out.append("// Hangul syllables (U+AC00..U+D7A3) are handled by the LVT")
out.append("// formula in C++, not tables.")
out.append("// Lookups are binary searches on cp / ((a<<32)|b) keys.")
out.append("")
out.append('#include "tekom/tokenizer/unicode_normalization.h"')
out.append("")
out.append("namespace tekom::unicode {")
out.append("")

out.append("// cp, component count, then that many cps (canonical).")
out.append(f"const DecomposeEntry kCanonicalDecompose[{len(canon)}] = {{")
for cp in sorted(canon):
    c = canon[cp]
    out.append(
        "    {0x%04X, %d, {%s}}," % (cp, len(c), ", ".join("0x%04X" % x for x in c))
    )
out.append("};")
out.append("")

out.append("// cp, count, cps (NFKD; differs from canonical).")
out.append(f"const DecomposeEntry kCompatDecompose[{len(compat)}] = {{")
for cp in sorted(compat):
    c = compat[cp]
    out.append(
        "    {0x%04X, %d, {%s}}," % (cp, len(c), ", ".join("0x%04X" % x for x in c))
    )
out.append("};")
out.append("")

for name, table in (("kComposeNfc", compose_nfc), ("kComposeNfk", compose_nfk)):
    keys = sorted(table)
    out.append("// ((a << 32) | b) key -> composed cp.")
    out.append(f"const ComposeEntry {name}[{len(keys)}] = {{")
    for k in keys:
        out.append("    {0x%08X%08Xull, 0x%05X}," % (k[0], k[1], table[k]))
    out.append("};")
    out.append("")

out.append("// cp -> canonical combining class (nonzero only).")
out.append(f"const CccEntry kCcc[{len(ccc)}] = {{")
for cp in sorted(ccc):
    out.append("    {0x%05X, %d}," % (cp, ccc[cp]))
out.append("};")
out.append("")
out.append("constexpr std::size_t kCanonicalDecomposeCount =")
out.append("    sizeof(kCanonicalDecompose) / sizeof(kCanonicalDecompose[0]);")
out.append("constexpr std::size_t kCompatDecomposeCount =")
out.append("    sizeof(kCompatDecompose) / sizeof(kCompatDecompose[0]);")
out.append("constexpr std::size_t kComposeNfcCount =")
out.append("    sizeof(kComposeNfc) / sizeof(kComposeNfc[0]);")
out.append("constexpr std::size_t kComposeNfkCount =")
out.append("    sizeof(kComposeNfk) / sizeof(kComposeNfk[0]);")
out.append("constexpr std::size_t kCccCount =")
out.append("    sizeof(kCcc) / sizeof(kCcc[0]);")
out.append("")
out.append("}  // namespace tekom::unicode")

repo_root = Path(__file__).resolve().parents[3]
with open(repo_root / "src/tokenizer/unicode_normalization.cpp", "w") as f:
    f.write("\n".join(out) + "\n")

print(
    f"canon: {len(canon)}  compat: {len(compat)}  "
    f"nfc pairs: {len(compose_nfc)}  nfkc pairs: {len(compose_nfk)}  ccc: {len(ccc)}"
)
