#!/usr/bin/env python3
"""Generate the Unicode normalization test fixture (JSON).

Oracle: stdlib unicodedata (the same UCD the C++ tables are generated
from). For every input the fixture stores the NFC / NFKC / NFD forms, so
test_unicode_normalization.cpp can check the C++ normalizer directly and
the NFC(NFD(s)) == NFC(s) closure without any network dependency.

Case mix: fixed edge cases (composition exclusions, NoBreak, composing
across a blocking mark, Hangul LVT incl. old jamo, long NFKD expansions,
empty compat decomposition), ~1500 seeded random strings over a
multilingual alphabet, and the texts of the committed Qwen HF corpus
(real-world strings).

Output: tests/tokenizer/fixtures/unicode_norm_cases.json
"""

import json
import random
import unicodedata
from pathlib import Path

FIX_DIR = Path(__file__).resolve().parent
SEED = 20261026
N_RANDOM = 1500


def build_alphabet():
    a = []
    a += [
        ord(c) for c in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    ]
    a += [ord(c) for c in " .,?!'()-\t\n\r"]
    # Latin precomposed + combining marks (incl. 0338 exclusion partner).
    a += [ord(c) for c in "éàüöçñÑÁÉÍÓÚß"]
    a += [
        0x0300,
        0x0301,
        0x0302,
        0x0303,
        0x0304,
        0x0306,
        0x0307,
        0x0308,
        0x030A,
        0x0327,
        0x0334,
        0x0338,
        0x0339,
        0x033A,
        0x033B,
        0x033C,
        0x033D,
        0x033E,
        0x0340,
        0x0341,
        0x0343,
        0x0344,
        0x0346,
        0x034A,
        0x034C,
        0x034D,
        0x0361,
    ]
    a += [
        0x0391,
        0x0392,
        0x03B1,
        0x03B2,
        0x03B3,
        0x03BC,
        0x03C5,
        0x03C9,
        0x0386,
        0x03AC,
    ]
    # Hebrew (ccc 21 patah, ccc 14 maqaf).
    a += [0x05D0, 0x05D1, 0x05D2, 0x05B7, 0x05B8, 0x05BC, 0x05C3]
    a += [0x0627, 0x0628, 0x062A, 0x064B, 0x064C, 0x064D, 0x0652, 0x0670]
    a += [0x0905, 0x0906, 0x0915, 0x093C, 0x0947, 0x094B, 0x094D, 0x094A, 0x093E]
    a += [0x0E01, 0x0E33, 0x0E31, 0x0E34, 0x0E35, 0x0E4C]
    # Cyrillic incl. ccc-0 marks.
    a += [
        0x0400,
        0x0410,
        0x0430,
        0x0431,
        0x0483,
        0x0484,
        0x0485,
        0x0486,
        0x0488,
        0x0489,
    ]
    # Hangul: sampled syllables, modern + old jamo (old L/T must NOT compose).
    a += [0xAC00 + 7 * i for i in range(30)]
    a += list(range(0x1100, 0x1113))
    a += list(range(0x1113, 0x1161))[::7]
    a += list(range(0x1161, 0x1176))
    a += list(range(0x1198, 0x11A8))[::2]
    a += list(range(0x11A8, 0x11C3))
    # Compatibility chars (supers/sub, ligatures, circled, fullwidth,
    # fractions, double indicators, presentation forms).
    a += [
        0x00B2,
        0x00B3,
        0x00B9,
        0x00AA,
        0x00BA,
        0x00B5,
        0x00A8,
        0x0132,
        0x0133,
        0x0139,
        0x013A,
        0x013F,
        0x0140,
        0x0148,
        0x0149,
        0x017F,
        0x0237,
        0x0243,
        0x02AF,
        0x0390,
        0x03B0,
        0x03C2,
        0x03CB,
        0x1E9E,
        0x1E9F,
        0x203E,
        0x2041,
        0x2043,
        0x2044,
        0x2071,
        0x207F,
        0x2080,
        0x2081,
        0x2090,
        0x2091,
        0x209A,
        0x2100,
        0x2101,
        0x2102,
        0x2126,
        0x2129,
        0x212A,
        0x212B,
        0x2132,
        0x2150,
        0x2153,
        0x2154,
        0x2155,
        0x2159,
        0x215B,
        0x2160,
        0x2161,
        0x216B,
        0x2170,
        0x2171,
        0x217E,
        0x2183,
        0x2184,
        0x223F,
        0x2261,
        0x2262,
        0x2266,
        0x2267,
        0x226A,
        0x226B,
        0x2286,
        0x2460,
        0x24C4,
        0x24D0,
        0x2C7D,
        0x2C7E,
        0x3297,
        0x3299,
        0xFB00,
        0xFB01,
        0xFB02,
        0xFB03,
        0xFB04,
        0xFB05,
        0xFB06,
        0xFB13,
        0xFB14,
        0xFB15,
        0xFB16,
        0xFB17,
        0xFEFF,
        0xFF08,
        0xFF09,
        0xFF21,
        0xFF41,
        0xFF61,
        0xFF62,
        0xFDFA,
        0xFDF2,
    ]
    # NoBreak marks + whitespace + zero-width.
    a += [
        0x00A0,
        0x00AD,
        0x1680,
        0x2000,
        0x2002,
        0x2007,
        0x200B,
        0x202F,
        0x2060,
        0x3000,
        0x1ABE,
        0x1ABF,
    ]
    return a


def random_string(rng, alphabet):
    n = rng.randint(1, 40)
    out = []
    for _ in range(n):
        r = rng.random()
        if r < 0.12:
            # Combining cluster: base + 2..8 marks (stresses reordering).
            out.append(alphabet[rng.randrange(20)])
            out += [rng.choice(ALPH_MARKS) for _ in range(rng.randint(2, 8))]
        elif r < 0.22:
            # Hangul run: 2..5 jamo/syllables.
            out += [rng.choice(ALPH_HANGUL) for _ in range(rng.randint(2, 5))]
        else:
            out.append(rng.choice(alphabet))
    return "".join(chr(c) for c in out)


ALPH_MARKS = [
    0x0300,
    0x0301,
    0x0302,
    0x0303,
    0x0308,
    0x030A,
    0x0327,
    0x0338,
    0x0339,
    0x033A,
    0x05BC,
    0x05C3,
    0x064B,
    0x0652,
    0x093C,
    0x094B,
    0x0E31,
    0x0E34,
    0x0E35,
    0x0485,
    0x1ABF,
]
ALPH_HANGUL = list(range(0x1100, 0x11C3)) + [0xAC00 + 7 * i for i in range(30)]

FIXED = [
    "",
    "a",
    "café",
    "cafe\u0308",
    "\u0065\u0301",
    "é\u0300",
    "e\u0301\u0300",
    "e\u0300\u0301",
    "a\u05bc\u0302",  # composes across a lower-class blocking mark
    "\u0905\u093c\u094b",
    "\uac00",
    "\u1100\u1161",
    "\u1100\u1161\u11a8",
    "\u1100\u1161\u11a9",
    "\u1113\u1161",
    "\u1100\u1161\u1198",
    "\ud7a3",
    "a\u0338\u0300",  # canonical composition exclusion
    "a\u0300\u0338",
    "\u00e2\u0338",
    "\u00a8",  # NoBreak -> space + diaeresis under NFKC
    "\u1abf",  # NoBreak
    "\u00ad",  # empty compatibility decomposition
    "\u00b5",
    "\u2126",
    "\u2129",
    "\ufb00",
    "\ufb03",
    "\ufb06",
    "\u212a",
    "\u2460",
    "\u24c4",
    "\u24d0",
    "\u3297",
    "\u3299",
    "\uff21",
    "\uff41",
    "\uff61",
    "\u2150",
    "\u2153",
    "\u215b",
    "\u2080",
    "\u2090",
    "\u209a",
    "\u2261",
    "\u1e9e",
    "\u03cb",
    "\ufdfa",
    "\ufdf2",
    "\ufeff",
    "\u2000a\u2002b\u2007c",
    "\t\r\n a b ",
    "a\u00adb",
    "a\u2000b",
    "a" + "\u0300" * 25,  # long combining run (sort threshold)
    "a\u0300a\u0300b",
    "x\u05bc\u05bc\u05bc",
    "b\u094b\u093c",
]


def main():
    alphabet = build_alphabet()
    rng = random.Random(SEED)
    cases = {}

    def add(text):
        if text in cases:
            return
        cases[text] = {
            "in": text,
            "nfc": unicodedata.normalize("NFC", text),
            "nfkc": unicodedata.normalize("NFKC", text),
            "nfd": unicodedata.normalize("NFD", text),
        }

    for text in FIXED:
        add(text)
    for _ in range(N_RANDOM):
        add(random_string(rng, alphabet))
    # Real-world strings from the committed Qwen corpus fixture.
    corpus = FIX_DIR / "hf_qwen3.8-27b_corpus.json"
    if corpus.exists():
        data = json.loads(corpus.read_text(encoding="utf-8"))
        for case in data.get("cases", []):
            add(case["text"])

    out = [{"in": t, **v} for t, v in sorted(cases.items())]
    with open(FIX_DIR / "unicode_norm_cases.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=True, indent=1)
    n_changed = sum(1 for v in cases.values() if v["nfc"] != v["in"])
    n_nfkc = sum(1 for v in cases.values() if v["nfkc"] != v["nfc"])
    n_nfd = sum(1 for v in cases.values() if v["nfd"] != v["in"])
    print(
        f"cases: {len(out)}  (nfc changed: {n_changed}, "
        f"nfkc != nfc: {n_nfkc}, nfd changed: {n_nfd})"
    )
    if n_changed < 100 or n_nfkc < 50:
        raise SystemExit("fixture lacks normalization coverage")


if __name__ == "__main__":
    main()
