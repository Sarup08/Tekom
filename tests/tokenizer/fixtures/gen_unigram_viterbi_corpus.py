#!/usr/bin/env python3
"""Generate the Unigram-Viterbi corpus (B9, item 3).

Four synthetic HF `type:"Unigram"` tokenizers (Python `tokenizers` 0.22.2
oracle) plus the real t5-base file (reference/oracle/t5.json, gitignored,
test self-skips without it):

  uv_a: scored vocab, NO pre-tokenizer (whole text = one piece), NO decoder
        (decode = join " "), byte_fallback=false, added tokens "!!" (special)
        and "xyz" (not) -> exercises Viterbi score-vs-split, the strict->
        tie-break, fused UNK, and the 0.22.2 pre-encode added-token scan.
  uv_b: Metaspace pre-tokenizer + Metaspace decoder, byte_fallback=TRUE with
        the full 256 <0xXX> byte tokens -> exercises both new pre-tokenizer
        stages, the metaspace decoder, and <0xXX> byte fallback on fused UNK.
  uv_c: hand-written MAP-form vocab {token: 0} (the tokenizers wheel rejects
        this; tekom accepts it leniently with zero scores). Expected ids/decode
        are computed with the wheel on an EQUIVALENT pairs model built in
        sorted-key order (tekm's JSON object is a std::map -> sorted ids).

Each corpus file: {"model": name, "cases": [{text, ids, decode,
decode_skip_special}]} — decode is generated with explicit skip_special_tokens
False and True (the Python binding's default is True!).

Regenerate: /opt/anaconda3/bin/python3 tests/tokenizer/fixtures/gen_unigram_viterbi_corpus.py
"""

import json
import sys
from pathlib import Path

try:
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, AddedToken
except ImportError as e:  # pragma: no cover
    print(f"error: tokenizers not available: {e}", file=sys.stderr)
    sys.exit(1)

FIX_DIR = Path(__file__).resolve().parent
T5_CANDIDATES = [FIX_DIR.parent.parent.parent / "reference" / "oracle" / "t5.json"]


# ---------------------------------------------------------------- uv_a
VOCAB_A = [
    ("<unk>", -10.0),   # 0  min_score
    ("a", 0.5),         # 1
    ("b", 0.5),         # 2
    ("ab", 1.0),        # 3  ties a+b (1.0); strict -> : first (shortest) wins
    ("c", 0.9),         # 4
    ("abc", 2.5),       # 5  beats ab+c (1.9)
    ("d", 0.4),         # 6
    ("abcd", 2.0),      # 7  loses to abc+d (2.9)
    ("x", 0.2),         # 8
    ("y", 0.25),        # 9
    ("xy", 0.3),        # 10 loses to x+y (0.45)
]
TEXTS_A = [
    "",            # empty
    "ab",          # tie: whole "ab" wins over a+b
    "abc",         # abc beats ab+c
    "abcd",        # abc+d beats abcd
    "ababcd",      # ab + abc + d
    "xyxy",        # (x+y) twice: xy loses to x+y
    "xxyy",        # 4 singles
    "azbz",        # a, UNK(z), b, UNK(z): non-adjacent UNKs stay separate
    "zz",          # fused UNK "zz" -> one unk id
    "azz",         # a + fused "zz"
    "héllo",       # all OOV -> one fused UNK string
    "azb",         # a, UNK(z), b
    "!!",          # added special, alone
    "a!!",         # a then added
    "!!ab",        # added then ab
    "ab!!",        # ab then added
    "xyz",         # added non-special, whole text
    "xxyzx",       # x, added "xyz", x
    "!!xyz",       # two added in a row
    "xy!!",        # x+y gap then added
    "a!!b!!",      # a, added, b, added
]


def build_a():
    m = models.Unigram(VOCAB_A, unk_id=0, byte_fallback=False)
    t = Tokenizer(m)
    t.add_tokens([AddedToken("!!", id=50, special=True),
                  AddedToken("xyz", id=51, special=False)])
    return t


# ---------------------------------------------------------------- uv_b
BYTE_SCORE = -5.0
VOCAB_B = [
    ("<unk>", -10.0),   # 0
    ("\u2581", -1.0),   # 1  the metaspace delimiter
    ("\u2581hello", 0.5),
    ("\u2581world", 0.3),
    ("hello", 0.2),
    ("world", 0.2),
    ("a", 0.1),
    ("b", 0.1),
    ("c", 0.1),
] + [(f"<0x{b:02X}>", BYTE_SCORE) for b in range(256)]
TEXTS_B = [
    "",            # empty
    "hello",       # whole word
    "hello world", # two words
    "  hello  ",   # leading/trailing ws -> bare delimiter pieces
    "a",           # delimiter + single
    "héllo",       # OOV run -> 6-byte <0xXX> fallback (é = C3 A9)
    "\u2603",      # snowman -> 4-byte fallback
    "\u2603\u2603",# fused two OOV chars -> 8-byte fallback
    "hello\u2603", # word + OOV char
    "a b c",       # three one-char words
    "a  b",        # internal double ws -> bare delimiter piece
]


# ---------------------------------------------------------------- uv_d
# The real t5 pre-tokenizer shape — Sequence[WhitespaceSplit, Metaspace] +
# Metaspace decoder — minus the Precompiled normalizer (which tekm does not
# support yet, so the real t5 file itself cannot be loaded; see the t5 note
# in the test).
VOCAB_D = [
    ("<unk>", -10.0),   # 0
    ("\u2581", -1.0),  # 1
    ("\u2581hi", 0.5),
    ("\u2581there", 0.3),
    ("hi", 0.2),
    ("there", 0.1),
    ("!", 0.1),
]
TEXTS_D = [
    "",         # empty
    "hi",       # whole word
    "hi there", # two words
    "hi  there",# internal double ws -> bare delimiter piece
    "hi!",      # punctuation glued to the word
    "there hi!",# reversed + punctuation
    "  hi  ",   # leading/trailing ws
    "a hi",     # OOV char before the word
]


def build_d():
    m = models.Unigram(VOCAB_D, unk_id=0, byte_fallback=False)
    t = Tokenizer(m)
    t.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.WhitespaceSplit(),
        pre_tokenizers.Metaspace(replacement="\u2581", prepend_scheme="always",
                                 split=True),
    ])
    t.decoder = decoders.Metaspace(replacement="\u2581",
                                   prepend_scheme="always", split=True)
    return t


def build_b():
    m = models.Unigram(VOCAB_B, unk_id=0, byte_fallback=True)
    t = Tokenizer(m)
    t.pre_tokenizer = pre_tokenizers.Metaspace(replacement="\u2581",
                                               prepend_scheme="always",
                                               split=True)
    t.decoder = decoders.Metaspace(replacement="\u2581",
                                   prepend_scheme="always",
                                   split=True)
    return t


# ---------------------------------------------------------------- uv_c
# Map-form vocab (tekom-lenient). Sorted key order == tekm id order.
UV_C_TOKENS = ["<unk>", "ab", "abc", "c", "x"]
UV_C_MAP = {t: 0 for t in UV_C_TOKENS}
TEXTS_C = [
    "",      # empty
    "abc",   # all-zero tie: "abc" (first found) beats a? no a... abc wins
    "ab",    # ab
    "c",     # c
    "x",     # x
    "ac",    # UNK(a) + c
    "abx",   # ab + x
    "abcx",  # abc + x
]


def build_c_equivalent():
    # Wheel-rejectable map form == pairs model with zero scores in the same
    # (sorted) id order.
    m = models.Unigram([(t, 0.0) for t in sorted(UV_C_TOKENS)], unk_id=0,
                       byte_fallback=False)
    return Tokenizer(m)


def corpus(t, texts):
    cases = []
    for s in texts:
        enc = t.encode(s)
        cases.append({
            "text": s,
            "ids": list(enc.ids),
            "decode": t.decode(enc.ids, skip_special_tokens=False),
            "decode_skip_special": t.decode(enc.ids, skip_special_tokens=True),
        })
    return cases


def main():
    # sanity: the wheel must actually see the byte tokens (guards the
    # f-string spelling — B8 bit us with a dropped ">")
    tb = build_b()
    for probe in ("<0x48>", "<0x00>", "<0xFF>", "<0xC3>"):
        assert tb.token_to_id(probe) is not None, f"byte token missing: {probe}"

    jobs = [
        ("uv_a", build_a(), TEXTS_A, True),
        ("uv_b", build_b(), TEXTS_B, True),
        ("uv_c", build_c_equivalent(), TEXTS_C, False),  # no tok file (map form)
        ("uv_d", build_d(), TEXTS_D, True),
    ]
    for name, tok, texts, write_tok in jobs:
        cases = corpus(tok, texts)
        if write_tok:
            (FIX_DIR / f"{name}_tok.json").write_text(tok.to_str(), encoding="utf-8")
        (FIX_DIR / f"{name}_corpus.json").write_text(
            json.dumps({"model": name, "cases": cases}, ensure_ascii=False,
                       indent=1),
            encoding="utf-8")
        print(f"wrote {name}: {len(cases)} cases")

    # uv_c map-form tokenizer file (tekom only — the wheel rejects it)
    (FIX_DIR / "uv_c_tok.json").write_text(json.dumps({
        "version": "1.0",
        "model": {"type": "Unigram", "vocab": UV_C_MAP,
                  "unk_id": 0, "byte_fallback": False},
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote uv_c_tok.json (map-form, tekom-lenient)")

    # t5 (real file, gitignored): corpus only; test self-skips without it
    t5_path = None
    import os
    env = os.environ.get("HF_TOKENIZER_T5")
    if env:
        t5_path = Path(env)
    else:
        for cand in T5_CANDIDATES:
            if cand.exists():
                t5_path = cand
                break
    t5_texts = [
        "", "hello world", "Hello, world!", "the quick brown fox",
        "123 456", "a b c", "héllo", "\u65e5\u672c\u8a9e",
        "\u65e5\u672c\u8a9e test", "emoji \U0001F680 go",
        "multi   spaces", "tab\there", "newline\nsplit",
        "  leading and trailing  ", "O'K? (punct)", "a</s>b",
    ]
    if t5_path and t5_path.exists():
        t = Tokenizer.from_file(str(t5_path))
        cases = corpus(t, t5_texts)
        (FIX_DIR / "t5_corpus.json").write_text(
            json.dumps({"model": "t5", "cases": cases}, ensure_ascii=False,
                       indent=1),
            encoding="utf-8")
        print(f"wrote t5: {len(cases)} cases (from {t5_path})")
    else:
        print("t5: skipped (reference/oracle/t5.json absent)")


if __name__ == "__main__":
    main()
