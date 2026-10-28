#!/usr/bin/env python3
"""Generate the added-token boundary-flag corpus (B4, item 7).

Builds a BYTE-LEVEL BPE oracle tokenizer that matches tekom's engine:
  - base vocab = the full GPT-2 byte alphabet (ids = byte values 0..255),
    so every byte-encoded gap char is a standalone token (empty merges);
  - pre_tokenizer = ByteLevel(add_prefix_space=False, use_regex=False) so
    only byte-encoding applies (no GPT-2 regex interference);
  - added tokens = RAW content (matched before byte-encoding) with every
    single_word / lstrip / rstrip combo, specials, a prefix-pair discard
    edge and whitespace-run lstrip/rstrip.

Encodes a targeted grid with the Python `tokenizers` 0.22.2 oracle and
writes both committed fixtures:
  b4_flags_tok.json    the synthetic tokenizer.json (fixture under test)
  b4_flags_corpus.json {text, ids, decode, decode_skip_special} per case

Regenerate: /opt/anaconda3/bin/python3 tests/tokenizer/fixtures/gen_b4_flags_corpus.py
"""

import json
import sys
from pathlib import Path

try:
    from tokenizers import Tokenizer, models, pre_tokenizers, AddedToken, decoders
except ImportError as e:  # pragma: no cover
    print(f"error: tokenizers not available: {e}", file=sys.stderr)
    sys.exit(1)

FIX_DIR = Path(__file__).resolve().parent


def bytes_to_unicode():
    """GPT-2 byte->unicode table (identical to tekom byte_table())."""
    b2u = {}
    for b in (
        list(range(0x21, 0x7F + 1))
        + list(range(0xA1, 0xAC + 1))
        + list(range(0xAE, 0xFF + 1))
    ):
        b2u[b] = chr(b)
    n = 0
    for b in range(0x100):
        if b not in b2u:
            b2u[b] = chr(0x100 + n)
            n += 1
    return b2u


B2U = bytes_to_unicode()


def byte_encode(s):
    return "".join(B2U[byte] for ch in s for byte in ch.encode("utf-8"))


# Full byte alphabet as the base vocab; id = byte value (clean + unique).
vocab = {B2U[b]: b for b in range(256)}

model = models.BPE(
    vocab=vocab,
    merges=[],
    dropout=None,
    continuing_subword_prefix="",
    end_of_word_suffix="",
    fuse_unk=False,
    unk_token=None,
)

tok = Tokenizer(model)
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
# Real GPT-2-style tokenizers carry a ByteLevel decoder; without one the
# oracle decode space-joins raw token strings (no byte mapping), which a
# byte-level engine cannot reproduce.
tok.decoder = decoders.ByteLevel()


def add(
    content,
    single_word=False,
    lstrip=False,
    rstrip=False,
    special=False,
    normalized=False,
):
    tok.add_tokens(
        [
            AddedToken(
                content,
                single_word=single_word,
                lstrip=lstrip,
                rstrip=rstrip,
                special=special,
                normalized=normalized,
            )
        ]
    )


# --- flag coverage (raw content, matched pre byte-encoding) ---
add("foo")  # plain
add("bar", single_word=True)  # single_word
add("baz", lstrip=True)  # lstrip
add("qux", rstrip=True)  # rstrip
add("wiz", single_word=True, lstrip=True)
add("wow", single_word=True, rstrip=True)
add("zap", lstrip=True, rstrip=True)
add("pop", single_word=True, lstrip=True, rstrip=True)
add("<sp>", special=True)  # special, no flags
add("sws", special=True, single_word=True)  # special + single_word
add("f o", single_word=True)  # prefix pair: shorter
add("f o!", single_word=True)  # prefix pair: longer (discard edge)
add("o!x", single_word=True)  # starts inside "f o!" (jump check)
add("run", rstrip=True)  # rstrip over a whitespace RUN
add("nls", lstrip=True)  # lstrip over newline

# Grid over raw text. Whitespace = space/tab/NBSP/newline; \w = letters,
# digits, underscore (incl. unicode letters).
CASES = [
    # single_word: \w on either side discards
    "bar",
    "abar",
    "barb",
    "abar b",
    "bar1",
    "1bar",
    "bar_",
    "_bar",
    "b\u00e9ar",
    "bar,",
    ",bar",
    "bar \u00a0",
    "\u00a0bar",
    "bar\t",
    # lstrip / rstrip over whitespace runs (space, tab, NBSP, newline)
    " baz",
    "baz ",
    "  baz",
    "baz   ",
    "a  baz  b",
    "baz\t",
    "\tbaz",
    " qux",
    "qux ",
    "a qux  b",
    "\u00a0baz",
    "baz\u00a0",
    "\nbaz",
    "baz\n",
    "qux\n",
    "qux\u00a0",
    "nls",
    " nl s",
    "a nls b",
    # lstrip clamped to previous match end
    "baz baz",
    "baz  baz",
    # combined flags (single_word checks the content boundary, not the
    # lstrip/rstrip-extended span)
    "wiz",
    "awiz",
    "wizb",
    "a wiz b",
    "wow b",
    "a wow",
    " wow ",
    " zap ",
    "azapbz",
    "a zap b",
    " pop ",
    "apopb",
    "a pop  b",
    # prefix-pair discard edge: longest "f o!" discarded -> scan jumps past
    # it; "o!x" starting inside the discarded match must NOT fire
    "f o",
    "f o!",
    "f o!x",
    "f o! x",
    "f o x",
    "xf o",
    "f o!x o!x",
    "f o! o!x",
    # rstrip run (mixed space/tab/NBSP)
    "run   x",
    "run\t\t x",
    "run\u00a0 y",
    # specials
    "a <sp> b",
    "sws",
    "asws",
    "a sws b",
    # plain
    "a foo b",
    "afoob",
]


def main():
    cases = []
    for s in CASES:
        e = tok.encode(s, add_special_tokens=False)
        cases.append(
            {
                "text": s,
                "ids": e.ids,
                "decode": tok.decode(e.ids, skip_special_tokens=False),
                "decode_skip_special": tok.decode(e.ids, skip_special_tokens=True),
            }
        )
    with open(FIX_DIR / "b4_flags_tok.json", "w", encoding="utf-8") as f:
        f.write(tok.to_str())
    with open(FIX_DIR / "b4_flags_corpus.json", "w", encoding="utf-8") as f:
        json.dump(
            {"model": "b4-flags-synthetic", "cases": cases},
            f,
            ensure_ascii=True,
            indent=2,
        )
    print(f"b4-flags: {len(cases)} cases + tokenizer -> {FIX_DIR}")


if __name__ == "__main__":
    main()
