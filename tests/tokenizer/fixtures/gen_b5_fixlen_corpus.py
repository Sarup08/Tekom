#!/usr/bin/env python3
"""Generate the FixedLength (CLM) pre-tokenizer corpus (B5, item 5).

Three oracle BPE tokenizers share the byte-level base vocab (full GPT-2
byte alphabet, ids = byte values 0..255, empty merges — fully predictable
BPE) and differ only in the pre_tokenizer:

  b5_fixlen_a: Sequence([ByteLevel(add_prefix_space=False, use_regex=False),
                         FixedLength(length=3)])   <- the CLM pattern
  b5_fixlen_b: Sequence([ByteLevel(add_prefix_space=True, use_regex=False),
                         FixedLength(length=3)])   <- prefix-space ORDER
  b5_fixlen_c: Sequence([ByteLevel(add_prefix_space=False, use_regex=False),
                         FixedLength()]) with the length key stripped from
                         the JSON so the engine's as_int(5) default is
                         exercised.

Pinned v0.22.2 fixed_length.rs: chunk into N unicode CHARS each; empty
input -> no splits; length 0 -> whole piece as one split.

Note: a BARE FixedLength (no ByteLevel stage) makes the oracle BPE model
skip byte-encoding, so chars absent from the (byte-encoded) vocab are
DROPPED — tekm's BPE core is always byte-level, so that combination is
not representable and is deliberately not covered.

Each corpus file has {text, ids, decode, decode_skip_special} per case,
encoded with the Python `tokenizers` 0.22.2 oracle.

Regenerate: /opt/anaconda3/bin/python3 tests/tokenizer/fixtures/gen_b5_fixlen_corpus.py
"""

import json
import sys
from pathlib import Path

try:
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders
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


def make_tok(pre):
    vocab = {B2U[b]: b for b in range(256)}
    t = Tokenizer(
        models.BPE(
            vocab=vocab,
            merges=[],
            dropout=None,
            continuing_subword_prefix="",
            end_of_word_suffix="",
            fuse_unk=False,
            unk_token=None,
        )
    )
    t.pre_tokenizer = pre
    # Byte-level engine needs a ByteLevel decoder (same reason as B4).
    t.decoder = decoders.ByteLevel()
    return t


tok_a = make_tok(
    pre_tokenizers.Sequence(
        [
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
            pre_tokenizers.FixedLength(length=3),
        ]
    )
)
tok_b = make_tok(
    pre_tokenizers.Sequence(
        [
            pre_tokenizers.ByteLevel(add_prefix_space=True, use_regex=False),
            pre_tokenizers.FixedLength(length=3),
        ]
    )
)
tok_c = make_tok(
    pre_tokenizers.Sequence(
        [
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
            pre_tokenizers.FixedLength(),  # default length 5
        ]
    )
)

# Strip the explicit length key so the engine hits its as_int(5) default.
c_json = json.loads(tok_c.to_str())
c_json["pre_tokenizer"]["pretokenizers"][1].pop("length", None)
tok_c_str = json.dumps(c_json, ensure_ascii=False)

# Grid: chunk arithmetic (N-1, N, N+1, 2N+2), multibyte chars (2/3/4-byte),
# empty input, internal whitespace.
CASES = [
    "",
    "a",
    "abc",
    "abcd",
    "abcdefgh",
    "h\u00e9llo",  # 5 cps / 6 bytes
    "hello world",  # 11 chars -> 3/3/5 chunks for N=3; 5/5/1 for N=5
    "Hi \U0001f44b there",  # 4-byte emoji in the middle
    "\u4f60\u597d\u4e16\u754c\u597d",  # 5 x 3-byte CJK
    "a  b",
    "x\ty\nz",
    "\U0001f642\U0001f642\U0001f642\U0001f642\U0001f642",
]


def run(tok, tok_str, name):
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
    with open(FIX_DIR / f"b5_fixlen_{name}_tok.json", "w", encoding="utf-8") as f:
        f.write(tok_str)
    with open(FIX_DIR / f"b5_fixlen_{name}_corpus.json", "w", encoding="utf-8") as f:
        # ensure_ascii=True on purpose: escapes exercise the C++ parser.
        json.dump(
            {"model": f"b5-fixlen-{name}", "cases": cases},
            f,
            ensure_ascii=True,
            indent=2,
        )
    print(f"b5-fixlen {name}: {len(cases)} cases")


def main():
    run(tok_a, tok_a.to_str(), "a")
    run(tok_b, tok_b.to_str(), "b")
    run(tok_c, tok_c_str, "c")
    print(f"fixtures -> {FIX_DIR}")


if __name__ == "__main__":
    main()
