#!/usr/bin/env python3
"""Generate the SentencePiece BPE .model fixtures (B8, item 2).

Two SPM BPE models trained on the same deterministic corpus
(sentencepiece 0.2.2 wheel, num_threads=1 -> deterministic BPE):
  spm_model_a.model: byte_fallback=False (OOV char -> <unk>, fused)
  spm_model_b.model: byte_fallback=True  (OOV char -> <0xXX> byte pieces)
Both use the default nmt_nfkc normalizer, pad_id=0 unk_id=1 bos_id=2
eos_id=3, and user_defined_symbols=["super","token"] to exercise the
frozen initial-split prefix match.

Each corpus file: {cases: [{text, ids, decode}],
                   decode_cases: [{ids, decode}]}
where ids = sp.EncodeAsIds(text) and decode = sp.Decode(ids) — the oracle
is the SPM wheel itself. The case texts cover the nmt_nfkc edges:
whitespace classes (TAB/LF/CR/NBSP/ZWSP/ZWNJ), dropped controls
(0x01/0x0B/0x7F), kept ZWJ, NFKC composition (e+0301, ligatures, soft
hyphen), the FULLWIDTH TILDE exclusion, OOV CJK/emoji/upper/punct,
empty and all-whitespace inputs, and the user-defined frozen pieces.

Regenerate:
  reference/oracle-venv/bin/python3 tests/tokenizer/fixtures/gen_spm_corpus.py
"""

import json
import re
import sys
from pathlib import Path

try:
    import sentencepiece as spm
except ImportError as e:  # pragma: no cover
    print(f"error: sentencepiece not available: {e}", file=sys.stderr)
    sys.exit(1)

FIX_DIR = Path(__file__).resolve().parent

WORDS = (
    "hello world code friend the of a b ab abc abcd "
    "aabb aabbcc aabbaabb xyz xy x y z "
    "foo foobar bar baz qux quux "
    "alpha beta gamma delta epsilon "
    "super superstar star "
    "token tokenized tokenizer "
    "programming language model train predict "
    "inference embedding vector matrix tensor "
    "gradient descent optimizer learning rate batch epoch "
    "forty two answer life universe meaning "
    "open sesame sesame "
    "0 1 2 3 42 123 456 007 1234"
).split()


def build_corpus():
    lines = []
    for i in range(60):
        words = [WORDS[(i + j) % len(WORDS)] for j in (0, 7, 13, 3)]
        lines.append(" ".join(words))
    return lines


def train(name, byte_fallback, vocab_size=400):
    prefix = str(FIX_DIR / f"spm_model_{name}")
    kwargs = dict(
        sentence_iterator=iter(build_corpus()),
        model_prefix=prefix,
        model_type="bpe",
        character_coverage=1.0,
        pad_id=0,
        unk_id=1,
        bos_id=2,
        eos_id=3,
        user_defined_symbols=["super", "token"],
        byte_fallback=byte_fallback,
        num_threads=1,
    )
    try:
        spm.SentencePieceTrainer.train(vocab_size=vocab_size, **kwargs)
    except RuntimeError as e:
        # "Vocabulary size too high (N). Please set it to a value <= M"
        m = re.search(r"value <= (\d+)", str(e))
        if not m:
            raise
        kwargs["vocab_size"] = int(m.group(1))
        spm.SentencePieceTrainer.train(**kwargs)
    # keep only the .model binary in the repo
    for ext in (".vocab", ".proto"):
        p = Path(prefix + ext)
        if p.exists():
            p.unlink()


CASES = [
    "hello world",
    "hello hello world",
    "  leading spaces",
    "trailing spaces   ",
    "a   b",
    "a  b  c",
    "tab\there",
    "line\nbreak",
    "cr\rnext",
    "mix\ttab\nnl\rcr",
    "x\u00a0y",
    "x\u0009y\u000az",
    "x\u000by",
    "x\u0001y",
    "x\u007fy",
    "x\u200by",
    "x\u200cy",
    "x\u200dy",
    "x\u00ady",
    "x\uff5ey",
    "x~y",
    "cafe",
    "caf\u00e9",
    "cafe\u0301",
    "a\u0308",
    "\ufb01le",
    "file",
    "\u4f60\u597d",
    "x\U0001f44b",
    "a\rb\nc",
    "",
    "   ",
    "  \t  \n ",
    "hello  hello   world",
    "superstar",
    "super token",
    "tokenized",
    "aabbccdd",
    "123 456",
    "x1y2z3",
    "Hello, world!",
    "MiXeD CaSe",
    "superstar tokenized",
]


def make_corpus(sp, name, byte_fallback):
    cases = []
    for text in CASES:
        ids = sp.EncodeAsIds(text)
        cases.append({"text": text, "ids": ids, "decode": sp.Decode(ids)})
    decode_cases = [
        {"ids": [2, 3, 0], "decode": ""},  # control-only
        {"ids": [0, 2, 3], "decode": ""},  # control-only, other order
        {"ids": [1], "decode": " \u2047 "},  # lone <unk> surface
        {"ids": [0, 2, 1, 3], "decode": " \u2047 "},
        {"ids": [], "decode": ""},
    ]
    if byte_fallback:
        bid = lambda b: sp.PieceToId(f"<0x{b:02X}>")
        decode_cases += [
            {"ids": [bid(0x48), bid(0x69)], "decode": "Hi"},
            {
                "ids": [bid(0xF0), bid(0x9F), bid(0x91), bid(0x8B)],
                "decode": "\U0001f44b",
            },
            {"ids": [bid(0x41), bid(0xFF), bid(0x42)], "decode": "A\ufffdB"},
            {"ids": [2, bid(0x48), 3, bid(0x69)], "decode": "Hi"},
            {"ids": [bid(0x48), bid(0x69), 1], "decode": "Hi \u2047 "},
        ]
    out = {"cases": cases, "decode_cases": decode_cases}
    (FIX_DIR / f"spm_corpus_{name}.json").write_text(
        json.dumps(out, ensure_ascii=True, indent=1) + "\n",
        encoding="utf-8",
    )
    print(
        f"wrote spm_corpus_{name}.json: {len(cases)} cases, "
        f"{len(decode_cases)} decode_cases"
    )


def main():
    for name, bf in (("a", False), ("b", True)):
        train(name, bf)
        sp = spm.SentencePieceProcessor()
        sp.Load(str(FIX_DIR / f"spm_model_{name}.model"))
        print(f"model {name}: pieces={sp.GetPieceSize()}")
        make_corpus(sp, name, bf)


if __name__ == "__main__":
    main()
