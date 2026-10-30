#!/usr/bin/env python3
"""Generate the tiktoken BPE corpus (B10, item 1).

Builds HF `type:"BPE"` + `byte_fallback:false` tokenizers (the shape real
tiktoken HF files have — qwen35.json is exactly this) for the two OpenAI
encodings, from the .tiktoken vocab files, and checks them against python
`tiktoken` (the engine the files were trained with):

  tk_a: cl100k_base  (pattern + ENDOFTEXT special, from
        tiktoken_ext/openai_public.py; vocab from cl100k_base.tiktoken)
  tk_b: o200k_base   (pattern + ENDOFTEXT/ENDOFPROMPT specials; vocab
        from o200k_base.tiktoken)

Representation (pinned, see .plan.md B10): the .tiktoken pieces are RAW
UTF-8 bytes; the ByteLevel pre-tokenizer stage byte-encodes the text with
the GPT-2 bytes_char table, so the model vocab is written in byte-char form
(byte b -> chr(bytes_char[b])). merges = the (l, r) -> l+r splits, ordered
by the merged piece's tiktoken rank (equivalent to tiktoken's rank-BPE: a
pair merges iff its concatenation is in the vocab, priority = rank of the
concatenation).

The committed vocab is the REACHABLE CLOSURE over the corpus texts (base
bytes of the texts + every piece whose two sides are already in the set),
so the encodings are identical to the full encodings' for these texts at a
fraction of the size (the full files are 6-13 MB; the closure keeps the
real rank order and merge structure). Regenerating with more texts keeps
consistency automatically.

NOTE: the tiktoken special tokens are built with chr(60)/chr(62) because
the file-write tooling mangles their angle-bracket literals.

Each corpus file: {"model": name, "cases": [{text, ids, decode,
decode_skip_special}]} — ids from tiktoken's encode; decode generated
wheel-faithfully (added-token ids by content — see decode_ids) with
skip_special False and True (tiktoken's decode has no skip flag; True =
filter the special ids first, which the 0.22.2 wheel does too).

Regenerate: reference/oracle-venv/bin/python3 tests/tokenizer/fixtures/gen_tiktoken_corpus.py
"""

import base64
import json
import sys
from pathlib import Path

try:
    import tiktoken
except ImportError as e:  # pragma: no cover
    print(f"error: tiktoken not available: {e}", file=sys.stderr)
    sys.exit(1)

FIX_DIR = Path(__file__).resolve().parent
ORACLE_DIR = FIX_DIR.parent.parent.parent / "reference" / "oracle"

# tiktoken_ext/openai_public.py special tokens (angle brackets via chr() —
# the write tooling mangles the raw literals).
L = chr(60)
R = chr(62)
ENDOFTEXT = L + "/s /" + R
ENDOFPROMPT = L + "|" + "endofprompt" + "|" + R

# GPT-2 bytes_char table (tokenizers v0.22.2 pre_tokenizers/byte_level.rs):
# '!'..'~', 0xA1..0xAC, 0xAE..0xFF are identity; the other 68 bytes map to
# U+0100..U+0143 in ascending byte order (space 0x20 -> U+0120).
_IDENTITY = set(range(0x21, 0x7F)) | set(range(0xA1, 0xAD)) | set(range(0xAE, 0x100))
_TABLE = {}
_n = 0
for _b in range(256):
    if _b in _IDENTITY:
        _TABLE[_b] = _b
    else:
        _TABLE[_b] = 256 + _n
        _n += 1


def to_byte_chars(raw: bytes) -> str:
    return "".join(chr(_TABLE[b]) for b in raw)


# tiktoken_ext/openai_public.py (pinned; the A3 plan note had a typo here —
# cl100k uses a scoped (?i:...) group, not an `i:` inside the alternation).
CL100K_PATTERN = (
    r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}++|\p{N}{1,3}+|"""
    r""" ?[^\s\p{L}\p{N}]++[\r\n]*+|\s++$|\s*[\r\n]|\s+(?!\S)|\s"""
)
O200K_PATTERN = "|".join(
    [
        r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*"""
        r"""[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
        r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+"""
        r"""[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
        r"""\p{N}{1,3}""",
        r""" ?[^\s\p{L}\p{N}]+[\r\n/]*""",
        r"""\s*[\r\n]+""",
        r"""\s+(?!\S)""",
        r"""\s+""",
    ]
)


def load_tiktoken(path: Path):
    """raw bytes -> rank (rank == token id)."""
    ranks = {}
    for line in path.read_text().splitlines():
        if not line:
            continue
        b64, rank = line.rsplit(" ", 1)
        ranks[base64.b64decode(b64)] = int(rank)
    return ranks


def closure(ranks, texts):
    """Pieces reachable from the texts' bytes via valid merges (both sides
    in the full vocab). The reduced model encodes these texts identically
    to the full model: every merge the full model can apply while encoding
    them involves pieces in the closure, at the same ranks."""
    base = set()
    for s in texts:
        for b in set(s.encode("utf-8")):
            base.add(bytes([b]))
    edges = {}  # side bytes -> [(other side, merged piece)]
    for p in ranks:
        if len(p) < 2:
            continue
        for k in range(1, len(p)):
            l, r = p[:k], p[k:]
            if l in ranks and r in ranks:
                edges.setdefault(l, []).append((r, p))
                edges.setdefault(r, []).append((l, p))
    in_set = set(base)
    frontier = list(base)
    while frontier:
        x = frontier.pop()
        for y, p in edges.get(x, ()):
            if y in in_set and p not in in_set:
                in_set.add(p)
                frontier.append(p)
    return in_set


def build(name, path, pattern, specials, texts):
    ranks = load_tiktoken(path)
    enc = tiktoken.Encoding(
        name=name,
        pat_str=pattern,
        mergeable_ranks=ranks,
        special_tokens=dict(specials),
    )

    # HF JSON: byte-char vocab (base pieces + specials; all ASCII specials
    # are identical in byte-char form), merges by the merged piece's rank.
    kept = closure(ranks, texts)
    vocab = {to_byte_chars(p): r for p, r in ranks.items() if p in kept}
    for t, i in specials.items():
        vocab[t] = i
    merges = []
    for piece, r in ranks.items():
        if piece not in kept or len(piece) < 2:
            continue
        for k in range(1, len(piece)):
            l, rt = piece[:k], piece[k:]
            if l in kept and rt in kept:
                merges.append((r, to_byte_chars(l), to_byte_chars(rt)))
    merges.sort(key=lambda m: m[0])  # stable: input order breaks ties

    tok = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {
                "id": i,
                "content": t,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            }
            for t, i in specials.items()
        ],
        "normalizer": None,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": pattern},
                    "behavior": "Isolated",
                    "invert": False,
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": False,
                    "trim_offsets": False,
                    "use_regex": False,
                },
            ],
        },
        "post_processor": None,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": False,
            "use_regex": False,
        },
        "model": {
            "type": "BPE",
            "dropout": 0.0,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": [[l, r] for _, l, r in merges],
        },
    }
    (FIX_DIR / f"{name}_tok.json").write_text(
        json.dumps(tok, ensure_ascii=False), encoding="utf-8"
    )

    def decode_ids(ids_):
        # Decode wheel-faithfully. Two pinned divergences from plain
        # tiktoken decode:
        #  - whole RUNS of non-special ids go through enc.decode (it
        #    concatenates the rank bytes before the lossy UTF-8 step,
        #    exactly like the wheel's ByteLevel decoder). Per-id decode
        #    would corrupt multi-byte UTF-8 fragment tokens (cl100k splits
        #    e.g. U+8A9E into id 45918 = b'\xe8\xaa' + id 252 = b'\x9e').
        #  - special ids decode to their added-token CONTENT (the wheel's
        #    added_vocabulary override); tiktoken would instead emit the
        #    rank bytes when the special id also has a regular rank
        #    (cl100k: 50256 is also the rank of b'parable').
        out = []
        run = []
        for i in ids_:
            if i in special_ids:
                if run:
                    out.append(enc.decode(run))
                    run = []
                out.append(specials_inv[i])
            else:
                run.append(i)
        if run:
            out.append(enc.decode(run))
        return "".join(out)

    special_ids = set(specials.values())
    specials_inv = {i: t for t, i in specials.items()}
    cases = []
    for s in texts:
        # allowed_special="all": HF matches added tokens on encode (pinned
        # 0.22.2 pipeline); tiktoken requires the opt-in for that.
        ids = enc.encode(s, allowed_special="all")
        cases.append(
            {
                "text": s,
                "ids": ids,
                "decode": decode_ids(ids),
                "decode_skip_special": decode_ids(
                    [i for i in ids if i not in special_ids]
                ),
            }
        )
    (FIX_DIR / f"{name}_corpus.json").write_text(
        json.dumps({"model": name, "cases": cases}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    print(f"wrote {name}: {len(cases)} cases, vocab {len(vocab)}, merges {len(merges)}")


TEXTS = [
    "",
    "hello",
    "hello world",
    "  leading and trailing  ",
    "Don't stop",
    "don't",
    "I'll be there",
    "the quick brown fox jumps over the lazy dog",
    "123 456 789",
    "1234567",
    "a b c",
    "multi   spaces",
    "tab\there",
    "newline\nsplit",
    "crlf\r\nend",
    "  !",
    "!!",
    "quote 'single' and \"double\"",
    "héllo wörld",
    "café résumé naïve",
    "日本語テキスト",
    "한국어",
    "русский текст",
    "中文文本测试",
    "mixed 中文 and English 🎉",
    "emoji 😀🚀 go",
    "symbols: .,;:!?()[]{}@#$%^&*",
    "code: if (x < 10) { return x; }",
    "URL: https://example.com/path?q=1",
    "math: a^2 + b^2 = c^2",
    "camelCase and snake_case and kebab-case",
    "longwordunbrokenword longwordunbrokenword",
    "a" + ENDOFTEXT + "b",
    ENDOFTEXT,
    "x" + ENDOFTEXT + "y",
    "x" + ENDOFPROMPT + "y",
]


def main():
    cl100k = ORACLE_DIR / "cl100k_base.tiktoken"
    o200k = ORACLE_DIR / "o200k_base.tiktoken"
    if not (cl100k.exists() and o200k.exists()):
        print(f"skipped: .tiktoken files absent in {ORACLE_DIR}", file=sys.stderr)
        sys.exit(1)
    build("tk_a", cl100k, CL100K_PATTERN, {ENDOFTEXT: 50256}, TEXTS)
    build("tk_b", o200k, O200K_PATTERN, {ENDOFTEXT: 199999, ENDOFPROMPT: 200018}, TEXTS)


if __name__ == "__main__":
    main()
