#!/usr/bin/env python3
"""Generate the BPE merge-loop corpus (B7, item 12).

Three synthetic byte-level BPE tokenizers (canonical 256-byte GPT-2 vocab,
ids = byte values; ByteLevel pre-tokenizer add_prefix_space=False
use_regex=False; ByteLevel decoder; no added tokens; ignore_merges=false)
whose merge sets stress the merge loop:

  b7_chain:  hand-built prefix chains — every merge extends one growing
             piece, so each step re-pushes both adjacent pairs.
  b7_random: 200 seeded-random unique merges over a 16-letter alphabet plus
             a seeded-random text grid (incl. long single-word runs) — many
             competing pairs, heavy lazy invalidation.
  b7_dups:   competing-pair set fed with a duplicate merges entry; the
             oracle keeps the LAST rank and dedupes on to_str (the engine's
             map build is last-wins too).

All merge RESULTS are added to the vocab (standard BPE invariant: final
pieces must be vocab-resident, else the oracle drops/unks them).

Each corpus file: {model, cases: [{text, ids, decode, decode_skip_special}]}
encoded with add_special_tokens=False via the `tokenizers` 0.22.2 oracle.

Regenerate:
  /opt/anaconda3/bin/python3 tests/tokenizer/fixtures/gen_b7_merge_corpus.py
Cross-check with a different merge/text seed (dev only, reference/ tools):
  B7_SEED=7 /opt/anaconda3/bin/python3 ... then rerun test_b7_merge
"""

import json
import os
import random
import sys
from pathlib import Path

try:
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders
except ImportError as e:  # pragma: no cover
    print(f"error: tokenizers not available: {e}", file=sys.stderr)
    sys.exit(1)

FIX_DIR = Path(__file__).resolve().parent
SEED = int(os.environ.get("B7_SEED", "1"))

ALPHA = "abcdefghijklmnop"


def bytes_to_unicode():
    """Canonical GPT-2 byte->unicode table (identical to tekom byte_table():
    0x7F joins the U+0100+ block; the block ends at U+0143)."""
    b2u = {}
    for b in (
        list(range(0x21, 0x7F))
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
BASE = {B2U[b]: b for b in range(256)}


def make_tok(merges):
    vocab = dict(BASE)
    next_id = 256
    for a, b in merges:
        if a + b not in vocab:
            vocab[a + b] = next_id
            next_id += 1
    t = Tokenizer(
        models.BPE(
            vocab=vocab,
            merges=[(a, b) for a, b in merges],
            dropout=None,
            continuing_subword_prefix="",
            end_of_word_suffix="",
            fuse_unk=False,
            unk_token=None,
        )
    )
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    t.decoder = decoders.ByteLevel()
    return t


def chain_merges():
    # Main chain: "a" + "bcdefghijklmnopqrstuv" -> "abcdefghijklmnopqrstuv"
    # (ranks 0-20): every merge extends one growing piece, so each step
    # re-pushes the right-adjacent pair.
    m = []
    left = "a"
    for c in "bcdefghijklmnopqrstuv":
        m.append((left, c))
        left += c
    # Decoy chain over "q..v" (ranks 21-25): pushed at init while q, r, ...
    # are adjacent, then invalidated as the main chain consumes q — never
    # fires on the full word, but does fire on "qrstuv" alone.
    left = "q"
    for c in "rstuv":
        m.append((left, c))
        left += c
    return m


def random_merges(rng):
    pairs = [(a, b) for a in ALPHA for b in ALPHA if a != b]
    rng.shuffle(pairs)
    return pairs[:200]


def chain_texts():
    word = "abcdefghijklmnop"
    word2 = "abcdefghijklmnopqrstuv"
    return [
        "",
        "a",
        "ab",
        "abc",
        "abcdefghijklmnop",
        "abcdefghijklmnopqrstuv",
        "q" + word,  # chain starts mid-piece (origin != 0)
        word + "q",  # unmergeable tail
        word * 2,  # two independent deep chains, one piece
        word2 * 2,
        "qrstuv",  # decoy chain fires on its own
        "qrstuv" + word,  # decoy + main chain side by side
        word[::-1],  # reversed: no merges apply
        "a" * 15,  # no (a,a) merge
        "a b c " + word,  # spaces: unmergeable chars interleaved
    ]


def dups_merges():
    # duplicate ("a","b") at rank 0 and 3: oracle keeps rank 3, dedupes
    return [
        ("a", "b"),
        ("a", "c"),
        ("b", "c"),
        ("a", "b"),
        ("c", "d"),
        ("d", "b"),
    ]


def dups_texts():
    return ["abc", "abd", "cab", "abcd", "adbc", "bcb", "dbca", "db", "bc"]


def random_texts(rng):
    texts = [
        "",
        "a",
        "ab",
        "ba",
        "abc",
        "p" * 40,  # no (p,p) merge: 40 single tokens
        "ab" * 25,  # 50 chars of competing pairs
        ALPHA,
        ALPHA * 3,
        "a b c d e",  # spaces interleaved
        "abcdefghijklmno p",
        "z" * 30,  # z not in ALPHA: no merges at all
        "a1b2c3d4",  # digits interleaved
        "xy" * 20,  # (x,y) may or may not be merged
    ]
    for _ in range(40):
        length = rng.randint(1, 80)
        texts.append("".join(rng.choice(ALPHA) for _ in range(length)))
    return texts


def run(name, tok, texts):
    cases = []
    for s in texts:
        e = tok.encode(s, add_special_tokens=False)
        cases.append(
            {
                "text": s,
                "ids": e.ids,
                "decode": tok.decode(e.ids, skip_special_tokens=False),
                "decode_skip_special": tok.decode(e.ids, skip_special_tokens=True),
            }
        )
    with open(FIX_DIR / f"b7_merge_{name}_tok.json", "w", encoding="utf-8") as f:
        f.write(tok.to_str())
    with open(FIX_DIR / f"b7_merge_{name}_corpus.json", "w", encoding="utf-8") as f:
        # ensure_ascii=True on purpose: escapes exercise the C++ parser.
        json.dump(
            {"model": f"b7-merge-{name}", "cases": cases},
            f,
            ensure_ascii=True,
            indent=2,
        )
    print(f"b7-merge {name}: {len(cases)} cases")


def main():
    run("chain", make_tok(chain_merges()), chain_texts())
    rng = random.Random(SEED)
    run("random", make_tok(random_merges(rng)), random_texts(rng))
    run("dups", make_tok(dups_merges()), dups_texts())
    print(f"fixtures -> {FIX_DIR} (seed {SEED})")


if __name__ == "__main__":
    main()
