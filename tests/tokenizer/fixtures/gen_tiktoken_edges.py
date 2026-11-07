#!/usr/bin/env python3
"""Generate the tiktoken-edge BPE corpus (B10, item 1).

Three small synthetic HF `type:"BPE"` models pinning the out-of-vocab
branches of the 0.22.2 `merge_word` resolution (oracle = the 0.22.2
`tokenizers` wheel; the .cpp core-edge tests assert the same shapes
directly):

  tk_c: byte_fallback=false + unk_token, NO pre_tokenizer (whole text is
        one piece) -> OOV chars emit the unk id, one per char; in-vocab
        single chars of a missing piece resolve to their own ids; merges
        still apply.
  tk_d: byte_fallback=true + unk_token + ByteLevel pre-tokenizer (byte
        chars) -> OOV chars emit their UTF-8 bytes as <0xXX> ids
        (UPPERCASE; a byte char may be 2 UTF-8 bytes: U+0120 -> <0xC4>
        <0xA0>, the original-byte <0x20> decoy must NOT be used),
        all-or-nothing per char, else one unk per char.
  tk_e: byte_fallback=false, NO unk_token -> OOV chars are silently
        DROPPED.

Each corpus file: {"model": name, "cases": [{text, ids, decode,
decode_skip_special}]}; decode generated with explicit skip_special_tokens
False and True (no added tokens -> identical here).

Regenerate: /opt/anaconda3/bin/python3 tests/tokenizer/fixtures/gen_tiktoken_edges.py
"""

import json
import sys
from pathlib import Path

try:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
except ImportError as e:  # pragma: no cover
    print(f"error: tokenizers not available: {e}", file=sys.stderr)
    sys.exit(1)

FIX_DIR = Path(__file__).resolve().parent

NL = "\u010a"  # GPT-2 byte char for 0x0A (the ByteLevel stage's output)
SP = "\u0120"  # GPT-2 byte char for 0x20 (2 UTF-8 bytes: C4 A0)


def corpus(t, texts):
    cases = []
    for s in texts:
        ids = t.encode(s).ids
        cases.append(
            {
                "text": s,
                "ids": ids,
                "decode": t.decode(ids, skip_special_tokens=False),
                "decode_skip_special": t.decode(ids, skip_special_tokens=True),
            }
        )
    return cases


def main():
    # ------------------------------------------------------------- tk_c
    tok_c = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [],
        "normalizer": None,
        "pre_tokenizer": None,
        "post_processor": None,
        "decoder": None,
        "model": {
            "type": "BPE",
            "dropout": 0.0,
            "unk_token": "<unk>",
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": False,
            "vocab": {"a": 0, "b": 1, "c": 2, "<unk>": 3, "ab": 4},
            "merges": [["a", "b"]],
        },
    }
    m_c = models.BPE(
        {"a": 0, "b": 1, "c": 2, "<unk>": 3, "ab": 4},
        (("a", "b"),),
        unk_token="<unk>",
        byte_fallback=False,
    )
    t_c = Tokenizer(m_c)
    cases_c = corpus(t_c, ["", "a", "ab", "abc", "azb", "zz", "azbz", "bza", "b"])

    # ------------------------------------------------------------- tk_d
    vocab_d = {
        "a": 0,
        NL: 1,
        "<0x7A>": 2,
        "<0xC4>": 3,
        "<0xA0>": 4,
        "<0x0A>": 5,
        "<0x20>": 6,  # decoys: original byte values
        "<unk>": 7,
        "aa": 8,
    }
    tok_d = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [],
        "normalizer": None,
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": False,
            "use_regex": False,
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
            "unk_token": "<unk>",
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": True,
            "ignore_merges": False,
            "vocab": vocab_d,
            "merges": [["a", "a"]],
        },
    }
    m_d = models.BPE(vocab_d, (("a", "a"),), unk_token="<unk>", byte_fallback=True)
    t_d = Tokenizer(m_d)
    t_d.pre_tokenizer = pre_tokenizers.ByteLevel(
        add_prefix_space=False, use_regex=False
    )
    # The JSON carries a ByteLevel decoder — the oracle must too, or the
    # decode oracle falls back to join(" ").
    t_d.decoder = decoders.ByteLevel(add_prefix_space=False, use_regex=False)
    cases_d = corpus(t_d, ["", "a", "aa", "z", "a z", "\n", " a", "z\n a", "é"])

    # ------------------------------------------------------------- tk_e
    tok_e = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [],
        "normalizer": None,
        "pre_tokenizer": None,
        "post_processor": None,
        "decoder": None,
        "model": {
            "type": "BPE",
            "dropout": 0.0,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": False,
            "vocab": {"a": 0, "b": 1},
            "merges": [],
        },
    }
    m_e = models.BPE({"a": 0, "b": 1}, (), byte_fallback=False)
    t_e = Tokenizer(m_e)
    cases_e = corpus(t_e, ["a", "azb", "zz", "b"])

    for name, tok, cases in (
        ("tk_c", tok_c, cases_c),
        ("tk_d", tok_d, cases_d),
        ("tk_e", tok_e, cases_e),
    ):
        (FIX_DIR / f"{name}_tok.json").write_text(
            json.dumps(tok, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        (FIX_DIR / f"{name}_corpus.json").write_text(
            json.dumps({"model": name, "cases": cases}, ensure_ascii=False, indent=1),
            encoding="utf-8",
        )
        print(f"wrote {name}: {len(cases)} cases")
        for c in cases:
            print(f"  {c['text']!r:12} ids={c['ids']} dec={c['decode']!r}")


if __name__ == "__main__":
    main()
