#!/usr/bin/env python3
"""Generate the pair post-processor corpus fixture (B6, item 10).

Three tokenizers, all loaded by the engine:

  roberta  reference/oracle/roberta.json  (RobertaProcessing)
  bart     reference/oracle/bart.json     (RobertaProcessing)
  pp_tmpl  synthetic byte-level BPE (256-byte base vocab, ByteLevel
           pre-tokenizer add_prefix_space=False use_regex=False,
           ByteLevel decoder, [CLS]/[SEP] added tokens) with a generic
           TemplateProcessing post_processor (SpecialToken/Sequence
           pieces) — covers the template shape bert.json/t5.json use.

For every model the oracle (Python `tokenizers` 0.22.2, default
add_special_tokens=True) encodes:
  - single texts (incl. "" and added-token contents)
  - (a, b) pairs (incl. empty sides)
plus both decode variants of the returned ids.

Pinned v0.22.2 semantics (oracle-verified): the post-processor only
applies with add_special_tokens; Roberta = CLS A SEP / CLS A SEP SEP B
SEP; Bert = CLS A SEP / CLS A SEP B SEP.

Output:
  tests/tokenizer/fixtures/hf_pp_corpus.json
  tests/tokenizer/fixtures/pp_tmpl_tok.json

Regenerate:
  /opt/anaconda3/bin/python3 tests/tokenizer/fixtures/gen_pp_corpus.py
"""

import json
import os
import sys
from pathlib import Path

try:
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, AddedToken
except ImportError as e:  # pragma: no cover
    print(f"error: tokenizers not available: {e}", file=sys.stderr)
    sys.exit(1)

FIX_DIR = Path(__file__).resolve().parent
REPO = FIX_DIR.parent.parent.parent
ORACLE_DIR = REPO / "reference" / "oracle"

MODELS = [
    (
        "roberta",
        os.environ.get("HF_ROBERTA_TOKENIZER", str(ORACLE_DIR / "roberta.json")),
    ),
    ("bart", os.environ.get("HF_BART_TOKENIZER", str(ORACLE_DIR / "bart.json"))),
]

# ~40 diverse texts (whitespace, unicode, punctuation, scripts).
SINGLE_TEXTS = [
    "",
    "a",
    "b",
    "hello",
    "world",
    " leading",
    "trailing ",
    "a b c",
    "x  y",
    "it's",
    "don't",
    "o'clock",
    "123456",
    "1.5",
    "-",
    "--",
    "...",
    "(x)",
    "a-b-c",
    "café",
    "naïve",
    "你好",
    "привет",
    "日本語",
    "😀",
    "Hello, my friend.",
    "The quick brown fox jumps over the lazy dog.",
    "a\nb",
    "line1\nline2",
    "tab\there",
    "x\u00a0y",
    "  indent",
    "word  word2",
    ". . . ! ! ?",
    "αβγδε",
    "한국어",
    "العربية",
    "caf\u0308",
]

# Pair grid: (i, i+1) over the first 12 non-empty texts + empty sides +
# a double.
PAIR_TEXTS = [t for t in SINGLE_TEXTS if t][:12]
PAIRS = [(PAIR_TEXTS[i], PAIR_TEXTS[i + 1]) for i in range(10)] + [
    ("", PAIR_TEXTS[0]),
    (PAIR_TEXTS[0], ""),
    (PAIR_TEXTS[0], PAIR_TEXTS[0]),
]


def build_tmpl_tok():
    """Synthetic TemplateProcessing tokenizer (byte-level BPE core)."""
    # Canonical GPT-2 byte-unicode table: MUST match tokenizers' ByteLevel
    # exactly, or bytes whose char is absent from this vocab get dropped by
    # the oracle (0x7F joins the U+0100+ block; the block ends at U+0143).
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
    t = Tokenizer(
        models.BPE(
            vocab={b2u[b]: b for b in range(256)},
            merges=[],
            dropout=None,
            continuing_subword_prefix="",
            end_of_word_suffix="",
            fuse_unk=False,
            unk_token=None,
        )
    )
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    t.decoder = decoders.ByteLevel()
    t.add_tokens([AddedToken("[CLS]", special=True), AddedToken("[SEP]", special=True)])
    # Rewrite the post_processor in the JSON piece form (the one
    # bert.json/t5.json carry) instead of the python API spelling.
    d = json.loads(t.to_str())
    ids = {a["content"]: a["id"] for a in d["added_tokens"]}
    assert ids["[CLS]"] == 256 and ids["[SEP]"] == 257, ids
    st = lambda s, i: {"SpecialToken": {"id": s, "type_id": i}}
    sq = lambda s, i: {"Sequence": {"id": s, "type_id": i}}
    d["post_processor"] = {
        "type": "TemplateProcessing",
        "special_tokens": {
            "[CLS]": {"id": "[CLS]", "ids": [ids["[CLS]"]], "tokens": ["[CLS]"]},
            "[SEP]": {"id": "[SEP]", "ids": [ids["[SEP]"]], "tokens": ["[SEP]"]},
        },
        "single": [st("[CLS]", 0), sq("A", 0), st("[SEP]", 0)],
        "pair": [
            st("[CLS]", 0),
            sq("A", 0),
            st("[SEP]", 0),
            sq("B", 1),
            st("[SEP]", 1),
        ],
    }
    s = json.dumps(d, ensure_ascii=False)
    # Reload from the rewritten JSON: expected values must come from
    # exactly the file the engine loads (the in-memory tokenizer has no
    # post_processor).
    return Tokenizer.from_str(s), s


def run_model(name, t, single_texts, pairs):
    added = [a["content"] for a in json.loads(t.to_str())["added_tokens"]]
    texts = list(single_texts) + [c for c in added[:4]]
    cases = []
    for s in texts:
        e = t.encode(s)
        cases.append(
            {
                "text": s,
                "ids": e.ids,
                "decode": t.decode(e.ids, skip_special_tokens=False),
                "decode_skip_special": t.decode(e.ids, skip_special_tokens=True),
            }
        )
    pair_cases = []
    for a, b in pairs:
        e = t.encode(a, b)
        pair_cases.append(
            {
                "a": a,
                "b": b,
                "ids": e.ids,
                "decode": t.decode(e.ids, skip_special_tokens=False),
                "decode_skip_special": t.decode(e.ids, skip_special_tokens=True),
            }
        )
    return {"cases": cases, "pairs": pair_cases}


def main():
    out = {}
    t, tmpl_str = build_tmpl_tok()
    out["pp_tmpl"] = run_model("pp_tmpl", t, SINGLE_TEXTS, PAIRS)
    (FIX_DIR / "pp_tmpl_tok.json").write_text(tmpl_str, encoding="utf-8")
    for name, path in MODELS:
        try:
            t = Tokenizer.from_file(path)
        except Exception as e:  # noqa: BLE001
            print(f"error loading {name} from {path}: {e}", file=sys.stderr)
            sys.exit(1)
        out[name] = run_model(name, t, SINGLE_TEXTS, PAIRS)
    with open(FIX_DIR / "hf_pp_corpus.json", "w", encoding="utf-8") as f:
        json.dump({"models": out}, f, ensure_ascii=True, indent=2)
    for name, m in out.items():
        print(f"{name}: {len(m['cases'])} singles + {len(m['pairs'])} pairs")
    print(f"fixtures -> {FIX_DIR}")


if __name__ == "__main__":
    main()
