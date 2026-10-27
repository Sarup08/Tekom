#!/usr/bin/env python3
"""Generate the GPT-2 HF tokenizer corpus fixture (B3, item 8).

Oracle: reference/oracle/gpt2.json (override: HF_GPT2_TOKENIZER).

gpt2 = ByteLevel pre-tokenizer with use_regex (GPT-2 split), add_prefix_space
false, no normalizer, one added token (newline, id 50256, special, normalized).
The fixture exercises the GPT-2 regex split (contractions, whitespace runs,
unicode) and the added-token scan (
 at every boundary position).

Output: tests/tokenizer/fixtures/hf_gpt2_corpus.json (same shape as
gen_hf_corpus.py: text/ids/decode/decode_skip_special + text_nfd/ids_nfd).
"""

import json
import os
import sys
from pathlib import Path

from gen_hf_corpus import BASE_CASES, build_case

FIX_DIR = Path(__file__).resolve().parent
NAME = "gpt2"
DEFAULT = FIX_DIR.parent.parent.parent / "reference" / "oracle" / "gpt2.json"


def main():
    path = os.environ.get("HF_GPT2_TOKENIZER", str(DEFAULT))
    try:
        from tokenizers import Tokenizer

        t = Tokenizer.from_file(path)
    except Exception as e:  # noqa: BLE001
        print(f"error loading {NAME} tokenizer from {path}: {e}", file=sys.stderr)
        sys.exit(1)
    cases = [build_case(t, s) for s in BASE_CASES]
    # gpt2's single added token: exercise the added-token scan directly —
    # bare, at both ends, between letters, doubled, glued to a letter.
    for mix in ["\n", " \n", "a\nb", "\n \n", "x\ny"]:
        cases.append(build_case(t, mix))
    out = FIX_DIR / f"hf_{NAME}_corpus.json"
    # ensure_ascii=True on purpose: the added-token content
    # carries a control byte, and its \uXXXX escape exercises the C++ json_parser's escape
    # path (T1.2) when the fixture is loaded.
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"model": NAME, "cases": cases}, f, ensure_ascii=True, indent=2)
    print(f"{NAME}: {len(cases)} cases -> {out}")


if __name__ == "__main__":
    main()
