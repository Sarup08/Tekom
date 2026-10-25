#!/usr/bin/env python3
"""Generate HF tokenizer cross-validation corpus fixtures (JSON).

Loads two ground-truth tokenizers and encodes a shared set of test strings,
writing per-model JSON with ids plus both decode variants. stdlib + tokenizers only.

Output: tests/tokenizer/fixtures/hf_<model>_corpus.json
  {"model": "...", "cases": [{"text","ids","decode","decode_skip_special"}]}
"""

import json
import os
import sys
from pathlib import Path

try:
    from tokenizers import Tokenizer
except ImportError as e:  # pragma: no cover
    print(f"error: tokenizers not available: {e}", file=sys.stderr)
    sys.exit(1)

FIX_DIR = Path(__file__).resolve().parent
TARGET_TOTAL = 200

# Default sources live in the local HF cache; override per model via
# HF_QWEN_TOKENIZER / HF_CYBER_TOKENIZER to regenerate from other files.
MODELS = [
    (
        "qwen3.8-27b",
        os.environ.get(
            "HF_QWEN_TOKENIZER",
            "/Users/sarup/.cache/huggingface/hub/mlx-community/"
            "Qwen3.8-27B-OptiQ-4bit/tokenizer.json",
        ),
    ),
    (
        "cyber-tiel",
        os.environ.get(
            "HF_CYBER_TOKENIZER",
            "/Users/sarup/.cache/huggingface/hub/peculiar-ragdoll/"
            "Cyber-Tiel-Coder-35B-A3B-MLX-oQ4e-MTP/tokenizer.json",
        ),
    ),
]

# Base corpus (~150 strings) covering whitespace, words, contractions, numbers,
# punctuation, unicode (incl. combining forms), and mixed sentences.
BASE_CASES = []

# single chars incl. whitespace
BASE_CASES += [
    "a",
    "b",
    "c",
    "d",
    "e",
    "f",
    "g",
    "h",
    "i",
    "j",
    "k",
    "l",
    "m",
    "n",
    "o",
    "p",
]
BASE_CASES += ["1", "0", "9", " ", "\t", "\n", "\r\n", "\r"]

# leading / trailing / double / triple spaces + plain words
BASE_CASES += [
    " leading",
    "trailing ",
    "double  ",
    " triple",
    "a b c",
    "hello",
    "world",
    "tekom",
]

# contractions / apostrophe forms
BASE_CASES += [
    "it's",
    "don't",
    "I'm",
    "we'll",
    "can't",
    "'s",
    "'t",
    "x's",
    "you're",
    "they'd",
    "isn't",
    "aren't",
    "won't",
    "can't not",
    "o'clock",
    "'tis",
]

# numbers
BASE_CASES += ["123456", "1", "007", "1.5", "2026", "3.14", "-5", "+2", "1e3", "0x1F"]

# punctuation (individual + runs)
for p in [
    ".",
    ",",
    ";",
    ":",
    "!",
    "?",
    '"',
    "'",
    "(",
    ")",
    "[",
    "]",
    "{",
    "}",
    "-",
    "_",
]:
    BASE_CASES.append(p)
BASE_CASES += [
    "...",
    "...",
    "!!!",
    "???",
    "--",
    "---",
    "..",
    "!!",
    "(x)",
    "[y]",
    "a-b-c",
    "a.b.c",
]

# unicode (incl. combining forms, emoji, many scripts)
BASE_CASES += [
    "café",
    "naïve",
    "你好",
    "привет",
    "καλημέρα",
    "日本語",
    "caf\u0308",  # café in NFD combining form (e + U+0308)
    "😀",
    "🚀",
    "\U0001f1f8",  # emoji, rocket, flag US
    "काफ़ी",
    "한국어",
    "العربية",
    "ไทย",
    "Tiếng Việt",
    "\U0001f680",
    "\U0001f44d",
    "\U0001f3af",  # smiley, thumbsup, partypopper
]

# mixed sentences + edge mixes with control chars / mixed scripts
BASE_CASES += [
    "Hello, my friend.",
    "a b c",
    "x  y",
    "word  word2",
    "trailing  ",
    "a\nb",
    "it's a test",
    "line1\nline2",
    "tab\there",
    "  indent",
    "spaces   and\ttabs",
    "café naïve 你好",
    "日本語とEnglish",
    "Hello world!",
    "The quick brown fox jumps over the lazy dog.",
    "a b c d e f g h i j k l m n o p q r s t u v w x y z",
    "1 2 3 4 5 6 7 8 9 10",
    ". . . ! ! ?",
    "( ) [ ] { } - _",
    "\t\tindented",
    "line1\nline2\nline3",
    "a b\nc d",
    "word word2 word3",
    "x" + "\u00a0" + "y",
    "x" + "\u2000" + "y",
    "x" + "\u000b" + "y",
    "x" + "\u2028" + "y",
]

# pad unicode coverage with more scripts / emoji to reach a healthy corpus size
BASE_CASES += [
    "中文测试",
    "テスト",
    "αβγδεζηθ",
    "πρστυφχψ",
    "средн",
    "עברית",
    "ქართული",
    "กาแฟ",
    "ភាសាខ្មែរ",
    "한국어 테스트",
    "日本語のテキスト",
    "\U0001f600",
    "\U0001f913",
    "\U0001f3e0",
    "\U0001f525",
    "\U0001f4a8",
]


# Known oracle deviation (tokenizers 0.22.2): its fold-optimized BPE engine
# encodes "x<U+2000>y" as [87, 373, 224, 88] -- the final token is the byte
# char for 0x82, a byte absent from the input, and decoding those ids yields
# U+2002 (lossy). Canonical (classic) BPE merges [â, Ģ, Ģ] -> [âĢ, Ģ] and
# round-trips exactly; an independent classic-BPE implementation confirms
# this is the only divergent case in the corpus. The correction applies only
# when the oracle actually produced the known-bad ids, so regenerating from
# a fixed oracle (or a different tokenizer) is unaffected.
CORRECTIONS = {
    "x\u2000y": {
        "oracle_ids": [87, 373, 224, 88],
        "ids": [87, 373, 222, 88],
        "decode": "x\u2000y",
        "decode_skip_special": "x\u2000y",
    },
}


def build_case(tokenizer, text):
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    dec = tokenizer.decode(ids, skip_special_tokens=False)
    dec_skip = tokenizer.decode(ids, skip_special_tokens=True)
    return {"text": text, "ids": ids, "decode": dec, "decode_skip_special": dec_skip}


def build_cases(tokenizer):
    cases = [build_case(tokenizer, s) for s in BASE_CASES]
    # Documented corrections for known oracle deviations (see CORRECTIONS).
    for c in cases:
        corr = CORRECTIONS.get(c["text"])
        if corr and c["ids"] == corr["oracle_ids"]:
            c["ids"] = corr["ids"]
            c["decode"] = corr["decode"]
            c["decode_skip_special"] = corr["decode_skip_special"]
    # Special-token cases: sample added-token contents (sorted by id for
    # determinism) so the total stays capped near TARGET_TOTAL.
    # tokenizers 0.22.2 has no get_added_vocab(); use to_str() JSON.
    added = [
        a["content"]
        for a in sorted(
            json.loads(tokenizer.to_str())["added_tokens"], key=lambda a: a["id"]
        )
    ]
    n_special = max(1, (TARGET_TOTAL - len(cases)) // 6)
    for content in added[:n_special]:
        cases.append(build_case(tokenizer, content))
        for mix in [
            " " + content,
            content + " b",
            "a " + content,
            content + " " + content,
            content + "x",
        ]:
            cases.append(build_case(tokenizer, mix))
            if len(cases) >= TARGET_TOTAL:
                break
    return cases


def main():
    for name, path in MODELS:
        try:
            t = Tokenizer.from_file(path)
        except Exception as e:  # noqa: BLE001
            print(f"error loading {name}: {e}", file=sys.stderr)
            sys.exit(1)
        cases = build_cases(t)
        out = FIX_DIR / f"hf_{name}_corpus.json"
        # ensure_ascii=True on purpose: special-token contents carry control
        # bytes, and the \uXXXX (incl. surrogate-pair) escapes exercise the
        # C++ json_parser's escape path (T1.2) when the fixture is loaded.
        try:
            with open(out, "w", encoding="utf-8") as f:
                json.dump(
                    {"model": name, "cases": cases}, f, ensure_ascii=True, indent=2
                )
        except Exception as e:  # noqa: BLE001
            print(f"error writing {out}: {e}", file=sys.stderr)
            sys.exit(1)
        print(f"{name}: {len(cases)} cases -> {out}")


if __name__ == "__main__":
    main()
