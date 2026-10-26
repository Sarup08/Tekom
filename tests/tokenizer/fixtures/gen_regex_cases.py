#!/usr/bin/env python3
"""Generate tests/tokenizer/fixtures/regex_cases.inc for the RegexSplitter.

Oracle: Python `regex` module (leftmost-first PCRE semantics), via finditer
over a shared input corpus. Spans are UTF-8 BYTE offsets (finditer yields
code-point offsets; converted here via utf-8 prefix length).

Committed so the C++ fuzz test is reproducible without the Python oracle:
    python3 tests/tokenizer/fixtures/gen_regex_cases.py
requires `regex` (>= 2024) on the interpreter path.

Output format: one line per case —
    {"<pattern_name>", "<pattern>", "<input>", {{s0,e0},{s1,e1},...}},
with inputs/patterns emitted as C++ narrow string literals (\\uXXXX, with
surrogate pairs for astral chars, so control chars stay on one line).
"""

import sys
from pathlib import Path

try:
    import regex
except ImportError:
    sys.exit("gen_regex_cases.py: the `regex` module is required")

PATTERNS = {
    "qwen": r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    "cyber": r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    "gpt2": r"(?i:'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+)",
    # tiktoken presets (openai/tiktoken tiktoken_ext/openai_public.py) —
    # exercise possessive quantifiers (?+ ++ {1,3}+), \s++$ anchor,
    # \p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{Ll} subclasses and scoped (?i:...).
    "cl100k": (
        r"'(?:i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}++|\p{N}{1,3}+"
        r"| ?[^\s\p{L}\p{N}]++[\r\n]*+|\s++$|\s*[\r\n]|\s+(?!\S)|\s"
    ),
    "o200k": (
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    ),
    # llama.cpp pre-tokenizer presets (master src/llama-vocab.cpp), combined
    # into the single alternation form they decompose.
    "llama_default": (
        r"(?:[\p{P}\$\+<=>\^~\|]+)"
        r"|(?:'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S))"
        r"|(?:\p{N}+)|(?:[0-9][0-9][0-9])"
    ),
    "llama_gpt2": r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)",
    "llama_qwen2": (
        r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
        r"|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*"
        r"|\s*[\r\n]+|\s+(?!\S)|\s+"
    ),
    "llama_seed_coder": (
        r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
        r"|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1}| ?[^\s\p{L}\p{N}\r\n]+"
        r"|\s*[\r\n]+|\s+(?!\S)|\s+"
    ),
    "llama_minicpm5": (
        r"(?:\p{N}{1,3})"
        r"|(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
        r"|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}+| ?[^\s\p{L}\p{N}]+[\r\n]*"
        r"|\s*[\r\n]+|\s+(?!\S)|\s+"
    ),
    # targeted syntax coverage: lazy quantifiers, possessive, anchors,
    # unscoped (?i), property subclasses, \P negation.
    "lazy_star": r"a*?b",
    "lazy_plus": r"a+?b",
    "lazy_range": r"x{1,2}?",
    "possessive": r"a*+b",
    "anchor_start": r"^a",
    "anchor_end": r"a$",
    "global_ci": r"(?i)abc",
    "class_upper": r"[\p{Lu}]+",
    "class_lower": r"[\p{Ll}]+",
    "class_punct": r"[\p{P}]+",
    "class_symbol": r"[\p{S}]+",
    "neg_property": r"\P{L}+",
}


def build_inputs():
    out = []

    def add(s):
        if s not in out:
            out.append(s)

    # Whitespace / structure edges
    for s in [
        "",
        " ",
        "  ",
        "   ",
        "a",
        "a b",
        "a  b",
        "a\nb",
        "a\r\nb",
        "a\rb",
        "a\tb",
        " x",
        "x ",
        "x  y",
        "trailing  ",
        "\ta",
        "a\t",
        "a\t\tb",
        "\n",
        "\n\n",
        "\n\n\n",
        "\r\n\r\n",
        "\r\r",
        "\t\t",
        " a b ",
        "  a  b  ",
        "  \n  ",
        "\n  \n",
        " \n ",
        "a \n b",
        " \t ",
        "\v",
        "\f",
        "\x0b",
    ]:
        add(s)

    # Contractions (the (?i:...) branch)
    for s in [
        "it's",
        "don't",
        "I'm",
        "we'll",
        "can't",
        "x's",
        "they're",
        "'tis",
        "it's a test",
        "rock'n'roll",
        "o'clock",
        "we've",
        "you'll",
        "he'd",
        "isn't",
        "I'll",
        "It's",
        "s'pose",
        "'s",
        "'t",
        "x't",
        "a're b",
        "'d",
        "'ll",
        "'m",
        "'re",
        "can't stop won't stop",
        "it's't",
        "s't",
    ]:
        add(s)

    # Digits
    for s in [
        "1",
        "007",
        "123456",
        "2026",
        "1.5",
        "a1b2",
        "1 2",
        "42!",
        "3.14",
        "100%",
        "2+2",
        "1-2",
        "#3",
        "1,000",
        "0.5x",
        "1 2 3",
        "9",
        "10",
        "255",
        "0",
        "12a34",
        "a1b2c3",
    ]:
        add(s)

    # Punctuation runs
    for s in [
        ".",
        "..",
        "...",
        "!!!",
        "??",
        "--",
        "a,b",
        "a.b",
        "(x)",
        "[y]",
        "a-b-c",
        "a_b",
        "a@b",
        "a:b",
        "a/b",
        "( )",
        "[ ]",
        "a..b",
        "---",
        "???",
        "a.b-c_d",
        '"q"',
        "'q'",
        'a"b"c',
        "[]()",
        "{}",
        "a.b.c.d",
    ]:
        add(s)

    # Words / sentences
    for s in [
        "Hello, my friend.",
        "word  word2",
        "the quick brown fox",
        "LLM inference engine",
        "C++17 code",
        "hello_world",
        "foo-bar",
        "a  b  c",
        "one two three",
        "single",
        "double  space",
        "multi\nline",
        "tab\there",
        "  indent",
        "spaces   and\ttabs",
        "line1\nline2",
        "end.",
        "start",
        "mid.dle",
        "a1 b2 c3",
        "UPPER lower",
        "MiXeD",
        "ünicode wörds",
        "x y z",
        "a b c d e",
        "foo\nbar\nbaz",
        "a;b:c!d?e",
    ]:
        add(s)

    # Unicode (NFC/NFD, CJK, Cyrillic, Greek, emoji, flags, exotic spaces,
    # non-ASCII digits/numbers)
    for s in [
        "café",
        "cafe\u0308",
        "naïve",
        "n\u0061\u0308\u0069ve",
        "你好",
        "你好 世界",
        "привет",
        "мир",
        "ελληνικά",
        "αβγ",
        "😀",
        "a😀b",
        "🚀",
        "🚀go",
        "🇺🇸",
        "x\u00a0y",
        "x\u2000y",
        "x\u000by",
        "x\u2028y",
        "日本語とEnglish",
        "日本語",
        "한글",
        "한국어",
        "हिन्दी",
        "עברית",
        "العربية",
        "ΩΔΘΛΞ",
        "ΣΨΩ",
        "\ufb01",
        "\u01c5",
        "\u02d8",
        "\u0663",
        "\u00bd",
        "\u2460",
        "\u2163",
        "a\u0301b",
        "x\ufe0fy",
    ]:
        add(s)

    # Deterministic combinations
    for w in ["a", "hi", "café", "123", "😀", "привет"]:
        for sep in [" ", "  ", "\t", "\n", "\r\n"]:
            add(w + sep + w)
    for w in ["word", "café", "123", "😀"]:
        for p in [".", ",", "!", "?", "-", "_", " "]:
            add("pre" + p + "mid" + p + "post")
    for w in ["x", "hi", "a1"]:
        add(w + " " + w)
        add(w + w)
        add(" " + w)
        add(w + " ")
    for s in [
        "café  café",
        "cafe\u0308 cafe\u0308",
        "你好a",
        "a你好",
        "привет world",
        "🚀🚀",
        "🇺🇸 flag",
        "x\u00a0\u00a0y",
        "a\u2028b",
        "a\u2028\u2028b",
        "😀😀😀",
        "1 1 1",
        "it's a test  it's a test",
    ]:
        add(s)

    # New-syntax coverage: $ before final newline, ^ start, lazy/possessive
    # quantifiers, unscoped (?i), property subclasses (Lu/Ll/P/S/Lo).
    for s in [
        "ab",
        "ab\n",
        "ab \n",
        "trailing  \n",
        "a\n",
        "x\ny\n",
        "x\n\n",
        "\n",
        "\nab",
        "aab",
        "aaab",
        "aaaab",
        "a",
        "b",
        "aabb",
        "xx",
        "xxy",
        "xxx",
        "xxxx",
        "Hello",
        "HELLO",
        "hello",
        "Abc def",
        "abc DEF",
        "MiXeD Case",
        "ABCabc",
        "abcABC",
        "a+b=c*d",
        "a,b;c:d!e",
        "x$y",
        "1+2=3",
        "a|b",
        "a^b",
        "~!@#$%^&*",
        "ABC def 123",
        "Ünicode Üppercase",
        "café Café",
        "a😀b",
        "😀ab",
    ]:
        add(s)

    return out


def cstr(s):
    """Emit s as a C++ narrow string literal, one line.

    Non-ASCII code points are written as raw UTF-8 (this file is UTF-8 and a
    UTF-8 source file encodes them identically); control characters stay
    escaped so each case fits on one line. (Surrogate-pair \\uXXXX escapes
    are rejected by clang, so they are not used.)
    """
    out = []
    for ch in s:
        cp = ord(ch)
        if ch == '"':
            out.append('\\"')
        elif ch == "\\":
            out.append("\\\\")
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif ch == "\v":
            out.append("\\v")
        elif ch == "\f":
            out.append("\\f")
        elif cp < 0x20 or cp == 0x7F:
            out.append("\\x%02x" % cp)
        else:
            out.append(ch)
    return '"' + "".join(out) + '"'


def main():
    here = Path(__file__).resolve().parent
    inputs = build_inputs()
    compiled = {name: regex.compile(p) for name, p in PATTERNS.items()}

    counts = {name: 0 for name in PATTERNS}
    lines = [
        "// Generated by gen_regex_cases.py — do not edit by hand.",
        "// Oracle: Python `regex` module finditer (leftmost-first, PCRE).",
        "// Spans are UTF-8 BYTE offsets into `input`.",
        "#include <cstddef>",
        "#include <utility>",
        "#include <vector>",
        "",
        "namespace tekom::tokenizer::test {",
        "",
        "struct RegexCase {",
        "    const char* pattern_name;",
        "    const char* pattern;",
        "    const char* input;",
        "    std::vector<std::pair<std::size_t, std::size_t>> spans;",
        "};",
        "",
        "inline const RegexCase kRegexCases[] = {",
    ]

    # Pattern-major so the C++ fuzz test can reuse one compiled splitter
    # per pattern (consecutive cases share the pattern).
    for name in PATTERNS:
        rx = compiled[name]
        for s in inputs:
            spans = []
            for m in rx.finditer(s):
                a, b = m.span()
                spans.append((len(s[:a].encode("utf-8")), len(s[:b].encode("utf-8"))))
            span_str = ",".join("{%d,%d}" % (a, b) for a, b in spans)
            lines.append(
                "    {%s, %s, %s, {%s}},"
                % (cstr(name), cstr(PATTERNS[name]), cstr(s), span_str)
            )
            counts[name] += 1

    lines += [
        "};",
        "",
        "}  // namespace tekom::tokenizer::test",
        "",
    ]

    dest = here / "regex_cases.inc"
    dest.write_text("\n".join(lines), encoding="utf-8")
    for name in PATTERNS:
        print("gen_regex_cases: %s: %d cases -> %s" % (name, counts[name], dest))


if __name__ == "__main__":
    main()
