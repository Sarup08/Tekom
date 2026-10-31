#!/usr/bin/env python3
"""
Generates the GGUF-embedded tokenizer fixtures (B11).

Outputs (committed):
  gguf_embedded_bpe_nobos.gguf  - mini byte-BPE, model=gpt2 pre=llama-bpe,
                                  tokenizer.ggml.add_bos_token=false
  gguf_embedded_bpe_bos.gguf    - same, add_bos_token=true
  gguf_embedded_nasty.gguf      - model=vocab_only, tokens that stress the
                                  GGUF string-array flattening (commas,
                                  quotes, backslashes, newlines, non-ASCII)
  gguf_embedded_corpus.json     - expected ids for the mini GGUFs (computed
                                  with a reference byte-BPE below) plus, when
                                  the local real GGUFs / HF tokenizer.jsons
                                  are present, oracle ids from the tokenizers
                                  wheel for MiniCPM5-1B (llama-bpe GGUF vs
                                  HF sidecar), nomic-embed-text-v1.5 (bert
                                  WPM GGUF vs HF sidecar) and Qwen3.5-4B
                                  (qwen35 preset GGUF vs HF sidecar).
                                  Missing oracles -> the section is omitted
                                  and the C++ test self-skips it.

Mini GGUF design: the vocab is index-addressed ("<s>"=0, "</s>"=1, then the
GPT-2 byte symbols of the sample texts, first-seen order) and the three
merges make the expected ids hand-verifiable:
  "hello"    -> he ll o        (h,e merge rank 0; l,l rank 1)
  " world"   -> (sp,w) o r l d (sp,w merge rank 2)
The reference encoder mirrors llama.cpp's ignore_merges fast path: a whole
byte-encoded piece that is a single vocab entry is emitted as-is, otherwise
merge lowest-rank pairs until stuck.
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
ORACLE = REPO / "reference" / "oracle"
GGUF_PY = REPO / "reference" / "llama.cpp" / "gguf-py"
sys.path.insert(0, str(GGUF_PY))

LLAMA3 = (
    "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
    "|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}"
    "| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
)

MINI_TEXTS = ["hello world", "how are you", "hellohello", "a, b"]

HOME_GGUF = {
    "minicpm5": str(
        Path.home() / ".cache/huggingface/hub/models--openbmb--MiniCPM5-1B-GGUF"
        "/snapshots/3d55fac80935ae6456986ad2384b5cbcc4d6c948"
        "/MiniCPM5-1B-Q8_0.gguf"
    ),
    "nomic": str(
        Path.home()
        / ".cache/huggingface/hub/models--nomic-ai--nomic-embed-text-v1.5-GGUF"
        "/snapshots/0188c9bf409793f810680a5a431e7b899c46104c"
        "/nomic-embed-text-v1.5.Q8_0.gguf"
    ),
    "qwen35": str(
        Path.home() / ".cache/huggingface/hub/models--unsloth--Qwen3.5-4B-MTP-GGUF"
        "/snapshots/86835bf9949e4d14d6860f7910b1340ad4f271a9"
        "/Qwen3.5-4B-UD-Q4_K_XL.gguf"
    ),
}
ORACLE_JSON = {
    "minicpm5": ORACLE / "MiniCPM5-1B.tokenizer.json",
    "nomic": ORACLE / "nomic-embed-text-v1.5.tokenizer.json",
    "qwen35": ORACLE / "qwen35.json",
}
REAL_TEXTS = [
    "hello world",
    "The quick brown fox jumps over the lazy dog.",
    "1234567890 and 42",
    "OpenAI's GPT-4 model is great!",
    "line1\nline2",
]


def mini_bpe():
    import regex
    from tokenizers import PreTokenizedString, pre_tokenizers

    bl_pre = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)

    # LLAMA3 pieces: HF Split(behavior="isolated") == leftmost-first
    # finditer matches (PCRE semantics, the `regex` module).
    def pieces_of(t):
        return [m.group() for m in regex.finditer(LLAMA3, t)]

    # Byte symbols: the ByteLevel pre-tokenizer (use_regex=False) rewrites
    # the piece's text to the GPT-2 byte symbols; every symbol is a single
    # code point.
    def symbols_of(p):
        pts = PreTokenizedString(p)
        bl_pre.pre_tokenize(pts)
        s = pts.get_splits()
        assert len(s) == 1, (p, s)
        return list(s[0][0])

    all_pieces = []
    for t in MINI_TEXTS:
        pieces = pieces_of(t)
        # LLAMA3 is total: pieces must partition the text exactly.
        assert "".join(pieces) == t, (t, pieces)
        all_pieces.extend(pieces)
    assert pieces_of(MINI_TEXTS[0]) == ["hello", " world"]

    sym_by_piece = {p: symbols_of(p) for p in sorted(set(all_pieces))}

    vocab = {"<s>": 0, "</s>": 1}

    def sym_id(s):
        if s not in vocab:
            vocab[s] = len(vocab)
        return vocab[s]

    for p in sorted(sym_by_piece):
        for s in sym_by_piece[p]:
            sym_id(s)

    h, e, l1, l2, _o = sym_by_piece["hello"]
    space, w = sym_by_piece[" world"][:2]
    merges = [(h, e), (l1, l2), (space, w)]
    for left, right in merges:
        sym_id(left + right)  # merged tokens are part of the GGUF vocab
    rank = {m: i for i, m in enumerate(merges)}

    def encode_piece(symbols):
        if "".join(symbols) in vocab:
            return [vocab["".join(symbols)]]
        seq = list(symbols)
        while len(seq) > 1:
            best = None
            for i in range(len(seq) - 1):
                r = rank.get((seq[i], seq[i + 1]))
                if r is not None and (best is None or r < best[0]):
                    best = (r, i)
            if best is None:
                break
            _, i = best
            seq[i : i + 2] = [seq[i] + seq[i + 1]]
        return [sym_id(s) for s in seq]

    def ref_encode(text, add_bos):
        ids = [vocab["<s>"]] if add_bos else []
        for piece in pieces_of(text):
            ids.extend(encode_piece(sym_by_piece[piece]))
        return ids

    tokens = list(vocab)  # index-addressed, like GGUF
    return (
        tokens,
        ["%s %s" % m for m in merges],
        {
            t: {"nobos": ref_encode(t, False), "bos": ref_encode(t, True)}
            for t in MINI_TEXTS
        },
    )


def write_gguf(path, tokens, merges, add_bos, model="gpt2", pre="llama-bpe"):
    from gguf import GGUFWriter

    w = GGUFWriter(str(path), "llama", use_temp_file=False)
    w.add_custom_alignment(16)
    w.add_tokenizer_model(model)
    if pre is not None:
        w.add_tokenizer_pre(pre)
    w.add_token_list(tokens)
    if merges:
        w.add_token_merges(merges)
    if model == "gpt2":
        w.add_bos_token_id(0)
        w.add_eos_token_id(1)
        w.add_add_bos_token(add_bos)
        w.add_add_eos_token(False)
        w.add_add_sep_token(False)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def real_oracles():
    """Wheel ids for the real GGUFs (add_special_tokens=False)."""
    out = {}
    try:
        from tokenizers import Tokenizer
    except ImportError:
        return out
    for name in ("minicpm5", "nomic", "qwen35"):
        gguf_path, tok_json = HOME_GGUF[name], ORACLE_JSON[name]
        if not Path(gguf_path).exists() or not tok_json.exists():
            continue
        tok = Tokenizer.from_file(str(tok_json))
        texts = {}
        for t in REAL_TEXTS:
            texts[t] = tok.encode(t, add_special_tokens=False).ids
        entry = {"gguf": gguf_path, "texts": texts}
        if name == "nomic":
            v = tok.get_vocab()
            entry["cls"] = v["[CLS]"]
            entry["sep"] = v["[SEP]"]
            entry["unk"] = v["[UNK]"]
        out[name] = entry
    return out


def main():
    tokens, merges, texts = mini_bpe()
    write_gguf(HERE / "gguf_embedded_bpe_nobos.gguf", tokens, merges, False)
    write_gguf(HERE / "gguf_embedded_bpe_bos.gguf", tokens, merges, True)

    nasty = ["a,b", 'q"t', "b\\k", "l\nn", "héllo", "Ġ t"]
    write_gguf(
        HERE / "gguf_embedded_nasty.gguf",
        nasty,
        None,
        False,
        model="vocab_only",
        pre=None,
    )
    # Header sanity: gguf-py parses the files back. The token-level
    # round-trip is checked by the C++ test through
    # GgufParser::get_string_array (the code under test).
    from gguf import GGUFReader

    for f in (
        "gguf_embedded_bpe_nobos.gguf",
        "gguf_embedded_bpe_bos.gguf",
        "gguf_embedded_nasty.gguf",
    ):
        GGUFReader(str(HERE / f))

    corpus = {
        "tokens": tokens,
        "merges": merges,
        "texts": texts,
        "nasty": nasty,
        "real": real_oracles(),
    }
    (HERE / "gguf_embedded_corpus.json").write_text(
        json.dumps(corpus, ensure_ascii=False, indent=1) + "\n"
    )
    print("mini tokens:", len(tokens), "merges:", len(merges))
    for t, v in texts.items():
        print("  %r -> nobos %s" % (t, v["nobos"]))
    print("real oracles:", sorted(corpus["real"].keys()))


if __name__ == "__main__":
    main()
