#!/usr/bin/env python3
"""Generate the HF WordPiece sidecar fixtures for test_wordpiece_hf.cpp.

  wf_bert_tok.json   — minimal BERT-style HF file: model{unk_token,
                       continuing_subword_prefix, max_input_chars_per_word}
                       (no "type" — the engine must infer WordPiece from the
                       token->int vocab), BertNormalizer, BertPreTokenizer,
                       WordPiece decoder, TemplateProcessing [CLS]/[SEP].
  wf_albert_tok.json — minimal ALBERT-style HF file: pair-array vocab with
                       real scores (engine infers Unigram), Sequence
                       normalizer (Replace/NFKD/StripAccents/Lowercase/
                       Precompiled), WhitespaceSplit+Metaspace pre-tokenizer.

The Precompiled stage carries a real sentencepiece precompiled_charsmap — a
XOR-walk Dart double-array trie (spm_precompiled 0.1.3 format:
[u32 LE trie byte length, u32 LE entries, \\0-terminated replacement
strings]) mapping U+1680/U+2028/U+2029/U+2581/U+FFFD -> " " (the same five
mappings as the real albert-base-v2 file's charsmap). The builder below
constructs the trie and SELF-CHECKS it by emulating the reference walk.

Regenerate: python3 tests/tokenizer/fixtures/gen_wordpiece_hf_corpus.py
"""
import base64
import json
import os

FIX = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------
# XOR double-array builder (spm_precompiled 0.1.3 walk semantics)
# ---------------------------------------------------------------------------

LEAF = object()


def build_xor_dart(keys, values):
    """keys: list of bytes; values: parallel int data offsets.
    Returns the list of u32 entries (index = array position)."""
    root = {}
    for k, v in zip(keys, values):
        node = root
        for b in k:
            node = node.setdefault(b, {})
        node[LEAF] = v

    entries = {}
    used = {0}

    def place(node, pos, incoming):
        children = [(b, c) for b, c in node.items() if b is not LEAF]
        leaf = LEAF in node
        for off in range(1 << 20):
            base = pos ^ off
            child_pos = {}
            ok = True
            for b, _ in children:
                x = base ^ b
                if x in used or x >= (1 << 24):
                    ok = False
                    break
                child_pos[b] = x
            if ok and leaf and base in used:
                ok = False
            if not ok:
                continue
            entries[pos] = (off << 10) | (1 << 8 if leaf else 0) | incoming
            for b, x in child_pos.items():
                used.add(x)
            if leaf:
                used.add(base)
                entries[base] = 0  # placeholder; _stamp sets the real value
            for b, x in child_pos.items():
                place(node[b], x, b)
            return
        raise RuntimeError("no offset found for node at %d" % pos)

    place(root, 0, 0)
    # Fix leaf value slots (placeholder above): value = the key's own offset.
    # Re-walk the tree to re-stamp them correctly.
    return _stamp(entries, used, keys, values)


def _stamp(entries, used, keys, values):
    # entries currently holds correct node entries; value slots were stamped
    # with a placeholder. Re-stamp: for each key, walk the built entries and
    # overwrite the value slot with the key's value.
    def has_leaf(u):
        return (u >> 8) & 1

    def offset(u):
        return (u >> 10) << ((u & (1 << 9)) >> 6)

    def label(u):
        return u & 0xFF

    for k, v in zip(keys, values):
        pos = 0
        for i, c in enumerate(k):
            pos ^= offset(entries[pos])
            pos ^= c
            assert label(entries[pos]) == c, "walk failed for %r" % k
            if has_leaf(entries[pos]):
                vpos = pos ^ offset(entries[pos])
                entries[vpos] = v
                break
    total = max(used) + 1
    arr = [0] * total
    for idx, val in entries.items():
        arr[idx] = val
    return arr


def dart_walk(arr, chunk):
    """Emulate the reference common_prefix_search; returns the shortest
    prefix's replacement offset or None."""
    pos = 0
    pos ^= (arr[0] >> 10) << ((arr[0] & (1 << 9)) >> 6)
    if pos >= len(arr):
        return None
    for c in chunk:
        pos ^= c
        if pos >= len(arr):
            return None
        u = arr[pos]
        if (u & 0x800000FF) != c:
            return None
        pos ^= (u >> 10) << ((u & (1 << 9)) >> 6)
        if pos >= len(arr):
            return None
        if (u >> 8) & 1:
            return arr[pos] & ((1 << 31) - 1)
    return None


def make_charsmap():
    keys = [chr(cp).encode("utf-8")
            for cp in (0x1680, 0x2028, 0x2029, 0x2581, 0xFFFD)]
    values = [0] * len(keys)  # all map to data offset 0 (" " in " \\0")
    arr = build_xor_dart(keys, values)
    # Self-check: emulate the reference walk on every key and on misses.
    for k in keys:
        got = dart_walk(arr, k)
        assert got == 0, "key %r -> %r" % (k, got)
    # Note: b"\xe2\x80\xa8\x..." is NOT a miss — the first 3 bytes ARE the
    # U+2028 key (prefix search matches), exactly as the reference does.
    for miss in (b"a", b"\xe2", b"\xe2\x80", b""):
        assert dart_walk(arr, miss) is None, "miss %r matched" % miss
    data = b" \x00"
    out = (len(arr) * 4).to_bytes(4, "little")
    for e in arr:
        out += e.to_bytes(4, "little")
    return out + data


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def bert_vocab():
    return {
        "[PAD]": 0, "[UNK]": 100, "[CLS]": 101, "[SEP]": 102,
        "a": 1037, "the": 1996, "hello": 7592, "world": 2088,
        "don": 2123, "t": 1056, "stop": 2644,
        "'": 1005, ",": 1010, "!": 999, ".": 1012, "?": 1029,
        "bb": 22861, "cc": 10507, "##c": 2278, "dd": 20315, "##dd": 14141,
        "cafe": 7668, "naive": 15743,
        "世": 1745,
    }


def add_tok(i, content):
    return {"id": i, "special": True, "content": content, "single_word": False,
            "lstrip": False, "rstrip": False, "normalized": False}


def main():
    charsmap = make_charsmap()
    b64 = base64.b64encode(charsmap).decode("ascii")
    print("charsmap: %d bytes, %d b64 chars" % (len(charsmap), len(b64)))

    bert = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [add_tok(0, "[PAD]"), add_tok(100, "[UNK]"),
                         add_tok(101, "[CLS]"), add_tok(102, "[SEP]")],
        "normalizer": {"type": "BertNormalizer", "clean_text": True,
                       "handle_chinese_chars": True, "strip_accents": None,
                       "lowercase": True},
        "pre_tokenizer": {"type": "BertPreTokenizer"},
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [{"SpecialToken": {"id": "[CLS]", "type_id": 0}},
                       {"Sequence": {"id": "A", "type_id": 0}},
                       {"SpecialToken": {"id": "[SEP]", "type_id": 0}}],
            "pair": [{"SpecialToken": {"id": "[CLS]", "type_id": 0}},
                     {"Sequence": {"id": "A", "type_id": 0}},
                     {"SpecialToken": {"id": "[SEP]", "type_id": 0}},
                     {"Sequence": {"id": "B", "type_id": 0}},
                     {"SpecialToken": {"id": "[SEP]", "type_id": 0}}],
            "special_tokens": {
                "[CLS]": {"id": "[CLS]", "ids": [101], "tokens": ["[CLS]"]},
                "[SEP]": {"id": "[SEP]", "ids": [102], "tokens": ["[SEP]"]}},
        },
        "decoder": {"type": "WordPiece", "prefix": "##", "cleanup": True},
        # No "type" key (real files in this environment omit it): the engine
        # must infer WordPiece from the token->int vocab.
        "model": {"unk_token": "[UNK]",
                  "continuing_subword_prefix": "##",
                  "max_input_chars_per_word": 100,
                  "vocab": bert_vocab()},
    }

    albert = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [add_tok(0, "<pad>"), add_tok(1, "<unk>"),
                         add_tok(2, "[CLS]"), add_tok(3, "[SEP]")],
        "normalizer": {"type": "Sequence", "normalizers": [
            {"type": "Replace", "pattern": {"String": "``"}, "content": "\""},
            {"type": "Replace", "pattern": {"String": "''"}, "content": "\""},
            {"type": "NFKD"},
            {"type": "StripAccents"},
            {"type": "Lowercase"},
            {"type": "Precompiled", "precompiled_charsmap": b64},
        ]},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "WhitespaceSplit"},
            {"type": "Metaspace", "replacement": "▁",
             "add_prefix_space": True},
        ]},
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [{"SpecialToken": {"id": "[CLS]", "type_id": 0}},
                       {"Sequence": {"id": "A", "type_id": 0}},
                       {"SpecialToken": {"id": "[SEP]", "type_id": 0}}],
            "pair": [{"SpecialToken": {"id": "[CLS]", "type_id": 0}},
                     {"Sequence": {"id": "A", "type_id": 0}},
                     {"SpecialToken": {"id": "[SEP]", "type_id": 0}},
                     {"Sequence": {"id": "B", "type_id": 0}},
                     {"SpecialToken": {"id": "[SEP]", "type_id": 0}}],
            "special_tokens": {
                "[CLS]": {"id": "[CLS]", "ids": [2], "tokens": ["[CLS]"]},
                "[SEP]": {"id": "[SEP]", "ids": [3], "tokens": ["[SEP]"]}},
        },
        "decoder": {"type": "Metaspace", "replacement": "▁",
                    "add_prefix_space": True},
        # Pair-array vocab with real scores -> the engine infers Unigram
        # (same as the wheel's own inference for albert-base-v2).
        "model": {"unk_id": 1, "vocab": [
            ["<pad>", 0.0], ["<unk>", 0.0], ["[CLS]", 0.0], ["[SEP]", 0.0],
            ["▁", -10.0],
            ["▁hello", -5.0],
            ["▁world", -6.0],
            [",", -2.0],
            ["▁ab", -7.0],
            ["▁cd", -8.0],
            ["▁\"hi\"", -9.0],
            ["▁cafe", -11.0],
        ]},
    }

    with open(os.path.join(FIX, "wf_bert_tok.json"), "w", encoding="utf-8") as f:
        json.dump(bert, f, ensure_ascii=True, separators=(",", ":"))
    with open(os.path.join(FIX, "wf_albert_tok.json"), "w", encoding="utf-8") as f:
        json.dump(albert, f, ensure_ascii=True, separators=(",", ":"))
    print("wrote wf_bert_tok.json (%d bytes), wf_albert_tok.json (%d bytes)"
          % (os.path.getsize(os.path.join(FIX, "wf_bert_tok.json")),
             os.path.getsize(os.path.join(FIX, "wf_albert_tok.json"))))


if __name__ == "__main__":
    main()
