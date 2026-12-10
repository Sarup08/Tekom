# Tokeniser Subsystem

The tokeniser subsystem converts raw UTF-8 text into token IDs and back, using the
Hugging-Face `tokenizers` pipeline model:

```
normalizer → core tokeniser (pre-tokenization + merges) → post-processor (BOS/EOS)
```

Three core algorithms are supported and selected at load time — BPE, WordPiece, and
Unigram — plus a SentencePiece BPE engine for binary `.model` sidecars and a small
Unicode/UTF-8 toolkit.

> **Naming note:** the source folders use the American spelling `tokenizer`
> (`src/tokenizer/`, `include/tekom/tokenizer/`) even though the doc lives under
> `docs/subsystems/tokeniser/`. This doc follows the code and says "tokenizer".

## Where the code lives

| File | Role |
| --- | --- |
| `include/tekom/tokenizer/tokenizer.h` / `src/tokenizer/tokenizer.cpp` | `Tokenizer` orchestrator — the JSON-driven pipeline manager. |
| `include/tekom/tokenizer/tokenizer_base.h` | `ITokenizer` interface (encode/decode/type/vocab_size). |
| `include/tekom/tokenizer/normalizer.h` | `INormalizer` + Lowercase/UnicodeLowercase/StripAccents/Bert/Replace/Precompiled/Strip/Sequence normalizers. |
| `include/tekom/tokenizer/pretokenizer.h` | `IPreTokenizer` + Whitespace/Digits/Sequence pre-tokenizers. |
| `include/tekom/tokenizer/bpe_tokenizer.h` | Byte-level BPE tokenizer (GPT-2 byte encoding, LLAMA3 pre-tokenizer, `BPEOptions` for the HF pipeline). |
| `include/tekom/tokenizer/regex_split.h` / `src/tokenizer/regex_split.cpp` | `RegexSplitter` — the PCRE-subset regex engine (find/split with Isolated/Removed semantics) used by the HF `pre_tokenizer` Split stage and the LLAMA3 scanner. |
| `include/tekom/tokenizer/unicode_classes.h` / `src/tokenizer/unicode_classes.cpp` | Generated full-Unicode `\p{L}` / `\p{N}` / `\p{Mn}` range tables + `\s` predicate used by the BPE pre-tokenizer and the Bert/StripAccents normalizers (`std::regex` has no Unicode property classes). |
| `include/tekom/tokenizer/unicode_lowercases.h` / `src/tokenizer/unicode_lowercases.cpp` | Generated Unicode simple-lowercase table (1488 entries, wheel-probed) used by `UnicodeLowercaseNormalizer` / `BertNormalizer`. |
| `include/tekom/tokenizer/wordpiece_tokenizer.h` | WordPiece tokenizer (longest-match-first). |
| `include/tekom/tokenizer/unigram_tokenizer.h` | Unigram tokenizer (greedy longest-match; legacy flat schema + WordLevel). |
| `include/tekom/tokenizer/unigram_viterbi.h` / `src/tokenizer/unigram_viterbi.cpp` | HF `type:"Unigram"` core — Viterbi best path (pinned tokenizers 0.22.x `encode_optimized`). |
| `include/tekom/tokenizer/added_token_scan.h` | Shared leftmost-longest added-token scan (0.22.2 `SpecialSegmentIterator`) used by the BPE and Unigram-Viterbi cores. |
| `include/tekom/tokenizer/sentencepiece.h` / `src/tokenizer/sentencepiece.cpp` | SentencePiece BPE engine for binary `.model` files — self-contained: own `nmt_nfkc` normalization, BPE merge heap, byte-fallback post-pass, pinned `DecodeOptimized`. |
| `include/tekom/tokenizer/chat_template.h` / `src/tokenizer/chat_template.cpp` | Chat-template applier — a Jinja2-3.1.6-semantics renderer (oracle-verified vs python jinja2) + `build_chat_prompt` (the server's prompt builder). |
| `include/tekom/tokenizer/json_parser.h` | Standalone JSON parser used to load configs. |
| `src/tokenizer/utf8.cpp` | `utf8_decode` / `utf8_encode` / `utf8_validate`. |
| `src/tokenizer/{normalizer,pretokenizer,unicode_classes,unicode_normalization,bpe_tokenizer,wordpiece_tokenizer,unigram_tokenizer,sentencepiece}.cpp` | Implementations. |

## Build

Part of the `tekom` static library, always compiled. No external dependencies —
the JSON config loader is a hand-written `JsonParser` and text iteration goes
through the bundled UTF-8 helpers.

## Architecture

### 1. The orchestrator (`Tokenizer`)

`Tokenizer` is not itself a tokeniser; it owns four components and drives the
pipeline. It is created from a JSON config via `Tokenizer::from_file` /
`from_json`, which call `parse_from_json`. **Schema auto-detection** picks the
loader:

- **SentencePiece `.model` binary** — a case-insensitive `.model` suffix routes
  `from_file` to `SentencePieceTokenizer::from_file` before any JSON is read. The
  core is wrapped in the `Tokenizer` facade with the default (absent) normalizer /
  pre-tokenizer / post-processor, because the SPM engine owns its normalization
  end-to-end (the GGUF-aware overload delegates here; the `pre`/`model` hints are
  irrelevant for `.model`).
- **HuggingFace `tokenizer.json`** — the root has a `model` object with a
  `model.type` string → `parse_from_hf`. Some real files omit `model.type`;
  it is then inferred exactly as the 0.22.2 wheel does: `merges` ⇒ BPE;
  a `token → int` vocab ⇒ WordPiece; a `[[token, score], ...]` pair-array
  vocab ⇒ Unigram (this is how BERT and ALBERT sidecars load). Supports
  `BPE` (vocab + merges, `ignore_merges`, `added_tokens`, plus the optional
  `pre_tokenizer` / `normalizer` / `decoder` / `post_processor` objects),
  `WordPiece` (vocab + `unk_token` STRING → its vocab id [missing from the
  vocab is a load error], `unk_id` int as fallback,
  `continuing_subword_prefix`, `max_input_chars_per_word`, optional
  `pre_tokenizer` — see the WordPiece core section), `Unigram` (0.22.x schema:
  `vocab` as `[[token, score], ...]` pairs — a `{token: ...}` map form is
  accepted leniently with zero scores — `unk_id` u32/null, `byte_fallback`;
  encoded by the Viterbi best path, see the Unigram-Viterbi core below), and
  `WordLevel` (flat vocab, mapped onto `UnigramTokenizer` — greedy
  longest-match, UNK per code point, the VocabOnly behavior). A flat
  `string → int` root object (e.g. an HF `vocab.json`) also maps to
  `UnigramTokenizer`.
- **Legacy tekom custom schema** — the root has a `type` string
  (`bpe` / `wordpiece` / `unigram`) → the original dispatch below.

`parse_from_json` / `parse_from_hf` (both):

- For the HF path: `normalizer` accepts `null`, the bare forms `NFC` /
  `NFKC` / `NFD` / `NFKD` (real normalization, `unicode_normalization.*`),
  `BertNormalizer` (clean_text / handle_chinese_chars / strip_accents [null
  follows lowercase] / lowercase — pinned 0.22.2 bert.rs), `Sequence`
  (recurses over `normalizers`), `Replace` (`{String|Regex}` pattern),
  `StripAccents` (NFKD + drop `\p{Mn}`), `Lowercase` (Unicode simple case
  mapping, wheel-pinned table — distinct from the ASCII-only normalizer the
  GGUF bert path pins), and `Precompiled` (a sentencepiece
  `precompiled_charsmap`, base64; the Dart double-array trie is decoded and
  applied per code point, shortest prefix wins — see the gaps note on
  grapheme keys). Anything else throws. `decoder` must be `ByteLevel`
  (options parsed, not applied — decode never re-adds a prefix space),
  `Metaspace` (fully applied by the Unigram-Viterbi core), or `WordPiece`
  (BERT files; parsed for validation — `WordPieceTokenizer::decode` already
  joins `##` continuations and space-separates word starts); `post_processor`
  must be `ByteLevel` (validated, no-op), `RobertaProcessing`,
  `BertProcessing`, or `TemplateProcessing` — the template replaces the legacy
  BOS/EOS append in `encode` and is applied unconditionally (the engine always
  uses `add_special_tokens` semantics);
  `model.merges` accepts both the `[[a, b], ...]` (Qwen) and the
  `["a b", ...]` (Mistral-style, e.g. Cyber-Tiel) wire forms — in byte-level
  vocab strings the space byte is always `U+0120`, so the ASCII space in the
  string form can only be the separator.
- Reads `unk_token_id`, `bos_token_id`, `eos_token_id`, and the optional
  `add_bos` / `add_eos` booleans (`add_bos` is BPE only; both default to false —
  llama.cpp's `llama-bpe` hardcodes BOS-on-encode and never appends EOS, and this
  mirrors that: `MiniCPM5`'s tokenizer.json sets `"add_bos": true`. When `add_eos`
  is set, EOS is appended on encode).
- `encode(text)` runs the stages:
  1. **Normalizer** (if present) — transforms the text.
  2. **Core tokeniser** — runs on the whole text (pre-tokenization is the
     core's job; each core owns its pre-tokenizer).
  3. **Post-processor** — prepends BOS when `add_bos_` is enabled and its
     ID is > 0 (the legacy BPE `"add_bos": true` path disables it — the core
     owns the BOS there, so no double `<s>`); appends EOS only if `add_eos`
     was set (and its ID is > 0).
- `decode(tokens)` strips BOS/EOS, runs the core decoder, then returns the text.
  Whitespace is carried in the tokens themselves (GPT-2 byte char `U+0120` for
  byte-level BPE, `U+2581`/`' '` for SentencePiece, literal space tokens
  otherwise), so nothing is lost at the orchestrator (item 11, pinned by
  `test_decode_whitespace`).
  `decode(tokens, skip_special_tokens)` forwards the flag to the core (byte-level
  BPE and Unigram-Viterbi honor it — special added-token IDs are dropped; the
  other cores ignore it).
- `encode(text)` is LRU-cached (item 13): the key is the **normalized** text
  (every pipeline stage after the normalizer is a pure function of it) and the
  value is the final post-processed IDs; 1024-entry count bound, thread-safe,
  with an `encode_cache_stats()` size/hits/misses accessor. `encode_pair`
  deliberately bypasses the cache (its pair template differs).
- `decode_stream()` (item 14) — the streaming (chunked) decoder for generated
  tokens: `begin` / `append` / `finish` each return the text that became
  complete because of that call, and the concatenation of all returned strings
  is EXACTLY `decode(all tokens, skip_special_tokens)` for any chunking. A
  byte-chain BPE core emits settled lossy-decode units incrementally (only a
  sequence truncated at the chunk edge is held; a trailing EOS is held until a
  later chunk proves it is not the final token, matching the whole decode's
  strip). All other cores use a documented whole-decode fallback (begin/append
  return `""`; finish() returns the whole decode).

The core tokeniser is polymorphic through `ITokenizer`, so the orchestrator is
format-agnostic.

**`from_file(filepath, pre, model)`** — the GGUF-aware overload. `pre` / `model`
come from the GGUF `tokenizer.ggml.pre` / `tokenizer.ggml.model` metadata. Schema
auto-detection still decides the parser; the hints are informational for the
sidecar path — a tiktoken file is plain byte-level BPE with
`byte_fallback=false` (supported, see the BPE `BPEOptions` section), so no hint
is rejected. `llama_model::load_tokenizer` passes the metadata through.

**`from_gguf_file(path)` / `from_gguf(data)`** — the GGUF-embedded (no-sidecar)
build: a single assembly point that reads `GgufParser` metadata into
`GgufTokenizerData` and dispatches on `tokenizer.ggml.model`.
`llama_model::load_tokenizer` falls back to it when no sidecar exists and the
file is a `.gguf` (a build error becomes the load error).

- `tokenizer.ggml.pre` is a **plain string** in real GGUFs (gguf-py
  `add_tokenizer_pre` writes a string; verified on MiniCPM5-1B) but a string
  array per the GGUF spec — both forms are accepted.
- Model dispatch:
  - `gpt2` / `llama` / `tiktoken` → byte-level BPE with a preset pre-tokenizer
    (below). `model=llama` with a non-empty `tokenizer.ggml.scores` array is the
    Llama-4 SPM GGUF format → throw (use the HF sidecar).
  - `gemma4` → raw-UTF-8 BPE (see below). gemma4 GGUFs carry a placeholder
    `tokenizer.ggml.scores` array (all -1000.0); the BPE merge loop uses merge
    ranks only, so it is dropped. The gemma4 preset is forced by the model
    (the reference sets `tokenizer_pre = "gemma4"` explicitly; the key is
    absent from gemma4 GGUFs).
  - `bert` → WordPiece WPM, see the WordPiece core section (phantom-space
    greedy raw-subword matching, llama.cpp reference).
  - `vocab_only` → legacy flat vocab: each UTF-8 code point maps to its token
    (llama.cpp dropped this type); an absent code point throws.
- **gemma4 raw-UTF-8 BPE** (2026-11-29): `BPEOptions.raw_utf8` — pieces and
  merges run over raw UTF-8 (no GPT-2 byte encoding), the byte-level vocab
  check is skipped (raw UTF-8 by design), the pre-tokenizer is the newline
  split `[^\n]+|[\n]+` (spaces are escaped to U+2581 by a pre-tokenizer
  normalizer upstream — `ReplaceNormalizer(" ", "\xE2\x96\x81", false)`),
  `ignore_merges = false` (the merge loop always runs), and a newline-only
  word that is a single vocab entry is emitted as-is (the gemma4 fix of
  llama.cpp PR/21343). decode concatenates raw UTF-8 with U+2581 re-escaped as
  plain spaces (`llama_unescape_whitespace`). This is the gemma4 /
  granite-embed-multi-311m pre-type.
  - Empty token list, unknown model, or unknown `pre` → throw.
- Pre-preset map (llama.cpp's pre-tokenizer selection, pinned at main):
  - `llama-bpe` / `llama3` / `llama-v3` / `falcon3` / `falcon-h1` / `midm-2.0` /
    `jina-v5-nano` / `lfm2` → the built-in LLAMA3 scanner (null pre-tokenizer)
    + `ignore_merges` + `add_bos` default true.
  - `gpt2` / `gpt-2` / `phi-2` / `jina-es` / `jina-de` / `gigachat` /
    `jina-v2-es` / `jina-v2-de` / `a.x-4.0` / `mellum` / `modern-bert` / `mpt` /
    `olmo` / `jais` / `trillion` / `granite-docling` → the GPT2 regex
    (`'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)`).
  - `cl100k_base` → the tiktoken cl100k pattern (literal from
    `reference/tiktoken/tiktoken_ext/openai_public.py`).
  - `qwen2` / `deepseek-r1-qwen` / `kormo` / `f2llmv2` → QWEN2; `qwen35` →
    QWEN35 (letter runs may include `\p{M}` marks).
  - `deepseek-llm` → the llama.cpp `DEEPSEEK_LLM` set (six regexes: `[\r\n]`,
    a letter class over a wide literal codepoint range, a punctuation class,
    `\s+$`, a CJK/Hangul range, `\p{N}+`) — clean_spaces=false (no effect in
    tekom; the regexes carry the whitespace semantics). `ignore_merges` stays off.
  - `minicpm5` → two regexes (`\p{N}{1,3}` first, then the letter/punct
    pattern) + `ignore_merges`.
  - empty / `default` → llama.cpp's degraded 4-regex fallback (it warns that
    generation quality degrades).
  - unknown → throw.
  Multi-regex presets apply each regex in order over every current piece,
  **keeping matches and gaps** (a full partition, like llama.cpp
  `unicode_regex_split_stl`).
- Special-id defaults (metadata overrides; an id ≥ `n_tokens` is treated as
  absent): `gpt2` bos=11 eos=11; `llama` bos=1 eos=2 unk=0; `tiktoken` none;
  `bert` bos=101 eos=102 sep=102 unk=100 with `add_bos` / `add_sep` default
  true; `vocab_only` none.
- Special-token partition (A2a — llama.cpp `tokenizer_st_partition` semantics):
  every special id is emitted ATOMIC pre-BPE, never split by the pre-tokenizer.
  The special set = every `tokenizer.ggml.token_type` token with attribute
  CONTROL (3) / UNKNOWN (2) / USER_DEFINED (4), PLUS every id named in the
  GGUF metadata id keys (bos/eos/eot/eom/unk/sep/pad/mask/cls/fim_*).
  `tokenizer.ggml.token_type` is read in `from_gguf_file` and threaded through
  `GgufTokenizerData.token_type`; the BPE core then scans them atomically via the
  shared added-token trie (special=true). This is the fix for the S9 gap
  (`<|im_start|>` must never split into plain tokens). Decode skips specials via
  `special_ids_` when requested. Note: the GGUF has no
  `tokenizer.ggml.special_token_ids` key — token_type + the individual id keys
  are the real mechanism.
- BOS plumbing: BPE takes it through the core `BPEOptions.bos_id` (id-based,
  0 allowed; the orchestrator's `add_bos` stays off there); WPM / vocab_only
  take it through the orchestrator's `add_bos_` / `sep_id_`. Decode strips a
  leading BOS only when its id > 0 — an id-0 BOS decodes to its literal token
  text (matches llama.cpp).
- Gaps: `tokenizer.ggml.normalizer` is ignored; WPM lowercasing is ASCII-only
  (see the WordPiece core section); `clean_spaces` / per-model normalizers are
  not applied on the BPE path; BOS/EOS are never deduped.

### 2. Normalizers (`normalizer.*`)

`INormalizer::normalize` returns a `NormalizationResult` — transformed text plus
`byte_offsets`, where each output byte maps back to its source position. Offsets are
threaded through a `SequenceNormalizer` so downstream stages can still locate the
original input. Concrete normalizers:

- `LowercaseNormalizer` — lowercases ASCII `A–Z`; re-encodes other codepoints.
  Invalid UTF-8 → one U+FFFD per invalid input byte (exactly one byte consumed,
  so truncated/overlong sequences can neither loop nor drop bytes).
- `StripNormalizer` — trims leading/trailing whitespace (Unicode-aware).
- `SequenceNormalizer` — chains normalizers, composing their byte-offset maps.

### 3. Pre-tokenizers (`pretokenizer.*`)

`IPreTokenizer::pre_tokenize` returns `Split`s, each carrying `start`/`end` byte
positions in the original input plus the matched text. Concrete pre-tokenizers:

- `WhitespacePreTokenizer` — splits on Unicode whitespace; whitespace runs are kept
  as their own splits.
- `DigitsPreTokenizer` — keeps consecutive digits together, splits elsewhere
  (Unicode digits across many scripts are recognized).
- `SequencePreTokenizer` — chains pre-tokenizers.

All of them iterate via `utf8_decode`, so multi-byte codepoints are handled without
byte-level errors.

### 4. Core tokenisers

**BPE** (`bpe_tokenizer.*`) — byte-level, matches llama.cpp's `llama-bpe` exactly
- Pre-tokenization is the LLAMA3 regex
  `(?:'[sS]|...)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
  implemented as a hand-written codepoint scanner (C++ `std::regex` lacks
  `\p{L}`/`\p{N}` and the required lookaheads/backtracking). The `\p{L}` / `\p{N}` /
  `\s` tests come from the generated full-Unicode tables in `unicode_classes.*`
  (verified codepoint-for-codepoint against Python's `regex` module, which is the
  ground-truth oracle for the cross-validation corpus).
- Each pre-token piece is mapped through the GPT-2 `chars_to_bytes` byte table
  (identity for printable ASCII, `U+0100..U+0142` for the rest, including space →
  `U+0120`), so pieces are strings of "byte characters" and merges never cross
  byte boundaries.
- `encode` fast path: if the whole byte-encoded piece is in the vocab it is one
  token (the `ignore_merges` behavior); otherwise `bpe_merge` runs the
  leftmost-min-rank merge loop as a deterministic min-heap keyed
  (rank, leftmost origin) with lazy invalidation — the same merge order as the
  reference at O(n log n).
- `merge_rank_` is an `unordered_map<string, size_t>` keyed by the **concatenation** of the
  pair (`left + right`); every merge entry from the JSON is ranked with no
  vocabulary filter (llama.cpp behavior — three LaTeX-escape merges in MiniCPM
  have results outside the vocab and can only ever terminate as UNK).
- Final pieces not in the vocab emit `unk_token_id`.
- The constructor validates that every vocab piece is made of GPT-2 byte
  characters and throws at load time otherwise (a non-byte-level vocab would
  otherwise silently degrade to UNK runs).
- `decode` maps each ID through the inverse vocab and back through
  `bytes_to_chars` (byte-character → raw UTF-8 byte); the BOS token is skipped
  by ID when `bos_token_id` was supplied, by the `<s>` string otherwise.
  `bytes_to_chars`/`chars_to_bytes` are the inverse pair of the GPT-2 table.

**BPE `BPEOptions` — the HF `tokenizer.json` path** (loaded via
`Tokenizer::parse_from_hf`, see the orchestrator section):
- `pre_tokenizer` — a pluggable `std::vector<std::string>(const std::string&)`
  built from the HF `pre_tokenizer` object (a `Sequence` of stages, or a single
  stage; each stage turns a piece into pieces, in order). `Split` compiles its
  `pattern.Regex` through `RegexSplitter` with `Isolated`/`Removed` behavior
  (and `invert` = behavior flip); `WhitespaceSplit` splits at each Unicode
  whitespace char with the delimiters removed (a `\s` Removed split — t5's first
  stage); `Metaspace` replaces `' '` with its replacement char, prepends it per
  `prepend_scheme` (always/first/never; `add_prefix_space:false` with any other
  scheme is a load error, as in the reference deserializer), then splits on the
  replacement char merged-with-next (text before the first delimiter drops; t5's
  second stage); `ByteLevel` records `add_prefix_space` and, for
  `use_regex=true`, the GPT-2 bitcannon regex split — applied after the stages,
  before the prefix space (oracle-equivalent to the reference's prefix-then-split
  order; real gpt2.json validates it); `FixedLength` chunks each piece into
  `length` unicode chars (default 5; length 0 = whole piece — the CLM stage). A
  `null`/absent `pre_tokenizer` means the whole text is one piece (HF semantics)
  — deliberately **not** the legacy LLAMA3 scanner.
- `ignore_merges` — HF default `false` (always run the merge loop, even when the
  whole piece is in the vocab — pinned `tokenizers` v0.22.2 semantics); the legacy
  tekom schema keeps the `true` fast path.
- `byte_fallback` (HF default `false`) + `unk_token` — a final piece outside the
  vocab is resolved **per char** (pinned 0.22.2 `merge_word`): a char in the
  vocab keeps its own id; else `byte_fallback` emits the char's UTF-8 bytes as
  `<0xXX>` ids (UPPERCASE hex, all-or-nothing per char — a byte char may be 2
  UTF-8 bytes: `U+010A` → `<0xC4><0x8A>`, not `<0x0A>`); else the `unk_token` id
  (a STRING piece resolved through the vocab — absent from the vocab is a load
  error); with no `unk_token` the char is silently dropped. The legacy
  one-unk-per-piece behavior (llama.cpp) is unchanged on the embedded path. On
  files the reference accepts, the per-char result is ID-identical to it (the
  wheel rejects at load any merge whose result is outside the vocab, so missing
  pieces only occur on wheel-rejected files).
- `continuing_subword_prefix` / `end_of_word_suffix` — null or empty in every
  real file (whisper/qwen carry `""`); non-empty is a load error rather than an
  approximation (pinned: applied per char before merging).
- **tiktoken files are plain `type:"BPE"` + `byte_fallback:false`** with
  `pre_tokenizer` `Sequence[Split(pattern), ByteLevel(use_regex=false)]` (the
  `ByteLevel` stage always byte-encodes with the GPT-2 table; `use_regex` only
  gates the GPT-2 regex split) — they load through this path with no tiktoken-
  specific engine (oracle-verified against python `tiktoken` on the
  `tk_a`/`tk_b` cl100k/o200k fixtures, `test_tiktoken`).
- `added_tokens` — the HF `added_tokens` list. When non-empty, `encode` first
  does a leftmost-longest scan of the (normalized) text over an added-token
  codepoint trie (shared `added_token_scan.h`, used by the Unigram-Viterbi core
  too), emitting matched token IDs and sending the unmatched gaps to the
  pre-tokenizer (pinned 0.22.2 pipeline order). `special` is only consulted by
  `decode(skip_special_tokens)`. Boundary flags are honored: `single_word` (both
  adjacent chars must not be unicode `\w` = letter/digit/`_`, else the match is
  discarded and the scan jumps past it — no shorter-prefix retry), `lstrip` /
  `rstrip` (absorb the adjacent whitespace run), and `normalized` (when false,
  the content is run through the normalizer at load, as the reference does).
- `decode(tokens, skip_special_tokens)` — the pinned ByteLevel `decode_chain`: per
  token, if **every** character is a GPT-2 byte-table character, map each to its
  byte; otherwise emit the token's raw UTF-8 bytes (this is how the control-byte
  special tokens such as e-o-f / i-m-start round-trip). Concatenate, then lossy
  UTF-8-decode (invalid sequences → U+FFFD, matching `errors='replace'`). The
  decoder's `add_prefix_space` is ignored (oracle-verified: decode never re-adds a
  prefix space). `skip_special_tokens=true` drops the IDs in `special_ids_` first.
  A file with **no decoder** uses the 0.22.2 default instead: the token strings
  joined with a single space (oracle-verified).
- `vocab_size()` — legacy = base `vocab_.size()` (unchanged); with added tokens =
  `max(base max id, max added id) + 1`.

**WordPiece** (`wordpiece_tokenizer.*`)
- Longest-match-first greedy decoding (Max Subword Algorithm). `split_word` tries
  prefixes longest-to-shortest; subsequent subwords are looked up with the
  continuation marker (default `##`) prepended.
- On a no-match, `split_word` emits the unk ID and advances **one full UTF-8 code
  point** (test the lead-byte classes longest-first: `0xF0`→4, `0xE0`→3, `0xC0`→2,
  else 1), so an unknown multi-byte character is one UNK, not one per fragment
  byte (T1.1).
- `decode` joins continuations without a space and separates word starts with a
  single space.
- **GGUF-embedded mode** (`gguf_wpm=true`, the `from_gguf` `model=bert` path —
  mirrors llama.cpp `llm_tokenizer_wpm_session` pinned at main): real bert
  GGUFs bake the markers into the stored token text (word-start tokens carry
  the `▁` phantom space; continuation tokens may be bare), so the marker
  synthesis above would miss them. Instead:
  - `encode` first runs llama.cpp's word preprocessing: whitespace ends a
    word; a punctuation / ASCII symbol (`< 0x7F`) / CJK code point becomes a
    single-char word; NUL / U+FFFD / control code points drop. Lowercasing is
    the ASCII-only normalizer applied upstream (Unicode lowercasing,
    strip_accents, clean_text, handle_chinese_chars are not applied).
  - Subwords are greedy longest matches over the **raw substrings** of
    `▁ + word` (candidate length capped at the longest vocab token); no
    `##` is synthesized. An unmatched fragment discards the whole word, which
    yields a single unk.
  - `decode` unescapes `▁` to a space (leading space stripped); the unk token
    and bare continuation tokens pass through verbatim (llama.cpp keeps `##`
    in decoded text too — no test coverage; parity with the reference).
  - Verified against the nomic-embed-text-v1.5 GGUF (30522 vocab): 5 corpus
    texts encode to exactly the HF-sidecar wheel ids (continuations like
    `##45`/`##1` stored bare in the GGUF).
- **HF sidecar mode** (`drop_word_on_oov=true`, the `parse_from_hf`
  `WordPiece` path — pinned tokenizers 0.22.2 `WordPiece::tokenize`):
  - `unk` = `model.unk_token` (a STRING; its id comes from the vocab, and a
    token missing from the vocab is a load error) or `model.unk_id` (int
    fallback); `continuing_subword_prefix` (default `##`) and
    `max_input_chars_per_word` (default 100) come from the file.
  - **Whole-word UNK**: a word longer than `max_input_chars_per_word`
    CODE POINTS, or a word with any OOV fragment, is ONE unk (there is no
    per-char or fused-UNK mode in 0.22.2). Candidates are the full word
    remainder shrunk by one code point at a time — char-exact, not
    byte-capped.
  - `pre_tokenizer` is the file's (`BertPreTokenizer` = split on Unicode
    whitespace [removed] then isolate each punctuation char in every piece —
    including `^` and `` ` ``, which are Sk, not `\p{P}`; any other stage
    from the pluggable set works). No `pre_tokenizer` = whitespace split.
  - Verified against the pinned 0.22.2 wheel on the real
    `bert-base-uncased` sidecar (WordPiece; bare vocab, no `▁` markers) and
    `albert-base-v2` (loaded as Unigram — the wheel infers the same): 56/56
    texts encode to exactly the wheel ids, and the committed
    `wf_bert`/`wf_albert` fixtures (test_wordpiece_hf) pin 20 more.

**Unigram-Viterbi** (`unigram_viterbi.*`) — the HF `type:"Unigram"` core
(pinned tokenizers 0.22.x `encode_optimized`, deterministic alpha=0 path;
oracle-verified against the 0.22.2 wheel on the `uv_a`–`uv_d` corpora):
- `encode` = added-token scan (when the file has `added_tokens`) → pre-tokenizer
  → Viterbi best path over each piece: DP over UTF-8 byte positions; candidates
  are vocab tokens matching a prefix, in increasing length (a map prefix-extension
  is an exact equivalent of the reference trie walk); a node updates only on a
  STRICTLY better score; a node's candidates arrive longest-first (earliest
  start position first), so a tie keeps the LONGEST candidate. No vocab
  token for the next char adds one UNK edge scored `min_score − 10`; missing
  `unk_id` there is an encode error, and a strictly better path already landing
  on the same node suppresses the insertion (matching the reference).
- Backtrack fuses consecutive UNKs into one string; result strings map to ids:
  vocab hit → its id; miss (only fused-UNK strings) → per-byte `<0xXX>` ids when
  `byte_fallback` covers every byte (UPPERCASE hex), else one unk id (error if
  there is no `unk_id`).
- `decode` (pinned 0.22.2 `decode_tokens`): out-of-range ids drop silently;
  special added-token ids drop under `skip_special_tokens`; added-token content
  overrides the model string at the same id; then the decoder — no decoder: join
  the strings with a single space; `Metaspace`: every replacement char becomes
  `' '`, except all occurrences in the first decoded token, which drop when
  `prepend_scheme` is not `never`.
- Constructor validation mirrors the reference `Unigram::from()`: `unk_id` with
  an empty vocab, an out-of-range `unk_id`, and empty or duplicate token strings
  throw.

**Unigram (legacy greedy)** (`unigram_tokenizer.*`) — the flat tekom
`type:"unigram"` schema and the HF `WordLevel` mapping:
- Greedy longest-match: at each byte position it extends a candidate character by
  character until the longest vocab match is found; on no match it emits the unk ID
  and advances one codepoint.
- Constructor rejects empty/`text`, duplicate token strings, and duplicate IDs.

**SentencePiece BPE** (`sentencepiece.*`) — for binary `.model` sidecars
(pinned sentencepiece 0.2.2 semantics, oracle-verified against the SPM wheel):
- `parse_spm_model` reads the `ModelProto` wire format with a minimal proto2
  reader (pieces, `trainer_spec` `model_type`/`byte_fallback`/`unk_surface`,
  `normalizer_spec` name + the three bool flags — proto2 omits default-true bools
  from the file, so absent flags read as true). Load-time validation mirrors SPM:
  non-empty, NUL-free, unique pieces; at most one `<unk>`; byte pieces only when
  `byte_fallback` (then all 256 `<0xXX>` must be present); and `<unk>` or
  `byte_fallback` required. Unsupported (throws loudly): non-BPE `model_type`,
  normalizer names other than `nmt_nfkc`/`identity`/absent, non-empty
  denormalizer specs.
- `encode` = normalize → BPE model → processor post-pass:
  - **`nmt_nfkc` normalizer**: tekom's real NFKC (cross-char composition, with the
    SPM-specific FULLWIDTH TILDE `U+FF5E` exclusion restored via the origin-index
    map) + the NMT code-point map (a fixed Unicode-whitespace set → `' '`;
    controls `0x01–0x08`, `0x0B` — VT is dropped, not whitespace — `0x0E–0x1F`,
    `0x7F`, `0x8F`, `0x9F` dropped) + the NMT whitespace rules (drop the leading
    run, prepend the space symbol, collapse internal runs to one, strip the
    trailing run; the symbol is `U+2581` when `escape_whitespaces`, else `' '`).
  - **BPE model**: initial split is the longest `USER_DEFINED` prefix (frozen —
    never merged) else one UTF-8 char; the merge heap is keyed (piece score
    desc, leftmost) with lazy invalidation by node versions (the node-pool
    machinery of the HF BPE core); a pair merges only when its concatenation is a
    vocab piece of type NORMAL/USER_DEFINED/UNUSED (CONTROL/UNKNOWN/BYTE results
    never merge). UNUSED merge results are recorded in `rev_merge`, and final
    UNUSED pieces are re-segmented through it (left-first pre-order, depth-capped
    at 100 like the reference).
  - **post-pass**: an OOV char (id == `unk_id`) becomes its UTF-8 bytes as
    `<0xXX>` piece IDs when `byte_fallback` is on, else a UNK token with
    consecutive UNKs fused into one; CONTROL pieces pass through and reset the
    UNK run.
- `decode` (pinned `DecodeOptimized`): byte pieces accumulate in a byte queue
  flushed as UTF-8 (invalid/incomplete bytes → one U+FFFD each) at the next
  non-byte piece and at the end; CONTROL ids are skipped; the leading space symbol
  is consumed on the first piece (and never yields a leading space when
  `remove_extra_whitespaces` is on); remaining space symbols become `' '`; an UNK
  id emits `unk_surface` (default `" ⁇ "`).
- `vocab_size()` is the piece count.

### 5. UTF-8 helpers (`utf8.*`)

`utf8_decode(pos, valid)` returns a `uint32` codepoint and validates overlong
encodings, continuation bytes, surrogate ranges, and the max codepoint.
`utf8_encode` is the inverse (rejects surrogates). `utf8_validate` scans a full
string. These are the standard toolkit for Unicode iteration across the
subsystem (the BPE core keeps a small local scanner of its own).

### 6. Regex splitter (`regex_split.*`)

`RegexSplitter` is a small, self-contained PCRE-subset engine (no external
regex library) that the HF `pre_tokenizer` Split stage and the LLAMA3 scanner
share. It supports the constructs the real Qwen / Cyber-Tiel / GPT-2
pre-tokenizer patterns use: alternation, `(?i:...)` scoped case-insensitivity,
`\p{L}` / `\p{N}` / `\p{M}` / `\s` / `\S` property classes (via the
`unicode_classes.*` tables), lookaheads, greedy `+`/`*`/`{n,m}` quantifiers, and
character classes. It **throws** on unsupported constructs (the `.` wildcard,
ranges involving `\p`/`\s` classes, inverted class ranges like `[z-a]`,
empty character classes `[]`/`[^]`, other group
extensions) rather than approximating them.

- `find(text)` returns the leftmost-first match spans (byte offsets), including
  the trailing empty match `finditer` reports at end-of-string.
- `split(text, behavior)` applies a `Split`: `Isolated` keeps the matched
  pieces, `Removed` keeps the unmatched gaps. The two are complementary and
  reassemble the input.
- Edge-case parity (verified against Python's `re`): an empty group body
  (`(?:)` / `()`) is a zero-width no-op that continues the pattern tail — it
  never ends the match early — and a quantified zero-width assertion
  (`(?=a)+`, `(?!a)*+`) matches empty, with one repetition satisfying the
  quantifier minimum.
- **Backtracking budget (audit R2):** one `find()` / `split()` call may do at
  most `100_000 + 200 × codepoint_count` matcher steps, hard-capped at
  `50_000_000`. The VM is quadratic on hostile pattern×text combos (`a*b` over
  N a's with no b); instead of hanging like Python's `re`, it throws
  `std::runtime_error("regex backtracking budget exceeded")`. Legit tokenizer
  patterns (class quantifiers) do linear work and stay far under the cap.

It is a move-only pimpl (the compiled matcher state is non-copyable); `find` /
`split` are the only public entry points.

### 7. JSON config parser (`json_parser.h`)

A self-contained JSON parser (no external library) used to load tokenizer
configs (including the multi-megabyte HF `tokenizer.json`). It exposes
`JsonValue` with `is_object`, `is_array`, `as_string`, `as_int(default)`,
`as_bool(default)`, and `as_object` iteration. String escapes decode `\uXXXX`,
and a **UTF-16 surrogate pair** (`\uD83D\uDE00`) is combined into the astral
code point as 4-byte UTF-8 (T1.2) — this is how the committed HF corpus
fixtures (written with `ensure_ascii`) carry emoji and control-byte special
tokens. The IR Safetensors parser defines its own minimal local JSON parser, so
this one serves the tokenizer loader only.

### 8. Chat-template applier (`chat_template.h`)

`chat_template.h` / `chat_template.cpp` (2026-11-28): a Jinja2-3.1.6-semantics
renderer for the model's `tokenizer.chat_template` (embedded in the GGUF metadata
by the llama.cpp convention, or in a sibling `tokenizer_config.json`). It renders
the message array → the prompt string the server tokenizes.

Implemented surface (pinned against the jinja2 3.1.6 source; oracle-verified
byte-identical against python jinja2 on the real GGUF chat templates
(12/12 single-message and 11/11 multi-message, 2026-11-28):

- Structural tags: `{%- set %}` (inline + `{%- set x %}...{%- endset %}` block-set),
  `{% for %}`/`{% if %}`/`{% elif %}`/`{% else %}`/`{% endif %}`/`{% endfor %}`,
  `{%- generation %}...{%- endgeneration %}` (transparent, HF-style),
  `{%- macro %}/{%- endmacro %}` (positional/keyword args, defaults, recursion),
  `{%- block %}`-family is not supported (none of the real templates need it).
  `{# comments #}` are dropped.
- Expressions: string/number/bool/none/list/tuple/dict literals, attribute
  access (`.a`, dot-paths), subscript (`['k']`, `[0]`, numeric index into arrays),
  slices (`a[1:]`, `a[::-1]` — full Python slice semantics incl. negative steps),
  string concat `+`/`~`, comparisons (`==`/`!=`/`<`/`<=`/`>`/`>=`), `in`/`not in`,
  `and`/`or`/`not` (short-circuit, operand-value semantics), unary `-`, binary `**`,
  `+ - * / // %`, conditional expressions (`a if c else b`), parentheses.
- Filters: `trim`/`lstrip`/`rstrip` (char-set args), `upper`/`lower`/`capitalize`/
  `title`, `length`, `string`, `join`, `first`/`last`, `default` (incl.
  `boolean=`), `replace`, `tojson` (kwargs `indent`/`sort_keys`/`separators`/
  `ensure_ascii`, html-safe escaping, Python-style repr for non-JSON-safe values),
  `dictsort` (`case_sensitive`/`by`/`reverse`), `min`/`max` (incl. `attribute`,
  `case_sensitive`), `map` (filter-name or `attribute=`), `selectattr`, `items`,
  `list`, `first`, `int`/`float`, `safe`, `sort`, `reverse`.
- `is` tests: `defined`/`undefined`/`none`/`boolean`/`true`/`false`/`integer`/
  `float`/`number`/`string`/`mapping`/`sequence`/`iterable`/`escaped`/`in`/`sameas`/
  `divisibleby`/`odd`/`even`/`lower`/`upper` (+ `not` prefix).
- Builtins: `raise_exception`, `strftime_now(fmt)`, `range`, `dict`, `namespace`,
  `min`, `max`, `len`.
- Context: `messages` (array of objects with `role`/`content` — string content;
  extra keys are NOT currently passed by the renderer), `add_generation_prompt`,
  `add_special_tokens`, plus any extras from `template_kwargs_json` (2026-12-10,
  ADR 0014): the server forwards the request's `chat_template_kwargs` object
  verbatim and the renderer parses it into context variables (scalars, arrays and
  objects alike; malformed JSON throws loudly). Extras merge AFTER the built-ins,
  so a same-named kwarg overrides them (upstream's extra_context order) — this is
  how `reasoning_effort` / `enable_thinking` / `tools` reach templates like
  Inkling-2's. Model-derived context upstream also injects (`bos_token`,
  `eos_token`) is still not supplied and resolves to `undefined`. Templated
  variables the template expects beyond all of that render with empty/falsy
  values rather than erroring. Missing mapping keys read through attribute access
  resolve to `undefined`; `.get()` returns `None` (jinja2 semantics).
- Loop variables: `loop.index`/`index0`/`length`/`first`/`last`/`previtem`/`nextitem`
  (by filtered position).
- `None`/`Undefined` distinction: explicit `none` (renders "None", fails iteration)
  vs missing key/attribute (renders "", iterates empty). Missing mapping keys
  return `None` through `.get()` but `Undefined` through attribute access —
  matching jinja2.

Structural tags outside the implemented set still fail loudly with
`std::runtime_error` naming the construct (e.g. `{% include %}`).
Unsupported arbitrary named filters/expressions fail the same way.

The server calls `build_chat_prompt(template, messages, template_kwargs_json)`
(`src/server/server.cpp`), which renders through the template when one is
available and returns the legacy hardcoded `role: content\n` format otherwise
(demo mode, or a rendering failure — including invalid `chat_template_kwargs`,
whose loud renderer throw is swallowed here; the failing message stays available
through `render_chat_template`).

## How a computation flows

```
input text (UTF-8)
      │  Tokenizer::encode
      ▼
INormalizer::normalize        # lowercasing / stripping, byte offsets tracked
      ▼
IPreTokenizer::pre_tokenize   # whitespace / digit splits
      ▼
core ITokenizer::encode       # bpe_encode / split_word / unigram viterbi / unigram longest-match / spm bpe
      ▼
apply_post_processor          # prepend BOS, append EOS
      ▼
token IDs (uint32_t)
```

## Gaps / caveats

- **The BPE pre-tokenizer is a hand-rolled equivalent of the LLAMA3 regex**, not a
  regex engine. It was validated against Python's `regex` module on the 5896-case
  `regex_cases.json` oracle fuzz (Qwen / Cyber-Tiel / GPT-2 patterns); a behavioral
  difference would show up there first.
- **Three MiniCPM merges have results outside the vocab** (LaTeX escapes
  `\\n`, `\\nu`, `\\neq`). They are ranked and can fire: the legacy/embedded
  path emits one UNK for the merged piece (identical to llama.cpp); the HF
  JSON path resolves the missing piece per char (see the `BPEOptions`
  section). The 0.22.2 wheel rejects such files at load ("Token `ac` out of
  vocabulary"), so the corner is only reachable on files the wheel won't load.
- **GGUF-embedded BPE atomizes special tokens** (fixed 2026-11-28, A2a): every
  CONTROL / UNKNOWN / USER_DEFINED typed token plus every GGUF-named special id
  is emitted ATOMIC pre-BPE (the added-token trie), so Qwen2/3's `<|im_start|>`
  no longer BPE-splits. Caveat noted in the A2a section: `tokenizer.ggml.normalizer`
  is ignored; `clean_spaces` / per-model normalizers are not applied on the
  BPE path. (Superseded from the 2026-11-11 era gap entry; the remaining known
  gaps are in the list below.)
- **The tiktoken preset patterns/specials are engine constants only on the
  GGUF-embedded path.** The HF `tokenizer.json` path fully supports tiktoken
  files (see the BPE `BPEOptions` section); `from_gguf` wires the cl100k
  pattern as an engine constant for `pre=cl100k_base` (the o200k pattern and
  the per-model special ids are not wired yet).
- **Streaming decode holds the final fed token (byte-chain path).** A token
  only counts as the trailing EOS if it is the LAST token of the sequence, so
  `decode_stream` keeps that token's bytes back until the next chunk proves it
  was not final (or finish() drops it) — streamed output can lag the token
  stream by one token. Fallback cores (non-byte-chain) return no text until
  finish(). Chunked output is otherwise byte-exact to the whole decode for
  every split (incl. malformed byte streams — `test_decode_stream`).
- **Unigram-Viterbi is deterministic best-path only.** The `tokenizers` Unigram
  model also has NBest (`alpha > 0`) and sampling modes; tekm implements the
  deterministic alpha=0 path (what `encode()` returns by default). The map-form
  `vocab` is accepted leniently (the wheel rejects it) with zero scores.
- **`Precompiled` normalizer is applied per code point, not per grapheme
  cluster.** The sentencepiece Dart double-array is walked byte-by-byte from
  each code-point start (first/shortest prefix wins), so charts whose keys
  span multiple code points (grapheme-cluster keys, as sentencepiece itself
  supports) can miss. Real SPM charts in the wild (BERT/ALBERT) use
  single-code-point keys only, and the wheel's ALBERT file is covered
  (56/56 parity incl. its five-mapping charsmap); no corpus has ever needed
  multi-code-point keys.
- **WordPiece `max_chars_per_word` (legacy path)** caps prefix length; unknown
  prefixes fall back to the unk ID one character at a time. The HF sidecar
  path instead yields ONE whole-word unk (see the WordPiece section).
- **`json_parser.h`** is a known high-complexity hotspot (cognitive complexity ≥ 18).
- **`FixedLength` is assumed to be the last pre-tokenizer stage** (the only shape in
  real sequences, e.g. `[ByteLevel, FixedLength]`); a stage after it would run on
  the chunks, which real files never do. `shortcut:` run later stages per chunk
  when a real file places FixedLength mid-sequence.
- **`RegexSplitter` is a PCRE subset.** The `.` wildcard, ranges involving
  property classes, inverted class ranges, empty character classes
  (`[]`/`[^]`), and other group extensions throw; the
  supported set (incl. lazy quantifiers, unscoped flags, `\P{...}`, and
  empty-brace quantifiers `a{}`/`a{,}` accepted as `a{0}`/`a{0,}`, matching
  Python) is pinned by the 5896-case `regex_cases.json` oracle fuzz
  (Qwen / Cyber-Tiel / GPT-2 patterns).
- **The ByteLevel decoder's `add_prefix_space` is ignored** on decode
  (oracle-verified); the Metaspace decoder applies its prepend scheme instead
  (first-token replacement drop).
- **One known divergence from the `tokenizers` 0.22.2 oracle.** 0.22.2's
  fold-optimized BPE engine encodes `x<U+2000>y` as `[87, 373, 224, 88]`, whose
  final token is the byte char for `0x82` — a byte absent from the input — and
  decoding those ids yields `U+2002` (lossy). Canonical BPE merges the byte chars
  `[â, Ģ, Ģ] → [âĢ, Ģ]` (ids `[87, 373, 222, 88]`) and round-trips exactly; an
  independent classic-BPE implementation confirms this is the only divergent case
  in the 390-case corpus. tekom follows the canonical lossless result; the corpus
  generator carries a documented correction (see `gen_hf_corpus.py:CORRECTIONS`)
  that applies only when the oracle produces the known-bad ids.
- **SentencePiece engine covers BPE only.** UNIGRAM/WORD/CHAR `model_type`s,
  normalizer names other than `nmt_nfkc`/`identity`/absent, and non-empty
  denormalizer specs throw at load; there is no NBest encode and no BPE-dropout
  sampling (the deterministic `alpha=0` path only).
- **HF validation against real tokenizers.** `tests/tokenizer/test_hf_corpus.cpp`
  loads the real Qwen3.8-27B / Cyber-Tiel `tokenizer.json` files (local HF cache,
  overridable via `HF_TOKENIZER_QWEN` / `HF_TOKENIZER_CYBER`) and checks
  encode ids + both decode variants + `vocab_size` against the committed corpora
  (195 cases/model, `gen_hf_corpus.py`, oracle `tokenizers` 0.22.2). It
  self-skips (and passes) when the real tokenizer files are absent, so fresh
  checkouts stay green.

## Integration

`llama_model::load_tokenizer` (`src/model/llama_model.cpp`) is the primary caller: it
finds the tokenizer file with `ModelLoader::find_tokenizer_file` (from the **IR**
subsystem) and loads it with the GGUF-aware `Tokenizer::from_file(path, pre, model)`
(passing the `tokenizer.ggml.pre` / `.model` metadata), storing the vocab size on the
model. The tokeniser sits between the IR/model layers and the runtime, so every
prompt that enters the engine passes through this pipeline.

### HTTP server

`llama_server` (`src/server/server.cpp`) routes `tokenize()`/`detokenize()` through the
model's real tokenizer via `llama_model::tokenizer()` (`real_tokenizer()`) whenever a
model with a loaded tokenizer is present.

Chat prompt building (`/v1/chat/completions` + `/v1/messages`): when the model carries
a chat template (`llama_model::meta().chat_template` — the embedded GGUF
`tokenizer.chat_template` or a sibling `tokenizer_config.json`), the prompt is
rendered through it via `build_chat_prompt` (`add_generation_prompt=true`). Otherwise —
and on a rendering failure — the server falls back to the legacy hardcoded
`role: content\n` format. Tokenization therefore uses the real
BPE/WordPiece/Unigram pipeline for prompt encoding and response decoding. When no model
is loaded the server falls back to a simplified identity/hash tokenizer (demo mode); a
model that is loaded but has no available tokenizer raises an explicit error instead of
silently reverting. `start_async()` loads the model's tokenizer at startup and warns
only when the tokenizer vocab size **exceeds** the model `n_vocab` (HF GGUFs pad
`n_vocab` to a round number above the tokenizer vocab, so tokenizer `<` `n_vocab` is
the normal case).
