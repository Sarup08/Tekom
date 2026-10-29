# Tokeniser Subsystem

The tokeniser subsystem converts raw UTF-8 text into token IDs and back, using the
Hugging-Face `tokenizers` pipeline model:

```
normalizer → pre-tokenizer → core tokeniser → post-processor (BOS/EOS)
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
| `include/tekom/tokenizer/normalizer.h` | `INormalizer` + Lowercase/Strip/Sequence normalizers. |
| `include/tekom/tokenizer/pretokenizer.h` | `IPreTokenizer` + Whitespace/Digits/Sequence pre-tokenizers. |
| `include/tekom/tokenizer/bpe_tokenizer.h` | Byte-level BPE tokenizer (GPT-2 byte encoding, LLAMA3 pre-tokenizer, `BPEOptions` for the HF pipeline). |
| `include/tekom/tokenizer/regex_split.h` / `src/tokenizer/regex_split.cpp` | `RegexSplitter` — the PCRE-subset regex engine (find/split with Isolated/Removed semantics) used by the HF `pre_tokenizer` Split stage and the LLAMA3 scanner. |
| `include/tekom/tokenizer/unicode_classes.h` / `src/tokenizer/unicode_classes.cpp` | Generated full-Unicode `\p{L}` / `\p{N}` range tables + `\s` predicate used by the BPE pre-tokenizer (`std::regex` has no Unicode property classes). |
| `include/tekom/tokenizer/wordpiece_tokenizer.h` | WordPiece tokenizer (longest-match-first). |
| `include/tekom/tokenizer/unigram_tokenizer.h` | Unigram tokenizer (greedy longest-match). |
| `include/tekom/tokenizer/sentencepiece.h` / `src/tokenizer/sentencepiece.cpp` | SentencePiece BPE engine for binary `.model` files — self-contained: own `nmt_nfkc` normalization, BPE merge heap, byte-fallback post-pass, pinned `DecodeOptimized`. |
| `include/tekom/tokenizer/json_parser.h` | Standalone JSON parser used to load configs. |
| `src/tokenizer/utf8.cpp` | `utf8_decode` / `utf8_encode` / `utf8_validate`. |
| `src/tokenizer/{normalizer,pretokenizer,unicode_classes,bpe_tokenizer,wordpiece_tokenizer,unigram_tokenizer,sentencepiece}.cpp` | Implementations. |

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
  `model.type` string → `parse_from_hf`. Supports `BPE` (vocab + merges,
  `ignore_merges`, `added_tokens`, plus the optional `pre_tokenizer` /
  `normalizer` / `decoder` / `post_processor` objects), `WordPiece` (vocab +
  `unk_id`), `Unigram` (`pieces` + `unk_id`), and `WordLevel` (flat vocab,
  mapped onto `UnigramTokenizer` — greedy longest-match, UNK per code point, the
  VocabOnly behavior). A flat `string → int` root object (e.g. an HF `vocab.json`)
  also maps to `UnigramTokenizer`.
- **Legacy tekom custom schema** — the root has a `type` string
  (`bpe` / `wordpiece` / `unigram`) → the original dispatch below.

`parse_from_json` / `parse_from_hf` (both):

- For the HF path: a `null`/`NFC`/`NFKC` `normalizer` is accepted (real
  normalization is a documented pass-through — see Gaps); `decoder` must be
  `ByteLevel` (its options are parsed, not applied — decode never re-adds a
  prefix space); `post_processor` must be `ByteLevel` (no-op for single
  sequences); `model.merges` accepts both the `[[a, b], ...]` (Qwen) and the
  `["a b", ...]` (Mistral-style, e.g. Cyber-Tiel) wire forms — in byte-level
  vocab strings the space byte is always `U+0120`, so the ASCII space in the
  string form can only be the separator.
- Reads `unk_token_id`, `bos_token_id`, `eos_token_id`, and the optional
  `add_bos` / `add_eos` booleans (`add_bos` is BPE only; both default to false —
  llama.cpp's `llama-bpe` hardcodes BOS-on-encode and never appends EOS, and this
  mirrors that: `MiniCPM5`'s tokenizer.json sets `"add_bos": true`. When `add_eos`
  is set, EOS is appended on encode).
- `encode(text)` runs the four stages:
  1. **Normalizer** (if present) — transforms the text.
  2. **Pre-tokenizer** (if present) — splits into `Split`s; otherwise the whole
     string is one split.
  3. **Core tokeniser** — runs on each split's text and concatenates the IDs.
  4. **Post-processor** — prepends BOS (when its ID is > 0); appends EOS only if
     `add_eos` was set (and its ID is > 0).
- `decode(tokens)` strips BOS/EOS, runs the core decoder, then returns the text
  (whitespace recovery between words is noted as simplified).
  `decode(tokens, skip_special_tokens)` forwards the flag to the core (only
  byte-level BPE with added tokens honors it; other cores ignore it).

The core tokeniser is polymorphic through `ITokenizer`, so the orchestrator is
format-agnostic.

**`from_file(filepath, pre, model)`** — the GGUF-aware overload. `pre` / `model`
come from the GGUF `tokenizer.ggml.pre` / `tokenizer.ggml.model` metadata. Schema
auto-detection still decides the parser; the hints only reject what the engine
cannot do: a `tiktoken` model or pre-tokenizer throws a clear Tier-3 error
instead of silently mis-tokenizing. `llama_model::load_tokenizer` passes the
metadata through.

### 2. Normalizers (`normalizer.*`)

`INormalizer::normalize` returns a `NormalizationResult` — transformed text plus
`byte_offsets`, where each output byte maps back to its source position. Offsets are
threaded through a `SequenceNormalizer` so downstream stages can still locate the
original input. Concrete normalizers:

- `LowercaseNormalizer` — lowercases ASCII `A–Z`; re-encodes other codepoints.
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
  token (the `ignore_merges` behavior); otherwise `bpe_merge` runs the classical
  leftmost-min-rank merge loop (O(n²) scan per iteration, tie-broken leftmost —
  the same deterministic order as the reference).
- `merge_rank_` is an `unordered_map<string, size_t>` keyed by the **concatenation** of the
  pair (`left + right`); every merge entry from the JSON is ranked with no
  vocabulary filter (llama.cpp behavior — three LaTeX-escape merges in MiniCPM
  have results outside the vocab and can only ever terminate as UNK).
- Final pieces not in the vocab emit `unk_token_id`.
- `decode` maps each ID through the inverse vocab and back through
  `bytes_to_chars` (byte-character → raw UTF-8 byte); the BOS string (`<s>`) is
  skipped. `bytes_to_chars`/`chars_to_bytes` are the inverse pair of the GPT-2
  table.

**BPE `BPEOptions` — the HF `tokenizer.json` path** (loaded via
`Tokenizer::parse_from_hf`, see the orchestrator section):
- `pre_tokenizer` — a pluggable `std::vector<std::string>(const std::string&)`
  built from the HF `pre_tokenizer` object (a `Sequence` of `Split`/`ByteLevel`
  stages, or a single stage). `Split` compiles its `pattern.Regex` through
  `RegexSplitter` with `Isolated`/`Removed` behavior (and `invert` = behavior
  flip); `ByteLevel` applies `add_prefix_space` and rejects `use_regex=true`
  (the GPT-2 split) rather than approximating it. A `null`/absent `pre_tokenizer`
  means the whole text is one piece (HF semantics) — deliberately **not** the
  legacy LLAMA3 scanner.
- `ignore_merges` — HF default `false` (always run the merge loop, even when the
  whole piece is in the vocab — pinned `tokenizers` v0.22.2 semantics); the legacy
  tekom schema keeps the `true` fast path.
- `added_tokens` — the HF `added_tokens` list (content/id/special). When non-empty,
  `encode` first does a leftmost-longest scan of the full text over an added-token
  codepoint trie, emitting matched token IDs and sending the unmatched gaps to the
  pre-tokenizer (pinned pipeline order). `special` is only consulted by
  `decode(skip_special_tokens)`. All four boundary flags
  (`single_word`/`lstrip`/`rstrip`/`normalized`) must be false in the validated
  fixtures; any `true` throws (documented shortcut — see Gaps).
- `decode(tokens, skip_special_tokens)` — the pinned ByteLevel `decode_chain`: per
  token, if **every** character is a GPT-2 byte-table character, map each to its
  byte; otherwise emit the token's raw UTF-8 bytes (this is how the control-byte
  special tokens such as e-o-f / i-m-start round-trip). Concatenate, then lossy
  UTF-8-decode (invalid sequences → U+FFFD, matching `errors='replace'`). The
  decoder's `add_prefix_space` is ignored (oracle-verified: decode never re-adds a
  prefix space). `skip_special_tokens=true` drops the IDs in `special_ids_` first.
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

**Unigram** (`unigram_tokenizer.*`)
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
character classes. It **throws** on unsupported constructs (lazy quantifiers,
unscoped global flags, `\P`, empty or inverted classes) rather than
approximating them.

- `find(text)` returns the leftmost-first match spans (byte offsets), including
  the trailing empty match `finditer` reports at end-of-string.
- `split(text, behavior)` applies a `Split`: `Isolated` keeps the matched
  pieces, `Removed` keeps the unmatched gaps. The two are complementary and
  reassemble the input.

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

## How a computation flows

```
input text (UTF-8)
      │  Tokenizer::encode
      ▼
INormalizer::normalize        # lowercasing / stripping, byte offsets tracked
      ▼
IPreTokenizer::pre_tokenize   # whitespace / digit splits
      ▼
core ITokenizer::encode       # bpe_encode / split_word / unigram longest-match / spm bpe
      ▼
apply_post_processor          # prepend BOS, append EOS
      ▼
token IDs (uint32_t)
```

## Gaps / caveats

- **BPE merge loop is O(n²) per iteration** (linear scan for the min-rank pair),
  matching the reference implementation's determinism at the cost of speed; fine
  at prompt scale.
- **The BPE pre-tokenizer is a hand-rolled equivalent of the LLAMA3 regex**, not a
  regex engine. It was validated against Python's `regex` module on the 699-case
  `regex_cases.inc` oracle fuzz (Qwen / Cyber-Tiel / GPT-2 patterns); a behavioral
  difference would show up there first.
- **Three MiniCPM merges have results outside the vocab** (LaTeX escapes
  `\\n`, `\\nu`, `\\neq`). They are ranked and can fire, in which case the merged
  piece emits UNK — identical to llama.cpp.
- **Decode skips split boundaries.** `Tokenizer::decode` does not restore whitespace
  between original splits; it returns the raw core decode.
- **Unigram has no probability scoring.** It does greedy longest-match, not the
  sampled decoding real Unigram tokenizers use.
- **WordPiece `max_chars_per_word`** caps prefix length; unknown prefixes fall back
  to the unk ID one character at a time.
- **`json_parser.h`** is a known high-complexity hotspot (cognitive complexity ≥ 18).
- **Added-token boundary flags throw.** `single_word`/`lstrip`/`rstrip`/`normalized`
  are all false in the validated Qwen/Cyber fixtures; any `true` fails loudly
  instead of approximating boundary handling. `shortcut:` implement the HF
  boundary rules when a fixture sets them.
- **`ByteLevel use_regex=true` throws.** That is the GPT-2 split (a different
  regex) and is rejected rather than approximated. The validated fixtures use
  `use_regex=false`.
- **`RegexSplitter` is a PCRE subset.** Lazy quantifiers, unscoped global flags,
  `\P`, and empty/inverted classes throw; the supported set is pinned by the 699-case
  `regex_cases.inc` oracle fuzz (Qwen / Cyber-Tiel / GPT-2 patterns).
- **HF decode `add_prefix_space` is ignored** on decode (oracle-verified); only the
  pre-tokenizer's prefix space affects encode.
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
model with a loaded tokenizer is present. Tokenization therefore uses the real
BPE/WordPiece/Unigram pipeline for prompt encoding and response decoding. When no model
is loaded the server falls back to a simplified identity/hash tokenizer (demo mode); a
model that is loaded but has no available tokenizer raises an explicit error instead of
silently reverting. `start_async()` loads the model's tokenizer at startup and warns
only when the tokenizer vocab size **exceeds** the model `n_vocab` (HF GGUFs pad
`n_vocab` to a round number above the tokenizer vocab, so tokenizer `<` `n_vocab` is
the normal case).
