# Tokeniser Subsystem

The tokeniser subsystem converts raw UTF-8 text into token IDs and back, using the
Hugging-Face `tokenizers` pipeline model:

```
normalizer → pre-tokenizer → core tokeniser → post-processor (BOS/EOS)
```

Three core algorithms are supported and selected at load time — BPE, WordPiece, and
Unigram — plus a small Unicode/UTF-8 toolkit.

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
| `include/tekom/tokenizer/bpe_tokenizer.h` | Byte-level BPE tokenizer (GPT-2 byte encoding, LLAMA3 pre-tokenizer). |
| `include/tekom/tokenizer/unicode_classes.h` / `src/tokenizer/unicode_classes.cpp` | Generated full-Unicode `\p{L}` / `\p{N}` range tables + `\s` predicate used by the BPE pre-tokenizer (`std::regex` has no Unicode property classes). |
| `include/tekom/tokenizer/wordpiece_tokenizer.h` | WordPiece tokenizer (longest-match-first). |
| `include/tekom/tokenizer/unigram_tokenizer.h` | Unigram tokenizer (greedy longest-match). |
| `include/tekom/tokenizer/json_parser.h` | Standalone JSON parser used to load configs. |
| `src/tokenizer/utf8.cpp` | `utf8_decode` / `utf8_encode` / `utf8_validate`. |
| `src/tokenizer/{normalizer,pretokenizer,unicode_classes,bpe_tokenizer,wordpiece_tokenizer,unigram_tokenizer}.cpp` | Implementations. |

## Build

Part of the `tekom` static library, always compiled. No external dependencies —
the JSON config loader is a hand-written `JsonParser` and text iteration goes
through the bundled UTF-8 helpers.

## Architecture

### 1. The orchestrator (`Tokenizer`)

`Tokenizer` is not itself a tokeniser; it owns four components and drives the
pipeline. It is created from a JSON config via `Tokenizer::from_file` /
`from_json`, which call `parse_from_json`:

- Reads `type` (`bpe` / `wordpiece` / `unigram`) and dispatches to the matching
  core-tokeniser constructor with `vocab`/`merges`/`pieces` from the JSON.
- Reads `unk_token_id`, `bos_token_id`, `eos_token_id`, and the optional
  `add_bos` / `add_eos` booleans (both default to false — llama.cpp's
  `llama-bpe` hardcodes BOS-on-encode and never appends EOS, and this mirrors
  that: `MiniCPM5`'s tokenizer.json sets `"add_bos": true`. When `add_eos` is
  set, EOS is appended on encode). The wrapper is the **single BOS owner**: it
  prepends `bos_token_id` in the post-processor, and the BPE core only
  prepends itself when `add_bos` is set *and* no `bos_token_id` is present
  (so a config with both never emits a doubled BOS).
- `encode(text)` runs the four stages:
  1. **Normalizer** (if present) — transforms the text.
  2. **Pre-tokenizer** (if present) — splits into `Split`s; otherwise the whole
     string is one split.
  3. **Core tokeniser** — runs on each split's text and concatenates the IDs.
  4. **Post-processor** — prepends BOS (when its ID is > 0); appends EOS only if
     `add_eos` was set (and its ID is > 0).
- `decode(tokens)` strips a leading BOS (when its ID is > 0) and a trailing EOS
  **only if `add_eos` was set** (a caller-supplied sequence that legitimately
  ends in EOS survives), runs the core decoder, then returns the text
  (whitespace recovery between words is noted as simplified).

The core tokeniser is polymorphic through `ITokenizer`, so the orchestrator is
format-agnostic.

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
- The constructor validates that every vocab piece is made of GPT-2 byte
  characters and throws at load time otherwise (a non-byte-level vocab would
  otherwise silently degrade to UNK runs).
- `decode` maps each ID through the inverse vocab and back through
  `bytes_to_chars` (byte-character → raw UTF-8 byte); the BOS token is skipped
  by ID when `bos_token_id` was supplied, by the `<s>` string otherwise.
  `bytes_to_chars`/`chars_to_bytes` are the inverse pair of the GPT-2 table.

**WordPiece** (`wordpiece_tokenizer.*`)
- Longest-match-first greedy decoding (Max Subword Algorithm). `split_word` tries
  prefixes longest-to-shortest; subsequent subwords are looked up with the
  continuation marker (default `##`) prepended.
- `decode` joins continuations without a space and separates word starts with a
  single space.

**Unigram** (`unigram_tokenizer.*`)
- Greedy longest-match: at each byte position it extends a candidate character by
  character until the longest vocab match is found; on no match it emits the unk ID
  and advances one codepoint.
- Constructor rejects empty/`text`, duplicate token strings, and duplicate IDs.

### 5. UTF-8 helpers (`utf8.*`)

`utf8_decode(pos, valid)` returns a `uint32` codepoint and validates overlong
encodings, continuation bytes, surrogate ranges, and the max codepoint.
`utf8_encode` is the inverse (rejects surrogates). `utf8_validate` scans a full
string. These are the standard toolkit for Unicode iteration across the
subsystem (the BPE core keeps a small local scanner of its own).

### 6. JSON config parser (`json_parser.h`)

A self-contained JSON parser (no external library) used to load tokenizer configs.
It exposes `JsonValue` with `is_object`, `is_array`, `as_string`, `as_int(default)`,
and `as_object` iteration. The IR Safetensors parser defines its own minimal local
JSON parser, so this one serves the tokenizer loader only.

## How a computation flows

```
input text (UTF-8)
      │  Tokenizer::encode
      ▼
INormalizer::normalize        # lowercasing / stripping, byte offsets tracked
      ▼
IPreTokenizer::pre_tokenize   # whitespace / digit splits
      ▼
core ITokenizer::encode       # bpe_encode / split_word / unigram longest-match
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
  regex engine. It was validated against Python's `regex` module on the full
  fuzz corpus (see the 4068-line corpus cross-validation); a behavioral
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

## Integration

`llama_model::load_tokenizer` (`src/model/llama_model.cpp`) is the primary caller: it
finds the tokenizer file with `ModelLoader::find_tokenizer_file` (from the **IR**
subsystem) and loads it with `Tokenizer::from_file`, storing the vocab size on the
model. The tokeniser sits between the IR/model layers and the runtime, so every
prompt that enters the engine passes through this pipeline.

### HTTP server

`llama_server` (`src/server/server.cpp`) routes `tokenize()`/`detokenize()` through the
model's real tokenizer via `llama_model::tokenizer()` (`real_tokenizer()`) whenever a
model with a loaded tokenizer is present. Tokenization therefore uses the real
BPE/WordPiece/Unigram pipeline for prompt encoding and response decoding. When no model
is loaded the server falls back to a simplified identity/hash tokenizer (demo mode); a
model that is loaded but has no available tokenizer raises an explicit error instead of
silently reverting. `start_async()` loads the model's tokenizer at startup and warns when
the tokenizer vocab size differs from the model `n_vocab`.
