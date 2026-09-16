# Tokeniser Subsystem

The tokeniser subsystem converts raw UTF-8 text into token IDs and back, using the
Hugging-Face `tokenizers` pipeline model:

```
normalizer → pre-tokenizer → core tokeniser → post-processor (BOS/EOS)
```

Three core algorithms are supported and selected at load time — BPE, WordPiece, and
Unigram — plus a small Unicode/UTF-8 toolkit they all build on.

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
| `include/tekom/tokenizer/bpe_tokenizer.h` | BPE tokenizer with priority-queue merge (O(N log N)). |
| `include/tekom/tokenizer/wordpiece_tokenizer.h` | WordPiece tokenizer (longest-match-first). |
| `include/tekom/tokenizer/unigram_tokenizer.h` | Unigram tokenizer (greedy longest-match). |
| `include/tekom/tokenizer/json_parser.h` | Standalone JSON parser used to load configs. |
| `src/tokenizer/utf8.cpp` | `utf8_decode` / `utf8_encode` / `utf8_validate`. |
| `src/tokenizer/{normalizer,pretokenizer,bpe_tokenizer,wordpiece_tokenizer,unigram_tokenizer}.cpp` | Implementations. |

## Build

Part of the `tekom` static library, always compiled. No external dependencies —
the JSON config loader is a hand-written `JsonParser` and all text iteration goes
through the bundled UTF-8 helpers.

## Architecture

### 1. The orchestrator (`Tokenizer`)

`Tokenizer` is not itself a tokeniser; it owns four components and drives the
pipeline. It is created from a JSON config via `Tokenizer::from_file` /
`from_json`, which call `parse_from_json`:

- Reads `type` (`bpe` / `wordpiece` / `unigram`) and dispatches to the matching
  core-tokeniser constructor with `vocab`/`merges`/`pieces` from the JSON.
- Reads `unk_token_id`, `bos_token_id`, `eos_token_id`.
- `encode(text)` runs the four stages:
  1. **Normalizer** (if present) — transforms the text.
  2. **Pre-tokenizer** (if present) — splits into `Split`s; otherwise the whole
     string is one split.
  3. **Core tokeniser** — runs on each split's text and concatenates the IDs.
  4. **Post-processor** — prepends BOS and appends EOS (when their IDs are > 0).
- `decode(tokens)` strips BOS/EOS, runs the core decoder, then returns the text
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

**BPE** (`bpe_tokenizer.*`)
- Loads a vocab and an ordered list of merge pairs; builds a
  `map<pair<uint32,uint32>, priority>` from merge-rule index.
- `encode` byte-splits the text (via `chars_to_bytes`, the GPT-2/Llama byte-level
  scheme), then `bpe_encode` merges using a min-heap of valid adjacent pairs —
  O(N log N). Stale heap entries are dropped when tokens change.
- `chars_to_bytes` / `bytes_to_chars` implement the byte-level transform
  (`<NNN>` escapes for non-printable bytes).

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
string. These are the single source of truth for Unicode iteration across the
whole subsystem.

### 6. JSON config parser (`json_parser.h`)

A self-contained JSON parser (no external library) used to load tokenizer configs.
It exposes `JsonValue` with `is_object`, `is_array`, `as_string`, `as_int(default)`,
and `as_object` iteration. It is also reused by the IR Safetensors parser, which is
why it is a high-complexity component.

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

- **BPE decode is incomplete.** `bpe_encode` keeps the left token and drops the right
  when merging, and `decode` reverse-looks-up token strings from the vocab — the
  merged token's actual string is not reconstructed, so round-trips are lossy.
- **BPE encode byte-splits naively.** It looks up each byte individually in the vocab
  rather than using a real whitespace/special-token pre-tokenizer.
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
