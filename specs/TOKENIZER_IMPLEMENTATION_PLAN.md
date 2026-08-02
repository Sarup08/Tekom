# Tokenizer Implementation Plan

**Status:** Draft  
**Created:** 2026-07-31  
**Priority:** High  
**Estimated Effort:** 15-22 developer days

---

## 1. Executive Summary

This document describes the step-by-step implementation of a production-quality tokenizer for `mlx_engine` that:

1. Parses Hugging Face `tokenizer.json` files correctly
2. Supports BPE, WordPiece, and Unigram (SentencePiece-compatible) tokenization algorithms
3. Handles UTF-8 properly
4. Integrates with existing `llama_model`, `llama_context`, and `llama_server` components
5. Provides `encode()` (text → tokens) and `decode()` (tokens → text) APIs

### Current State

- **No real tokenizer exists.** The server has a demo stub (`server.cpp:33-93`) that splits on whitespace and hashes unknown words.
- **Zero external dependencies.** No JSON library, no tokenizer library.
- **Hand-rolled JSON parser** exists in `safetensors_parser.cpp` but is extremely limited (returns everything as strings, no type distinction).
- **GGUF metadata** already extracts `tokenizer.ggml.model` and `tokenizer.ggml.pre` but doesn't use them.
- **`llama_context::encode/decode`** take pre-tokenized `uint32_t` IDs, not raw text.

### Architecture Decision

Implement a **standalone tokenizer library** in `include/mlx_engine/tokenizer/` that:
- Parses Hugging Face `tokenizer.json` (the unified format)
- Supports BPE, WordPiece, and Unigram tokenization
- Handles UTF-8 properly
- Provides `encode()` and `decode()` APIs
- Integrates with existing `llama_model` and `llama_server`

---

## 2. Phase 1: Foundation — JSON Parser Upgrade

**Why first:** `tokenizer.json` is complex nested JSON. The existing parser can't handle it.

**Files to create/modify:**
- `include/mlx_engine/tokenizer/json_parser.h` — new, robust JSON parser
- `src/tokenizer/json_parser.cpp` — implementation

### 2.1 Requirements

The new JSON parser must handle:
- All JSON types: strings, numbers (int/float), booleans, null, arrays, objects
- Nested structures (tokenizer.json has deeply nested pre-tokenizers, cleaners, etc.)
- Escape sequences including Unicode (`\uXXXX`)
- Proper error messages with line/column information
- Performance: tokenizer.json files can be 1-10MB
### 2.1.1 Low-Level Safety & Performance Invariants
* **Non-Recursive JSON Parsing**: The `JsonParser` execution loop must handle continuous arrays up to 500,000 objects without utilizing nested execution stack frames.
* **Codepoint-Aware String Slicing**: Substring offsets and text cleaning modifications must validate continuation byte indices to prevent splitting mid-character boundaries.
* **Heap-Accelerated BPE Merging**: Pairs optimization must leverage min-heaps to avoid linear vector scanning bottlenecks on string arrays longer than 64 characters.


### 2.2 API Design

```cpp
namespace mlx_engine {

enum class JsonValue::Type {
    Null,
    Bool,
    Int,
    Float,
    String,
    Array,
    Object
};

class JsonValue {
public:
    Type type;
    
    // Value storage (union-like, only one active)
    std::string str_val;
    int64_t int_val;
    double float_val;
    bool bool_val;
    std::vector<JsonValue> array_val;
    std::map<std::string, JsonValue> obj_val;
    
    // Convenience accessors
    const JsonValue& operator[](const std::string& key) const;
    const std::vector<JsonValue>& as_array() const;
    const std::map<std::string, JsonValue>& as_object() const;
    
    // Type-safe getters with defaults
    std::string as_string(const std::string& default_val = "") const;
    int64_t as_int(int64_t default_val = 0) const;
    double as_float(double default_val = 0.0) const;
    bool as_bool(bool default_val = false) const;
    
    // Type checking
    bool is_null() const { return type == Type::Null; }
    bool is_string() const { return type == Type::String; }
    bool is_number() const { return type == Type::Int || type == Type::Float; }
    bool is_array() const { return type == Type::Array; }
    bool is_object() const { return type == Type::Object; }
};

class JsonParser {
public:
    // Parse JSON string into JsonValue tree
    static JsonValue parse(const std::string& json);
    
    // Parse from file
    static JsonValue parse_file(const std::string& filepath);
    
    // Serialize JsonValue back to JSON string
    static std::string serialize(const JsonValue& val);
    
    // Error reporting
    struct ParseError {
        std::string message;
        size_t line;
        size_t column;
    };
};

} // namespace mlx_engine
```

### 2.3 Implementation Details

**Recursive descent parser structure:**

```
parse_value() → parse_null() | parse_bool() | parse_number() | parse_string() | parse_array() | parse_object()
parse_string() → read '"' → loop: read char → handle escape → read '"'
parse_number() → optional '-' → digits → optional '.' digits → optional 'e' 'E' optional '+' '-' digits
parse_array() → read '[' → loop: parse_value() → optional ',' → read ']'
parse_object() → read '{' → loop: parse_string() → read ':' → parse_value() → optional ',' → read '}'
```

**Escape sequence handling:**
```cpp
std::string unescape_string(const std::string& s) {
    std::string result;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '\\' && i + 1 < s.size()) {
            switch (s[i+1]) {
                case '"': result += '"'; ++i; break;
                case '\\': result += '\\'; ++i; break;
                case '/': result += '/'; ++i; break;
                case 'b': result += '\b'; ++i; break;
                case 'f': result += '\f'; ++i; break;
                case 'n': result += '\n'; ++i; break;
                case 'r': result += '\r'; ++i; break;
                case 't': result += '\t'; ++i; break;
                case 'u': 
                    // Read 4 hex digits, convert to codepoint
                    uint32_t cp = parse_hex4(s.substr(i+2, 4));
                    utf8_encode(cp, result);
                    i += 5; // skip \uXXXX
                    break;
            }
        } else {
            result += s[i];
        }
    }
    return result;
}
```

### 2.4 Integration with Existing Code

Replace the old `JsonParser` in `src/ir/safetensors_parser.cpp`:

**Before (limited parser):**
```cpp
// Returns everything as std::map<std::string, std::string>
class JsonParser {
public:
    static std::map<std::string, std::string> parse(const std::string& json);
};
```

**After (new parser):**
```cpp
// Use the new tokenizer::JsonParser
#include "mlx_engine/tokenizer/json_parser.h"

auto header = mlx_engine::JsonParser::parse(header_json_str);
auto tensor_count = header["tensor_data"]["count"].as_int();
```

---

## 3. Phase 2: UTF-8 Utilities

**Why:** Tokenizers must handle multi-byte UTF-8 characters correctly.

**Files to create:**
- `include/mlx_engine/tokenizer/utf8.h`
- `src/tokenizer/utf8.cpp`

### 3.1 API Design

```cpp
namespace mlx_engine {

// Decode one UTF-8 character, return codepoint, advance iterator
// Returns 0 on invalid input, sets *valid = false
uint32_t utf8_decode(const char*& input, const char* end, bool* valid = nullptr);

// Encode codepoint to UTF-8, append to output
void utf8_encode(uint32_t cp, std::string& output);

// Validate UTF-8 string
bool utf8_validate(const std::string& s);

// Count UTF-8 characters (not bytes)
size_t utf8_length(const std::string& s);

// Slice by character (not byte)
std::string utf8_substr(const std::string& s, size_t start_char, size_t len);

// Get byte offset of character at position
size_t utf8_char_to_byte(const std::string& s, size_t char_pos);

// Get character position of byte at offset
size_t utf8_byte_to_char(const std::string& s, size_t byte_pos);

} // namespace mlx_engine
```

### 3.2 Implementation Details

**UTF-8 decoding algorithm (per Unicode spec):**

```cpp
uint32_t utf8_decode(const char*& input, const char* end, bool* valid) {
    if (input >= end) return 0;
    
    uint8_t first = static_cast<uint8_t>(*input);
    uint32_t cp;
    int bytes_needed;
    
    if (first < 0x80) {
        // 1-byte sequence (ASCII)
        cp = first;
        bytes_needed = 1;
    } else if ((first & 0xE0) == 0xC0) {
        // 2-byte sequence
        cp = first & 0x1F;
        bytes_needed = 2;
    } else if ((first & 0xF0) == 0xE0) {
        // 3-byte sequence
        cp = first & 0x0F;
        bytes_needed = 3;
    } else if ((first & 0xF8) == 0xF0) {
        // 4-byte sequence
        cp = first & 0x07;
        bytes_needed = 4;
    } else {
        if (valid) *valid = false;
        ++input;
        return 0;
    }
    
    if (valid) *valid = true;
    
    // Read continuation bytes
    for (int i = 1; i < bytes_needed; ++i) {
        if (input + i >= end || (static_cast<uint8_t>(input[i]) & 0xC0) != 0x80) {
            if (valid) *valid = false;
            return 0;
        }
        cp = (cp << 6) | (static_cast<uint8_t>(input[i]) & 0x3F);
    }
    
    input += bytes_needed;
    return cp;
}

void utf8_encode(uint32_t cp, std::string& output) {
    if (cp < 0x80) {
        output += static_cast<char>(cp);
    } else if (cp < 0x800) {
        output += static_cast<char>(0xC0 | (cp >> 6));
        output += static_cast<char>(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        output += static_cast<char>(0xE0 | (cp >> 12));
        output += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        output += static_cast<char>(0x80 | (cp & 0x3F));
    } else if (cp < 0x110000) {
        output += static_cast<char>(0xF0 | (cp >> 18));
        output += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
        output += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        output += static_cast<char>(0x80 | (cp & 0x3F));
    }
}
```

### 3.3 Edge Cases

- **Overlong encodings:** Reject sequences that use more bytes than necessary (e.g., 0xC0 0x80 for U+0000)
- **Surrogate pairs:** Reject codepoints in range U+D800-U+DFFF (reserved for UTF-16)
- **Too large:** Reject codepoints > U+10FFFF
- **Invalid continuation bytes:** Reject if continuation byte doesn't have 0x80 prefix

---

## 4. Phase 3: Normalization & Pre-tokenization

**Why:** HuggingFace tokenizers apply normalizers (lowercase, unicode, etc.) and pre-tokenizers (whitespace, digits, words) before the main tokenization algorithm.

**Files to create:**
- `include/mlx_engine/tokenizer/normalizer.h`
- `src/tokenizer/normalizer.cpp`
- `include/mlx_engine/tokenizer/pretokenizer.h`
- `src/tokenizer/pretokenizer.cpp`

### 4.1 Normalizers

#### 4.1.1 API Design

```cpp
namespace mlx_engine {

// Result of normalization: (modified_text, byte_offsets to original text)
struct NormalizationResult {
    std::string text;
    std::vector<std::pair<size_t, size_t>> byte_offsets; // (start, end) in original text
};

class INormalizer {
public:
    virtual NormalizationResult normalize(const std::string& text) = 0;
    virtual ~INormalizer() = default;
};

// Concrete normalizers
class LowercaseNormalizer : public INormalizer { ... };
class StripNormalizer : public INormalizer { ... };      // strip leading/trailing whitespace
class ReplaceNormalizer : public INormalizer { ... };    // replace patterns
class NFDNormalizer : public INormalizer { ... };        // Unicode NFD decomposition
class NFCNormalizer : public INormalizer { ... };        // Unicode NFC composition
class SequenceNormalizer : public INormalizer { ... };   // chain multiple normalizers
```

#### 4.1.2 Implementation: LowercaseNormalizer

```cpp
class LowercaseNormalizer : public INormalizer {
public:
    NormalizationResult normalize(const std::string& text) override {
        std::string result = text;
        // Convert to lowercase using UTF-8 aware conversion
        // For ASCII: just use tolower()
        // For full Unicode, would need icu4c or similar
        for (auto& c : result) {
            if (c >= 'A' && c <= 'Z') {
                c = c - 'A' + 'a';
            }
        }
        return {result, {{0, text.size()}}};
    }
};
```

#### 4.1.3 Implementation: StripNormalizer

```cpp
class StripNormalizer : public INormalizer {
public:
    StripNormalizer(char left = ' ', char right = ' ') 
        : left_(left), right_(right) {}
    
    NormalizationResult normalize(const std::string& text) override {
        size_t start = 0;
        while (start < text.size() && text[start] == left_) ++start;
        
        size_t end = text.size();
        while (end > start && text[end-1] == right_) --end;
        
        return {text.substr(start, end - start), {{start, end}}};
    }
    
private:
    char left_;
    char right_;
};
```

#### 4.1.4 Implementation: SequenceNormalizer

```cpp
class SequenceNormalizer : public INormalizer {
public:
    SequenceNormalizer(std::vector<std::unique_ptr<INormalizer>> normalizers)
        : normalizers_(std::move(normalizers)) {}
    
    NormalizationResult normalize(const std::string& text) override {
        std::string current = text;
        std::vector<std::pair<size_t, size_t>> offsets = {{0, text.size()}};
        
        for (const auto& norm : normalizers_) {
            auto result = norm->normalize(current);
            // Compose offsets
            std::vector<std::pair<size_t, size_t>> new_offsets;
            for (const auto& [start, end] : result.byte_offsets) {
                // Map through previous offsets
                for (const auto& [orig_start, orig_end] : offsets) {
                    if (start >= orig_start && end <= orig_end) {
                        new_offsets.push_back({orig_start + (start - offsets_at_orig_start_), 
                                              orig_start + (end - offsets_at_orig_start_)});
                    }
                }
            }
            current = std::move(result.text);
            offsets = std::move(new_offsets);
        }
        
        return {current, offsets};
    }
    
private:
    std::vector<std::unique_ptr<INormalizer>> normalizers_;
};
```

### 4.2 Pre-tokenizers

#### 4.2.1 API Design

```cpp
namespace mlx_engine {

// A split produces: (text, is_word_boundary)
struct Split {
    std::string text;
    bool is_word_boundary;
};

class IPreTokenizer {
public:
    virtual std::vector<Split> pre_tokenize(const std::string& text) = 0;
    virtual ~IPreTokenizer() = default;
};

// Concrete pre-tokenizers
class WhitespacePreTokenizer : public IPreTokenizer { ... };
class DigitsPreTokenizer : public IPreTokenizer { ... };      // split on digit boundaries
class WordsPreTokenizer : public IPreTokenizer { ... };       // split on word boundaries
class SplitPreTokenizer : public IPreTokenizer { ... };       // regex-based split
class SequencePreTokenizer : public IPreTokenizer { ... };    // chain multiple
```

#### 4.2.2 Implementation: WhitespacePreTokenizer

```cpp
class WhitespacePreTokenizer : public IPreTokenizer {
public:
    std::vector<Split> pre_tokenize(const std::string& text) override {
        std::vector<Split> splits;
        size_t i = 0;
        
        while (i < text.size()) {
            // Skip whitespace
            while (i < text.size() && std::isspace(text[i])) ++i;
            if (i >= text.size()) break;
            
            // Collect non-whitespace
            size_t start = i;
            while (i < text.size() && !std::isspace(text[i])) ++i;
            
            splits.push_back({text.substr(start, i - start), true});
        }
        
        return splits;
    }
};
```

#### 4.2.3 Implementation: DigitsPreTokenizer

```cpp
class DigitsPreTokenizer : public IPreTokenizer {
public:
    explicit DigitsPreTokenizer(const std::string& pattern = "\\d") 
        : pattern_(pattern) {}
    
    std::vector<Split> pre_tokenize(const std::string& text) override {
        std::vector<Split> splits;
        std::string current;
        
        for (char c : text) {
            bool is_digit = (c >= '0' && c <= '9');
            bool current_is_digit = (!current.empty() && 
                ((current.back() >= '0' && current.back() <= '9')));
            
            if (is_digit != current_is_digit && !current.empty()) {
                splits.push_back({current, false});
                current.clear();
            }
            
            current += c;
        }
        
        if (!current.empty()) {
            splits.push_back({current, false});
        }
        
        return splits;
    }
    
private:
    std::string pattern_;
};
```

#### 4.2.4 Implementation: SequencePreTokenizer

```cpp
class SequencePreTokenizer : public IPreTokenizer {
public:
    SequencePreTokenizer(std::vector<std::unique_ptr<IPreTokenizer>> pretokenizers)
        : pretokenizers_(std::move(pretokenizers)) {}
    
    std::vector<Split> pre_tokenize(const std::string& text) override {
        std::vector<Split> result;
        
        for (const auto& pt : pretokenizers_) {
            auto splits = pt->pre_tokenize(text);
            // Merge with existing splits
            result = merge_splits(result, splits);
        }
        
        return result;
    }
    
private:
    std::vector<std::unique_ptr<IPreTokenizer>> pretokenizers_;
    
    std::vector<Split> merge_splits(
        const std::vector<Split>& existing,
        const std::vector<Split>& new_splits) {
        
        std::vector<Split> merged;
        size_t i = 0, j = 0;
        
        while (i < existing.size() && j < new_splits.size()) {
            if (existing[i].text == new_splits[j].text) {
                merged.push_back({existing[i].text, 
                    existing[i].is_word_boundary || new_splits[j].is_word_boundary});
                ++i; ++j;
            } else if (existing[i].text < new_splits[j].text) {
                merged.push_back(existing[i]);
                ++i;
            } else {
                merged.push_back(new_splits[j]);
                ++j;
            }
        }
        
        while (i < existing.size()) merged.push_back(existing[i++]);
        while (j < new_splits.size()) merged.push_back(new_splits[j++]);
        
        return merged;
    }
};
```

### 4.3 Parsing from tokenizer.json

**Normalizer JSON format:**
```json
{
  "normalizer": {
    "type": "Sequence",
    "normalizers": [
      {"type": "NFD"},
      {"type": "Lowercase"},
      {"type": "StripAccents"}
    ]
  }
}
```

**Pre-tokenizer JSON format:**
```json
{
  "pre_tokenizer": {
    "type": "Sequence",
    "pretokenizers": [
      {"type": "Whitespace"},
      {"type": "Digits", "pattern": "Group(1)"}
    ]
  }
}
```

**Parsing code:**
```cpp
std::unique_ptr<INormalizer> parse_normalizer(const JsonValue& json) {
    std::string type = json["type"].as_string();
    
    if (type == "Sequence") {
        std::vector<std::unique_ptr<INormalizer>> normalizers;
        for (const auto& norm_json : json["normalizers"].as_array()) {
            normalizers.push_back(parse_normalizer(norm_json));
        }
        return std::make_unique<SequenceNormalizer>(std::move(normalizers));
    } else if (type == "Lowercase") {
        return std::make_unique<LowercaseNormalizer>();
    } else if (type == "Strip") {
        char left = json["strip"].contains("left") ? ' ' : 0;
        char right = json["strip"].contains("right") ? ' ' : 0;
        return std::make_unique<StripNormalizer>(left, right);
    }
    // ... handle other types
    
    throw std::runtime_error("Unknown normalizer type: " + type);
}
```

---

## 5. Phase 4: Tokenization Algorithms

**Why:** This is the core — BPE, WordPiece, and Unigram.

**Files to create:**
- `include/mlx_engine/tokenizer/tokenizer_base.h` — abstract base
- `include/mlx_engine/tokenizer/bpe_tokenizer.h`
- `src/tokenizer/bpe_tokenizer.cpp`
- `include/mlx_engine/tokenizer/wordpiece_tokenizer.h`
- `src/tokenizer/wordpiece_tokenizer.cpp`
- `include/mlx_engine/tokenizer/unigram_tokenizer.h`
- `src/tokenizer/unigram_tokenizer.cpp`

### 5.1 Base Interface

```cpp
namespace mlx_engine {

class ITokenizer {
public:
    virtual std::vector<uint32_t> encode(const std::string& text) = 0;
    virtual std::string decode(const std::vector<uint32_t>& tokens) = 0;
    virtual ~ITokenizer() = default;
    
    virtual std::string type() const = 0;
};

} // namespace mlx_engine
```

### 5.2 BPE (Byte-Pair Encoding)

**Used by:** GPT-2, GPT-3, LLaMA, CodeGen, etc.

#### 5.2.1 Data Structures

```cpp
namespace mlx_engine {

class BPETokenizer : public ITokenizer {
private:
    // Vocab: token_string -> id
    std::map<std::string, uint32_t> vocab_;
    
    // Reverse vocab: id -> token_string
    std::vector<std::string> reverse_vocab_;
    
    // Merge rules: (token_a_id, token_b_id) -> priority
    std::map<std::pair<uint32_t, uint32_t>, size_t> merge_rules_;
    
    // Special tokens
    uint32_t bos_token_id_ = 0;
    uint32_t eos_token_id_ = 0;
    uint32_t unk_token_id_ = 0;
    
    // Byte-level BPE support (for GPT-2)
    std::map<uint8_t, std::string> byte_to_char_;
    std::map<std::string, uint8_t> char_to_byte_;
    
public:
    std::vector<uint32_t> encode(const std::string& text) override;
    std::string decode(const std::vector<uint32_t>& tokens) override;
    std::string type() const override { return "BPE"; }
    
private:
    // Core BPE algorithm
    std::vector<uint32_t> bpe_encode(const std::string& piece);
    
    // Load from tokenizer.json
    void load_vocab(const JsonValue& vocab_json);
    void load_merges(const JsonValue& merges_json);
    void load_special_tokens(const JsonValue& special_tokens_json);
    
    // Byte-level BPE helpers
    std::string bytes_to_chars(const std::string& s);
    std::string chars_to_bytes(const std::string& s);
};

} // namespace mlx_engine
```

#### 5.2.2 BPE Encode Algorithm

```cpp
std::vector<uint32_t> BPETokenizer::encode(const std::string& text) {
    // 1. Pre-tokenize (apply pre_tokenizer)
    auto splits = pre_tokenizer_->pre_tokenize(text);
    
    std::vector<uint32_t> all_tokens;
    
    for (const auto& split : splits) {
        // 2. For each piece, apply BPE
        auto tokens = bpe_encode(split.text);
        all_tokens.insert(all_tokens.end(), tokens.begin(), tokens.end());
    }
    
    // 3. Apply post-processor (add BOS/EOS)
    if (post_processor_) {
        all_tokens = post_processor_->process(all_tokens);
    }
    
    return all_tokens;
}

std::vector<uint32_t> BPETokenizer::bpe_encode(const std::string& piece) {
    // 1. Convert to bytes if byte-level BPE
    std::string bytes = chars_to_bytes(piece);
    
    // 2. Split into individual characters
    std::vector<uint32_t> tokens;
    for (char c : bytes) {
        auto it = vocab_.find(std::string(1, c));
        if (it != vocab_.end()) {
            tokens.push_back(it->second);
        } else {
            // Handle unknown bytes
            tokens.push_back(unk_token_id_);
        }
    }
    
    // 3. Repeatedly find and apply highest-priority merge
    bool merged = true;
    while (merged) {
        merged = false;
        
        // Find best merge
        std::pair<uint32_t, uint32_t> best_merge;
        size_t best_priority = std::numeric_limits<size_t>::max();
        size_t best_pos = std::string::npos;
        
        for (size_t i = 0; i + 1 < tokens.size(); ++i) {
            auto key = std::make_pair(tokens[i], tokens[i+1]);
            auto it = merge_rules_.find(key);
            if (it != merge_rules_.end() && it->second < best_priority) {
                best_priority = it->second;
                best_merge = key;
                best_pos = i;
            }
        }
        
        // Apply merge if found
        if (best_pos != std::string::npos) {
            std::string merged_token = reverse_vocab_[best_merge.first] + 
                                      reverse_vocab_[best_merge.second];
            auto it = vocab_.find(merged_token);
            if (it != vocab_.end()) {
                tokens[best_pos] = it->second;
                tokens.erase(tokens.begin() + best_pos + 1);
                merged = true;
            }
        }
    }
    
    return tokens;
}
```

#### 5.2.3 Loading Merges from tokenizer.json

**Format 1: Array of strings**
```json
"merges": ["e n", "i n", "a l"]
```

**Format 2: Array of arrays**
```json
"merges": [["e", "n"], ["i", "n"], ["a", "l"]]
```

**Parsing code:**
```cpp
void BPETokenizer::load_merges(const JsonValue& merges_json) {
    if (merges_json.is_array()) {
        size_t priority = 0;
        for (const auto& merge_json : merges_json.as_array()) {
            if (merge_json.is_string()) {
                // Format 1: "e n"
                auto parts = split(merge_json.as_string(), ' ');
                if (parts.size() == 2) {
                    auto key = std::make_pair(
                        vocab_[parts[0]], vocab_[parts[1]]
                    );
                    merge_rules_[key] = priority++;
                }
            } else if (merge_json.is_array()) {
                // Format 2: ["e", "n"]
                auto& arr = merge_json.as_array();
                if (arr.size() == 2) {
                    auto key = std::make_pair(
                        vocab_[arr[0].as_string()],
                        vocab_[arr[1].as_string()]
                    );
                    merge_rules_[key] = priority++;
                }
            }
        }
    }
}
```

#### 5.2.4 Byte-level BPE (GPT-2)

GPT-2 uses byte-level BPE where each byte is mapped to a character:

```cpp
std::string BPETokenizer::chars_to_bytes(const std::string& s) {
    std::string result;
    for (char c : s) {
        uint8_t byte = static_cast<uint8_t>(c);
        auto it = char_to_byte_.find(std::string(1, c));
        if (it != char_to_byte_.end()) {
            result += static_cast<char>(it->second);
        } else {
            result += c;
        }
    }
    return result;
}

std::string BPETokenizer::bytes_to_chars(const std::string& s) {
    std::string result;
    for (char c : s) {
        uint8_t byte = static_cast<uint8_t>(c);
        auto it = byte_to_char_.find(byte);
        if (it != byte_to_char_.end()) {
            result += it->second;
        } else {
            result += c;
        }
    }
    return result;
}
```

### 5.3 WordPiece

**Used by:** BERT, RoBERTa, DistilBERT, etc.

#### 5.3.1 Data Structures

```cpp
namespace mlx_engine {

class WordPieceTokenizer : public ITokenizer {
private:
    std::map<std::string, uint32_t> vocab_;
    std::vector<std::string> reverse_vocab_;
    uint32_t unk_token_id_ = 0;
    uint32_t cls_token_id_ = 0;
    uint32_t sep_token_id_ = 0;
    uint32_t mask_token_id_ = 0;
    std::string continuing_subword_prefix_ = "##";
    uint32_t max_input_chars_per_word_ = 100;
    
public:
    std::vector<uint32_t> encode(const std::string& text) override;
    std::string decode(const std::vector<uint32_t>& tokens) override;
    std::string type() const override { return "WordPiece"; }
    
private:
    std::vector<uint32_t> wordpiece_encode(const std::string& word);
    void load_vocab(const JsonValue& vocab_json);
    void load_special_tokens(const JsonValue& special_tokens_json);
};

} // namespace mlx_engine
```

#### 5.3.2 WordPiece Encode Algorithm

```cpp
std::vector<uint32_t> WordPieceTokenizer::encode(const std::string& text) {
    // 1. Normalize (apply normalizer)
    auto norm_result = normalizer_->normalize(text);
    std::string normalized = norm_result.text;
    
    // 2. Pre-tokenize (split on whitespace)
    auto splits = pre_tokenizer_->pre_tokenize(normalized);
    
    std::vector<uint32_t> all_tokens;
    
    // Add CLS token
    if (cls_token_id_ != 0) {
        all_tokens.push_back(cls_token_id_);
    }
    
    for (const auto& split : splits) {
        // WordPiece expects leading space to be part of the word
        std::string word = split.text;
        if (!word.empty() && word[0] == ' ') {
            word = continuing_subword_prefix_ + word;
        }
        
        auto tokens = wordpiece_encode(word);
        all_tokens.insert(all_tokens.end(), tokens.begin(), tokens.end());
    }
    
    // Add SEP token
    if (sep_token_id_ != 0) {
        all_tokens.push_back(sep_token_id_);
    }
    
    // Apply post-processor
    if (post_processor_) {
        all_tokens = post_processor_->process(all_tokens);
    }
    
    return all_tokens;
}

std::vector<uint32_t> WordPieceTokenizer::wordpiece_encode(const std::string& word) {
    // 1. Check if word is in vocab
    auto it = vocab_.find(word);
    if (it != vocab_.end()) {
        return {it->second};
    }
    
    // 2. Try longest match with ## suffix
    std::string current = word;
    std::vector<uint32_t> tokens;
    
    while (!current.empty()) {
        if (current.size() > max_input_chars_per_word_) {
            tokens.push_back(unk_token_id_);
            return tokens;
        }
        
        it = vocab_.find(current);
        if (it != vocab_.end()) {
            tokens.push_back(it->second);
            return tokens;
        }
        
        // Try shorter version with ## prefix
        if (tokens.empty()) {
            // First iteration: try without ##
            current = current.substr(0, current.size() - 1);
        } else {
            // Subsequent iterations: add ## prefix
            current = continuing_subword_prefix_ + current.substr(0, current.size() - 1);
        }
    }
    
    // 3. If nothing matched, emit UNK
    tokens.push_back(unk_token_id_);
    return tokens;
}
```

#### 5.3.3 Loading from tokenizer.json

```json
{
  "model": {
    "type": "WordPiece",
    "vocab": { "[UNK]": 100, "[CLS]": 101, ... },
    "unk_token": "[UNK]",
    "continuing_subword_prefix": "##",
    "max_input_chars_per_word": 100
  }
}
```

### 5.4 Unigram (SentencePiece-compatible)

**Used by:** SentencePiece models, some LLMs.

#### 5.4.1 Data Structures

```cpp
namespace mlx_engine {

class UnigramTokenizer : public ITokenizer {
private:
    struct SentencePiece {
        std::string piece;
        float score;  // log-probability
    };
    
    std::vector<SentencePiece> pieces_;
    std::map<std::string, uint32_t> vocab_;
    std::vector<std::string> reverse_vocab_;
    uint32_t unk_token_id_ = 0;
    
public:
    std::vector<uint32_t> encode(const std::string& text) override;
    std::string decode(const std::vector<uint32_t>& tokens) override;
    std::string type() const override { return "Unigram"; }
    
private:
    std::vector<uint32_t> unigram_encode(const std::string& text);
    void load_vocab(const JsonValue& vocab_json);
};

} // namespace mlx_engine
```

#### 5.4.2 Unigram Encode Algorithm (Greedy Fallback)

**Note:** Full Unigram requires Viterbi decoding with a trained SentencePiece model. For tokenizer.json, we may only get a vocab list. Implement a greedy fallback:

```cpp
std::vector<uint32_t> UnigramTokenizer::unigram_encode(const std::string& text) {
    std::vector<uint32_t> tokens;
    size_t i = 0;
    
    while (i < text.size()) {
        // Try longest match first
        bool matched = false;
        
        for (size_t len = std::min(text.size() - i, max_piece_length); len > 0; --len) {
            std::string piece = text.substr(i, len);
            auto it = vocab_.find(piece);
            if (it != vocab_.end()) {
                tokens.push_back(it->second);
                i += len;
                matched = true;
                break;
            }
        }
        
        if (!matched) {
            // Emit UNK for unmatched character
            tokens.push_back(unk_token_id_);
            ++i;
        }
    }
    
    return tokens;
}
```

---

## 6. Phase 5: Post-Processing & Cleaners

**Why:** Tokenizers apply cleaners after tokenization (strip prefixes, filter special tokens, etc.).

**Files to create:**
- `include/mlx_engine/tokenizer/postprocessor.h`
- `src/tokenizer/postprocessor.cpp`

### 6.1 API Design

```cpp
namespace mlx_engine {

class IPostProcessor {
public:
    virtual std::vector<uint32_t> process(const std::vector<uint32_t>& tokens) = 0;
    virtual ~IPostProcessor() = default;
};

// Common post-processors
class TemplatePostProcessor : public IPostProcessor { ... };  // add BOS/EOS via template
class ReplacePostProcessor : public IPostProcessor { ... };   // replace token IDs
class SequencePostProcessor : public IPostProcessor { ... };  // chain multiple
```

### 6.2 TemplatePostProcessor

**tokenizer.json format:**
```json
{
  "post_processor": {
    "type": "TemplateProcessing",
    "single": [
      {"SpecialToken": {"id": "[CLS]", "type_id": 0}},
      {"Sequence": {"id": "A", "type_id": 0}}
    ],
    "pair": [
      {"SpecialToken": {"id": "[CLS]", "type_id": 0}},
      {"Sequence": {"id": "A", "type_id": 0}},
      {"SpecialToken": {"id": "[SEP]", "type_id": 0}},
      {"Sequence": {"id": "B", "type_id": 1}}
    ]
  }
}
```

**Implementation:**
```cpp
class TemplatePostProcessor : public IPostProcessor {
public:
    TemplatePostProcessor(
        std::vector<uint32_t> single_template,
        std::vector<uint32_t> pair_template,
        uint32_t cls_id,
        uint32_t sep_id)
        : single_template_(std::move(single_template)),
          pair_template_(std::move(pair_template)),
          cls_id_(cls_id),
          sep_id_(sep_id) {}
    
    std::vector<uint32_t> process(const std::vector<uint32_t>& tokens) override {
        // For single sequence: [CLS] + tokens + [SEP]
        std::vector<uint32_t> result;
        result.push_back(cls_id_);
        result.insert(result.end(), tokens.begin(), tokens.end());
        result.push_back(sep_id_);
        return result;
    }
    
private:
    std::vector<uint32_t> single_template_;
    std::vector<uint32_t> pair_template_;
    uint32_t cls_id_;
    uint32_t sep_id_;
};
```

---

## 7. Phase 6: Main Tokenizer Class

**Why:** Orchestrates all the above components.

**Files to create:**
- `include/mlx_engine/tokenizer/tokenizer.h`
- `src/tokenizer/tokenizer.cpp`

### 7.1 API Design

```cpp
namespace mlx_engine {

class Tokenizer {
public:
    // Load from tokenizer.json file
    static std::unique_ptr<Tokenizer> from_file(const std::string& filepath);
    
    // Load from JSON string
    static std::unique_ptr<Tokenizer> from_json(const std::string& json);
    
    // Core API
    std::vector<uint32_t> encode(const std::string& text) const;
    std::string decode(const std::vector<uint32_t>& tokens) const;
    
    // Batch operations
    std::vector<std::vector<uint32_t>> encode_batch(
        const std::vector<std::string>& texts) const;
    std::vector<std::string> decode_batch(
        const std::vector<std::vector<uint32_t>>& token_lists) const;
    
    // Accessors
    uint32_t vocab_size() const { return vocab_size_; }
    uint32_t bos_token_id() const { return bos_token_id_; }
    uint32_t eos_token_id() const { return eos_token_id_; }
    uint32_t unk_token_id() const { return unk_token_id_; }
    std::string bos_token() const { return bos_token_; }
    std::string eos_token() const { return eos_token_; }
    std::string unk_token() const { return unk_token_; }
    
    // Serialize back to JSON (for debugging/caching)
    std::string to_json() const;
    
private:
    Tokenizer();
    
    // Components
    std::unique_ptr<INormalizer> normalizer_;
    std::unique_ptr<IPreTokenizer> pre_tokenizer_;
    std::unique_ptr<ITokenizer> tokenizer_;  // BPE/WordPiece/Unigram
    std::unique_ptr<IPostProcessor> post_processor_;
    
    // Vocab
    std::map<std::string, uint32_t> vocab_;
    std::vector<std::string> reverse_vocab_;
    uint32_t vocab_size_;
    
    // Special tokens
    uint32_t bos_token_id_ = 0;
    uint32_t eos_token_id_ = 0;
    uint32_t unk_token_id_ = 0;
    std::string bos_token_;
    std::string eos_token_;
    std::string unk_token_;
    
    // Model type
    std::string model_type_;  // "BPE", "WordPiece", "Unigram"
    
    // Parsing
    void parse_from_json(const JsonValue& json);
    void load_vocab(const JsonValue& vocab_json);
    void load_model(const JsonValue& model_json);
    void load_normalizer(const JsonValue& norm_json);
    void load_pre_tokenizer(const JsonValue& pt_json);
    void load_post_processor(const JsonValue& pp_json);
    void load_added_tokens(const JsonValue& tokens_json);
};

} // namespace mlx_engine
```

### 7.2 Parsing Flow from tokenizer.json

```
tokenizer.json
  ├─ "model" or "tokenizer" → load_model() → creates BPE/WordPiece/Unigram
  ├─ "normalizer" → load_normalizer() → creates normalizer chain
  ├─ "pre_tokenizer" → load_pre_tokenizer() → creates pre-tokenizer chain
  ├─ "post_processor" → load_post_processor() → creates post-processor chain
  └─ "added_tokens" → load_added_tokens() → merges into vocab
```

### 7.3 Implementation: load_model()

```cpp
void Tokenizer::load_model(const JsonValue& model_json) {
    std::string type = model_json["type"].as_string();
    model_type_ = type;
    
    if (type == "BPE") {
        auto bpe = std::make_unique<BPETokenizer>();
        bpe->load_vocab(model_json["vocab"]);
        bpe->load_merges(model_json["merges"]);
        bpe->load_special_tokens(model_json["special_tokens"]);
        tokenizer_ = std::move(bpe);
    } else if (type == "WordPiece") {
        auto wp = std::make_unique<WordPieceTokenizer>();
        wp->load_vocab(model_json["vocab"]);
        wp->load_special_tokens(model_json["special_tokens"]);
        tokenizer_ = std::move(wp);
    } else if (type == "Unigram") {
        auto uni = std::make_unique<UnigramTokenizer>();
        uni->load_vocab(model_json["vocab"]);
        tokenizer_ = std::move(uni);
    } else {
        throw std::runtime_error("Unsupported tokenizer type: " + type);
    }
}
```

### 7.4 Implementation: encode()

```cpp
std::vector<uint32_t> Tokenizer::encode(const std::string& text) const {
    // 1. Normalize
    std::string normalized;
    if (normalizer_) {
        auto result = normalizer_->normalize(text);
        normalized = result.text;
    } else {
        normalized = text;
    }
    
    // 2. Pre-tokenize
    std::vector<Split> splits;
    if (pre_tokenizer_) {
        splits = pre_tokenizer_->pre_tokenize(normalized);
    } else {
        splits.push_back({normalized, true});
    }
    
    // 3. Tokenize each piece
    std::vector<uint32_t> all_tokens;
    for (const auto& split : splits) {
        auto tokens = tokenizer_->encode(split.text);
        all_tokens.insert(all_tokens.end(), tokens.begin(), tokens.end());
    }
    
    // 4. Post-process
    if (post_processor_) {
        all_tokens = post_processor_->process(all_tokens);
    }
    
    return all_tokens;
}
```

### 7.5 Implementation: decode()

```cpp
std::string Tokenizer::decode(const std::vector<uint32_t>& tokens) const {
    std::string result;
    
    for (uint32_t id : tokens) {
        if (id < reverse_vocab_.size()) {
            result += reverse_vocab_[id];
        }
    }
    
    // Post-decode processing (e.g., strip ## prefix for WordPiece)
    if (model_type_ == "WordPiece") {
        // Remove ## prefix and add space
        std::string cleaned;
        for (size_t i = 0; i < result.size(); ++i) {
            if (i + 1 < result.size() && result[i] == '#' && result[i+1] == '#') {
                // Skip ## and don't add space
                i += 2;
            } else {
                cleaned += result[i];
            }
        }
        result = cleaned;
    }
    
    return result;
}
```

---

## 8. Phase 7: Integration with Existing Code

**Why:** The tokenizer must plug into `llama_model`, `llama_context`, and `llama_server`.

**Files to modify:**
- `include/mlx_engine/llama/llama_model.h`
- `src/llama/llama_model.cpp`
- `include/mlx_engine/llama/llama_context.h`
- `src/llama/llama_context.cpp`
- `src/server/server.cpp`

### 8.1 llama_model — Load Tokenizer Alongside Model

**File:** `include/mlx_engine/llama/llama_model.h`

Add to existing class:
```cpp
#include "mlx_engine/tokenizer/tokenizer.h"

class llama_model {
public:
    // ... existing code ...
    
    // Load tokenizer from same directory as model
    bool load_tokenizer(const std::string& model_path);
    
    // Access tokenizer
    const Tokenizer& tokenizer() const { return *tokenizer_; }
    bool has_tokenizer() const { return tokenizer_ != nullptr; }
    
private:
    std::unique_ptr<Tokenizer> tokenizer_;
};
```

**File:** `src/llama/llama_model.cpp`

Add implementation:
```cpp
bool llama_model::load_tokenizer(const std::string& model_path) {
    // 1. Determine tokenizer path
    std::string tokenizer_path = find_tokenizer_file(model_path);
    if (tokenizer_path.empty()) {
        std::cerr << "Warning: No tokenizer found, using demo stub" << std::endl;
        return false;
    }
    
    // 2. Load tokenizer
    tokenizer_ = Tokenizer::from_file(tokenizer_path);
    if (!tokenizer_) {
        std::cerr << "Error: Failed to load tokenizer from " << tokenizer_path << std::endl;
        return false;
    }
    
    // 3. Sync vocab size with model metadata
    n_vocab_ = tokenizer_->vocab_size();
    
    // 4. Populate vocab_ and reverse_vocab_ for backward compatibility
    for (uint32_t i = 0; i < n_vocab_; ++i) {
        const std::string& token = tokenizer_->decode({i});
        vocab_[token] = i;
        reverse_vocab_[i] = token;
    }
    
    return true;
}

std::string llama_model::find_tokenizer_file(const std::string& model_path) {
    // Get directory of model file
    std::string dir = model_path.substr(0, model_path.find_last_of('/'));
    if (dir.empty()) dir = ".";
    
    // Try tokenizer.json first
    std::string path = dir + "/tokenizer.json";
    if (file_exists(path)) return path;
    
    // Try vocab.json + merges.txt (GPT-2 style)
    path = dir + "/vocab.json";
    if (file_exists(path)) return path;
    
    // Try tokenizer.model (SentencePiece)
    path = dir + "/tokenizer.model";
    if (file_exists(path)) return path;
    
    return "";
}
```

### 8.2 llama_context — Use Tokenizer for encode/decode

**File:** `include/mlx_engine/llama/llama_context.h`

Add to existing class:
```cpp
#include "mlx_engine/tokenizer/tokenizer.h"

class llama_context {
public:
    // ... existing code ...
    
    // New: encode text to tokens using tokenizer
    std::vector<uint32_t> encode_text(const std::string& text) const;
    
    // New: decode tokens to text using tokenizer
    std::string decode_tokens(const std::vector<uint32_t>& tokens) const;
    
    // Batch encode
    std::vector<std::vector<uint32_t>> encode_batch(
        const std::vector<std::string>& texts) const;
        
private:
    // Reference to model's tokenizer (set during init)
    const Tokenizer* tokenizer_ = nullptr;
};
```

**File:** `src/llama/llama_context.cpp`

Add implementation:
```cpp
std::vector<uint32_t> llama_context::encode_text(const std::string& text) const {
    if (!tokenizer_) {
        throw std::runtime_error("Tokenizer not loaded");
    }
    return tokenizer_->encode(text);
}

std::string llama_context::decode_tokens(const std::vector<uint32_t>& tokens) const {
    if (!tokenizer_) {
        throw std::runtime_error("Tokenizer not loaded");
    }
    return tokenizer_->decode(tokens);
}

std::vector<std::vector<uint32_t>> llama_context::encode_batch(
    const std::vector<std::string>& texts) const {
    
    if (!tokenizer_) {
        throw std::runtime_error("Tokenizer not loaded");
    }
    return tokenizer_->encode_batch(texts);
}
```

### 8.3 llama_server — Replace Demo Tokenizer

**File:** `src/server/server.cpp`

Replace `llama_server::init_vocab()` and `llama_server::tokenize()`:

**Before:**
```cpp
void llama_server::init_vocab() {
    // Simplified identity vocabulary for demo purposes
    for (int32_t i = 0; i < n_vocab_; ++i) {
        std::string token = "[token:" + std::to_string(i) + "]";
        vocab_[token] = i;
        reverse_vocab_[i] = token;
    }
    // Common tokens
    vocab_["<s>"] = 0;
    vocab_["</s>"] = 2;
    ...
}

std::vector<uint32_t> llama_server::tokenize(const std::string& text) {
    // Simplified tokenizer: split on whitespace and look up
    std::istringstream iss(text);
    std::string word;
    while (iss >> word) {
        auto it = vocab_.find(word);
        if (it != vocab_.end()) { tokens.push_back(it->second); }
        else { uint32_t id = std::hash<std::string>{}(word) % (n_vocab_ - 100) + 100; tokens.push_back(id); }
    }
    ...
}
```

**After:**
```cpp
void llama_server::init_vocab() {
    // If model has a tokenizer, use it
    if (model_ && model_->has_tokenizer()) {
        tokenizer_ = &model_->tokenizer();
        n_vocab_ = tokenizer_->vocab_size();
        bos_token_id_ = tokenizer_->bos_token_id();
        eos_token_id_ = tokenizer_->eos_token_id();
        
        // Populate vocab_ and reverse_vocab_ for backward compat
        for (uint32_t i = 0; i < n_vocab_; ++i) {
            const std::string& token = tokenizer_->decode({i});
            vocab_[token] = i;
            reverse_vocab_[i] = token;
        }
        return;
    }
    
    // Fall back to demo stub if no tokenizer loaded
    for (int32_t i = 0; i < n_vocab_; ++i) {
        std::string token = "[token:" + std::to_string(i) + "]";
        vocab_[token] = i;
        reverse_vocab_[i] = token;
    }
    vocab_["<s>"] = 0;
    vocab_["</s>"] = 2;
    ...
}

std::vector<uint32_t> llama_server::tokenize(const std::string& text) {
    if (tokenizer_) {
        return tokenizer_->encode(text);
    }
    // Fall back to demo
    std::istringstream iss(text);
    std::string word;
    while (iss >> word) {
        auto it = vocab_.find(word);
        if (it != vocab_.end()) { tokens.push_back(it->second); }
        else { uint32_t id = std::hash<std::string>{}(word) % (n_vocab_ - 100) + 100; tokens.push_back(id); }
    }
    ...
}
```

---

## 9. Phase 8: GGUF Tokenizer Support

**Why:** GGUF models may have tokenizer vocab embedded in the file.

**File:** `include/mlx_engine/ir/gguf_parser.h`

Add tokenizer extraction:
```cpp
namespace mlx_engine {
    class GGUFParser {
    public:
        // ... existing code ...
        
        // Extract tokenizer vocab from GGUF metadata
        static std::map<std::string, uint32_t> extract_tokenizer_vocab(
            const std::string& filepath);
        
        // Check if GGUF has embedded tokenizer
        static bool has_embedded_tokenizer(const std::string& filepath);
    };
}
```

**Implementation:**
```cpp
std::map<std::string, uint32_t> GGUFParser::extract_tokenizer_vocab(
    const std::string& filepath) {
    
    auto meta = get_metadata(filepath);
    
    // Check for tokenizer.ggml.tokens
    auto it = meta.find("tokenizer.ggml.tokens");
    if (it == meta.end()) return {};
    
    // Parse comma-separated tokens
    std::vector<std::string> tokens = split(it->second, ',');
    std::map<std::string, uint32_t> vocab;
    for (uint32_t i = 0; i < tokens.size(); ++i) {
        vocab[tokens[i]] = i;
    }
    
    return vocab;
}

bool GGUFParser::has_embedded_tokenizer(const std::string& filepath) {
    auto meta = get_metadata(filepath);
    return meta.find("tokenizer.ggml.tokens") != meta.end();
}
```

**Integration in llama_model:**
```cpp
bool llama_model::load_tokenizer(const std::string& model_path) {
    // Try tokenizer.json first
    std::string tokenizer_path = find_tokenizer_file(model_path);
    if (!tokenizer_path.empty()) {
        tokenizer_ = Tokenizer::from_file(tokenizer_path);
        if (tokenizer_) {
            n_vocab_ = tokenizer_->vocab_size();
            return true;
        }
    }
    
    // Fall back to GGUF embedded tokenizer
    if (GGUFParser::has_embedded_tokenizer(model_path)) {
        auto vocab = GGUFParser::extract_tokenizer_vocab(model_path);
        // Create a simple tokenizer from vocab
        tokenizer_ = create_simple_tokenizer(vocab);
        n_vocab_ = vocab.size();
        return true;
    }
    
    return false;
}
```

---

## 10. Phase 9: Tests & Demo

**Files to create:**
- `src/test_tokenizer.cpp` — comprehensive tokenizer tests
- `src/demo_tokenizer.cpp` — demo executable

### 10.1 Test Coverage

```cpp
// test_tokenizer.cpp

void test_bpe_gpt2() {
    // Load GPT-2 tokenizer.json
    auto tokenizer = Tokenizer::from_file("models/gpt2/tokenizer.json");
    
    // Test encode
    auto tokens = tokenizer->encode("Hello world");
    assert(!tokens.empty());
    
    // Test decode
    std::string text = tokenizer->decode(tokens);
    assert(text == "Hello world");  // or close approximation
    
    // Test special tokens
    assert(tokenizer->bos_token_id() == 50256);
    assert(tokenizer->eos_token_id() == 50256);
}

void test_wordpiece_bert() {
    auto tokenizer = Tokenizer::from_file("models/bert/tokenizer.json");
    
    auto tokens = tokenizer->encode("Hello world");
    // BERT typically adds [CLS] and [SEP]
    assert(tokens.front() == tokenizer->cls_token_id());
    assert(tokens.back() == tokenizer->sep_token_id());
}

void test_utf8() {
    auto tokenizer = Tokenizer::from_file("models/unicode/tokenizer.json");
    
    // Test multi-byte characters
    auto tokens = tokenizer->encode("Hello 世界");
    assert(!tokens.empty());
    
    std::string text = tokenizer->decode(tokens);
    assert(text == "Hello 世界");
}

void test_batch() {
    auto tokenizer = Tokenizer::from_file("models/gpt2/tokenizer.json");
    
    std::vector<std::string> texts = {"Hello", "World", "Test"};
    auto token_lists = tokenizer->encode_batch(texts);
    assert(token_lists.size() == 3);
}

void test_json_parser() {
    std::string json = R"({
        "name": "test",
        "version": 1,
        "items": [1, 2, 3],
        "nested": {"key": "value"}
    })";
    
    auto val = JsonParser::parse(json);
    assert(val["name"].as_string() == "test");
    assert(val["version"].as_int() == 1);
    assert(val["items"].as_array().size() == 3);
    assert(val["nested"]["key"].as_string() == "value");
}

void test_utf8_utils() {
    // Test encoding/decoding
    std::string original = "Hello 世界";
    auto cp = utf8_decode(original.data(), original.data() + original.size());
    assert(cp == 0x4E16);  // 世
    
    std::string encoded;
    utf8_encode(0x4E16, encoded);
    assert(encoded == "世");
}
```

### 10.2 Demo Executable

```cpp
// demo_tokenizer.cpp

int main() {
    std::cout << "=== mlx_engine Tokenizer Demo ===" << std::endl;
    
    // Load tokenizer
    std::string model_path = "models/gpt2";
    auto tokenizer = Tokenizer::from_file(model_path + "/tokenizer.json");
    
    std::cout << "Vocab size: " << tokenizer->vocab_size() << std::endl;
    std::cout << "BOS token: " << tokenizer->bos_token() 
              << " (ID: " << tokenizer->bos_token_id() << ")" << std::endl;
    std::cout << "EOS token: " << tokenizer->eos_token() 
              << " (ID: " << tokenizer->eos_token_id() << ")" << std::endl;
    
    // Encode/decode demo
    std::string text = "The quick brown fox jumps over the lazy dog";
    std::cout << "\nOriginal: " << text << std::endl;
    
    auto tokens = tokenizer->encode(text);
    std::cout << "Tokens (" << tokens.size() << "): ";
    for (auto t : tokens) std::cout << t << " ";
    std::cout << std::endl;
    
    std::string decoded = tokenizer->decode(tokens);
    std::cout << "Decoded: " << decoded << std::endl;
    
    return 0;
}
```

### 10.3 CMakeLists.txt Changes

```cmake
# Add tokenizer sources to library
file(GLOB TOKENIZER_SOURCES 
    src/tokenizer/*.cpp
)
set(LIB_SOURCES ${LIB_SOURCES} ${TOKENIZER_SOURCES})

# Add test and demo executables
add_executable(test_tokenizer src/test_tokenizer.cpp)
target_link_libraries(test_tokenizer mlx_engine)

add_executable(demo_tokenizer src/demo_tokenizer.cpp)
target_link_libraries(demo_tokenizer mlx_engine)
```

---

## 11. Phase 10: Performance Optimizations

**Why:** Tokenization can be a bottleneck for real-time inference.

**Optimizations to consider:**
1. **Cache encoded results** — if same text is encoded multiple times
2. **Pre-allocate buffers** — avoid repeated string allocations
3. **Parallel batch encoding** — encode multiple texts in parallel
4. **Fast lookup tables** — use hash maps with reserved buckets
5. **SIMD for UTF-8 validation** — if needed

### 11.1 Tokenizer Cache

**File:** `include/mlx_engine/tokenizer/tokenizer_cache.h`

```cpp
namespace mlx_engine {

class TokenizerCache {
public:
    explicit TokenizerCache(size_t max_size = 1000) : max_size_(max_size) {}
    
    // LRU cache for encode results
    std::optional<std::vector<uint32_t>> get(const std::string& text);
    void put(const std::string& text, const std::vector<uint32_t>& tokens);
    void clear();
    size_t size() const { return cache_.size(); }
    
private:
    std::list<std::pair<std::string, std::vector<uint32_t>>> cache_;
    std::map<std::string, std::list<std::pair<std::string, std::vector<uint32_t>>>::iterator> lookup_;
    size_t max_size_;
};

} // namespace mlx_engine
```

**Implementation:**
```cpp
std::optional<std::vector<uint32_t>> TokenizerCache::get(const std::string& text) {
    auto it = lookup_.find(text);
    if (it == lookup_.end()) return std::nullopt;
    
    // Move to front (most recently used)
    cache_.splice(cache_.begin(), cache_, it->second);
    return it->second->second;
}

void TokenizerCache::put(const std::string& text, const std::vector<uint32_t>& tokens) {
    // Check if already in cache
    auto it = lookup_.find(text);
    if (it != lookup_.end()) {
        it->second->second = tokens;
        cache_.splice(cache_.begin(), cache_, it->second);
        return;
    }
    
    // Evict if at capacity
    if (cache_.size() >= max_size_) {
        auto& back = cache_.back();
        lookup_.erase(back.first);
        cache_.pop_back();
    }
    
    // Add new entry
    cache_.push_front({text, tokens});
    lookup_[text] = cache_.begin();
}

void TokenizerCache::clear() {
    cache_.clear();
    lookup_.clear();
}
```

### 11.2 Integration with Tokenizer

```cpp
class Tokenizer {
public:
    explicit Tokenizer(size_t cache_size = 1000) 
        : cache_(cache_size) {}
    
    std::vector<uint32_t> encode(const std::string& text) const {
        // Check cache first
        auto cached = cache_.get(text);
        if (cached) return *cached;
        
        // Encode
        auto tokens = encode_internal(text);
        
        // Store in cache
        cache_.put(text, tokens);
        
        return tokens;
    }
    
private:
    mutable TokenizerCache cache_;
};
```

---

## 12. File Structure Summary

```
include/mlx_engine/tokenizer/
  ├── json_parser.h
  ├── utf8.h
  ├── normalizer.h
  ├── pretokenizer.h
  ├── tokenizer_base.h
  ├── bpe_tokenizer.h
  ├── wordpiece_tokenizer.h
  ├── unigram_tokenizer.h
  ├── postprocessor.h
  ├── tokenizer.h
  └── tokenizer_cache.h

src/tokenizer/
  ├── json_parser.cpp
  ├── utf8.cpp
  ├── normalizer.cpp
  ├── pretokenizer.cpp
  ├── bpe_tokenizer.cpp
  ├── wordpiece_tokenizer.cpp
  ├── unigram_tokenizer.cpp
  ├── postprocessor.cpp
  ├── tokenizer.cpp
  └── tokenizer_cache.cpp

src/
  ├── test_tokenizer.cpp
  └── demo_tokenizer.cpp
```

---

## 13. Implementation Priority

| Phase | Description | Estimated Days | Dependencies |
|-------|-------------|----------------|--------------|
| 1 | JSON Parser Upgrade | 2-3 | None |
| 2 | UTF-8 Utilities | 1-2 | None |
| 3 | Normalizers & Pre-tokenizers | 2-3 | Phase 2 |
| 4a | BPE Tokenizer | 2-3 | Phase 3 |
| 4b | WordPiece Tokenizer | 1-2 | Phase 3 |
| 4c | Unigram Tokenizer | 2-3 | Phase 3 |
| 5 | Post-processors | 1-2 | Phase 4 |
| 6 | Main Tokenizer Class | 2-3 | Phases 1-5 |
| 7 | Integration with Existing Code | 2-3 | Phase 6 |
| 8 | GGUF Tokenizer Support | 1-2 | Phase 7 |
| 9 | Tests & Demo | 2-3 | Phase 7 |
| 10 | Performance Optimizations | 1-2 | Phase 9 |
| **Total** | | **15-22** | |

---

## 14. Key Challenges & Mitigations

### 14.1 tokenizer.json Schema Variations

**Challenge:** Different models use slightly different schemas.

**Mitigation:**
- Implement robust parsing with fallbacks
- Test against multiple model architectures (GPT-2, BERT, LLaMA)
- Log warnings for unsupported features

### 14.2 Unicode Normalization

**Challenge:** NFD/NFC can be complex.

**Mitigation:**
- Implement basic ASCII-only normalization first
- Add Unicode support using a library like `icu4c` if needed
- Document limitations

### 14.3 BPE Merge Rules

**Challenge:** Must handle both formats: `["e n", "i n"]` and `[["e","n"], ["i","n"]]`.

**Mitigation:**
- Implement format detection logic
- Test with both formats

### 14.4 Byte-level BPE

**Challenge:** Some tokenizers (like GPT-2) use byte-level BPE.

**Mitigation:**
- Implement byte-to-char mapping
- Test with GPT-2 specifically

### 14.5 Memory Usage

**Challenge:** Large vocabularies (50k+ tokens) need efficient storage.

**Mitigation:**
- Use `std::unordered_map` with reserved buckets
- Consider memory-mapped vocab files for very large models

---

## 15. Success Criteria

1. ✅ Can load and parse `tokenizer.json` from any HuggingFace model
2. ✅ Correctly tokenizes text for BPE, WordPiece, and Unigram models
3. ✅ Properly handles UTF-8 multi-byte characters
4. ✅ Integrates with `llama_model`, `llama_context`, and `llama_server`
5. ✅ Falls back to GGUF vocab if tokenizer.json not available
6. ✅ Round-trip encoding/decoding preserves text (or close approximation)
7. ✅ Batch encoding works correctly
8. ✅ Tests pass for common models (GPT-2, BERT, LLaMA)

---

## 16. Testing Strategy

### 16.1 Unit Tests

- JSON parser: parse/serialize round-trip, error handling
- UTF-8: encode/decode, validation, edge cases
- Normalizers: lowercase, strip, sequence
- Pre-tokenizers: whitespace, digits, sequence
- BPE: merge rules, byte-level BPE
- WordPiece: ## prefix, UNK handling
- Unigram: greedy fallback
- Post-processors: template processing

### 16.2 Integration Tests

- Load real tokenizer.json files from HuggingFace models
- Compare output with Python tokenizer (HuggingFace transformers library)
- Test with llama_model and llama_context

### 16.3 Performance Tests

- Measure encode/decode speed for various text lengths
- Test cache hit rate
- Compare with Python tokenizer performance

---

## 17. Future Enhancements

1. **Full Viterbi decoding for Unigram** — requires SentencePiece model file
2. **Regex-based pre-tokenization** — for more complex splitting rules
3. **Dynamic padding/truncation** — integrate with batching
4. **Streaming tokenization** — for real-time inference
5. **Quantized tokenizer** — for memory-constrained environments

---

## 18. References

- [HuggingFace Tokenizers Documentation](https://huggingface.co/docs/tokenizers)
- [tokenizer.json Schema](https://huggingface.co/docs/tokenizers/how_to_create_tokenizer)
- [BPE Algorithm](https://en.wikipedia.org/wiki/Byte_pair_encoding)
- [WordPiece Algorithm](https://en.wikipedia.org/wiki/Word_piece_segmentation)
- [SentencePiece](https://github.com/google/sentencepiece)
- [UTF-8 Specification](https://tools.ietf.org/html/rfc3629)

---

## 19. Appendix: Example tokenizer.json Structure

```json
{
  "version": "1.0",
  "truncation": null,
  "padding": null,
  "normalizer": {
    "type": "Sequence",
    "normalizers": [
      {"type": "NFD"},
      {"type": "Lowercase"},
      {"type": "StripAccents"}
    ]
  },
  "pre_tokenizer": {
    "type": "Sequence",
    "pretokenizers": [
      {"type": "Whitespace"},
      {"type": "Digits", "pattern": "Group(1)"}
    ]
  },
  "tokenizer": {
    "type": "BPE",
    "dropout": null,
    "unk_token": null,
    "continuing_subword_prefix": null,
    "end_of_word_suffix": null,
    "fuse_unk": false,
    "vocab": {
      "!": 0,
      "\"": 1,
      "#": 2,
      ...
    },
    "merges": [
      "e n",
      "i n",
      "a l",
      ...
    ]
  },
  "post_processor": {
    "type": "TemplateProcessing",
    "single": [
      {"SpecialToken": {"id": "[CLS]", "type_id": 0}},
      {"Sequence": {"id": "A", "type_id": 0}}
    ],
    "pair": [
      {"SpecialToken": {"id": "[CLS]", "type_id": 0}},
      {"Sequence": {"id": "A", "type_id": 0}},
      {"SpecialToken": {"id": "[SEP]", "type_id": 0}},
      {"Sequence": {"id": "B", "type_id": 1}}
    ]
  },
  "decoder": {
    "type": "BPE",
    "dropout": null,
    "unk_token": null,
    "continuing_subword_prefix": null,
    "end_of_word_suffix": null,
    "fuse_unk": false
  },
  "added_tokens": [
    {
      "id": 0,
      "content": "[PAD]",
      "single_word": false,
      "lstrip": false,
      "rstrip": false,
      "normalized": false,
      "special": true
    }
  ]
}
```

---

**End of Document**
