# Tokenizer Example

Demonstrates loading and using a tokenizer for text encoding/decoding.

## What This Demonstrates

- Loading a tokenizer from JSON configuration
- Encoding text to token IDs
- Decoding token IDs back to text
- BPE tokenizer basics

## Prerequisites

- CMake 3.18+
- C++17 compatible compiler

## Building

```bash
cmake -S .. -B build
cmake --build build --target tokenize
```

## Running

```bash
./build/examples/tokenize
```

## Expected Output

```
=== Tokenizer Example ===

Tokenizer type: bpe
Vocabulary size: 6

Input: "Hello World"
Tokens: [2, 0, 0, 0, 0, 0, 0]

Token IDs: [2, 3]
Decoded: "HelloWorld"

Tokenizer example complete!
```

## Key Concepts

1. **Tokenizer**: Converts text to token IDs and vice versa
2. **BPE**: Byte Pair Encoding - a subword tokenization algorithm
3. **Encode**: Text → Token IDs
4. **Decode**: Token IDs → Text
5. **Vocabulary**: Mapping of tokens to integer IDs
