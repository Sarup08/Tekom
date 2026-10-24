# Streaming Example

Demonstrates streaming text generation from a loaded model.

## What This Demonstrates

- Loading a GGUF model
- Creating a LlamaContext for inference
- Streaming token generation
- Sampling parameters (temperature, top_p)

## Prerequisites

- CMake 3.18+
- C++17 compatible compiler
- A GGUF model file (optional - see usage below)

## Building

```bash
cmake -S .. -B build
cmake --build build --target streaming
```

## Running

With a model file:
```bash
./build/examples/streaming path/to/model.gguf
```

Without a model file:
```bash
./build/examples/streaming
```

## Expected Output (with model)

```
=== Streaming Example ===

Loading model: path/to/model.gguf

Context created successfully!

Prompt: The quick brown fox jumps over the lazy dog.
Streaming tokens:
  Sampling params:
    temperature: 0.8
    top_p: 0.95

Streaming example complete!
```

## Expected Output (without model)

```
=== Streaming Example ===

Usage: ./streaming <path_to_model.gguf>

This example demonstrates streaming text generation.
Without a model file, it shows the streaming API structure.
```

## Key Concepts

1. **Streaming**: Generate tokens one at a time as they're produced
2. **Sampling**: Control randomness with temperature and top_p
3. **Temperature**: Higher = more random, lower = more deterministic
4. **Top_p**: Nucleus sampling - consider tokens with cumulative probability p
