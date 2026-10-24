# Load Model Example

Demonstrates loading a GGUF model file and extracting metadata.

## What This Demonstrates

- Loading a GGUF model file
- Extracting model metadata (architecture, vocab size, dimensions)
- Basic model validation

## Prerequisites

- CMake 3.18+
- C++17 compatible compiler
- A GGUF model file (optional - see usage below)

## Building

```bash
cmake -S .. -B build
cmake --build build --target load_model
```

## Running

With a model file:
```bash
./build/examples/load_model path/to/model.gguf
```

Without a model file:
```bash
./build/examples/load_model
```

## Expected Output (with model)

```
=== Load Model Example ===

Loading model: path/to/model.gguf

Model loaded successfully!
  Architecture: llama
  Vocabulary size: 32000
  Hidden size: 768
  Number of layers: 12
  Number of heads: 12

Model loading complete!
```

## Expected Output (without model)

```
=== Load Model Example ===

Usage: ./load_model <path_to_model.gguf>

This example loads a GGUF model file and prints its metadata.
Without a model file, it demonstrates the loading infrastructure.
```

## Key Concepts

1. **GGUF**: A file format for storing quantized models
2. **LlamaModel**: Loads and manages model weights and metadata
3. **Metadata**: Model architecture, dimensions, vocabulary size
