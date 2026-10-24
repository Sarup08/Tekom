# Chat Completion Example

Demonstrates loading a model and performing chat completion.

## What This Demonstrates

- Loading a GGUF model
- Creating a LlamaContext for inference
- Chat message formatting
- Chat completion API structure

## Prerequisites

- CMake 3.18+
- C++17 compatible compiler
- A GGUF model file (optional - see usage below)

## Building

```bash
cmake -S .. -B build
cmake --build build --target chat_completion
```

## Running

With a model file:
```bash
./build/examples/chat_completion path/to/model.gguf
```

Without a model file:
```bash
./build/examples/chat_completion
```

## Expected Output (with model)

```
=== Chat Completion Example ===

Loading model: path/to/model.gguf

Context created successfully!
  Context size: 2048 tokens

Chat messages:
  [system]: You are a helpful assistant.
  [user]: Hello!

Chat completion complete!
```

## Expected Output (without model)

```
=== Chat Completion Example ===

Usage: ./chat_completion <path_to_model.gguf>

This example demonstrates chat completion with a loaded model.
Without a model file, it shows the API structure.
```

## Key Concepts

1. **LlamaModel**: Loads model weights and metadata
2. **LlamaContext**: Manages inference state and KV cache
3. **Chat Messages**: System/user/assistant message roles
4. **Context Size**: Number of tokens the model can process
