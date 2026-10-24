# Hello Tensor

A minimal example demonstrating basic tensor creation and operations.

## What This Demonstrates

- Creating tensors with shapes and data types
- Using the CPU memory allocator
- Element-wise tensor operations (addition)

## Prerequisites

- CMake 3.18+
- C++17 compatible compiler

## Building

```bash
cmake -S .. -B build
cmake --build build --target hello_tensor
```

## Running

```bash
./build/examples/hello_tensor
```

## Expected Output

```
=== Hello Tensor ===

Tensor A:
  Shape: [2, 3]
  Values: 1 2 3 4 5 6
Tensor B:
  Values: 10 11 12 13 14 15
A + B:
  Shape: [2, 3]
  Values: 11 13 15 17 19 21

Hello Tensor complete!
```

## Key Concepts

1. **Tensor**: Immutable handle to data with shape and dtype
2. **Shape**: Dimensions of the tensor (e.g., [2, 3])
3. **DType**: Data type (e.g., FLOAT32)
4. **Allocator**: Manages memory for tensors
5. **Ops**: Element-wise operations like add, sub, mul, div
