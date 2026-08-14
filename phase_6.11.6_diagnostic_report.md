# Phase 6.11.6 — dispatch_matmul Dimension Mismatch: Diagnostic Report

## Summary

The ASan heap-buffer-overflow in `dispatch_matmul` is caused by **two distinct bugs**:

1. **Wrong `n_rows` parameter in `attn_output` projection**: The call passes `n_embd` instead of `n_tokens` as the row count.
2. **`dispatch_gemm` cannot handle non-square weights**: The FFN gate/up/down projections use non-square weights, but `dispatch_gemm` assumes square weights.

## Failing Operation

**Exact location:** `src/llm/transformer_executor.cpp:514`
**Operation:** Attention output projection (Step 7 of `execute_attention`)
**Layer:** Layer 0 (first layer)

## Complete Call Stack

```
#0  __asan_memset (backend.h:456)
#1  mlx_engine::Backend::dispatch_matmul (backend.h:456)
#2  mlx_engine::CpuBackend::dispatch_matmul (cpu_backend.h:72)
#3  mlx_engine::WeightDispatcher::dispatch_gemm (weight_dispatcher.cpp:156)
#4  mlx_engine::TransformerExecutor::execute_attention (transformer_executor.cpp:514)
#5  mlx_engine::TransformerExecutor::execute_layer (transformer_executor.cpp:323)
#6  mlx_engine::TransformerExecutor::prefill (transformer_executor.cpp:121)
#7  test_prefill() (test_transformer_executor.cpp:230)
#8  main (test_transformer_executor.cpp:1235)
```

## dispatch_matmul Contract

From `include/mlx_engine/backend/backend.h:454-461`:

```cpp
static void dispatch_matmul(const float* A, const float* B, float* C,
                             int64_t M, int64_t K, int64_t N) {
    std::memset(C, 0, M * N * sizeof(float));  // <-- OVERFLOW HERE
    for (int64_t i = 0; i < M; ++i)
        for (int64_t k = 0; k < K; ++k)
            for (int64_t j = 0; j < N; ++j)
                C[i * N + j] += A[i * K + k] * B[k * N + j];
}
```

**Contract:** Computes `C = A @ B` where:
- `A = [M, K]`
- `B = [K, N]`
- `C = [M, N]`

## dispatch_gemm Contract

From `src/llm/weight_dispatcher.cpp:134-194`:

```cpp
void WeightDispatcher::dispatch_gemm(
    const std::string& weight_name,
    const float* x,
    float* y,
    int64_t n_rows,
    int64_t n_cols)
{
    // ...
    backend_->dispatch_matmul(x, W, y, n_rows, n_cols, n_cols);
    // ...
}
```

**Contract:** Computes `y = x @ W` where:
- `x = [n_rows, n_cols]`
- `W = [n_cols, n_cols]` (ASSUMES SQUARE!)
- `y = [n_rows, n_cols]`

**Critical flaw:** `dispatch_gemm` assumes `W` is square `[n_cols, n_cols]` and uses `n_cols` for both K and N dimensions.

## A Shape Table

### attn_output Projection (Line 514)

| Tensor | Shape | Elements | Bytes |
|--------|-------|----------|-------|
| A (attn_output) | [4, 64] | 256 | 1024 |
| W (attn_output) | [64, 64] | 4096 | 16384 |
| y (attn_proj) | [4, 64] | 256 | 1024 |

**dispatch_matmul call:** `dispatch_matmul(x, W, y, 64, 64, 64)`
- memset writes: 64 × 64 × 4 = **16384 bytes**
- y allocation: 4 × 64 × 4 = **1024 bytes**
- **OVERFLOW: 15360 bytes!**

**Correct call:** `dispatch_matmul(x, W, y, 4, 64, 64)`
- memset writes: 4 × 64 × 4 = **1024 bytes** (matches allocation)

### ffn_gate Projection (Line 576)

| Tensor | Shape | Elements | Bytes |
|--------|-------|----------|-------|
| A (normed) | [4, 64] | 256 | 1024 |
| W (ffn_gate) | [128, 64] | 8192 | 32768 |
| y (gate_out) | [4, 128] | 512 | 2048 |

**dispatch_matmul call:** `dispatch_matmul(x, W, y, 128, 64, 64)`
- This is WRONG on multiple levels:
  - M=128 but x has only 4 rows
  - W is [128, 64], not [64, 64]
  - N=64 but y has 128 columns

**Correct computation:** `y = x @ W^T`
- x = [4, 64]
- W^T = [64, 128]
- y = [4, 128]

**Problem:** `dispatch_gemm` cannot handle this because it assumes W is square.

## dispatch_gemm Calls Analysis

### Line 514: attn_output
```cpp
weight_dispatcher_->dispatch_gemm(prefix + "attn_output", attn_ptr, proj_ptr, n_embd, n_embd);
```
- **Bug:** Passes `n_embd` as n_rows, but should pass `n_tokens`
- **Current:** `dispatch_matmul(x, W, y, 64, 64, 64)` → writes 16384 bytes
- **Correct:** `dispatch_matmul(x, W, y, 4, 64, 64)` → writes 1024 bytes

### Line 576: ffn_gate
```cpp
weight_dispatcher_->dispatch_gemm(prefix + "ffn_gate", normed_ptr, gate_ptr, n_ff, n_embd);
```
- **Bug:** dispatch_gemm assumes W is square [n_cols, n_cols] = [64, 64]
- **Actual:** W is [128, 64] (non-square)
- **Cannot be fixed** by just changing parameters — requires different dispatch approach

### Line 577: ffn_up
```cpp
weight_dispatcher_->dispatch_gemm(prefix + "ffn_up", normed_ptr, up_ptr, n_ff, n_embd);
```
- Same issue as ffn_gate

### Line 590: ffn_down
```cpp
weight_dispatcher_->dispatch_gemm(prefix + "ffn_down", hidden_ptr, down_ptr, n_embd, n_ff);
```
- **Bug:** dispatch_gemm assumes W is square [n_cols, n_cols] = [128, 128]
- **Actual:** W is [64, 128] (non-square)
- **Cannot be fixed** by just changing parameters

## Weight Orientation

From test log:
```
[WeightDispatcher] Loading blk.0.attn_output: F32 [64, 64]
[WeightDispatcher] Loading blk.0.ffn_gate: F32 [128, 64]
[WeightDispatcher] Loading blk.0.ffn_up: F32 [128, 64]
[WeightDispatcher] Loading blk.0.ffn_down: F32 [64, 128]
```

**Weight storage format:** `[out_features, in_features]`

**dispatch_gemm interpretation:** `y = x @ W` where x=[n_rows, n_cols], W=[n_cols, n_cols]
- This computes: `y[i,j] = sum_k(x[i,k] * W[k,j])`
- For this to work with W=[out, in], we need: `y = x @ W^T`
- So dispatch_gemm should compute: `y = x @ W^T`

## Flattening Analysis

**No flattening issue.** All tensors are properly 2D:
- Input: `[n_tokens, hidden]`
- Weight: `[out_features, in_features]`
- Output: `[n_tokens, out_features]`

## Prefill vs Decode

**Prefill fails.** The test only runs prefill with 4 tokens.
- n_tokens = 4
- n_embd = 64
- n_ff = 128

**Decode not tested** — would fail similarly with n_tokens = 1.

## Layer Behavior

**Layer 0 fails** at the attn_output projection (first matmul in the layer).
- Layer 0: Q/K/V projections use `dispatch_fused_rms_norm_gemv` (works)
- Layer 0: attn_output projection uses `dispatch_gemm` (FAILS)
- Layer 0: FFN projections use `dispatch_gemm` (would fail if reached)

## Root Cause

**Two distinct bugs:**

### Bug 1: Wrong n_rows in attn_output call (Line 514)
```cpp
// CURRENT (WRONG):
weight_dispatcher_->dispatch_gemm(prefix + "attn_output", attn_ptr, proj_ptr, n_embd, n_embd);

// CORRECT:
weight_dispatcher_->dispatch_gemm(prefix + "attn_output", attn_ptr, proj_ptr, n_tokens, n_embd);
```

This causes `dispatch_matmul` to write `n_embd * n_embd * 4` bytes instead of `n_tokens * n_embd * 4` bytes.

### Bug 2: dispatch_gemm cannot handle non-square weights
The FFN gate/up/down projections use non-square weights:
- ffn_gate: [128, 64]
- ffn_up: [128, 64]
- ffn_down: [64, 128]

But `dispatch_gemm` assumes square weights and calls:
```cpp
backend_->dispatch_matmul(x, W, y, n_rows, n_cols, n_cols);
```

This is fundamentally incompatible with non-square weights. The fix requires either:
1. Adding a new dispatch function that accepts explicit M, K, N dimensions
2. Storing weights transposed
3. Using a different computation strategy

## Smallest Reproducer

```cpp
// Model config: n_tokens=4, n_embd=64, n_ff=128
// Weight: attn_output [64, 64]
// Output allocation: [4, 64] = 1024 bytes

// WRONG call:
dispatch_gemm("attn_output", x, y, 64, 64);
// dispatch_matmul(x, W, y, 64, 64, 64)
// memset writes: 64*64*4 = 16384 bytes
// y allocation: 4*64*4 = 1024 bytes
// OVERFLOW: 15360 bytes

// CORRECT call:
dispatch_gemm("attn_output", x, y, 4, 64);
// dispatch_matmul(x, W, y, 4, 64, 64)
// memset writes: 4*64*4 = 1024 bytes
// y allocation: 4*64*4 = 1024 bytes
// OK
```

## Recommended Minimal Fix

### Fix 1: Change attn_output call (line 514)
```cpp
// Change:
weight_dispatcher_->dispatch_gemm(prefix + "attn_output", attn_ptr, proj_ptr, n_embd, n_embd);
// To:
weight_dispatcher_->dispatch_gemm(prefix + "attn_output", attn_ptr, proj_ptr, n_tokens, n_embd);
```

### Fix 2: Add new dispatch function for non-square weights
Add a new function to WeightDispatcher:
```cpp
void dispatch_gemm_2d(
    const std::string& weight_name,
    const float* x,
    float* y,
    int64_t M,  // output rows
    int64_t K,  // input dim
    int64_t N); // output cols (weight rows)
```

Or modify dispatch_gemm to accept 3 dimensions:
```cpp
void dispatch_gemm(
    const std::string& weight_name,
    const float* x,
    float* y,
    int64_t M,  // output rows
    int64_t K,  // input dim
    int64_t N); // output cols
```

Then update all calls:
```cpp
// attn_output: y = x @ W, x=[n_tokens, n_embd], W=[n_embd, n_embd], y=[n_tokens, n_embd]
dispatch_gemm(prefix + "attn_output", attn_ptr, proj_ptr, n_tokens, n_embd, n_embd);

// ffn_gate: y = x @ W^T, x=[n_tokens, n_embd], W=[n_ff, n_embd], y=[n_tokens, n_ff]
// This requires transposing W or using a different computation
dispatch_gemm_transpose(prefix + "ffn_gate", normed_ptr, gate_ptr, n_tokens, n_embd, n_ff);
```

## Verification

After fixes:
1. Standalone reproducer should pass
2. `test_transformer_executor` should pass all tests
3. `mlx_demo` should continue to pass
4. `demo_phase9` should continue to pass

## Conclusion

The dispatch_matmul dimension mismatch has two root causes:
1. **Wrong parameter**: `dispatch_gemm` is called with `n_embd` instead of `n_tokens` for the attn_output projection
2. **Design limitation**: `dispatch_gemm` cannot handle non-square weights, which are required for FFN projections

The first bug causes the immediate ASan crash. The second bug would cause failures if the first were fixed.
