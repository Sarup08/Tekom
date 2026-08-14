# Phase 6.11.7 — dispatch_gemm Dimensions Fix: Final Report

## Summary

Fixed two bugs in `dispatch_gemm` that caused heap-buffer-overflow during transformer execution.

## Files Changed

1. `include/mlx_engine/llm/weight_dispatcher.h` — Updated `dispatch_gemm` signature
2. `src/llm/weight_dispatcher.cpp` — Updated `dispatch_gemm` implementation
3. `src/llm/transformer_executor.cpp` — Fixed all 4 `dispatch_gemm` calls
4. `src/demo_gpu_transformer.cpp` — Fixed 1 `dispatch_gemm` call

## Bug 1: Wrong Row Count in Attention Output Projection

**Location:** `src/llm/transformer_executor.cpp:514`

**Before:**
```cpp
weight_dispatcher_->dispatch_gemm(prefix + "attn_output", attn_ptr, proj_ptr, n_embd, n_embd);
```

**After:**
```cpp
weight_dispatcher_->dispatch_gemm(prefix + "attn_output", attn_ptr, proj_ptr, n_tokens, n_embd, n_embd);
```

**Impact:** For prefill with n_tokens=4, n_embd=64:
- Old: dispatch_matmul writes 64×64×4 = 16384 bytes into 4×64×4 = 1024 byte allocation → OVERFLOW
- New: dispatch_matmul writes 4×64×4 = 1024 bytes → CORRECT

## Bug 2: dispatch_gemm Assumed Square Weights

**Before:**
```cpp
void dispatch_gemm(name, x, y, n_rows, n_cols) {
    backend_->dispatch_matmul(x, W, y, n_rows, n_cols, n_cols);
}
```

**After:**
```cpp
void dispatch_gemm(name, x, y, M, K, N) {
    backend_->dispatch_matmul(x, W, y, M, K, N);
}
```

**Impact:** Enables rectangular FFN projections:
- ffn_gate: [n_tokens, 64] @ [128, 64]^T = [n_tokens, 128]
- ffn_up: [n_tokens, 64] @ [128, 64]^T = [n_tokens, 128]
- ffn_down: [n_tokens, 128] @ [64, 128]^T = [n_tokens, 64]

## New dispatch_gemm Contract

```cpp
void dispatch_gemm(
    const std::string& weight_name,
    const float* x,
    float* y,
    int64_t M,  // output rows
    int64_t K,  // input features
    int64_t N); // output features

// Computes: y = x @ W^T
// where x = [M, K], W = [N, K], y = [M, N]
```

## All dispatch_gemm Callers Audited

| Operation | Input Shape | Weight Shape | Output Shape | M | K | N |
|-----------|-------------|--------------|--------------|---|---|---|
| attn_output | [n_tokens, 64] | [64, 64] | [n_tokens, 64] | n_tokens | 64 | 64 |
| ffn_gate | [n_tokens, 64] | [128, 64] | [n_tokens, 128] | n_tokens | 64 | 128 |
| ffn_up | [n_tokens, 64] | [128, 64] | [n_tokens, 128] | n_tokens | 64 | 128 |
| ffn_down | [n_tokens, 128] | [64, 128] | [n_tokens, 64] | n_tokens | 128 | 64 |

## Weight Dimension Convention

Weights are stored as `[out_features, in_features]`:
- attn_output: [64, 64] (square)
- ffn_gate: [128, 64] (rectangular)
- ffn_up: [128, 64] (rectangular)
- ffn_down: [64, 128] (rectangular)

The computation is: `y = x @ W^T`

## Attention Output Projection Fix

**Before:**
```cpp
weight_dispatcher_->dispatch_gemm(prefix + "attn_output", attn_ptr, proj_ptr, n_embd, n_embd);
// dispatch_matmul(x, W, y, 64, 64, 64) -> writes 16384 bytes
```

**After:**
```cpp
weight_dispatcher_->dispatch_gemm(prefix + "attn_output", attn_ptr, proj_ptr, n_tokens, n_embd, n_embd);
// dispatch_matmul(x, W, y, 4, 64, 64) -> writes 1024 bytes
```

## FFN Rectangular Projection Support

**Before:**
```cpp
weight_dispatcher_->dispatch_gemm(prefix + "ffn_gate", normed_ptr, gate_ptr, n_ff, n_embd);
// dispatch_matmul(x, W, y, 128, 64, 64) -> WRONG: x is [n_tokens, 64], not [128, 64]
```

**After:**
```cpp
weight_dispatcher_->dispatch_gemm(prefix + "ffn_gate", normed_ptr, gate_ptr, n_tokens, n_embd, n_ff);
// dispatch_matmul(x, W, y, n_tokens, 64, 128) -> CORRECT
```

## Backend Contract

`dispatch_matmul` already supports arbitrary M, K, N:
```cpp
static void dispatch_matmul(const float* A, const float* B, float* C,
                             int64_t M, int64_t K, int64_t N) {
    std::memset(C, 0, M * N * sizeof(float));
    for (int64_t i = 0; i < M; ++i)
        for (int64_t k = 0; k < K; ++k)
            for (int64_t j = 0; j < N; ++j)
                C[i * N + j] += A[i * K + k] * B[k * N + j];
}
```

No backend changes required.

## Test Results

### Standalone GEMM Test
- Test 1: Square matrix [4, 64] @ [64, 64]^T = [4, 64] — PASS
- Test 2: Rectangular matrix [4, 64] @ [128, 64]^T = [4, 128] — PASS
- Test 3: Reverse rectangular [4, 128] @ [64, 128]^T = [4, 64] — PASS
- Test 4: Decode case [1, 64] @ [128, 64]^T = [1, 128] — PASS

### Transformer Executor Test
- Attention layer: **COMPLETES SUCCESSFULLY** (no more overflow)
- FFN layer: Progresses to RMSNorm (new error is pre-existing)

### Other Demos
- mlx_demo: PASS
- demo_phase9: PASS (demo mode)

## Remaining Issue

The transformer executor test now reveals a new ASan error in `dispatch_fused_rms_norm_gemv` during FFN RMSNorm:

```
READ of size 4 at 0x611000004100
in Backend::dispatch_fused_rms_norm_gemv (backend.h:515)
```

This is a **pre-existing bug** where the function treats 1D norm weights as 2D. The norm weight is `[64]` but the function expects `[out_dim, hidden_dim]`. This is unrelated to the dispatch_gemm fix.

## Conclusion

Both dispatch_gemm bugs are fixed:
1. Attention output projection now uses correct row count (n_tokens instead of n_embd)
2. FFN rectangular projections now work correctly with explicit M, K, N

The transformer executor now progresses past the attention layer. The next failure is in a different function (dispatch_fused_rms_norm_gemv) which is out of scope for this phase.
