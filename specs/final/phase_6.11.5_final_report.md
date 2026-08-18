# Phase 6.11.5 — KV Cache Indexing Fix: Final Report

## Summary

Fixed the KV cache indexing bug that caused a heap-buffer-overflow during attention execution.

## Files Changed

1. `include/mlx_engine/llama/llama_context.h` — Added `kv_elem_per_token()` accessor
2. `src/llama/llama_context.cpp` — Fixed `key_ptr()` and `value_ptr()` (4 functions)

## Root Cause

The KV cache constructor allocates memory with layout:
```
per token: n_layer * n_head_kv * head_dim elements
per block: block_size * per_token elements
```

But `key_ptr()` and `value_ptr()` used the wrong stride:
```cpp
// BEFORE (buggy):
int32_t kv_per_token = kv_elem_per_token_per_layer();  // = n_head_kv * head_dim
int32_t base = (block_idx * block_size_ + offset) * kv_per_token + layer * kv_per_token;
```

This computed incorrect base addresses, causing out-of-bounds writes.

## Fix Applied

Added a new accessor and fixed all four pointer functions:

```cpp
// NEW accessor in header:
int32_t kv_elem_per_token() const;

// Implementation:
int32_t llama_kv_cache_view::kv_elem_per_token() const {
    return n_layer_ * n_head_kv_ * head_dim_;
}

// BEFORE (buggy):
int32_t kv_per_token = kv_elem_per_token_per_layer();
int32_t base = (block_idx * block_size_ + offset) * kv_per_token + layer * kv_per_token;

// AFTER (fixed):
int32_t kv_per_token = kv_elem_per_token();
int32_t kv_per_layer = kv_elem_per_token_per_layer();
int32_t base = offset * kv_per_token + layer * kv_per_layer;
```

## Verification Results

### Standalone ASan Test
```
=== KV Cache Final Test ===
Token 0 -> block 31, offset 0: base=0, buf_size=1024 OK
Token 1 -> block 30, offset 1: base=128, buf_size=1024 OK
Token 2 -> block 29, offset 2: base=256, buf_size=1024 OK
Token 3 -> block 28, offset 3: base=384, buf_size=1024 OK

=== Deterministic KV Read/Write Test ===
Token 0, Layer 0: K=OK, V=OK
Token 0, Layer 1: K=OK, V=OK
Token 1, Layer 0: K=OK, V=OK
Token 1, Layer 1: K=OK, V=OK
Token 2, Layer 0: K=OK, V=OK
Token 2, Layer 1: K=OK, V=OK
Token 3, Layer 0: K=OK, V=OK
Token 3, Layer 1: K=OK, V=OK

Isolation: PASS
```

### Transformer Executor Test
The test now progresses past the KV cache write phase. A **different** ASan error is revealed:
```
ERROR: AddressSanitizer: heap-buffer-overflow
WRITE of size 16384 at 0x619000005980
in Backend::dispatch_matmul (backend.h:456)
```

This is a matmul dimension mismatch in `WeightDispatcher::dispatch_gemm`, previously hidden by the KV cache crash.

### Other Demos
- `mlx_demo` — passes
- `demo_phase9` — passes (KV cache demo)

## Remaining Issue

The transformer executor test now reveals a separate ASan error in `dispatch_matmul` during the output projection step (Step 7 of `execute_attention`). This is a matmul dimension mismatch, not related to the KV cache fix.

## Conclusion

The KV cache indexing bug is fixed. The fix:
- Uses correct per-token stride (`n_layer * n_head_kv * head_dim`)
- Preserves existing memory layout
- Passes all KV cache verification tests
- Allows the transformer executor to progress to the next phase

The matmul dimension error is a separate issue that should be addressed in a subsequent phase.
