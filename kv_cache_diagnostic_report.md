# Diagnostic Report: KV Cache Indexing Bug (Phase 6.11.4)

## Summary

The ASan heap-buffer-overflow in `TransformerExecutor::execute_attention` is caused by a **KV cache indexing bug** in `llama_kv_cache_view::key_ptr()` and `llama_kv_cache_view::value_ptr()`.

The bug uses `kv_elem_per_token_per_layer()` (which returns `n_head_kv * head_dim`) instead of the full per-token size (`n_layer * n_head_kv * head_dim`) when computing the base address for KV cache writes.

## Root Cause

### Location
- **File:** `src/llama/llama_context.cpp`
- **Functions:** `llama_kv_cache_view::key_ptr()` (lines 94-102, 104-112), `llama_kv_cache_view::value_ptr()` (lines 114-122, 124-132)

### The Bug

The constructor correctly allocates KV cache memory:
```cpp
// Line 29-30
int32_t kv_per_token = n_layer_ * n_head_kv_ * head_dim_;  // CORRECT: 2 * 4 * 16 = 128
int32_t kv_per_block = kv_per_token * block_size;          // CORRECT: 128 * 8 = 1024
```

But `key_ptr()` and `value_ptr()` use the wrong stride:
```cpp
// Line 99 (BUG):
int32_t kv_per_token = kv_elem_per_token_per_layer();  // WRONG: returns n_head_kv * head_dim = 64
int32_t base = (block_idx * block_size_ + offset) * kv_per_token + layer * kv_per_token;
```

### Why It Fails

For a model with `n_layer=2, n_head_kv=4, head_dim=16, block_size=8`:

| Token | Block | Offset | Formula Result | Expected | Buffer Size | Status |
|-------|-------|--------|----------------|----------|-------------|--------|
| 0 | 0 | 0 | `(0*8+0)*64 + 0*64 = 0` | 0 | 1024 | OK |
| 0 | 0 | 0 | `(0*8+0)*64 + 1*64 = 64` | 64 | 1024 | OK |
| 1 | 1 | 1 | `(1*8+1)*64 + 0*64 = 576` | 128 | 1024 | **WRONG** |
| 1 | 1 | 1 | `(1*8+1)*64 + 1*64 = 640` | 192 | 1024 | **WRONG** |
| 2 | 2 | 2 | `(2*8+2)*64 + 0*64 = 1152` | 256 | 1024 | **OOB!** |

At token 2, layer 0, the formula computes base=1152, but the buffer is only 1024 elements. This causes a heap-buffer-overflow of 64 bytes (4 heads × 16 dim × 4 bytes).

### Memory Layout Mismatch

The constructor stores KV data with **all layers contiguously per token**:
```
Token 0: [K_layer0, K_layer1, V_layer0, V_layer1]  (128 elements)
Token 1: [K_layer0, K_layer1, V_layer0, V_layer1]  (128 elements)
...
```

But `key_ptr()` computes addresses as if **all tokens for a layer are grouped**:
```
Block 0: [Token0_K_layer0, Token1_K_layer0, Token2_K_layer0, ...]  (interleaved incorrectly)
```

## Reproduction

A standalone reproducer was written and run with ASan:

```bash
g++ -fsanitize=address -fno-omit-frame-pointer -o /tmp/test_kv_bug /tmp/test_kv_bug.cpp
/tmp/test_kv_bug
```

ASan output:
```
==ERROR: AddressSanitizer: heap-buffer-overflow on address 0x621000006300
WRITE of size 64 at 0x621000006300
```

The crash occurs at token 2, layer 0, exactly as predicted by the formula analysis.

## Affected Code Paths

### Write Path (Primary)
- `src/llm/transformer_executor.cpp:454-455` — `execute_attention()` writes K/V to cache
  ```cpp
  float* k_cache = kv_cache_->key_ptr(pos, layer);
  float* v_cache = kv_cache_->value_ptr(pos, layer);
  ```

### Read Path (Potential)
- `src/llama/llama_context.cpp:847` — `apply_rope_to_cached_keys()` reads cached keys
  ```cpp
  float* key = kv_cache_.key_ptr(position, layer);
  ```

### Demo Path (Unlikely to Crash)
- `src/demo_phase9.cpp:79-84` — Demo writes to token 0, layer 0 (base=0, within bounds)

## Fix

The fix is a one-line change in four places (lines 99, 109, 119, 129):

```cpp
// Change:
int32_t kv_per_token = kv_elem_per_token_per_layer();

// To:
int32_t kv_per_token = n_layer_ * kv_elem_per_token_per_layer();
```

Or equivalently, add a new accessor method and use it:
```cpp
int32_t kv_elem_per_token() const {
    return n_layer_ * n_head_kv_ * head_dim_;
}
```

## Why This Is Not the FFN Bug

The task description mentioned "FFN / dispatch_matmul", but the actual crash is in the attention/KV cache path. The FFN path was not exercised in the failing test case. The KV cache bug is the root cause of the ASan failure.

## Verification

After the fix:
1. The standalone reproducer should not crash
2. `test_transformer_executor` should pass with ASan enabled
3. KV cache reads and writes should produce correct values

---

**Diagnostic Complete.** No code changes were made.
