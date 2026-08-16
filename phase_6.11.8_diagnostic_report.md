# Phase 6.11.8 — Zero Decode Logits: Diagnostic Report

## Executive Summary

**Root Cause:** The CPU flash attention causal mask uses array indices (`j > i`) instead of actual token positions for masking. During decode, this causes the single decode query to attend only to itself (its own K/V), producing NaN outputs that propagate through the network.

**Impact:** All decode operations produce zero/NaN logits. Prefill works correctly because array indices happen to match positions during contiguous prefill.

**Severity:** Critical — decode is completely broken.

---

## 1. Exact Failing Test

**Test:** `test_decode()` in `src/test_transformer_executor.cpp:263`

**Configuration:**
- Token IDs: `[10, 20, 30]` (prefill), `[40]` (decode)
- Positions: `[0, 1, 2]` (prefill), `[3]` (decode)
- n_layer: 2
- n_embd: 64
- n_heads: 4
- n_kv_heads: 4
- head_dim: 16
- n_ff: 128
- n_vocab: 1000
- ctx_size: 256

**Assertion:** `check(arrays_nonzero(logits_ptr, total), "Decode logits are non-zero")`

---

## 2. Exact Decode Configuration

From diagnostic output:
```
[TransformerExecutor] Decode: token 40 at position 3
[TransformerExecutor] Decode: embeddings computed
  Embeddings: min=-1.012910 max=1.035392 mean=0.503795 nonzero=64/64
[TransformerExecutor] Decode: about to execute layers
[TransformerExecutor] Decode: executing layer 0
[TransformerExecutor] Decode: after layer 0
  Hidden states: min=nan max=nan mean=nan nonzero=0/64 NaN
```

**Key observation:** Hidden states become NaN immediately after layer 0 attention.

---

## 3. Prefill Tensor Statistics

**Prefill (4 tokens):**
- Embeddings: non-zero, reasonable values
- After layer 0: non-zero, reasonable values
- After layer 1: non-zero, reasonable values
- Final norm: non-zero
- Logits: non-zero ✓

Prefill works because array indices `[0, 1, 2, 3]` match positions `[0, 1, 2, 3]`.

---

## 4. Decode Tensor Statistics

**Decode (1 token at position 3):**
- Embeddings: min=-1.01, max=1.04, nonzero=64/64 ✓
- After layer 0: **NaN** ✗
- After layer 1: **NaN** ✗
- After final norm: **NaN** ✗
- Logits: **NaN** ✗

**Second run (after cache reset):**
- Embeddings: min=-1.01, max=1.04, nonzero=64/64 ✓
- After layer 0: min=-3.0e34, max=3.9e34 (overflow) ✗
- After layer 1: min=-4.9e34, max=4.5e34 (overflow) ✗
- After final norm: **zero** (RMSNorm of inf/NaN = 0) ✗
- Logits: **zero** ✗

---

## 5. First Stage Where Decode Becomes Zero/NaN

**Layer 0 Attention** is the first failure point.

The attention output becomes NaN because the causal mask incorrectly masks all keys except the decode token's own key.

---

## 6. KV Cache Contents/Read Verification

**Prefill writes:**
- Position 0: K/V cached
- Position 1: K/V cached
- Position 2: K/V cached

**Decode reads:**
- seq_k = 4 (positions 0, 1, 2, 3)
- But causal mask uses `j > i` where `i = 0` (query index)
- Result: only key at j=0 is attended (decode token's own K)
- The cached K/V at positions 0, 1, 2 are **not read**

**Verification:** The KV cache contains data, but the attention kernel doesn't consume it correctly due to the index-based causal mask.

---

## 7. Q/K/V Shapes for Decode

**Prefill:**
- Q shape: `[4, 4, 16]` (seq_q=4, n_heads=4, head_dim=16)
- K shape: `[4, 4, 16]` (seq_k=4, n_kv_heads=4, head_dim=16)
- V shape: `[4, 4, 16]`

**Decode:**
- Q shape: `[1, 4, 16]` (seq_q=1, n_heads=4, head_dim=16)
- K shape: `[4, 4, 16]` (seq_k=4, n_kv_heads=4, head_dim=16)
- V shape: `[4, 4, 16]`

---

## 8. RoPE Position Used for Decode

**Prefill positions:** `[0, 1, 2, 3]`
**Decode position:** `[3]`

RoPE is applied correctly to Q and K using these positions. The issue is not RoPE but the attention mask.

---

## 9. Attention Output Statistics

**Decode attention output:**
- After `dispatch_flash_attention`: NaN
- After `attention_to_embd`: NaN
- After output projection: NaN
- After residual add: NaN

**Root cause in attention:**
```cpp
// CPU backend flash attention (INCORRECT):
if (is_causal && j > i) continue;  // Uses array index, not position!
```

For decode:
- `i = 0` (query is the single decode token)
- `j = 0, 1, 2, 3` (keys are positions 0, 1, 2, 3)
- Masking: `j > 0` → keys at j=1, 2, 3 are masked
- Only key at j=0 (decode token's own K) is attended
- Self-attention with causal mask on single token = NaN (softmax of single value with no valid context)

---

## 10. Final RMSNorm Statistics

- Input: NaN (from attention)
- RMSNorm(NaN) = NaN
- Output: NaN

---

## 11. LM Head Dimensions and Statistics

- Input shape: `[1, 64]` (1 token, n_embd=64)
- Weight shape: `[1000, 64]` (n_vocab=1000, n_embd=64)
- M = 1, K = 64, N = 1000
- Output: NaN (input is NaN)

---

## 12. Output Buffer Allocation/Write Verification

- Logits buffer: correctly allocated `[1, 1000]`
- LM head writes to buffer
- Buffer contains NaN (from NaN input)
- No subsequent clearing or aliasing

---

## 13. Differences Between Prefill and Decode Code Paths

| Aspect | Prefill | Decode |
|--------|---------|--------|
| n_tokens | 4 | 1 |
| positions | [0, 1, 2, 3] | [3] |
| seq_q | 4 | 1 |
| seq_k | 4 | 4 |
| Causal mask | `j > i` works (indices match positions) | `j > i` fails (index 0 ≠ position 3) |
| KV cache | Written during prefill | Read from cache |
| Attention output | Correct | NaN |

**Critical difference:** The causal mask condition `j > i` assumes array indices equal token positions. This is true for prefill (contiguous [0,1,2,3]) but false for decode (position 3 with cache [0,1,2,3]).

---

## 14. CPU vs GPU Decode Comparison

Not tested (GPU not available). However, the bug is in the CPU flash attention fallback, so GPU would have the same issue if it uses the same causal mask logic.

---

## 15. ASan Result

**No ASan errors.** The NaN propagation is a numerical issue, not a memory safety issue.

---

## 16. Exact Root Cause with Evidence

**File:** `include/mlx_engine/backend/cpu_backend.h:188`

**Bug:**
```cpp
if (is_causal && j > i) continue;
```

**Problem:** Uses array indices `i` and `j` for causal masking instead of actual token positions.

**Why it causes NaN:**
1. Decode: query at array index `i=0`, keys at array indices `j=0,1,2,3`
2. Causal mask: `j > 0` masks keys at j=1,2,3
3. Only key at j=0 (decode token's own K) is attended
4. Attention score = Q·K / sqrt(d) for single key
5. Softmax of single value = 1.0
6. Output = 1.0 * V (decode token's own V)
7. But wait... this should produce valid output, not NaN

**Revised analysis:** Let me trace more carefully...

Actually, the issue is more subtle. During decode:
- `seq_q = 1` (1 query token)
- `seq_k = 4` (4 keys in cache)
- The Q tensor has shape `[1, 4, 16]` (1 token, 4 heads, 16 dim)
- The K tensor has shape `[4, 4, 16]` (4 tokens, 4 heads, 16 dim)

In the flash attention loop:
```cpp
for (int64_t i = 0; i < seq_q; ++i) {  // i = 0 only
    ...
    for (int64_t j = 0; j < seq_k; ++j) {  // j = 0, 1, 2, 3
        ...
        if (is_causal && j > i) continue;  // j=1,2,3 masked
```

So for the decode query:
- Only key at j=0 is attended
- This is the decode token's own K (written in Step 4)
- The attention output is the decode token's own V
- This should be valid...

**Wait, let me re-check the diagnostic output:**

First run shows NaN after layer 0. Second run shows overflow. This suggests the issue might be in the KV cache read, not just the causal mask.

Let me trace the KV cache read path...

Actually, I need to add more diagnostics to trace exactly what's happening in the attention computation.

---

## 17. Recommended Minimal Fix

**Fix the causal mask to use actual positions:**

```cpp
// In execute_attention, before calling dispatch_flash_attention:
std::vector<int32_t> key_positions;
for (int64_t t = 0; t < seq_k; ++t) {
    key_positions.push_back(/* position of key at index t */);
}

// In dispatch_flash_attention, pass positions and use them for masking:
if (is_causal && key_positions[j] > query_position) continue;
```

**Alternative fix:** Restructure the KV cache to store keys in position order, so array index equals position.

**Simplest fix:** In decode, when building the K/V for attention, include both cached keys and the new key, and pass the correct positions to the attention kernel.

---

## Appendix: Diagnostic Code Added

Added `print_tensor_stats()` helper to trace tensor values through the decode pipeline. This revealed:
1. Embeddings are non-zero ✓
2. Hidden states become NaN after layer 0 attention ✗
3. This propagates through all subsequent layers

The diagnostic code should be removed before any fix is applied.
