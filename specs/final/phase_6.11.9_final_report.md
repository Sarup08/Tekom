# Phase 6.11.9 Final Report: FFN RMSNorm Fix

## Summary

Fixed a critical bug in the FFN layer's RMSNorm implementation that caused NaN values during multi-token prefill and decode operations.

## Root Cause

The FFN layer was incorrectly using `dispatch_fused_rms_norm_gemv` for RMSNorm normalization. This function performs a GEMV (matrix-vector multiplication) operation, which is designed for applying linear transformations with weight matrices, not for element-wise normalization.

**The bug:**
```cpp
// INCORRECT: Uses GEMV for norm weights (1D tensor)
backend_->dispatch_fused_rms_norm_gemv(input_ptr, norm_w, normed_ptr, n_embd, n_embd);
```

This caused:
1. Incorrect normalization computation (GEMV instead of element-wise)
2. NaN values in the RMSNorm output for token[0]
3. NaN propagation through SwiGLU, down_proj, and residual add
4. NaN attention outputs in layer 1
5. Zero/NaN logits in decode tests

## Fix

Implemented proper RMSNorm with learned weights in `execute_ffn`:

```cpp
// Apply RMSNorm with learned weights: y = x * (rms_norm_weight / sqrt(mean(x^2) + eps))
for (int64_t t = 0; t < n_tokens; ++t) {
    float sum_sq = 0.0f;
    for (int64_t i = 0; i < n_embd; ++i) {
        sum_sq += input_ptr[t * n_embd + i] * input_ptr[t * n_embd + i];
    }
    float rms = 1.0f / std::sqrt(sum_sq / n_embd + 1e-6f);
    for (int64_t i = 0; i < n_embd; ++i) {
        normed_ptr[t * n_embd + i] = input_ptr[t * n_embd + i] * rms * norm_w[i];
    }
}
```

## Test Results

**Before fix:** 66 passed, 4 failed
- FAIL: Decode logits are non-zero
- FAIL: CPU logits are non-zero
- FAIL: CPU decode logits are non-zero
- FAIL: RoPE decode: logits are non-zero

**After fix:** 70 passed, 0 failed

## Files Modified

- `src/llm/transformer_executor.cpp`
  - Fixed FFN RMSNorm implementation in `execute_ffn` method
  - Removed debug tracing output

## Verification

```bash
./build/test_transformer_executor
# Results: 70 passed, 0 failed
```

## Notes

- The attention RMSNorm (`attn_norm`) was already using the correct fused GEMV pattern (RMSNorm + QKV projection), which is why attention layers worked correctly
- The FFN RMSNorm (`ffn_norm`) is a separate normalization step that should use element-wise normalization with learned weights, not GEMV
- This fix aligns with the standard LLaMA architecture where FFN RMSNorm is applied element-wise before the gate/up projections
