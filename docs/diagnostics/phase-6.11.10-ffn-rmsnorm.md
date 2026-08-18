# Phase 6.11.10 Diagnostic Report: FFN RMSNorm Execution Path

**Date:** 2026-08-18  
**Scope:** FFN RMSNorm execution path (CPU vs GPU)  
**Constraint:** Diagnostic only — no implementation changes

---

## Executive Summary

The FFN RMSNorm execution path has a **critical inconsistency**: it bypasses the backend dispatch system entirely, using a hand-written CPU loop instead of `backend_->dispatch_rms_norm()`. This works for CPU backends but is **undefined behavior for GPU backends** (reads GPU memory via CPU pointers).

**Severity:** High  
**Impact:** CPU correctness (inefficient), GPU correctness (broken)  
**Fix complexity:** Low (refactor to use backend dispatch)

---

## Execution Path Trace

### Entry Point: `TransformerExecutor::execute_ffn()`
**File:** `src/runtime/transformer_executor.cpp:653-738`

```
execute_ffn(layer_idx, input, output)
├── Get weights: ffn_norm, gate_proj, up_proj, down_proj
├── Step 1: RMSNorm (MANUAL CPU LOOP) ⚠️
├── Step 2-3: gate/up GEMM via weight_dispatcher_->dispatch_gemm()
├── Step 4: SwiGLU via backend_->dispatch_swiglu()
├── Step 5: down_proj GEMM via weight_dispatcher_->dispatch_gemm()
└── Step 6: Residual add via backend_->dispatch_add()
```

---

## Critical Finding #1: CPU-Side RMSNorm Loop

**Location:** `src/runtime/transformer_executor.cpp:687-703`

```cpp
// Step 1: RMSNorm of input (use proper RMSNorm, not fused GEMV)
Tensor normed = allocate_scratch(input.shape());
const float* input_ptr = static_cast<const float*>(input.data_ptr());
float* normed_ptr = static_cast<float*>(normed.data_ptr());
const float* norm_w = static_cast<const float*>(ffn_norm->gpu_tensor.data_ptr());

// Apply RMSNorm with learned weights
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

### Problems:

1. **Bypasses backend dispatch:** Uses manual CPU loops instead of `backend_->dispatch_rms_norm()`
2. **GPU memory safety:** Reads from `ffn_norm->gpu_tensor.data_ptr()` which may be GPU memory
3. **Inconsistent with attention path:** Attention uses `dispatch_fused_rms_norm_gemv()` (backend-aware)
4. **Inconsistent with final RMSNorm:** Final norm uses `dispatch_rms_norm()` then applies weights separately
5. **Performance:** No SIMD/vectorization on CPU backend

### Comparison with Attention Path:

**Attention (correct):**
```cpp
backend_->dispatch_fused_rms_norm_gemv(token_ptr, q_w, q_token_ptr, n_embd, n_embd);
backend_->dispatch_fused_rms_norm_gemv(token_ptr, k_w, k_token_ptr, n_embd, n_embd);
backend_->dispatch_fused_rms_norm_gemv(token_ptr, v_w, v_token_ptr, n_embd, n_embd);
```

**FFN (incorrect):**
```cpp
// Manual CPU loop — bypasses backend entirely
for (int64_t t = 0; t < n_tokens; ++t) {
    // ... manual RMSNorm computation
}
```

**Final RMSNorm (correct pattern):**
```cpp
// Use backend dispatch
backend_->dispatch_rms_norm(row, out_row, n_embd);
// Apply learned weights separately
for (int64_t d = 0; d < n_embd; ++d) {
    row[d] *= w[d];
}
```

---

## Critical Finding #2: Learned Weights Multiplication

**Location:** `src/runtime/transformer_executor.cpp:693-703`

The FFN RMSNorm loop multiplies by learned weights inline:
```cpp
normed_ptr[t * n_embd + i] = input_ptr[t * n_embd + i] * rms * norm_w[i];
```

This is correct for models with learned RMSNorm weights (e.g., LLaMA), but:
- Backend's `dispatch_rms_norm()` does NOT include learned weights
- Final RMSNorm applies learned weights separately (correct pattern)
- No backend dispatch supports learned weights in RMSNorm

### Backend Implementations:

| Backend | `dispatch_rms_norm()` | Includes Weights? |
|---------|----------------------|-------------------|
| CPU | `backend.h:485-494` | ❌ No |
| CUDA | `cuda_kernels.cu:31-59` | ❌ No |
| Metal | `metal_kernels.metal:11-23` | ❌ No |

All backends implement standard RMSNorm: `y = x * rms`

---

## Backend Dispatch Analysis

### CPU Backend (`include/tekom/backend/backend.h:485-521`)

```cpp
static void dispatch_rms_norm(const float* x, float* y, int64_t hidden_dim, float eps = 1e-6f) {
    float sum_sq = 0.0f;
    for (int64_t i = 0; i < hidden_dim; ++i) {
        sum_sq += x[i] * x[i];
    }
    float rms = 1.0f / std::sqrt(sum_sq / hidden_dim + eps);
    for (int64_t i = 0; i < hidden_dim; ++i) {
        y[i] = x[i] * rms;
    }
}

static void dispatch_fused_rms_norm_gemv(const float* x, const float* W, float* out,
                                          int64_t hidden_dim, int64_t out_dim,
                                          float eps = 1e-6f) {
    float sum_sq = 0.0f;
    for (int64_t i = 0; i < hidden_dim; ++i) {
        sum_sq += x[i] * x[i];
    }
    float rms = 1.0f / std::sqrt(sum_sq / hidden_dim + eps);
    for (int64_t j = 0; j < out_dim; ++j) {
        const float* w_row = W + j * hidden_dim;
        float dot = 0.0f;
        for (int64_t i = 0; i < hidden_dim; ++i) {
            dot += (x[i] * rms) * w_row[i];
        }
        out[j] = dot;
    }
}
```

**Issues:**
- Naive implementation (no SIMD)
- Neither includes learned weights
- `dispatch_fused_rms_norm_gemv()` is correct for attention (no learned weights)

### CUDA Backend (`src/backend/cuda/cuda_kernels.cu`)

- `rms_norm_cuda()` (line 61): Warp shuffle reduction, correct
- `fused_rms_norm_gemv_cuda()` (line 1124): Warp shuffle reduction, correct
- Neither includes learned weights

### Metal Backend (`src/backend/metal/metal_kernels.metal`)

- `rms_norm_kernel()` (line 11): SIMD sum reduction, correct
- `fused_rms_norm_gemv()` (line 737): SIMD sum reduction, correct
- Neither includes learned weights

---

## Layer Scheduler FFN Path (CPU Fallback)

**Location:** `src/runtime/layer_scheduler.cpp:139-178`

```cpp
// Step 4: RMSNorm (uses backend dispatch — correct)
rms2_op.launch = [this, output, normed_output, hidden_dim]() {
    auto* x = static_cast<const float*>(const_cast<void*>(output.data_ptr()));
    auto* y = static_cast<float*>(const_cast<void*>(normed_output.data_ptr()));
    backend_->dispatch_rms_norm(x, y, hidden_dim);
};

// Step 5: FFN (placeholder — memcpy only)
ffn_op.launch = [normed_output, ffn_output]() {
    auto* x = static_cast<const float*>(const_cast<void*>(normed_output.data_ptr()));
    auto* y = static_cast<float*>(const_cast<void*>(ffn_output.data_ptr()));
    std::memcpy(y, x, ffn_output.nbytes());
};
```

**Issues:**
- RMSNorm uses backend dispatch (correct)
- FFN is a placeholder (memcpy) — not real FFN execution
- This path is only used when `scheduler_` is non-null (GPU backends)

---

## Consistency Analysis

| Component | RMSNorm Method | Learned Weights | Backend-Aware? |
|-----------|---------------|-----------------|----------------|
| Attention QKV | `dispatch_fused_rms_norm_gemv()` | ❌ Not needed | ✅ Yes |
| FFN (current) | Manual CPU loop | ✅ Inline | ❌ No |
| Final norm | `dispatch_rms_norm()` + separate mul | ✅ Separate | ✅ Yes |
| Layer scheduler RMSNorm | `dispatch_rms_norm()` | ❌ Not applied | ✅ Yes |

**Inconsistency:** FFN RMSNorm is the only path that:
1. Bypasses backend dispatch
2. Includes learned weights inline
3. Uses CPU loops on potentially GPU memory

---

## Root Cause Analysis

### Why This Happened:

1. **Historical accident:** FFN RMSNorm was implemented before backend dispatch was standardized
2. **Learned weights complexity:** No backend method supports learned weights in RMSNorm
3. **Quick fix mentality:** Inline multiplication seemed simpler than extending backend interface
4. **Lack of GPU testing:** No GPU backend tests to catch the memory safety issue

### Why It's Dangerous:

1. **GPU backends:** `ffn_norm->gpu_tensor.data_ptr()` returns GPU memory pointer
   - CPU loop reading GPU memory = undefined behavior
   - May crash, corrupt data, or appear to work (race conditions)

2. **CPU backends:** Works but inefficient
   - No SIMD/vectorization
   - Unnecessary overhead vs. backend dispatch

---

## Fix Recommendations (Phase 6.11.11+)

### Option A: Extend Backend Interface (Recommended)

Add `dispatch_rms_norm_with_weights()` to `IBackend`:

```cpp
virtual void dispatch_rms_norm_with_weights(
    const float* x, float* y, const float* weights,
    int64_t hidden_dim, float eps = 1e-6f) = 0;
```

Implementations:
- **CPU:** Compute RMSNorm, then element-wise multiply by weights
- **CUDA:** Fuse into kernel (warp shuffle + multiply)
- **Metal:** Fuse into kernel (SIMD sum + multiply)

Then refactor FFN RMSNorm:
```cpp
backend_->dispatch_rms_norm_with_weights(
    input_ptr, normed_ptr, norm_w, n_tokens * n_embd);
```

### Option B: Two-Step Dispatch

Use existing `dispatch_rms_norm()` then apply weights:

```cpp
// Step 1: RMSNorm via backend
backend_->dispatch_rms_norm(input_ptr, normed_ptr, n_tokens * n_embd);

// Step 2: Apply learned weights (still CPU loop for now)
backend_->dispatch_mul(normed_ptr, norm_w, normed_ptr, n_tokens * n_embd);
```

**Pros:** Uses existing backend methods  
**Cons:** Still has CPU loop for weights multiplication

### Option C: Fused RMSNorm+GEMV Extension

Extend `dispatch_fused_rms_norm_gemv()` to accept optional weights:

```cpp
virtual void dispatch_fused_rms_norm_gemv(
    const float* x, const float* W, float* out,
    int64_t hidden_dim, int64_t out_dim,
    float eps = 1e-6f,
    const float* weights = nullptr) = 0;
```

**Pros:** Single dispatch, fused operation  
**Cons:** Changes existing interface, may break callers

---

## Performance Analysis

### Current FFN RMSNorm (CPU loop):
- **Operations:** 2 passes over data (sum_sq + multiply)
- **Memory bandwidth:** 3x hidden_dim floats read, 1x written
- **SIMD:** None
- **GPU safety:** ❌ Broken

### Backend dispatch (proposed):
- **Operations:** Same, but fused in kernel
- **Memory bandwidth:** Optimized by backend
- **SIMD:** Yes (CPU backend could use AVX/NEON)
- **GPU safety:** ✅ Correct

### Expected speedup:
- **CPU:** 2-4x with SIMD vectorization
- **GPU:** Required for correctness (not just speedup)

---

## Test Coverage Analysis

### Existing Tests:
- `test_transformer_executor`: Tests CPU backend only
- `test_rope_asan`: Tests RoPE, not FFN RMSNorm
- No GPU backend tests exist

### Missing Tests:
1. FFN RMSNorm correctness (CPU)
2. FFN RMSNorm with learned weights (CPU)
3. FFN RMSNorm GPU path (CUDA/Metal)
4. FFN end-to-end with real weights

### Recommended Tests:
```cpp
TEST(TransformerExecutorFFN) {
    // Test FFN RMSNorm with known weights
    // Compare manual computation vs backend dispatch
}
```

---

## Conclusion

The FFN RMSNorm execution path has a **critical inconsistency** that:

1. **Bypasses the backend dispatch system** — uses manual CPU loops instead of `backend_->dispatch_rms_norm()`
2. **Is unsafe for GPU backends** — reads GPU memory via CPU pointers (undefined behavior)
3. **Is inconsistent with other paths** — attention and final norm use backend dispatch correctly
4. **Has no test coverage** — no tests verify FFN RMSNorm correctness

### Immediate Actions (Phase 6.11.11):

1. **Refactor FFN RMSNorm** to use backend dispatch (Option A or B from recommendations)
2. **Add unit tests** for FFN RMSNorm with learned weights
3. **Add GPU backend tests** to catch memory safety issues
4. **Document the pattern** for learned weights in RMSNorm

### Priority: High

This is a correctness issue that will cause failures on GPU backends. While CPU backends work (by accident), the code is fragile and inefficient.

---

## References

- **FFN RMSNorm code:** `src/runtime/transformer_executor.cpp:687-703`
- **Attention RMSNorm:** `src/runtime/transformer_executor.cpp:431-433`
- **Final RMSNorm:** `src/runtime/transformer_executor.cpp:944-971`
- **Backend interface:** `include/tekom/backend/backend.h:282,417`
- **CPU dispatch:** `include/tekom/backend/backend.h:485-521`
- **CUDA kernels:** `src/backend/cuda/cuda_kernels.cu:29-1140`
- **Metal kernels:** `src/backend/metal/metal_kernels.metal:9-784`
