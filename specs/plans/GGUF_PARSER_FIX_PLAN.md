# GGUF Parser Fix Plan

**Status:** Pending Implementation  
**Priority:** High  
**Created:** 2026-07-30  
**Target:** Fix GGUF parser to handle all metadata array types

---

## Problem Statement

The current GGUF parser fails when loading models with certain metadata array types:

- **BOOL arrays (type 7)**: Parser incorrectly skips `array_len * 4` bytes, but BOOL elements are 1 byte each
- **STRING arrays (type 8)**: Each element is `u64 length + string_data`, not fixed-size
- **Missing bounds checks**: Some skip operations don't validate remaining data before advancing pointer

**Affected Model:** `unsloth/gemma-4-E4B-it-qat-GGUF` (and potentially others)

**Error Message:**
```
GGUF parser buffer overrun: unexpected end of data
```

---

## Root Cause Analysis

### Issue 1: Incorrect Array Element Size Calculation

**Location:** `src/ir/gguf_parser.cpp`, `parse_header()` function

**Current buggy code:**
```cpp
case gguf_internal::ARRAY: {
    uint32_t array_type = state.read_u32();
    uint64_t array_len = state.read_u64();
    size_t elem_size = 4; // WRONG: assumes all arrays are 4-byte elements
    // ... switch statement with incomplete type mapping ...
    state.pos += array_len * elem_size;
    break;
}
```

**Problem:** The switch statement doesn't map all array types to their correct element sizes:
- BOOL (7) should be 1 byte, not 4
- STRING (8) has variable-length elements, not fixed size

### Issue 2: Missing Bounds Checks

**Location:** `src/ir/gguf_parser.cpp`, metadata skip cases

**Current code:**
```cpp
case gguf_internal::UINT32:
case gguf_internal::INT32:
case gguf_internal::BOOL:
    state.pos += 4; // NO bounds check before skip!
    break;
```

**Problem:** If the file is truncated or corrupted, the parser advances past the end without detecting it.

### Issue 3: No Validation of Tensor Offsets

**Location:** `src/ir/gguf_parser.cpp`, tensor info reading

**Current code:**
```cpp
info.offset = state.read_u64();
info.size = state.read_u64();
// No validation that offset + size <= file_size
```

**Problem:** Malicious or corrupted files could specify offsets/sizes that exceed file boundaries.

---

## Implementation Plan

### Step 1: Fix Array Element Size Calculation

**File:** `src/ir/gguf_parser.cpp`

**Change:** Update the ARRAY case in the metadata switch statement to correctly map all element types:

```cpp
case gguf_internal::ARRAY: {
    uint32_t array_type = state.read_u32();
    uint64_t array_len = state.read_u64();
    
    size_t elem_size = 0;
    switch (array_type) {
        case gguf_internal::UINT8:
        case gguf_internal::INT8:
        case gguf_internal::BOOL:
            elem_size = 1; break;
        case gguf_internal::UINT16:
        case gguf_internal::INT16:
            elem_size = 2; break;
        case gguf_internal::UINT32:
        case gguf_internal::INT32:
        case gguf_internal::FLOAT32:
            elem_size = 4; break;
        case gguf_internal::UINT64:
        case gguf_internal::INT64:
        case gguf_internal::FLOAT64:
            elem_size = 8; break;
        case gguf_internal::STRING:
            // STRING arrays: each element is u64 length + string data
            // For metadata parsing, skip just the length prefixes
            state.ensure_available(array_len * 8);
            state.pos += array_len * 8;
            goto next_metadata;
        default:
            throw std::runtime_error("Unknown array element type: " + std::to_string(array_type));
    }
    
    state.ensure_available(array_len * elem_size);
    state.pos += array_len * elem_size;
    break;
}
next_metadata:;
```

**Verification:** Test with Gemma 4 E4B model metadata containing BOOL arrays.

---

### Step 2: Add Bounds Checks to All Skip Operations

**File:** `src/ir/gguf_parser.cpp`

**Change:** Add `ensure_available()` before every pointer advancement in metadata parsing:

```cpp
case gguf_internal::UINT8:
case gguf_internal::INT8:
case gguf_internal::UINT16:
case gguf_internal::INT16:
case gguf_internal::UINT32:
case gguf_internal::INT32:
case gguf_internal::BOOL:
    state.ensure_available(4);
    state.pos += 4;
    break;
case gguf_internal::FLOAT32:
    state.ensure_available(4);
    state.pos += 4;
    break;
case gguf_internal::STRING:
    value = state.read_string();
    break;
case gguf_internal::ARRAY: {
    // ... (Step 1 code) ...
}
case gguf_internal::UINT64:
case gguf_internal::INT64:
    state.ensure_available(8);
    state.pos += 8;
    break;
case gguf_internal::FLOAT64:
    state.ensure_available(8);
    state.pos += 8;
    break;
```

**Verification:** Test with truncated GGUF files (should throw clear error).

---

### Step 3: Validate Tensor Offset/Size Before Reading Data

**File:** `src/ir/gguf_parser.cpp`

**Change:** Add validation after reading tensor offset and size:

```cpp
// Read offset and size
info.offset = state.read_u64();
info.size = state.read_u64();

// Validate tensor data doesn't exceed file
if (info.offset > size) {
    throw std::runtime_error("Tensor " + info.name + 
        " has invalid offset: " + std::to_string(info.offset) + 
        " exceeds file size: " + std::to_string(size));
}
if (info.size > size - info.offset) {
    throw std::runtime_error("Tensor " + info.name + 
        " has invalid size: " + std::to_string(info.size) + 
        " exceeds remaining file: " + std::to_string(size - info.offset));
}
```

**Verification:** Test with corrupted GGUF files containing invalid offsets.

---

### Step 4: Add Bounds Check to read_string()

**File:** `src/ir/gguf_parser.cpp`

**Change:** Add bounds check before reading string data:

```cpp
std::string read_string() {
    uint64_t len = read_u64();
    ensure_available(len);  // ADD THIS LINE
    std::string s(reinterpret_cast<const char*>(pos), len);
    pos += len;
    return s;
}
```

**Verification:** Test with truncated string values.

---

### Step 5: Create Comprehensive Test Suite

**File:** `tests/test_gguf_parser.cpp` (new file)

**Test cases to implement:**

1. **TestValidGgufWithAllArrayTypes**
   - Create a minimal GGUF file with metadata containing:
     - BOOL arrays
     - STRING arrays
     - INT32 arrays
     - FLOAT64 arrays
   - Verify parser loads successfully

2. **TestBoolArrayParsing**
   - Specifically test BOOL array (type 7) with 1-byte elements
   - Verify correct byte skipping

3. **TestStringArrayParsing**
   - Test STRING array (type 8) with variable-length elements
   - Verify length prefixes are skipped correctly

4. **TestTruncatedFile**
   - Create a valid GGUF header but truncate the metadata section
   - Verify parser throws `std::runtime_error` with clear message

5. **TestInvalidTensorOffset**
   - Create GGUF with tensor offset > file size
   - Verify parser throws before attempting to read data

6. **TestMixedArrayTypes**
   - Create GGUF with multiple array types in sequence
   - Verify parser handles transitions correctly

---

### Step 6: Verify with Real Models

**Test procedure:**

1. **Primary test:** Load `unsloth/gemma-4-E4B-it-qat-GGUF`
   ```bash
   ./build/aief_server --model "unsloth/gemma-4-E4B-it-qat-GGUF" --ctx-size 2048
   ```
   Expected: Server starts successfully, model metadata loads

2. **Secondary tests:** Load other cached models
   - `unsloth/Llama-3-8B-Instruct-GGUF`
   - `ggml-org/models`
   - Any other GGUF files in `~/.cache/huggingface/hub/`

3. **Edge case tests:**
   - Empty GGUF file (just magic bytes)
   - GGUF with only header, no tensors
   - GGUF with single tensor

---

## Testing Strategy

### Unit Tests (Step 5)
- Run with: `cd build && make test_gguf_parser && ./test_gguf_parser`
- Should pass all 6 test cases

### Integration Tests (Step 6)
- Run server with each model
- Verify metadata loads without errors
- Check that model info is correctly parsed (architecture, layers, etc.)

### Manual Verification
```bash
# Test 1: Check cache resolver finds the model
/tmp/test_hf
# Expected: Resolved path to GGUF file

# Test 2: Load model with server
./build/aief_server --model "unsloth/gemma-4-E4B-it-qat-GGUF" --ctx-size 2048 --n-gpu-layers 0
# Expected: Server starts, prints model metadata

# Test 3: Query models endpoint
curl http://127.0.0.1:8080/v1/models
# Expected: JSON with model info
```

---

## Success Criteria

1. ✅ GGUF parser loads `unsloth/gemma-4-E4B-it-qat-GGUF` without errors
2. ✅ All metadata entries are correctly parsed (47 entries for Gemma 4 E4B)
3. ✅ BOOL arrays (type 7) are handled with 1-byte elements
4. ✅ STRING arrays (type 8) are handled with variable-length elements
5. ✅ Truncated/corrupted files throw clear error messages
6. ✅ Test suite passes all cases
7. ✅ No performance regression (bounds checks add minimal overhead)

---

## Rollback Plan

If issues arise during implementation:

1. **Revert Step 1-4:** Revert parser changes
2. **Keep Step 5 tests:** Tests will fail, confirming the issue exists
3. **Document limitation:** Note in code comments that BOOL/STRING arrays are not yet supported
4. **Alternative:** Skip problematic metadata entries (log warning, continue parsing)

---

## Timeline

| Step | Description | Estimated Time |
|------|-------------|----------------|
| 1 | Fix array element sizes | 30 minutes |
| 2 | Add bounds checks | 20 minutes |
| 3 | Validate tensor offsets | 15 minutes |
| 4 | Fix read_string | 10 minutes |
| 5 | Create test suite | 60 minutes |
| 6 | Verify with real models | 30 minutes |
| **Total** | | **~3 hours** |

---

## References

- [GGUF Format Specification](https://github.com/ggerganov/ggml/blob/master/docs/gguf.md)
- [llama.cpp GGUF Parser](https://github.com/ggerganov/llama.cpp/blob/master/common/gguf.cpp) (reference implementation)
- [Current Implementation](src/ir/gguf_parser.cpp)

---

## Notes

- The GGUF format supports 13 field types (UINT8 through FLOAT64)
- Array element types mirror the field types
- STRING arrays are special: each element has its own length prefix
- The parser should be defensive: validate all reads, throw on errors
