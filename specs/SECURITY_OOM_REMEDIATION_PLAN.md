# Security & OOM Remediation Plan

This document outlines the systematic plan to implement robust safeguards against Out-Of-Memory (OOM) errors and security vulnerabilities across the `mlx_engine` codebase.

---

## Phase 1: Server Input Validation & Resource Limits

### 1.1 Maximum HTTP Request Size Limit
* **Target File:** `src/server/server.cpp` (`llama_server::read_full_request`)
* **Objective:** Prevent Slowloris / OOM denial-of-service attacks via unbounded HTTP request body accumulation.
* **Implementation:**
  - Define a constant `MAX_REQUEST_SIZE = 10 * 1024 * 1024` (10 MB).
  - Inside `read_full_request`, track total bytes received and throw/break if `buffer.size()` exceeds `MAX_REQUEST_SIZE`.

### 1.2 Max Tokens & Parameter Clamping
* **Target File:** `src/server/server.cpp` (`llama_server::parse_chat_request`, `handle_chat_completions`)
* **Objective:** Prevent excessive memory/compute allocation from malicious generation parameters.
* **Implementation:**
  - Clamp `max_tokens` to a sensible upper limit (e.g., `std::min(chat_req.max_tokens, 4096)`).
  - Validate that `n` (number of completions) and batch sizes are within valid bounds (`1 <= n <= 8`).

### 1.3 Default Authentication Enforcement Notice
* **Target File:** `src/server/server.cpp` (`llama_server::start_async`)
* **Implementation:**
  - Log a prominent warning if `config_.api_key.empty()` indicating that the server is running without API key authentication.

---

## Phase 2: Parser Robustness & Bounds Checking

### 2.1 Safetensors JSON Parser Backslash Fix
* **Target File:** `src/ir/safetensors_parser.cpp` (`JsonParser::read_string`)
* **Objective:** Prevent out-of-bounds heap read when a string ends with a trailing backslash.
* **Implementation:**
  - Ensure `pos_ < data_.size()` check is performed before accessing `data_[pos_]` after an escape sequence increment:
    ```cpp
    if (data_[pos_] == '\\') {
        pos_++;
        if (pos_ >= data_.size()) {
            throw std::runtime_error("Unterminated string escape sequence");
        }
    }
    ```

### 2.2 GGUF Parser State Bounds Verification
* **Target File:** `src/ir/gguf_parser.cpp` (`gguf_internal::ParserState`)
* **Objective:** Prevent buffer over-reads and pointer out-of-bounds errors during GGUF header and metadata parsing.
* **Implementation:**
  - Add explicit bounds check helpers to `ParserState`:
    ```cpp
    void ensure_available(size_t n) {
        if (pos + n > end) {
            throw std::runtime_error("GGUF parser buffer overrun: unexpected end of data");
        }
    }
    ```
  - Call `ensure_available(8)` before `read_u64()`, `ensure_available(4)` before `read_u32()`, and validate string lengths (`pos + len <= end`) inside `read_string()`.

---

## Phase 3: Arithmetic Overflow Protection (Tensors & Offsets)

### 3.1 Overflow Checks in Tensor Element and Offset Calculations
* **Target Files:** 
  - `src/ir/gguf_parser.cpp`
  - `src/ir/safetensors_parser.cpp`
  - `include/mlx_engine/core/types.h` (`Shape::size()`)
* **Objective:** Prevent integer overflows when computing tensor element counts and memory offsets (`t.offset + t.size`).
* **Implementation:**
  - Implement checked multiplication for shape dimensions to detect overflows before allocation:
    ```cpp
    int64_t size() const {
        int64_t s = 1;
        for (int64_t d : dims) {
            if (d != 0 && s > INT64_MAX / d) {
                throw std::runtime_error("Tensor dimension product overflow");
            }
            s *= d;
        }
        return s;
    }
    ```
  - Validate tensor data offsets: check that `t.offset` and `t.size` do not overflow when added together, and that `t.offset + t.size <= size`.

---

## Phase 4: Verification & Testing

1. **Rebuild & Run Demos:**
   - Execute CMake build and test execution:
     ```bash
     cd build && cmake .. && make
     ./demo_phase8
     ./demo_phase9
     ```
2. **Fuzz / Malformed File Testing:**
   - Test parsers with truncated files and malformed headers to verify that exceptions are thrown cleanly without segmentation faults or OOM crashes.
