# Hugging Face Repository & Cache Loading Plan

This document outlines the architectural plan for loading models directly from Hugging Face repository IDs (e.g., `unsloth/Llama-3-8B-Instruct-GGUF`) and automatically discovering/parsing local Hugging Face cache directories (`~/.cache/huggingface/hub/`).

---

## 1. Hugging Face Cache Architecture & Discovery

### 1.1 Cross-Platform Cache Path Resolution
* **Directories to Check:**
  - **Environment Override:** Check `HF_HOME` or `HUGGINGFACE_HUB_CACHE` environment variables.
  - **Linux / macOS:** `~/.cache/huggingface/hub/`
  - **Windows:** `%USERPROFILE%\.cache\huggingface\hub\`
* **Implementation (`src/ir/hf_cache_resolver.cpp`):**
  ```cpp
  std::string get_hf_cache_dir() {
      if (const char* env = std::getenv("HF_HOME")) {
          return std::string(env) + "/hub";
      }
      if (const char* env = std::getenv("HUGGINGFACE_HUB_CACHE")) {
          return std::string(env);
      }
      #ifdef _WIN32
      if (const char* profile = std::getenv("USERPROFILE")) {
          return std::string(profile) + "\\.cache\\huggingface\\hub";
      }
      #else
      if (const char* home = std::getenv("HOME")) {
          return std::string(home) + "/.cache/huggingface/hub";
      }
      #endif
      return "";
  }
  ```

### 1.2 Parsing the `models--<org>--<repo>` Layout
* HF Hub caches models using the directory convention:
  `models--<organization>--<repository_name>` (e.g., `models--unsloth--Llama-3-8B-Instruct-GGUF`)
* Inside each model directory:
  - `snapshots/<commit_sha>/<file>` contains actual weights or symlinks to `blobs/`.
* **Resolution Algorithm:**
  1. Convert repo ID `org/repo` to directory name prefix `models--org--repo`.
  2. Search cache directory for matching `models--*` folders.
  3. Traverse `snapshots/<sha>/` to find target files (`.gguf`, `.safetensors`).
  4. If a specific filename is requested (e.g., `model.gguf`), match against that file; otherwise, auto-select the best available format (preferring `.gguf` quantized weights).

---

## 2. Remote HF Download Fallback (Hub API)

* If the model is not present in the local cache:
  1. Construct Hugging Face resolve URL: `https://huggingface.co/{repo_id}/resolve/main/{filename}`.
  2. Use libcurl (or HTTP client) to stream and download the file into the local HF cache directory (`hub/models--.../snapshots/...`), ensuring subsequent loads are instant and offline-capable.

---

## 3. Integration with Model Loader

### 3.1 Unified Model Path Spec
* Update `ModelLoader` and server CLI (`--model`) to accept:
  - Absolute/Relative local file paths (`models/llama.gguf`)
  - HF Repository specifiers (`hf://unsloth/Llama-3-8B-Instruct-GGUF:llama-3-8b-Instruct-Q4_K_M.gguf` or shorthand `unsloth/Llama-3-8B-Instruct-GGUF`)

### 3.2 Implementation Flow in `ModelLoader`
```cpp
std::string resolve_model_path(const std::string& input_spec) {
    // 1. Check if input_spec is an existing file
    if (std::filesystem::exists(input_spec)) {
        return input_spec;
    }

    // 2. Check local Hugging Face cache
    std::string cached_path = HfCacheResolver::find_in_cache(input_spec);
    if (!cached_path.empty()) {
        return cached_path;
    }

    // 3. Trigger remote download from HF Hub if not cached
    return HfCacheResolver::download_from_hf(input_spec);
}
```

---

## 4. Verification & Testing

1. **Cache Discovery Test:**
   - Place a mock `.gguf` file inside `~/.cache/huggingface/hub/models--test--model/snapshots/commit_sha/model.gguf`.
   - Run engine with `--model test/model` and verify it automatically locates and loads the cached file.
2. **HF Repo Download Test:**
   - Pass an online HF repo string and verify correct caching and loading behavior.
