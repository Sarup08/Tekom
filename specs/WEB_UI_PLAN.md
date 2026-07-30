# Web UI Implementation Plan

This plan details how to build and integrate a lightweight, responsive chat web UI directly into the `mlx_engine` HTTP server (`llama_server`), served on the same local port as the API (`http://127.0.0.1:port/`).

---

## Architecture Overview

1. **Embedded HTML/JS Asset:** 
   - A single-file frontend (`index.html` embedded as a `constexpr` string literal or loaded from static assets) served at the root route (`GET /`).
2. **API Endpoint Integration:**
   - The UI communicates with the existing `/v1/chat/completions` endpoint.
   - Supports both streaming (Server-Sent Events / SSE) and non-streaming responses.

---

## Frontend Design & Features

* **Visual Style:** Modern, clean, dark-mode friendly (inspired by ChatGPT/Anthropic interfaces).
* **Components:**
  1. **Sidebar:** 
     - Model status & active architecture info.
     - Hyperparameter controls: Temperature (`0.0 - 2.0`), Top-P, Max Tokens.
     - Reset conversation button.
  2. **Chat Main Area:**
     - Scrollable message history (User messages vs. Assistant responses).
     - Streaming response output with real-time text rendering.
     - Input textarea with auto-grow and Send button (Enter to send, Shift+Enter for newline).

---

## C++ Server Integration Steps

### 1. Add Root Route Handler (`GET /`)
* **Target File:** `src/server/server.cpp` & `include/mlx_engine/server/server.h`
* **Implementation:**
  - In `handle_request()`, add a route check for `req.path == "/"`.
  - Return an `http_response` with `status_code = 200` and `content-type = "text/html"`.
  - Embed the complete HTML/JS/CSS client inside a helper method or static string.

### 2. Embedded HTML Template (`web_ui.h` or static string)
```html
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>MLX Engine Chat UI</title>
    <script src="https://cdn.tailwindcss.com"></script>
</head>
<body class="bg-gray-900 text-gray-100 h-screen flex flex-col">
    <!-- Header -->
    <header class="bg-gray-800 border-b border-gray-700 px-6 py-4 flex justify-between items-center">
        <h1 class="text-xl font-bold">🤖 MLX Engine Chat</h1>
        <span id="model-status" class="text-xs bg-green-800 px-2 py-1 rounded">Connected</span>
    </header>

    <!-- Main Content -->
    <div class="flex flex-1 overflow-hidden">
        <!-- Chat Area -->
        <div class="flex-1 flex flex-col p-4 overflow-hidden">
            <div id="chat-box" class="flex-1 overflow-y-auto space-y-4 p-4 bg-gray-950 rounded-lg">
                <!-- Messages appended here -->
            </div>
            <!-- Input Form -->
            <div class="mt-4 flex gap-2">
                <textarea id="user-input" rows="2" class="flex-1 bg-gray-800 border border-gray-750 rounded-lg p-3 focus:outline-none focus:border-blue-500 resize-none" placeholder="Type a message..."></textarea>
                <button id="send-btn" class="bg-blue-600 hover:bg-blue-500 px-6 py-2 rounded-lg font-semibold transition">Send</button>
            </div>
        </div>

        <!-- Sidebar / Settings -->
        <aside class="w-80 bg-gray-850 border-l border-gray-750 p-4 flex flex-col gap-4">
            <h2 class="font-semibold text-lg">Settings</h2>
            <div>
                <label class="text-sm text-gray-400">Temperature</label>
                <input id="temp-range" type="range" min="0" max="2" step="0.1" value="0.7" class="w-full">
            </div>
            <div>
                <label class="text-sm text-gray-400">Max Tokens</label>
                <input id="max-tokens" type="number" value="256" class="w-full bg-gray-800 border border-gray-700 rounded p-2">
            </div>
        </aside>
    </div>

    <script>
        // Chat client logic using fetch to POST /v1/chat/completions
    </script>
</body>
</html>
```

### 3. JavaScript Client Logic
* Attach event listener to `#send-btn` and `Enter` key.
* Construct JSON payload matching `chat_completion_request`:
  ```json
  {
    "model": "local-model",
    "messages": [{"role": "user", "content": text}],
    "temperature": 0.7,
    "max_tokens": 256,
    "stream": false
  }
  ```
* Send `fetch('/v1/chat/completions', { method: 'POST', body: ... })` and append response to `#chat-box`.

---

## Verification & Usage

1. Start server with model or demo mode:
   ```bash
   ./build/mlx_demo --server --port 8080
   ```
2. Open browser at `http://127.0.0.1:8080`.
3. Interact with the chat interface and verify responses.
