#pragma once
#include <vector>
#include <cstdint>
#include <string>
#include <map>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <queue>
#include <future>
#include <sstream>
#include <iostream>
#include <cstring>
#include <cctype>
#include <algorithm>
#include <random>
#include <chrono>
#include <fstream>
#include "tekom/model/llama_context.h"
#include "tekom/model/llama_scheduler.h"
#include "tekom/server/web_ui.h"
#include "tekom/tokenizer/tokenizer_base.h"

namespace tekom {
/**
 * @brief Map the --turbo-quant CLI vocabulary onto KV cache type names.
 *
 * The turbo-quant option set (D3) is the friendly subset used for the
 * prefill KV path: bf16/fp16/f16 (float), int8, int4. int8/int4 map to the
 * canonical GGUF block types q8_0/q4_0. Case-insensitive; throws for anything
 * else (f32 is the no-flag default, not a turbo option — use --kv-cache-type).
 * The result is a name llama_kv_cache_view::set_cache_type accepts.
 */
inline std::string turbo_quant_to_kv_cache_type(const std::string& name) {
    std::string n;
    n.reserve(name.size());
    for (char c : name) n.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    if (n == "bf16") return "bf16";
    if (n == "fp16" || n == "f16") return "f16";
    if (n == "int8") return "q8_0";
    if (n == "int4") return "q4_0";
    throw std::invalid_argument("unsupported --turbo-quant '" + name +
        "' (supported: bf16, fp16, f16, int8, int4)");
}

/**
 * @brief HTTP request parsed from raw bytes.
 */
struct http_request {
    std::string method;
    std::string path;
    std::string path_params;
    std::map<std::string, std::string> headers;
    std::string body;
    std::string query_params;

    std::string get_header(const std::string& key) const {
        for (auto& [k, v] : headers) {
            if (k == key) return v;
        }
        return "";
    }

    bool has_header(const std::string& key) const {
        return get_header(key) != "";
    }
};

/**
 * @brief HTTP response to send back to client.
 */
struct http_response {
    int status_code = 200;
    std::string status_text = "OK";
    std::map<std::string, std::string> headers;
    std::string body;

    void set_json(const std::string& json_body) {
        body = json_body;
        headers["content-type"] = "application/json";
    }

    void set_text(const std::string& text_body) {
        body = text_body;
        headers["content-type"] = "text/plain";
    }

    void set_sse() {
        headers["content-type"] = "text/event-stream";
        headers["cache-control"] = "no-cache";
        headers["connection"] = "keep-alive";
    }

    std::string to_raw() const {
        std::ostringstream oss;
        oss << "HTTP/1.1 " << status_code << " " << status_text << "\r\n";
        for (auto& [k, v] : headers) {
            oss << k << ": " << v << "\r\n";
        }
        oss << "content-length: " << body.size() << "\r\n";
        oss << "\r\n";
        oss << body;
        return oss.str();
    }

    std::string sse_line(const std::string& data) const {
        std::ostringstream oss;
        oss << "data: " << data << "\r\n\r\n";
        return oss.str();
    }
};

/**
 * @brief Parsed chat completion request body.
 */
struct chat_completion_request {
    std::string model = "local-model";
    std::vector<std::map<std::string, std::string>> messages;
    // Legacy /v1/completions API: top-level "prompt" string field
    std::string prompt;
    float temperature = 0.7f;
    float top_p = 0.95f;
    int32_t n = 1;
    int32_t max_tokens = 256;
    bool stream = false;
    int32_t top_k = 40;
    float min_p = 0.05f;
    std::string response_format;
    std::string grammar;
    // Raw JSON text of the request's "chat_template_kwargs" object (empty when
    // absent or malformed) — forwarded verbatim to build_chat_prompt, which
    // parses it into extra template context variables (llama.cpp parity).
    std::string chat_template_kwargs_json;
    std::vector<std::string> stop;
    float frequency_penalty = 0.0f;
    float presence_penalty = 0.0f;
    float repeat_penalty = 1.0f;

    // Anthropic-compatible fields
    std::string anthropic_version = "2023-06-01";
    float anthropic_temperature = 0.7f;
    int32_t anthropic_max_tokens = 256;
    std::vector<std::map<std::string, std::string>> anthropic_messages;
};

/**
 * @brief SSE stream session for streaming responses.
 */
struct sse_session {
    std::string id;
    std::string model;
    std::string method;
    std::vector<uint32_t> generated_tokens;
    std::vector<std::string> text_chunks;
    int32_t n_predict;
    bool done = false;
    std::string error;
    std::chrono::steady_clock::time_point created_at;

    sse_session() : created_at(std::chrono::steady_clock::now()) {}
};

/**
 * @brief JSON helper for building response bodies.
 */
namespace json_util {

inline std::string escape_json_string(const std::string& s) {
    std::string result;
    result.reserve(s.size() + 10);
    for (char c : s) {
        switch (c) {
            case '"': result += "\\\""; break;
            case '\\': result += "\\\\"; break;
            case '\n': result += "\\n"; break;
            case '\r': result += "\\r"; break;
            case '\t': result += "\\t"; break;
            default: result += c;
        }
    }
    return result;
}

inline std::string now_iso() {
    auto t = std::chrono::system_clock::now();
    auto tt = std::chrono::system_clock::to_time_t(t);
    char buf[64];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%S", std::localtime(&tt));
    return std::string(buf);
}

} // namespace json_util

/**
 * @brief Lightweight embedded HTTP server for OpenAI/Anthropic compatible API.
 *
 * Implements:
 *   - POST /v1/chat/completions (OpenAI, with SSE streaming)
 *   - POST /v1/completions (OpenAI)
 *   - GET /v1/models (OpenAI)
 *   - POST /v1/messages (Anthropic compatible)
 *
 * Server CLI flags (reference-implementation naming convention):
 *   --host <ip>          (default: 127.0.0.1)
 *   --port <port>        (default: 8080)
 *   -m, --model <path>   (GGUF/Safetensors model path)
 *   --ctx-size <n>       (context size, default: 4096)
 *   --n-gpu-layers <n>   (GPU offload layers)
 *   --flash-attn         (enable FlashAttention)
 *   --kv-cache-type <t>  (f32, f16, bf16, q8_0, q4_0, q5_0, q4_1, q5_1, turbo; default f32)
 *   --turbo-quant <t>    KV quant used during prefill (bf16, fp16, f16, int8, int4; default: f32)
 *   --parallel <n>       (concurrent request slots)
 */
class llama_server {
public:
    struct server_config {
        // ── Model & Path ────────────────────────────────────────────
        std::string model_path;
        std::string model_alias;
        std::string lora_path;
        std::map<std::string, float> lora_scales;
        // DFlash2 two-model speculative decoding (ADR 0013): block-diffusion
        // drafter GGUF for an inkling2 target. Empty = off.
        std::string draft_model_path;

        // ── Hardware, Context & Memory ──────────────────────────────
        int32_t ctx_size = 4096;
        int32_t n_gpu_layers = 0;
        int32_t batch_size = 512;
        int32_t ubatch_size = 512;
        int32_t n_threads = 4;
        int32_t n_threads_batch = 4;
        bool flash_attn = false;
        // KV cache storage type: f32 (default), f16, bf16, q8_0, q4_0, q5_0, q4_1, q5_1, turbo
        std::string kv_cache_type = "f32";
        bool no_mmap = false;
        // Opt-in zero-copy weight loading (borrow weights from mmap; no host copy).
        bool zero_copy = false;
        bool mlock = false;

        // ── Server Network & Security ───────────────────────────────
        std::string host = "127.0.0.1";
        int32_t port = 8080;
        std::string api_key;
        std::string web_root;
        int32_t timeout_seconds = 300;
        int32_t n_http_threads = 4;
        int32_t parallel = 4;

        // ── Sampling Defaults ───────────────────────────────────────
        float temperature = 0.8f;
        int32_t top_k = 40;
        float top_p = 0.95f;
        float min_p = 0.05f;
        float repeat_penalty = 1.1f;

        // ── Logging ─────────────────────────────────────────────────
        bool verbose = false;
    };

    explicit llama_server(const server_config& config);
    ~llama_server();

    /**
     * @brief Start the server (blocks until stop).
     */
    void start();

    /**
     * @brief Start the server in a background thread.
     */
    void start_async();

    /**
     * @brief Stop the server.
     */
    void stop();

    /**
     * @brief Check if server is running.
     */
    bool is_running() const { return running_; }

    /**
     * @brief Get the server URL.
     */
    std::string url() const;

    /**
     * @brief Handle an incoming HTTP request.
     */
    http_response handle_request(const http_request& req);

    /**
     * @brief Parse a JSON request body into chat_completion_request.
     * @param defaults Server-wide sampling defaults (the CLI-flag set)
     *        used for fields the request omits; request-level values
     *        override. Pass server_config{} for the documented defaults.
     */
    static chat_completion_request parse_chat_request(
        const std::string& body,
        const server_config& defaults);

    /**
     * @brief Parse Anthropic messages request body.
     * @param defaults Same sampling-defaults semantics as parse_chat_request
     *        (temperature/top_p/top_k are the Anthropic sampling surface).
     */
    static chat_completion_request parse_anthropic_request(
        const std::string& body,
        const server_config& defaults);

    /**
     * @brief Build OpenAI chat completion response.
     */
    std::string build_chat_response(const chat_completion_request& req,
                                     const std::vector<uint32_t>& tokens,
                                     const std::string& model_name);

    /**
     * @brief Build streaming SSE chat completion response.
     * @param delta_field The delta member name — "content", or
     *        "reasoning_content" for Inkling-family thinking deltas (ADR 0015).
     */
    std::string build_stream_chunk(const std::string& model_name,
                                    const std::string& content,
                                    bool done,
                                    const std::string& delta_field = "content");

    /**
     * @brief Build OpenAI completions response.
     * @param prompt_token_count Real size of the encoded prompt (usage report).
     */
    std::string build_completions_response(const std::vector<uint32_t>& tokens,
                                            const std::string& model_name,
                                            int32_t prompt_token_count);

    /**
     * @brief Build Anthropic messages response.
     * @param prompt_token_count Real size of the encoded prompt (usage report).
     */
    std::string build_anthropic_response(const std::vector<uint32_t>& tokens,
                                          const std::string& model_name,
                                          int32_t prompt_token_count);

    /**
     * @brief Build models list response.
     */
    std::string build_models_response(const std::string& model_name);

    /**
     * @brief Convert token IDs to text (simplified — uses identity mapping).
     */
    std::string tokens_to_text(const std::vector<uint32_t>& tokens);

    /**
     * @brief The model's loaded tokenizer, or nullptr in demo mode.
     *
     * Source of truth for encode/decode during normal (model-loaded) inference.
     * Demo mode (no model) falls back to the simplified tokenizer.
     */
    const ITokenizer* real_tokenizer() const {
        return (model_ && model_->tokenizer()) ? model_->tokenizer() : nullptr;
    }

    /**
     * @brief Bind an already-constructed model (and its tokenizer) to this server.
     *
     * Builds the associated llama_context and scheduler. Lets a server run
     * against a model loaded outside start_async (tests, or a pre-loaded model).
     * With no model injected and config_.model_path empty, the server runs in
     * demo mode using the simplified tokenizer.
     */
    void set_model(std::shared_ptr<llama_model> model);

    /**
     * @brief Convert text to token IDs.
     *
     * Uses the model's real tokenizer when a model is loaded; falls back to the
     * simplified tokenizer only in demo mode. A loaded model never silently
     * reverts to the identity/hash tokenizer.
     */
    std::vector<uint32_t> tokenize(const std::string& text);

    /**
     * @brief Decode token IDs to text.
     *
     * Uses the model's real tokenizer when a model is loaded; falls back to the
     * simplified tokenizer only in demo mode.
     */
    std::string detokenize(const std::vector<uint32_t>& tokens);

    /**
     * @brief Build error response.
     */
    static std::string error_response(int code, const std::string& message);

    /**
     * @brief Auth check (public for testing).
     */
    bool check_auth(const http_request& req);

    /**
     * @brief HTTP parsing (public for testing).
     */
    http_request parse_http_request(const std::string& raw);

private:
    server_config config_;
    std::shared_ptr<llama_model> model_;
    std::shared_ptr<llama_context> ctx_;
    std::shared_ptr<llama_scheduler> scheduler_;

    // atomic: stop() poisons it while the accept loop reads it every
    // iteration (TSan race, 2026-12-06); close() is deferred until after the
    // server-thread join so the fd number can never be reused underneath a
    // concurrent accept().
    std::atomic<int> server_fd_{-1};
    std::atomic<bool> running_{false};
    std::thread server_thread_;

    // Connection worker pool (D6): the accept loop only accepts — each
    // connection is handled by a pool worker, so an in-flight request (up to
    // a full generation) no longer stalls the accept loop and /health.
    std::vector<std::thread> workers_;
    std::mutex conn_mutex_;
    std::condition_variable conn_cv_;
    std::deque<int> conn_queue_;
    bool draining_ = false;  // stop(): workers drain the queue, then exit

    // D6: set by stop() before the scheduler drains. New inference requests
    // see it and 500 instead of queueing behind a shutdown.
    std::atomic<bool> shutting_down_{false};

    // SSE session management
    std::mutex sse_mutex_;
    std::map<std::string, std::shared_ptr<sse_session>> sse_sessions_;
    std::atomic<int64_t> next_session_id_{0};

    // Tokenizer (simplified — identity mapping for demo)
    std::map<std::string, uint32_t> vocab_;
    std::map<uint32_t, std::string> reverse_vocab_;
    int32_t n_vocab_ = 32000;

    void init_vocab();

    // Server loop
    void server_loop();
    void worker_loop();
    void accept_connection(int client_fd);
    std::string read_full_request(int client_fd);

    // Inference entry for the handlers: demo tokens when no model, direct
    // ctx_->complete() when the scheduler is not running, otherwise submit
    // to the scheduler and block on its callback (promise-backed).
    std::vector<uint32_t> run_inference(const std::vector<uint32_t>& prompt_tokens,
                                        int32_t max_tokens,
                                        const llama_sampling_params& sampling);

    // Route handlers
    http_response handle_root(const http_request& req);
    http_response handle_chat_completions(const http_request& req);
    http_response handle_completions(const http_request& req);
    http_response handle_models(const http_request& req);
    http_response handle_messages(const http_request& req);
    http_response handle_health(const http_request& req);
};

} // namespace tekom
