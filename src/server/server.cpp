#include "tekom/server/server.h"
#include "tekom/core/log.h"
#include "tekom/server/reasoning_split.h"
#include "tekom/tokenizer/chat_template.h"
#include "tekom/tokenizer/json_parser.h"
#include <sys/socket.h>
#include <sys/types.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <unistd.h>
#include <fcntl.h>
#include <signal.h>
#include <cerrno>
#include <chrono>
#ifndef _WIN32
#include <sys/time.h>
#endif
#include <sstream>
#include <iomanip>
#include <random>
#include <utility>

#ifdef _WIN32
#include <winsock2.h>
#pragma comment(lib, "ws2_32.lib")
#endif

namespace tekom {

// ─── llama_server ──────────────────────────────────────────────────────

llama_server::llama_server(const server_config& config)
    : config_(config) {
    init_vocab();
}

llama_server::~llama_server() {
    stop();
}

void llama_server::init_vocab() {
    // Simplified identity vocabulary for demo purposes
    // A real implementation would load a SentencePiece/BPE tokenizer
    for (int32_t i = 0; i < n_vocab_; ++i) {
        std::string token = "[token:" + std::to_string(i) + "]";
        vocab_[token] = static_cast<uint32_t>(i);
        reverse_vocab_[static_cast<uint32_t>(i)] = token;
    }
    // Common tokens
    vocab_["<s>"] = 0;
    vocab_["</s>"] = 2;
    vocab_["\n"] = 198;
    vocab_[" "] = 220;
    reverse_vocab_[0] = "<s>";
    reverse_vocab_[2] = "</s>";
    reverse_vocab_[198] = "\n";
    reverse_vocab_[220] = " ";
}

std::vector<uint32_t> llama_server::tokenize(const std::string& text) {
    // Model-loaded inference: the model's real tokenizer is the source of truth.
    const ITokenizer* tok = real_tokenizer();
    if (tok) {
        return tok->encode(text);
    }
    // A model is loaded but its tokenizer is unavailable: fail explicitly instead
    // of silently reverting to the identity/hash tokenizer for a real model.
    if (model_) {
        throw std::runtime_error("Model loaded but tokenizer unavailable");
    }
    // Demo mode (no model): simplified whitespace-split + hash fallback.
    std::vector<uint32_t> tokens;
    std::istringstream iss(text);
    std::string word;
    while (iss >> word) {
        auto it = vocab_.find(word);
        if (it != vocab_.end()) {
            tokens.push_back(it->second);
        } else {
            // Fallback: hash-based token ID
            uint32_t id = static_cast<uint32_t>(
                std::hash<std::string>{}(word) % static_cast<size_t>(n_vocab_ - 100) + 100);
            tokens.push_back(id);
        }
    }
    if (tokens.empty()) {
        tokens.push_back(0); // <s>
    }
    return tokens;
}

std::string llama_server::detokenize(const std::vector<uint32_t>& tokens) {
    // Model-loaded inference: decode through the model's real tokenizer.
    const ITokenizer* tok = real_tokenizer();
    if (tok) {
        return tok->decode(tokens);
    }
    // A model is loaded but its tokenizer is unavailable: fail explicitly instead
    // of silently reverting to the identity/hash tokenizer for a real model.
    if (model_) {
        throw std::runtime_error("Model loaded but tokenizer unavailable");
    }
    // Demo mode (no model): simplified identity mapping.
    std::string result;
    for (uint32_t id : tokens) {
        auto it = reverse_vocab_.find(id);
        if (it != reverse_vocab_.end() && it->second.find("[token:") == std::string::npos) {
            result += it->second;
        } else {
            if (id == 0 || id == 2) continue;
            char c = static_cast<char>((id % 94) + 32);
            result += c;
        }
    }
    if (result.empty()) {
        result = "Hello! I am ready to assist you.";
    }
    return result;
}

std::string llama_server::tokens_to_text(const std::vector<uint32_t>& tokens) {
    return detokenize(tokens);
}

void llama_server::set_model(std::shared_ptr<llama_model> model) {
    model_ = std::move(model);
    if (model_) {
        ctx_ = std::make_shared<llama_context>(model_, config_.ctx_size, config_.parallel);
        // DFlash2 (ADR 0013): attach the drafter BEFORE the scheduler runs —
        // capture/injection must be live from the first forward. Throws
        // propagate to the caller (loud, per request path).
        if (!config_.draft_model_path.empty()) {
            ctx_->enable_dflash2_draft(config_.draft_model_path);
            LOG_INFO("DFlash2 drafter attached: %s", config_.draft_model_path.c_str());
        }
        if (scheduler_) scheduler_->stop();  // a previous model may have one
        scheduler_ = std::make_shared<llama_scheduler>(ctx_, config_.parallel);
        if (running_) scheduler_->start();
    }
}

void llama_server::start() {
    start_async();
    // Block until stopped
    while (running_) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
}

void llama_server::start_async() {
    if (running_) return;

    // Load model
    if (!config_.model_path.empty()) {
        llama_model_config model_config;
        model_config.model_path = config_.model_path;
        model_config.n_gpu_layers = config_.n_gpu_layers;
        model_config.flash_attn = config_.flash_attn;
        model_config.kv_cache_type = config_.kv_cache_type;
        model_config.ctx_size = config_.ctx_size;
        model_config.zero_copy = config_.zero_copy;

        model_ = std::make_shared<llama_model>(model_config);
        model_->load();

        // Load the model's real tokenizer so server tokenize/detokenize route
        // through it (source of truth) rather than the demo fallback.
        if (model_->load_tokenizer(config_.model_path)) {
            LOG_INFO("Tokenizer loaded (vocab size: %d)", model_->tokenizer_vocab_size());
        } else {
            LOG_ERROR("No tokenizer found alongside model: %s — text/token conversion will "
                      "fall back to the simplified tokenizer until a model with a tokenizer is used",
                      config_.model_path.c_str());
        }

        // Detect (and report, not paper over) a tokenizer/model vocab
        // mismatch. Warn only when the tokenizer is LARGER than the model
        // embedding: HF GGUFs pad n_vocab to a round number above the
        // tokenizer vocab, so tokenizer < n_vocab is the normal case.
        if (model_->tokenizer() &&
            model_->tokenizer_vocab_size() > model_->n_vocab()) {
            LOG_WARN("Tokenizer vocab size (%d) exceeds model n_vocab (%d); prompt IDs may "
                     "fall outside the model vocabulary",
                     model_->tokenizer_vocab_size(), model_->n_vocab());
        }

        ctx_ = std::make_shared<llama_context>(model_, config_.ctx_size, config_.parallel);
        // DFlash2 (ADR 0013): attach the drafter before the scheduler thread
        // starts — capture/injection must be live from the first forward.
        // A geometry violation throws out of start() (main reports + exits 1).
        if (!config_.draft_model_path.empty()) {
            ctx_->enable_dflash2_draft(config_.draft_model_path);
            LOG_INFO("DFlash2 drafter attached: %s", config_.draft_model_path.c_str());
        }
        if (scheduler_) scheduler_->stop();  // a previous start may have one
        scheduler_ = std::make_shared<llama_scheduler>(ctx_, config_.parallel);
        scheduler_->start();  // D6: the scheduler thread is the sole ctx_ consumer

        LOG_INFO("Model loaded: %s", config_.model_path.c_str());
        LOG_INFO("Architecture: %s", model_->meta().architecture.c_str());
        LOG_INFO("Layers: %d | Heads: %d | Embd: %d | Vocab: %d",
                  model_->n_layer(), model_->n_head(), model_->n_embd(), model_->n_vocab());
    } else {
        LOG_INFO("No model specified — running in demo mode with synthetic logits");
    }

    // ── Security: Warn if API key not configured ──
    if (config_.api_key.empty()) {
        LOG_WARN("No API key configured! The server is running without authentication.");
        LOG_WARN("All clients can access the API. Set --api-key to enable authentication.");
    }

    running_ = true;
    draining_ = false;  // a previous stop() may have left it set (restart)
    // Spawn the connection worker pool before the accept loop starts: the
    // workers wait on the queue, the accept loop hands each fd off.
    const int32_t n_workers = std::max<int32_t>(1, config_.n_http_threads);
    workers_.reserve(static_cast<size_t>(n_workers));
    for (int32_t i = 0; i < n_workers; ++i) {
        workers_.emplace_back(&llama_server::worker_loop, this);
    }
    server_thread_ = std::thread(&llama_server::server_loop, this);
    LOG_INFO("Listening on %s (%d connection workers)", url().c_str(), n_workers);
}

void llama_server::stop() {
    if (!running_) return;
    running_ = false;
    shutting_down_ = true;  // new inference requests 500 instead of queueing

    // Poison the listen fd and wake the accept poller. close() is DEFERRED
    // until after the server-thread join below: closing an fd while another
    // thread is accepting on it is a data race, and the OS can instantly
    // recycle the fd number underneath the loop (TSan: server.cpp:218,
    // 2026-12-06).
    const int listen_fd = server_fd_.exchange(-1);
    if (listen_fd >= 0) {
        shutdown(listen_fd, SHUT_RDWR);
    }

    // Close queued-but-unhandled fds (their clients are waiting on a server
    // that is going away) and wake the workers.
    {
        std::lock_guard<std::mutex> lock(conn_mutex_);
        draining_ = true;
        for (int fd : conn_queue_) {
            shutdown(fd, SHUT_RDWR);
            close(fd);
        }
        conn_queue_.clear();
    }
    conn_cv_.notify_all();

    // Stop the scheduler BEFORE joining the workers: in-flight requests
    // finish inside its loop, queued ones are error-settled by its drain —
    // so no worker can block forever on a completion future.
    if (scheduler_) {
        scheduler_->stop();
    }

    for (auto& w : workers_) {
        if (w.joinable()) w.join();
    }
    workers_.clear();

    if (server_thread_.joinable()) {
        server_thread_.join();
    }
    if (listen_fd >= 0) {
        close(listen_fd);  // safe: the accept loop is joined; no fd reuse window
    }

    LOG_INFO("Stopped");
}

std::string llama_server::url() const {
    return "http://" + config_.host + ":" + std::to_string(config_.port);
}

// Thrown by run_inference when the configured request timeout expires; the
// handlers map it to 504 (distinct from a 500 inference failure).
struct server_timeout_error : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Trust-boundary gate for POST inference bodies: the body must be a
// well-formed JSON object, and a "messages" field must be shaped the way the
// lenient string-search extraction can actually parse (array of objects with
// string role + string content). The extraction itself stays lenient by
// design; this gate is what rejects garbage before it can produce a silent
// default-everything parse. Text-only server: non-string "content" (e.g.
// Anthropic's array-of-blocks form) is rejected here rather than silently
// dropped mid-conversation.
static void validate_request_body(const std::string& body) {
    JsonValue root = JsonParser::parse(body);  // throws std::runtime_error on syntax errors
    if (!root.is_object()) {
        throw std::runtime_error("request body must be a JSON object");
    }
    if (!root.has_key("messages")) return;
    const JsonValue& messages = root["messages"];
    if (!messages.is_array()) {
        throw std::runtime_error("\"messages\" must be an array");
    }
    for (size_t i = 0; i < messages.size(); i++) {
        const JsonValue& msg = messages[i];
        if (!msg.is_object()) {
            throw std::runtime_error("each message must be an object");
        }
        if (!msg["role"].is_string()) {
            throw std::runtime_error("message " + std::to_string(i) +
                                     ": \"role\" must be a string");
        }
        if (!msg["content"].is_string()) {
            throw std::runtime_error("message " + std::to_string(i) +
                                     ": \"content\" must be a string (text-only server)");
        }
    }
}

http_response llama_server::handle_request(const http_request& req) {
    // Check auth
    if (!check_auth(req)) {
        http_response resp;
        resp.status_code = 401;
        resp.status_text = "Unauthorized";
        resp.set_json(error_response(401, "Invalid or missing API key"));
        return resp;
    }

    // Trust-boundary gate (POST inference routes only; GET routes carry no
    // body). Malformed or mistyped bodies become a loud 400 here instead of
    // a silent default-everything parse in the handlers.
    if (req.method == "POST" &&
        (req.path == "/v1/chat/completions" || req.path == "/v1/completions" ||
         req.path == "/v1/messages")) {
        try {
            validate_request_body(req.body);
        } catch (const std::exception& e) {
            http_response resp;
            resp.status_code = 400;
            resp.status_text = "Bad Request";
            resp.set_json(error_response(400, std::string("Invalid request body: ") + e.what()));
            return resp;
        }
    }

    // Route
    if (req.path == "/") {
        return handle_root(req);
    } else if (req.path == "/health") {
        return handle_health(req);
    } else if (req.path == "/v1/models") {
        return handle_models(req);
    } else if (req.path == "/v1/chat/completions") {
        return handle_chat_completions(req);
    } else if (req.path == "/v1/completions") {
        return handle_completions(req);
    } else if (req.path == "/v1/messages") {
        return handle_messages(req);
    }

    // Not found
    http_response resp;
    resp.status_code = 404;
    resp.status_text = "Not Found";
    resp.set_json(error_response(404, "Endpoint not found: " + req.path));
    return resp;
}

// Extract a top-level JSON object field's raw text (balanced-brace scan,
// string/escape aware) — the llama.cpp `chat_template_kwargs` passthrough.
// Lenient by design, matching this file's find-key parse style: a missing
// field, a non-object value or unbalanced braces yield "" (no kwargs).
// Malformed JSON *inside* the object is the renderer's job (loud throw ->
// build_chat_prompt's documented fallback).
static std::string extract_json_object(const std::string& body, const std::string& key) {
    const std::string search = "\"" + key + "\":";
    auto pos = body.find(search);
    if (pos == std::string::npos) return "";
    pos += search.size();
    while (pos < body.size() && (body[pos] == ' ' || body[pos] == '\t' || body[pos] == '\n')) pos++;
    if (pos >= body.size() || body[pos] != '{') return "";
    int depth = 0;
    bool in_string = false;
    for (size_t i = pos; i < body.size(); i++) {
        const char c = body[i];
        if (in_string) {
            if (c == '\\') i++;  // skip the escaped character
            else if (c == '"') in_string = false;
            continue;
        }
        if (c == '"') { in_string = true; continue; }
        if (c == '{') depth++;
        else if (c == '}') {
            depth--;
            if (depth == 0) return body.substr(pos, i - pos + 1);
        }
    }
    return "";  // unbalanced — ignore
}

// Shared sampling clamps — the chat and Anthropic routes must stay in sync.
static void clamp_sampling(chat_completion_request& r) {
    r.temperature = std::clamp(r.temperature, 0.0f, 2.0f);
    r.top_p = std::clamp(r.top_p, 0.0f, 1.0f);
    r.top_k = std::clamp(r.top_k, 1, 1000);
    r.max_tokens = std::clamp(r.max_tokens, 1, 4096);
}

chat_completion_request llama_server::parse_chat_request(const std::string& body,
                                                         const server_config& defaults) {
    chat_completion_request req;

    // Simple JSON field extraction (no external JSON library)
    auto extract_string = [&](const std::string& key) -> std::string {
        std::string search = "\"" + key + "\":";
        auto pos = body.find(search);
        if (pos == std::string::npos) return "";
        pos += search.size();
        while (pos < body.size() && (body[pos] == ' ' || body[pos] == '\t' || body[pos] == '\n')) pos++;
        if (pos >= body.size() || body[pos] != '"') return "";
        pos++;
        std::string result;
        while (pos < body.size() && body[pos] != '"') {
            if (body[pos] == '\\' && pos + 1 < body.size()) {
                pos++;
                switch (body[pos]) {
                    case 'n': result += '\n'; break;
                    case 't': result += '\t'; break;
                    case 'r': result += '\r'; break;
                    case '"': result += '"'; break;
                    case '\\': result += '\\'; break;
                    default: result += body[pos];
                }
            } else {
                result += body[pos];
            }
            pos++;
        }
        return result;
    };

    auto extract_float = [&](const std::string& key, float def) -> float {
        std::string search = "\"" + key + "\":";
        auto pos = body.find(search);
        if (pos == std::string::npos) return def;
        pos += search.size();
        while (pos < body.size() && (body[pos] == ' ' || body[pos] == '\t' || body[pos] == '\n')) pos++;
        try {
            return std::stof(body.substr(pos));
        } catch (...) {
            return def;
        }
    };

    auto extract_int = [&](const std::string& key, int32_t def) -> int32_t {
        std::string search = "\"" + key + "\":";
        auto pos = body.find(search);
        if (pos == std::string::npos) return def;
        pos += search.size();
        while (pos < body.size() && (body[pos] == ' ' || body[pos] == '\t' || body[pos] == '\n')) pos++;
        try {
            return std::stoi(body.substr(pos));
        } catch (...) {
            return def;
        }
    };

    auto extract_bool = [&](const std::string& key, bool def) -> bool {
        std::string search = "\"" + key + "\":";
        auto pos = body.find(search);
        if (pos == std::string::npos) return def;
        pos += search.size();
        while (pos < body.size() && (body[pos] == ' ' || body[pos] == '\t' || body[pos] == '\n')) pos++;
        return body.substr(pos).find("true") != std::string::npos;
    };

    req.model = extract_string("model");
    // Sampling defaults come from the server config (the CLI flags); a
    // request-level field overrides when present.
    req.temperature = extract_float("temperature", defaults.temperature);
    req.top_p = extract_float("top_p", defaults.top_p);
    req.n = extract_int("n", 1);
    req.max_tokens = extract_int("max_tokens", 256);
    req.stream = extract_bool("stream", false);
    req.top_k = extract_int("top_k", defaults.top_k);
    req.min_p = extract_float("min_p", defaults.min_p);
    req.response_format = extract_string("response_format");
    req.grammar = extract_string("grammar");
    req.frequency_penalty = extract_float("frequency_penalty", 0.0f);
    req.presence_penalty = extract_float("presence_penalty", 0.0f);
    req.repeat_penalty = extract_float("repetition_penalty", defaults.repeat_penalty);
    req.prompt = extract_string("prompt");
    req.chat_template_kwargs_json = extract_json_object(body, "chat_template_kwargs");

    // ── Parameter clamping & validation (security safeguards) ──
    clamp_sampling(req);

    // Validate n (number of completions)
    if (req.n < 1) req.n = 1;
    if (req.n > 8) req.n = 8;

    // Parse messages array
    size_t pos = 0;
    while (true) {
        auto role_pos = body.find("\"role\":", pos);
        if (role_pos == std::string::npos) break;
        
        auto val_start = body.find('"', role_pos + 6);
        if (val_start == std::string::npos) break;
        val_start++;
        auto val_end = body.find('"', val_start);
        if (val_end == std::string::npos) break;
        std::string role = body.substr(val_start, val_end - val_start);

        auto content_pos = body.find("\"content\":", val_end);
        if (content_pos == std::string::npos) break;
        auto c_start = body.find('"', content_pos + 10);
        if (c_start == std::string::npos) break;
        c_start++;
        size_t c_end = c_start;
        while (c_end < body.size()) {
            if (body[c_end] == '\\' && c_end + 1 < body.size()) {
                c_end += 2;
            } else if (body[c_end] == '"') {
                break;
            } else {
                c_end++;
            }
        }
        std::string content = body.substr(c_start, c_end - c_start);

        if (!role.empty() && !content.empty()) {
            req.messages.push_back({{"role", role}, {"content", content}});
        }
        pos = c_end + 1;
    }

    // Parse stop tokens
    // (simplified — would need array parsing for full support)

    return req;
}

chat_completion_request llama_server::parse_anthropic_request(const std::string& body,
                                                              const server_config& defaults) {
    chat_completion_request req;

    auto extract_string = [&](const std::string& key) -> std::string {
        std::string search = "\"" + key + "\":";
        auto pos = body.find(search);
        if (pos == std::string::npos) return "";
        pos += search.size();
        while (pos < body.size() && (body[pos] == ' ' || body[pos] == '\t' || body[pos] == '\n')) pos++;
        if (pos >= body.size() || body[pos] != '"') return "";
        pos++;
        std::string result;
        while (pos < body.size() && body[pos] != '"') {
            if (body[pos] == '\\' && pos + 1 < body.size()) {
                pos++;
                switch (body[pos]) {
                    case 'n': result += '\n'; break;
                    case 't': result += '\t'; break;
                    case 'r': result += '\r'; break;
                    case '"': result += '"'; break;
                    case '\\': result += '\\'; break;
                    default: result += body[pos];
                }
            } else {
                result += body[pos];
            }
            pos++;
        }
        return result;
    };

    auto extract_float = [&](const std::string& key, float def) -> float {
        std::string search = "\"" + key + "\":";
        auto pos = body.find(search);
        if (pos == std::string::npos) return def;
        pos += search.size();
        while (pos < body.size() && (body[pos] == ' ' || body[pos] == '\t' || body[pos] == '\n')) pos++;
        try { return std::stof(body.substr(pos)); } catch (...) { return def; }
    };

    auto extract_int = [&](const std::string& key, int32_t def) -> int32_t {
        std::string search = "\"" + key + "\":";
        auto pos = body.find(search);
        if (pos == std::string::npos) return def;
        pos += search.size();
        while (pos < body.size() && (body[pos] == ' ' || body[pos] == '\t' || body[pos] == '\n')) pos++;
        try { return std::stoi(body.substr(pos)); } catch (...) { return def; }
    };

    req.model = "claude-sonnet";
    req.anthropic_version = extract_string("anthropic_version");
    // Same defaults semantics as parse_chat_request: the CLI-flag values
    // fill in whatever the request omits. The Anthropic API's sampling
    // surface is temperature/top_p/top_k (it defines no min_p or penalty
    // fields), and top_p/top_k were never extracted here before — the
    // handler silently used the struct defaults.
    req.anthropic_temperature = extract_float("temperature", defaults.temperature);
    req.top_p = extract_float("top_p", defaults.top_p);
    req.top_k = extract_int("top_k", defaults.top_k);
    req.anthropic_max_tokens = extract_int("max_tokens", 256);
    req.temperature = req.anthropic_temperature;
    req.max_tokens = req.anthropic_max_tokens;

    // Shared clamps (see clamp_sampling); handle_messages generates with
    // anthropic_max_tokens, so clamp that and mirror both aliases.
    clamp_sampling(req);
    req.anthropic_temperature = req.temperature;
    req.anthropic_max_tokens = std::clamp(req.anthropic_max_tokens, 1, 4096);
    req.max_tokens = req.anthropic_max_tokens;
    // Upstream passes chat_template_kwargs through on the Anthropic route too
    // (convert_anthropic_to_oai); same lenient extraction.
    req.chat_template_kwargs_json = extract_json_object(body, "chat_template_kwargs");

    // Convert Anthropic messages to OpenAI format. The parse must be
    // position-tracked (same algorithm as parse_chat_request): the
    // unscoped extract_string searches from offset 0 and would return the
    // FIRST message's role/content for every "role" occurrence, pushing
    // message 1 N times on an N-message body. Array-form content
    // ([{"type":"text",...}]) is skipped, matching the previous behavior.
    auto extract_string_at = [&](size_t from, const std::string& key)
        -> std::pair<std::string, size_t> {
        std::string search = "\"" + key + "\":";
        auto pos = body.find(search, from);
        if (pos == std::string::npos) return {"", 0};
        pos += search.size();
        while (pos < body.size() && (body[pos] == ' ' || body[pos] == '\t' || body[pos] == '\n')) pos++;
        if (pos >= body.size() || body[pos] != '"') return {"", pos};
        pos++;
        std::string result;
        while (pos < body.size() && body[pos] != '"') {
            if (body[pos] == '\\' && pos + 1 < body.size()) {
                pos++;
                switch (body[pos]) {
                    case 'n': result += '\n'; break;
                    case 't': result += '\t'; break;
                    case 'r': result += '\r'; break;
                    case '"': result += '"'; break;
                    case '\\': result += '\\'; break;
                    default: result += body[pos];
                }
            } else {
                result += body[pos];
            }
            pos++;
        }
        return {result, pos + 1};  // one past the closing quote
    };

    size_t msg_pos = 0;
    while (true) {
        auto role_pos = body.find("\"role\":", msg_pos);
        if (role_pos == std::string::npos) break;
        auto role_res = extract_string_at(role_pos, "role");
        auto content_res = extract_string_at(role_res.second, "content");
        size_t next = role_pos + 6;
        if (role_res.second > next) next = role_res.second;
        if (content_res.second > next) next = content_res.second;
        if (!role_res.first.empty() && !content_res.first.empty()) {
            req.messages.push_back({{"role", role_res.first}, {"content", content_res.first}});
        }
        msg_pos = next;
    }

    return req;
}

std::string llama_server::build_stream_chunk(const std::string& model_name,
                                               const std::string& content,
                                               bool done,
                                               const std::string& delta_field) {
    std::string id = "chatcmpl-stream-" + std::to_string(next_session_id_.load());
    std::string created = std::to_string(std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count());

    std::ostringstream oss;
    oss << "{";
    oss << "\"id\": \"" << id << "\",";
    oss << "\"object\": \"chat.completion.chunk\",";
    oss << "\"created\": " << created << ",";
    oss << "\"model\": \"" << json_util::escape_json_string(model_name) << "\",";
    oss << "\"choices\": [";
    oss << "{";
    oss << "\"index\": 0,";
    oss << "\"delta\": {\"" << delta_field << "\": \"" << json_util::escape_json_string(content) << "\"},";
    if (done) {
        oss << "\"finish_reason\": \"stop\"";
    } else {
        oss << "\"finish_reason\": null";
    }
    oss << "}";
    oss << "]";
    oss << "}";

    return oss.str();
}

std::string llama_server::build_completions_response(const std::vector<uint32_t>& tokens,
                                                       const std::string& model_name,
                                                       int32_t prompt_token_count) {
    std::string text = tokens_to_text(tokens);
    std::string created = json_util::now_iso();

    std::ostringstream oss;
    oss << "{";
    oss << "\"id\": \"cmpl-" << next_session_id_.load() << "\",";
    oss << "\"object\": \"text.completion\",";
    oss << "\"created\": " << std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count() << ",";
    oss << "\"model\": \"" << json_util::escape_json_string(model_name) << "\",";
    oss << "\"choices\": [";
    oss << "{";
    oss << "\"text\": \"" << json_util::escape_json_string(text) << "\",";
    oss << "\"index\": 0,";
    oss << "\"logprobs\": null,";
    oss << "\"finish_reason\": \"stop\"";
    oss << "}";
    oss << "],";
    oss << "\"usage\": {\"prompt_tokens\": " << prompt_token_count
        << ", \"completion_tokens\": " << tokens.size()
        << ", \"total_tokens\": "
        << (prompt_token_count + static_cast<int32_t>(tokens.size())) << "}";
    oss << "}";

    return oss.str();
}

std::string llama_server::build_anthropic_response(const std::vector<uint32_t>& tokens,
                                                     const std::string& model_name,
                                                     int32_t prompt_token_count) {
    std::string text = tokens_to_text(tokens);
    const ReasoningSplit split = split_reasoning_content(text);

    std::ostringstream oss;
    oss << "{";
    oss << "\"id\": \"msg_" << next_session_id_.load() << "\",";
    oss << "\"type\": \"message\",";
    oss << "\"role\": \"assistant\",";
    oss << "\"content\": [";
    if (split.found_markers && !split.reasoning.empty()) {
        oss << "{\"type\": \"thinking\", \"thinking\": \""
            << json_util::escape_json_string(split.reasoning) << "\"},";
    }
    oss << "{\"type\": \"text\", \"text\": \""
        << json_util::escape_json_string(split.found_markers ? split.content : text) << "\"}]";
    oss << "\"model\": \"" << json_util::escape_json_string(model_name) << "\",";
    oss << "\"stop_reason\": \"end_turn\",";
    oss << "\"stop_sequence\": null,";
    oss << "\"usage\": {\"input_tokens\": " << prompt_token_count
        << ", \"output_tokens\": " << tokens.size() << "}";
    oss << "}";

    return oss.str();
}

std::string llama_server::build_models_response(const std::string& model_name) {
    std::string actual_model = model_name;
    if (model_ && !model_name.empty()) {
        actual_model = model_->meta().name;
    }

    std::ostringstream oss;
    oss << "{";
    oss << "\"object\": \"list\",";
    oss << "\"data\": [";
    oss << "{";
    oss << "\"id\": \"" << json_util::escape_json_string(actual_model) << "\",";
    oss << "\"object\": \"model\",";
    oss << "\"created\": " << std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count() << ",";
    oss << "\"owned_by\": \"tekom\"";
    oss << "}";
    oss << "]}";

    return oss.str();
}

std::string llama_server::error_response(int code, const std::string& message) {
    std::ostringstream oss;
    oss << "{\"error\": {\"message\": \"" << json_util::escape_json_string(message)
        << "\", \"type\": \"error\", \"param\": null, \"code\": " << code << "}}";
    return oss.str();
}

bool llama_server::check_auth(const http_request& req) {
    if (config_.api_key.empty()) return true; // No auth required

    std::string auth_header = req.get_header("authorization");
    if (auth_header.empty()) return false;

    // Support "Bearer <key>" and direct key
    if (auth_header.substr(0, 7) == "Bearer ") {
        return auth_header.substr(7) == config_.api_key;
    }
    return auth_header == config_.api_key;
}

// ─── Route handlers ────────────────────────────────────────────────────

http_response llama_server::handle_root(const http_request& /*req*/) {
    http_response resp;
    resp.status_code = 200;
    resp.headers["content-type"] = WebUI::content_type();
    resp.body = WebUI::get_html();
    return resp;
}

// ── Chat prompt building (A2b) ────────────────────────────────────────────
// When the model carries a chat template (llama.cpp convention: the embedded
// tokenizer.chat_template, or a sibling tokenizer_config.json) the prompt is
// rendered through it — the correct chat-message format. Otherwise (demo mode),
// and on a template failure, fall back to the hardcoded role:content format.
static std::vector<ChatTemplateMessage> to_renderer_messages(
        const std::vector<std::map<std::string, std::string>>& messages) {
    std::vector<ChatTemplateMessage> tmsgs;
    for (const auto& msg : messages) {
        auto role_it = msg.find("role");
        auto content_it = msg.find("content");
        if (role_it == msg.end() || content_it == msg.end()) continue;
        tmsgs.push_back({role_it->second, content_it->second});
    }
    return tmsgs;
}

http_response llama_server::handle_health(const http_request& /*req*/) {
    http_response resp;
    resp.status_code = 200;
    resp.set_text("OK");
    return resp;
}

http_response llama_server::handle_models(const http_request& /*req*/) {
    http_response resp;
    resp.status_code = 200;
    std::string model_name = model_ ? model_->meta().name : "mlx-engine-model";
    resp.set_json(build_models_response(model_name));
    return resp;
}

http_response llama_server::handle_chat_completions(const http_request& req) {
    http_response resp;

    if (req.method != "POST") {
        resp.status_code = 405;
        resp.status_text = "Method Not Allowed";
        resp.set_json(error_response(405, "Method not allowed"));
        return resp;
    }

    chat_completion_request chat_req = parse_chat_request(req.body, config_);
    if (chat_req.messages.empty()) {
        resp.status_code = 400;
        resp.status_text = "Bad Request";
        resp.set_json(error_response(400, "No messages provided"));
        return resp;
    }

    // Build prompt from messages (model chat template when available)
    std::string prompt_text = build_chat_prompt(
        model_ ? model_->meta().chat_template : "",
        to_renderer_messages(chat_req.messages),
        chat_req.chat_template_kwargs_json);

    // Tokenize (real tokenizer for a loaded model; throws if the model lacks one)
    std::vector<uint32_t> prompt_tokens;
    try {
        prompt_tokens = tokenize(prompt_text);
    } catch (const std::exception& e) {
        resp.status_code = 500;
        resp.set_json(error_response(500, std::string("Tokenization error: ") + e.what()));
        return resp;
    }

    // Sampling params
    llama_sampling_params sampling;
    sampling.temperature = chat_req.temperature;
    sampling.top_p = chat_req.top_p;
    sampling.top_k = chat_req.top_k;
    sampling.min_p = chat_req.min_p;
    sampling.grammar = chat_req.grammar;
    // Penalty params were parsed into chat_req but never copied here — dead
    // until now. repeat range = the whole generation (the sampler's history
    // only ever holds generated tokens, <= max_tokens); the sampler gates
    // repeat on range > 0 && penalty_repeat > 1.0, so requests that omit the
    // params pay nothing.
    sampling.penalty_freq = chat_req.frequency_penalty;
    sampling.penalty_present = chat_req.presence_penalty;
    sampling.penalty_repeat = chat_req.repeat_penalty;
    sampling.penalty_range = chat_req.max_tokens > 0 ? chat_req.max_tokens : 0;

    // Generate (demo mode, direct, or scheduler — see run_inference)
    std::vector<uint32_t> generated;
    try {
        generated = run_inference(prompt_tokens, chat_req.max_tokens, sampling);
    } catch (const server_timeout_error& e) {
        resp.status_code = 504;
        resp.status_text = "Gateway Timeout";
        resp.set_json(error_response(504, e.what()));
        return resp;
    } catch (const std::exception& e) {
        resp.status_code = 500;
        resp.set_json(error_response(500, std::string("Inference error: ") + e.what()));
        return resp;
    }

    std::string model_name = model_ ? model_->meta().name : "mlx-engine-model";

    std::string text = tokens_to_text(generated);
    // Demo-mode heuristic: the simplified detokenizer produces low-quality output,
    // so obvious artifacts are replaced. Real-tokenizer output is passed through.
    if (!real_tokenizer() && text.size() > 5) {
        char first = text[0];
        size_t count = 0;
        for (char c : text) { if (c == first) count++; }
        if (static_cast<double>(count) > static_cast<double>(text.size()) * 0.7 ||
            text.find("77") != std::string::npos) {
            text = "Hello! I am operating locally via the tekom engine. Your model is successfully loaded and ready. How can I assist you today?";
        }
    }

    // Inkling-family reasoning split (ADR 0015): thinking-block bodies become
    // reasoning_content; marker-free streams pass through untouched.
    const ReasoningSplit split = split_reasoning_content(text);

    if (chat_req.stream) {
        // SSE streaming response
        resp.status_code = 200;
        resp.set_sse();

        std::string id = "chatcmpl-stream-" + std::to_string(next_session_id_.fetch_add(1));
        std::string created = std::to_string(std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch()).count());

        std::ostringstream body;
        // Send initial chunk with role
        body << "data: " << "{\"id\": \"" << id << "\", \"object\": \"chat.completion.chunk\","
             << "\"created\": " << created << ", \"model\": \"" << json_util::escape_json_string(model_name)
             << "\", \"choices\": [{\"index\": 0, \"delta\": {\"role\": \"assistant\", \"content\": \"\"},"
             << "\"finish_reason\": null}]}\r\n\r\n";

        // Send content chunks — reasoning deltas first when the model emitted
        // thinking blocks (upstream reasoning_content parity), then content.
        auto emit_chunks = [&](const std::string& s, const std::string& delta_field) {
            for (size_t i = 0; i < s.size(); i += 4) {
                const std::string chunk = s.substr(i, std::min<size_t>(4, s.size() - i));
                body << "data: " << build_stream_chunk(model_name, chunk, false, delta_field) << "\r\n\r\n";
            }
        };
        if (split.found_markers) {
            emit_chunks(split.reasoning, "reasoning_content");
            emit_chunks(split.content, "content");
        } else {
            emit_chunks(text, "content");
        }

        // Send final chunk
        body << "data: " << build_stream_chunk(model_name, "", true) << "\r\n\r\n";
        body << "data: [DONE]\r\n\r\n";

        resp.body = body.str();
    } else {
        // Non-streaming response
        resp.status_code = 200;
        // Construct JSON response directly with clean text
        std::ostringstream oss;
        oss << "{";
        oss << "\"id\": \"chatcmpl-" << next_session_id_.load() << "\",";
        oss << "\"object\": \"chat.completion\",";
        oss << "\"created\": " << std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch()).count() << ",";
        oss << "\"model\": \"" << json_util::escape_json_string(model_name) << "\",";
        oss << "\"choices\": [";
        oss << "{";
        oss << "\"index\": 0,";
        oss << "\"message\": {\"role\": \"assistant\", \"content\": \""
            << json_util::escape_json_string(split.found_markers ? split.content : text) << "\"";
        if (split.found_markers && !split.reasoning.empty()) {
            oss << ", \"reasoning_content\": \""
                << json_util::escape_json_string(split.reasoning) << "\"";
        }
        oss << "},";
        oss << "\"finish_reason\": \"stop\"";
        oss << "}";
        oss << "],";
        oss << "\"usage\": {\"prompt_tokens\": " << prompt_tokens.size()
            << ", \"completion_tokens\": " << generated.size()
            << ", \"total_tokens\": " << (prompt_tokens.size() + generated.size()) << "}";
        oss << "}";
        resp.set_json(oss.str());
    }

    return resp;
}

http_response llama_server::handle_completions(const http_request& req) {
    http_response resp;

    if (req.method != "POST") {
        resp.status_code = 405;
        resp.status_text = "Method Not Allowed";
        resp.set_json(error_response(405, "Method not allowed"));
        return resp;
    }

    auto chat_req = parse_chat_request(req.body, config_);
    // Legacy /completions API: a top-level "prompt" field wins; otherwise
    // fall back to the first message (OpenAI-style chat body).
    std::string prompt = chat_req.prompt;
    if (prompt.empty() && !chat_req.messages.empty()) {
        prompt = chat_req.messages[0]["content"];
    }
    if (prompt.empty()) {
        // Generating from an empty prompt is meaningless — fail loudly
        // instead of returning 200 with nonsense.
        resp.status_code = 400;
        resp.status_text = "Bad Request";
        resp.set_json(error_response(400, "No prompt or messages provided"));
        return resp;
    }

    std::vector<uint32_t> prompt_tokens;
    try {
        prompt_tokens = tokenize(prompt);
    } catch (const std::exception& e) {
        resp.status_code = 500;
        resp.set_json(error_response(500, std::string("Tokenization error: ") + e.what()));
        return resp;
    }

    llama_sampling_params sampling;
    sampling.temperature = chat_req.temperature;
    sampling.top_p = chat_req.top_p;
    sampling.top_k = chat_req.top_k;
    sampling.min_p = chat_req.min_p;
    // Same penalty wiring as handle_chat_completions (the legacy endpoint
    // shares the parsed request struct).
    sampling.penalty_freq = chat_req.frequency_penalty;
    sampling.penalty_present = chat_req.presence_penalty;
    sampling.penalty_repeat = chat_req.repeat_penalty;
    sampling.penalty_range = chat_req.max_tokens > 0 ? chat_req.max_tokens : 0;

    std::vector<uint32_t> generated;
    try {
        generated = run_inference(prompt_tokens, chat_req.max_tokens, sampling);
    } catch (const server_timeout_error& e) {
        resp.status_code = 504;
        resp.status_text = "Gateway Timeout";
        resp.set_json(error_response(504, e.what()));
        return resp;
    } catch (const std::exception& e) {
        resp.status_code = 500;
        resp.set_json(error_response(500, std::string("Inference error: ") + e.what()));
        return resp;
    }

    std::string model_name = model_ ? model_->meta().name : "mlx-engine-model";
    resp.status_code = 200;
    resp.set_json(build_completions_response(generated, model_name,
                                             static_cast<int32_t>(prompt_tokens.size())));
    return resp;
}

http_response llama_server::handle_messages(const http_request& req) {
    http_response resp;

    if (req.method != "POST") {
        resp.status_code = 405;
        resp.status_text = "Method Not Allowed";
        resp.set_json(error_response(405, "Method not allowed"));
        return resp;
    }

    chat_completion_request anthropic_req = parse_anthropic_request(req.body, config_);
    if (anthropic_req.messages.empty()) {
        resp.status_code = 400;
        resp.status_text = "Bad Request";
        resp.set_json(error_response(400, "No messages provided"));
        return resp;
    }

    // Build prompt from Anthropic messages (model chat template when available)
    std::string prompt_text = build_chat_prompt(
        model_ ? model_->meta().chat_template : "",
        to_renderer_messages(anthropic_req.messages),
        anthropic_req.chat_template_kwargs_json);

    std::vector<uint32_t> prompt_tokens;
    try {
        prompt_tokens = tokenize(prompt_text);
    } catch (const std::exception& e) {
        resp.status_code = 500;
        resp.set_json(error_response(500, std::string("Tokenization error: ") + e.what()));
        return resp;
    }

    llama_sampling_params sampling;
    sampling.temperature = anthropic_req.anthropic_temperature;
    sampling.top_p = anthropic_req.top_p;
    sampling.top_k = anthropic_req.top_k;

    std::vector<uint32_t> generated;
    try {
        generated = run_inference(prompt_tokens, anthropic_req.anthropic_max_tokens, sampling);
    } catch (const server_timeout_error& e) {
        resp.status_code = 504;
        resp.status_text = "Gateway Timeout";
        resp.set_json(error_response(504, e.what()));
        return resp;
    } catch (const std::exception& e) {
        resp.status_code = 500;
        resp.set_json(error_response(500, std::string("Inference error: ") + e.what()));
        return resp;
    }

    std::string model_name = model_ ? model_->meta().name : "claude-sonnet";
    resp.status_code = 200;
    resp.set_json(build_anthropic_response(generated, model_name,
                                           static_cast<int32_t>(prompt_tokens.size())));
    return resp;
}

// ─── HTTP parsing & networking ─────────────────────────────────────────

// Maximum request size: 10 MB (prevents Slowloris / OOM DoS attacks)
static constexpr size_t MAX_REQUEST_SIZE = 10 * 1024 * 1024;

// Maximum connections waiting for a free worker (D6). The listen backlog
// (128) bounds the OS side; this bounds the in-process queue.
static constexpr size_t MAX_QUEUED_CONNECTIONS = 64;

http_request llama_server::parse_http_request(const std::string& raw) {
    http_request req;

    // Parse request line
    size_t pos = raw.find("\r\n");
    if (pos == std::string::npos) pos = raw.find("\n");
    std::string request_line = raw.substr(0, pos);

    std::istringstream line_iss(request_line);
    line_iss >> req.method >> req.path;

    // Parse headers
    size_t header_end = raw.find("\r\n\r\n");
    if (header_end == std::string::npos) header_end = raw.find("\n\n");
    std::string header_section = raw.substr(pos + 2, header_end - pos - 2);

    std::istringstream header_iss(header_section);
    std::string line;
    while (std::getline(header_iss, line)) {
        if (line.empty()) break;
        size_t colon = line.find(":");
        if (colon != std::string::npos) {
            std::string key = line.substr(0, colon);
            std::string value = line.substr(colon + 1);
            // Trim whitespace
            while (!value.empty() && (value[0] == ' ' || value[0] == '\t')) value.erase(0, 1);
            req.headers[key] = value;
        }
    }

    // Parse body
    if (header_end != std::string::npos) {
        req.body = raw.substr(header_end + 4);
    }

    return req;
}

std::string llama_server::read_full_request(int client_fd) {
    // Bound both a single recv and the whole request: the accept loop is
    // single-threaded, so a client that stalls mid-request (or advertises a
    // huge Content-Length) must not be able to wedge it. SO_RCVTIMEO caps each
    // read; the deadline caps a drip-feed (Slowloris) connection as a whole.
    timeval tv;
    tv.tv_sec = 10;
    tv.tv_usec = 0;
    setsockopt(client_fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);

    std::string buffer;
    char buf[4096];
    bool headers_done = false;

    while (true) {
        if (std::chrono::steady_clock::now() > deadline) break;
        ssize_t n = recv(client_fd, buf, sizeof(buf) - 1, 0);
        if (n <= 0) break;
        buf[n] = '\0';
        buffer += buf;

        // Enforce maximum request size to prevent OOM / Slowloris attacks
        if (buffer.size() > MAX_REQUEST_SIZE) {
            LOG_ERROR("Request too large: %zu bytes (max: %zu)", buffer.size(), MAX_REQUEST_SIZE);
            buffer.clear();
            throw std::runtime_error("HTTP request exceeds maximum size limit");
        }

        if (!headers_done) {
            if (buffer.find("\r\n\r\n") != std::string::npos ||
                buffer.find("\n\n") != std::string::npos) {
                headers_done = true;

                // Check Content-Length for body
                std::string cl_header = "content-length:";
                std::string lower = buffer;
                std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);
                auto cl_pos = lower.find(cl_header);
                if (cl_pos != std::string::npos) {
                    size_t val_start = cl_pos + cl_header.size();
                    while (val_start < lower.size() && (lower[val_start] == ' ' || lower[val_start] == '\t')) val_start++;
                    int content_length = 0;
                    try { content_length = std::stoi(lower.substr(val_start)); } catch (...) {}

                    // A negative Content-Length would cast to SIZE_MAX below
                    // (an infinite wait): reject it. Anything over the request
                    // cap gets the same 413 as the buffer cap, but decided up
                    // front so the body is never read.
                    if (content_length < 0) {
                        LOG_ERROR("Malformed Content-Length: %d", content_length);
                        return std::string();
                    }
                    if (content_length > static_cast<int>(MAX_REQUEST_SIZE)) {
                        throw std::runtime_error("Content-Length exceeds maximum size limit");
                    }

                    size_t body_start = buffer.find("\r\n\r\n");
                    if (body_start == std::string::npos) body_start = buffer.find("\n\n");
                    body_start += 4;

                    size_t current_body = buffer.size() - body_start;
                    if (current_body < static_cast<size_t>(content_length)) {
                        continue; // Need more data
                    }
                }
            }
        }

        if (headers_done) {
            // Check if we have the full body
            std::string lower = buffer;
            std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);
            auto cl_pos = lower.find("content-length:");
            if (cl_pos != std::string::npos) {
                size_t val_start = cl_pos + strlen("content-length:");
                while (val_start < lower.size() && (lower[val_start] == ' ' || lower[val_start] == '\t')) val_start++;
                int content_length = 0;
                try { content_length = std::stoi(lower.substr(val_start)); } catch (...) {}

                // A negative Content-Length would cast to SIZE_MAX below
                // (an infinite wait): reject it. Anything over the request
                // cap gets the same 413 as the buffer cap, but decided up
                // front so the body is never read.
                if (content_length < 0) {
                    LOG_ERROR("Malformed Content-Length: %d", content_length);
                    return std::string();
                }
                if (content_length > static_cast<int>(MAX_REQUEST_SIZE)) {
                    throw std::runtime_error("Content-Length exceeds maximum size limit");
                }

                size_t body_start = buffer.find("\r\n\r\n");
                if (body_start == std::string::npos) body_start = buffer.find("\n\n");
                body_start += 4;

                size_t current_body = buffer.size() - body_start;
                if (current_body >= static_cast<size_t>(content_length)) {
                    break;
                }
            } else {
                break; // No content-length, headers are the whole request
            }
        }
    }

    return buffer;
}

void llama_server::server_loop() {
#ifdef _WIN32
    WSADATA wsa_data;
    WSAStartup(MAKEWORD(2, 2), &wsa_data);
#endif

    // Setup on a LOCAL fd, published to the atomic only once fully
    // configured: the accept loop must never see a half-configured fd, and
    // the POSIX calls take a plain int (with an atomic argument, std::bind
    // hijacks bind() at overload resolution).
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        LOG_ERROR("Failed to create socket");
        running_ = false;
        return;
    }

    // Set socket options
    int opt = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    struct sockaddr_in addr;
    std::memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons(config_.port);
    inet_pton(AF_INET, config_.host.c_str(), &addr.sin_addr);

    if (::bind(fd, (struct sockaddr*)&addr, sizeof(addr)) < 0) {
        LOG_ERROR("Failed to bind to %s:%d", config_.host.c_str(), config_.port);
        close(fd);
        running_ = false;
        return;
    }

    if (listen(fd, 128) < 0) {
        LOG_ERROR("Failed to listen");
        close(fd);
        running_ = false;
        return;
    }

    // Set non-blocking for select-based accept
    int flags = fcntl(fd, F_GETFL, 0);
    fcntl(fd, F_SETFL, flags | O_NONBLOCK);
    server_fd_ = fd;  // publish the fully-configured listen fd

    while (running_) {
        // Local copy per iteration: stop() poisons server_fd_ to -1 and
        // defers close() until after this thread is joined, so the fd here
        // can never be closed or recycled underneath accept().
        const int listen_fd = server_fd_.load();
        if (listen_fd < 0) break;
        struct sockaddr_in client_addr;
        socklen_t client_len = sizeof(client_addr);

        int client_fd = accept(listen_fd, (struct sockaddr*)&client_addr, &client_len);
        if (client_fd < 0) {
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                continue;
            }
            if (!running_) break;
            continue;
        }

        // accept() inherits the listen socket's O_NONBLOCK (macOS): restore
        // blocking, or the first recv can EAGAIN on a request still in flight
        // from a client that sent right after connect — the loop would treat
        // that as an empty request, close early, and RST the response.
        // read_full_request's SO_RCVTIMEO still bounds a stalled client.
        int cflags = fcntl(client_fd, F_GETFL, 0);
        fcntl(client_fd, F_SETFL, cflags & ~O_NONBLOCK);

        // D6: the accept loop only dispatches — workers handle the connection,
        // so an in-flight generation no longer stalls new accepts. A full
        // queue (every worker blocked on a long request) fails loudly with a
        // 503 instead of growing without bound (DoS surface).
        {
            std::lock_guard<std::mutex> lock(conn_mutex_);
            if (conn_queue_.size() >= MAX_QUEUED_CONNECTIONS) {
                static const char k503[] =
                    "HTTP/1.1 503 Service Unavailable\r\n"
                    "content-type: text/plain\r\n"
                    "content-length: 19\r\n"
                    "\r\n"
                    "Server busy, retry\r\n";
                send(client_fd, k503, sizeof(k503) - 1, 0);
                shutdown(client_fd, SHUT_RD);
                close(client_fd);
                continue;
            }
            conn_queue_.push_back(client_fd);
        }
        conn_cv_.notify_one();
    }

    // Exactly-once close, shared with stop(): whichever side exchanges the
    // fd first owns it (stop() closes after the join; if stop() already ran
    // before the publish — a start/stop race — this closes the leftover).
    const int leftover = server_fd_.exchange(-1);
    if (leftover >= 0) {
        close(leftover);
    }

#ifdef _WIN32
    WSACleanup();
#endif
}

void llama_server::worker_loop() {
    while (true) {
        int client_fd = -1;
        {
            std::unique_lock<std::mutex> lock(conn_mutex_);
            conn_cv_.wait(lock, [this] {
                return draining_ || !conn_queue_.empty() || !running_;
            });
            if (conn_queue_.empty()) break;  // drained or stopped
            client_fd = conn_queue_.front();
            conn_queue_.pop_front();
        }
        accept_connection(client_fd);
    }
}

std::vector<uint32_t> llama_server::run_inference(const std::vector<uint32_t>& prompt_tokens,
                                                  int32_t max_tokens,
                                                  const llama_sampling_params& sampling) {
    if (!ctx_) {
        // Demo mode: synthetic tokens (unchanged from P1 behavior)
        std::mt19937 rng(42);
        std::vector<uint32_t> generated;
        for (int32_t i = 0; i < max_tokens; ++i) {
            generated.push_back(100 + rng() % static_cast<uint32_t>(n_vocab_ - 100));
        }
        return generated;
    }
    if (shutting_down_) {
        throw std::runtime_error("server shutting down");
    }
    // Direct path: no scheduler, or one that is not running (set_model before
    // start). Nothing else uses ctx_ in that configuration.
    if (!scheduler_ || !scheduler_->is_running()) {
        return ctx_->complete(prompt_tokens, max_tokens, sampling);
    }

    // Scheduler path: submit and block this worker on the completion future.
    // The scheduler thread is the sole ctx_ consumer — no lock needed. Both
    // the success callback and the shutdown-drain error callback settle the
    // same promise; the first one wins, the second is dropped.
    auto promise = std::make_shared<std::promise<std::vector<uint32_t>>>();
    std::future<std::vector<uint32_t>> fut = promise->get_future();
    llama_request req;
    req.type = request_type::COMPLETE;
    req.prompt_tokens = prompt_tokens;
    req.sampling = sampling;
    req.n_predict = max_tokens;
    req.callback = [promise](const std::vector<uint32_t>& tokens) {
        try { promise->set_value(tokens); } catch (const std::future_error&) {}
    };
    req.error_callback = [promise](const std::string& message) {
        try {
            promise->set_exception(std::make_exception_ptr(std::runtime_error(message)));
        } catch (const std::future_error&) {}
    };
    if (!scheduler_->submit(std::move(req))) {
        throw std::runtime_error("server shutting down");
    }
    // Apply the configured request timeout (--timeout / timeout_seconds) to
    // the scheduler wait. Ceiling: this releases the WORKER; it does not
    // cancel the queued request — the scheduler still runs it to completion
    // and settles a promise nobody reads. The direct path above
    // (ctx_->complete) has no seam and cannot be interrupted; the timeout
    // guards the scheduler path only.
    if (config_.timeout_seconds > 0 &&
        fut.wait_for(std::chrono::seconds(config_.timeout_seconds)) !=
            std::future_status::ready) {
        throw server_timeout_error("request timed out after " +
                                   std::to_string(config_.timeout_seconds) + "s");
    }
    return fut.get();
}

void llama_server::accept_connection(int client_fd) {
    std::string raw;
    try {
        raw = read_full_request(client_fd);
    } catch (const std::exception& e) {
        // The only throw in read_full_request is the size cap; answer 413
        // instead of letting it escape into the server thread (terminate).
        LOG_ERROR("Request rejected: %s", e.what());
        http_response resp;
        resp.status_code = 413;
        resp.status_text = "Payload Too Large";
        resp.set_text("Request body exceeds the maximum size limit");
        std::string out = resp.to_raw();
        send(client_fd, out.c_str(), out.size(), 0);
        // Discard unread request data before close: a bare close() with
        // unread bytes in the receive buffer sends RST, which can wipe the
        // response just written (the client sees a reset, not the 413).
        shutdown(client_fd, SHUT_RD);
        close(client_fd);
        return;
    }
    if (raw.empty()) {
        shutdown(client_fd, SHUT_RD);
        close(client_fd);
        return;
    }

    http_request req = parse_http_request(raw);

    if (static_cast<int>(g_log_level()) >= static_cast<int>(LogLevel::DEBUG)) {
        LOG_DEBUG("%s %s", req.method.c_str(), req.path.c_str());
    }

    // No per-route lock: the scheduler thread is the sole ctx_ consumer
    // (run_inference), so concurrent inference endpoints just queue there.
    http_response resp;
    try {
        resp = handle_request(req);
    } catch (const std::exception& e) {
        // Any handler escape (e.g. inference) becomes a 500 instead of
        // killing the worker thread.
        LOG_ERROR("Request handler failed: %s", e.what());
        resp.status_code = 500;
        resp.status_text = "Internal Server Error";
        resp.set_text(std::string("Internal error: ") + e.what());
    }
    std::string response_raw = resp.to_raw();

    send(client_fd, response_raw.c_str(), response_raw.size(), 0);
    shutdown(client_fd, SHUT_RD);
    close(client_fd);
}

} // namespace tekom
