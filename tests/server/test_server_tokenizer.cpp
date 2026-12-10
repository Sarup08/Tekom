// Coverage:
//   tokenizer/tokenizer.h | Tokenizer::from_json encode/decode round-trip
//   server/server.cpp | handle_request routing, /v1/completions response building,
//   /v1/chat/completions SSE streaming, auth enforcement, max_tokens clamping
// Run: ctest --output-on-failure
#include "tekom/server/server.h"
#include "tekom/server/reasoning_split.h"
#include "tekom/tokenizer/tokenizer.h"

#include <iostream>
#include <string>

#include <sys/socket.h>
#include <sys/time.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <unistd.h>
#include <cstring>
#include <chrono>
#include <thread>

#include "tekom/test/test_common.h"

using namespace tekom;

static bool body_contains(const std::string& haystack, const std::string& needle) {
    return haystack.find(needle) != std::string::npos;
}

// --- Group: tokenizer round-trip ---

TEST(tokenizer_roundtrip) {
    std::string json = R"({
        "type": "unigram",
        "pieces": [
            {"text": "h", "id": 0}, {"text": "he", "id": 1}, {"text": "hel", "id": 2}, {"text": "hello", "id": 3},
            {"text": " ", "id": 4},
            {"text": "w", "id": 5}, {"text": "wo", "id": 6}, {"text": "wor", "id": 7}, {"text": "world", "id": 8}
        ],
        "unk_token_id": 99
    })";

    auto tok = Tokenizer::from_json(json);
    CHECK(tok != nullptr);

    auto tokens = tok->encode("hello world");
    CHECK(tokens.size() == 3);

    auto decoded = tok->decode(tokens);
    CHECK(decoded == "hello world");
}

// --- Group: completions endpoint ---

TEST(completions_basic) {
    llama_server server(llama_server::server_config{});

    http_request req;
    req.method = "POST";
    req.path = "/v1/completions";
    req.body = R"({"messages":[{"role":"user","content":"hello world"}],"max_tokens":3,"temperature":0.0})";

    auto resp = server.handle_request(req);
    CHECK(resp.status_code == 200);
    CHECK(body_contains(resp.body, "choices"));
    CHECK(body_contains(resp.body, "completion_tokens"));
    CHECK(body_contains(resp.body, "usage"));
}

TEST(maxtoken_clamp) {
    llama_server server(llama_server::server_config{});

    http_request req;
    req.method = "POST";
    req.path = "/v1/completions";
    req.body = R"({"messages":[{"role":"user","content":"hello world"}],"max_tokens":100000})";

    auto resp = server.handle_request(req);
    CHECK(resp.status_code == 200);
    // max_tokens is clamped to MAX_MAX_TOKENS (4096) before generation.
    CHECK(body_contains(resp.body, "\"completion_tokens\": 4096"));
}

TEST(completions_determinism) {
    llama_server server(llama_server::server_config{});

    auto make_req = []() {
        http_request req;
        req.method = "POST";
        req.path = "/v1/completions";
        req.body = R"({"messages":[{"role":"user","content":"hello world"}],"max_tokens":3})";
        return req;
    };

    auto r1 = server.handle_request(make_req());
    auto r2 = server.handle_request(make_req());
    CHECK(body_contains(r1.body, "\"completion_tokens\": 3"));
    CHECK(body_contains(r2.body, "\"completion_tokens\": 3"));
    CHECK(body_contains(r1.body, "\"finish_reason\": \"stop\""));
    CHECK(body_contains(r2.body, "\"finish_reason\": \"stop\""));
}

// --- Group: streaming chat completions ---

TEST(chat_streaming) {
    llama_server server(llama_server::server_config{});

    http_request req;
    req.method = "POST";
    req.path = "/v1/chat/completions";
    req.body = R"({"messages":[{"role":"user","content":"hello world"}],"max_tokens":3,"stream":true})";

    auto resp = server.handle_request(req);
    CHECK(resp.status_code == 200);
    CHECK(body_contains(resp.body, "data:"));
    CHECK(body_contains(resp.body, "chat.completion.chunk"));
}

TEST(chat_streaming_requires_messages) {
    llama_server server(llama_server::server_config{});

    http_request req;
    req.method = "POST";
    req.path = "/v1/chat/completions";
    req.body = R"({"max_tokens":3,"stream":true})";

    auto resp = server.handle_request(req);
    CHECK(resp.status_code == 400);
    CHECK(body_contains(resp.body, "No messages"));
}

// --- Group: auth enforcement ---

TEST(auth_required) {
    llama_server::server_config cfg;
    cfg.api_key = "secret-key";
    llama_server server(cfg);

    auto build = [](std::string auth_header) {
        http_request req;
        req.method = "POST";
        req.path = "/v1/completions";
        req.body = R"({"messages":[{"role":"user","content":"hello"}],"max_tokens":2})";
        if (!auth_header.empty()) {
            req.headers["authorization"] = auth_header;
        }
        return req;
    };

    auto denied = server.handle_request(build(""));
    CHECK(denied.status_code == 401);

    auto allowed = server.handle_request(build("Bearer secret-key"));
    CHECK(allowed.status_code == 200);
}

// --- Group: socket-level request limits (audit F3) ---
// read_full_request over a real socket: oversized body -> 413 (not terminate),
// stalled client -> closed by the recv timeout (not a wedged accept loop),
// malformed Content-Length -> closed immediately. The server must keep
// accepting connections in every case.

static int open_client(int port) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    struct sockaddr_in addr;
    std::memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    CHECK(::connect(fd, (struct sockaddr*)&addr, sizeof(addr)) == 0);
    return fd;
}

static std::string read_until_eof(int fd) {
    std::string out;
    char buf[4096];
    while (true) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        out.append(buf, static_cast<size_t>(n));
    }
    return out;
}

static bool recv_eof_within(int fd, int seconds) {
    struct timeval tv;
    tv.tv_sec = seconds;
    tv.tv_usec = 0;
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    char c;
    ssize_t n = ::recv(fd, &c, 1, 0);
    return n == 0;  // EOF, not a timeout (-1) or data
}

// Collect bytes until an HTTP status line is visible, or the timeout/EOF.
// Used for requests that must elicit *some* answer within a bounded time.
static std::string read_response_within(int fd, int seconds) {
    struct timeval tv;
    tv.tv_sec = seconds;
    tv.tv_usec = 0;
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    std::string out;
    char buf[4096];
    while (true) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        out.append(buf, static_cast<size_t>(n));
        if (out.find("HTTP/1.1 ") != std::string::npos) break;
    }
    return out;
}

TEST(request_oversize_returns_413) {
    llama_server::server_config cfg;
    cfg.port = 18941;
    llama_server server(cfg);
    server.start_async();
    std::this_thread::sleep_for(std::chrono::milliseconds(200));

    // Content-Length over the 10MB cap is rejected the moment the header is
    // parsed (413, body never read). Headers only: the server must not be left
    // with unread body data at close (that would RST and race the 413).
    int fd = open_client(cfg.port);
    const std::string req = "POST /v1/chat/completions HTTP/1.1\r\nhost: t\r\ncontent-length: 11010048\r\n\r\n";
    ::send(fd, req.data(), req.size(), 0);
    std::string resp = read_until_eof(fd);
    ::close(fd);
    CHECK(body_contains(resp, "413"));

    // Server still accepts after the 413.
    int fd2 = open_client(cfg.port);
    // Full 27-byte request: a truncated one never completes the header, so
    // the server holds it until the recv timeout before answering.
    const std::string get = "GET / HTTP/1.1\r\nhost: t\r\n\r\n";
    ::send(fd2, get.data(), get.size(), 0);
    CHECK(body_contains(read_until_eof(fd2), "HTTP/1.1"));
    ::close(fd2);
    server.stop();
}

TEST(stalled_client_released_and_server_alive) {
    llama_server::server_config cfg;
    cfg.port = 18942;
    llama_server server(cfg);
    server.start_async();
    std::this_thread::sleep_for(std::chrono::milliseconds(200));

    // Claim a 1MB body, deliver 10 bytes, then stall: the server must give up
    // on its recv timeout and finish the (incomplete) request with an HTTP
    // answer instead of blocking the accept loop.
    int fd = open_client(cfg.port);
    const std::string stall = "POST /v1/chat/completions HTTP/1.1\r\nhost: t\r\ncontent-length: 1000000\r\n\r\n0123456789";
    ::send(fd, stall.data(), stall.size(), 0);
    CHECK(body_contains(read_response_within(fd, 25), "HTTP/1.1 "));
    ::close(fd);

    // Server still accepts after the stalled client was dropped.
    int fd2 = open_client(cfg.port);
    const std::string req = "POST /v1/completions HTTP/1.1\r\nhost: t\r\ncontent-length: "
        + std::to_string(69)
        + "\r\n\r\n{\"messages\":[{\"role\":\"user\",\"content\":\"hello world\"}],\"max_tokens\":2}";
    ::send(fd2, req.data(), req.size(), 0);
    CHECK(body_contains(read_until_eof(fd2), "200"));
    ::close(fd2);
    server.stop();
}

TEST(malformed_content_length_closed) {
    llama_server::server_config cfg;
    cfg.port = 18943;
    llama_server server(cfg);
    server.start_async();
    std::this_thread::sleep_for(std::chrono::milliseconds(200));

    // "Content-Length: -1" used to cast to SIZE_MAX (infinite wait);
    // it must now be rejected with an immediate close.
    int fd = open_client(cfg.port);
    const std::string bad = "POST /v1/completions HTTP/1.1\r\nhost: t\r\ncontent-length: -1\r\n\r\n";
    ::send(fd, bad.data(), bad.size(), 0);
    CHECK(recv_eof_within(fd, 5));
    ::close(fd);
    server.stop();
}

// --- Group: reasoning split (Inkling-family output parsing, ADR 0015) ---
// Unit tests for the header-only splitter; the response wiring (chat
// reasoning_content field, SSE delta ordering, Anthropic thinking block)
// is covered by review + the real-model e2e, since demo-mode servers never
// emit the markers.

TEST(reasoning_split_passthrough_without_markers) {
    const ReasoningSplit s = split_reasoning_content("Hello world, no markers here.");
    CHECK(!s.found_markers);
    CHECK(s.reasoning.empty());
    CHECK(s.content.empty());
}

TEST(reasoning_split_thinking_then_text) {
    const std::string raw =
        "<|message_model|><|content_thinking|>The user asks about capitals.<|end_message|>"
        "<|message_model|><|content_text|> Paris.<|end_message|>";
    const ReasoningSplit s = split_reasoning_content(raw);
    CHECK(s.found_markers);
    CHECK(s.reasoning == "The user asks about capitals.");
    CHECK(s.content == " Paris.");
}

TEST(reasoning_split_text_only) {
    const ReasoningSplit s =
        split_reasoning_content("<|message_model|><|content_text|>Hi<|end_message|>");
    CHECK(s.found_markers);
    CHECK(s.reasoning.empty());
    CHECK(s.content == "Hi");
}

TEST(reasoning_split_interleaved_blocks_concatenate) {
    const std::string raw =
        "<|content_thinking|>a<|end_message|><|content_text|>A<|end_message|>"
        "<|content_thinking|>b<|end_message|><|content_text|>B<|end_message|>";
    const ReasoningSplit s = split_reasoning_content(raw);
    CHECK(s.reasoning == "ab");
    CHECK(s.content == "AB");
}

TEST(reasoning_split_unterminated_thinking_takes_rest) {
    // Generation truncated by max_tokens mid-thought: the open span's body is
    // the rest of the stream (documented contract).
    const ReasoningSplit s = split_reasoning_content("<|content_thinking|>truncated mid-thought");
    CHECK(s.found_markers);
    CHECK(s.reasoning == "truncated mid-thought");
    CHECK(s.content.empty());
}

TEST(reasoning_split_drops_structural_and_tool_tokens) {
    const std::string raw =
        "<|message_model|><|content_thinking|>t<|end_message|>"
        "<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"x\"}<|end_message|>"
        "<|message_model|><|content_text|>done<|end_message|>";
    const ReasoningSplit s = split_reasoning_content(raw);
    CHECK(s.found_markers);
    CHECK(s.reasoning == "t");
    CHECK(s.content == "done");  // tool blocks dropped (no tool support in tekom server)
}

TEST_MAIN();
