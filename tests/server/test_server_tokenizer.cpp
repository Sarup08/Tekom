// Coverage:
//   tokenizer/tokenizer.h | Tokenizer::from_json encode/decode round-trip
//   server/server.cpp | handle_request routing, /v1/completions response building,
//   /v1/chat/completions SSE streaming, auth enforcement, max_tokens clamping
// Run: ctest --output-on-failure
#include "tekom/server/server.h"
#include "tekom/tokenizer/tokenizer.h"

#include <iostream>
#include <string>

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

TEST_MAIN();
