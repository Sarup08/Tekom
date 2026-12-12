// Coverage:
//   server/server.cpp | POST trust-boundary gate (malformed JSON, non-object
//   body, mistyped/missing message fields -> 400), /v1/completions
//   prompt-or-messages requirement, valid-request passthrough (demo mode).
// Run: ctest --output-on-failure
#include "tekom/server/server.h"

#include <iostream>
#include <string>

#include "tekom/test/test_common.h"

using namespace tekom;

static http_response post(llama_server& server, const std::string& path,
                          const std::string& body) {
    http_request req;
    req.method = "POST";
    req.path = path;
    req.body = body;
    return server.handle_request(req);
}

// --- Group: well-formedness + shape gate ---

TEST(malformed_json_body_rejected) {
    llama_server server(llama_server::server_config{});
    auto resp = post(server, "/v1/chat/completions", R"({"messages": [)");
    CHECK(resp.status_code == 400);
}

TEST(non_object_body_rejected) {
    llama_server server(llama_server::server_config{});
    // Well-formed JSON, wrong shape: a top-level array is not a request.
    auto resp = post(server, "/v1/chat/completions", R"([{"role":"user"}])");
    CHECK(resp.status_code == 400);
}

TEST(non_string_message_content_rejected) {
    llama_server server(llama_server::server_config{});
    // The lenient string-search extraction runs wild here: the numeric
    // content's find-quote lands on the NEXT message's quote and accepts
    // garbage, so this body used to answer 200 with a corrupted prompt.
    auto resp = post(server, "/v1/chat/completions",
                     R"({"messages":[{"role":"user","content":123},{"role":"user","content":"hi"}]})");
    CHECK(resp.status_code == 400);
}

TEST(message_missing_content_rejected) {
    llama_server server(llama_server::server_config{});
    auto resp = post(server, "/v1/chat/completions",
                     R"({"messages":[{"role":"user"}]})");
    CHECK(resp.status_code == 400);
}

TEST(messages_not_array_rejected) {
    llama_server server(llama_server::server_config{});
    auto resp = post(server, "/v1/chat/completions",
                     R"({"messages":"hello"})");
    CHECK(resp.status_code == 400);
}

TEST(anthropic_route_gated_too) {
    llama_server server(llama_server::server_config{});
    auto resp = post(server, "/v1/messages",
                     R"({"messages":[{"role":"user","content":42}]})");
    CHECK(resp.status_code == 400);
}

// --- Group: valid requests still pass the gate ---

TEST(valid_chat_request_accepted) {
    llama_server server(llama_server::server_config{});
    auto resp = post(server, "/v1/chat/completions",
                     R"({"messages":[{"role":"user","content":"hello"}],"max_tokens":3})");
    CHECK(resp.status_code == 200);
}

TEST(valid_anthropic_request_accepted) {
    llama_server server(llama_server::server_config{});
    auto resp = post(server, "/v1/messages",
                     R"({"messages":[{"role":"user","content":"hello"}],"max_tokens":3})");
    CHECK(resp.status_code == 200);
}

// --- Group: /v1/completions prompt-or-messages requirement ---

TEST(completions_requires_prompt_or_messages) {
    llama_server server(llama_server::server_config{});
    // Used to answer 200 generating from an empty prompt.
    auto resp = post(server, "/v1/completions", R"({"max_tokens":5})");
    CHECK(resp.status_code == 400);
}

TEST(completions_prompt_accepted) {
    llama_server server(llama_server::server_config{});
    auto resp = post(server, "/v1/completions",
                     R"({"prompt":"hello","max_tokens":3})");
    CHECK(resp.status_code == 200);
}

TEST_MAIN();