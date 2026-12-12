// Coverage:
//   D6 server concurrency — the accept loop must not be a serialization point:
//   - /health responds (fast) while another connection is stalled mid-request
//     (pre-D6: the single accept thread blocked in read_full_request, so no
//     other connection was even accepted until the stall timed out)
//   - two concurrent chat completions both succeed
//   - streaming SSE deltas reconstruct the full text (emit-loop losslessness)
//   - stop() drains the worker pool and the server can be restarted
//   - usage reports real prompt token counts (completions/anthropic were fake)
// Run: ctest --output-on-failure
#include "tekom/server/server.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <string>
#include <thread>

#include "tekom/test/test_common.h"

using namespace tekom;
using namespace std::chrono;

namespace {

constexpr int kTestPort = 18765;
constexpr const char* kHost = "127.0.0.1";

struct http_result {
    int status = 0;
    std::string body;
    bool ok = false;
};

int tcp_connect(int port) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (inet_pton(AF_INET, kHost, &addr.sin_addr) != 1) { close(fd); return -1; }
    if (connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        close(fd);
        return -1;
    }
    return fd;
}

bool send_all(int fd, const std::string& data) {
    size_t off = 0;
    while (off < data.size()) {
        ssize_t n = send(fd, data.data() + off, data.size() - off, 0);
        if (n <= 0) return false;
        off += static_cast<size_t>(n);
    }
    return true;
}

// Full HTTP round trip: send `raw`, read headers + content-length body.
// 5 s receive timeout so a regression (stuck accept loop) fails the test
// instead of hanging ctest.
http_result http_roundtrip(int port, const std::string& raw) {
    http_result r;
    int fd = tcp_connect(port);
    if (fd < 0) return r;
    timeval tv{5, 0};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    if (!send_all(fd, raw)) { close(fd); return r; }

    std::string buf;
    char chunk[4096];
    size_t header_end = std::string::npos;
    while (header_end == std::string::npos) {
        ssize_t n = recv(fd, chunk, sizeof(chunk), 0);
        if (n <= 0) { close(fd); return r; }
        buf.append(chunk, static_cast<size_t>(n));
        header_end = buf.find("\r\n\r\n");
    }
    auto sp = buf.find(' ');
    if (sp == std::string::npos) { close(fd); return r; }
    r.status = std::stoi(buf.substr(sp + 1, 3));

    std::string lower = buf;
    std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);
    size_t body_len = 0;
    auto cl = lower.find("content-length:");
    if (cl != std::string::npos) {
        auto v = cl + std::string("content-length:").size();
        while (v < lower.size() && lower[v] == ' ') ++v;
        body_len = std::stoul(lower.substr(v));
    }
    const size_t body_start = header_end + 4;
    while (buf.size() - body_start < body_len) {
        ssize_t n = recv(fd, chunk, sizeof(chunk), 0);
        if (n <= 0) break;
        buf.append(chunk, static_cast<size_t>(n));
    }
    r.body = buf.substr(body_start, body_len);
    r.ok = true;
    close(fd);
    return r;
}

http_result http_get(int port, const std::string& path) {
    return http_roundtrip(port, "GET " + path + " HTTP/1.1\r\nHost: " + std::string(kHost) + "\r\n\r\n");
}

// Poll /health until the accept loop is listening (start_async is async).
bool wait_listening(int port, int tries = 60) {
    for (int i = 0; i < tries; ++i) {
        auto r = http_get(port, "/health");
        if (r.ok && r.status == 200) return true;
        std::this_thread::sleep_for(milliseconds(50));
    }
    return false;
}

std::string completion_body(int max_tokens) {
    std::string body =
        "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":" +
        std::to_string(max_tokens) + ",\"stream\":false}";
    return "POST /v1/chat/completions HTTP/1.1\r\n"
           "Host: " + std::string(kHost) + "\r\n"
           "content-type: application/json\r\n"
           "content-length: " + std::to_string(body.size()) + "\r\n"
           "\r\n" + body;
}

std::string stream_body(int max_tokens) {
    std::string body =
        "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":" +
        std::to_string(max_tokens) + ",\"stream\":true}";
    return "POST /v1/chat/completions HTTP/1.1\r\n"
           "Host: " + std::string(kHost) + "\r\n"
           "content-type: application/json\r\n"
           "content-length: " + std::to_string(body.size()) + "\r\n"
           "\r\n" + body;
}

// Extract the JSON string value of the first `"key": "` occurrence at or
// after `from`, keeping backslash escapes as-is (both response sides escape
// identically, so escaped forms compare equal byte for byte). On success
// *cursor is set past the closing quote.
bool next_json_string(const std::string& s, const std::string& key,
                      size_t from, size_t* cursor, std::string& out) {
    const std::string pat = "\"" + key + "\": \"";
    size_t p = s.find(pat, from);
    if (p == std::string::npos) return false;
    p += pat.size();
    std::string val;
    for (size_t i = p; i < s.size(); ++i) {
        char c = s[i];
        if (c == '\\' && i + 1 < s.size()) {
            val += c;
            val += s[i + 1];
            ++i;
            continue;
        }
        if (c == '"') {
            out = val;
            *cursor = i + 1;
            return true;
        }
        val += c;
    }
    return false;
}

// POST a JSON body to an endpoint; full HTTP round trip.
http_result http_post(int port, const std::string& path, const std::string& body) {
    return http_roundtrip(port,
        "POST " + path + " HTTP/1.1\r\n"
        "Host: " + std::string(kHost) + "\r\n"
        "content-type: application/json\r\n"
        "content-length: " + std::to_string(body.size()) + "\r\n"
        "\r\n" + body);
}

// Integer value of `"key": N` (usage fields are plain ints); -1 when absent.
int extract_int_field(const std::string& s, const std::string& key) {
    const std::string pat = "\"" + key + "\": ";
    size_t p = s.find(pat);
    if (p == std::string::npos) return -1;
    return std::stoi(s.substr(p + pat.size()));
}

}  // namespace

TEST(health_not_blocked_by_stalled_request) {
    llama_server::server_config cfg;
    cfg.port = kTestPort;
    llama_server server(cfg);
    server.start_async();
    CHECK(wait_listening(kTestPort));

    // Connection A sends an INCOMPLETE request (no header-terminating CRLF
    // CRLF): its worker blocks in read_full_request (bounded by SO_RCVTIMEO).
    int stalled = tcp_connect(kTestPort);
    CHECK(stalled >= 0);
    CHECK(send_all(stalled, "GET / HTTP/1.1\r\nHost: " + std::string(kHost) + "\r\n"));
    std::this_thread::sleep_for(milliseconds(100));  // let A's worker reach recv()

    // While A is stuck, /health must still be answered promptly by another
    // worker. Pre-D6 the accept loop itself was blocked on A, so this hung
    // until A's 10 s receive timeout.
    auto t0 = steady_clock::now();
    auto r = http_get(kTestPort, "/health");
    auto ms = duration_cast<milliseconds>(steady_clock::now() - t0).count();
    close(stalled);

    CHECK(r.ok);
    CHECK(r.status == 200);
    CHECK(ms < 2000);

    server.stop();
}

TEST(concurrent_completions_both_succeed) {
    llama_server::server_config cfg;
    cfg.port = kTestPort;
    llama_server server(cfg);
    server.start_async();
    CHECK(wait_listening(kTestPort));

    // Two simultaneous completions (demo mode: synthetic logits, but the real
    // HTTP path). Both must complete with a valid chat.completion body.
    http_result r1, r2;
    std::thread t1([&] { r1 = http_roundtrip(kTestPort, completion_body(8)); });
    std::thread t2([&] { r2 = http_roundtrip(kTestPort, completion_body(8)); });
    t1.join();
    t2.join();

    CHECK(r1.ok);
    CHECK(r1.status == 200);
    CHECK(r1.body.find("chat.completion") != std::string::npos);
    CHECK(r2.ok);
    CHECK(r2.status == 200);
    CHECK(r2.body.find("chat.completion") != std::string::npos);

    server.stop();
}

TEST(server_restart_after_stop) {
    llama_server::server_config cfg;
    cfg.port = kTestPort;
    llama_server server(cfg);
    server.start_async();
    CHECK(wait_listening(kTestPort));
    CHECK(http_get(kTestPort, "/health").status == 200);

    server.stop();
    // Restart: workers and the accept loop come back (draining_ must reset).
    server.start_async();
    CHECK(wait_listening(kTestPort));
    CHECK(http_get(kTestPort, "/health").status == 200);

    server.stop();  // dtor stops again — must be a no-op, not a hang
}

// The streaming emit loop chunks the response text 4 characters at a time;
// a stride typo there (`++i += 4` advances 5) silently dropped every 5th
// character of every streamed response — deterministic garble that no
// non-streaming test and no memory checker can see. Demo-mode generation is
// deterministic (rng seeded 42 per request), so the streamed deltas must
// reconstruct exactly the text the non-streaming response returns.
TEST(streaming_deltas_match_nonstreaming_text) {
    llama_server::server_config cfg;
    cfg.port = kTestPort;
    llama_server server(cfg);
    server.start_async();
    CHECK(wait_listening(kTestPort));

    auto plain = http_roundtrip(kTestPort, completion_body(8));
    auto stream = http_roundtrip(kTestPort, stream_body(8));
    CHECK(plain.ok);
    CHECK(plain.status == 200);
    CHECK(stream.ok);
    CHECK(stream.status == 200);

    std::string expected;
    size_t cur = 0;
    CHECK(next_json_string(plain.body, "content", 0, &cur, expected));
    CHECK(!expected.empty());

    std::string got;
    cur = 0;
    while (true) {
        std::string v;
        size_t nxt = 0;
        if (!next_json_string(stream.body, "content", cur, &nxt, v)) break;
        got += v;
        cur = nxt;
    }
    CHECK(got == expected);

    server.stop();
}

// usage must report REAL prompt token counts. They were fake: the completions
// builder hardcoded prompt_tokens=1 and the Anthropic builder input_tokens=1
// (the live chat handler already reported real sizes — its assertion here is
// a regression pin). Demo mode tokenizes by whitespace split, so the
// completions count is exact; chat/anthropic prompts may pick up rendering
// scaffolding, hence >=.
TEST(usage_reports_real_prompt_token_counts) {
    llama_server::server_config cfg;
    cfg.port = kTestPort;
    llama_server server(cfg);
    server.start_async();
    CHECK(wait_listening(kTestPort));

    auto chat = http_post(kTestPort, "/v1/chat/completions",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"hello there again friend\"}],"
        "\"max_tokens\":4,\"stream\":false}");
    CHECK(chat.ok);
    CHECK(chat.status == 200);
    CHECK(extract_int_field(chat.body, "prompt_tokens") >= 4);

    // (identifier note: bare `compl` is rejected by Apple clang 21's C++
    // frontend — a toolchain quirk, not C++ — hence `completion`.)
    auto completion = http_post(kTestPort, "/v1/completions",
        "{\"prompt\":\"one two three\",\"max_tokens\":4}");
    CHECK(completion.ok);
    CHECK(completion.status == 200);
    CHECK(extract_int_field(completion.body, "prompt_tokens") == 3);

    auto anth = http_post(kTestPort, "/v1/messages",
        "{\"model\":\"test\",\"messages\":[{\"role\":\"user\",\"content\":\"alpha beta gamma\"}],"
        "\"max_tokens\":4}");
    CHECK(anth.ok);
    CHECK(anth.status == 200);
    CHECK(extract_int_field(anth.body, "input_tokens") >= 3);

    server.stop();
}

TEST_MAIN()
