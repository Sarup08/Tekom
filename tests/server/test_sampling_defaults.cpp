// Coverage:
//   The CLI sampling flags (--temp/--top-k/--top-p/--min-p/
//   --repeat-penalty) are SERVER DEFAULTS: they fill in whenever a request
//   omits the corresponding JSON field, and request-level values override
//   them (llama-server semantics — the help text documents each flag as
//   "Default ..."). The parse functions are the seam: demo-mode generation
//   ignores sampling (fixed rng), so default resolution is verified here.
//   Also pins the documented default numbers (0.8/40/0.95/0.05/1.1) that
//   --help and specs/plans/LLAMA_CPP_FLAGS_PLAN.md advertise, the Anthropic
//   route's top_p/top_k extraction (previously never parsed — the handler
//   silently used struct defaults), and the Anthropic path's clamps.
// Run: ctest --output-on-failure
#include "tekom/server/server.h"

#include "tekom/test/test_common.h"

using namespace tekom;

namespace {

// A config distinguishable from every documented default, so "came from the
// config" can never be confused with "came from a hardcoded default".
llama_server::server_config make_config() {
    llama_server::server_config cfg;
    cfg.temperature = 0.3f;
    cfg.top_k = 7;
    cfg.top_p = 0.6f;
    cfg.min_p = 0.02f;
    cfg.repeat_penalty = 1.3f;
    return cfg;
}

constexpr const char* kChatBare =
    "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":4}";

}  // namespace

TEST(cli_defaults_apply_when_request_omits_fields) {
    auto cfg = make_config();
    auto req = llama_server::parse_chat_request(kChatBare, cfg);
    EXPECT_EQ(req.temperature, cfg.temperature);
    EXPECT_EQ(req.top_k, cfg.top_k);
    EXPECT_EQ(req.top_p, cfg.top_p);
    EXPECT_EQ(req.min_p, cfg.min_p);
    EXPECT_EQ(req.repeat_penalty, cfg.repeat_penalty);
}

TEST(request_fields_override_cli_defaults) {
    auto cfg = make_config();
    auto req = llama_server::parse_chat_request(
        "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],"
        "\"temperature\":0.9,\"top_k\":5,\"top_p\":0.8,\"min_p\":0.01,"
        "\"repetition_penalty\":1.05,\"max_tokens\":4}",
        cfg);
    EXPECT_EQ(req.temperature, 0.9f);
    EXPECT_EQ(req.top_k, 5);
    EXPECT_EQ(req.top_p, 0.8f);
    EXPECT_EQ(req.min_p, 0.01f);
    EXPECT_EQ(req.repeat_penalty, 1.05f);
}

TEST(default_config_matches_documented_cli_defaults) {
    // --help and the flags spec advertise 0.8 / 40 / 0.95 / 0.05 / 1.1 —
    // server_config's own defaults must stay that set (the parse fns used
    // to hardcode 0.7 / 1.0, matching nothing).
    auto req = llama_server::parse_chat_request(kChatBare, llama_server::server_config{});
    EXPECT_EQ(req.temperature, 0.8f);
    EXPECT_EQ(req.top_k, 40);
    EXPECT_EQ(req.top_p, 0.95f);
    EXPECT_EQ(req.min_p, 0.05f);
    EXPECT_EQ(req.repeat_penalty, 1.1f);
}

TEST(anthropic_defaults_and_override) {
    auto cfg = make_config();
    auto bare = llama_server::parse_anthropic_request(
        "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],"
        "\"max_tokens\":4}",
        cfg);
    EXPECT_EQ(bare.anthropic_temperature, cfg.temperature);
    EXPECT_EQ(bare.temperature, cfg.temperature);
    EXPECT_EQ(bare.top_p, cfg.top_p);
    EXPECT_EQ(bare.top_k, cfg.top_k);

    auto explicit_req = llama_server::parse_anthropic_request(
        "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],"
        "\"temperature\":1.2,\"top_p\":0.5,\"top_k\":10,\"max_tokens\":4}",
        cfg);
    EXPECT_EQ(explicit_req.anthropic_temperature, 1.2f);
    EXPECT_EQ(explicit_req.top_p, 0.5f);
    EXPECT_EQ(explicit_req.top_k, 10);
}

TEST(anthropic_out_of_range_values_clamped) {
    // Same clamps as the chat path (temperature [0,2], top_p [0,1],
    // top_k [1,1000], max_tokens [1,4096]) — the Anthropic route
    // previously clamped nothing.
    auto cfg = llama_server::server_config{};
    auto req = llama_server::parse_anthropic_request(
        "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],"
        "\"temperature\":9,\"top_p\":5,\"top_k\":99999,\"max_tokens\":4}",
        cfg);
    EXPECT_EQ(req.anthropic_temperature, 2.0f);
    EXPECT_EQ(req.top_p, 1.0f);
    EXPECT_EQ(req.top_k, 1000);

    auto big = llama_server::parse_anthropic_request(
        "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":99999}",
        cfg);
    EXPECT_EQ(big.anthropic_max_tokens, 4096);
    EXPECT_EQ(big.max_tokens, 4096);

    auto tiny = llama_server::parse_anthropic_request(
        "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":0}",
        cfg);
    EXPECT_EQ(tiny.anthropic_max_tokens, 1);
}

TEST_MAIN()