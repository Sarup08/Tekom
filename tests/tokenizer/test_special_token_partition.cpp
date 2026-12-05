// A2a — special-token partition in the GGUF tokenizer path.
//
// llama.cpp keeps control-marked special tokens atomic pre-BPE
// (tokenizer_st_partition): the chat-template's <|im_start|> must NOT split
// into plain BPE tokens. This pins the fix: GGUF metadata (token_type attribute
// array + id keys) declares special ids; from_gguf marks them atomic.
//
// Run: ctest --output-on-failure -R tokenizer_test_special_token_partition

#include "tekom/tokenizer/tokenizer.h"
#include "tekom/test/test_common.h"

#include <cstdint>
#include <string>
#include <vector>

using namespace tekom;

namespace {

// Mini GGUF-style byte-BPE vocab used by the cases below: <s>=0, im_start=1,
// im_end=2, hello=3, Ġworld=4 (U+0120 is the byte-level char for space).
std::string hello_piece() { return "hello"; }

Tokenizer::GgufTokenizerData mini_data(std::vector<int32_t> token_type = {}) {
    Tokenizer::GgufTokenizerData d;
    d.model = "llama";
    d.pre = "llama-bpe";
    d.tokens = {"<s>", "<|im_start|>", "<|im_end|>", hello_piece(), "Ġworld"};
    d.merges = {};
    d.bos_id = 0;
    d.eos_id = -1;      // llama default (2) out of range -> absent
    d.unk_id = -1;      // llama default (0) is in range; keep it out of the
                       // partition below to isolate the typed/id keys
    if (!token_type.empty()) d.token_type = std::move(token_type);
    return d;
}

// 1. token_type array: CONTROL-marked tokens partition atomically, NORMAL tokens
//    do not.
TEST(gguf_control_type_partition_atomic) {
    // im_end must be declared CONTROL: the engine marks metadata-declared
    // special ids only (upstream parity) — per-model defaults no longer
    // make undeclared ids atomic.
    auto d = mini_data({3 /*CONTROL*/, 3, 3, 1, 1});  // im_start/im_end CONTROL
    auto t = Tokenizer::from_gguf(d);
    REQUIRE(t != nullptr);

    const auto ids = t->encode("<|im_start|>hello world<|im_end|>");
    // BOS (add_bos preset default) + im_start + hello + Ġworld + im_end.
    REQUIRE(ids.size() == 5);
    CHECK(ids[0] == 0u);    // BOS — the core prepends it (add_bos preset)
    CHECK(ids[1] == 1u);    // <|im_start|> atomic, NOT split
    CHECK(ids[2] == 3u);    // hello
    CHECK(ids[3] == 4u);    // " world" -> Ġworld
    CHECK(ids[4] == 2u);    // <|im_end|> atomic
}

// 2. Metadata-id keys alone (no token_type): bos partitions atomically too.
TEST(gguf_id_key_partition_without_token_type) {
    auto d = mini_data();  // no token_type
    d.special_ids = {1};   // eot-style key: im_start is controlled via id
    auto t = Tokenizer::from_gguf(d);
    REQUIRE(t != nullptr);

    const auto ids = t->encode("<|im_start|>hello");
    CHECK(ids[1] == 1u);   // im_start atomic via the metadata-id list
    CHECK(ids[2] == 3u);    // hello
    // bos id 0 comes from the metadata bos_id (0): it partitions as a special
    // token, but add_bos prepends 0 as well (llama.cpp emits both — the
    // duplicate-BOS case it warns about). The point is that "<s>" never splits.
    const auto ids_s = t->encode("<s>hello");
    // 1 BOS (core) + 1 partition-matched BOS id + hello
    CHECK(ids_s.size() == 3u);
    CHECK(ids_s[1] == 0u);
    CHECK(ids_s[2] == 3u);
}

// 3. NORMAL-typed tokens are left to the pre-tokenizer (byte-level vocab path).
TEST(gguf_normal_tokens_not_partitioned) {
    auto d = mini_data({3, 3, 1, 1, 1});   // im_start/im_end CONTROL, rest NORMAL
    auto t = Tokenizer::from_gguf(d);
    REQUIRE(t != nullptr);

    const auto ids = t->encode("hello");
    CHECK(ids.size() == 2u);   // BOS + hello
    CHECK(ids[1] == 3u);
}

// 4. decode(skip_special_tokens=true) drops the partitioned special, keeping
//    the normal text.
TEST(gguf_special_partition_decode_skip) {
    auto d = mini_data({3, 3, 1, 1, 1});
    auto t = Tokenizer::from_gguf(d);
    REQUIRE(t != nullptr);

    const auto ids = t->encode("<|im_start|>hello world");
    const std::string pruned = t->decode(ids, true);
    CHECK(pruned == "hello world");
    // And the non-skip decode keeps the specials.
    const std::string full = t->decode(ids, false);
    CHECK(full.find("<|im_start|>") != std::string::npos);
    CHECK(full.find("hello world") != std::string::npos);
}

// 5. Out-of-range special ids are ignored (same contract as bos/eos).
TEST(gguf_special_id_out_of_range_ignored) {
    auto d = mini_data();
    d.special_ids = {999, 3};   // 999 out of range, 3 = hello (NORMAL!)
    auto t = Tokenizer::from_gguf(d);
    REQUIRE(t != nullptr);
    const auto ids = t->encode("hello");   // unchanged
    CHECK(ids.size() == 2u);
    CHECK(ids[1] == 3u);
}

// 6. Regression — the per-model DEFAULT bos/eos ids must NOT be marked
//    special. gpt2 defaults bos/eos to 11; in modern vocabs id 11 is an
//    ordinary byte-level piece (",") — marking it atomic split every comma
//    out of its BPE chunk (qwen4 oracle parity: upstream merged "`," into
//    one token, tekom emitted "`" + atomic ","). Upstream builds its atomic
//    cache from the token_type attributes alone; metadata-DECLARED ids still
//    get marked (cases 1-5 cover those paths).
TEST(gguf_default_special_ids_not_atomic) {
    Tokenizer::GgufTokenizerData d;
    d.model = "gpt2";
    d.pre = "qwen4";  // regex preset chunks "x`," as ["x", "`,"]
    // index 11 = "," — the gpt2 default bos/eos id. 1 = "`", 12 = "`,".
    d.tokens = {"x", "`", "t2", "t3", "t4", "t5", "t6", "t7", "t8", "t9",
                "t10", ",", "`,"};
    d.merges = {"` ,"};  // ("`", ",") — the merge the bug prevented
    d.bos_id = -1;       // metadata absent -> default 11 applies, must not mark
    d.eos_id = -1;
    d.unk_id = -1;
    auto t = Tokenizer::from_gguf(d);
    REQUIRE(t != nullptr);

    // "x`," -> chunks ["x", "`,"] -> merge "`"+"," -> id 12. With the bug,
    // the atomic "," (id 11 = default bos) split it into [0, 1, 11].
    const auto ids = t->encode("x`,");
    CHECK(ids.size() == 2u);
    CHECK(ids[0] == 0u);   // "x"
    CHECK(ids[1] == 12u);  // "`," merged — not "," split out
    CHECK(t->decode(ids) == "x`,");
}

}  // namespace

TEST_MAIN()
