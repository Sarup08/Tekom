// BPE/WordPiece/Unigram tokenizer from_json/from_file round-trip and error paths.
//
// Coverage:
//   - valid input:   BPE/WordPiece/Unigram parse + encode + decode round-trip
//   - invalid input: malformed JSON throws runtime_error
//   - edge/corner:   missing optional fields fall back to defaults
//   - error path:    unknown type throws; decode strips BOS/EOS
//
// Run: ctest --output-on-failure

#include "tekom/test/test_common.h"
#include "tekom/tokenizer/tokenizer.h"

#include <iostream>
#include <fstream>

using namespace tekom;

// --- Group: from_json ---

TEST(bpe_from_json) {
    // Byte-level BPE (GPT-2 byte fallback): the LLAMA3 pretokenizer splits
    // "hello wold" into "hello", " ", "wold". Each piece is byte-encoded
    // (ASCII is identity, space -> U+0120 "\u0120") before the vocab fast
    // path or the merge loop.
    std::string json = R"({
        "type": "bpe",
        "vocab": {
            "hello": 0,
            "\u0120": 1,
            "w": 2, "o": 3, "l": 4, "d": 5,
            "wol": 6, "wold": 20
        },
        "merges": [
            ["w", "o"],
            ["wo", "l"],
            ["wol", "d"]
        ],
        "unk_token_id": 99
    })";

    auto tokenizer = Tokenizer::from_json(json);
    CHECK(tokenizer != nullptr);
    CHECK(tokenizer->type() == "bpe");

    auto tokens = tokenizer->encode("hello wold");
    // "hello" is a whole-word vocab hit; " " is the byte-encoded space
    // token; "wold" is not in the vocab and is built by merges.
    CHECK(tokens.size() == 3);
    CHECK(tokens[0] == 0);
    CHECK(tokens[1] == 1);
    CHECK(tokens[2] == 20);

    std::string decoded = tokenizer->decode(tokens);
    CHECK(decoded == "hello wold");
}

TEST(wordpiece_from_json) {
    std::string json = R"({
        "type": "wordpiece",
        "vocab": {
            "un": 0, "##able": 1, "##play": 2,
            "hello": 3, "world": 4,
            "[UNK]": 99
        },
        "unk_token_id": 99,
        "continuation_marker": "##"
    })";

    auto tokenizer = Tokenizer::from_json(json);
    CHECK(tokenizer != nullptr);
    CHECK(tokenizer->type() == "wordpiece");

    auto tokens = tokenizer->encode("unplayable");
    CHECK(tokens.size() == 3);

    std::string decoded = tokenizer->decode(tokens);
    CHECK(decoded == "unplayable");
}

TEST(unigram_from_json) {
    std::string json = R"({
        "type": "unigram",
        "pieces": [
            {"text": "h", "id": 0}, {"text": "he", "id": 1}, {"text": "hel", "id": 2}, {"text": "hello", "id": 3},
            {"text": " ", "id": 4},
            {"text": "w", "id": 5}, {"text": "wo", "id": 6}, {"text": "wor", "id": 7}, {"text": "world", "id": 8}
        ],
        "unk_token_id": 99
    })";

    auto tokenizer = Tokenizer::from_json(json);
    CHECK(tokenizer != nullptr);
    CHECK(tokenizer->type() == "unigram");

    auto tokens = tokenizer->encode("hello world");
    CHECK(tokens.size() == 3);

    std::string decoded = tokenizer->decode(tokens);
    CHECK(decoded == "hello world");
}

TEST(from_file) {
    std::string json = R"({
        "type": "unigram",
        "pieces": [
            {"text": "a", "id": 0}, {"text": "b", "id": 1}, {"text": "c", "id": 2}
        ],
        "unk_token_id": 99
    })";

    std::string filepath = "/tmp/test_tokenizer.json";
    {
        std::ofstream file(filepath);
        file << json;
    }

    auto tokenizer = Tokenizer::from_file(filepath);
    CHECK(tokenizer != nullptr);
    CHECK(tokenizer->type() == "unigram");

    auto tokens = tokenizer->encode("abc");
    CHECK(tokens.size() == 3);
    CHECK(tokens[0] == 0);
    CHECK(tokens[1] == 1);
    CHECK(tokens[2] == 2);

    std::remove(filepath.c_str());
}

TEST(bos_eos) {
    std::string json = R"({
        "type": "unigram",
        "pieces": [
            {"text": "a", "id": 0}, {"text": "b", "id": 1}
        ],
        "unk_token_id": 99,
        "bos_token_id": 100,
        "eos_token_id": 101,
        "add_eos": true
    })";

    auto tokenizer = Tokenizer::from_json(json);
    CHECK(tokenizer != nullptr);

    auto tokens = tokenizer->encode("ab");
    CHECK(tokens.size() == 4);
    CHECK(tokens[0] == 100);
    CHECK(tokens[1] == 0);
    CHECK(tokens[2] == 1);
    CHECK(tokens[3] == 101);

    std::string decoded = tokenizer->decode(tokens);
    CHECK(decoded == "ab");
}

TEST(missing_fields_fallback) {
    std::string json = R"({
        "type": "unigram",
        "pieces": [
            {"text": "x", "id": 0}
        ]
    })";

    auto tokenizer = Tokenizer::from_json(json);
    CHECK(tokenizer != nullptr);

    auto tokens = tokenizer->encode("x");
    CHECK(tokens.size() == 1);
    CHECK(tokens[0] == 0);
}

// --- Group: error paths ---

TEST(invalid_json) {
    EXPECT_THROW(Tokenizer::from_json("{invalid json}"), std::runtime_error);
}

TEST(unknown_type) {
    EXPECT_THROW(Tokenizer::from_json(R"({"type": "unknown_type","vocab": {}})"),
                 std::runtime_error);
}

TEST_MAIN()
