// Coverage:
//   tokenizer.h | Tokenizer | from_json/from_file dispatch + BPE/WordPiece/Unigram encode-decode
// Run: ctest --output-on-failure
#include "tekom/tokenizer/tokenizer.h"
#include <iostream>
#include <fstream>
#include <sstream>
#include "tekom/test/test_common.h"

using namespace tekom;

// --- Group: from_json dispatch ---

TEST(bpe_from_json) {
    std::string json = R"({
        "type": "bpe",
        "vocab": {
            "h": 0, "e": 1, "l": 2, "o": 3,
            "he": 4, "el": 5, "ll": 6, "lo": 7,
            "hel": 8, "ell": 9, "llo": 10, "hello": 11,
            "Ġ": 12,
            "w": 13, "wo": 14, "wor": 15, "Ġworld": 16
        },
        "merges": [
            ["l", "l"],
            ["he", "l"],
            ["hel", "lo"]
        ],
        "unk_token_id": 99
    })";

    auto tokenizer = Tokenizer::from_json(json);
    CHECK(tokenizer != nullptr);
    CHECK(tokenizer->type() == "bpe");

    auto tokens = tokenizer->encode("hello world");
    std::cout << "  BPE tokens: ";
    for (auto t : tokens) std::cout << t << " ";
    std::cout << std::endl;
    CHECK(!tokens.empty());

    std::string decoded = tokenizer->decode(tokens);
    std::cout << "  BPE decoded: '" << decoded << "'" << std::endl;
    CHECK(decoded == "hello world");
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
    std::cout << "  WordPiece tokens: ";
    for (auto t : tokens) std::cout << t << " ";
    std::cout << std::endl;
    CHECK(tokens.size() == 3); // un, ##play, ##able

    std::string decoded = tokenizer->decode(tokens);
    std::cout << "  WordPiece decoded: '" << decoded << "'" << std::endl;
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
    std::cout << "  Unigram tokens: ";
    for (auto t : tokens) std::cout << t << " ";
    std::cout << std::endl;
    CHECK(tokens.size() == 3); // hello, space, world

    std::string decoded = tokenizer->decode(tokens);
    std::cout << "  Unigram decoded: '" << decoded << "'" << std::endl;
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

    std::string filepath = "/tmp/test_tokenizer_core.json";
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

    auto tokens = tokenizer->encode("ab");
    std::cout << "  BOS/EOS tokens: ";
    for (auto t : tokens) std::cout << t << " ";
    std::cout << std::endl;
    CHECK(tokens.size() == 4); // BOS, a, b, EOS
    CHECK(tokens[0] == 100); // BOS
    CHECK(tokens[1] == 0);   // a
    CHECK(tokens[2] == 1);   // b
    CHECK(tokens[3] == 101); // EOS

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

// --- Group: error handling ---

TEST(invalid_json) {
    EXPECT_THROW(Tokenizer::from_json("{invalid json}"), std::runtime_error);
}

TEST(unknown_type) {
    EXPECT_THROW(Tokenizer::from_json(R"({"type": "unknown_type", "vocab": {}})"), std::runtime_error);
}

TEST_MAIN();
