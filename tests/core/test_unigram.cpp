// Coverage:
//   unigram_tokenizer.h | UnigramTokenizer, SentencePiece | encode/decode + constructor validation
// Run: ctest --output-on-failure
#include "tekom/tokenizer/unigram_tokenizer.h"
#include <iostream>
#include "tekom/test/test_common.h"

using namespace tekom;

// --- Group: encode/decode ---

TEST(basic_encode) {
    std::vector<SentencePiece> pieces = {
        {"h", 0}, {"he", 1}, {"hel", 2}, {"hello", 3},
        {" ", 4},
        {"w", 5}, {"wo", 6}, {"wor", 7}, {"world", 8}
    };

    UnigramTokenizer tokenizer(pieces);

    CHECK(tokenizer.type() == "unigram");

    auto tokens = tokenizer.encode("hello world");
    CHECK(tokens.size() == 3); // hello, space, world
    CHECK(tokens[0] == 3); // hello
    CHECK(tokens[1] == 4); // space
    CHECK(tokens[2] == 8); // world

    std::string decoded = tokenizer.decode(tokens);
    CHECK(decoded == "hello world");
}

TEST(longest_match) {
    std::vector<SentencePiece> pieces = {
        {"a", 10}, {"ab", 11}, {"abc", 12}, {"abcd", 13}
    };

    UnigramTokenizer tokenizer(pieces, 99); // unk_token_id = 99

    auto tokens = tokenizer.encode("abcd");
    CHECK(tokens.size() == 1);
    CHECK(tokens[0] == 13);

    tokens = tokenizer.encode("abcde");
    CHECK(tokens.size() == 2);
    CHECK(tokens[0] == 13); // abcd (longest match)
    CHECK(tokens[1] == 99); // e -> unk
}

TEST(unknown_fallback) {
    std::vector<SentencePiece> pieces = {
        {"a", 10}, {"b", 11}, {"c", 12}
    };

    UnigramTokenizer tokenizer(pieces, 99);

    auto tokens = tokenizer.encode("abc");
    CHECK(tokens.size() == 3);
    CHECK(tokens[0] == 10); // a
    CHECK(tokens[1] == 11); // b
    CHECK(tokens[2] == 12); // c

    tokens = tokenizer.encode("abd");
    CHECK(tokens.size() == 3);
    CHECK(tokens[0] == 10); // a
    CHECK(tokens[1] == 11); // b
    CHECK(tokens[2] == 99); // d -> unk
}

TEST(empty_input) {
    std::vector<SentencePiece> pieces = {
        {"a", 0}
    };

    UnigramTokenizer tokenizer(pieces);

    auto tokens = tokenizer.encode("");
    CHECK(tokens.empty());

    std::string decoded = tokenizer.decode(tokens);
    CHECK(decoded == "");
}

// --- Group: constructor errors ---

TEST(constructor_errors) {
    EXPECT_THROW(( { std::vector<SentencePiece> pieces; UnigramTokenizer tokenizer(pieces); } ), std::runtime_error);
    EXPECT_THROW(( { std::vector<SentencePiece> pieces = {{"", 0}}; UnigramTokenizer tokenizer(pieces); } ), std::runtime_error);
    EXPECT_THROW(( { std::vector<SentencePiece> pieces = {{"a", 0}, {"a", 1}}; UnigramTokenizer tokenizer(pieces); } ), std::runtime_error);
    EXPECT_THROW(( { std::vector<SentencePiece> pieces = {{"a", 0}, {"b", 0}}; UnigramTokenizer tokenizer(pieces); } ), std::runtime_error);
}

TEST_MAIN();
