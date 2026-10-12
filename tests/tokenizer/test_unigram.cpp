// Unigram tokenizer encode/decode, longest-match, unknown fallback, constructor errors.
//
// Coverage:
//   - valid input:   unigram encode + decode round-trip
//   - invalid input: (n/a — inputs are well-formed strings)
//   - edge/corner:   empty input; unknown char -> UNK; longest-match tokenization
//   - error path:    empty pieces / empty token string / duplicate token / duplicate ID throw
//
// Run: ctest --output-on-failure

#include "tekom/test/test_common.h"
#include "tekom/tokenizer/unigram_tokenizer.h"

#include <vector>

using namespace tekom;

// --- Group: encode/decode ---

TEST(unigram_basic_encode) {
    std::vector<SentencePiece> pieces = {
        {"h", 0}, {"he", 1}, {"hel", 2}, {"hello", 3},
        {" ", 4},
        {"w", 5}, {"wo", 6}, {"wor", 7}, {"world", 8}
    };

    UnigramTokenizer tokenizer(pieces);
    CHECK(tokenizer.type() == "unigram");

    auto tokens = tokenizer.encode("hello world");
    CHECK(tokens.size() == 3);
    CHECK(tokens[0] == 3);
    CHECK(tokens[1] == 4);
    CHECK(tokens[2] == 8);

    std::string decoded = tokenizer.decode(tokens);
    CHECK(decoded == "hello world");
}

TEST(unigram_longest_match) {
    std::vector<SentencePiece> pieces = {
        {"a", 10}, {"ab", 11}, {"abc", 12}, {"abcd", 13}
    };

    UnigramTokenizer tokenizer(pieces, 99);

    auto tokens = tokenizer.encode("abcd");
    CHECK(tokens.size() == 1);
    CHECK(tokens[0] == 13);

    tokens = tokenizer.encode("abcde");
    CHECK(tokens.size() == 2);
    CHECK(tokens[0] == 13);
    CHECK(tokens[1] == 99);
}

TEST(unigram_unknown_fallback) {
    std::vector<SentencePiece> pieces = {
        {"a", 10}, {"b", 11}, {"c", 12}
    };

    UnigramTokenizer tokenizer(pieces, 99);

    auto tokens = tokenizer.encode("abc");
    CHECK(tokens.size() == 3);
    CHECK(tokens[0] == 10);
    CHECK(tokens[1] == 11);
    CHECK(tokens[2] == 12);

    tokens = tokenizer.encode("abd");
    CHECK(tokens.size() == 3);
    CHECK(tokens[0] == 10);
    CHECK(tokens[1] == 11);
    CHECK(tokens[2] == 99);
}

TEST(unigram_empty_input) {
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

TEST(unigram_empty_pieces_throws) {
    std::vector<SentencePiece> pieces;
    EXPECT_THROW(UnigramTokenizer tokenizer(pieces), std::runtime_error);
}

TEST(unigram_empty_token_throws) {
    std::vector<SentencePiece> pieces = {{"", 0}};
    EXPECT_THROW(UnigramTokenizer tokenizer(pieces), std::runtime_error);
}

TEST(unigram_duplicate_token_throws) {
    std::vector<SentencePiece> pieces = {{"a", 0}, {"a", 1}};
    EXPECT_THROW(UnigramTokenizer tokenizer(pieces), std::runtime_error);
}

TEST(unigram_duplicate_id_throws) {
    std::vector<SentencePiece> pieces = {{"a", 0}, {"b", 0}};
    EXPECT_THROW(UnigramTokenizer tokenizer(pieces), std::runtime_error);
}

TEST_MAIN()
