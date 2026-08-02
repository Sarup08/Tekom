#include "mlx_engine/tokenizer/unigram_tokenizer.h"
#include <iostream>
#include <cassert>

using namespace mlx_engine;

void test_basic_encode() {
    std::vector<SentencePiece> pieces = {
        {"h", 0}, {"he", 1}, {"hel", 2}, {"hello", 3},
        {" ", 4},
        {"w", 5}, {"wo", 6}, {"wor", 7}, {"world", 8}
    };

    UnigramTokenizer tokenizer(pieces);

    assert(tokenizer.type() == "unigram");

    // Test basic encoding
    auto tokens = tokenizer.encode("hello world");
    assert(tokens.size() == 3); // hello, space, world
    assert(tokens[0] == 3); // hello
    assert(tokens[1] == 4); // space
    assert(tokens[2] == 8); // world

    // Test decode
    std::string decoded = tokenizer.decode(tokens);
    assert(decoded == "hello world");
}

void test_longest_match() {
    std::vector<SentencePiece> pieces = {
        {"a", 10}, {"ab", 11}, {"abc", 12}, {"abcd", 13}
    };

    UnigramTokenizer tokenizer(pieces, 99); // unk_token_id = 99

    // "abcd" should match the longest prefix "abcd"
    auto tokens = tokenizer.encode("abcd");
    assert(tokens.size() == 1);
    assert(tokens[0] == 13);

    // "abcde" should match "abcd" (longest) and then "e" should be unknown
    tokens = tokenizer.encode("abcde");
    assert(tokens.size() == 2);
    assert(tokens[0] == 13); // abcd (longest match)
    assert(tokens[1] == 99); // e -> unk
}

void test_unknown_fallback() {
    std::vector<SentencePiece> pieces = {
        {"a", 10}, {"b", 11}, {"c", 12}
    };

    UnigramTokenizer tokenizer(pieces, 99); // unk_token_id = 99

    // "abc" should match all three
    auto tokens = tokenizer.encode("abc");
    assert(tokens.size() == 3);
    assert(tokens[0] == 10); // a
    assert(tokens[1] == 11); // b
    assert(tokens[2] == 12); // c

    // "abd" should match "a", then "b", then "d" should be unknown
    tokens = tokenizer.encode("abd");
    assert(tokens.size() == 3);
    assert(tokens[0] == 10); // a
    assert(tokens[1] == 11); // b
    assert(tokens[2] == 99); // d -> unk
}

void test_empty_input() {
    std::vector<SentencePiece> pieces = {
        {"a", 0}
    };

    UnigramTokenizer tokenizer(pieces);

    auto tokens = tokenizer.encode("");
    assert(tokens.empty());

    std::string decoded = tokenizer.decode(tokens);
    assert(decoded == "");
}

void test_constructor_errors() {
    // Empty pieces should throw
    try {
        std::vector<SentencePiece> pieces;
        UnigramTokenizer tokenizer(pieces);
        assert(false && "Should have thrown");
    } catch (const std::runtime_error& e) {
        // Expected
    }

    // Empty token string should throw
    try {
        std::vector<SentencePiece> pieces = {{"", 0}};
        UnigramTokenizer tokenizer(pieces);
        assert(false && "Should have thrown");
    } catch (const std::runtime_error& e) {
        // Expected
    }

    // Duplicate token string should throw
    try {
        std::vector<SentencePiece> pieces = {{"a", 0}, {"a", 1}};
        UnigramTokenizer tokenizer(pieces);
        assert(false && "Should have thrown");
    } catch (const std::runtime_error& e) {
        // Expected
    }

    // Duplicate ID should throw
    try {
        std::vector<SentencePiece> pieces = {{"a", 0}, {"b", 0}};
        UnigramTokenizer tokenizer(pieces);
        assert(false && "Should have thrown");
    } catch (const std::runtime_error& e) {
        // Expected
    }
}

int main() {
    std::cout << "Running unigram tokenizer tests..." << std::endl;

    test_basic_encode();
    std::cout << "  ✓ Basic encode/decode" << std::endl;

    test_longest_match();
    std::cout << "  ✓ Longest match" << std::endl;

    test_unknown_fallback();
    std::cout << "  ✓ Unknown fallback" << std::endl;

    test_empty_input();
    std::cout << "  ✓ Empty input" << std::endl;

    test_constructor_errors();
    std::cout << "  ✓ Constructor errors" << std::endl;

    std::cout << "All tests passed!" << std::endl;
    return 0;
}
