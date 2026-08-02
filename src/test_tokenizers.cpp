#include "mlx_engine/tokenizer/bpe_tokenizer.h"
#include "mlx_engine/tokenizer/wordpiece_tokenizer.h"
#include <iostream>
#include <cassert>
#include <memory>

using namespace mlx_engine;

void test_bpe_chars_to_bytes() {
    // Test printable ASCII
    assert(BPETokenizer::chars_to_bytes("Hello") == "Hello");

    // Test non-printable
    std::string bytes = BPETokenizer::chars_to_bytes(std::string("\x01\x02", 2));
    assert(bytes == "<1><2>");

    // Test roundtrip
    std::string original = "Hello\x01World";
    std::string encoded = BPETokenizer::chars_to_bytes(original);
    std::string decoded = BPETokenizer::bytes_to_chars(encoded);
    assert(decoded == original);
}

void test_bpe_tokenizer() {
    // Create a simple vocabulary
    std::unordered_map<std::string, uint32_t> vocab = {
        {"h", 0}, {"e", 1}, {"l", 2}, {"o", 3},
        {"he", 4}, {"el", 5}, {"ll", 6}, {"lo", 7},
        {"hel", 8}, {"ell", 9}, {"llo", 10}, {"hello", 11}
    };

    // Create merge rules (priority order: highest first)
    std::vector<std::pair<std::string, std::string>> merges = {
        {"l", "l"},  // ll -> ll (priority 0)
        {"he", "l"}, // hel -> hel (priority 1)
        {"hel", "lo"} // hello -> hello (priority 2)
    };

    BPETokenizer bpe(vocab, merges);

    assert(bpe.type() == "bpe");

    // Test encode (simplified - just checks that it returns something)
    auto tokens = bpe.encode("hello");
    assert(!tokens.empty());

    // Test decode
    std::string decoded = bpe.decode(tokens);
    assert(!decoded.empty());
}

void test_wordpiece_tokenizer() {
    // Create a simple vocabulary
    std::unordered_map<std::string, uint32_t> vocab = {
        {"un", 0}, {"##able", 1}, {"##ability", 2},
        {"##play", 3}, {"##ing", 4},
        {"hello", 5},
        {"[UNK]", 6}
    };

    WordPieceTokenizer wp(vocab, 6, "##");

    assert(wp.type() == "wordpiece");

    // Test encode
    auto tokens = wp.encode("unplayable");
    assert(tokens.size() == 3); // un, ##play, ##able
    assert(tokens[0] == 0);    // un
    assert(tokens[1] == 3);    // ##play
    assert(tokens[2] == 1);    // ##able

    // Test decode (using the "unplayable" tokens)
    std::string decoded = wp.decode(tokens);
    assert(decoded == "unplayable");

    // Test encode with unknown word
    auto unk_tokens = wp.encode("xyz");
    assert(unk_tokens.size() == 3); // [UNK], [UNK], [UNK]
    assert(unk_tokens[0] == 6);
    assert(unk_tokens[1] == 6);
    assert(unk_tokens[2] == 6);
}

void test_wordpiece_longest_match() {
    // Test that longest match is preferred
    std::unordered_map<std::string, uint32_t> vocab = {
        {"a", 0}, {"ab", 1}, {"abc", 2}, {"abcd", 3}
    };

    WordPieceTokenizer wp(vocab, 99); // 99 = UNK

    auto tokens = wp.encode("abcd");
    assert(tokens.size() == 1);
    assert(tokens[0] == 3); // abcd (longest match)

    // Test with partial match
    tokens = wp.encode("abce");
    assert(tokens.size() == 2);
    assert(tokens[0] == 2); // abc (longest match)
    assert(tokens[1] == 99); // e -> UNK
}

void test_wordpiece_continuation() {
    std::unordered_map<std::string, uint32_t> vocab = {
        {"hello", 0}, {"world", 1}
    };

    WordPieceTokenizer wp(vocab, 99, "##");

    auto tokens = wp.encode("hello world");
    assert(tokens.size() == 2);
    assert(tokens[0] == 0); // hello
    assert(tokens[1] == 1); // world

    std::string decoded = wp.decode(tokens);
    assert(decoded == "hello world");
}

void test_wordpiece_simple() {
    // Create a simple vocabulary
    std::unordered_map<std::string, uint32_t> vocab = {
        {"hello", 0},
        {"world", 1},
        {"[UNK]", 2}
    };

    WordPieceTokenizer wp(vocab, 2);

    assert(wp.type() == "wordpiece");

    // Test encode
    auto tokens = wp.encode("hello world");
    assert(tokens.size() == 2);
    assert(tokens[0] == 0);
    assert(tokens[1] == 1);

    // Test decode
    std::string decoded = wp.decode(tokens);
    assert(decoded == "hello world");
}

int main() {
    std::cout << "Running tokenizer tests..." << std::endl;

    test_bpe_chars_to_bytes();
    std::cout << "  ✓ BPE chars_to_bytes/bytes_to_chars" << std::endl;

    test_bpe_tokenizer();
    std::cout << "  ✓ BPE tokenizer" << std::endl;

    test_wordpiece_tokenizer();
    std::cout << "  ✓ WordPiece tokenizer" << std::endl;

    test_wordpiece_longest_match();
    std::cout << "  ✓ WordPiece longest match" << std::endl;

    test_wordpiece_continuation();
    std::cout << "  ✓ WordPiece continuation" << std::endl;

    test_wordpiece_simple();
    std::cout << "  ✓ WordPiece simple" << std::endl;

    std::cout << "All tests passed!" << std::endl;
    return 0;
}
