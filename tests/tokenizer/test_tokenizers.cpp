// BPE chars_to_bytes/bytes_to_chars and BPE/WordPiece tokenizer encode/decode.
//
// Coverage:
//   - valid input:   char<->byte round-trip; BPE/WordPiece encode + decode
//   - invalid input: non-printable bytes round-trip through <n> escapes
//   - edge/corner:   unknown words -> UNK; partial longest-match tokenization
//   - error path:    (n/a — these tokenizers don't throw on encode)
//
// Run: ctest --output-on-failure

#include "tekom/test/test_common.h"
#include "tekom/tokenizer/bpe_tokenizer.h"
#include "tekom/tokenizer/wordpiece_tokenizer.h"

#include <string>
#include <unordered_map>
#include <vector>

using namespace tekom;

// --- Group: BPE ---

TEST(bpe_chars_to_bytes) {
    CHECK(BPETokenizer::chars_to_bytes("Hello") == "Hello");

    std::string bytes = BPETokenizer::chars_to_bytes(std::string("\x01\x02", 2));
    CHECK(bytes == "<1><2>");

    std::string original = "Hello\x01World";
    std::string encoded = BPETokenizer::chars_to_bytes(original);
    std::string decoded = BPETokenizer::bytes_to_chars(encoded);
    CHECK(decoded == original);
}

TEST(bpe_tokenizer) {
    std::unordered_map<std::string, uint32_t> vocab = {
        {"h", 0}, {"e", 1}, {"l", 2}, {"o", 3},
        {"he", 4}, {"el", 5}, {"ll", 6}, {"lo", 7},
        {"hel", 8}, {"ell", 9}, {"llo", 10}, {"hello", 11}
    };

    std::vector<std::pair<std::string, std::string>> merges = {
        {"l", "l"},   // ll -> ll (priority 0)
        {"he", "l"},  // hel -> hel (priority 1)
        {"hel", "lo"} // hello -> hello (priority 2)
    };

    BPETokenizer bpe(vocab, merges);
    CHECK(bpe.type() == "bpe");

    auto tokens = bpe.encode("hello");
    CHECK(!tokens.empty());

    std::string decoded = bpe.decode(tokens);
    CHECK(!decoded.empty());
}

// --- Group: WordPiece ---

TEST(wordpiece_tokenizer) {
    std::unordered_map<std::string, uint32_t> vocab = {
        {"un", 0}, {"##able", 1}, {"##ability", 2},
        {"##play", 3}, {"##ing", 4},
        {"hello", 5},
        {"[UNK]", 6}
    };

    WordPieceTokenizer wp(vocab, 6, "##");
    CHECK(wp.type() == "wordpiece");

    auto tokens = wp.encode("unplayable");
    CHECK(tokens.size() == 3);
    CHECK(tokens[0] == 0);
    CHECK(tokens[1] == 3);
    CHECK(tokens[2] == 1);

    std::string decoded = wp.decode(tokens);
    CHECK(decoded == "unplayable");

    auto unk_tokens = wp.encode("xyz");
    CHECK(unk_tokens.size() == 3);
    CHECK(unk_tokens[0] == 6);
    CHECK(unk_tokens[1] == 6);
    CHECK(unk_tokens[2] == 6);
}

TEST(wordpiece_longest_match) {
    std::unordered_map<std::string, uint32_t> vocab = {
        {"a", 0}, {"ab", 1}, {"abc", 2}, {"abcd", 3}
    };

    WordPieceTokenizer wp(vocab, 99);

    auto tokens = wp.encode("abcd");
    CHECK(tokens.size() == 1);
    CHECK(tokens[0] == 3);

    tokens = wp.encode("abce");
    CHECK(tokens.size() == 2);
    CHECK(tokens[0] == 2);
    CHECK(tokens[1] == 99);
}

TEST(wordpiece_continuation) {
    std::unordered_map<std::string, uint32_t> vocab = {
        {"hello", 0}, {"world", 1}
    };

    WordPieceTokenizer wp(vocab, 99, "##");

    auto tokens = wp.encode("hello world");
    CHECK(tokens.size() == 2);
    CHECK(tokens[0] == 0);
    CHECK(tokens[1] == 1);

    std::string decoded = wp.decode(tokens);
    CHECK(decoded == "hello world");
}

TEST(wordpiece_simple) {
    std::unordered_map<std::string, uint32_t> vocab = {
        {"hello", 0},
        {"world", 1},
        {"[UNK]", 2}
    };

    WordPieceTokenizer wp(vocab, 2);
    CHECK(wp.type() == "wordpiece");

    auto tokens = wp.encode("hello world");
    CHECK(tokens.size() == 2);
    CHECK(tokens[0] == 0);
    CHECK(tokens[1] == 1);

    std::string decoded = wp.decode(tokens);
    CHECK(decoded == "hello world");
}

TEST_MAIN()
