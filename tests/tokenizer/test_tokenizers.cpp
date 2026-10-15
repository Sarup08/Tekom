// BPE (byte-level, GPT-2 table) and WordPiece tokenizer encode/decode.
//
// Coverage:
//   - valid input:   GPT-2 byte<->char table; round-trip; BPE fast path +
//                    merge loop; WordPiece encode + decode
//   - invalid input: control bytes round-trip through the byte table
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
    // GPT-2 byte table: ASCII printables map to themselves
    CHECK(BPETokenizer::chars_to_bytes("Hello") == "Hello");
    // space -> U+0120, newline -> U+010A (GPT-2 convention)
    CHECK(BPETokenizer::chars_to_bytes(" ") == std::string("\u0120"));
    CHECK(BPETokenizer::chars_to_bytes("\n") == std::string("\u010A"));
    // non-ASCII: 'é' = UTF-8 0xC3 0xA9 -> two byte chars (4 UTF-8 bytes)
    std::string acc = BPETokenizer::chars_to_bytes("\u00E9");
    CHECK(acc.size() == 4);
    CHECK(BPETokenizer::bytes_to_chars(acc) == "\u00E9");
    // round trip through control characters
    std::string original = "Hello\x01World\n";
    std::string encoded = BPETokenizer::chars_to_bytes(original);
    std::string decoded = BPETokenizer::bytes_to_chars(encoded);
    CHECK(decoded == original);
}

TEST(bpe_tokenizer) {
    // Toy byte-level vocab (ASCII pieces map to themselves, so 'h' etc. are
    // also their own byte tokens).
    std::unordered_map<std::string, uint32_t> vocab = {
        {"h", 0}, {"e", 1}, {"l", 2}, {"o", 3}, {"x", 98},
        {"he", 4}, {"el", 5}, {"ll", 6}, {"lo", 7},
        {"hel", 8}, {"ell", 9}, {"llo", 10}, {"hello", 11}
    };

    std::vector<std::pair<std::string, std::string>> merges = {
        {"l", "l"},   // ll (priority 0)
        {"he", "l"},  // hel (priority 1)
        {"hel", "lo"} // hello (priority 2)
    };

    BPETokenizer bpe(vocab, merges, 99, 0, false);
    CHECK(bpe.type() == "bpe");

    // Whole piece in vocab -> single token (ignore_merges fast path)
    auto tokens = bpe.encode("hello");
    CHECK(tokens.size() == 1);
    CHECK(tokens[0] == 11);
    CHECK(bpe.decode(tokens) == "hello");

    // 'helloo' not in vocab -> merge loop: (l,l) applies once, then stops
    // h e ll o o -> ids 0 1 6 3 3
    auto tokens2 = bpe.encode("helloo");
    CHECK(tokens2.size() == 5);
    CHECK(tokens2[0] == 0);
    CHECK(tokens2[1] == 1);
    CHECK(tokens2[2] == 6);
    CHECK(tokens2[3] == 3);
    CHECK(tokens2[4] == 3);

    // 'hxe' has no applicable merge -> individual byte tokens
    auto tokens3 = bpe.encode("hxe");
    CHECK(tokens3.size() == 3);
    CHECK(tokens3[0] == 0);
    CHECK(tokens3[1] == 98);
    CHECK(tokens3[2] == 1);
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
