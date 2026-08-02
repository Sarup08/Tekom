#include "mlx_engine/tokenizer/normalizer.h"
#include "mlx_engine/tokenizer/pretokenizer.h"
#include <iostream>
#include <cassert>
#include <memory>

using namespace mlx_engine;

void test_lowercase_normalizer() {
    LowercaseNormalizer lower;

    // ASCII uppercase
    auto result = lower.normalize("Hello World");
    assert(result.text == "hello world");
    assert(result.byte_offsets.size() == 11);
    for (size_t i = 0; i < result.byte_offsets.size(); i++) {
        assert(result.byte_offsets[i].first == i);
        assert(result.byte_offsets[i].second == i);
    }

    // Mixed case
    result = lower.normalize("HElLo");
    assert(result.text == "hello");

    // No uppercase
    result = lower.normalize("hello");
    assert(result.text == "hello");

    // Empty
    result = lower.normalize("");
    assert(result.text == "");
    assert(result.byte_offsets.empty());
}

void test_strip_normalizer() {
    StripNormalizer strip;

    // Leading and trailing whitespace
    auto result = strip.normalize("  Hello  ");
    assert(result.text == "Hello");
    assert(result.byte_offsets.size() == 5);
    assert(result.byte_offsets[0] == std::make_pair(0u, 2u));
    assert(result.byte_offsets[1] == std::make_pair(1u, 3u));
    assert(result.byte_offsets[2] == std::make_pair(2u, 4u));
    assert(result.byte_offsets[3] == std::make_pair(3u, 5u));
    assert(result.byte_offsets[4] == std::make_pair(4u, 6u));

    // Only leading
    result = strip.normalize("  Hello");
    assert(result.text == "Hello");
    assert(result.byte_offsets[0] == std::make_pair(0u, 2u));

    // Only trailing
    result = strip.normalize("Hello  ");
    assert(result.text == "Hello");
    assert(result.byte_offsets[0] == std::make_pair(0u, 0u));

    // No whitespace
    result = strip.normalize("Hello");
    assert(result.text == "Hello");
    assert(result.byte_offsets[0] == std::make_pair(0u, 0u));

    // Empty
    result = strip.normalize("");
    assert(result.text == "");
    assert(result.byte_offsets.empty());

    // Only whitespace
    result = strip.normalize("   ");
    assert(result.text == "");
    assert(result.byte_offsets.empty());
}

void test_sequence_normalizer() {
    // Strip then lowercase
    std::vector<std::unique_ptr<INormalizer>> normalizers;
    normalizers.push_back(std::make_unique<StripNormalizer>());
    normalizers.push_back(std::make_unique<LowercaseNormalizer>());
    SequenceNormalizer seq(std::move(normalizers));

    auto result = seq.normalize("  HELLO  ");
    assert(result.text == "hello");
    assert(result.byte_offsets.size() == 5);
    // After strip: "HELLO" with offsets [(0,2), (1,3), (2,4), (3,5), (4,6)]
    // After lowercase: "hello" with offsets [(0,2), (1,3), (2,4), (3,5), (4,6)]
    assert(result.byte_offsets[0] == std::make_pair(0u, 2u));
    assert(result.byte_offsets[1] == std::make_pair(1u, 3u));
    assert(result.byte_offsets[2] == std::make_pair(2u, 4u));
    assert(result.byte_offsets[3] == std::make_pair(3u, 5u));
    assert(result.byte_offsets[4] == std::make_pair(4u, 6u));
}

void test_whitespace_pretokenizer() {
    WhitespacePreTokenizer ws;

    // Simple case
    auto splits = ws.pre_tokenize("Hello World");
    assert(splits.size() == 3); // "Hello", " ", "World"
    assert(splits[0].text == "Hello");
    assert(splits[0].start == 0);
    assert(splits[0].end == 5);
    assert(splits[1].text == " ");
    assert(splits[1].start == 5);
    assert(splits[1].end == 6);
    assert(splits[2].text == "World");
    assert(splits[2].start == 6);
    assert(splits[2].end == 11);

    // Multiple spaces
    splits = ws.pre_tokenize("Hello  World");
    assert(splits.size() == 3);
    assert(splits[1].text == "  ");
    assert(splits[1].start == 5);
    assert(splits[1].end == 7);

    // Tabs and newlines
    splits = ws.pre_tokenize("Hello\t\nWorld");
    assert(splits.size() == 3);
    assert(splits[1].text == "\t\n");

    // Empty
    splits = ws.pre_tokenize("");
    assert(splits.empty());

    // Only whitespace
    splits = ws.pre_tokenize("   ");
    assert(splits.size() == 1);
    assert(splits[0].text == "   ");
}

void test_digits_pretokenizer() {
    DigitsPreTokenizer digits;

    // Simple case
    auto splits = digits.pre_tokenize("abc123def");
    assert(splits.size() == 3); // "abc", "123", "def"
    assert(splits[0].text == "abc");
    assert(splits[0].start == 0);
    assert(splits[0].end == 3);
    assert(splits[1].text == "123");
    assert(splits[1].start == 3);
    assert(splits[1].end == 6);
    assert(splits[2].text == "def");
    assert(splits[2].start == 6);
    assert(splits[2].end == 9);

    // Only digits
    splits = digits.pre_tokenize("12345");
    assert(splits.size() == 1);
    assert(splits[0].text == "12345");

    // No digits
    splits = digits.pre_tokenize("abc");
    assert(splits.size() == 1);
    assert(splits[0].text == "abc");

    // Empty
    splits = digits.pre_tokenize("");
    assert(splits.empty());
}

void test_sequence_pretokenizer() {
    std::vector<std::unique_ptr<IPreTokenizer>> pre_tokenizers;
    pre_tokenizers.push_back(std::make_unique<WhitespacePreTokenizer>());
    pre_tokenizers.push_back(std::make_unique<DigitsPreTokenizer>());
    SequencePreTokenizer seq(std::move(pre_tokenizers));

    auto splits = seq.pre_tokenize("Hello 123 World");
    // First: whitespace split -> ["Hello", " ", "123", " ", "World"]
    // Concatenated: "Hello 123 World"
    // Second: digits split -> ["Hello ", "123", " World"]
    assert(splits.size() == 3);
    assert(splits[0].text == "Hello ");
    assert(splits[1].text == "123");
    assert(splits[2].text == " World");
}

int main() {
    std::cout << "Running normalizer and pretokenizer tests..." << std::endl;

    test_lowercase_normalizer();
    std::cout << "  ✓ Lowercase normalizer" << std::endl;

    test_strip_normalizer();
    std::cout << "  ✓ Strip normalizer" << std::endl;

    test_sequence_normalizer();
    std::cout << "  ✓ Sequence normalizer" << std::endl;

    test_whitespace_pretokenizer();
    std::cout << "  ✓ Whitespace pretokenizer" << std::endl;

    test_digits_pretokenizer();
    std::cout << "  ✓ Digits pretokenizer" << std::endl;

    test_sequence_pretokenizer();
    std::cout << "  ✓ Sequence pretokenizer" << std::endl;

    std::cout << "All tests passed!" << std::endl;
    return 0;
}
