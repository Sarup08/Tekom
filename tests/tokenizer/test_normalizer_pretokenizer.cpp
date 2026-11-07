// Normalizer and pretokenizer behavior (lowercase/strip/sequence, whitespace/digits).
//
// Coverage:
//   - valid input:   normalize + pretokenize produce expected text and offsets
//   - invalid input: (n/a — inputs are well-formed strings)
//   - edge/corner:   empty string, whitespace-only, no digits, single token
//   - error path:    (n/a — no throwing paths)
//
// Run: ctest --output-on-failure

#include "tekom/test/test_common.h"
#include "tekom/tokenizer/normalizer.h"
#include "tekom/tokenizer/pretokenizer.h"

#include <memory>
#include <vector>

using namespace tekom;

// --- Group: normalizers ---

TEST(lowercase_normalizer) {
    LowercaseNormalizer lower;

    auto result = lower.normalize("Hello World");
    CHECK(result.text == "hello world");
    CHECK(result.byte_offsets.size() == 11);
    for (size_t i = 0; i < result.byte_offsets.size(); i++) {
        CHECK(result.byte_offsets[i].first == i);
        CHECK(result.byte_offsets[i].second == i);
    }

    result = lower.normalize("HElLo");
    CHECK(result.text == "hello");

    result = lower.normalize("hello");
    CHECK(result.text == "hello");

    result = lower.normalize("");
    CHECK(result.text == "");
    CHECK(result.byte_offsets.empty());
}

TEST(strip_normalizer) {
    StripNormalizer strip;

    auto result = strip.normalize("  Hello  ");
    CHECK(result.text == "Hello");
    CHECK(result.byte_offsets.size() == 5);
    CHECK(result.byte_offsets[0] == std::make_pair(0u, 2u));
    CHECK(result.byte_offsets[1] == std::make_pair(1u, 3u));
    CHECK(result.byte_offsets[2] == std::make_pair(2u, 4u));
    CHECK(result.byte_offsets[3] == std::make_pair(3u, 5u));
    CHECK(result.byte_offsets[4] == std::make_pair(4u, 6u));

    result = strip.normalize("  Hello");
    CHECK(result.text == "Hello");
    CHECK(result.byte_offsets[0] == std::make_pair(0u, 2u));

    result = strip.normalize("Hello  ");
    CHECK(result.text == "Hello");
    CHECK(result.byte_offsets[0] == std::make_pair(0u, 0u));

    result = strip.normalize("Hello");
    CHECK(result.text == "Hello");
    CHECK(result.byte_offsets[0] == std::make_pair(0u, 0u));

    result = strip.normalize("");
    CHECK(result.text == "");
    CHECK(result.byte_offsets.empty());

    result = strip.normalize("   ");
    CHECK(result.text == "");
    CHECK(result.byte_offsets.empty());
}

TEST(strip_normalizer_invalid_bytes_and_nel) {
    StripNormalizer strip;

    // A truncated multibyte sequence must not truncate the output: an
    // invalid byte is a non-whitespace character (audit F13).
    auto result = strip.normalize("x\xC3" " y");
    CHECK(result.text == "x\xC3" " y");
    CHECK(result.byte_offsets.size() == 4);
    for (size_t i = 0; i < result.byte_offsets.size(); i++) {
        CHECK(result.byte_offsets[i] == std::make_pair(i, i));
    }

    // Leading invalid byte: leading whitespace is still stripped.
    result = strip.normalize(" \xC3" "x");
    CHECK(result.text == "\xC3" "x");
    CHECK(result.byte_offsets[0] == std::make_pair(0u, 1u));

    // An invalid leading byte (0xF5 wants 4 bytes) is kept as a char too.
    result = strip.normalize("a\xF5" "b");
    CHECK(result.text == "a\xF5" "b");

    // U+0085 (NEL, UTF-8 C2 85) is real White_Space: stripped.
    result = strip.normalize("\xC2\x85" "Hi" "\xC2\x85");
    CHECK(result.text == "Hi");
    CHECK(result.byte_offsets[0] == std::make_pair(0u, 2u));
}

TEST(sequence_normalizer) {
    // Strip then lowercase.
    std::vector<std::unique_ptr<INormalizer>> normalizers;
    normalizers.push_back(std::make_unique<StripNormalizer>());
    normalizers.push_back(std::make_unique<LowercaseNormalizer>());
    SequenceNormalizer seq(std::move(normalizers));

    auto result = seq.normalize("  HELLO  ");
    CHECK(result.text == "hello");
    CHECK(result.byte_offsets.size() == 5);
    CHECK(result.byte_offsets[0] == std::make_pair(0u, 2u));
    CHECK(result.byte_offsets[1] == std::make_pair(1u, 3u));
    CHECK(result.byte_offsets[2] == std::make_pair(2u, 4u));
    CHECK(result.byte_offsets[3] == std::make_pair(3u, 5u));
    CHECK(result.byte_offsets[4] == std::make_pair(4u, 6u));
}

// --- Group: pretokenizers ---

TEST(whitespace_pretokenizer) {
    WhitespacePreTokenizer ws;

    auto splits = ws.pre_tokenize("Hello World");
    CHECK(splits.size() == 3);
    CHECK(splits[0].text == "Hello");
    CHECK(splits[0].start == 0);
    CHECK(splits[0].end == 5);
    CHECK(splits[1].text == " ");
    CHECK(splits[1].start == 5);
    CHECK(splits[1].end == 6);
    CHECK(splits[2].text == "World");
    CHECK(splits[2].start == 6);
    CHECK(splits[2].end == 11);

    splits = ws.pre_tokenize("Hello  World");
    CHECK(splits.size() == 3);
    CHECK(splits[1].text == "  ");
    CHECK(splits[1].start == 5);
    CHECK(splits[1].end == 7);

    splits = ws.pre_tokenize("Hello\t\nWorld");
    CHECK(splits.size() == 3);
    CHECK(splits[1].text == "\t\n");

    splits = ws.pre_tokenize("");
    CHECK(splits.empty());

    splits = ws.pre_tokenize("   ");
    CHECK(splits.size() == 1);
    CHECK(splits[0].text == "   ");
}

TEST(digits_pretokenizer) {
    DigitsPreTokenizer digits;

    auto splits = digits.pre_tokenize("abc123def");
    CHECK(splits.size() == 3);
    CHECK(splits[0].text == "abc");
    CHECK(splits[0].start == 0);
    CHECK(splits[0].end == 3);
    CHECK(splits[1].text == "123");
    CHECK(splits[1].start == 3);
    CHECK(splits[1].end == 6);
    CHECK(splits[2].text == "def");
    CHECK(splits[2].start == 6);
    CHECK(splits[2].end == 9);

    splits = digits.pre_tokenize("12345");
    CHECK(splits.size() == 1);
    CHECK(splits[0].text == "12345");

    splits = digits.pre_tokenize("abc");
    CHECK(splits.size() == 1);
    CHECK(splits[0].text == "abc");

    splits = digits.pre_tokenize("");
    CHECK(splits.empty());
}

TEST(sequence_pretokenizer) {
    std::vector<std::unique_ptr<IPreTokenizer>> pre_tokenizers;
    pre_tokenizers.push_back(std::make_unique<WhitespacePreTokenizer>());
    pre_tokenizers.push_back(std::make_unique<DigitsPreTokenizer>());
    SequencePreTokenizer seq(std::move(pre_tokenizers));

    auto splits = seq.pre_tokenize("Hello 123 World");
    CHECK(splits.size() == 3);
    CHECK(splits[0].text == "Hello ");
    CHECK(splits[1].text == "123");
    CHECK(splits[2].text == " World");
}

TEST_MAIN()
