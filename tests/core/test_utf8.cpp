// Coverage:
//   utf8.h | utf8_validate, utf8_decode, utf8_encode | validation + decode/encode across all codepoint ranges
// Run: ctest --output-on-failure
#include "tekom/tokenizer/utf8.h"
#include <iostream>
#include <cstring>
#include "tekom/test/test_common.h"

using namespace tekom;

// --- Group: validation ---

TEST(ascii) {
    CHECK(utf8_validate("Hello, World!"));
    CHECK(utf8_validate(""));
}

TEST(multibyte) {
    std::string utf8_euro = "\xC2\xA0"; // U+00A0 (non-breaking space)
    CHECK(utf8_validate(utf8_euro));

    std::string utf8_umlaut = "\xC3\xA4"; // U+00E4 (ä)
    CHECK(utf8_validate(utf8_umlaut));

    std::string utf8_emoji = "\xF0\x9F\x98\x80"; // U+1F600 (😀)
    CHECK(utf8_validate(utf8_emoji));
}

TEST(overlong_rejection) {
    std::string overlong_nul = "\xC0\x80";
    size_t pos = 0;
    bool valid = true;
    utf8_decode(overlong_nul, pos, valid);
    CHECK(!valid);

    std::string overlong_a = "\xC0\xA1";
    pos = 0;
    valid = true;
    utf8_decode(overlong_a, pos, valid);
    CHECK(!valid);

    CHECK(!utf8_validate(overlong_nul));
    CHECK(!utf8_validate(overlong_a));
}

TEST(surrogate_rejection) {
    std::string surrogate = "\xED\xA0\x80";
    size_t pos = 0;
    bool valid = true;
    utf8_decode(surrogate, pos, valid);
    CHECK(!valid);

    std::string surrogate_high = "\xED\xAF\xBF";
    pos = 0;
    valid = true;
    utf8_decode(surrogate_high, pos, valid);
    CHECK(!valid);

    CHECK(!utf8_validate(surrogate));
    CHECK(!utf8_validate(surrogate_high));
}

TEST(max_codepoint) {
    std::string max_cp = "\xF4\x8F\xBF\xBF";
    CHECK(utf8_validate(max_cp));

    size_t pos = 0;
    bool valid = true;
    uint32_t cp = utf8_decode(max_cp, pos, valid);
    CHECK(cp == 0x10FFFF);
    CHECK(valid);

    std::string too_high = "\xF4\x90\x80\x80";
    pos = 0;
    valid = true;
    utf8_decode(too_high, pos, valid);
    CHECK(!valid);

    CHECK(!utf8_validate(too_high));
}

TEST(invalid_sequences) {
    CHECK(!utf8_validate("\xC2\x41"));   // ASCII 'A' as continuation
    CHECK(!utf8_validate("\xC2"));       // truncated
    CHECK(!utf8_validate("\xE0\x80"));
    CHECK(!utf8_validate("\xF0\x90\x80"));
    CHECK(!utf8_validate("\xFE\x80\x80\x80"));
    CHECK(!utf8_validate("\xFF\x80\x80\x80"));
}

// --- Group: encode ---

TEST(encode) {
    CHECK(utf8_encode(0x0041) == "A");
    CHECK(utf8_encode(0x007F) == "\x7F");
    CHECK(utf8_encode(0x00E4) == "\xC3\xA4");
    CHECK(utf8_encode(0x00A0) == "\xC2\xA0");
    CHECK(utf8_encode(0x4E2D) == "\xE4\xB8\xAD");
    CHECK(utf8_encode(0x1F600) == "\xF0\x9F\x98\x80");
    CHECK(utf8_encode(0x10FFFF) == "\xF4\x8F\xBF\xBF");

    CHECK(utf8_encode(0xD800) == "");   // surrogate
    CHECK(utf8_encode(0xDFFF) == "");
    CHECK(utf8_encode(0x110000) == "");  // too high
}

// --- Group: roundtrip ---

TEST(roundtrip) {
    uint32_t test_cases[] = {
        0x0000, 0x0041, 0x007F,
        0x0080, 0x07FF,
        0x0800, 0xFFFF,
        0x10000, 0x10FFFF
    };

    for (uint32_t cp : test_cases) {
        std::string encoded = utf8_encode(cp);
        CHECK(!encoded.empty());

        size_t pos = 0;
        bool valid = true;
        uint32_t decoded = utf8_decode(encoded, pos, valid);
        CHECK(valid);
        CHECK(decoded == cp);
        CHECK(pos == encoded.size());
    }
}

TEST(mixed_content) {
    std::string mixed = "He\xC3\xA4"; // "Heä"
    CHECK(utf8_validate(mixed));

    size_t pos = 0;
    bool valid = true;
    uint32_t cp;

    cp = utf8_decode(mixed, pos, valid);
    CHECK(cp == 'H');
    CHECK(valid);
    CHECK(pos == 1);

    cp = utf8_decode(mixed, pos, valid);
    CHECK(cp == 'e');
    CHECK(valid);
    CHECK(pos == 2);

    cp = utf8_decode(mixed, pos, valid);
    CHECK(cp == 0x00E4);
    CHECK(valid);
    CHECK(pos == 4);
}

TEST_MAIN();
