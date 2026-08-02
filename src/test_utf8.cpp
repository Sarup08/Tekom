#include "mlx_engine/tokenizer/utf8.h"
#include <iostream>
#include <cassert>
#include <cstring>

using namespace mlx_engine;

void test_ascii() {
    // ASCII characters
    assert(utf8_validate("Hello, World!"));
    assert(utf8_validate(""));

    // Single byte decode
    size_t pos = 0;
    bool valid = true;
    uint32_t cp = utf8_decode("A", pos, valid);
    assert(cp == 'A');
    assert(valid);
    assert(pos == 1);
}

void test_multibyte() {
    // UTF-8 encoded characters
    std::string utf8_euro = "\xC2\xA0"; // U+00A0 (non-breaking space)
    assert(utf8_validate(utf8_euro));

    std::string utf8_umlaut = "\xC3\xA4"; // U+00E4 (ä)
    assert(utf8_validate(utf8_umlaut));

    std::string utf8_emoji = "\xF0\x9F\x98\x80"; // U+1F600 (😀)
    assert(utf8_validate(utf8_emoji));

    // Decode multibyte
    size_t pos = 0;
    bool valid = true;
    uint32_t cp = utf8_decode(utf8_umlaut, pos, valid);
    assert(cp == 0x00E4);
    assert(valid);
    assert(pos == 2);

    pos = 0;
    cp = utf8_decode(utf8_emoji, pos, valid);
    assert(cp == 0x1F600);
    assert(valid);
    assert(pos == 4);
}

void test_overlong_rejection() {
    // Overlong encoding of NUL (U+0000)
    std::string overlong_nul = "\xC0\x80";
    size_t pos = 0;
    bool valid = true;
    utf8_decode(overlong_nul, pos, valid);
    assert(!valid);

    // Overlong encoding of ASCII 'A' (U+0041)
    std::string overlong_a = "\xC0\xA1";
    pos = 0;
    valid = true;
    utf8_decode(overlong_a, pos, valid);
    assert(!valid);

    // Validate full string with overlong
    assert(!utf8_validate(overlong_nul));
    assert(!utf8_validate(overlong_a));
}

void test_surrogate_rejection() {
    // Surrogate U+D800
    std::string surrogate = "\xED\xA0\x80";
    size_t pos = 0;
    bool valid = true;
    utf8_decode(surrogate, pos, valid);
    assert(!valid);

    // Surrogate U+DFFF
    std::string surrogate_high = "\xED\xAF\xBF";
    pos = 0;
    valid = true;
    utf8_decode(surrogate_high, pos, valid);
    assert(!valid);

    assert(!utf8_validate(surrogate));
    assert(!utf8_validate(surrogate_high));
}

void test_max_codepoint() {
    // Max valid codepoint U+10FFFF
    std::string max_cp = "\xF4\x8F\xBF\xBF";
    assert(utf8_validate(max_cp));

    size_t pos = 0;
    bool valid = true;
    uint32_t cp = utf8_decode(max_cp, pos, valid);
    assert(cp == 0x10FFFF);
    assert(valid);

    // U+110000 (too high)
    std::string too_high = "\xF4\x90\x80\x80";
    pos = 0;
    valid = true;
    utf8_decode(too_high, pos, valid);
    assert(!valid);

    assert(!utf8_validate(too_high));
}

void test_invalid_sequences() {
    // Invalid continuation byte
    std::string invalid = "\xC2\x41"; // ASCII 'A' as continuation
    assert(!utf8_validate(invalid));

    // Truncated sequence
    std::string truncated = "\xC2";
    assert(!utf8_validate(truncated));

    std::string truncated2 = "\xE0\x80";
    assert(!utf8_validate(truncated2));

    std::string truncated3 = "\xF0\x90\x80";
    assert(!utf8_validate(truncated3));

    // Invalid leading byte
    std::string invalid_lead = "\xFE\x80\x80\x80";
    assert(!utf8_validate(invalid_lead));

    std::string invalid_lead2 = "\xFF\x80\x80\x80";
    assert(!utf8_validate(invalid_lead2));
}

void test_encode() {
    // Encode ASCII
    assert(utf8_encode(0x0041) == "A");
    assert(utf8_encode(0x007F) == "\x7F");

    // Encode 2-byte
    assert(utf8_encode(0x00E4) == "\xC3\xA4");
    assert(utf8_encode(0x00A0) == "\xC2\xA0");

    // Encode 3-byte
    assert(utf8_encode(0x4E2D) == "\xE4\xB8\xAD"); // 中

    // Encode 4-byte
    assert(utf8_encode(0x1F600) == "\xF0\x9F\x98\x80");

    // Encode max
    assert(utf8_encode(0x10FFFF) == "\xF4\x8F\xBF\xBF");

    // Encode surrogate (should return empty)
    assert(utf8_encode(0xD800) == "");
    assert(utf8_encode(0xDFFF) == "");

    // Encode too high (should return empty)
    assert(utf8_encode(0x110000) == "");
}

void test_roundtrip() {
    // Test encode/decode roundtrip for various codepoints
    uint32_t test_cases[] = {
        0x0000, 0x0041, 0x007F,
        0x0080, 0x07FF,
        0x0800, 0xFFFF,
        0x10000, 0x10FFFF
    };

    for (uint32_t cp : test_cases) {
        std::string encoded = utf8_encode(cp);
        assert(!encoded.empty());

        size_t pos = 0;
        bool valid = true;
        uint32_t decoded = utf8_decode(encoded, pos, valid);
        assert(valid);
        assert(decoded == cp);
        assert(pos == encoded.size());
    }
}

void test_mixed_content() {
    // Mixed ASCII and UTF-8
    std::string mixed = "He\xC3\xA4"; // "Heä"
    assert(utf8_validate(mixed));

    size_t pos = 0;
    bool valid = true;
    uint32_t cp;

    // Decode "H"
    cp = utf8_decode(mixed, pos, valid);
    assert(cp == 'H');
    assert(valid);
    assert(pos == 1);

    // Decode "e"
    cp = utf8_decode(mixed, pos, valid);
    assert(cp == 'e');
    assert(valid);
    assert(pos == 2);

    // Decode "ä"
    cp = utf8_decode(mixed, pos, valid);
    assert(cp == 0x00E4);
    assert(valid);
    assert(pos == 4);
}

int main() {
    std::cout << "Running UTF-8 tests..." << std::endl;

    test_ascii();
    std::cout << "  ✓ ASCII" << std::endl;

    test_multibyte();
    std::cout << "  ✓ Multibyte" << std::endl;

    test_overlong_rejection();
    std::cout << "  ✓ Overlong rejection" << std::endl;

    test_surrogate_rejection();
    std::cout << "  ✓ Surrogate rejection" << std::endl;

    test_max_codepoint();
    std::cout << "  ✓ Max codepoint" << std::endl;

    test_invalid_sequences();
    std::cout << "  ✓ Invalid sequences" << std::endl;

    test_encode();
    std::cout << "  ✓ Encode" << std::endl;

    test_roundtrip();
    std::cout << "  ✓ Roundtrip" << std::endl;

    test_mixed_content();
    std::cout << "  ✓ Mixed content" << std::endl;

    std::cout << "All tests passed!" << std::endl;
    return 0;
}
