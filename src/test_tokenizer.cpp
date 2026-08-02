#include "mlx_engine/tokenizer/tokenizer.h"
#include <iostream>
#include <cassert>
#include <fstream>
#include <sstream>

using namespace mlx_engine;

void test_bpe_from_json() {
    std::string json = R"({
        "type": "bpe",
        "vocab": {
            "h": 0, "e": 1, "l": 2, "o": 3,
            "he": 4, "el": 5, "ll": 6, "lo": 7,
            "hel": 8, "ell": 9, "llo": 10, "hello": 11,
            " ": 12,
            "w": 13, "wo": 14, "wor": 15, "world": 16
        },
        "merges": [
            ["l", "l"],
            ["he", "l"],
            ["hel", "lo"]
        ],
        "unk_token_id": 99
    })";

    auto tokenizer = Tokenizer::from_json(json);
    assert(tokenizer != nullptr);
    assert(tokenizer->type() == "bpe");

    // Test encode
    auto tokens = tokenizer->encode("hello world");
    std::cout << "  BPE tokens: ";
    for (auto t : tokens) std::cout << t << " ";
    std::cout << std::endl;
    assert(!tokens.empty());

    // Test decode
    std::string decoded = tokenizer->decode(tokens);
    std::cout << "  BPE decoded: '" << decoded << "'" << std::endl;
}

void test_wordpiece_from_json() {
    std::string json = R"({
        "type": "wordpiece",
        "vocab": {
            "un": 0, "##able": 1, "##play": 2,
            "hello": 3, "world": 4,
            "[UNK]": 99
        },
        "unk_token_id": 99,
        "continuation_marker": "##"
    })";

    auto tokenizer = Tokenizer::from_json(json);
    assert(tokenizer != nullptr);
    assert(tokenizer->type() == "wordpiece");

    // Test encode
    auto tokens = tokenizer->encode("unplayable");
    std::cout << "  WordPiece tokens: ";
    for (auto t : tokens) std::cout << t << " ";
    std::cout << std::endl;
    assert(tokens.size() == 3); // un, ##play, ##able

    // Test decode
    std::string decoded = tokenizer->decode(tokens);
    std::cout << "  WordPiece decoded: '" << decoded << "'" << std::endl;
    assert(decoded == "unplayable");
}

void test_unigram_from_json() {
    std::string json = R"({
        "type": "unigram",
        "pieces": [
            {"text": "h", "id": 0}, {"text": "he", "id": 1}, {"text": "hel", "id": 2}, {"text": "hello", "id": 3},
            {"text": " ", "id": 4},
            {"text": "w", "id": 5}, {"text": "wo", "id": 6}, {"text": "wor", "id": 7}, {"text": "world", "id": 8}
        ],
        "unk_token_id": 99
    })";

    auto tokenizer = Tokenizer::from_json(json);
    assert(tokenizer != nullptr);
    assert(tokenizer->type() == "unigram");

    // Test encode
    auto tokens = tokenizer->encode("hello world");
    std::cout << "  Unigram tokens: ";
    for (auto t : tokens) std::cout << t << " ";
    std::cout << std::endl;
    assert(tokens.size() == 3); // hello, space, world

    // Test decode
    std::string decoded = tokenizer->decode(tokens);
    std::cout << "  Unigram decoded: '" << decoded << "'" << std::endl;
    assert(decoded == "hello world");
}

void test_from_file() {
    // Create a temporary JSON file
    std::string json = R"({
        "type": "unigram",
        "pieces": [
            {"text": "a", "id": 0}, {"text": "b", "id": 1}, {"text": "c", "id": 2}
        ],
        "unk_token_id": 99
    })";

    std::string filepath = "/tmp/test_tokenizer.json";
    {
        std::ofstream file(filepath);
        file << json;
    }

    auto tokenizer = Tokenizer::from_file(filepath);
    assert(tokenizer != nullptr);
    assert(tokenizer->type() == "unigram");

    auto tokens = tokenizer->encode("abc");
    assert(tokens.size() == 3);
    assert(tokens[0] == 0);
    assert(tokens[1] == 1);
    assert(tokens[2] == 2);

    // Clean up
    std::remove(filepath.c_str());
}

void test_bos_eos() {
    std::string json = R"({
        "type": "unigram",
        "pieces": [
            {"text": "a", "id": 0}, {"text": "b", "id": 1}
        ],
        "unk_token_id": 99,
        "bos_token_id": 100,
        "eos_token_id": 101
    })";

    auto tokenizer = Tokenizer::from_json(json);

    auto tokens = tokenizer->encode("ab");
    std::cout << "  BOS/EOS tokens: ";
    for (auto t : tokens) std::cout << t << " ";
    std::cout << std::endl;
    assert(tokens.size() == 4); // BOS, a, b, EOS
    assert(tokens[0] == 100); // BOS
    assert(tokens[1] == 0);   // a
    assert(tokens[2] == 1);   // b
    assert(tokens[3] == 101); // EOS

    // Decode should strip BOS/EOS
    std::string decoded = tokenizer->decode(tokens);
    assert(decoded == "ab");
}

void test_missing_fields_fallback() {
    // Minimal JSON with just type and vocab
    std::string json = R"({
        "type": "unigram",
        "pieces": [
            {"text": "x", "id": 0}
        ]
    })";

    auto tokenizer = Tokenizer::from_json(json);
    assert(tokenizer != nullptr);

    auto tokens = tokenizer->encode("x");
    assert(tokens.size() == 1);
    assert(tokens[0] == 0);
}

void test_invalid_json() {
    try {
        Tokenizer::from_json("{invalid json}");
        assert(false && "Should have thrown");
    } catch (const std::runtime_error& e) {
        // Expected
    }
}

void test_unknown_type() {
    std::string json = R"({
        "type": "unknown_type",
        "vocab": {}
    })";

    try {
        Tokenizer::from_json(json);
        assert(false && "Should have thrown");
    } catch (const std::runtime_error& e) {
        // Expected
    }
}

int main() {
    std::cout << "Running tokenizer orchestrator tests..." << std::endl;

    test_bpe_from_json();
    std::cout << "  ✓ BPE from JSON" << std::endl;

    test_wordpiece_from_json();
    std::cout << "  ✓ WordPiece from JSON" << std::endl;

    test_unigram_from_json();
    std::cout << "  ✓ Unigram from JSON" << std::endl;

    test_from_file();
    std::cout << "  ✓ From file" << std::endl;

    test_bos_eos();
    std::cout << "  ✓ BOS/EOS post-processing" << std::endl;

    test_missing_fields_fallback();
    std::cout << "  ✓ Missing fields fallback" << std::endl;

    test_invalid_json();
    std::cout << "  ✓ Invalid JSON error" << std::endl;

    test_unknown_type();
    std::cout << "  ✓ Unknown type error" << std::endl;

    std::cout << "All tests passed!" << std::endl;
    return 0;
}
