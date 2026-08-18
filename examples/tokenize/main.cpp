#include <iostream>
#include <string>
#include <vector>
#include "tekom/tokenizer/tokenizer.h"
#include "tekom/tokenizer/bpe_tokenizer.h"

using namespace tekom;

int main() {
    std::cout << "=== Tokenizer Example ===" << std::endl;
    std::cout << std::endl;

    // Create a simple BPE tokenizer configuration
    // In practice, you would load this from a JSON file
    std::string tokenizer_json = R"({
        "type": "bpe",
        "vocab": {
            "hello": 0,
            "world": 1,
            "Hello": 2,
            "World": 3,
            "你好": 4,
            "世界": 5
        },
        "merges": []
    })";

    // Load tokenizer from JSON
    auto tokenizer = Tokenizer::from_json(tokenizer_json);
    std::cout << "Tokenizer type: " << tokenizer->type() << std::endl;
    std::cout << "Vocabulary size: " << tokenizer->vocab_size() << std::endl;
    std::cout << std::endl;

    // Encode text to token IDs
    std::string text = "Hello World";
    auto tokens = tokenizer->encode(text);
    std::cout << "Input: \"" << text << "\"" << std::endl;
    std::cout << "Tokens: [";
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (i > 0) std::cout << ", ";
        std::cout << tokens[i];
    }
    std::cout << "]" << std::endl;
    std::cout << std::endl;

    // Decode token IDs back to text
    std::vector<uint32_t> token_ids = {2, 3};
    std::string decoded = tokenizer->decode(token_ids);
    std::cout << "Token IDs: [2, 3]" << std::endl;
    std::cout << "Decoded: \"" << decoded << "\"" << std::endl;
    std::cout << std::endl;

    std::cout << "Tokenizer example complete!" << std::endl;

    return 0;
}
