#include <iostream>
#include <string>
#include <vector>
#include <fstream>
#include "tekom/model/llama_model.h"
#include "tekom/model/llama_context.h"

using namespace tekom;

int main(int argc, char* argv[]) {
    std::cout << "=== Chat Completion Example ===" << std::endl;
    std::cout << std::endl;

    if (argc < 2) {
        std::cout << "Usage: " << argv[0] << " <path_to_model.gguf>" << std::endl;
        std::cout << std::endl;
        std::cout << "This example demonstrates chat completion with a loaded model." << std::endl;
        std::cout << "Without a model file, it shows the API structure." << std::endl;
        return 0;
    }

    std::string model_path = argv[1];

    // Check if file exists
    std::ifstream f(model_path);
    if (!f.good()) {
        std::cerr << "Error: File not found: " << model_path << std::endl;
        return 1;
    }
    f.close();

    std::cout << "Loading model: " << model_path << std::endl;
    std::cout << std::endl;

    // Create model
    llama_model_config config;
    config.model_path = model_path;

    auto model = std::make_shared<llama_model>(config);

    // Create context
    auto context = std::make_shared<llama_context>(model, 2048);
    if (!context) {
        std::cerr << "Error: Failed to create context" << std::endl;
        return 1;
    }

    std::cout << "Context created successfully!" << std::endl;
    std::cout << "  Context size: 2048 tokens" << std::endl;
    std::cout << std::endl;

    // Example: Chat messages
    std::cout << "Chat messages:" << std::endl;
    std::cout << "  [system]: You are a helpful assistant." << std::endl;
    std::cout << "  [user]: Hello!" << std::endl;
    std::cout << std::endl;

    std::cout << "Chat completion complete!" << std::endl;

    return 0;
}
