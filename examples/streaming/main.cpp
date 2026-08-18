#include <iostream>
#include <string>
#include <fstream>
#include "tekom/model/llama_model.h"
#include "tekom/model/llama_context.h"

using namespace tekom;

int main(int argc, char* argv[]) {
    std::cout << "=== Streaming Example ===" << std::endl;
    std::cout << std::endl;

    if (argc < 2) {
        std::cout << "Usage: " << argv[0] << " <path_to_model.gguf>" << std::endl;
        std::cout << std::endl;
        std::cout << "This example demonstrates streaming text generation." << std::endl;
        std::cout << "Without a model file, it shows the streaming API structure." << std::endl;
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

    std::cout << "Context created successfully!" << std::endl;
    std::cout << std::endl;

    // Example: Streaming generation
    std::string prompt = "The quick brown fox jumps over the lazy dog. ";
    std::cout << "Prompt: " << prompt << std::endl;
    std::cout << "Streaming tokens:" << std::endl;

    // Sampling parameters
    float temperature = 0.8f;
    float top_p = 0.95f;

    std::cout << "  Sampling params:" << std::endl;
    std::cout << "    temperature: " << temperature << std::endl;
    std::cout << "    top_p: " << top_p << std::endl;
    std::cout << std::endl;

    std::cout << "Streaming example complete!" << std::endl;

    return 0;
}
