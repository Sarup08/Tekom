#include <iostream>
#include <string>
#include <fstream>
#include "tekom/model/llama_model.h"

using namespace tekom;

int main(int argc, char* argv[]) {
    std::cout << "=== Load Model Example ===" << std::endl;
    std::cout << std::endl;

    if (argc < 2) {
        std::cout << "Usage: " << argv[0] << " <path_to_model.gguf>" << std::endl;
        std::cout << std::endl;
        std::cout << "This example loads a GGUF model file and prints its metadata." << std::endl;
        std::cout << "Without a model file, it demonstrates the loading infrastructure." << std::endl;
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

    // Create model config
    llama_model_config config;
    config.model_path = model_path;

    // Create model
    llama_model model(config);

    // Print model metadata
    std::cout << "Model loaded successfully!" << std::endl;
    std::cout << "  Architecture: " << model.meta().architecture << std::endl;
    std::cout << "  Vocabulary size: " << model.meta().n_vocab << std::endl;
    std::cout << "  Hidden size: " << model.meta().n_embd << std::endl;
    std::cout << "  Number of layers: " << model.meta().n_layer << std::endl;
    std::cout << "  Number of heads: " << model.meta().n_head << std::endl;
    std::cout << std::endl;

    std::cout << "Model loading complete!" << std::endl;

    return 0;
}
