// Coverage:
//   ir/gguf_parser.cpp | integration test: real GGUF metadata/tensors/graph parsing.
//   Manual (requires a GGUF file arg); intentionally excluded from ctest.
//   Run: ./tests_integration --real_model <path/to/model.gguf>
#include "tekom/ir/gguf_parser.h"
#include <iostream>
#include <fstream>
#include <vector>
#include <cstring>
#include <cassert>

using namespace tekom;

int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <gguf_file>" << std::endl;
        return 1;
    }
    
    std::string path = argv[1];
    std::cout << "Testing: " << path << std::endl;
    
    try {
        std::cout << "Getting metadata..." << std::flush;
        auto meta = GgufParser::get_metadata(path);
        std::cout << " OK (" << meta.size() << " entries)" << std::endl;
        
        std::cout << "Listing tensors..." << std::flush;
        auto tensors = GgufParser::list_tensors(path);
        std::cout << " OK (" << tensors.size() << " tensors)" << std::endl;
        
        std::cout << "First 10 tensors:" << std::endl;
        for (size_t i = 0; i < std::min(tensors.size(), size_t(10)); ++i) {
            std::cout << "  " << tensors[i] << std::endl;
        }
        
        std::cout << "Parsing full graph..." << std::flush;
        auto graph = GgufParser::parse(path);
        std::cout << " OK (" << graph.layers.size() << " layers)" << std::endl;
        
        if (!graph.layers.empty()) {
            auto& first = graph.layers[0];
            std::cout << "First layer: " << first.name << std::endl;
            std::cout << "  Weight data size: " << first.weight_data.size() << std::endl;
            if (!first.weight_shape.empty()) {
                std::cout << "  Shape: [";
                for (size_t i = 0; i < first.weight_shape.size(); ++i) {
                    std::cout << first.weight_shape[i];
                    if (i < first.weight_shape.size() - 1) std::cout << ", ";
                }
                std::cout << "]" << std::endl;
            }
        }
        
        std::cout << "\n=== SUCCESS ===" << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << std::endl;
        return 1;
    }
}
