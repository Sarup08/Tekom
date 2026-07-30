#include "mlx_engine/ir/gguf_parser.h"
#include <iostream>
#include <fstream>
#include <vector>
#include <cstring>
#include <cassert>

using namespace mlx_engine;

void write_u64(std::ofstream& f, uint64_t v) { f.write(reinterpret_cast<const char*>(&v), 8); }
void write_u32(std::ofstream& f, uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); }
void write_i64(std::ofstream& f, int64_t v) { f.write(reinterpret_cast<const char*>(&v), 8); }
void write_string(std::ofstream& f, const std::string& s) {
    write_u64(f, s.size());
    f.write(s.data(), s.size());
}

int main() {
    std::cout << "Testing basic GGUF parsing..." << std::endl;
    
    // Create a simple GGUF file
    std::ofstream f("/tmp/simple.gguf", std::ios::binary);
    write_u32(f, 0x46554747); // magic
    write_u32(f, 2);           // version
    write_u64(f, 0);           // tensor_count
    write_u64(f, 1);           // metadata_count
    
    write_string(f, "model.name");
    write_u32(f, 8); // STRING type
    write_string(f, "test_model");
    
    f.close();
    
    try {
        auto meta = GgufParser::get_metadata("/tmp/simple.gguf");
        std::cout << "Metadata parsed successfully!" << std::endl;
        for (auto& [k, v] : meta) {
            std::cout << "  " << k << " = " << v << std::endl;
        }
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
    
    std::cout << "Test passed!" << std::endl;
    return 0;
}
