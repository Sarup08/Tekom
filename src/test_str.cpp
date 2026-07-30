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
    std::cout << "Testing STRING array parsing..." << std::endl;
    
    // Create a GGUF file with STRING array
    std::ofstream f("/tmp/str_test.gguf", std::ios::binary);
    write_u32(f, 0x46554747); // magic
    write_u32(f, 2);           // version
    write_u64(f, 0);           // tensor_count
    write_u64(f, 1);           // metadata_count
    
    // STRING array with 2 elements
    write_string(f, "test.str_arr");
    write_u32(f, 9); // ARRAY type
    write_u32(f, 8); // STRING element type
    write_u64(f, 2); // 2 elements
    write_string(f, "hello");  // first string
    write_string(f, "world!"); // second string
    
    f.close();
    
    try {
        auto meta = GgufParser::get_metadata("/tmp/str_test.gguf");
        std::cout << "STRING array parsed successfully!" << std::endl;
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
