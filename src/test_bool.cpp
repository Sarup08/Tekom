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
    std::cout << "Testing BOOL array parsing..." << std::endl;
    
    // Create a GGUF file with BOOL array
    std::ofstream f("/tmp/bool_test.gguf", std::ios::binary);
    write_u32(f, 0x46554747); // magic
    write_u32(f, 2);           // version
    write_u64(f, 0);           // tensor_count
    write_u64(f, 1);           // metadata_count
    
    // BOOL array with 3 elements
    write_string(f, "test.bool_arr");
    write_u32(f, 9); // ARRAY type
    write_u32(f, 7); // BOOL element type
    write_u64(f, 3); // 3 elements
    f.write("\x01\x00\x01", 3); // 3 BOOL values (1 byte each)
    
    f.close();
    
    try {
        auto meta = GgufParser::get_metadata("/tmp/bool_test.gguf");
        std::cout << "BOOL array parsed successfully!" << std::endl;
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
