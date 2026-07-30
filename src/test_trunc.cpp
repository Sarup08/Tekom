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
    std::cout << "Testing truncated file error handling..." << std::endl;
    
    // Create a truncated GGUF file
    std::ofstream f("/tmp/trunc_test.gguf", std::ios::binary);
    write_u32(f, 0x46554747); // magic
    write_u32(f, 2);           // version
    write_u64(f, 0);           // tensor_count
    write_u64(f, 1);           // metadata_count
    
    write_string(f, "test.key");
    write_u32(f, 9); // ARRAY type
    write_u32(f, 7); // BOOL element type
    write_u64(f, 1000); // claims 1000 elements but no data follows
    
    f.close();
    
    try {
        auto meta = GgufParser::get_metadata("/tmp/trunc_test.gguf");
        std::cerr << "ERROR: Should have thrown!" << std::endl;
        return 1;
    } catch (const std::runtime_error& e) {
        std::cout << "Got expected error: " << e.what() << std::endl;
        std::cout << "Test passed!" << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Got unexpected error type: " << e.what() << std::endl;
        return 1;
    }
}
