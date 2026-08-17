#include "tekom/ir/gguf_parser.h"
#include <iostream>
#include <fstream>
#include <vector>
#include <cstring>
#include <cassert>

using namespace tekom;

void write_u64(std::ofstream& f, uint64_t v) { f.write(reinterpret_cast<const char*>(&v), 8); }
void write_u32(std::ofstream& f, uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); }
void write_i64(std::ofstream& f, int64_t v) { f.write(reinterpret_cast<const char*>(&v), 8); }
void write_string(std::ofstream& f, const std::string& s) {
    write_u64(f, s.size());
    f.write(s.data(), s.size());
}

int main() {
    std::cout << "Test 1: BOOL array..." << std::flush;
    {
        std::ofstream f("/tmp/t1.gguf", std::ios::binary);
        write_u32(f, 0x46554747); write_u32(f, 2); write_u64(f, 0); write_u64(f, 1);
        write_string(f, "k"); write_u32(f, 9); write_u32(f, 7); write_u64(f, 3);
        f.write("\x01\x00\x01", 3);
        f.close();
        auto meta = GgufParser::get_metadata("/tmp/t1.gguf");
        assert(meta.size() == 1); // BOOL arrays are now stored as JSON
        assert(meta["k"] == "[1,0,1]");
    }
    std::cout << " PASS" << std::endl;

    std::cout << "Test 2: STRING array..." << std::flush;
    {
        std::ofstream f("/tmp/t2.gguf", std::ios::binary);
        write_u32(f, 0x46554747); write_u32(f, 2); write_u64(f, 0); write_u64(f, 1);
        write_string(f, "k"); write_u32(f, 9); write_u32(f, 8); write_u64(f, 2);
        write_string(f, "hi"); write_string(f, "there");
        f.close();
        auto meta = GgufParser::get_metadata("/tmp/t2.gguf");
        assert(meta.size() == 1);
    }
    std::cout << " PASS" << std::endl;

    std::cout << "Done" << std::endl;
    return 0;
}
