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
    std::cout << "=== GGUF Parser Tests ===" << std::endl;

    // Test 1: BOOL array
    std::cout << "Test 1: BOOL array..." << std::flush;
    {
        std::ofstream f("/tmp/t1.gguf", std::ios::binary);
        write_u32(f, 0x46554747); write_u32(f, 2); write_u64(f, 0); write_u64(f, 1);
        write_string(f, "k"); write_u32(f, 9); write_u32(f, 7); write_u64(f, 3);
        f.write("\x01\x00\x01", 3);
        f.close();
        auto meta = GgufParser::get_metadata("/tmp/t1.gguf");
        assert(meta.size() == 1); // BOOL arrays stored as JSON
        assert(meta["k"] == "[1,0,1]");
    }
    std::cout << " PASS" << std::endl;

    // Test 2: STRING array (arrays are skipped, not stored)
    std::cout << "Test 2: STRING array..." << std::flush;
    {
        std::ofstream f("/tmp/t2.gguf", std::ios::binary);
        write_u32(f, 0x46554747); write_u32(f, 2); write_u64(f, 0); write_u64(f, 1);
        write_string(f, "k"); write_u32(f, 9); write_u32(f, 8); write_u64(f, 2);
        write_string(f, "hi"); write_string(f, "there");
        f.close();
        auto meta = GgufParser::get_metadata("/tmp/t2.gguf");
        assert(meta.size() == 1); // STRING arrays stored as JSON
        assert(meta["k"] == "[\"hi\",\"there\"]");
    }
    std::cout << " PASS" << std::endl;

    // Test 3: Mixed array types (all arrays skipped)
    std::cout << "Test 3: Mixed arrays..." << std::flush;
    {
        std::ofstream f("/tmp/t3.gguf", std::ios::binary);
        write_u32(f, 0x46554747); write_u32(f, 2); write_u64(f, 0); write_u64(f, 6);
        write_string(f, "a"); write_u32(f, 9); write_u32(f, 0); write_u64(f, 4);
        f.write("\x01\x02\x03\x04", 4);
        write_string(f, "b"); write_u32(f, 9); write_u32(f, 7); write_u64(f, 5);
        f.write("\x01\x00\x01\x00\x01", 5);
        write_string(f, "c"); write_u32(f, 9); write_u32(f, 8); write_u64(f, 2);
        write_string(f, "x"); write_string(f, "y");
        write_string(f, "d"); write_u32(f, 9); write_u32(f, 6); write_u64(f, 1);
        float v = 1.0f; f.write(reinterpret_cast<const char*>(&v), 4);
        write_string(f, "e"); write_u32(f, 9); write_u32(f, 10); write_u64(f, 1);
        uint64_t u = 100; f.write(reinterpret_cast<const char*>(&u), 8);
        write_string(f, "f"); write_u32(f, 9); write_u32(f, 12); write_u64(f, 1);
        double d = 3.14; f.write(reinterpret_cast<const char*>(&d), 8);
        f.close();
        auto meta = GgufParser::get_metadata("/tmp/t3.gguf");
        assert(meta.size() == 6); // all array types stored
        assert(meta["a"] == "[1,2,3,4]");
        assert(meta["b"] == "[1,0,1,0,1]");
        assert(meta["c"] == "[\"x\",\"y\"]");
        assert(meta["d"] == "[1]");
        assert(meta["e"] == "[100]");
        assert(meta["f"] == "[3.14]");
    }
    std::cout << " PASS" << std::endl;

    // Test 4: Truncated file
    std::cout << "Test 4: Truncated file..." << std::flush;
    {
        std::ofstream f("/tmp/t4.gguf", std::ios::binary);
        write_u32(f, 0x46554747); write_u32(f, 2); write_u64(f, 0); write_u64(f, 1);
        write_string(f, "k"); write_u32(f, 9); write_u32(f, 7); write_u64(f, 1000);
        f.close();
        bool threw = false;
        try { GgufParser::get_metadata("/tmp/t4.gguf"); }
        catch (const std::runtime_error&) { threw = true; }
        assert(threw);
    }
    std::cout << " PASS" << std::endl;

    // Test 5: Invalid tensor offset
    std::cout << "Test 5: Invalid tensor offset..." << std::flush;
    {
        std::ofstream f("/tmp/t5.gguf", std::ios::binary);
        write_u32(f, 0x46554747); write_u32(f, 2); write_u64(f, 1); write_u64(f, 0);
        write_string(f, "bad"); write_u32(f, 1); write_i64(f, 10); write_u32(f, 0);
        write_u64(f, 999999); write_u64(f, 40);
        f.close();
        bool threw = false;
        try { GgufParser::parse("/tmp/t5.gguf"); }
        catch (const std::runtime_error&) { threw = true; }
        assert(threw);
    }
    std::cout << " PASS" << std::endl;

    // Test 6: Full parse with weights
    std::cout << "Test 6: Full parse..." << std::flush;
    {
        std::ofstream f("/tmp/t6.gguf", std::ios::binary);
        write_u32(f, 0x46554747); write_u32(f, 2); write_u64(f, 1); write_u64(f, 0);
        write_string(f, "w"); write_u32(f, 2); write_i64(f, 4); write_i64(f, 4); write_u32(f, 0);
        write_u64(f, 24); write_u64(f, 64);
        std::vector<float> data(16, 1.0f);
        f.write(reinterpret_cast<const char*>(data.data()), 64);
        f.close();
        auto graph = GgufParser::parse("/tmp/t6.gguf");
        assert(graph.layers.size() == 1);
        assert(graph.layers[0].weight_data.size() == 16);
    }
    std::cout << " PASS" << std::endl;

    std::cout << "\n=== All tests passed! ===" << std::endl;
    return 0;
}
