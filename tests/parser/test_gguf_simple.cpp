// Coverage:
//   gguf_parser.h | GgufParser | get_metadata/parse on minimal GGUF arrays
// Run: ctest --output-on-failure
#include "tekom/ir/gguf_parser.h"
#include <iostream>
#include <fstream>
#include <vector>
#include <cstring>
#include <string>
#include <cstdlib>
#include "tekom/test/test_common.h"

using namespace tekom;

enum GgufFieldType : uint32_t {
    UINT8 = 0, INT8 = 1, UINT16 = 2, INT16 = 3,
    UINT32 = 4, INT32 = 5, FLOAT32 = 6, BOOL = 7,
    STRING = 8, ARRAY = 9, UINT64 = 10, INT64 = 11, FLOAT64 = 12,
};

void write_u64(std::ofstream& f, uint64_t v) { f.write(reinterpret_cast<const char*>(&v), 8); }
void write_u32(std::ofstream& f, uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); }
void write_i64(std::ofstream& f, int64_t v) { f.write(reinterpret_cast<const char*>(&v), 8); }
void write_string(std::ofstream& f, const std::string& s) {
    write_u64(f, s.size());
    f.write(s.data(), static_cast<std::streamsize>(s.size()));
}

// --- Group: metadata extraction ---

TEST(bool_array) {
    std::cout << "1. BOOL array..." << std::flush;
    std::ofstream f("/tmp/t1.gguf", std::ios::binary);
    write_u32(f, 0x46554747); write_u32(f, 2); write_u64(f, 0); write_u64(f, 1);
    write_string(f, "k"); write_u32(f, ARRAY); write_u32(f, BOOL); write_u64(f, 3);
    f.write("\x01\x00\x01", 3);
    f.close();
    auto meta = GgufParser::get_metadata("/tmp/t1.gguf");
    CHECK(meta.size() == 1);
    std::cout << " PASS" << std::endl;
}

TEST(string_array) {
    std::cout << "2. STRING array..." << std::flush;
    std::ofstream f("/tmp/t2.gguf", std::ios::binary);
    write_u32(f, 0x46554747); write_u32(f, 2); write_u64(f, 0); write_u64(f, 1);
    write_string(f, "k"); write_u32(f, ARRAY); write_u32(f, STRING); write_u64(f, 2);
    write_string(f, "hi"); write_string(f, "there");
    f.close();
    auto meta = GgufParser::get_metadata("/tmp/t2.gguf");
    CHECK(meta.size() == 1);
    std::cout << " PASS" << std::endl;
}

TEST(mixed_arrays) {
    std::cout << "3. Mixed arrays..." << std::flush;
    std::ofstream f("/tmp/t3.gguf", std::ios::binary);
    write_u32(f, 0x46554747); write_u32(f, 2); write_u64(f, 0); write_u64(f, 6);
    write_string(f, "a"); write_u32(f, ARRAY); write_u32(f, UINT8); write_u64(f, 4);
    f.write("\x01\x02\x03\x04", 4);
    write_string(f, "b"); write_u32(f, ARRAY); write_u32(f, BOOL); write_u64(f, 5);
    f.write("\x01\x00\x01\x00\x01", 5);
    write_string(f, "c"); write_u32(f, ARRAY); write_u32(f, STRING); write_u64(f, 2);
    write_string(f, "x"); write_string(f, "y");
    write_string(f, "d"); write_u32(f, ARRAY); write_u32(f, FLOAT32); write_u64(f, 1);
    float v = 1.0f; f.write(reinterpret_cast<const char*>(&v), 4);
    write_string(f, "e"); write_u32(f, ARRAY); write_u32(f, UINT64); write_u64(f, 1);
    uint64_t u = 100; f.write(reinterpret_cast<const char*>(&u), 8);
    write_string(f, "f"); write_u32(f, ARRAY); write_u32(f, FLOAT64); write_u64(f, 1);
    double d = 3.14; f.write(reinterpret_cast<const char*>(&d), 8);
    f.close();
    auto meta = GgufParser::get_metadata("/tmp/t3.gguf");
    CHECK(meta.size() == 6);
    std::cout << " PASS" << std::endl;
}

// --- Group: error handling ---

TEST(truncated) {
    std::cout << "4. Truncated file..." << std::flush;
    std::ofstream f("/tmp/t4.gguf", std::ios::binary);
    write_u32(f, 0x46554747); write_u32(f, 2); write_u64(f, 0); write_u64(f, 1);
    write_string(f, "k"); write_u32(f, ARRAY); write_u32(f, BOOL); write_u64(f, 1000);
    f.close();
    EXPECT_THROW(GgufParser::get_metadata("/tmp/t4.gguf"), std::runtime_error);
    std::cout << " PASS" << std::endl;
}

TEST(invalid_offset) {
    std::cout << "5. Invalid tensor offset..." << std::flush;
    std::ofstream f("/tmp/t5.gguf", std::ios::binary);
    write_u32(f, 0x46554747); write_u32(f, 2); write_u64(f, 1); write_u64(f, 0);
    write_string(f, "bad"); write_u32(f, 1); write_i64(f, 10); write_u32(f, 0);
    write_u64(f, 999999); write_u64(f, 40);
    f.close();
    EXPECT_THROW(GgufParser::parse("/tmp/t5.gguf"), std::runtime_error);
    std::cout << " PASS" << std::endl;
}

TEST(full_parse) {
    std::cout << "6. Full parse..." << std::flush;
    std::ofstream f("/tmp/t6.gguf", std::ios::binary);
    write_u32(f, 0x46554747); write_u32(f, 2); write_u64(f, 1); write_u64(f, 0);
    write_string(f, "w"); write_u32(f, 2); write_i64(f, 4); write_i64(f, 4); write_u32(f, 0);
    write_u64(f, 0);  // offset relative to the tensor data section (per GGUF spec)
    // Pad the 65-byte header+tensor-info region up to the 32-aligned data start (96).
    for (int p = 65; p < 96; ++p) f.put(0);
    std::vector<float> data(16, 1.0f);
    f.write(reinterpret_cast<const char*>(data.data()), 64);
    f.close();
    auto graph = GgufParser::parse("/tmp/t6.gguf");
    CHECK(graph.layers.size() == 1);
    std::cout << " PASS" << std::endl;
}

TEST_MAIN();
