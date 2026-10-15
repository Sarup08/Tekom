// Coverage:
//   gguf_parser.h | GgufParser::get_metadata, GgufParser::parse | metadata extraction, weight parsing, error paths
// Run: ctest --output-on-failure
#include "tekom/ir/gguf_parser.h"
#include <iostream>
#include <fstream>
#include <vector>
#include <cstring>
#include "tekom/test/test_common.h"

using namespace tekom;

static void write_u64(std::ofstream& f, uint64_t v) { f.write(reinterpret_cast<const char*>(&v), 8); }
static void write_u32(std::ofstream& f, uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); }
static void write_i64(std::ofstream& f, int64_t v) { f.write(reinterpret_cast<const char*>(&v), 8); }
static void write_string(std::ofstream& f, const std::string& s) {
    write_u64(f, s.size());
    f.write(s.data(), static_cast<std::streamsize>(s.size()));
}

// --- Group: get_metadata stores arrays as JSON-like strings ---

TEST(bool_array_stored) {
    std::ofstream f("/tmp/t1.gguf", std::ios::binary);
    write_u32(f, 0x46554747); write_u32(f, 2); write_u64(f, 0); write_u64(f, 1);
    write_string(f, "k"); write_u32(f, 9); write_u32(f, 7); write_u64(f, 3);
    f.write("\x01\x00\x01", 3);
    f.close();
    auto meta = GgufParser::get_metadata("/tmp/t1.gguf");
    CHECK(meta.size() == 1);
    CHECK(meta["k"] == "[1,0,1]");
}

TEST(string_array_stored) {
    std::ofstream f("/tmp/t2.gguf", std::ios::binary);
    write_u32(f, 0x46554747); write_u32(f, 2); write_u64(f, 0); write_u64(f, 1);
    write_string(f, "k"); write_u32(f, 9); write_u32(f, 8); write_u64(f, 2);
    write_string(f, "hi"); write_string(f, "there");
    f.close();
    auto meta = GgufParser::get_metadata("/tmp/t2.gguf");
    CHECK(meta.size() == 1);
    CHECK(meta["k"] == "[\"hi\",\"there\"]");
}

TEST(mixed_arrays_stored) {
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
    CHECK(meta.size() == 6);
    CHECK(meta["a"] == "[1,2,3,4]");
    CHECK(meta["b"] == "[1,0,1,0,1]");
    CHECK(meta["c"] == "[\"x\",\"y\"]");
    CHECK(meta["d"] == "[1]");
    CHECK(meta["e"] == "[100]");
    CHECK(meta["f"] == "[3.14]");
}

// --- Group: error handling ---

TEST(truncated_file_throws) {
    std::ofstream f("/tmp/t4.gguf", std::ios::binary);
    write_u32(f, 0x46554747); write_u32(f, 2); write_u64(f, 0); write_u64(f, 1);
    write_string(f, "k"); write_u32(f, 9); write_u32(f, 7); write_u64(f, 1000);
    f.close();
    EXPECT_THROW(GgufParser::get_metadata("/tmp/t4.gguf"), std::runtime_error);
}

TEST(invalid_tensor_offset_throws) {
    std::ofstream f("/tmp/t5.gguf", std::ios::binary);
    write_u32(f, 0x46554747); write_u32(f, 2); write_u64(f, 1); write_u64(f, 0);
    write_string(f, "bad"); write_u32(f, 1); write_i64(f, 10); write_u32(f, 0);
    write_u64(f, 999999); write_u64(f, 40);
    f.close();
    EXPECT_THROW(GgufParser::parse("/tmp/t5.gguf"), std::runtime_error);
}

// --- Group: parse with weights ---

TEST(full_parse_with_weights) {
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
    CHECK(graph.layers[0].weight_data.size() == 16);
}

TEST_MAIN();
