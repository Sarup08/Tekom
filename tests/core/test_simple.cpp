// Coverage:
//   gguf_parser.h | GgufParser::get_metadata | STRING scalar parsing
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

// --- Group: STRING scalar parsing ---

TEST(string_scalar_smoke) {
    std::ofstream f("/tmp/simple.gguf", std::ios::binary);
    write_u32(f, 0x46554747); write_u32(f, 2); write_u64(f, 0); write_u64(f, 1);
    write_string(f, "model.name"); write_u32(f, 8); write_string(f, "test_model");
    f.close();
    auto meta = GgufParser::get_metadata("/tmp/simple.gguf");
    CHECK(meta.size() == 1);
    CHECK(meta["model.name"] == "test_model");
}

TEST_MAIN();
