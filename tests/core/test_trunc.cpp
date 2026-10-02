// Coverage:
//   gguf_parser.h | GgufParser::get_metadata | truncated file error handling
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

// --- Group: truncated file error handling ---

TEST(truncated_file_throws_smoke) {
    std::ofstream f("/tmp/trunc_test.gguf", std::ios::binary);
    write_u32(f, 0x46554747); write_u32(f, 2); write_u64(f, 0); write_u64(f, 1);
    write_string(f, "test.key"); write_u32(f, 9); write_u32(f, 7); write_u64(f, 1000);
    f.close();
    EXPECT_THROW(GgufParser::get_metadata("/tmp/trunc_test.gguf"), std::runtime_error);
}

TEST_MAIN();
