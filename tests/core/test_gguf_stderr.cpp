// Coverage:
//   gguf_parser.h | GgufParser::get_metadata | BOOL-array metadata (stderr-traced smoke)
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
static void write_string(std::ofstream& f, const std::string& s) {
    write_u64(f, s.size());
    f.write(s.data(), static_cast<std::streamsize>(s.size()));
}

TEST(gguf_parse_smoke) {
    std::cerr << "Starting..." << std::flush;

    std::ofstream f("/tmp/t.gguf", std::ios::binary);
    write_u32(f, 0x46554747);
    write_u32(f, 2);
    write_u64(f, 0);
    write_u64(f, 1);
    write_string(f, "k");
    write_u32(f, 9);
    write_u32(f, 7);
    write_u64(f, 3);
    f.write("\x01\x00\x01", 3);
    f.close();

    std::cerr << "File written" << std::flush;

    auto meta = GgufParser::get_metadata("/tmp/t.gguf");

    std::cerr << "Parsed" << std::flush;
    std::cout << "meta size: " << meta.size() << std::endl;
    CHECK(meta.size() == 1);
}

TEST_MAIN();
