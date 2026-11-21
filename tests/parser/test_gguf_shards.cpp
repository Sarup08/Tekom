// Coverage:
//   gguf_parser.h | GgufParser | resolve_shards/parse_shards (split GGUF)
//   llama_model   | load/load_tokenizer when the user passes any shard of a set
//
// Split layout (verified against real HF/unsloth shards, .current_goal.md
// axis C): `<prefix>-<NNNNN>-of-<NNNNN>.gguf` siblings; shard 1 carries the
// metadata (often metadata-only, 0 tensors), each later shard lists only its
// own tensors. Every shard parses standalone.
// Run: ctest --output-on-failure
#include "tekom/ir/gguf_parser.h"
#include "tekom/model/llama_model.h"
#include "tekom/test/test_common.h"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

using namespace tekom;

namespace {

void w_u64(std::ofstream& f, uint64_t v) { f.write(reinterpret_cast<const char*>(&v), 8); }
void w_u32(std::ofstream& f, uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); }
void w_i64(std::ofstream& f, int64_t v) { f.write(reinterpret_cast<const char*>(&v), 8); }
void w_str(std::ofstream& f, const std::string& s) {
    w_u64(f, s.size());
    f.write(s.data(), static_cast<std::streamsize>(s.size()));
}

const std::string DIR = "/tmp/gguf_shards";

// Minimal valid GGUF: header + string KVs + n [4, 8] F32 tensors (128 B each,
// back to back). tensor_names empty = metadata-only shard (the real layout).
void write_gguf(const std::string& path,
                const std::vector<std::pair<std::string, std::string>>& kv,
                const std::vector<std::string>& tensor_names) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    w_u32(f, 0x46554747);           // magic
    w_u32(f, 2);                    // version
    w_u64(f, tensor_names.size());  // tensor count
    w_u64(f, kv.size());            // kv count
    for (auto& [k, v] : kv) {
        w_str(f, k);
        w_u32(f, 8);                // STRING
        w_str(f, v);
    }
    uint64_t off = 0;
    for (auto& name : tensor_names) {
        w_str(f, name);
        w_u32(f, 2);                // ndim
        w_i64(f, 4); w_i64(f, 8);   // [4, 8], innermost-first
        w_u32(f, 0);                // GGUF type F32
        w_u64(f, off);              // offset relative to the data section
        off += 128;
    }
    // Pad the header + tensor-info region up to the 32-aligned data start.
    const uint64_t infos_end = static_cast<uint64_t>(f.tellp());
    const uint64_t aligned = (infos_end + 31) / 32 * 32;
    for (uint64_t p = infos_end; p < aligned; ++p) f.put(0);
    for (size_t t = 0; t < tensor_names.size(); ++t) {
        std::vector<float> data(32, 1.0f + static_cast<float>(t));
        f.write(reinterpret_cast<const char*>(data.data()), 128);
    }
}

// Committed embedded-tokenizer fixture (arch llama, 0 tensors) — the shard-1
// stand-in, relative to the CWD (repo root or build/).
std::string fixture_bpe_path() {
    const char* candidates[] = {
        "tests/tokenizer/fixtures/gguf_embedded_bpe_nobos.gguf",
        "../tests/tokenizer/fixtures/gguf_embedded_bpe_nobos.gguf",
    };
    for (const char* c : candidates) {
        if (std::filesystem::exists(c)) return c;
    }
    return "";
}

} // namespace

// --- Group: resolve_shards ---

TEST(resolve_single_file) {
    auto s = GgufParser::resolve_shards("/tmp/plain.gguf");
    CHECK(s.size() == 1 && s[0] == "/tmp/plain.gguf");
    CHECK(GgufParser::resolve_shards("/tmp/model.bin").size() == 1);
    // Non-numeric suffix parts are not shard names.
    auto s3 = GgufParser::resolve_shards("/tmp/model-of-x.gguf");
    CHECK(s3.size() == 1 && s3[0] == "/tmp/model-of-x.gguf");
    // Index outside 1..total: not a member of a set → single file.
    auto s4 = GgufParser::resolve_shards("/tmp/model-00005-of-00002.gguf");
    CHECK(s4.size() == 1 && s4[0] == "/tmp/model-00005-of-00002.gguf");
    std::cout << " PASS" << std::endl;
}

TEST(resolve_split_set) {
    std::filesystem::remove_all(DIR);
    std::filesystem::create_directories(DIR);
    write_gguf(DIR + "/m-00001-of-00002.gguf", {{"general.architecture", "llama"}}, {});
    write_gguf(DIR + "/m-00002-of-00002.gguf", {{"general.architecture", "llama"}},
               {"token_embd.weight"});
    // Resolving from either shard yields the full set, index order.
    for (const char* from : {"00001", "00002"}) {
        auto s = GgufParser::resolve_shards(DIR + "/m-" + from + "-of-00002.gguf");
        CHECK(s.size() == 2);
        CHECK(s[0] == DIR + "/m-00001-of-00002.gguf");
        CHECK(s[1] == DIR + "/m-00002-of-00002.gguf");
    }
    std::cout << " PASS" << std::endl;
}

TEST(resolve_missing_shard_throws) {
    std::filesystem::remove_all(DIR);
    std::filesystem::create_directories(DIR);
    write_gguf(DIR + "/m-00001-of-00003.gguf", {{"k", "v"}}, {});
    write_gguf(DIR + "/m-00002-of-00003.gguf", {{"k", "v"}}, {"a.weight"});
    EXPECT_THROW(GgufParser::resolve_shards(DIR + "/m-00001-of-00003.gguf"),
                 std::runtime_error);
    std::cout << " PASS" << std::endl;
}

// --- Group: parse_shards merge ---

TEST(parse_shards_merges) {
    std::filesystem::remove_all(DIR);
    std::filesystem::create_directories(DIR);
    // Shard 1: metadata only. Shards 2/3: their own tensors, non-overlapping.
    write_gguf(DIR + "/m-00001-of-00003.gguf",
               {{"general.architecture", "llama"}, {"llama.block_count", "1"},
                {"llama.embedding_length", "4"}},
               {});
    write_gguf(DIR + "/m-00002-of-00003.gguf",
               {{"general.architecture", "llama"}},
               {"blk.0.attn_q.weight"});
    write_gguf(DIR + "/m-00003-of-00003.gguf", {},
               {"token_embd.weight", "output.weight"});
    auto g = GgufParser::parse_shards(DIR + "/m-00001-of-00003.gguf");
    CHECK(g.layers.size() == 3);
    CHECK(g.layers[0].name == "blk.0.attn_q.weight");
    CHECK(g.layers[1].name == "token_embd.weight");
    CHECK(g.layers[2].name == "output.weight");
    // Metadata flows from the first shard (numeric keys become bindings).
    CHECK(g.shape_bindings.count("llama.block_count") == 1);
    // outputs = last tensor in the merged order (logits convention).
    CHECK(g.outputs.size() == 1 && g.outputs[0] == "output.weight");
    // Data survived the merge (F32 eager dequant: 32 floats of 1.0).
    CHECK(g.layers[1].weight_data.size() == 32);
    CHECK(std::abs(g.layers[1].weight_data[0] - 1.0f) < 1e-6f);
    std::cout << " PASS" << std::endl;
}

TEST(parse_shards_duplicate_throws) {
    std::filesystem::remove_all(DIR);
    std::filesystem::create_directories(DIR);
    write_gguf(DIR + "/m-00001-of-00002.gguf", {}, {"dup.weight"});
    write_gguf(DIR + "/m-00002-of-00002.gguf", {}, {"dup.weight"});
    EXPECT_THROW(GgufParser::parse_shards(DIR + "/m-00001-of-00002.gguf"),
                 std::runtime_error);
    std::cout << " PASS" << std::endl;
}

// --- Group: llama_model end-to-end on a sharded path ---

TEST(llama_model_loads_split) {
    const std::string bpe = fixture_bpe_path();
    if (bpe.empty()) {
        std::cout << "[SKIP] bpe fixture missing" << std::endl;
        return;
    }
    std::filesystem::remove_all(DIR);
    std::filesystem::create_directories(DIR);
    // Shard 1 = the committed embedded-tokenizer fixture (metadata + tokenizer
    // live there — the real-world layout); shard 2 = the weight tensors.
    std::filesystem::copy_file(bpe, DIR + "/m-00001-of-00002.gguf",
                               std::filesystem::copy_options::overwrite_existing);
    write_gguf(DIR + "/m-00002-of-00002.gguf",
               {{"general.architecture", "llama"}, {"llama.embedding_length", "4"},
                {"llama.attention.head_count", "2"}, {"llama.block_count", "1"},
                {"llama.context_length", "8"}},
               {"token_embd.weight", "output.weight"});

    llama_model_config cfg;
    cfg.model_path = DIR + "/m-00002-of-00002.gguf";  // user passes a DATA shard
    llama_model model(cfg);
    model.load();
    CHECK(model.tensor_names().size() >= 2);
    CHECK(model.get_tensor_info("token_embd.weight") != nullptr);
    CHECK(model.get_tensor_info("output.weight") != nullptr);
    // Dims derived from token_embd [4, 8] (shard 2), vocab check passes.
    CHECK(model.meta().n_embd == 4);
    CHECK(model.meta().n_vocab == 8);
    // The embedded tokenizer (in shard 1) is reachable from a data shard.
    CHECK(model.load_tokenizer(cfg.model_path));
    CHECK(model.tokenizer_vocab_size() > 0);
    std::cout << " PASS" << std::endl;
}

TEST_MAIN();
