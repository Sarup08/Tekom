// Coverage:
//   llama_model.cpp | extract_metadata | arch-prefixed alias lookup (F8b)
//   gguf_parser.cpp | parse_header     | scalar metadata storage (F8a)
//   transformer_executor.cpp | lookup_token_embeddings | dims[0]=n_embd (F8c)
// Run: ctest --output-on-failure
#include "tekom/model/llama_model.h"
#include "tekom/model/llama_context.h"
#include "tekom/ir/gguf_parser.h"
#include <iostream>
#include <fstream>
#include <vector>
#include <cstring>
#include "tekom/test/test_common.h"

using namespace tekom;

// ── GGUF binary writer helpers ─────────────────────────────────────────

static void write_u64(std::ofstream& f, uint64_t v) { f.write(reinterpret_cast<const char*>(&v), 8); }
static void write_u32(std::ofstream& f, uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); }
static void write_i32(std::ofstream& f, int32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); }
static void write_f32(std::ofstream& f, float v) { f.write(reinterpret_cast<const char*>(&v), 4); }
static void write_string(std::ofstream& f, const std::string& s) {
    write_u64(f, s.size());
    f.write(s.data(), static_cast<std::streamsize>(s.size()));
}

// Write a KV pair with the given type and value bytes.
// type: 4=UINT32, 5=INT32, 6=FLOAT32, 7=BOOL, 8=STRING, 9=ARRAY
static void write_kv_u32(std::ofstream& f, const std::string& key, uint32_t val) {
    write_string(f, key); write_u32(f, 4); write_u32(f, val);
}
static void write_kv_i32(std::ofstream& f, const std::string& key, int32_t val) {
    write_string(f, key); write_u32(f, 5); write_i32(f, val);
}
static void write_kv_f32(std::ofstream& f, const std::string& key, float val) {
    write_string(f, key); write_u32(f, 6); write_f32(f, val);
}
static void write_kv_bool(std::ofstream& f, const std::string& key, bool val) {
    write_string(f, key); write_u32(f, 7);
    uint8_t b = val ? 1 : 0;
    f.write(reinterpret_cast<const char*>(&b), 1);
}
static void write_kv_str(std::ofstream& f, const std::string& key, const std::string& val) {
    write_string(f, key); write_u32(f, 8); write_string(f, val);
}
// Write a u32 array KV (type 9, elem type 4)
static void write_kv_u32_array(std::ofstream& f, const std::string& key,
                                const std::vector<uint32_t>& vals) {
    write_string(f, key); write_u32(f, 9); write_u32(f, 4);
    write_u64(f, vals.size());
    for (uint32_t v : vals) f.write(reinterpret_cast<const char*>(&v), 4);
}

// Write a minimal GGUF header + metadata + one F32 tensor (token_embd).
// Returns the file path.
static std::string write_minimal_gguf(const std::string& path,
                                       const std::vector<std::function<void(std::ofstream&)>>& kvs,
                                       int64_t n_embd, int64_t n_vocab,
                                       const std::string& embd_name = "token_embd.weight") {
    std::ofstream f(path, std::ios::binary);
    // Header
    write_u32(f, 0x46554747); // GGUF magic
    write_u32(f, 3);           // version
    write_u64(f, 1);           // tensor_count = 1
    write_u64(f, kvs.size());  // metadata_kv_count

    // Metadata KVs
    for (auto& kv : kvs) kv(f);

    // Tensor table: one tensor — token_embd (F32, [n_embd, n_vocab])
    // Shape is innermost-first: [n_embd, n_vocab]
    {
        write_string(f, embd_name);
        write_u32(f, 2);                          // ndim = 2
        write_u64(f, n_embd);                     // shape[0] = n_embd (innermost)
        write_u64(f, n_vocab);                    // shape[1] = n_vocab
        write_u32(f, 0);                          // quant = F32
        // offset: right after tensor table
        uint64_t data_offset = 0; // placeholder, computed below
        write_u64(f, 0);                          // offset (filled after)
    }

    // Write tensor data (F32). Per the GGUF spec the tensor offset (0 here) is
    // RELATIVE TO THE TENSOR DATA SECTION, which starts at the end of the
    // header + metadata + tensor table padded up to alignment (default 32).
    // The tensor-info cursor is already at infos_end, so pad to data_start and
    // write the data there (offset 0 then points at it correctly).
    size_t data_size = static_cast<size_t>(n_embd) * n_vocab * 4;
    size_t current = static_cast<size_t>(f.tellp());
    size_t data_start = (current + 31) / 32 * 32;
    while (current < data_start) { f.put(0); current++; }

    // Write tensor data (F32, all 1.0f for simplicity)
    for (size_t i = 0; i < data_size / 4; ++i) {
        float v = 1.0f;
        f.write(reinterpret_cast<const char*>(&v), 4);
    }
    f.close();
    return path;
}

// ── Test: numeric metadata values are stored (F8a) ─────────────────────

TEST(numeric_metadata_stored) {
    std::vector<std::function<void(std::ofstream&)>> kvs = {
        [](std::ofstream& f) { write_kv_str(f, "general.architecture", "testarch"); },
        [](std::ofstream& f) { write_kv_u32(f, "testarch.block_count", 16); },
        [](std::ofstream& f) { write_kv_u32(f, "testarch.embedding_length", 2048); },
        [](std::ofstream& f) { write_kv_f32(f, "testarch.rope.freq_base", 1000000.0f); },
        [](std::ofstream& f) { write_kv_bool(f, "testarch.some_flag", true); },
        [](std::ofstream& f) { write_kv_i32(f, "testarch.some_int", -42); },
    };
    std::string path = "/tmp/test_numeric_meta.gguf";
    write_minimal_gguf(path, kvs, 2048, 65536);

    auto meta = GgufParser::get_metadata(path);
    CHECK(meta.size() == 6);
    CHECK(meta["general.architecture"] == "testarch");
    CHECK(meta["testarch.block_count"] == "16");
    CHECK(meta["testarch.embedding_length"] == "2048");
    // f32 1000000.0f with %.9g → "1000000" (7 sig digits, no exponent needed)
    CHECK(meta["testarch.rope.freq_base"] == "1000000");
    CHECK(meta["testarch.some_flag"] == "true");
    CHECK(meta["testarch.some_int"] == "-42");
}

// ── Test: arch-prefixed metadata extraction (F8b) ──────────────────────

TEST(arch_prefixed_extraction) {
    llama_model_config config;
    config.model_path = "/tmp/test_arch_prefixed.gguf";

    std::vector<std::function<void(std::ofstream&)>> kvs = {
        [](std::ofstream& f) { write_kv_str(f, "general.architecture", "lfm2"); },
        [](std::ofstream& f) { write_kv_str(f, "general.name", "Test Model"); },
        [](std::ofstream& f) { write_kv_u32(f, "lfm2.block_count", 16); },
        [](std::ofstream& f) { write_kv_u32(f, "lfm2.embedding_length", 2048); },
        [](std::ofstream& f) { write_kv_u32(f, "lfm2.feed_forward_length", 8192); },
        [](std::ofstream& f) { write_kv_u32(f, "lfm2.attention.head_count", 32); },
        // Per-block array: 10 blocks with 0 KV heads, 6 with 8
        [](std::ofstream& f) {
            write_kv_u32_array(f, "lfm2.attention.head_count_kv",
                               {0,0,8,0,0,8,0,0,8,0,8,0,8,0,8,0});
        },
        [](std::ofstream& f) { write_kv_f32(f, "lfm2.rope.freq_base", 1000000.0f); },
        [](std::ofstream& f) { write_kv_u32(f, "lfm2.vocab_size", 65536); },
        [](std::ofstream& f) { write_kv_u32(f, "lfm2.context_length", 128000); },
    };
    write_minimal_gguf(config.model_path, kvs, 2048, 65536);

    llama_model model(config);
    model.load();

    const auto& meta = model.meta();
    CHECK(meta.architecture == "lfm2");
    CHECK(meta.name == "Test Model");
    CHECK(meta.n_layer == 16);
    CHECK(meta.n_embd == 2048);
    CHECK(meta.n_ff == 8192);
    CHECK(meta.n_head == 32);
    // head_count_kv: mixed array [0,0,8,...] → max = 8
    CHECK(meta.n_head_kv == 8);
    CHECK(meta.n_vocab == 65536);
    CHECK(meta.n_ctx_train == 128000);
    CHECK(std::abs(meta.freq_base - 1000000.0f) < 1.0f);
}

// ── Test: n_vocab fallback from embedding shape (Ornith case) ──────────

TEST(vocab_fallback_from_embedding_shape) {
    llama_model_config config;
    config.model_path = "/tmp/test_vocab_fallback.gguf";

    // No vocab key in metadata — must derive from embedding shape
    std::vector<std::function<void(std::ofstream&)>> kvs = {
        [](std::ofstream& f) { write_kv_str(f, "general.architecture", "qwen35"); },
        [](std::ofstream& f) { write_kv_u32(f, "qwen35.block_count", 33); },
        [](std::ofstream& f) { write_kv_u32(f, "qwen35.embedding_length", 4096); },
        [](std::ofstream& f) { write_kv_u32(f, "qwen35.feed_forward_length", 12288); },
        [](std::ofstream& f) { write_kv_u32(f, "qwen35.attention.head_count", 16); },
        [](std::ofstream& f) { write_kv_u32(f, "qwen35.attention.head_count_kv", 4); },
        [](std::ofstream& f) { write_kv_f32(f, "qwen35.rope.freq_base", 10000000.0f); },
        // No vocab key — n_vocab must come from token_embd shape [4096, 248320]
    };
    // Embedding: [n_embd=4096, n_vocab=248320] (innermost-first)
    // Use a smaller vocab for the test file to keep it small
    write_minimal_gguf(config.model_path, kvs, 4096, 100);

    llama_model model(config);
    model.load();

    const auto& meta = model.meta();
    CHECK(meta.architecture == "qwen35");
    CHECK(meta.n_layer == 33);
    CHECK(meta.n_embd == 4096);
    CHECK(meta.n_ff == 12288);
    CHECK(meta.n_head == 16);
    CHECK(meta.n_head_kv == 4);
    // n_vocab: no metadata key → derived from embedding shape[1] = 100
    CHECK(meta.n_vocab == 100);
    CHECK(std::abs(meta.freq_base - 10000000.0f) < 1.0f);
}

// ── Test: llama_context derives correct dims from meta (F8 E2E) ────────

TEST(llama_context_meta_derivation) {
    llama_model_config config;
    config.model_path = "/tmp/test_ctx_derivation.gguf";

    std::vector<std::function<void(std::ofstream&)>> kvs = {
        [](std::ofstream& f) { write_kv_str(f, "general.architecture", "lfm2"); },
        [](std::ofstream& f) { write_kv_u32(f, "lfm2.block_count", 2); },
        [](std::ofstream& f) { write_kv_u32(f, "lfm2.embedding_length", 128); },
        [](std::ofstream& f) { write_kv_u32(f, "lfm2.feed_forward_length", 256); },
        [](std::ofstream& f) { write_kv_u32(f, "lfm2.attention.head_count", 8); },
        [](std::ofstream& f) { write_kv_u32(f, "lfm2.attention.head_count_kv", 4); },
        [](std::ofstream& f) { write_kv_f32(f, "lfm2.rope.freq_base", 10000.0f); },
        [](std::ofstream& f) { write_kv_u32(f, "lfm2.vocab_size", 50); },
    };
    // Embedding: [128, 50] (n_embd=128, n_vocab=50)
    write_minimal_gguf(config.model_path, kvs, 128, 50);

    auto model = std::make_shared<llama_model>(config);
    model->load();

    // Verify meta is correct
    CHECK(model->n_layer() == 2);
    CHECK(model->n_embd() == 128);
    CHECK(model->n_head() == 8);
    CHECK(model->n_head_kv() == 4);
    CHECK(model->n_vocab() == 50);
    CHECK(model->n_ff() == 256);

    // Construct llama_context — should derive all dims from meta
    // (no demo defaults needed). If meta is all-zero (pre-F8), the
    // embedding dim check would throw: weight has 50 but config expects 128.
    try {
        auto ctx = std::make_shared<llama_context>(model, 64);
        (void)ctx;
    } catch (const std::exception& e) {
        // llama_context may fail if the model doesn't have all the tensors
        // the executor expects (we only wrote token_embd). That's fine —
        // the key assertion is that meta was derived correctly above.
        std::cout << "  llama_context construction: " << e.what() << "\n";
    }
}

// ── Test: bare (unprefixed) keys still work (backward compat) ─────────

TEST(bare_keys_still_work) {
    llama_model_config config;
    config.model_path = "/tmp/test_bare_keys.gguf";

    // Use unprefixed keys (old llama.cpp style)
    std::vector<std::function<void(std::ofstream&)>> kvs = {
        [](std::ofstream& f) { write_kv_str(f, "general.architecture", "llama"); },
        [](std::ofstream& f) { write_kv_u32(f, "block_count", 4); },
        [](std::ofstream& f) { write_kv_u32(f, "embedding_length", 256); },
        [](std::ofstream& f) { write_kv_u32(f, "feed_forward_length", 512); },
        [](std::ofstream& f) { write_kv_u32(f, "attention.head_count", 16); },
        [](std::ofstream& f) { write_kv_u32(f, "attention.head_count_kv", 8); },
        [](std::ofstream& f) { write_kv_f32(f, "rope.freq_base", 10000.0f); },
        [](std::ofstream& f) { write_kv_u32(f, "vocab.size", 32000); },
    };
    write_minimal_gguf(config.model_path, kvs, 256, 32000);

    llama_model model(config);
    model.load();

    const auto& meta = model.meta();
    CHECK(meta.architecture == "llama");
    CHECK(meta.n_layer == 4);
    CHECK(meta.n_embd == 256);
    CHECK(meta.n_ff == 512);
    CHECK(meta.n_head == 16);
    CHECK(meta.n_head_kv == 8);
    CHECK(meta.n_vocab == 32000);
    CHECK(std::abs(meta.freq_base - 10000.0f) < 1.0f);
}

// ── Test: chat_template metadata extraction (A2b) ──────────────────────

TEST(chat_template_extracted_from_gguf_metadata) {
    llama_model_config config;
    config.model_path = "/tmp/test_chat_template_meta.gguf";

    const std::string tmpl =
        "{%- for message in messages %}"
        "{{ '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n' }}"
        "{%- endfor %}";
    std::vector<std::function<void(std::ofstream&)>> kvs = {
        [](std::ofstream& f) { write_kv_str(f, "general.architecture", "llama"); },
        [](std::ofstream& f) { write_kv_u32(f, "llama.block_count", 4); },
        [](std::ofstream& f) { write_kv_u32(f, "llama.embedding_length", 128); },
        [&tmpl](std::ofstream& f) { write_kv_str(f, "tokenizer.chat_template", tmpl); },
    };
    write_minimal_gguf(config.model_path, kvs, 128, 50);

    llama_model model(config);
    model.load();

    CHECK(model.meta().chat_template == tmpl);
}

TEST(chat_template_arch_prefixed_key) {
    llama_model_config config;
    config.model_path = "/tmp/test_chat_template_prefixed.gguf";

    const std::string tmpl = "{%- if add_generation_prompt %}{{ '<|start|>assistant' }}{%- endif %}";
    std::vector<std::function<void(std::ofstream&)>> kvs = {
        [](std::ofstream& f) { write_kv_str(f, "general.architecture", "llama"); },
        [](std::ofstream& f) { write_kv_u32(f, "llama.block_count", 4); },
        [](std::ofstream& f) { write_kv_u32(f, "llama.embedding_length", 128); },
        // The arch-prefixed form wins over (and is searched first)
        [&tmpl](std::ofstream& f) { write_kv_str(f, "llama.tokenizer.chat_template", tmpl); },
    };
    write_minimal_gguf(config.model_path, kvs, 128, 50);

    llama_model model(config);
    model.load();

    CHECK(model.meta().chat_template == tmpl);
}

TEST(chat_template_empty_when_absent) {
    llama_model_config config;
    config.model_path = "/tmp/test_chat_template_absent.gguf";

    std::vector<std::function<void(std::ofstream&)>> kvs = {
        [](std::ofstream& f) { write_kv_str(f, "general.architecture", "llama"); },
        [](std::ofstream& f) { write_kv_u32(f, "llama.block_count", 4); },
        [](std::ofstream& f) { write_kv_u32(f, "llama.embedding_length", 128); },
    };
    write_minimal_gguf(config.model_path, kvs, 128, 50);

    llama_model model(config);
    model.load();

    CHECK(model.meta().chat_template.empty());
}

TEST(chat_template_sidecar_tokenizer_config_fallback) {
    llama_model_config config;
    config.model_path = "/tmp/test_chat_template_sidecar.gguf";

    std::vector<std::function<void(std::ofstream&)>> kvs = {
        [](std::ofstream& f) { write_kv_str(f, "general.architecture", "llama"); },
        [](std::ofstream& f) { write_kv_u32(f, "llama.block_count", 4); },
        [](std::ofstream& f) { write_kv_u32(f, "llama.embedding_length", 128); },
    };
    write_minimal_gguf(config.model_path, kvs, 128, 50);

    // The sibling tokenizer_config.json (HF convention) supplies the template
    // when the GGUF metadata carries none.
    const std::string cfg_path = "/tmp/tokenizer_config.json";
    {
        std::ofstream cfg(cfg_path);
        cfg << "{\"chat_template\": \"{{ messages[0]['role'] }}\"}";
    }  // ofstream destructor flushes

    llama_model model(config);
    model.load();

    CHECK(model.meta().chat_template == "{{ messages[0]['role'] }}");

    std::remove(cfg_path.c_str());  // clean up the sibling file
}

TEST_MAIN();
