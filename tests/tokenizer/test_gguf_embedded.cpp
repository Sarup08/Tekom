// GGUF-embedded tokenizer (B11): GgufParser string/float array accessors,
// Tokenizer::from_gguf (byte-BPE presets, bert WPM, vocab_only) and the
// no-sidecar from_gguf_file path (llama_model::load_tokenizer falls back to
// it). Mini fixtures are hand-verifiable byte-BPE GGUFs (see
// gen_gguf_embedded_corpus.py); the real-model cross-checks compare the
// GGUF-embedded build against HF-sidecar wheel ids pinned in the corpus and
// self-skip when the local GGUF is missing:
//   - MiniCPM5-1B (model=gpt2, pre=llama-bpe, 1.1GB)
//   - nomic-embed-text-v1.5 (model=bert WPM, scores, 139MB)
//   - Qwen3.5-4B (model=gpt2, pre=qwen35, 2.8GB)
//
// Regenerate fixtures: /opt/anaconda3/bin/python3
//   tests/tokenizer/fixtures/gen_gguf_embedded_corpus.py

#include "tekom/ir/gguf_parser.h"
#include "tekom/test/test_common.h"
#include "tekom/tokenizer/json_parser.h"
#include "tekom/tokenizer/tokenizer.h"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace tekom;

namespace {

std::string read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return "";
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// Committed fixtures, relative to the CWD (repo root or build/).
std::string fixture_path(const std::string& name) {
    const char* candidates[] = {"tests/tokenizer/fixtures",
                                "../tests/tokenizer/fixtures"};
    for (const char* dir : candidates) {
        const std::string path = std::string(dir) + "/" + name;
        if (!read_file(path).empty()) return path;
    }
    return "";
}

std::string corpus_path() { return fixture_path("gguf_embedded_corpus.json"); }

std::vector<uint32_t> ids_vec(const JsonValue& v) {
    std::vector<uint32_t> out;
    for (const auto& x : v.as_array()) {
        out.push_back(static_cast<uint32_t>(x.as_int()));
    }
    return out;
}

std::vector<std::string> str_vec(const JsonValue& v) {
    std::vector<std::string> out;
    for (const auto& x : v.as_array()) out.push_back(x.as_string());
    return out;
}

std::string ids_str(const std::vector<uint32_t>& ids) {
    std::string out;
    for (uint32_t id : ids) out += std::to_string(id) + " ";
    return out;
}

// Runs the corpus oracle section for one real model: from_gguf_file on the
// local GGUF must match the HF-sidecar wheel ids. Returns false to skip.
template <typename Check>
bool run_real(const std::string& corpus, const std::string& name,
              size_t want_vocab, const Check& check) {
    if (corpus.empty()) {
        std::cout << "[SKIP] gguf_embedded: " << name
                  << " corpus missing" << std::endl;
        return false;
    }
    const JsonValue c = JsonParser::parse(read_file(corpus));
    if (!c.has_key("real") || !c["real"].as_object().count(name)) {
        std::cout << "[SKIP] gguf_embedded: " << name
                  << " oracle section missing" << std::endl;
        return false;
    }
    const JsonValue& r = c["real"].as_object().at(name);
    const std::string gguf = r["gguf"].as_string();
    if (!std::filesystem::exists(gguf)) {
        std::cout << "[SKIP] gguf_embedded: " << name
                  << " local GGUF missing" << std::endl;
        return false;
    }
    auto t = Tokenizer::from_gguf_file(gguf);
    if (want_vocab) CHECK(t->vocab_size() == want_vocab);
    size_t failures = 0;
    for (const auto& tv : r["texts"].as_object()) {
        const std::vector<uint32_t> want = ids_vec(tv.second);
        const std::vector<uint32_t> got = check(t, tv.first);
        if (got != want) {
            ++failures;
            std::cerr << "  " << name << " mismatch: " << tv.first
                      << "\n    expected: " << ids_str(want)
                      << "\n    got:      " << ids_str(got) << std::endl;
        }
    }
    CHECK(failures == 0);
    return true;
}

}  // namespace

// ---------------------------------------------------------------------------
// GgufParser array accessors
// ---------------------------------------------------------------------------

TEST(gguf_embedded_parser_string_arrays) {
    const std::string corpus = corpus_path();
    const std::string nobos = fixture_path("gguf_embedded_bpe_nobos.gguf");
    const std::string nasty = fixture_path("gguf_embedded_nasty.gguf");
    if (corpus.empty() || nobos.empty() || nasty.empty()) {
        std::cout << "[SKIP] gguf_embedded: fixtures missing" << std::endl;
        return;
    }
    const JsonValue c = JsonParser::parse(read_file(corpus));

    // Tokens and merges survive the string-array flattening verbatim.
    CHECK(GgufParser::get_string_array(nobos, "tokenizer.ggml.tokens") ==
          str_vec(c["tokens"]));
    CHECK(GgufParser::get_string_array(nobos, "tokenizer.ggml.merges") ==
          str_vec(c["merges"]));

    // The nasty file round-trips commas, quotes, backslashes, newlines and
    // non-ASCII (the flattener only escapes " and \).
    CHECK(GgufParser::get_string_array(nasty, "tokenizer.ggml.tokens") ==
          str_vec(c["nasty"]));

    // Absent / non-array keys throw.
    EXPECT_THROW(GgufParser::get_string_array(nobos, "tokenizer.ggml.scores"),
                 std::runtime_error);
    EXPECT_THROW(GgufParser::get_float_array(nobos, "tokenizer.ggml.tokens"),
                 std::runtime_error);
    EXPECT_THROW(GgufParser::get_string_array(nobos, "no.such.key"),
                 std::runtime_error);
}

// ---------------------------------------------------------------------------
// from_gguf: mini byte-BPE (MiniCPM5-style) + add_bos flag semantics
// ---------------------------------------------------------------------------

TEST(gguf_embedded_bpe_mini_vocab) {
    const std::string corpus = corpus_path();
    const std::string nobos = fixture_path("gguf_embedded_bpe_nobos.gguf");
    const std::string bos = fixture_path("gguf_embedded_bpe_bos.gguf");
    if (corpus.empty() || nobos.empty() || bos.empty()) {
        std::cout << "[SKIP] gguf_embedded: fixtures missing" << std::endl;
        return;
    }
    const JsonValue c = JsonParser::parse(read_file(corpus));

    auto t_nobos = Tokenizer::from_gguf_file(nobos);
    auto t_bos = Tokenizer::from_gguf_file(bos);
    CHECK(t_nobos->type() == "bpe");
    CHECK(t_nobos->vocab_size() == c["tokens"].as_array().size());

    size_t failures = 0;
    for (const auto& tv : c["texts"].as_object()) {
        const std::string& text = tv.first;
        const std::vector<uint32_t> want_nobos = ids_vec(tv.second["nobos"]);
        const std::vector<uint32_t> want_bos = ids_vec(tv.second["bos"]);

        const std::vector<uint32_t> got_nobos = t_nobos->encode(text);
        if (got_nobos != want_nobos) {
            ++failures;
            std::cerr << "  nobos mismatch: " << text << "\n    expected: "
                      << ids_str(want_nobos) << "\n    got:      "
                      << ids_str(got_nobos) << std::endl;
        }
        const std::vector<uint32_t> got_bos = t_bos->encode(text);
        if (got_bos != want_bos) {
            ++failures;
            std::cerr << "  bos mismatch: " << text << "\n    expected: "
                      << ids_str(want_bos) << "\n    got:      "
                      << ids_str(got_bos) << std::endl;
        }
        // Decode round-trip (nobos).
        const std::string round = t_nobos->decode(got_nobos);
        if (round != text) {
            ++failures;
            std::cerr << "  decode mismatch: " << text << " -> " << round
                      << std::endl;
        }
    }
    // add_bos=true with bos id 0: the core pushes the id directly
    // (the orchestrator's id>0 guard would drop it).
    CHECK(t_bos->encode("hello world").front() == 0u);
    // Decode does not strip an id-0 BOS (llama.cpp also emits "<s>").
    CHECK(t_bos->decode(t_bos->encode("hello world")) == "<s>hello world");
    CHECK(failures == 0);
}

// ---------------------------------------------------------------------------
// from_gguf: error edges + special-id range checks
// ---------------------------------------------------------------------------

TEST(gguf_embedded_bpe_error_edges) {
    auto data = [](std::string model, std::string pre) {
        Tokenizer::GgufTokenizerData d;
        d.model = std::move(model);
        d.pre = std::move(pre);
        d.tokens = {"a", "b", "c"};
        d.merges = {"a b"};
        return d;
    };

    EXPECT_THROW(Tokenizer::from_gguf(data("gpt2", "seed-coder")),
                 std::runtime_error);  // unknown pre-tokenizer
    EXPECT_THROW(Tokenizer::from_gguf(data("t5", "")),
                 std::runtime_error);  // unsupported model
    {
        auto d = data("llama", "");
        d.scores = {-1000.0f, -1000.0f, -1000.0f};
        EXPECT_THROW(Tokenizer::from_gguf(d), std::runtime_error);  // SPM
    }
    {
        auto d = data("gpt2", "llama-bpe");
        d.tokens.clear();
        EXPECT_THROW(Tokenizer::from_gguf(d), std::runtime_error);  // empty
    }
    {
        auto d = data("gpt2", "llama-bpe");
        d.merges = {"nospace"};
        EXPECT_THROW(Tokenizer::from_gguf(d), std::runtime_error);
    }
    // Out-of-range special ids are treated as absent (no throw).
    {
        auto d = data("gpt2", "llama-bpe");
        d.merges = {};  // (a b) would create an out-of-vocab "ab" piece
        d.bos_id = 999;
        auto t = Tokenizer::from_gguf(d);
        CHECK(t->encode("abc").size() == 3u);  // no bogus BOS
    }
}

// ---------------------------------------------------------------------------
// from_gguf: deepseek-llm preset (llama.cpp DEEPSEEK_LLM, six regexes)
// ---------------------------------------------------------------------------

TEST(gguf_embedded_deepseek_llm_preset) {
    // The DeepSeek-V2-Lite GGUF carries pre='deepseek-llm'; before the preset
    // existed, from_gguf threw "unknown pre-tokenizer". The synthetic vocab
    // is only enough to prove the preset constructs (the regex set loads and
    // partitions) — the real end-to-end check is the DeepSeek-V2-Lite smoke.
    Tokenizer::GgufTokenizerData d;
    d.model = "gpt2";
    d.pre = "deepseek-llm";
    d.tokens = {"a", "b", "c"};
    d.merges = {};
    auto t = Tokenizer::from_gguf(d);
    CHECK(t->vocab_size() == 3u);
    auto ids = t->encode("abc");
    CHECK(ids.size() > 0u);
}

// ---------------------------------------------------------------------------
// from_gguf: vocab_only
// ---------------------------------------------------------------------------

TEST(gguf_embedded_vocab_only) {
    Tokenizer::GgufTokenizerData d;
    d.model = "vocab_only";
    d.tokens = {"a", "b", "\xc3\xa9"};  // é
    auto t = Tokenizer::from_gguf(d);
    CHECK(t->type() == "vocab_only");
    CHECK(t->vocab_size() == 3u);
    const std::vector<uint32_t> ids = t->encode("ab\xc3\xa9");
    REQUIRE(ids == (std::vector<uint32_t>{0, 1, 2}));
    CHECK(t->decode(ids) == "ab\xc3\xa9");
    EXPECT_THROW(t->encode("z"), std::runtime_error);  // OOV code point
}

// ---------------------------------------------------------------------------
// from_gguf: bert WPM (phantom space, drop-word-on-OOV, flags)
// ---------------------------------------------------------------------------

TEST(gguf_embedded_bert_wpm) {
    auto data = [](bool add_bos_set, bool add_bos) {
        Tokenizer::GgufTokenizerData d;
        d.model = "bert";
        d.tokens = {"[PAD]", "[UNK]", "[CLS]", "[SEP]",
                    "\xe2\x96\x81hello",   // ▁hello
                    "\xe2\x96\x81w",       // ▁w
                    "##ord",
                    "\xe2\x96\x81x"};      // ▁x
        d.bos_id = 2;
        d.eos_id = 3;
        d.unk_id = 1;
        d.sep_id = 3;
        d.add_bos_set = add_bos_set;
        d.add_bos = add_bos;
        return d;
    };

    auto t = Tokenizer::from_gguf(data(false, false));
    CHECK(t->type() == "wordpiece");

    // "world": "▁w" matches, then the raw continuation "orld" matches
    // nothing in the vocab: the WPM scheme discards the whole word
    // (single [UNK]).
    const std::vector<uint32_t> want = {2, 4, 1, 7, 3};
    const std::vector<uint32_t> got = t->encode("hello world x");
    CHECK(got == want);
    // WPM defaults add BOS (id 2) and SEP (id 3); the trailing SEP is the
    // EOS id, so decode() strips both ends. [UNK] is emitted verbatim
    // (llama.cpp: unknown tokens carry no surrounding space); the word
    // before "x" contributes the space via its "▁" marker.
    CHECK(t->decode(got) == "hello[UNK] x");

    // Explicit add_bos_token=false.
    auto t2 = Tokenizer::from_gguf(data(true, false));
    CHECK(t2->encode("hello world x") ==
          (std::vector<uint32_t>{4, 1, 7, 3}));

    // The WPM path applies the llama.cpp/HF lowercase normalizer.
    CHECK(t->encode("HELLO world X") == want);
}

// ---------------------------------------------------------------------------
// Real GGUF cross-checks (self-skip without the local files)
// ---------------------------------------------------------------------------

TEST(gguf_embedded_real_minicpm5_llama_bpe) {
    // 1.1GB file, tokenizer-only mmap load.
    run_real(corpus_path(), "minicpm5", 130560,
             [](const std::unique_ptr<Tokenizer>& t, const std::string& x) {
                 return t->encode(x);
             });
}

TEST(gguf_embedded_real_nomic_bert_wpm) {
    // nomic GGUF has no add_* keys: WPM defaults add [CLS] (101) before and
    // [SEP] (102) after the core ids.
    const std::string corpus = corpus_path();
    if (corpus.empty()) {
        std::cout << "[SKIP] gguf_embedded: nomic corpus missing"
                  << std::endl;
        return;
    }
    const JsonValue c = JsonParser::parse(read_file(corpus));
    if (!c.has_key("real") || !c["real"].as_object().count("nomic")) {
        std::cout << "[SKIP] gguf_embedded: nomic oracle section missing"
                  << std::endl;
        return;
    }
    const JsonValue& r = c["real"].as_object().at("nomic");
    const std::string gguf = r["gguf"].as_string();
    if (!std::filesystem::exists(gguf)) {
        std::cout << "[SKIP] gguf_embedded: nomic local GGUF missing"
                  << std::endl;
        return;
    }
    const uint32_t cls = static_cast<uint32_t>(r["cls"].as_int());
    const uint32_t sep = static_cast<uint32_t>(r["sep"].as_int());
    auto t = Tokenizer::from_gguf_file(gguf);
    CHECK(t->type() == "wordpiece");
    // scores array is parsed (all -1000 for nomic) but unused by WPM.
    CHECK(GgufParser::get_float_array(gguf, "tokenizer.ggml.scores").front() ==
          -1000.0f);
    size_t failures = 0;
    for (const auto& tv : r["texts"].as_object()) {
        std::vector<uint32_t> want;
        want.push_back(cls);
        for (const auto& x : ids_vec(tv.second)) want.push_back(x);
        want.push_back(sep);
        const std::vector<uint32_t> got = t->encode(tv.first);
        if (got != want) {
            ++failures;
            std::cerr << "  nomic mismatch: " << tv.first << "\n    expected: "
                      << ids_str(want) << "\n    got:      "
                      << ids_str(got) << std::endl;
        }
    }
    CHECK(failures == 0);
}

TEST(gguf_embedded_real_qwen35_preset) {
    // 2.8GB file, tokenizer-only mmap load.
    run_real(corpus_path(), "qwen35", 248320,
             [](const std::unique_ptr<Tokenizer>& t, const std::string& x) {
                 return t->encode(x);
             });
}

TEST_MAIN()
