// Decode whitespace round-trip (item 11): the orchestrator's decode must not
// lose whitespace, because whitespace is carried in the tokens themselves:
//   * byte-level BPE: the GPT-2 byte char for 0x20 is U+0120 (Ġ); the
//     ByteLevel decoder maps every byte char back to its byte, so with the
//     full 256-byte base vocab (no merges) encode/decode round-trips any
//     text exactly — including multi-space runs, TAB/LF/CRLF, NBSP, CJK and
//     emoji. (Exception: bytes whose table char is absent from a file's
//     vocab are dropped on encode, as in the wheel — see the 0xAD/0x7F
//     note in byte_level_space_roundtrip.)
//   * SentencePiece: U+2581 (▁) in a piece becomes ' ' on decode (the
//     leading one on the first piece is consumed). The only whitespace
//     "loss" is the pinned SPM NMT normalize at ENCODE time (runs collapse
//     to one space, leading/trailing runs dropped) — expected values below
//     are pinned from the sentencepiece 0.2.2 wheel and document that.
// The orchestrator (Tokenizer::decode) itself adds no whitespace handling;
// these tests pin decode(encode(x)) through it.
//
// Fixtures (committed): b4_flags_tok.json (256-byte byte-level BPE +
// ByteLevel pre-tokenizer with add_prefix_space=false/use_regex=false +
// ByteLevel decoder), spm_model_a.model (byte_fallback=false) and
// spm_model_b.model (byte_fallback=true). The b4 fixture's added tokens
// (foo/bar/baz/qux/wiz/wow/zap/pop/run/nls/...) are deliberately absent
// from the texts so lstrip/rstrip absorption cannot interfere.
//
// Wheel crosscheck (expected SPM round trips):
//   reference/oracle-venv/bin/python3 -c "import sentencepiece as s; ..."
//   on sp.EncodeAsIds / sp.DecodeIds (see .plan.md B12 log).
//
// Self-skips (and passes) if a fixture is absent.

#include "tekom/test/test_common.h"
#include "tekom/tokenizer/tokenizer.h"

#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using namespace tekom;

namespace {

std::string read_file(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) return "";
    std::ostringstream buffer;
    buffer << file.rdbuf();
    return buffer.str();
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

std::string preview(const std::string& s, size_t max_len = 40) {
    std::string out;
    for (size_t i = 0; i < s.size() && out.size() < max_len; ++i) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        out.push_back(std::isprint(c) ? static_cast<char>(c) : '.');
    }
    return out;
}

std::string hex_dump(const std::string& s) {
    static const char* kHex = "0123456789abcdef";
    std::string out;
    for (size_t i = 0; i < s.size(); ++i) {
        const unsigned char b = static_cast<unsigned char>(s[i]);
        out.push_back(kHex[b >> 4]);
        out.push_back(kHex[b & 0xF]);
        out.push_back(' ');
    }
    return out;
}

}  // namespace

TEST(byte_level_space_roundtrip) {
    const std::string tok_path = fixture_path("b4_flags_tok.json");
    if (tok_path.empty()) {
        std::cout << "[SKIP] decode_whitespace: b4_flags_tok.json missing"
                  << std::endl;
        return;
    }
    const std::unique_ptr<Tokenizer> tok = Tokenizer::from_file(tok_path);
    CHECK(tok != nullptr);

    // Full 256-byte vocab + ByteLevel decoder => byte-exact round trip.
    // Note: this fixture's vocab represents raw byte 0xAD as U+0142, but
    // both this engine's byte table (U+0143) and the tokenizers wheel's
    // table map 0xAD to a char the fixture lacks, so that one byte is OOV.
    // With byte_fallback=false and no unk, both engines drop it on encode
    // (verified: wheel ids for 中 (e4 b8 ad) are [228 184]; tekm emits the
    // identical ids), so the CJK case below uses only representable bytes
    // (文 + emoji — wheel-verified byte-exact).
    const std::vector<std::string> texts = {
        "hello world",
        "a  b",                 // double space
        "a b  c   d",           // mixed runs
        "a\tb\nc",              // TAB + LF
        "  lead and trail  ",   // leading + trailing runs
        "a\r\nb",               // CRLF
        "one\xc2\xa0two",       // NBSP
        "\xc2\xa0",             // lone NBSP
        " ",                    // lone space
        "end.",
        "\xe6\x96\x87 \xf0\x9f\x8e\x89",  // 文 + emoji (representable bytes)
    };
    size_t failures = 0;
    for (const auto& t : texts) {
        const auto ids = tok->encode(t);
        const std::string got = tok->decode(ids);
        if (got != t) {
            std::cerr << "byte-level round trip mismatch: in="
                      << preview(t) << " got=" << preview(got) << " in_hex="
                      << hex_dump(t) << " got_hex=" << hex_dump(got)
                      << " ids=";
            for (auto id : ids) std::cerr << id << ' ';
            std::cerr << std::endl;
            ++failures;
        }
    }
    CHECK(failures == 0);
    std::cout << "[OK] decode_whitespace: byte-level " << texts.size()
              << " round trips (spaces/TAB/LF/CRLF/NBSP/CJK/emoji)"
              << std::endl;
}

TEST(spm_space_roundtrip_nofallback) {
    const std::string model_path = fixture_path("spm_model_a.model");
    if (model_path.empty()) {
        std::cout << "[SKIP] decode_whitespace: spm_model_a.model missing"
                  << std::endl;
        return;
    }
    const std::unique_ptr<Tokenizer> tok = Tokenizer::from_file(model_path);
    CHECK(tok != nullptr);

    // sentencepiece 0.2.2 wheel: decode(encode(x)) — NMT normalize at
    // encode (runs -> one space, edges dropped), then ▁ -> ' ' at decode.
    const std::vector<std::pair<std::string, std::string>> cases = {
        {"hello world", "hello world"},
        {"a  b", "a b"},
        {"a\tb\nc", "a b c"},
        {"  lead and trail  ", "lead and trail"},
        {"a\r\nb", "a b"},
        {"one\xc2\xa0two", "one two"},  // NBSP is NMT whitespace
        {"mid dle space", "mid dle space"},
        // OOV '.' -> unk_surface U+2047 (not a whitespace loss; wheel-pinned)
        {"end.", "end \xe2\x81\x87 "},
    };
    size_t failures = 0;
    for (const auto& c : cases) {
        const std::string got = tok->decode(tok->encode(c.first));
        if (got != c.second) {
            std::cerr << "spm_a round trip mismatch: in=" << preview(c.first)
                      << " expected=" << preview(c.second)
                      << " got=" << preview(got) << std::endl;
            ++failures;
        }
    }
    CHECK(failures == 0);
    std::cout << "[OK] decode_whitespace: spm (no fallback) " << cases.size()
              << " round trips (NMT-normalized)" << std::endl;
}

TEST(spm_space_roundtrip_bytefallback) {
    const std::string model_path = fixture_path("spm_model_b.model");
    if (model_path.empty()) {
        std::cout << "[SKIP] decode_whitespace: spm_model_b.model missing"
                  << std::endl;
        return;
    }
    const std::unique_ptr<Tokenizer> tok = Tokenizer::from_file(model_path);
    CHECK(tok != nullptr);

    // byte_fallback=true: OOV chars survive as <0xXX> byte pieces, so
    // CJK/emoji/punct round-trip exactly; whitespace follows the same NMT
    // normalization as above.
    const std::vector<std::pair<std::string, std::string>> cases = {
        {"hello world", "hello world"},
        {"a  b", "a b"},
        {"end.", "end."},
        {"\xe4\xb8\xad \xe6\x96\x87", "\xe4\xb8\xad \xe6\x96\x87"},
        {"\xe4\xb8\xad\n\xe6\x96\x87 \xe4\xb8\xad",
         "\xe4\xb8\xad \xe6\x96\x87 \xe4\xb8\xad"},
        // hex escapes are greedy: "b" would extend \x89, so split literals
        {"a\xf0\x9f\x8e" "\x89" "b  c", "a\xf0\x9f\x8e" "\x89" "b c"},
    };
    size_t failures = 0;
    for (const auto& c : cases) {
        const std::string got = tok->decode(tok->encode(c.first));
        if (got != c.second) {
            std::cerr << "spm_b round trip mismatch: in=" << preview(c.first)
                      << " expected=" << preview(c.second)
                      << " got=" << preview(got) << std::endl;
            ++failures;
        }
    }
    CHECK(failures == 0);
    std::cout << "[OK] decode_whitespace: spm (byte fallback) " << cases.size()
              << " round trips (OOV preserved via <0xXX>)" << std::endl;
}

TEST_MAIN()
