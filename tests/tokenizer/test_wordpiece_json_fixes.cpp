// T1.1 + T1.2 regression tests.
//
// T1.1: WordPieceTokenizer UNK handling — an unknown word fragment must
//       advance by one full UTF-8 code point (one UNK per code point), not
//       one byte (which split a 2/3/4-byte sequence into fragment UNKs).
// T1.2: JsonParser string escapes — a UTF-16 surrogate pair (\uD83D\uDE00)
//       must decode to the astral code point as 4-byte UTF-8 (JSON escapes
//       non-BMP characters this way); BMP \uXXXX unchanged.
//
// The HF corpus fixtures dogfood T1.2 as well (committed with ensure_ascii,
// so every emoji arrives as a \uXXXX surrogate-pair escape).

#include "tekom/test/test_common.h"
#include "tekom/tokenizer/json_parser.h"
#include "tekom/tokenizer/tokenizer.h"
#include "tekom/tokenizer/wordpiece_tokenizer.h"

#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

using namespace tekom;

namespace {

std::unordered_map<std::string, uint32_t> make_vocab(
    std::vector<std::pair<std::string, uint32_t>> entries) {
    std::unordered_map<std::string, uint32_t> vocab;
    vocab.reserve(entries.size());
    for (auto& [str, id] : entries) {
        vocab.emplace(str, id);
    }
    return vocab;
}

const uint32_t UNK = 100;

std::string read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return "";
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

std::string fixture_path(const std::string& name, const std::string& dir) {
    const std::string c1 = dir + "/" + name;
    if (!read_file(c1).empty()) return c1;
    const std::string c2 = "../" + dir + "/" + name;
    if (!read_file(c2).empty()) return c2;
    return "";
}

}  // namespace

// --- T1.1: WordPiece UNK advances a whole UTF-8 sequence -------------------

TEST(wordpiece_unknown_ascii_one_unk) {
    // Baseline: unknown ASCII char = one UNK (unchanged behavior).
    // WordPiece: subwords after the first in a word need the "##" prefix.
    WordPieceTokenizer wp(
        make_vocab({{"a", 0}, {"##b", 1}}), UNK, "##", 100);
    CHECK(wp.encode("abz") == std::vector<uint32_t>({0, 1, UNK}));
}

TEST(wordpiece_known_multibyte_still_matches) {
    // A known multibyte token (first position, no marker) still matches
    // byte-exactly; a known "##" continuation matches after it.
    WordPieceTokenizer wp(
        make_vocab({{"\xc3\xa9", 1}, {"##d", 2}}), UNK, "##", 100);
    CHECK(wp.encode("\xc3\xa9" "d") == std::vector<uint32_t>({1, 2}));
}

TEST(wordpiece_unknown_multibyte_unk_per_codepoint) {
    // é (2B) + 你 (3B) + 😀 (4B), none in the vocab: exactly three UNKs,
    // one per code point, no matter how many bytes each takes.
    WordPieceTokenizer wp(
        make_vocab({{"x", 0}, {"y", 1}}), UNK, "##", 100);
    CHECK(wp.encode("\xc3\xa9") == std::vector<uint32_t>({UNK}));
    CHECK(wp.encode("\xe4\xbd\xa0") == std::vector<uint32_t>({UNK}));
    CHECK(wp.encode("\xf0\x9f\x98\x80") == std::vector<uint32_t>({UNK}));
    CHECK(wp.encode("\xc3\xa9\xe4\xbd\xa0\xf0\x9f\x98\x80") ==
          std::vector<uint32_t>({UNK, UNK, UNK}));
}

TEST(wordpiece_mixed_known_unknown_multibyte) {
    // Known 'é' (first, no marker) + known '##你' (continuation) + unknown
    // 4-byte = [1, 2, UNK]. The 4-byte char is one UNK, not four.
    WordPieceTokenizer wp(
        make_vocab({{"\xc3\xa9", 1}, {"##\xe4\xbd\xa0", 2}}), UNK, "##", 100);
    CHECK(wp.encode("\xc3\xa9\xe4\xbd\xa0\xf0\x9f\x98\x80") ==
          std::vector<uint32_t>({1, 2, UNK}));
}

TEST(wordpiece_continuation_prefix_path_unchanged) {
    // Longest-prefix with continuation marker still works (T1.1 only
    // touched the no-match branch).
    WordPieceTokenizer wp(
        make_vocab({{"a", 0}, {"b", 3}, {"##b", 1}}), UNK, "##", 100);
    CHECK(wp.encode("ab") == std::vector<uint32_t>({0, 1}));
}

// --- F13: whole-word-UNK path terminates on invalid bytes -------------------

TEST(wordpiece_invalid_byte_terminates) {
    // A truncated 2-byte sequence (\xC3 with no continuation byte) used to
    // spin the code-point scan forever: utf8_decode does not advance pos on
    // truncated / bad-continuation input. The byte is a one-unit candidate
    // that is not in the vocab, so the word is one whole-word UNK.
    WordPieceTokenizer wp(
        make_vocab({{"a", 0}}), UNK, "##", 100, "", true);
    CHECK(wp.encode("a\xC3") == std::vector<uint32_t>({UNK}));
    CHECK(wp.encode("\xF5" "xy") == std::vector<uint32_t>({UNK}));
}

// --- T1.2: JsonParser surrogate pairs --------------------------------------

TEST(json_surrogate_pair_astral) {
    // \uD83D\uDE00 = U+1F600 → UTF-8 F0 9F 98 80.
    const std::string s = JsonParser::parse("\"\\ud83d\\ude00\"").as_string();
    CHECK(s == std::string("\xf0\x9f\x98\x80"));
}

TEST(json_surrogate_pair_bmp_unchanged) {
    // Plain BMP escapes are unaffected by the pair logic.
    const std::string s = JsonParser::parse("\"\\u00e9\"").as_string();
    CHECK(s == std::string("\xc3\xa9"));
}

TEST(json_surrogate_pairs_adjacent_and_mixed) {
    // Two adjacent pairs, and a pair glued to ASCII on both sides.
    const std::string both =
        JsonParser::parse("\"\\ud83d\\ude00\\ud83d\\ude00\"").as_string();
    CHECK(both == std::string("\xf0\x9f\x98\x80\xf0\x9f\x98\x80"));
    const std::string mixed =
        JsonParser::parse("\"a\\ud83d\\ude00b\"").as_string();
    CHECK(mixed == std::string("a\xf0\x9f\x98\x80" "b"));
}

TEST(json_surrogate_pair_not_followed_by_low_stays_literal) {
    // A high surrogate NOT followed by a low-surrogate escape must not
    // consume the next \uXXXX; each half is emitted as its own (CESU-style)
    // 3-byte sequence. Input here is technically invalid JSON, but the
    // parser must stay well-defined (no over-consumption, no crash).
    const std::string s = JsonParser::parse("\"\\ud800\\u0041\"").as_string();
    CHECK(s.size() == 4);  // 3 bytes for D800 + 1 byte 'A'
    CHECK(s[3] == 'A');
}

// --- F14: legacy BPE "add_bos" must not double-prepend "<s>" --------------

TEST(legacy_bpe_add_bos_single) {
    // Fixtures: leg_bos_{on,off}_tok.json — minimal legacy BPE files (no
    // "model" key -> legacy dispatch); "<s>" is vocab id 2 in both.
    const std::string on =
        fixture_path("leg_bos_on_tok.json", "tests/tokenizer/fixtures");
    const std::string off =
        fixture_path("leg_bos_off_tok.json", "tests/tokenizer/fixtures");
    if (on.empty() || off.empty()) {
        std::cout << "[SKIP] legacy_bpe_add_bos: fixture missing\n";
        return;
    }
    // add_bos:true -> the core owns the BOS; the orchestrator must not
    // prepend a second one (audit F14).
    const auto tok = Tokenizer::from_file(on);
    CHECK(tok->encode("ab") == std::vector<uint32_t>({2, 0, 1}));

    // add_bos:false -> the legacy orchestrator behavior (prepend when
    // bos_token_id > 0) is unchanged: still exactly one BOS.
    const auto tok2 = Tokenizer::from_file(off);
    CHECK(tok2->encode("ab") == std::vector<uint32_t>({2, 0, 1}));
}

TEST_MAIN()
