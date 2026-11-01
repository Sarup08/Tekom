// Streaming decode (item 14): Tokenizer::decode_stream (begin/append/
// finish) must reproduce the whole decode EXACTLY for any chunking —
// the concatenation of the strings returned by begin/append/finish
// equals decode(all tokens, skip) over the same tokens.
//
// Byte-chain cores (byte-level BPE + ByteLevel decoder) emit text as
// soon as lossy-decode units are settled (a sequence cut at the chunk
// edge is held until the next append/finish), strip a leading BOS
// (id > 0) at position 0 of the overall sequence, and hold a trailing
// EOS (id > 0) back until a later chunk proves it is not the final
// token (finish() drops it). All other cores use the documented
// whole-decode fallback (begin/append return "", finish() returns the
// whole decode).
//
// Fixtures: b4_flags_tok.json (byte-chain, `<sp>` special token, no
// BOS/EOS), b14_bos_eos_tok.json (legacy byte-chain BPE with
// bos_token_id=5 / eos_token_id=6 IN-VOCAB ("<s>"/"</s>" carry real
// bytes, so a missing strip changes the output) — the BOS/EOS strip
// paths), spm_model_a.model (SentencePiece — fallback core).
//
// Self-skips (and passes) if a fixture is absent.

#include "tekom/test/test_common.h"
#include "tekom/tokenizer/tokenizer.h"

#include <cstddef>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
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

std::vector<uint32_t> sub(const std::vector<uint32_t>& v, size_t from,
                          size_t to) {
    return std::vector<uint32_t>(v.begin() + static_cast<std::ptrdiff_t>(from),
                                 v.begin() + static_cast<std::ptrdiff_t>(to));
}

// Feed ids split at k through begin/append/finish and return the
// concatenated output.
std::string chunked(const std::unique_ptr<Tokenizer>& tok,
                    const std::vector<uint32_t>& ids, size_t k, bool skip) {
    auto stream = tok->decode_stream(skip);
    std::string out = stream->begin(sub(ids, 0, k));
    if (k < ids.size()) out += stream->append(sub(ids, k, ids.size()));
    out += stream->finish();
    return out;
}

// Chunked output must equal the whole decode at EVERY split position
// (tokens are atomic, so every position exercises a partial-UTF-8
// boundary whenever a multi-byte char spans the split).
void check_all_splits(const std::unique_ptr<Tokenizer>& tok,
                      const std::vector<uint32_t>& ids, bool skip) {
    const std::string whole = tok->decode(ids, skip);
    size_t failures = 0;
    for (size_t k = 1; k <= ids.size(); ++k) {
        const std::string out = chunked(tok, ids, k, skip);
        if (out != whole) {
            std::cerr << "chunked != whole at split " << k << "/"
                      << ids.size() << " (skip=" << skip << ")"
                      << " whole_len=" << whole.size()
                      << " got_len=" << out.size() << std::endl;
            ++failures;
        }
    }
    // One three-way split (two appends) for the feed() path itself.
    if (ids.size() >= 3) {
        const size_t k1 = ids.size() / 3;
        const size_t k2 = 2 * ids.size() / 3;
        auto stream = tok->decode_stream(skip);
        std::string out = stream->begin(sub(ids, 0, k1));
        out += stream->append(sub(ids, k1, k2));
        out += stream->append(sub(ids, k2, ids.size()));
        out += stream->finish();
        if (out != whole) {
            std::cerr << "three-way chunked != whole" << std::endl;
            ++failures;
        }
    }
    CHECK(failures == 0);
}

}  // namespace

TEST(byte_chain_chunked_equals_whole) {
    const std::string tok_path = fixture_path("b4_flags_tok.json");
    if (tok_path.empty()) {
        std::cout << "[SKIP] decode_stream: b4_flags_tok.json missing"
                  << std::endl;
        return;
    }
    const std::unique_ptr<Tokenizer> tok = Tokenizer::from_file(tok_path);
    CHECK(tok != nullptr);
    if (!tok) return;

    // Spaces/runs, TAB/LF, NBSP, and an emoji (4 single-byte tokens, so
    // every split position lands inside or between multi-byte
    // sequences).
    // hex escapes are greedy: "e" would extend \x89, so split literals
    const std::string text =
        "stream decode  a\tb\n c \xc2\xa0 \xf0\x9f\x8e" "\x89" " end";
    const std::vector<uint32_t> ids = tok->encode(text);
    CHECK(!ids.empty());
    check_all_splits(tok, ids, false);

    // An empty first chunk is a valid begin().
    {
        const std::string whole = tok->decode(ids);
        auto stream = tok->decode_stream();
        std::string out = stream->begin({});
        CHECK(out.empty());
        out += stream->append(ids);
        out += stream->finish();
        CHECK(out == whole);
    }

    // Incremental output must ACTUALLY happen (equivalence alone can't
    // catch a lazily-deferring implementation): the first token is a
    // single ASCII byte ('s'), so begin() emits it immediately.
    {
        auto stream = tok->decode_stream();
        const std::string first = stream->begin(sub(ids, 0, 1));
        CHECK(first == "s");
        stream->append(sub(ids, 1, ids.size()));
        stream->finish();
    }

    // Same pin for a MULTI-byte character: the emoji is four
    // single-byte tokens on b4; the append that completes it must
    // return the emoji itself, not wait for finish().
    {
        // hex escapes are greedy: "9" would extend \x89
        const std::string pre = "stream decode  a\tb\n c \xc2\xa0 ";
        const std::string emo = "\xf0\x9f\x8e" "\x89";
        const std::string post = " end";
        const std::vector<uint32_t> pre_ids = tok->encode(pre);
        const std::vector<uint32_t> emo_ids = tok->encode(emo);
        const std::vector<uint32_t> post_ids = tok->encode(post);
        CHECK(emo_ids.size() == 4);
        auto stream = tok->decode_stream();
        const std::string head = stream->begin(pre_ids);
        CHECK(head == pre);
        CHECK(stream->append(sub(emo_ids, 0, 3)).empty());
        CHECK(stream->append(sub(emo_ids, 3, 4)) == emo);
        std::string tail = stream->append(post_ids);
        tail += stream->finish();
        CHECK(head + emo + tail == pre + emo + post);
    }

    // Invalid UTF-8 through the byte chain (b4: id 195 = byte 0xC3,
    // id 169 = byte 0xA9 — both identity byte chars). The whole decode
    // maps the COMPLETE-LENGTH invalid unit C3 C3 to ONE U+FFFD, so a
    // split inside or right after it must not emit extra replacement
    // characters, and the trailing A9 must stay a stray byte (no
    // fabricated C3 A9 = "é").
    {
        const std::vector<uint32_t> bad2 = {195, 195};
        CHECK(tok->decode(bad2) == "\xEF\xBF\xBD");
        check_all_splits(tok, bad2, false);
        const std::vector<uint32_t> bad3 = {195, 195, 169};
        CHECK(tok->decode(bad3) == "\xEF\xBF\xBD\xEF\xBF\xBD");
        check_all_splits(tok, bad3, false);
    }

    std::cout << "[OK] decode_stream: byte-chain " << ids.size()
              << "-token chunked == whole at every split" << std::endl;
}

TEST(byte_chain_special_skip_boundaries) {
    const std::string tok_path = fixture_path("b4_flags_tok.json");
    if (tok_path.empty()) {
        std::cout << "[SKIP] decode_stream: b4_flags_tok.json missing"
                  << std::endl;
        return;
    }
    const std::unique_ptr<Tokenizer> tok = Tokenizer::from_file(tok_path);
    CHECK(tok != nullptr);
    if (!tok) return;

    // The `<sp>` special's id via the added-token scan (one token).
    const std::vector<uint32_t> sp_ids = tok->encode("<sp>");
    CHECK(sp_ids.size() == 1);
    if (sp_ids.empty()) return;
    const uint32_t sp_id = sp_ids.front();

    // Specials at BOTH ends of the sequence (skip boundary cases).
    std::vector<uint32_t> ids = {sp_id};
    const std::vector<uint32_t> body = tok->encode("hello");
    ids.insert(ids.end(), body.begin(), body.end());
    ids.push_back(sp_id);

    for (bool skip : {false, true}) {
        check_all_splits(tok, ids, skip);
    }

    // skip=true must actually differ from skip=false (specials carry
    // real bytes: "<sp>").
    CHECK(tok->decode(ids, true) != tok->decode(ids, false));

    std::cout << "[OK] decode_stream: special-skip boundaries (skip on/off)"
              << std::endl;
}

TEST(bos_eos_stream_boundaries) {
    const std::string tok_path = fixture_path("b14_bos_eos_tok.json");
    if (tok_path.empty()) {
        std::cout << "[SKIP] decode_stream: b14_bos_eos_tok.json missing"
                  << std::endl;
        return;
    }
    const std::unique_ptr<Tokenizer> tok = Tokenizer::from_file(tok_path);
    CHECK(tok != nullptr);
    if (!tok) return;

    // The legacy path prepends the BOS (id 5) on encode; append the EOS
    // (id 6) so finish() must strip it. Both ids are IN-VOCAB with real
    // content ("<s>"/"</s>"), so a missing strip changes the output.
    std::vector<uint32_t> ids = tok->encode("abab");
    CHECK(ids.size() == 5 && ids.front() == 5);
    ids.push_back(6);

    check_all_splits(tok, ids, false);

    // An EOS in the MIDDLE of the sequence is NOT stripped: it decodes
    // to its content ("</s>") — exercises the hold-then-flush path at
    // every split.
    const std::vector<uint32_t> mid_eos = {5, 0, 6, 1, 6};
    CHECK(tok->decode(mid_eos) == "a</s>b");
    check_all_splits(tok, mid_eos, false);

    // The BOS is at position 0 of the OVERALL sequence, not of the
    // first chunk: an empty begin() must not disable the strip.
    {
        const std::string whole = tok->decode(ids);
        auto stream = tok->decode_stream();
        std::string out = stream->begin({});
        CHECK(out.empty());
        out += stream->append(ids);
        out += stream->finish();
        CHECK(out == whole);
    }

    std::cout << "[OK] decode_stream: BOS at sequence start, trailing EOS"
              << " in finish, mid-EOS decoded"
              << std::endl;
}

TEST(fallback_core_whole_decode) {
    const std::string model_path = fixture_path("spm_model_a.model");
    if (model_path.empty()) {
        std::cout << "[SKIP] decode_stream: spm_model_a.model missing"
                  << std::endl;
        return;
    }
    const std::unique_ptr<Tokenizer> tok = Tokenizer::from_file(model_path);
    CHECK(tok != nullptr);
    if (!tok) return;

    const std::vector<uint32_t> ids = tok->encode("fallback core  a  b end");
    CHECK(!ids.empty());
    if (ids.empty()) return;

    // Documented fallback: no incremental output; finish() == whole.
    auto stream = tok->decode_stream();
    const size_t k = ids.size() / 2;
    std::string out = stream->begin(sub(ids, 0, k));
    CHECK(out.empty());
    out += stream->append(sub(ids, k, ids.size()));
    CHECK(out.empty());
    out += stream->finish();
    CHECK(out == tok->decode(ids));

    // Usage errors fail loudly.
    auto bad = tok->decode_stream();
    EXPECT_THROW(bad->append({0}), std::runtime_error);
    auto bad2 = tok->decode_stream();
    bad2->begin({});
    EXPECT_THROW(bad2->begin({}), std::runtime_error);
    // A second finish() (and any begin/append after finish) throws
    // instead of returning stale/garbage output.
    auto bad3 = tok->decode_stream();
    bad3->begin({});
    bad3->finish();
    EXPECT_THROW(bad3->finish(), std::runtime_error);
    EXPECT_THROW(bad3->append({0}), std::runtime_error);

    std::cout << "[OK] decode_stream: non-byte-chain fallback (whole at "
                 "finish, usage errors throw)"
              << std::endl;
}

TEST_MAIN()
