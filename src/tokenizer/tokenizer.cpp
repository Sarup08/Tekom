#include "tekom/tokenizer/tokenizer.h"
#include "tekom/ir/gguf_parser.h"
#include "tekom/tokenizer/normalizer.h"
#include "tekom/tokenizer/regex_split.h"
#include "tekom/tokenizer/sentencepiece.h"
#include "tekom/tokenizer/unicode_classes.h"
#include "tekom/tokenizer/unicode_normalization.h"
#include "tekom/tokenizer/unigram_viterbi.h"
#include <algorithm>
#include <cctype>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace tekom {

namespace {

using tokenizer::RegexSplitter;
using tokenizer::SplitBehavior;

// Base64 decode (the HF `Precompiled` normalizer stage carries its
// charsmap as base64). Throws on invalid characters.
std::string base64_decode(const std::string& in) {
    int vals[256];
    std::fill(vals, vals + 256, -1);
    for (int i = 0; i < 64; ++i) {
        const char c = i < 26 ? static_cast<char>('A' + i)
                    : i < 52 ? static_cast<char>('a' + (i - 26))
                    : i < 62 ? static_cast<char>('0' + (i - 52))
                    : (i == 62 ? '+' : '/');
        vals[static_cast<unsigned char>(c)] = i;
    }
    std::string out;
    // unsigned: buf accumulates 6 bits/char without masking and overflows
    // int after ~6 chars (signed left-shift UB — UBSan, 2026-12-06). The
    // output only reads low bits (>> bits & 0xFF), so the decoded bytes are
    // identical; only the (previously UB) accumulation is now defined.
    unsigned buf = 0;
    int bits = 0;
    for (const char cc : in) {
        const unsigned char c = static_cast<unsigned char>(cc);
        if (c == '=' || c == '\n' || c == '\r' || c == ' ') continue;
        const int v = vals[c];
        if (v < 0) {
            throw std::runtime_error(
                "HF tokenizer: invalid base64 in precompiled_charsmap");
        }
        buf = (buf << 6) | v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out += static_cast<char>((buf >> bits) & 0xFF);
        }
    }
    return out;
}

// Build the pluggable HF pre-tokenizer from a `pre_tokenizer` object.
// Supports a `Sequence` of stages or a single stage (real HF shapes, as in
// the Qwen / Cyber / t5 fixtures):
//   Sequence{pretokenizers:[...]}
//   Split{pattern:{Regex:"..."}, behavior:"Isolated"|"Removed", invert:bool}
//   WhitespaceSplit — split at Unicode whitespace, delimiters removed
//   Metaspace{replacement, prepend_scheme, add_prefix_space, split}
//   ByteLevel{add_prefix_space, use_regex}
//   FixedLength{length}
//   BertPreTokenizer — the BERT/ALBERT word splitter (see the stage)
// Per-piece stages run in order, each over the previous stage's pieces (HF
// Sequence semantics). ByteLevel's GPT-2 regex split (use_regex=true) and
// add_prefix_space, and FixedLength's chunking, apply to the FINAL pieces.
// shortcut: at most one effective ByteLevel (first use_regex=true wins the
// GPT-2 split; the last sets add_prefix_space) and FixedLength last — the
// only shapes in the validated fixtures.
std::function<std::vector<std::string>(const std::string&)>
build_hf_pre_tokenizer(const JsonValue& pt) {
    // One stage turns a single piece into zero or more pieces; is_first
    // marks the first piece of the current list (the Metaspace "first"
    // prepend scheme is the only stage that uses it).
    using Stage = std::function<std::vector<std::string>(const std::string&, bool)>;
    std::vector<Stage> stage_fns;
    bool add_prefix_space = false;
    std::shared_ptr<RegexSplitter> gpt2_splitter;
    int fixed_len = 0;  // 0 = no FixedLength stage present

    std::vector<JsonValue> stages;
    const std::string ptype = pt["type"].as_string();
    if (ptype == "Sequence") {
        // Real HF key is "pretokenizers"; "sequence" kept for tolerance.
        const JsonValue& list = pt.has_key("pretokenizers") ? pt["pretokenizers"]
                                                            : pt["sequence"];
        if (!list.is_array()) {
            throw std::runtime_error(
                "Tokenizer: Sequence pre_tokenizer needs a 'pretokenizers' array");
        }
        for (const auto& s : list.as_array()) stages.push_back(s);
    } else {
        stages.push_back(pt);
    }

    for (const auto& stage : stages) {
        const std::string stype = stage["type"].as_string();
        if (stype == "Split") {
            // pattern is {Regex:"..."} (or {String:"..."} — unsupported).
            const JsonValue& pattern = stage["pattern"];
            if (!pattern.is_object() || !pattern.has_key("Regex")) {
                throw std::runtime_error(
                    "Tokenizer: only Split patterns of type Regex are supported");
            }
            SplitBehavior behavior = SplitBehavior::Isolated;
            const std::string b = stage["behavior"].as_string("Isolated");
            if (b == "Isolated" || b == "isolated") {
                behavior = SplitBehavior::Isolated;
            } else if (b == "Removed" || b == "removed") {
                behavior = SplitBehavior::Removed;
            } else {
                throw std::runtime_error("Tokenizer: unknown Split behavior: " + b);
            }
            if (stage["invert"].as_bool(false)) {
                behavior = (behavior == SplitBehavior::Isolated)
                               ? SplitBehavior::Removed
                               : SplitBehavior::Isolated;
            }
            auto sp =
                std::make_shared<RegexSplitter>(pattern["Regex"].as_string());
            stage_fns.push_back([sp, behavior](const std::string& piece,
                                               bool) -> std::vector<std::string> {
                std::vector<std::string> out;
                for (const auto& [a, b2] : sp->split(piece, behavior)) {
                    out.push_back(piece.substr(a, b2 - a));
                }
                return out;
            });
        } else if (stype == "BertPreTokenizer") {
            // Pinned 0.22.2 bert.rs: split on Unicode whitespace
            // (delimiters removed), then isolate each punctuation char in
            // every piece — the reference's char-predicate "Isolated"
            // KEEPS the non-punct runs and splits each punct char off
            // ("friend!" -> "friend" + "!"), unlike the regex-level
            // Isolated behavior. is_bert_punc = ASCII punctuation OR
            // Unicode P; the ASCII arm adds only '^' and '`' (Sk), which
            // \p{P} alone would miss.
            auto ws = std::make_shared<RegexSplitter>("\\s");
            stage_fns.push_back([ws](const std::string& piece,
                                     bool) -> std::vector<std::string> {
                std::vector<std::string> out;
                for (const auto& [a, b2] : ws->split(piece, SplitBehavior::Removed)) {
                    const std::string seg = piece.substr(a, b2 - a);
                    std::string run;
                    size_t i = 0;
                    while (i < seg.size()) {
                        size_t n = i;
                        const uint32_t cp = unicode::utf8_next(seg, n);
                        if (unicode::is_punct(cp) || cp == 0x5E || cp == 0x60) {
                            if (!run.empty()) {
                                out.push_back(run);
                                run.clear();
                            }
                            out.push_back(seg.substr(i, n - i));
                        } else {
                            run += seg.substr(i, n - i);
                        }
                        i = n;
                    }
                    if (!run.empty()) out.push_back(run);
                }
                return out;
            });
        } else if (stype == "WhitespaceSplit") {
            // Pinned 0.22.1 whitespace.rs: split at each Unicode whitespace
            // char with the delimiters REMOVED — a one-char \s regex with
            // the Removed behavior is equivalent (empty pieces drop).
            auto sp = std::make_shared<RegexSplitter>("\\s");
            stage_fns.push_back([sp](const std::string& piece,
                                     bool) -> std::vector<std::string> {
                std::vector<std::string> out;
                for (const auto& [a, b2] : sp->split(piece, SplitBehavior::Removed)) {
                    out.push_back(piece.substr(a, b2 - a));
                }
                return out;
            });
        } else if (stype == "Metaspace") {
            // Pinned 0.22.1 metaspace.rs (pre-tokenizer): replace each ' '
            // with the replacement char, prepend it per scheme, then split
            // on the replacement char MergedWithNext (the delimiter merges
            // with the following text; the text before the first delimiter
            // drops; empty pieces drop). A bare trailing "▁" survives as a
            // one-char piece (t5 uses this for end-of-word spaces).
            const std::string replacement = stage["replacement"].as_string();
            if (replacement.empty()) {
                throw std::runtime_error(
                    "Tokenizer: Metaspace pre_tokenizer needs a replacement");
            }
            std::string scheme = stage["prepend_scheme"].as_string("always");
            if (scheme != "always" && scheme != "first" && scheme != "never") {
                throw std::runtime_error(
                    "Tokenizer: unknown Metaspace prepend_scheme: " + scheme);
            }
            if (stage.has_key("add_prefix_space") &&
                stage["add_prefix_space"].is_bool() &&
                !stage["add_prefix_space"].as_bool()) {
                // 0.22.1 deserializer: Some(false) must match "never".
                if (scheme != "never") {
                    throw std::runtime_error(
                        "Tokenizer: Metaspace add_prefix_space does not "
                        "match declared prepend_scheme");
                }
                scheme = "never";
            }
            const bool split = stage["split"].as_bool(true);
            const size_t rep_len = replacement.size();
            stage_fns.push_back(
                [replacement, scheme, split, rep_len](const std::string& piece,
                                                      bool is_first)
                    -> std::vector<std::string> {
                    std::string norm;
                    norm.reserve(piece.size() + rep_len);
                    for (char c : piece) {
                        if (c == ' ') {
                            norm.append(replacement);
                        } else {
                            norm.push_back(c);
                        }
                    }
                    if (norm.compare(0, rep_len, replacement) != 0 &&
                        (scheme == "always" || (scheme == "first" && is_first))) {
                        norm.insert(norm.begin(), replacement.begin(),
                                    replacement.end());
                    }
                    if (!split) return {norm};
                    std::vector<std::string> out;
                    size_t i = 0;
                    bool any = false;
                    while (i < norm.size()) {
                        if (norm.compare(i, rep_len, replacement) == 0) {
                            any = true;
                            size_t j = i + rep_len;
                            while (j < norm.size() &&
                                   norm.compare(j, rep_len, replacement) != 0) {
                                ++j;
                            }
                            out.push_back(norm.substr(i, j - i));
                            i = j;
                        } else {
                            ++i;
                        }
                    }
                    if (!any) out.push_back(norm);  // no delimiter: whole piece
                    return out;
                });
        } else if (stype == "ByteLevel") {
            // HF defaults: add_prefix_space=true, use_regex=true.
            // Pinned order (tokenizers v0.22.2 byte_level.rs):
            // add_prefix_space -> GPT-2 regex split (Isolated) -> byte map
            // (the byte map is the BPE core's chars_to_bytes, per piece).
            add_prefix_space = stage["add_prefix_space"].as_bool(true);
            if (stage["use_regex"].as_bool(true) && !gpt2_splitter) {
                // bitcannon GPT2_REGEX_STR (tokenizers workspace member).
                gpt2_splitter = std::make_shared<RegexSplitter>(
                    R"('s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+)");
            }
        } else if (stype == "FixedLength") {
            // CLM stage (pinned v0.22.2 fixed_length.rs): chunk each piece
            // into N unicode characters. Absent length defaults to 5.
            // length 0 = whole piece as one split; empty piece -> no splits.
            // Applied after add_prefix_space, which is part of the earlier
            // ByteLevel stage in the sequences that actually carry a
            // FixedLength (e.g. [ByteLevel, FixedLength]).
            // shortcut: assumes FixedLength is the last stage; real-world
            // sequences place it there.
            fixed_len = static_cast<int>(stage["length"].as_int(5));
            if (fixed_len < 0) {
                throw std::runtime_error(
                    "Tokenizer: FixedLength pre_tokenizer needs length >= 0");
            }
        } else {
            throw std::runtime_error(
                "Tokenizer: unsupported pre_tokenizer stage: " + stype);
        }
    }

    return [stage_fns, add_prefix_space, gpt2_splitter, fixed_len](
               const std::string& text) -> std::vector<std::string> {
        std::vector<std::string> pieces;
        pieces.push_back(text);
        for (const auto& st : stage_fns) {
            std::vector<std::string> next;
            for (size_t i = 0; i < pieces.size(); ++i) {
                if (pieces[i].empty()) continue;  // no split to transform
                auto sub = st(pieces[i], next.empty());
                next.insert(next.end(), sub.begin(), sub.end());
            }
            pieces = std::move(next);
        }
        if (gpt2_splitter) {
            std::vector<std::string> next;
            for (const auto& piece : pieces) {
                const auto spans = gpt2_splitter->split(piece, SplitBehavior::Isolated);
                for (const auto& [a, b] : spans) {
                    next.push_back(piece.substr(a, b - a));
                }
            }
            pieces = std::move(next);
        }
        if (add_prefix_space) {
            for (auto& piece : pieces) {
                if (!piece.empty() && piece.front() != ' ') {
                    piece.insert(piece.begin(), ' ');
                }
            }
        }
        if (fixed_len > 0) {
            // FixedLength: chunk each piece into N unicode characters
            // (pinned v0.22.2 fixed_length.rs); empty piece -> no splits.
            std::vector<std::string> next;
            for (const auto& piece : pieces) {
                if (piece.empty()) continue;
                size_t i = 0;
                while (i < piece.size()) {
                    size_t j = i, count = 0;
                    while (j < piece.size() && count < (size_t)fixed_len) {
                        size_t adv = j;
                        (void)unicode::utf8_next(piece, adv);
                        j = adv;
                        ++count;
                    }
                    next.push_back(piece.substr(i, j - i));
                    i = j;
                }
            }
            pieces = std::move(next);
        }
        return pieces;
    };
}

// Build a pluggable HF normalizer from a `normalizer` object (or a bare
// form string). Real HF shapes:
//   "NFC" | "NFKC" | "NFD" | "NFKD"  (bare string or {type:...})
//   {type:"BertNormalizer", clean_text, handle_chinese_chars,
//    strip_accents:null|bool, lowercase}   (strip_accents null follows
//    lowercase, pinned 0.22.2)
//   {type:"StripAccents"} / {type:"Lowercase"}
//   {type:"Replace", pattern:{String|Regex:"..."}, content}
//   {type:"Precompiled", precompiled_charsmap:"<base64>"}
//   {type:"Sequence", normalizers:[...]}  (recurses)
std::unique_ptr<INormalizer> build_hf_normalizer(const JsonValue& norm) {
    const std::string ntype =
        norm.is_object() ? norm["type"].as_string() : norm.as_string();
    if (ntype == "NFC") {
        return std::make_unique<UnicodeNormalizer>(UnicodeNormalizer::Form::NFC);
    }
    if (ntype == "NFKC") {
        return std::make_unique<UnicodeNormalizer>(UnicodeNormalizer::Form::NFKC);
    }
    if (ntype == "NFD") {
        return std::make_unique<UnicodeNormalizer>(UnicodeNormalizer::Form::NFD);
    }
    if (ntype == "NFKD") {
        return std::make_unique<UnicodeNormalizer>(UnicodeNormalizer::Form::NFKD);
    }
    if (ntype == "BertNormalizer") {
        const bool lower = norm["lowercase"].as_bool(true);
        const bool strip =
            norm.has_key("strip_accents") && !norm["strip_accents"].is_null()
                ? norm["strip_accents"].as_bool()
                : lower;
        return std::make_unique<BertNormalizer>(
            norm["clean_text"].as_bool(true),
            norm["handle_chinese_chars"].as_bool(true), strip, lower);
    }
    if (ntype == "StripAccents") return std::make_unique<StripAccentsNormalizer>();
    if (ntype == "Lowercase") return std::make_unique<UnicodeLowercaseNormalizer>();
    if (ntype == "Replace") {
        const JsonValue& pat = norm["pattern"];
        bool is_regex = false;
        std::string pattern;
        if (pat.is_object() && pat.has_key("String")) {
            pattern = pat["String"].as_string();
        } else if (pat.is_object() && pat.has_key("Regex")) {
            pattern = pat["Regex"].as_string();
            is_regex = true;
        } else {
            throw std::runtime_error(
                "HF tokenizer: Replace pattern must be {String|Regex:...}");
        }
        return std::make_unique<ReplaceNormalizer>(
            std::move(pattern), norm["content"].as_string(), is_regex);
    }
    if (ntype == "Precompiled") {
        return std::make_unique<PrecompiledNormalizer>(
            base64_decode(norm["precompiled_charsmap"].as_string()));
    }
    if (ntype == "Sequence") {
        const JsonValue& list = norm.has_key("normalizers") ? norm["normalizers"]
                                                            : norm["normalizer"];
        if (!list.is_array()) {
            throw std::runtime_error(
                "HF tokenizer: Sequence normalizer needs a 'normalizers' array");
        }
        std::vector<std::unique_ptr<INormalizer>> stages;
        stages.reserve(list.size());
        for (const auto& s : list.as_array()) stages.push_back(build_hf_normalizer(s));
        return std::make_unique<SequenceNormalizer>(std::move(stages));
    }
    throw std::runtime_error("HF tokenizer: unsupported normalizer: " + ntype);
}

// ---------------------------------------------------------------------------
// GGUF-embedded presets (pinned llama.cpp main f1168ac: src/llama-vocab.cpp
// pre selection L2455-2765, preset regexes L284-600).
//
// llama.cpp applies each preset regex in order to every current piece and
// keeps matches AND gaps (std::regex_iterator boundaries: the text is fully
// partitioned, nothing is dropped). find() yields the match spans; the gaps
// are re-inserted below.
std::function<std::vector<std::string>(const std::string&)>
gguf_split_pre(std::initializer_list<const char*> patterns) {
    // shared_ptr (not unique_ptr): the returned std::function requires a
    // copy-constructible capture (C++17).
    std::vector<std::shared_ptr<RegexSplitter>> splitters;
    splitters.reserve(patterns.size());
    for (const char* p : patterns) {
        splitters.push_back(std::make_shared<RegexSplitter>(p));
    }
    return [splitters = std::move(splitters)](
               const std::string& text) -> std::vector<std::string> {
        std::vector<std::string> cur;
        cur.push_back(text);
        for (const auto& sp : splitters) {
            std::vector<std::string> next;
            for (const auto& piece : cur) {
                size_t pos = 0;
                for (const auto& [a, b] : sp->find(piece)) {
                    if (a > pos) next.push_back(piece.substr(pos, a - pos));
                    next.push_back(piece.substr(a, b - a));
                    pos = b;
                }
                if (pos < piece.size()) next.push_back(piece.substr(pos));
            }
            cur = std::move(next);
        }
        return cur;
    };
}

// Pre-tokenizer preset selection (tokenizer.ggml.pre). Null pre_tokenizer =
// the built-in LLAMA3 scanner (BPEOptions default). add_bos / ignore_merges
// carry llama.cpp's per-preset defaults (metadata keys override in
// from_gguf).
struct GgufBpePreset {
    std::function<std::vector<std::string>(const std::string&)> pre_tokenizer;
    bool ignore_merges = false;
    bool add_bos = false;
    bool raw_utf8 = false;
};

GgufBpePreset gguf_bpe_preset(const std::string& pre) {
    GgufBpePreset p;
    if (pre == "llama-bpe" || pre == "llama3" || pre == "llama-v3" ||
        pre == "falcon3" || pre == "falcon-h1" || pre == "midm-2.0" ||
        pre == "jina-v5-nano" || pre == "lfm2") {
        p.ignore_merges = true;
        p.add_bos = true;
    } else if (pre == "gpt2" || pre == "gpt-2" || pre == "phi-2" ||
               pre == "jina-es" || pre == "jina-de" || pre == "gigachat" ||
               pre == "jina-v2-es" || pre == "jina-v2-de" ||
               pre == "a.x-4.0" || pre == "mellum" || pre == "modern-bert" ||
               pre == "mpt" || pre == "olmo" || pre == "jais" ||
               pre == "trillion" || pre == "granite-docling") {
        p.pre_tokenizer = gguf_split_pre({
            R"('s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S))",
        });
    } else if (pre == "cl100k_base") {
        p.pre_tokenizer = gguf_split_pre({
            R"('(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}++|\p{N}{1,3}+| ?[^\s\p{L}\p{N}]++[\r\n]*+|\s++$|\s*[\r\n]|\s+(?!\S)|\s)",
        });
    } else if (pre == "qwen2" || pre == "deepseek-r1-qwen" ||
               pre == "kormo" || pre == "f2llmv2") {
        p.pre_tokenizer = gguf_split_pre({
            R"((?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)",
        });
    } else if (pre == "deepseek-llm") {
        // llama.cpp LLAMA_VOCAB_PRE_TYPE_DEEPSEEK_LLM (main f1168ac, llama-vocab.cpp):
        // six regexes applied in order, clean_spaces=false (no effect in tekom —
        // whitespace semantics are carried by the regexes themselves).
        p.pre_tokenizer = gguf_split_pre({
            R"([\r\n])",
            R"(\s?[A-Za-zµÀ-ÖØ-öø-ƺƼ-ƿǄ-ʓʕ-ʯͰ-ͳͶͷͻ-ͽͿΆΈ-ΊΌΎ-ΡΣ-ϵϷ-ҁҊ-ԯԱ-ՖႠ-ჅᎠ-Ᏽᏸ-ᏽᲐ-ᲺᲽ-Ჿᴀ-ᴫᵫ-ᵷᵹ-ᶚḀ-ἕἘ-Ἕἠ-ὅὈ-Ὅὐ-ὗὙὛὝὟ-ώᾀ-ᾴᾶ-ᾼιῂ-ῄῆ-ῌῐ-ΐῖ-Ίῠ-Ῥῲ-ῴῶ-ῼℂℇℊ-ℓℕℙ-ℝℤΩℨK-ℭℯ-ℴℹℼ-ℿⅅ-ⅉⅎↃↄⰀ-ⱻⱾ-ⳤⳫ-ⳮⳲⳳꙀ-ꙭꚀ-ꚛꜢ-ꝯꝱ-ꞇꞋ-ꞎꭰ-ꮿﬀ-ﬆﬓ-ﬗＡ-Ｚａ-ｚ𐐀-𐑏𐒰-𐓓𐓘-𐓻𐲀-𐲲𐳀-𐳲𑢠-𑣟𞤀-𞥃]+)",
            R"(\s?[!-/:-~！-／：-～‘-‟　-。]+)",
            R"(\s+$)",
            R"([一-龥ࠀ-一가-퟿]+)",
            R"(\p{N}+)",
        });
    } else if (pre == "qwen35" || pre == "qwen4") {
        p.pre_tokenizer = gguf_split_pre({
            R"((?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)",
        });
    } else if (pre == "minicpm5") {
        p.pre_tokenizer = gguf_split_pre({
            R"(\p{N}{1,3})",
            R"((?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}+| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)",
        });
        p.ignore_merges = true;
    } else if (pre == "inkling2") {
        // llama.cpp maps inkling2 to GPT4O preset: the lookahead-aware GPT4O
        // regex, ignore_merges=true, clean_spaces=false, special_bos_id=NULL.
        p.pre_tokenizer = gguf_split_pre({
            R"([^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))*((?=[\p{L}\p{M}])([^A-Z]))+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))+((?=[\p{L}\p{M}])([^A-Z]))*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)",
        });
        p.ignore_merges = true;
    } else if (pre == "dbrx" || pre == "smaug") {
        // llama.cpp maps DBRX/Smaug to the llama3 pre-tokenizer with no
        // special flags — a null pre_tokenizer uses the built-in LLAMA3
        // scanner (granite-4.0-h uses pre='dbrx' with a GPT-2 BPE model).
    } else if (pre.empty() || pre == "default") {
        // llama.cpp's degraded fallback (it warns: generation quality
        // degrades; consider regenerating the model).
        p.pre_tokenizer = gguf_split_pre({
            R"([\p{P}\$\+<=>\^~\|]+)",
            R"('s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S))",
            R"(\p{N}+)",
            R"([0-9][0-9][0-9])",
        });
    } else {
        throw std::runtime_error(
            "Tokenizer::from_gguf: unknown pre-tokenizer: '" + pre + "'");
    }
    return p;
}

// Legacy GGUF model="vocab_only": the token list is the whole vocab and each
// UTF-8 code point maps to its token (llama.cpp dropped this type). A code
// point missing from the vocab throws.
class VocabOnlyTokenizer : public ITokenizer {
public:
    explicit VocabOnlyTokenizer(std::unordered_map<std::string, uint32_t> vocab)
        : vocab_(std::move(vocab)) {
        reverse_.reserve(vocab_.size());
        for (const auto& [s, id] : vocab_) {
            reverse_.emplace(id, s);
        }
    }

    std::vector<uint32_t> encode(const std::string& text) const override {
        std::vector<uint32_t> ids;
        size_t i = 0;
        while (i < text.size()) {
            size_t p = i;
            unicode::utf8_next(text, p);
            const std::string cp(text, i, p - i);
            auto it = vocab_.find(cp);
            if (it == vocab_.end()) {
                throw std::runtime_error(
                    "VocabOnlyTokenizer: code point not in vocab: " + cp);
            }
            ids.push_back(it->second);
            i = p;
        }
        return ids;
    }

    std::string decode(const std::vector<uint32_t>& tokens) const override {
        std::string out;
        for (uint32_t id : tokens) {
            auto it = reverse_.find(id);
            if (it != reverse_.end()) out += it->second;
        }
        return out;
    }

    std::string type() const override { return "vocab_only"; }
    size_t vocab_size() const override { return vocab_.size(); }

private:
    std::unordered_map<std::string, uint32_t> vocab_;
    std::unordered_map<uint32_t, std::string> reverse_;
};

}  // namespace

std::unique_ptr<Tokenizer> Tokenizer::from_file(const std::string& filepath) {
    // SentencePiece binary .model sidecar: self-contained engine (its own
    // nmt_nfkc normalization), no JSON pipeline — wrap the core only.
    {
        const std::string kSuffix = ".model";
        if (filepath.size() >= kSuffix.size()) {
            bool spm = true;
            for (size_t i = 0; i < kSuffix.size(); i++) {
                const char a =
                    static_cast<char>(std::tolower(static_cast<unsigned char>(
                        filepath[filepath.size() - kSuffix.size() + i])));
                if (a != kSuffix[i]) {
                    spm = false;
                    break;
                }
            }
            if (spm) {
                auto tokenizer = std::make_unique<Tokenizer>();
                tokenizer->tokenizer_ =
                    SentencePieceTokenizer::from_file(filepath);
                return tokenizer;
            }
        }
    }
    std::ifstream file(filepath);
    if (!file.is_open()) {
        throw std::runtime_error("Tokenizer: cannot open file: " + filepath);
    }

    std::stringstream buffer;
    buffer << file.rdbuf();
    std::string json_str = buffer.str();

    return from_json(json_str);
}

std::unique_ptr<Tokenizer> Tokenizer::from_file(
    const std::string& filepath,
    const std::vector<std::string>& pre,
    const std::string& model) {
    // GGUF metadata hints: tiktoken files are plain byte-level BPE with
    // byte_fallback=false (the engine supports them, B10); the hints are
    // informational for the sidecar path. The GGUF-embedded (no-sidecar)
    // build is Tokenizer::from_gguf.
    (void)pre;
    (void)model;
    return from_file(filepath);
}

std::unique_ptr<Tokenizer> Tokenizer::from_gguf(const GgufTokenizerData& d) {
    if (d.tokens.empty()) {
        throw std::runtime_error("Tokenizer::from_gguf: empty token list");
    }
    const size_t n_tokens = d.tokens.size();

    // GGUF tokens are index-addressed (id = list position). Decode is
    // id-indexed; the string map (first occurrence wins on duplicates)
    // serves the encode lookups, like llama.cpp.
    std::unordered_map<std::string, uint32_t> vocab;
    vocab.reserve(n_tokens);
    for (size_t i = 0; i < n_tokens; ++i) {
        vocab.emplace(d.tokens[i], static_cast<uint32_t>(i));
    }

    // Special ids: -1 = absent from the metadata, the llama.cpp per-model
    // default applies, and an out-of-range id is treated as absent.
    auto in_range = [n_tokens](int32_t id) -> std::optional<uint32_t> {
        if (id < 0 || static_cast<size_t>(id) >= n_tokens) return std::nullopt;
        return static_cast<uint32_t>(id);
    };
    auto id_or = [in_range](int32_t meta, int32_t def) {
        return in_range(meta >= 0 ? meta : def);
    };

    auto tok = std::make_unique<Tokenizer>();

    if (d.model == "gpt2" || d.model == "llama" || d.model == "tiktoken" ||
        d.model == "gemma4") {
        if (d.model == "llama" && !d.scores.empty()) {
            throw std::runtime_error(
                "Tokenizer::from_gguf: model=llama with token scores is the "
                "Llama-4 SPM GGUF format (not supported; use the HF sidecar)");
        }
        // gemma4 is an SPM-style raw-UTF-8 BPE (pre-tokenizer splits on
        // newlines only, escape_whitespaces normalizer escapes spaces to
        // U+2581, merges always run). The reference sets tokenizer_pre =
        // "gemma4" explicitly, independent of tokenizer.ggml.pre — the key
        // is absent from gemma4 GGUFs, so the preset is forced by the model.
        // gemma4 GGUFs carry a placeholder scores array (all -1000.0); the
        // BPE merge loop ignores scores (ranks only), so they are dropped.
        const bool gemma4 = d.model == "gemma4";
        const GgufBpePreset preset = gemma4
            ? (GgufBpePreset{gguf_split_pre({R"([^\n]+|[\n]+)"}),
                             /*ignore_merges=*/false,
                             /*add_bos=*/false,
                             /*raw_utf8=*/true})
            : gguf_bpe_preset(d.pre);

        // llama.cpp per-model special-id defaults (metadata overrides).
        const int32_t def_bos =
            d.model == "gpt2" ? 11 : d.model == "llama" ? 1 : -1;
        const int32_t def_eos =
            d.model == "gpt2" ? 11 : d.model == "llama" ? 2 : -1;
        const int32_t def_unk = d.model == "llama" ? 0 : -1;
        const auto bos = id_or(d.bos_id, def_bos);
        const auto eos = id_or(d.eos_id, def_eos);
        const auto unk = id_or(d.unk_id, def_unk);

        std::vector<std::pair<std::string, std::string>> merges;
        merges.reserve(d.merges.size());
        for (const auto& m : d.merges) {
            const size_t sp = m.find(' ');
            if (sp == std::string::npos || sp == 0 || sp + 1 >= m.size()) {
                throw std::runtime_error(
                    "Tokenizer::from_gguf: malformed merge: '" + m + "'");
            }
            merges.emplace_back(m.substr(0, sp), m.substr(sp + 1));
        }

        const bool add_bos = d.add_bos_set ? d.add_bos : preset.add_bos;
        BPEOptions opts;
        opts.pre_tokenizer = preset.pre_tokenizer;  // null = built-in LLAMA3
        opts.ignore_merges = preset.ignore_merges;
        opts.raw_utf8 = preset.raw_utf8;
        if (add_bos && bos) {
            opts.bos_id = *bos;
        }
        // gemma4 (and sarvam-moe / domyn-small): escape_whitespaces — the
        // normalizer rewrites every space to the U+2581 marker before the
        // pre-tokenizer sees the text (llama.cpp's gemma4 pre-type).
        if (gemma4) {
            tok->normalizer_ = std::make_unique<ReplaceNormalizer>(
                " ", "\xE2\x96\x81", false);
        }

        // A2a — llama.cpp's tokenizer_st_partition: every special token
        // (CONTROL / UNKNOWN / USER_DEFINED typed in the GGUF attribute array,
        // plus every id named in the GGUF special-id keys) is emitted ATOMIC
        // pre-BPE, never split by the pre-tokenizer. Without this, e.g. the
        // chat-template's <|im_start|> splits into ~6 plain tokens.
        std::set<uint32_t> special_ids_set;
        auto mark_special = [&special_ids_set, &in_range](int32_t id) {
            if (auto r = in_range(id)) special_ids_set.insert(*r);
        };
        // Metadata-DECLARED special ids only — never the per-model defaults.
        // Upstream builds its atomic special-token cache from the GGUF
        // token_type attributes alone (llama-vocab.cpp cache_special_tokens);
        // the gpt2 default bos/eos id 11 is a NORMAL byte-level piece (",")
        // in modern vocabs, and marking it atomic split every comma out of
        // its BPE chunk (qwen4 oracle parity: upstream merged "`," into one
        // token, tekom emitted "`" + atomic ","). The defaults still feed the
        // BOS/EOS-append logic above — that matches upstream's usage.
        mark_special(d.bos_id);
        mark_special(d.eos_id);
        mark_special(d.unk_id);
        for (int32_t id : d.special_ids) mark_special(id);
        if (!d.token_type.empty()) {
            for (size_t i = 0; i < d.token_type.size() && i < n_tokens; ++i) {
                const int32_t attr = d.token_type[i];
                if (attr == 2 || attr == 3 || attr == 4) {  // UNKNOWN/CONTROL/USER_DEFINED
                    special_ids_set.insert(static_cast<uint32_t>(i));
                }
            }
        }
        for (uint32_t id : special_ids_set) {
            if (id >= n_tokens) continue;
            const std::string& content = d.tokens[id];
            if (content.empty()) continue;
            BPEOptions::AddedToken at;
            at.content = content;
            at.id = id;
            at.special = true;
            opts.added_tokens.push_back(at);
        }
        tok->tokenizer_ = std::make_unique<BPETokenizer>(
            std::move(vocab), std::move(merges), unk ? *unk : 0, 0,
            add_bos && static_cast<bool>(bos), std::move(opts));

        // BOS is the core's job (id-based, 0 allowed); the orchestrator
        // handles EOS, which llama.cpp BPE never auto-appends.
        tok->add_bos_ = false;
        tok->bos_token_id_ = bos ? *bos : 0;  // decode() strips a leading BOS
        tok->eos_token_id_ = eos ? *eos : 0;
        tok->add_eos_ = d.add_eos_set ? d.add_eos : false;
        return tok;
    }

    if (d.model == "bert") {
        // llama.cpp per-model special-id defaults (metadata overrides).
        const auto bos = id_or(d.bos_id, 101);
        const auto eos = id_or(d.eos_id, 102);
        const auto unk = id_or(d.unk_id, 100);
        const auto sep = id_or(d.sep_id, 102);

        // Longest vocab token (bytes) caps the WordPiece candidate scan.
        size_t max_tok = 0;
        for (const auto& [s, id] : vocab) {
            (void)id;
            max_tok = std::max(max_tok, s.size());
        }

        // llama.cpp WPM (llm_tokenizer_wpm_session::tokenize): words are
        // pre-split on whitespace/punctuation/ASCII symbols/CJK, each
        // word's subwords are greedy longest matches over the raw
        // substrings of "<phantom-space>word" (markers are baked into the
        // stored token text), and an unmatched fragment discards the word
        // (a single unk). The scores array is not used (WordPiece has no
        // merge scores).
        tok->tokenizer_ = std::make_unique<WordPieceTokenizer>(
            std::move(vocab), unk ? *unk : 100, "##", max_tok,
            std::string("\xe2\x96\x81"), true, true);

        // llama.cpp WPM preprocess defaults (no tokenizer.ggml.normalizer
        // key in real bert GGUFs): lowercase=true, nfc=false,
        // strip_accents=true. Only the ASCII lowercase half is available
        // in this engine; Unicode lowercasing / strip_accents /
        // clean_text / handle_chinese_chars are not applied (documented
        // divergence).
        tok->normalizer_ = std::make_unique<LowercaseNormalizer>();

        tok->add_bos_ = d.add_bos_set ? d.add_bos : true;  // WPM defaults
        tok->bos_token_id_ = bos ? *bos : 0;
        tok->eos_token_id_ = eos ? *eos : 0;
        tok->add_eos_ = d.add_eos_set ? d.add_eos : false;
        if (d.add_sep_set ? d.add_sep : true) {
            tok->sep_id_ = sep ? *sep : 0;
        }
        return tok;
    }

    if (d.model == "vocab_only") {
        tok->tokenizer_ = std::make_unique<VocabOnlyTokenizer>(std::move(vocab));
        tok->add_bos_ = false;  // no special tokens (llama.cpp: all NULL)
        return tok;
    }

    throw std::runtime_error(
        "Tokenizer::from_gguf: unsupported tokenizer model: '" + d.model + "'");
}

std::unique_ptr<Tokenizer> Tokenizer::from_gguf_file(
    const std::string& filepath) {
    auto meta = GgufParser::get_metadata(filepath);
    const auto find = [&meta](const char* key) -> const std::string* {
        auto it = meta.find(key);
        return it == meta.end() ? nullptr : &it->second;
    };
    if (!find("tokenizer.ggml.model") || !find("tokenizer.ggml.tokens")) {
        throw std::runtime_error(
            "Tokenizer::from_gguf_file: no embedded tokenizer: " + filepath);
    }
    GgufTokenizerData d;
    d.model = *find("tokenizer.ggml.model");
    // pre is a plain string in real GGUFs (gguf-py writes add_string) but
    // a string array in the GGUF spec; accept both.
    if (auto it = meta.find("tokenizer.ggml.pre"); it != meta.end()) {
        if (!it->second.empty() && it->second.front() == '[') {
            auto arr = GgufParser::get_string_array(filepath, "tokenizer.ggml.pre");
            if (!arr.empty()) d.pre = arr.front();
        } else {
            d.pre = it->second;
        }
    }
    d.tokens = GgufParser::get_string_array(filepath, "tokenizer.ggml.tokens");
    if (meta.count("tokenizer.ggml.merges")) {
        d.merges = GgufParser::get_string_array(filepath, "tokenizer.ggml.merges");
    }
    if (meta.count("tokenizer.ggml.scores")) {
        d.scores = GgufParser::get_float_array(filepath, "tokenizer.ggml.scores");
    }
    const auto id_key = [&find](const char* key) -> int32_t {
        const auto* v = find(key);
        return v ? static_cast<int32_t>(std::stoll(*v)) : -1;
    };
    const auto bool_key = [&find](const char* key) -> std::pair<bool, bool> {
        const auto* v = find(key);
        return v ? std::make_pair(true, *v == "true")
                 : std::make_pair(false, false);
    };
    d.bos_id = id_key("tokenizer.ggml.bos_token_id");
    d.eos_id = id_key("tokenizer.ggml.eos_token_id");
    d.unk_id = id_key("tokenizer.ggml.unknown_token_id");
    d.pad_id = id_key("tokenizer.ggml.padding_token_id");
    d.sep_id = id_key("tokenizer.ggml.seperator_token_id");
    // Extra special-id keys the partition reads (beyond bos/eos/unk/sep/pad):
    // the llama.cpp special-token enumeration. pad/sep are already stored as
    // scalar fields; the rest go into special_ids (deduped + validated later).
    for (const char* key : {
             "tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id",
             "tokenizer.ggml.mask_token_id", "tokenizer.ggml.cls_token_id",
             "tokenizer.ggml.fim_pre_token_id", "tokenizer.ggml.fim_suf_token_id",
             "tokenizer.ggml.fim_mid_token_id", "tokenizer.ggml.fim_pad_token_id",
             "tokenizer.ggml.fim_rep_token_id", "tokenizer.ggml.fim_sep_token_id"}) {
        const auto id = id_key(key);
        if (id >= 0) d.special_ids.push_back(id);
    }
    if (d.pad_id >= 0) d.special_ids.push_back(d.pad_id);
    if (d.sep_id >= 0) d.special_ids.push_back(d.sep_id);

    // tokenizer.ggml.token_type: per-token attribute array (llama.cpp
    // LLAMA_TOKEN_TYPE: UNDEFINED=0, NORMAL=1, UNKNOWN=2, CONTROL=3,
    // USER_DEFINED=4, UNUSED=5, BYTE=6). Stored in metadata as "[a,b,c]".
    if (auto it = meta.find("tokenizer.ggml.token_type"); it != meta.end()) {
        const std::string& s = it->second;
        if (s.size() >= 2 && s.front() == '[' && s.back() == ']') {
            std::string inner = s.substr(1, s.size() - 2);
            std::string cur;
            for (size_t i = 0; i <= inner.size(); ++i) {
                if (i == inner.size() || inner[i] == ',') {
                    if (!cur.empty()) d.token_type.push_back(std::stoi(cur));
                    cur.clear();
                    continue;
                }
                cur += inner[i];
            }
        }
    }
    auto [s, v] = bool_key("tokenizer.ggml.add_bos_token");
    d.add_bos_set = s; d.add_bos = v;
    std::tie(s, v) = bool_key("tokenizer.ggml.add_eos_token");
    d.add_eos_set = s; d.add_eos = v;
    std::tie(s, v) = bool_key("tokenizer.ggml.add_sep_token");
    d.add_sep_set = s; d.add_sep = v;
    return from_gguf(d);
}

std::unique_ptr<Tokenizer> Tokenizer::from_json(const std::string& json_str) {
    JsonValue json = JsonParser::parse(json_str);
    return parse_from_json(json);
}

std::unique_ptr<Tokenizer> Tokenizer::parse_from_json(const JsonValue& json) {
    if (!json.is_object()) {
        throw std::runtime_error("Tokenizer: JSON root must be an object");
    }

    // Schema auto-detect: HF `tokenizer.json` = root `model` object;
    // otherwise the legacy custom `type` path below. Some real-world files
    // omit `model.type` (gpt2/bart/roberta/bert/t5 in this world), so the
    // model object's presence + vocab is the dispatch test.
    if (json["model"].is_object() &&
        (json["model"]["type"].is_string() || json["model"].has_key("vocab"))) {
        return parse_from_hf(json);
    }

    auto tokenizer = std::make_unique<Tokenizer>();

    // Extract type field
    std::string type_str = json["type"].as_string();
    if (type_str.empty()) {
        // Flat vocab map (e.g. HF vocab.json): string -> int at the root.
        // The "vocab_only" / WordLevel behavior (flat vocab, greedy
        // longest-match, UNK per code point) is exactly UnigramTokenizer's
        // algorithm, so it is reused instead of a separate class.
        const auto& obj = json.as_object();
        bool flat = !obj.empty();
        for (const auto& [k, v] : obj) {
            if (!v.is_number()) {
                flat = false;
                break;
            }
        }
        if (!flat) {
            throw std::runtime_error(
                "Tokenizer: unrecognized schema (no 'type' or 'model' field)");
        }
        std::vector<SentencePiece> pieces;
        pieces.reserve(obj.size());
        for (const auto& [k, v] : obj) {
            pieces.emplace_back(k, static_cast<uint32_t>(v.as_int()));
        }
        tokenizer->tokenizer_ =
            std::make_unique<UnigramTokenizer>(std::move(pieces), 0);
        return tokenizer;
    }

    // Extract common fields
    uint32_t unk_token_id = json["unk_token_id"].as_int(0);
    uint32_t bos_token_id = json["bos_token_id"].as_int(0);
    uint32_t eos_token_id = json["eos_token_id"].as_int(0);

    // Dispatch based on type
    if (type_str == "bpe") {
        // Extract vocab
        auto vocab_json = json["vocab"];
        if (!vocab_json.is_object()) {
            throw std::runtime_error("Tokenizer: BPE 'vocab' must be an object");
        }

        std::unordered_map<std::string, uint32_t> vocab;
        for (auto& [key, value] : vocab_json.as_object()) {
            vocab[key] = static_cast<uint32_t>(value.as_int());
        }

        // Extract merges
        std::vector<std::pair<std::string, std::string>> merges;
        auto merges_json = json["merges"];
        if (merges_json.is_array()) {
            for (size_t i = 0; i < merges_json.size(); i++) {
                auto merge_arr = merges_json[i];
                if (merge_arr.is_array() && merge_arr.size() >= 2) {
                    std::string left = merge_arr[0].as_string();
                    std::string right = merge_arr[1].as_string();
                    merges.push_back({left, right});
                }
            }
        }

        // Optional "add_bos": true prepends the BOS token on encode
        // (llama.cpp behavior for tokenizer.ggml.pre = "llama-bpe").
        bool add_bos = json["add_bos"].as_bool(false);
        tokenizer->tokenizer_ = std::make_unique<BPETokenizer>(
            std::move(vocab), std::move(merges), unk_token_id, 0, add_bos
        );
        // Like the GGUF path: when the core owns the BOS the orchestrator
        // must not prepend a second one (double "<s>").
        if (add_bos) tokenizer->add_bos_ = false;

    } else if (type_str == "wordpiece") {
        // Extract vocab
        auto vocab_json = json["vocab"];
        if (!vocab_json.is_object()) {
            throw std::runtime_error("Tokenizer: WordPiece 'vocab' must be an object");
        }

        std::unordered_map<std::string, uint32_t> vocab;
        for (auto& [key, value] : vocab_json.as_object()) {
            vocab[key] = static_cast<uint32_t>(value.as_int());
        }

        // Extract WordPiece-specific fields
        std::string continuation_marker = json["continuation_marker"].as_string("##");
        size_t max_chars_per_word = static_cast<size_t>(json["max_chars_per_word"].as_int(100));

        tokenizer->tokenizer_ = std::make_unique<WordPieceTokenizer>(
            std::move(vocab), unk_token_id, continuation_marker, max_chars_per_word
        );

    } else if (type_str == "unigram") {
        // Extract pieces
        auto pieces_json = json["pieces"];
        if (!pieces_json.is_array()) {
            throw std::runtime_error("Tokenizer: Unigram 'pieces' must be an array");
        }

        std::vector<SentencePiece> pieces;
        for (size_t i = 0; i < pieces_json.size(); i++) {
            auto piece_json = pieces_json[i];
            if (piece_json.is_object()) {
                std::string text = piece_json["text"].as_string();
                uint32_t id = static_cast<uint32_t>(piece_json["id"].as_int());
                pieces.emplace_back(std::move(text), id);
            }
        }

        tokenizer->tokenizer_ = std::make_unique<UnigramTokenizer>(
            std::move(pieces), unk_token_id
        );

    } else {
        throw std::runtime_error("Tokenizer: unknown type: " + type_str);
    }

    // Set BOS/EOS for post-processing.
    // llama.cpp semantics: BOS is prepended for some tokenizer presets and
    // EOS is never auto-appended on encode, so both are opt-in. The wrapper
    // keeps its historical BOS behavior (append when id > 0); EOS only when
    // "add_eos": true is present in the JSON.
    tokenizer->bos_token_id_ = bos_token_id;
    tokenizer->eos_token_id_ = eos_token_id;
    tokenizer->add_eos_ = json["add_eos"].as_bool(false);

    return tokenizer;
}

std::unique_ptr<Tokenizer> Tokenizer::parse_from_hf(const JsonValue& json) {
    auto tokenizer = std::make_unique<Tokenizer>();
    const JsonValue& model = json["model"];
    // `model.type` is missing in some real files (gpt2/bart/roberta/bert/t5
    // in this world). Infer it: merges => BPE; token->int vocab =>
    // WordPiece; id->token vocab => Unigram.
    std::string mtype = model["type"].as_string();
    if (mtype.empty() && model.has_key("vocab")) {
        if (model.has_key("merges")) {
            mtype = "BPE";
        } else {
            // Distinguish by vocab direction (first entry is enough: HF
            // keeps vocabs homogeneous). A pair-array vocab (Unigram's
            // 0.22.x form) has no direction — it is Unigram by exclusion.
            bool wordpiece = false;
            if (model["vocab"].is_object()) {
                const auto& obj = model["vocab"].as_object();
                if (!obj.empty()) wordpiece = obj.begin()->second.is_number();
            }
            mtype = wordpiece ? "WordPiece" : "Unigram";
        }
    }

    // normalizer: null = none; see build_hf_normalizer for the supported
    // types (NFC/NFKC/NFD/NFKD, BertNormalizer, Sequence, Replace,
    // StripAccents, Lowercase, Precompiled).
    if (json.has_key("normalizer") && !json["normalizer"].is_null()) {
        tokenizer->normalizer_ = build_hf_normalizer(json["normalizer"]);
    }

    // decoder: only ByteLevel occurs for byte-level models; its
    // add_prefix_space is IGNORED on decode (oracle-verified: decode never
    // re-adds a prefix space). Parsed for validation, not applied.
    // Metaspace (unigram files) is fully parsed by the Unigram branch.
    // WordPiece (BERT files, {prefix, cleanup}) is parsed for validation
    // only: WordPieceTokenizer::decode already joins `##` continuations and
    // space-separates word starts, which matches the cleanup=true intent.
    if (json.has_key("decoder") && !json["decoder"].is_null()) {
        const std::string dtype = json["decoder"]["type"].as_string();
        if (dtype != "ByteLevel" && dtype != "Metaspace" && dtype != "WordPiece") {
            throw std::runtime_error("HF tokenizer: unsupported decoder: " + dtype);
        }
    }

    // post_processor: pair/single templates (pinned v0.22.2, oracle-
    // verified):
    //   RobertaProcessing(sep, cls): single = CLS A SEP,
    //                                pair   = CLS A SEP SEP B SEP
    //   BertProcessing(sep, cls):    single = CLS A SEP,
    //                                pair   = CLS A SEP B SEP
    //   TemplateProcessing: generic piece arrays —
    //     {"Sequence":{"id":"A"|"B"}} = whole sequence,
    //     {"SpecialToken":{"id":"<content>"|"n"}} = fixed token IDs
    //     (string resolved against added_tokens).
    // trim_offsets / add_prefix_space fields are parsed for validation but
    // not applied: offsets are not tracked, and real files carry the
    // matching setting on the pre_tokenizer. type_id is ignored (single
    // vocab). The template REPLACES the legacy BOS/EOS append in encode;
    // it is applied unconditionally (the engine always uses
    // add_special_tokens semantics).
    if (json.has_key("post_processor") && !json["post_processor"].is_null()) {
        const JsonValue& pp = json["post_processor"];
        const std::string ptype = pp["type"].as_string();

        auto special_id = [&](const std::string& content) -> uint32_t {
            if (json.has_key("added_tokens")) {
                for (const auto& at : json["added_tokens"].as_array()) {
                    if (at["content"].as_string() == content) {
                        return static_cast<uint32_t>(at["id"].as_int());
                    }
                }
            }
            throw std::runtime_error("HF tokenizer: post_processor special "
                                     "token '" + content +
                                     "' not found in added_tokens");
        };
        auto pair_id = [&](const std::string& key) -> uint32_t {
            const JsonValue& s = pp[key];
            if (!s.is_array() || s.size() < 2 || !s[1].is_number()) {
                throw std::runtime_error("HF tokenizer: post_processor '" +
                                         key + "' must be [string, id]");
            }
            return static_cast<uint32_t>(s[1].as_int());
        };

        if (ptype == "ByteLevel") {
            // gpt2.json carries the decoder hint under post_processor;
            // validated, not applied (no-op for template purposes).
        } else if (ptype == "RobertaProcessing" || ptype == "BertProcessing") {
            Tokenizer::PpPiece seq_a;
            seq_a.is_seq = true;
            Tokenizer::PpPiece seq_b;
            seq_b.is_seq = true;
            seq_b.seq = 1;
            Tokenizer::PpPiece cls;
            cls.ids.push_back(pair_id("cls"));
            Tokenizer::PpPiece sep;
            sep.ids.push_back(pair_id("sep"));
            tokenizer->pp_single_ = {cls, seq_a, sep};
            if (ptype == "RobertaProcessing") {
                // roberta doubles the SEP between the sequences.
                tokenizer->pp_pair_ = {cls, seq_a, sep, sep, seq_b, sep};
            } else {
                tokenizer->pp_pair_ = {cls, seq_a, sep, seq_b, sep};
            }
        } else if (ptype == "TemplateProcessing") {
            // `special_tokens` table (1.0 spelling): identifier ->
            // {ids: [...], id, tokens}. A SpecialToken piece references a
            // table entry and expands to ALL its ids; the added_tokens
            // content lookup is the fallback for tables that omit an entry.
            std::map<std::string, std::vector<uint32_t>> special_table;
            if (pp.has_key("special_tokens") && pp["special_tokens"].is_object()) {
                for (const auto& [name, entry] : pp["special_tokens"].as_object()) {
                    std::vector<uint32_t> ids;
                    if (entry.has_key("ids") && entry["ids"].is_array()) {
                        for (const auto& idv : entry["ids"].as_array()) {
                            ids.push_back(static_cast<uint32_t>(idv.as_int()));
                        }
                    }
                    special_table.emplace(name, std::move(ids));
                }
            }
            auto resolve_special = [&](const std::string& name) {
                std::vector<uint32_t> ids;
                auto it = special_table.find(name);
                if (it != special_table.end() && !it->second.empty()) {
                    return it->second;
                }
                ids.push_back(special_id(name));
                return ids;
            };
            auto parse_pieces = [&](const std::string& key) {
                std::vector<Tokenizer::PpPiece> out;
                if (!pp.has_key(key)) return out;
                const JsonValue& arr = pp[key];
                if (!arr.is_array()) {
                    throw std::runtime_error("HF tokenizer: TemplateProcessing '" +
                                             key + "' must be an array");
                }
                bool saw_a = false, saw_b = false;
                for (const auto& piece : arr.as_array()) {
                    if (piece.has_key("Sequence")) {
                        const std::string sid =
                            piece["Sequence"]["id"].as_string();
                        Tokenizer::PpPiece p;
                        p.is_seq = true;
                        if (sid == "A") {
                            saw_a = true;
                        } else if (sid == "B") {
                            p.seq = 1;
                            saw_b = true;
                        } else {
                            throw std::runtime_error(
                                "HF tokenizer: unknown template sequence: " + sid);
                        }
                        out.push_back(p);
                    } else if (piece.has_key("SpecialToken")) {
                        const JsonValue& idv = piece["SpecialToken"]["id"];
                        Tokenizer::PpPiece p;
                        if (idv.is_number()) {
                            p.ids.push_back(static_cast<uint32_t>(idv.as_int()));
                        } else {
                            p.ids = resolve_special(idv.as_string());
                        }
                        out.push_back(p);
                    } else {
                        throw std::runtime_error(
                            "HF tokenizer: template piece has neither "
                            "'Sequence' nor 'SpecialToken'");
                    }
                }
                if (!saw_a) {
                    throw std::runtime_error(
                        "HF tokenizer: TemplateProcessing '" + key +
                        "' does not reference sequence A");
                }
                if (key == "pair" && !saw_b) {
                    throw std::runtime_error(
                        "HF tokenizer: TemplateProcessing 'pair' does not "
                        "reference sequence B");
                }
                return out;
            };
            tokenizer->pp_single_ = parse_pieces("single");
            tokenizer->pp_pair_ = parse_pieces("pair");
            if (tokenizer->pp_single_.empty()) {
                throw std::runtime_error(
                    "HF tokenizer: TemplateProcessing needs a 'single' template");
            }
        } else {
            throw std::runtime_error(
                "HF tokenizer: unsupported post_processor: " + ptype);
        }
    }

    if (mtype == "BPE") {
        const JsonValue& vocab_json = model["vocab"];
        if (!vocab_json.is_object()) {
            throw std::runtime_error("HF tokenizer: BPE 'model.vocab' must be an object");
        }
        std::unordered_map<std::string, uint32_t> vocab;
        vocab.reserve(vocab_json.size());
        for (const auto& [key, value] : vocab_json.as_object()) {
            vocab[key] = static_cast<uint32_t>(value.as_int());
        }

        std::vector<std::pair<std::string, std::string>> merges;
        if (model.has_key("merges")) {
            const auto& merges_json = model["merges"];
            if (!merges_json.is_array()) {
                throw std::runtime_error("HF tokenizer: 'model.merges' must be an array");
            }
            merges.reserve(merges_json.size());
            for (const auto& entry : merges_json.as_array()) {
                // Two on-wire forms: [["a","b"], ...] (Qwen) and
                // ["a b", ...] (Mistral-style, e.g. Cyber-Tiel). In
                // byte-level vocab strings the space byte is always the
                // character U+0120, so an ASCII space can only be the
                // separator — splitting at the first one is exact.
                if (entry.is_array() && entry.size() == 2) {
                    merges.emplace_back(entry[0].as_string(), entry[1].as_string());
                } else if (entry.is_string()) {
                    const std::string s = entry.as_string();
                    const size_t sp = s.find(' ');
                    if (sp != std::string::npos && sp > 0 && sp + 1 < s.size()) {
                        merges.emplace_back(s.substr(0, sp), s.substr(sp + 1));
                    }
                }
            }
        }

        BPEOptions opts;
        opts.hf_mode = true;
        // HF BPE default is ignore_merges=false (always run the merge loop);
        // the legacy tekom schema keeps its fast path.
        opts.ignore_merges = model["ignore_merges"].as_bool(false);
        // model.byte_fallback (default false): out-of-vocab chars decode to
        // per-byte <0xXX> ids (pinned 0.22.2 merge_word; see
        // BPETokenizer::append_piece_ids).
        opts.byte_fallback = model["byte_fallback"].as_bool(false);
        // No decoder in the file: 0.22.2's default decode is a " "-join of
        // the token strings; a present decoder keeps the byte-concatenation
        // path (oracle-verified).
        if (!json.has_key("decoder") || json["decoder"].is_null()) {
            opts.decode_join_space = true;
        }
        // model.unk_token is a STRING piece (its id comes from the vocab);
        // missing from the vocab is a load error (pinned
        // UnkTokenOutOfVocabulary). Absent/null = no UNK: out-of-vocab chars
        // are silently dropped on encode.
        if (model.has_key("unk_token") && !model["unk_token"].is_null()) {
            const std::string unk = model["unk_token"].as_string();
            const auto it = vocab.find(unk);
            if (it == vocab.end()) {
                throw std::runtime_error("HF tokenizer: BPE unk_token '" +
                                         unk + "' not in vocabulary");
            }
            opts.hf_unk_id = it->second;
        }
        // continuing_subword_prefix / end_of_word_suffix: null or empty in
        // every real file (whisper/qwen carry ""); non-empty is rejected
        // rather than approximated (pinned: applied per char before merging).
        for (const char* k : {"continuing_subword_prefix",
                              "end_of_word_suffix"}) {
            if (model.has_key(k) && !model[k].is_null() &&
                !model[k].as_string().empty()) {
                throw std::runtime_error(
                    "HF tokenizer: BPE '" + std::string(k) +
                    "' is not supported (must be null or empty)");
            }
        }
        if (json.has_key("pre_tokenizer") && !json["pre_tokenizer"].is_null()) {
            opts.pre_tokenizer = build_hf_pre_tokenizer(json["pre_tokenizer"]);
        } else {
            // No pre_tokenizer: the whole text is one piece (HF semantics).
            // Deliberately NOT the legacy LLAMA3 scanner.
            opts.pre_tokenizer = [](const std::string& t) {
                return std::vector<std::string>{t};
            };
        }
        if (json.has_key("added_tokens")) {
            const auto& added_json = json["added_tokens"];
            if (!added_json.is_array()) {
                throw std::runtime_error("HF tokenizer: 'added_tokens' must be an array");
            }
            for (const auto& at : added_json.as_array()) {
                BPEOptions::AddedToken tok;
                tok.content = at["content"].as_string();
                tok.id = static_cast<uint32_t>(at["id"].as_int());
                tok.special = at["special"].as_bool(false);
                // `normalized` (HF semantics): false = the content must be
                // run through the tokenizer's normalizer before use (done
                // below, matching what tokenizers does at construction);
                // true = use the content as-is. Boundary flags
                // single_word/lstrip/rstrip are honored in
                // BPETokenizer::encode_added_scan (pinned v0.22.2
                // added_vocabulary.rs semantics).
                tok.single_word = at["single_word"].as_bool(false);
                tok.lstrip = at["lstrip"].as_bool(false);
                tok.rstrip = at["rstrip"].as_bool(false);
                if (!at["normalized"].as_bool(false) && tokenizer->normalizer_) {
                    tok.content =
                        tokenizer->normalizer_->normalize(tok.content).text;
                }
                opts.added_tokens.push_back(std::move(tok));
            }
        }
        tokenizer->tokenizer_ =
            std::make_unique<BPETokenizer>(std::move(vocab), std::move(merges),
                                           0, 0, false, std::move(opts));
    } else if (mtype == "WordPiece") {
        const JsonValue& vocab_json = model["vocab"];
        if (!vocab_json.is_object()) {
            throw std::runtime_error("HF tokenizer: WordPiece 'model.vocab' must be an object");
        }
        std::unordered_map<std::string, uint32_t> vocab;
        vocab.reserve(vocab_json.size());
        for (const auto& [key, value] : vocab_json.as_object()) {
            vocab[key] = static_cast<uint32_t>(value.as_int());
        }
        // unk: tokenizers 0.22.x serializes `unk_token` (a STRING piece; the
        // id comes from the vocab) — a missing-from-vocab token is a load
        // error, same as the BPE path. `unk_id` (int) is accepted as a
        // fallback (GGUF-style files); neither present = id 0 (the
        // reference's default).
        uint32_t unk = 0;
        if (model.has_key("unk_token") && !model["unk_token"].is_null()) {
            const std::string unk_token = model["unk_token"].as_string();
            const auto it = vocab.find(unk_token);
            if (it == vocab.end()) {
                throw std::runtime_error("HF tokenizer: WordPiece unk_token '" +
                                         unk_token + "' not in vocabulary");
            }
            unk = it->second;
        } else if (model.has_key("unk_id") && !model["unk_id"].is_null()) {
            unk = static_cast<uint32_t>(model["unk_id"].as_int());
        }
        const std::string prefix =
            model.has_key("continuing_subword_prefix") &&
                    !model["continuing_subword_prefix"].is_null()
                ? model["continuing_subword_prefix"].as_string()
                : "##";
        const size_t max_chars =
            static_cast<size_t>(model["max_input_chars_per_word"].as_int(100));
        WordPieceTokenizer::PreTokenize pre;
        if (json.has_key("pre_tokenizer") && !json["pre_tokenizer"].is_null()) {
            pre = build_hf_pre_tokenizer(json["pre_tokenizer"]);
        }
        // drop_word_on_oov = the 0.22.2 whole-word-UNK semantics (a word
        // with any OOV fragment, or longer than max_chars code points, is
        // one unk).
        tokenizer->tokenizer_ = std::make_unique<WordPieceTokenizer>(
            std::move(vocab), unk, std::move(prefix), max_chars,
            /*word_start_marker=*/"", /*drop_word_on_oov=*/true,
            /*gguf_wpm=*/false, std::move(pre));
    } else if (mtype == "Unigram") {
        // 0.22.x HF schema: vocab is [[token, score], ...] (a map form is
        // rejected by the tokenizers wheel; tekom accepts it leniently with
        // zero scores — the Viterbi then ties on every path and the strict->
        // update keeps the first candidate seen, i.e. increasing prefix
        // length, which is deterministic).
        const JsonValue& vocab_json = model["vocab"];
        std::vector<std::pair<std::string, double>> vocab;
        if (vocab_json.is_array()) {
            vocab.reserve(vocab_json.size());
            for (const auto& entry : vocab_json.as_array()) {
                if (!entry.is_array() || entry.size() != 2 ||
                    !entry[0].is_string()) {
                    throw std::runtime_error(
                        "HF tokenizer: Unigram 'model.vocab' entries must be "
                        "[token, score] pairs");
                }
                vocab.emplace_back(entry[0].as_string(), entry[1].as_double());
            }
        } else if (vocab_json.is_object()) {
            for (const auto& [tok, score] : vocab_json.as_object()) {
                vocab.emplace_back(tok, 0.0);
            }
        } else {
            throw std::runtime_error(
                "HF tokenizer: Unigram 'model.vocab' must be an array or object");
        }

        // unk_id: u32 or null (absent == null).
        std::optional<uint32_t> unk_id;
        if (model.has_key("unk_id") && !model["unk_id"].is_null()) {
            unk_id = static_cast<uint32_t>(model["unk_id"].as_int());
        }

        UnigramViterbiOptions opts;
        opts.byte_fallback = model["byte_fallback"].as_bool(false);
        if (json.has_key("pre_tokenizer") && !json["pre_tokenizer"].is_null()) {
            opts.pre_tokenizer = build_hf_pre_tokenizer(json["pre_tokenizer"]);
        } else {
            // No pre_tokenizer: the whole text is one piece (HF semantics).
            opts.pre_tokenizer = [](const std::string& t) {
                return std::vector<std::string>{t};
            };
        }
        // decoder: real unigram files carry a Metaspace decoder or none
        // (0.22.2 decode: decoder chain, else join the strings with " ").
        if (json.has_key("decoder") && !json["decoder"].is_null()) {
            const JsonValue& dec = json["decoder"];
            if (dec["type"].as_string() != "Metaspace") {
                throw std::runtime_error(
                    "HF tokenizer: unsupported Unigram decoder: " +
                    dec["type"].as_string());
            }
            opts.decode_join_space = false;
            opts.metaspace_replacement = dec["replacement"].as_string();
            std::string scheme = dec["prepend_scheme"].as_string("always");
            if (scheme != "always" && scheme != "first" && scheme != "never") {
                throw std::runtime_error(
                    "HF tokenizer: unknown Metaspace prepend_scheme: " + scheme);
            }
            if (dec.has_key("add_prefix_space") && dec["add_prefix_space"].is_bool() &&
                !dec["add_prefix_space"].as_bool()) {
                if (scheme != "never") {
                    throw std::runtime_error(
                        "HF tokenizer: Metaspace decoder add_prefix_space "
                        "does not match declared prepend_scheme");
                }
                scheme = "never";
            }
            opts.metaspace_keep_first = (scheme == "never");
        }
        // added_tokens (all of them — the 0.22.2 pipeline scans for them
        // before the pre-tokenizer; the special flag drives decode skip).
        if (json.has_key("added_tokens")) {
            const auto& added_json = json["added_tokens"];
            if (!added_json.is_array()) {
                throw std::runtime_error(
                    "HF tokenizer: 'added_tokens' must be an array");
            }
            for (const auto& at : added_json.as_array()) {
                AddedTokenSpec spec;
                spec.content = at["content"].as_string();
                spec.id = static_cast<uint32_t>(at["id"].as_int());
                spec.special = at["special"].as_bool(false);
                spec.single_word = at["single_word"].as_bool(false);
                spec.lstrip = at["lstrip"].as_bool(false);
                spec.rstrip = at["rstrip"].as_bool(false);
                opts.added_tokens.push_back(std::move(spec));
            }
        }
        tokenizer->tokenizer_ = std::make_unique<UnigramViterbiTokenizer>(
            std::move(vocab), unk_id, std::move(opts));
    } else if (mtype == "WordLevel") {
        // WordLevel = flat vocab; reuse UnigramTokenizer (greedy
        // longest-match, UNK per code point — the VocabOnly behavior).
        const JsonValue& vocab_json = model["vocab"];
        if (!vocab_json.is_object()) {
            throw std::runtime_error("HF tokenizer: WordLevel 'model.vocab' must be an object");
        }
        std::vector<SentencePiece> pieces;
        pieces.reserve(vocab_json.size());
        for (const auto& [key, value] : vocab_json.as_object()) {
            pieces.emplace_back(key, static_cast<uint32_t>(value.as_int()));
        }
        tokenizer->tokenizer_ =
            std::make_unique<UnigramTokenizer>(std::move(pieces), 0);
    } else {
        throw std::runtime_error("HF tokenizer: unsupported model type: " + mtype);
    }

    return tokenizer;
}

std::string Tokenizer::normalize_text(const std::string& text) const {
    if (!normalizer_) {
        return text;
    }
    NormalizationResult result = normalizer_->normalize(text);
    return std::move(result.text);
}

std::vector<uint32_t> Tokenizer::core_encode(const std::string& text) const {
    // Step 1: Normalizer, then steps 2-3 on the result.
    return core_encode_normalized(normalize_text(text));
}

std::vector<uint32_t> Tokenizer::core_encode_normalized(
        const std::string& text) const {
    // Step 2: Pre-tokenization is the core tokenizer's job (each core owns
    // its own pre-tokenizer); the whole text is one split.
    std::vector<std::string> splits;
    splits.push_back(text);

    // Step 3: Core tokenizer on each split
    std::vector<uint32_t> tokens;
    if (text.empty()) {
        // Empty input: let the core tokenizer handle it (e.g. byte-level BPE
        // with add_bos emits the BOS token for empty text, matching
        // llama.cpp). Skipping empty splits here would drop that.
        tokens = tokenizer_->encode("");
    } else {
        tokens.reserve(splits.size() * 4);

        for (auto& split_text : splits) {
            if (split_text.empty()) {
                continue;
            }
            auto split_tokens = tokenizer_->encode(split_text);
            tokens.insert(tokens.end(), split_tokens.begin(), split_tokens.end());
        }
    }
    return tokens;
}

std::vector<uint32_t> Tokenizer::encode(const std::string& text) const {
    if (!tokenizer_) {
        throw std::runtime_error("Tokenizer: core tokenizer not initialized");
    }

    // LRU cache (item 13): keyed by the NORMALIZED text — every stage after
    // the normalizer is a pure function of it, so a hit returns the final
    // ids without re-running the pipeline.
    const std::string key = normalize_text(text);
    {
        std::lock_guard<std::mutex> lock(encode_cache_mutex_);
        const auto it = encode_cache_index_.find(key);
        if (it != encode_cache_index_.end()) {
            ++encode_cache_hits_;
            encode_cache_lru_.splice(encode_cache_lru_.begin(),
                                     encode_cache_lru_, it->second);
            return it->second->ids;
        }
        ++encode_cache_misses_;
    }

    std::vector<uint32_t> tokens = core_encode_normalized(key);

    // Step 4: Post-processor. An HF post_processor template (pinned
    // v0.22.2: applied iff add_special_tokens, which the engine always
    // uses) owns special-token insertion and replaces the legacy BOS/EOS
    // append; the top-level bos/eos fields are null in such files anyway.
    if (!pp_single_.empty()) {
        tokens = apply_pp_template(pp_single_, tokens, {});
    } else {
        // Step 4 (legacy): BOS when id > 0 (add_bos_ narrows it on the
        // GGUF path); EOS only when "add_eos" was set
        tokens = apply_post_processor(tokens,
                                      add_bos_ ? bos_token_id_ : 0,
                                      add_eos_ ? eos_token_id_ : 0);
        if (sep_id_ > 0) {
            tokens.push_back(sep_id_);
        }
    }

    {
        std::lock_guard<std::mutex> lock(encode_cache_mutex_);
        if (encode_cache_index_.find(key) != encode_cache_index_.end()) {
            // A concurrent encode() of the same text won the insert race;
            // its entry is at the front and our ids are deterministically
            // equal, so just return ours.
            return tokens;
        }
        if (encode_cache_lru_.size() >= kEncodeCacheMaxEntries) {
            const std::string lru_key = encode_cache_lru_.back().key;
            encode_cache_lru_.pop_back();
            encode_cache_index_.erase(lru_key);
        }
        encode_cache_lru_.push_front(EncodeCacheEntry{key, tokens});
        encode_cache_index_.emplace(encode_cache_lru_.front().key,
                                    encode_cache_lru_.begin());
    }
    return tokens;
}

Tokenizer::EncodeCacheStats Tokenizer::encode_cache_stats() const {
    std::lock_guard<std::mutex> lock(encode_cache_mutex_);
    EncodeCacheStats s;
    s.size = encode_cache_lru_.size();
    s.hits = encode_cache_hits_;
    s.misses = encode_cache_misses_;
    return s;
}

std::vector<uint32_t> Tokenizer::encode_pair(const std::string& primary,
                                             const std::string& secondary) const {
    if (!tokenizer_) {
        throw std::runtime_error("Tokenizer: core tokenizer not initialized");
    }

    std::vector<uint32_t> a = core_encode(primary);
    const std::vector<uint32_t> b = core_encode(secondary);
    if (!pp_single_.empty()) {
        if (pp_pair_.empty()) {
            throw std::runtime_error(
                "Tokenizer: encode_pair: post_processor has no pair template");
        }
        return apply_pp_template(pp_pair_, a, b);
    }
    // No HF post_processor: the oracle concatenates the sequences.
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

std::vector<uint32_t> Tokenizer::apply_pp_template(
    const std::vector<PpPiece>& tmpl,
    const std::vector<uint32_t>& primary,
    const std::vector<uint32_t>& secondary) const {
    std::vector<uint32_t> out;
    for (const auto& p : tmpl) {
        if (p.is_seq) {
            const auto& src = (p.seq == 0) ? primary : secondary;
            out.insert(out.end(), src.begin(), src.end());
        } else {
            out.insert(out.end(), p.ids.begin(), p.ids.end());
        }
    }
    return out;
}

std::string Tokenizer::decode(const std::vector<uint32_t>& tokens) const {
    return decode(tokens, false);
}

std::string Tokenizer::decode(const std::vector<uint32_t>& tokens,
                              bool skip_special_tokens) const {
    if (!tokenizer_) {
        throw std::runtime_error("Tokenizer: core tokenizer not initialized");
    }

    // Reverse post-processor: remove BOS/EOS
    std::vector<uint32_t> decoded_tokens = tokens;
    if (bos_token_id_ > 0 && !decoded_tokens.empty() && decoded_tokens[0] == bos_token_id_) {
        decoded_tokens.erase(decoded_tokens.begin());
    }
    if (eos_token_id_ > 0 && !decoded_tokens.empty() && decoded_tokens.back() == eos_token_id_) {
        decoded_tokens.pop_back();
    }

    // Core decoder (special-token skip forwarded when the core supports it)
    std::string result = tokenizer_->decode(decoded_tokens, skip_special_tokens);

    // No reverse pre-tokenizer pass: whitespace is carried in the tokens
    // themselves — the GPT-2 byte char U+0120 (0x20) for byte-level BPE,
    // U+2581 for SentencePiece, literal space tokens otherwise — so the
    // core decoder above already restores it. Nothing is lost at this
    // layer; round-trip space preservation is pinned in
    // tests/tokenizer/test_decode_whitespace.cpp.

    return result;
}

std::unique_ptr<Tokenizer::DecodeStream> Tokenizer::decode_stream(
        bool skip_special_tokens) const {
    if (!tokenizer_) {
        throw std::runtime_error("Tokenizer: core tokenizer not initialized");
    }
    auto stream = std::make_unique<DecodeStream>();
    stream->core_ = tokenizer_.get();
    stream->bos_id_ = bos_token_id_;
    stream->eos_id_ = eos_token_id_;
    stream->skip_special_ = skip_special_tokens;
    // Incremental byte-level output is only sound for the byte-chain
    // decode (per-token byte mapping + lossy UTF-8 at the end). Every
    // other core buffers and whole-decodes at finish() (documented
    // fallback; see DecodeStream).
    const auto* bpe = dynamic_cast<const BPETokenizer*>(tokenizer_.get());
    if (bpe && bpe->uses_byte_chain_decoder()) {
        stream->byte_chain_ = true;
        stream->bpe_ = bpe;
    }
    return stream;
}

std::string Tokenizer::DecodeStream::begin(const std::vector<uint32_t>& tokens) {
    return feed(tokens, true);
}

std::string Tokenizer::DecodeStream::append(const std::vector<uint32_t>& tokens) {
    if (!begun_) {
        throw std::runtime_error("DecodeStream: append() before begin()");
    }
    return feed(tokens, false);
}

std::string Tokenizer::DecodeStream::feed(const std::vector<uint32_t>& tokens,
                                          bool first) {
    if (finished_) {
        throw std::runtime_error(
            "DecodeStream: begin()/append() after finish()");
    }
    if (first) {
        if (begun_) {
            throw std::runtime_error("DecodeStream: begin() called twice");
        }
        begun_ = true;
    }
    // Leading BOS: position 0 of the OVERALL sequence, not of the first
    // chunk — the whole decode strips the front of the full sequence, so
    // an empty begin() must not disable the strip.
    size_t start = 0;
    if (!seq_started_ && bos_id_ > 0 && !tokens.empty() &&
        tokens[0] == bos_id_) {
        start = 1;
    }
    if (!tokens.empty()) {
        seq_started_ = true;
    }

    if (!byte_chain_) {
        // Whole-decode fallback: buffer, emit nothing until finish().
        auto it = tokens.begin();
        if (start) ++it;
        pending_ids_.insert(pending_ids_.end(), it, tokens.end());
        return "";
    }

    for (size_t i = start; i < tokens.size(); ++i) {
        if (eos_id_ > 0 && tokens[i] == eos_id_) {
            // The whole decode strips a FINAL EOS before the byte
            // mapping. Hold the token's bytes back until a later token
            // proves the EOS was not last (flush them, where they decode
            // normally); finish() drops a still-pending EOS.
            if (eos_pending_) {
                bpe_->decode_token_bytes(eos_id_, skip_special_, bytes_);
            }
            eos_pending_ = true;
            continue;
        }
        if (eos_pending_) {
            bpe_->decode_token_bytes(eos_id_, skip_special_, bytes_);
            eos_pending_ = false;
        }
        bpe_->decode_token_bytes(tokens[i], skip_special_, bytes_);
    }

    // Emit the largest prefix [consumed_, p) whose lossy decode is
    // SETTLED: walk units forward from consumed_ (always a unit
    // boundary). A multi-byte start whose sequence does not yet fit in
    // the buffer is the first unsettled byte — future bytes decide
    // between a valid character, a complete-length invalid unit (one
    // U+FFFD), and per-byte replacement. Every emitted unit — valid,
    // complete-invalid, or a stray byte — is self-contained, so decoding
    // the emitted prefix alone reproduces the whole decode's output for
    // it, and concatenating the chunks equals the whole decode byte for
    // byte. (Scanning only the buffer tail is NOT enough: a complete-
    // length invalid unit may start earlier and straddle a naive hold
    // point, e.g. C3 C3 = one U+FFFD in the whole decode.)
    const size_t n = bytes_.size();
    size_t p = consumed_;
    while (p < n) {
        const unsigned char b0 = static_cast<unsigned char>(bytes_[p]);
        const int len = (b0 & 0xE0) == 0xC0 ? 2
                        : (b0 & 0xF0) == 0xE0 ? 3
                        : (b0 & 0xF8) == 0xF0 ? 4 : 0;
        if (len >= 2 && p + static_cast<size_t>(len) > n) {
            break;  // truncated at the end: hold until more bytes arrive
        }
        p += (len >= 2) ? static_cast<size_t>(len) : 1;
    }
    std::string out;
    if (p > consumed_) {
        out = lossy_decode_bytes(
            reinterpret_cast<const unsigned char*>(bytes_.data()) + consumed_,
            p - consumed_);
    }
    consumed_ = p;
    return out;
}

std::string Tokenizer::DecodeStream::finish() {
    if (finished_) {
        throw std::runtime_error("DecodeStream: finish() called twice");
    }
    finished_ = true;
    if (!byte_chain_) {
        // Mirror the whole decode: strip a trailing EOS (last token of
        // the sequence), then whole-decode everything fed.
        if (eos_id_ > 0 && !pending_ids_.empty() &&
            pending_ids_.back() == eos_id_) {
            pending_ids_.pop_back();
        }
        std::string out = core_->decode(pending_ids_, skip_special_);
        pending_ids_.clear();
        return out;
    }
    // A pending trailing EOS (held back by feed) was the final token:
    // drop it, exactly what the whole decode strips. Its bytes never
    // entered bytes_, so there is nothing to retract and consumed_ can
    // never exceed the buffer size.
    std::string out = lossy_decode_bytes(
        reinterpret_cast<const unsigned char*>(bytes_.data()) + consumed_,
        bytes_.size() - consumed_);
    bytes_.clear();
    consumed_ = 0;
    return out;
}

std::string Tokenizer::type() const {
    if (tokenizer_) {
        return tokenizer_->type();
    }
    return "unknown";
}

size_t Tokenizer::vocab_size() const {
    if (tokenizer_) {
        return tokenizer_->vocab_size();
    }
    return 0;
}

std::vector<uint32_t> Tokenizer::apply_post_processor(
    const std::vector<uint32_t>& tokens,
    uint32_t bos_id,
    uint32_t eos_id
) {
    if (bos_id == 0 && eos_id == 0) {
        return tokens;
    }

    std::vector<uint32_t> result;
    result.reserve(tokens.size() + 2);

    if (bos_id > 0) {
        result.push_back(bos_id);
    }

    result.insert(result.end(), tokens.begin(), tokens.end());

    if (eos_id > 0) {
        result.push_back(eos_id);
    }

    return result;
}

} // namespace tekom
