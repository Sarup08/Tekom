#include "tekom/tokenizer/tokenizer.h"
#include "tekom/tokenizer/regex_split.h"
#include "tekom/tokenizer/sentencepiece.h"
#include "tekom/tokenizer/unicode_normalization.h"
#include "tekom/tokenizer/unigram_viterbi.h"
#include <cctype>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace tekom {

namespace {

using tokenizer::RegexSplitter;
using tokenizer::SplitBehavior;

// Build the pluggable HF pre-tokenizer from a `pre_tokenizer` object.
// Supports a `Sequence` of stages or a single stage (real HF shapes, as in
// the Qwen / Cyber / t5 fixtures):
//   Sequence{pretokenizers:[...]}
//   Split{pattern:{Regex:"..."}, behavior:"Isolated"|"Removed", invert:bool}
//   WhitespaceSplit — split at Unicode whitespace, delimiters removed
//   Metaspace{replacement, prepend_scheme, add_prefix_space, split}
//   ByteLevel{add_prefix_space, use_regex}
//   FixedLength{length}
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
    // tiktoken build is a separate entry point (B11).
    (void)pre;
    (void)model;
    return from_file(filepath);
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
        // (llama.cpp behavior for tokenizer.ggml.pre = "llama-bpe")
        bool add_bos = json["add_bos"].as_bool(false);
        tokenizer->tokenizer_ = std::make_unique<BPETokenizer>(
            std::move(vocab), std::move(merges), unk_token_id, 0, add_bos
        );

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

    // normalizer: null = none; NFC/NFKC = Unicode normalization (port of
    // CPython's unicodedata.normalize; see unicode_normalization.h).
    if (json.has_key("normalizer") && !json["normalizer"].is_null()) {
        const JsonValue& norm = json["normalizer"];
        const std::string ntype =
            norm.is_object() ? norm["type"].as_string() : norm.as_string();
        if (ntype == "NFC") {
            tokenizer->normalizer_ =
                std::make_unique<UnicodeNormalizer>(UnicodeNormalizer::Form::NFC);
        } else if (ntype == "NFKC") {
            tokenizer->normalizer_ =
                std::make_unique<UnicodeNormalizer>(UnicodeNormalizer::Form::NFKC);
        } else {
            throw std::runtime_error("HF tokenizer: unsupported normalizer: " + ntype);
        }
    }

    // decoder: only ByteLevel occurs for byte-level models; its
    // add_prefix_space is IGNORED on decode (oracle-verified: decode never
    // re-adds a prefix space). Parsed for validation, not applied.
    // Metaspace (unigram files) is fully parsed by the Unigram branch.
    if (json.has_key("decoder") && !json["decoder"].is_null()) {
        const std::string dtype = json["decoder"]["type"].as_string();
        if (dtype != "ByteLevel" && dtype != "Metaspace") {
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
        const uint32_t unk = static_cast<uint32_t>(model["unk_id"].as_int(0));
        tokenizer->tokenizer_ = std::make_unique<WordPieceTokenizer>(
            std::move(vocab), unk, "##", 100);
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

std::vector<uint32_t> Tokenizer::core_encode(const std::string& text) const {
    std::string current_text = text;

    // Step 1: Normalizer
    if (normalizer_) {
        NormalizationResult result = normalizer_->normalize(current_text);
        current_text = std::move(result.text);
    }

    // Step 2: Pre-tokenizer
    std::vector<std::string> splits;
    if (pre_tokenizer_) {
        std::vector<Split> split_results = pre_tokenizer_->pre_tokenize(current_text);
        splits.reserve(split_results.size());
        for (auto& split : split_results) {
            splits.push_back(std::move(split.text));
        }
    } else {
        // No pre-tokenizer: treat entire text as one split
        splits.push_back(current_text);
    }

    // Step 3: Core tokenizer on each split
    std::vector<uint32_t> tokens;
    if (current_text.empty()) {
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

    std::vector<uint32_t> tokens = core_encode(text);

    // Step 4: Post-processor. An HF post_processor template (pinned
    // v0.22.2: applied iff add_special_tokens, which the engine always
    // uses) owns special-token insertion and replaces the legacy BOS/EOS
    // append; the top-level bos/eos fields are null in such files anyway.
    if (!pp_single_.empty()) {
        return apply_pp_template(pp_single_, tokens, {});
    }
    // Step 4 (legacy): BOS always when id > 0; EOS only when
    // "add_eos" was set
    return apply_post_processor(tokens, bos_token_id_,
                                add_eos_ ? eos_token_id_ : 0);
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

    // Reverse pre-tokenizer: add spaces between word splits (simplified)
    // A full implementation would track split boundaries
    // For now, we just return the decoded text

    return result;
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
