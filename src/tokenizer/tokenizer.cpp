#include "tekom/tokenizer/tokenizer.h"
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace tekom {

std::unique_ptr<Tokenizer> Tokenizer::from_file(const std::string& filepath) {
    std::ifstream file(filepath);
    if (!file.is_open()) {
        throw std::runtime_error("Tokenizer: cannot open file: " + filepath);
    }

    std::stringstream buffer;
    buffer << file.rdbuf();
    std::string json_str = buffer.str();

    return from_json(json_str);
}

std::unique_ptr<Tokenizer> Tokenizer::from_json(const std::string& json_str) {
    JsonValue json = JsonParser::parse(json_str);
    return parse_from_json(json);
}

std::unique_ptr<Tokenizer> Tokenizer::parse_from_json(const JsonValue& json) {
    if (!json.is_object()) {
        throw std::runtime_error("Tokenizer: JSON root must be an object");
    }

    auto tokenizer = std::make_unique<Tokenizer>();

    // Extract type field
    std::string type_str = json["type"].as_string();
    if (type_str.empty()) {
        throw std::runtime_error("Tokenizer: missing 'type' field in JSON");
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
        // The wrapper is the single BOS owner when it knows a bos_token_id
        // (apply_post_processor prepends it); the core only takes over
        // when the wrapper has no id to prepend, so encode never emits
        // a double BOS.
        bool add_bos = json["add_bos"].as_bool(false);
        tokenizer->tokenizer_ = std::make_unique<BPETokenizer>(
            std::move(vocab), std::move(merges), unk_token_id, 0,
            add_bos && bos_token_id == 0, bos_token_id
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

std::vector<uint32_t> Tokenizer::encode(const std::string& text) const {
    if (!tokenizer_) {
        throw std::runtime_error("Tokenizer: core tokenizer not initialized");
    }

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

    // Step 4: Post-processor (BOS always when id > 0; EOS only when
    // "add_eos" was set)
    return apply_post_processor(tokens, bos_token_id_,
                                add_eos_ ? eos_token_id_ : 0);
}

std::string Tokenizer::decode(const std::vector<uint32_t>& tokens) const {
    if (!tokenizer_) {
        throw std::runtime_error("Tokenizer: core tokenizer not initialized");
    }

    // Reverse post-processor: remove BOS/EOS
    std::vector<uint32_t> decoded_tokens = tokens;
    if (bos_token_id_ > 0 && !decoded_tokens.empty() && decoded_tokens[0] == bos_token_id_) {
        decoded_tokens.erase(decoded_tokens.begin());
    }
    // Only strip a trailing EOS if encode() would have appended one; a
    // caller-supplied sequence that legitimately ends in EOS must survive.
    if (add_eos_ && eos_token_id_ > 0 && !decoded_tokens.empty() &&
        decoded_tokens.back() == eos_token_id_) {
        decoded_tokens.pop_back();
    }

    // Core decoder
    std::string result = tokenizer_->decode(decoded_tokens);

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
