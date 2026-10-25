#include "tekom/tokenizer/wordpiece_tokenizer.h"
#include <stdexcept>
#include <sstream>
#include <algorithm>

namespace tekom {

WordPieceTokenizer::WordPieceTokenizer(
    std::unordered_map<std::string, uint32_t> vocab,
    uint32_t unk_token_id,
    std::string continuation_marker,
    size_t max_chars_per_word
) : unk_token_id_(unk_token_id),
    continuation_marker_(std::move(continuation_marker)),
    max_chars_per_word_(max_chars_per_word) {
    if (vocab.empty()) {
        throw std::runtime_error("WordPiece tokenizer: vocabulary cannot be empty");
    }
    vocab_ = std::move(vocab);

    // Build reverse vocabulary for fast lookup during decode
    reverse_vocab_.reserve(vocab_.size());
    for (auto& [str, id] : vocab_) {
        reverse_vocab_[id] = str;
    }
}

std::vector<uint32_t> WordPieceTokenizer::split_word(const std::string& word) const {
    std::vector<uint32_t> tokens;

    if (word.empty()) {
        return tokens;
    }

    // Try to match the longest possible prefix
    size_t pos = 0;
    bool first = true;

    while (pos < word.size()) {
        // Determine the maximum length to try
        size_t max_len = std::min(max_chars_per_word_, word.size() - pos);

        // Try from longest to shortest
        bool found = false;
        for (size_t len = max_len; len > 0; len--) {
            std::string candidate = word.substr(pos, len);

            // For the first subword, try as-is
            // For subsequent subwords, prepend the continuation marker
            std::string to_lookup = first ? candidate : continuation_marker_ + candidate;

            auto it = vocab_.find(to_lookup);
            if (it != vocab_.end()) {
                tokens.push_back(it->second);
                pos += len;
                first = false;
                found = true;
                break;
            }
        }

        if (!found) {
            // No match found, use unknown token. Advance by one UTF-8 code
            // point, not one byte: a byte advance would split a multi-byte
            // sequence and emit UNK for each fragment byte. Test longest
            // lead-byte class first (0xF0 also matches the 0xC0 mask).
            const unsigned char c = static_cast<unsigned char>(word[pos]);
            pos += (c & 0xF0) == 0xF0 ? 4
                 : (c & 0xE0) == 0xE0 ? 3
                 : (c & 0xC0) == 0xC0 ? 2
                 : 1;
            tokens.push_back(unk_token_id_);
        }
    }

    return tokens;
}

std::vector<uint32_t> WordPieceTokenizer::encode(const std::string& text) const {
    std::vector<uint32_t> tokens;

    // Split text on whitespace
    std::istringstream iss(text);
    std::string word;

    while (iss >> word) {
        // Split the word into subwords
        auto word_tokens = split_word(word);

        // Add the subword tokens
        tokens.insert(tokens.end(), word_tokens.begin(), word_tokens.end());
    }

    return tokens;
}

std::string WordPieceTokenizer::decode(const std::vector<uint32_t>& tokens) const {
    std::string result;

    for (size_t i = 0; i < tokens.size(); i++) {
        // Find the token string for this ID using reverse vocabulary
        auto it = reverse_vocab_.find(tokens[i]);
        std::string token_str = (it != reverse_vocab_.end()) ? it->second : "";

        if (token_str.empty()) {
            // Unknown token, skip
            continue;
        }

        // Check if this is a continuation subword (starts with continuation marker)
        if (token_str.size() >= continuation_marker_.size() &&
            token_str.substr(0, continuation_marker_.size()) == continuation_marker_) {
            // Append without space
            result += token_str.substr(continuation_marker_.size());
        } else {
            // Check if the previous token was also a continuation
            if (!result.empty() && result.back() != ' ') {
                // Add space before this subword (it's the start of a new word)
                result += ' ';
            }
            result += token_str;
        }
    }

    return result;
}

} // namespace tekom
