#include "mlx_engine/tokenizer/unigram_tokenizer.h"
#include "mlx_engine/tokenizer/utf8.h"
#include <stdexcept>
#include <algorithm>

namespace mlx_engine {

UnigramTokenizer::UnigramTokenizer(std::vector<SentencePiece> pieces, uint32_t unk_token_id)
    : unk_token_id_(unk_token_id) {
    if (pieces.empty()) {
        throw std::runtime_error("UnigramTokenizer: pieces vector cannot be empty");
    }

    pieces_ = std::move(pieces);

    // Build vocab lookup and check for duplicate IDs
    std::unordered_map<uint32_t, bool> id_seen;
    id_seen.reserve(pieces_.size());

    for (auto& piece : pieces_) {
        if (piece.text.empty()) {
            throw std::runtime_error("UnigramTokenizer: empty token string in pieces");
        }

        auto [it, inserted] = vocab_.insert({piece.text, piece.id});
        if (!inserted) {
            throw std::runtime_error(
                "UnigramTokenizer: duplicate token string in pieces: '" + piece.text + "'"
            );
        }

        if (id_seen.count(piece.id)) {
            throw std::runtime_error(
                "UnigramTokenizer: duplicate token ID: " + std::to_string(piece.id)
            );
        }
        id_seen[piece.id] = true;
    }

    // Build reverse vocabulary for decode
    reverse_vocab_.reserve(vocab_.size());
    for (auto& [str, id] : vocab_) {
        reverse_vocab_[id] = str;
    }
}

std::vector<uint32_t> UnigramTokenizer::encode(const std::string& text) const {
    std::vector<uint32_t> tokens;
    tokens.reserve(text.size() / 2); // Heuristic reservation

    size_t pos = 0; // Byte position in the input string

    while (pos < text.size()) {
        // Try to find the longest matching prefix starting at pos
        // Build candidate prefixes character by character using utf8_decode
        std::string candidate;
        candidate.reserve(32);

        size_t scan_pos = pos;
        uint32_t last_match_id = unk_token_id_;
        size_t last_match_pos = pos;
        bool found_any_match = false;

        while (scan_pos < text.size()) {
            bool valid = true;
            uint32_t cp = utf8_decode(text, scan_pos, valid);

            if (!valid) {
                // Invalid UTF-8 sequence at this position
                break;
            }

            // Add this character to the candidate
            std::string char_str = utf8_encode(cp);
            candidate += char_str;

            // Check if this candidate exists in the vocabulary
            auto it = vocab_.find(candidate);
            if (it != vocab_.end()) {
                // Found a match - remember it as the longest so far
                last_match_id = it->second;
                last_match_pos = scan_pos;
                found_any_match = true;
            }
        }

        if (found_any_match) {
            // Emit the longest match
            tokens.push_back(last_match_id);
            pos = last_match_pos; // Advance to after this match
        } else {
            // No match found - emit unknown token and advance by one character
            tokens.push_back(unk_token_id_);

            // Advance pos by exactly one character using utf8_decode
            size_t pos_before = pos;
            bool valid = true;
            utf8_decode(text, pos, valid);

            // If the character was invalid and pos didn't advance,
            // advance by one byte to avoid infinite loop
            if (pos == pos_before) {
                pos++;
            }
        }
    }

    return tokens;
}

std::string UnigramTokenizer::decode(const std::vector<uint32_t>& tokens) const {
    std::string result;
    result.reserve(tokens.size() * 4); // Heuristic reservation

    for (uint32_t token_id : tokens) {
        auto it = reverse_vocab_.find(token_id);
        if (it != reverse_vocab_.end()) {
            result += it->second;
        }
        // If token_id not found in reverse_vocab_, skip it (shouldn't happen with valid input)
    }

    return result;
}

} // namespace mlx_engine
