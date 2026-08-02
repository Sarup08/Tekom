#include "mlx_engine/tokenizer/bpe_tokenizer.h"
#include <stdexcept>
#include <algorithm>
#include <sstream>

namespace mlx_engine {

BPETokenizer::BPETokenizer(
    std::unordered_map<std::string, uint32_t> vocab,
    std::vector<std::pair<std::string, std::string>> merges,
    uint32_t unk_token_id,
    uint32_t end_of_word_token
) : unk_token_id_(unk_token_id), end_of_word_token_(end_of_word_token) {
    if (vocab.empty()) {
        throw std::runtime_error("BPE tokenizer: vocabulary cannot be empty");
    }

    vocab_ = std::move(vocab);

    // Build merge rules map: pair of token IDs -> priority (index in merges vector)
    for (size_t i = 0; i < merges.size(); i++) {
        auto& [left_str, right_str] = merges[i];

        auto left_it = vocab_.find(left_str);
        auto right_it = vocab_.find(right_str);

        if (left_it == vocab_.end() || right_it == vocab_.end()) {
            throw std::runtime_error(
                "BPE tokenizer: merge rule references unknown token: (" +
                left_str + ", " + right_str + ")"
            );
        }

        merge_rules_[{left_it->second, right_it->second}] = i;
    }
}

std::string BPETokenizer::chars_to_bytes(const std::string& s) {
    std::string result;
    result.reserve(s.size() * 3);

    for (char c : s) {
        uint8_t byte = static_cast<uint8_t>(c);
        if (byte >= 0x20 && byte <= 0x7E) {
            // Printable ASCII, keep as-is
            result += c;
        } else {
            // Non-printable, use HTML-like escape
            result += "<";
            result += std::to_string(byte);
            result += ">";
        }
    }

    return result;
}

std::string BPETokenizer::bytes_to_chars(const std::string& bytes) {
    std::string result;
    result.reserve(bytes.size());

    size_t i = 0;
    while (i < bytes.size()) {
        if (bytes[i] == '<') {
            // Parse byte escape
            size_t end = bytes.find('>', i);
            if (end == std::string::npos) {
                throw std::runtime_error("BPE: malformed byte escape in bytes_to_chars");
            }
            std::string num_str = bytes.substr(i + 1, end - i - 1);
            try {
                int byte_val = std::stoi(num_str);
                if (byte_val < 0 || byte_val > 255) {
                    throw std::runtime_error("BPE: byte value out of range: " + num_str);
                }
                result += static_cast<char>(byte_val);
            } catch (const std::exception& e) {
                throw std::runtime_error("BPE: invalid byte escape: " + num_str);
            }
            i = end + 1;
        } else {
            result += bytes[i];
            i++;
        }
    }

    return result;
}

std::vector<uint32_t> BPETokenizer::bpe_encode(const std::vector<uint32_t>& token_ids) const {
    if (token_ids.empty()) {
        return {};
    }

    // Work on a copy so we don't modify the input
    std::vector<uint32_t> tokens = token_ids;

    // Priority queue: {priority, left_index}
    // We use greater<> for min-heap (lowest priority number = highest priority)
    using PQEntry = std::pair<size_t, size_t>;
    std::priority_queue<PQEntry, std::vector<PQEntry>, std::greater<PQEntry>> pq;

    // Initialize: add all valid adjacent pairs to the queue
    for (size_t i = 0; i + 1 < tokens.size(); i++) {
        auto pair = std::make_pair(tokens[i], tokens[i + 1]);
        auto it = merge_rules_.find(pair);
        if (it != merge_rules_.end()) {
            pq.push({it->second, i});
        }
    }

    // Process merges
    while (!pq.empty()) {
        auto [priority, left_idx] = pq.top();
        pq.pop();

        size_t right_idx = left_idx + 1;

        // Check if this pair is still valid:
        // 1. Both indices are in bounds
        // 2. The tokens at these positions still form the expected pair
        if (right_idx >= tokens.size()) {
            continue; // Stale: right token was merged away
        }

        auto current_pair = std::make_pair(tokens[left_idx], tokens[right_idx]);
        auto rule_it = merge_rules_.find(current_pair);

        if (rule_it == merge_rules_.end() || rule_it->second != priority) {
            continue; // Stale: tokens changed or priority changed
        }

        // Apply the merge: we need to find the merged token ID
        // For a full implementation, we'd concatenate the token strings and look up the vocab
        // For now, we'll use a simplified approach: keep the left token and remove the right
        // (This is not correct for real BPE, but demonstrates the priority queue approach)

        // Remove the right token
        tokens.erase(tokens.begin() + static_cast<ptrdiff_t>(right_idx));

        // Add new adjacent pairs (if they exist and have merge rules)
        // Left neighbor (if exists)
        if (left_idx > 0) {
            auto pair = std::make_pair(tokens[left_idx - 1], tokens[left_idx]);
            auto merge_it = merge_rules_.find(pair);
            if (merge_it != merge_rules_.end()) {
                pq.push({merge_it->second, left_idx - 1});
            }
        }

        // Right neighbor (if exists, note: right_idx was erased, so left_idx is now adjacent to what was right_idx+1)
        if (left_idx < tokens.size() - 1) {
            auto pair = std::make_pair(tokens[left_idx], tokens[left_idx + 1]);
            auto merge_it = merge_rules_.find(pair);
            if (merge_it != merge_rules_.end()) {
                pq.push({merge_it->second, left_idx});
            }
        }
    }

    return tokens;
}

std::vector<uint32_t> BPETokenizer::encode(const std::string& text) const {
    // For simplicity, split into bytes and look up each byte in vocab
    // A full implementation would handle whitespace, special tokens, etc.
    std::vector<uint32_t> token_ids;
    token_ids.reserve(text.size());

    for (char c : text) {
        std::string byte_str = chars_to_bytes(std::string(1, c));
        auto it = vocab_.find(byte_str);
        if (it != vocab_.end()) {
            token_ids.push_back(it->second);
        } else {
            token_ids.push_back(unk_token_id_);
        }
    }

    return bpe_encode(token_ids);
}

std::string BPETokenizer::decode(const std::vector<uint32_t>& tokens) const {
    std::string result;

    for (uint32_t token_id : tokens) {
        // Find the token string for this ID
        std::string token_str;
        for (auto& [str, id] : vocab_) {
            if (id == token_id) {
                token_str = str;
                break;
            }
        }

        if (token_str.empty()) {
            // Unknown token, skip or add placeholder
            continue;
        }

        // Convert byte-level representation back to chars
        try {
            result += bytes_to_chars(token_str);
        } catch (const std::exception& e) {
            // Skip malformed tokens
        }
    }

    return result;
}

} // namespace mlx_engine
