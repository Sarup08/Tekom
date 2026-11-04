#include "tekom/tokenizer/wordpiece_tokenizer.h"
#include "tekom/tokenizer/unicode_classes.h"
#include "tekom/tokenizer/utf8.h"
#include <stdexcept>
#include <sstream>
#include <algorithm>

namespace tekom {

namespace {

// llama.cpp is_chinese_char (llm_tokenizer_wpm): CJK code points become
// single-char words.
bool wpm_is_chinese_char(uint32_t cpt) {
    return (cpt >= 0x04E00 && cpt <= 0x09FFF) ||
           (cpt >= 0x03400 && cpt <= 0x04DBF) ||
           (cpt >= 0x20000 && cpt <= 0x2A6DF) ||
           (cpt >= 0x2A700 && cpt <= 0x2B73F) ||
           (cpt >= 0x2B740 && cpt <= 0x2B81F) ||
           (cpt >= 0x2B920 && cpt <= 0x2CEAF) ||
           (cpt >= 0x0F900 && cpt <= 0x0FAFF) ||
           (cpt >= 0x2F800 && cpt <= 0x2FA1F);
}

}  // namespace

WordPieceTokenizer::WordPieceTokenizer(
    std::unordered_map<std::string, uint32_t> vocab,
    uint32_t unk_token_id,
    std::string continuation_marker,
    size_t max_chars_per_word,
    std::string word_start_marker,
    bool drop_word_on_oov,
    bool gguf_wpm,
    PreTokenize pre_tokenize
) : unk_token_id_(unk_token_id),
    continuation_marker_(std::move(continuation_marker)),
    max_chars_per_word_(max_chars_per_word),
    word_start_marker_(std::move(word_start_marker)),
    drop_word_on_oov_(drop_word_on_oov),
    gguf_wpm_(gguf_wpm),
    pre_tokenize_(std::move(pre_tokenize)) {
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

    if (gguf_wpm_) {
        // llama.cpp WPM: greedy longest match over the raw substrings of
        // "word_start_marker + word". Markers are baked into the stored
        // token text (continuation tokens may be bare), so no marker is
        // synthesized here. An unmatched fragment discards the whole word
        // (the caller emits a single unk).
        const std::string word1 = word_start_marker_ + word;
        const size_t n = word1.size();
        for (size_t i = 0; i < n;) {
            size_t matched = 0;
            const size_t max_len =
                std::min(max_chars_per_word_, n - i);
            for (size_t len = max_len; len > 0; --len) {
                auto it = vocab_.find(word1.substr(i, len));
                if (it != vocab_.end()) {
                    tokens.push_back(it->second);
                    matched = len;
                    break;
                }
            }
            if (matched == 0) {
                tokens.clear();
                return tokens;
            }
            i += matched;
        }
        return tokens;
    }

    if (drop_word_on_oov_) {
        // tokenizers 0.22.2 WordPiece::tokenize: the WHOLE word is one unk
        // if it exceeds max_input_chars_per_word code points or any fragment
        // is OOV (there is no per-char/fused UNK in this mode). Candidates
        // are the full remainder of the word shrunk by one code point at a
        // time (char-exact, not byte-capped). Returns empty; encode() turns
        // that into the single unk.
        std::vector<size_t> starts;
        starts.reserve(32);
        starts.push_back(0);
        for (size_t i = 0; i < word.size();) {
            size_t n = i;
            bool v = true;
            utf8_decode(word, n, v);
            // Invalid byte: utf8_decode returns 0 and may not advance pos
            // (truncated / bad continuation), so force at least a one-byte
            // step — without it this loop spins forever on e.g. "a\xC3".
            // The byte counts as a one-unit candidate (not in the vocab).
            if (n == i) n = i + 1;
            starts.push_back(n);
            i = n;
        }
        if (starts.size() - 1 > max_chars_per_word_) {
            return tokens;
        }
        size_t pos = 0;  // index into starts
        bool first = true;
        while (pos < starts.size() - 1) {
            bool found = false;
            for (size_t end = starts.size() - 1; end > pos; --end) {
                const std::string candidate =
                    word.substr(starts[pos], starts[end] - starts[pos]);
                const std::string to_lookup =
                    first ? candidate : continuation_marker_ + candidate;
                auto it = vocab_.find(to_lookup);
                if (it != vocab_.end()) {
                    tokens.push_back(it->second);
                    pos = end;
                    first = false;
                    found = true;
                    break;
                }
            }
            if (!found) {
                tokens.clear();
                return tokens;
            }
        }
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

            // For the first subword, prepend the word-start marker (GGUF
            // bert phantom space "▁"); with an empty marker it is matched
            // as-is (HF style). Subsequent subwords take the continuation
            // marker.
            std::string to_lookup = first ? word_start_marker_ + candidate
                                          : continuation_marker_ + candidate;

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
            if (drop_word_on_oov_) {
                // GGUF bert WPM: an unmatched fragment discards the whole
                // word; encode() yields a single unk for it.
                tokens.clear();
                return tokens;
            }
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

    // Split text into words: a pluggable HF pre-tokenizer when set
    // (BertPreTokenizer etc.); else llama.cpp WPM word splitting for
    // GGUF-embedded vocabularies; else plain whitespace.
    std::vector<std::string> words;
    if (pre_tokenize_) {
        words = pre_tokenize_(text);
    } else if (gguf_wpm_) {
        words = preprocess_words(text);
    } else {
        std::istringstream iss(text);
        std::string w;
        while (iss >> w) words.push_back(std::move(w));
    }

    for (const std::string& word : words) {
        if (word.empty()) continue;  // pre-tokenizers may emit empty pieces
        // Split the word into subwords
        auto word_tokens = split_word(word);

        if (drop_word_on_oov_ && word_tokens.empty()) {
            // GGUF bert WPM: a word with no valid tokenization is a single
            // unk (the loop above discarded its partial tokens).
            word_tokens.push_back(unk_token_id_);
        }

        // Add the subword tokens
        tokens.insert(tokens.end(), word_tokens.begin(), word_tokens.end());
    }

    return tokens;
}

std::vector<std::string> WordPieceTokenizer::preprocess_words(
    const std::string& text) const {
    // Mirrors llm_tokenizer_wpm::preprocess (llama.cpp): whitespace ends a
    // word; punctuation, ASCII symbols and CJK become single-char words;
    // NUL / U+FFFD / control code points are dropped. Lowercasing is done
    // upstream by the normalizer.
    std::vector<std::string> words(1, "");
    size_t i = 0;
    while (i < text.size()) {
        size_t j = i;
        const uint32_t cpt = unicode::utf8_next(text, j);
        const std::string s = text.substr(i, j - i);
        i = j;

        if (unicode::is_space(cpt)) {
            if (!words.back().empty()) words.emplace_back();
            continue;
        }
        if (cpt == 0 || cpt == 0xFFFD || (cpt < 0x20 && !unicode::is_space(cpt)) ||
            cpt == 0x7F || (cpt >= 0x80 && cpt <= 0x9F)) {
            continue;
        }
        if (unicode::is_punct(cpt) || (cpt < 0x7F && unicode::is_symbol(cpt)) ||
            wpm_is_chinese_char(cpt)) {
            if (!words.back().empty()) words.emplace_back();
            words.back() = s;       // single char word
            words.emplace_back();   // start a new word
        } else {
            words.back() += s;
        }
    }
    if (words.back().empty()) {
        words.pop_back();
    }
    return words;
}

std::string WordPieceTokenizer::decode(const std::vector<uint32_t>& tokens) const {
    std::string result;

    if (gguf_wpm_) {
        // llama.cpp WPM detokenize: normal tokens unescape the word-start
        // marker to a real space (the leading one is stripped); the unk
        // token and bare continuation tokens pass through verbatim.
        for (uint32_t id : tokens) {
            auto it = reverse_vocab_.find(id);
            if (it == reverse_vocab_.end()) {
                continue;
            }
            const std::string& token_str = it->second;
            if (id == unk_token_id_) {
                result += token_str;
                continue;
            }
            if (!word_start_marker_.empty() &&
                token_str.size() >= word_start_marker_.size() &&
                token_str.compare(0, word_start_marker_.size(),
                                  word_start_marker_) == 0) {
                if (!result.empty()) {
                    result += ' ';
                }
                result += token_str.substr(word_start_marker_.size());
                continue;
            }
            result += token_str;
        }
        return result;
    }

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
            continue;
        }

        // Word-start marker (GGUF bert phantom space): a space boundary in
        // the decoded text, stripped like a continuation marker.
        if (!word_start_marker_.empty() &&
            token_str.size() >= word_start_marker_.size() &&
            token_str.substr(0, word_start_marker_.size()) == word_start_marker_) {
            if (!result.empty() && result.back() != ' ') {
                result += ' ';
            }
            result += token_str.substr(word_start_marker_.size());
            continue;
        }

        // Check if the previous token was also a continuation
        if (!result.empty() && result.back() != ' ') {
            // Add space before this subword (it's the start of a new word)
            result += ' ';
        }
        result += token_str;
    }

    return result;
}

} // namespace tekom
