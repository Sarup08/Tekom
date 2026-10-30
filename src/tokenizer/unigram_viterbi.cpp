#include "tekom/tokenizer/unigram_viterbi.h"
#include "tekom/tokenizer/unicode_classes.h"
#include <cctype>
#include <cmath>
#include <stdexcept>

namespace tekom {

namespace {
// <0xXX> piece spelling: uppercase hex, e.g. <0x48> (pinned 0.22.2
// tokenize: format!("<0x{byte:02X}>")).
std::string byte_piece(unsigned char b) {
    static const char kHex[] = "0123456789ABCDEF";
    return std::string("<0x") + kHex[b >> 4] + kHex[b & 0xF] + ">";
}
}  // namespace

UnigramViterbiTokenizer::UnigramViterbiTokenizer(
    std::vector<std::pair<std::string, double>> vocab,
    std::optional<uint32_t> unk_id, UnigramViterbiOptions options)
    : unk_id_(unk_id),
      byte_fallback_(options.byte_fallback),
      pre_tokenizer_(std::move(options.pre_tokenizer)),
      decode_join_space_(options.decode_join_space),
      metaspace_replacement_(std::move(options.metaspace_replacement)),
      metaspace_keep_first_(options.metaspace_keep_first) {
    // Reference Unigram::from() validation.
    if (unk_id_ && vocab.empty()) {
        throw std::runtime_error("UnigramViterbi: unk_id set but vocabulary is empty");
    }
    if (unk_id_ && *unk_id_ >= vocab.size()) {
        throw std::runtime_error("UnigramViterbi: unk_id not in vocabulary");
    }

    tokens_.resize(vocab.size());
    scores_.resize(vocab.size());
    min_score_ = std::numeric_limits<double>::infinity();
    max_token_bytes_ = 0;
    token_to_id_.reserve(vocab.size());
    for (size_t id = 0; id < vocab.size(); ++id) {
        const std::string& tok = vocab[id].first;
        if (tok.empty()) {
            throw std::runtime_error("UnigramViterbi: empty token string in vocab");
        }
        if (token_to_id_.count(tok)) {
            // BucketVocabStore::build rejects duplicate tokens.
            throw std::runtime_error(
                "UnigramViterbi: duplicate token in vocab: '" + tok + "'");
        }
        token_to_id_.emplace(tok, static_cast<uint32_t>(id));
        tokens_[id] = tok;
        scores_[id] = vocab[id].second;
        if (vocab[id].second < min_score_) min_score_ = vocab[id].second;
        if (tok.size() > max_token_bytes_) max_token_bytes_ = tok.size();
    }

    // added_tokens: scan trie for encode; decode prefers the added
    // content over the model vocab at the same id, and the special flag
    // drives skip_special_tokens.
    added_specs_ = std::move(options.added_tokens);
    if (!added_specs_.empty()) {
        added_trie_ = build_added_token_trie(added_specs_);
    }
    for (const auto& at : added_specs_) {
        if (at.special) special_ids_.insert(at.id);
        if (at.id >= tokens_.size()) tokens_.resize(at.id + 1, "\xef\xbf\xbd");
        if (at.id >= scores_.size()) scores_.resize(at.id + 1, min_score_);
        tokens_[at.id] = at.content;
    }
}

std::vector<std::string> UnigramViterbiTokenizer::viterbi(
    const std::string& s) const {
    const size_t size = s.size();
    if (size == 0) return {};

    // K_UNK_PENALTY = 10.0 (pinned).
    const double unk_score = min_score_ - 10.0;

    struct Node {
        uint32_t id = 0;
        double best = 0.0;
        size_t starts = 0;
        bool has = false;
    };
    std::vector<Node> dp(size + 1);

    for (size_t pos = 0; pos < size;) {
        // mblen = UTF-8 length of the character at pos.
        size_t j = pos;
        unicode::utf8_next(s, j);
        const size_t mblen = j - pos;
        const double base = dp[pos].best;
        bool has_single = false;

        // Vocab candidates: prefixes of s[pos..], increasing length. The
        // reference walks a byte trie over the input; the map extension is
        // an exact equivalent (same candidates, same order). max_token_bytes_
        // bounds the scan the way the trie does.
        std::string cand;  // extended one byte at a time (no re-slicing)
        for (size_t len = 1; len <= max_token_bytes_ && pos + len <= size; ++len) {
            cand.push_back(s[pos + len - 1]);
            const auto it = token_to_id_.find(cand);
            if (it == token_to_id_.end()) continue;
            const uint32_t id = it->second;
            const double candidate = scores_[id] + base;
            Node& nd = dp[pos + len];
            if (!nd.has || candidate > nd.best) {
                nd.best = candidate;
                nd.starts = pos;
                nd.id = id;
                nd.has = true;
            }
            if (!has_single && len == mblen) has_single = true;
        }

        // No vocab token covering exactly the next character: insert the
        // UNK edge (pinned: the MissingUnkId error fires only when the edge
        // is actually inserted — a strictly better path already landing on
        // the same node suppresses it, matching the reference).
        if (!has_single) {
            Node& nd = dp[pos + mblen];
            const double candidate = unk_score + base;
            if (!nd.has || candidate > nd.best) {
                if (!unk_id_) {
                    throw std::runtime_error(
                        "UnigramViterbi: no unk_id for OOV character");
                }
                nd.best = candidate;
                nd.starts = pos;
                nd.id = *unk_id_;
                nd.has = true;
            }
        }
        pos += mblen;
    }

    // Backtrack; fuse consecutive UNK nodes into one concatenated string
    // (fuse_unk is always on in the reference).
    std::vector<std::string> results;
    std::vector<std::string> unk_run;  // collected backwards
    auto flush_unk = [&]() {
        if (unk_run.empty()) return;
        std::string fused;
        for (auto it = unk_run.rbegin(); it != unk_run.rend(); ++it) fused += *it;
        results.push_back(std::move(fused));
        unk_run.clear();
    };
    size_t end = size;
    while (end > 0) {
        const Node& nd = dp[end];
        const size_t st = nd.starts;
        if (unk_id_ && nd.id == *unk_id_) {
            unk_run.push_back(s.substr(st, end - st));
        } else {
            flush_unk();
            results.push_back(s.substr(st, end - st));
        }
        end = st;
    }
    flush_unk();
    std::reverse(results.begin(), results.end());
    return results;
}

std::vector<uint32_t> UnigramViterbiTokenizer::encode(const std::string& text) const {
    std::vector<uint32_t> ids;
    if (!added_specs_.empty()) {
        // Pinned 0.22.2: the pipeline extracts added tokens from the
        // (normalized) text before the pre-tokenizer; gaps go to the
        // piece encoder.
        added_token_scan(text, added_specs_, added_trie_,
                         [this](const std::string& gap) {
                             return encode_piece(gap);
                         },
                         ids);
    } else {
        ids = encode_piece(text);
    }
    return ids;
}

std::vector<uint32_t> UnigramViterbiTokenizer::encode_piece(
    const std::string& text) const {
    // HF pipeline: the pre-tokenizer splits, the model encodes each split.
    std::vector<std::string> splits;
    if (pre_tokenizer_) {
        splits = pre_tokenizer_(text);
    } else {
        splits.push_back(text);
    }
    std::vector<uint32_t> ids;
    for (const auto& piece : splits) {
        if (piece.empty()) continue;
        for (const auto& tok : viterbi(piece)) {
            // id mapping (pinned 0.22.2 tokenize): vocab hit -> its id;
            // miss (only fused-UNK strings) -> byte_fallback <0xXX> ids when
            // every byte maps, else one unk id.
            const auto it = token_to_id_.find(tok);
            if (it != token_to_id_.end()) {
                ids.push_back(it->second);
                continue;
            }
            if (byte_fallback_) {
                bool all = true;
                std::vector<uint32_t> byte_ids;
                byte_ids.reserve(tok.size());
                for (const char ch : tok) {
                    const unsigned char b = static_cast<unsigned char>(ch);
                    const auto bi = token_to_id_.find(byte_piece(b));
                    if (bi == token_to_id_.end()) {
                        all = false;
                        break;
                    }
                    byte_ids.push_back(bi->second);
                }
                if (all) {
                    ids.insert(ids.end(), byte_ids.begin(), byte_ids.end());
                    continue;
                }
            }
            if (!unk_id_) {
                throw std::runtime_error(
                    "UnigramViterbi: no unk_id for OOV string (byte_fallback "
                    "incomplete or off)");
            }
            ids.push_back(*unk_id_);
        }
    }
    return ids;
}

std::string UnigramViterbiTokenizer::decode(const std::vector<uint32_t>& tokens) const {
    return decode(tokens, false);
}

std::string UnigramViterbiTokenizer::decode(const std::vector<uint32_t>& tokens,
                                            bool skip_special_tokens) const {
    // Pinned 0.22.2 decode_tokens: out-of-range ids drop silently; special
    // ids drop when requested; then the decoder chain (or join " " when the
    // file has no decoder).
    std::vector<std::string> strs;
    strs.reserve(tokens.size());
    for (uint32_t id : tokens) {
        if (id >= tokens_.size()) continue;
        if (skip_special_tokens && special_ids_.count(id)) continue;
        strs.push_back(tokens_[id]);
    }
    if (decode_join_space_ || metaspace_replacement_.empty()) {
        std::string out;
        for (size_t i = 0; i < strs.size(); ++i) {
            if (i) out += ' ';
            out += strs[i];
        }
        return out;
    }
    // Metaspace decode_chain: every replacement char in a token string
    // becomes ' '; in the FIRST decoded token they are dropped instead when
    // the prepend scheme is not "never" (pinned 0.22.1 metaspace.rs — the
    // drop applies to all occurrences of that token, not just the leading
    // one).
    const std::string& rep = metaspace_replacement_;
    std::string out;
    for (size_t i = 0; i < strs.size(); ++i) {
        const std::string& tok = strs[i];
        const bool drop = (i == 0) && !metaspace_keep_first_;
        size_t k = 0;
        while (k < tok.size()) {
            const size_t next = tok.find(rep, k);
            if (next == std::string::npos) {
                out.append(tok, k, tok.size() - k);
                break;
            }
            out.append(tok, k, next - k);
            if (!drop) out += ' ';
            k = next + rep.size();
        }
    }
    return out;
}

}  // namespace tekom
