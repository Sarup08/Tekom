#pragma once
#include "tekom/tokenizer/added_token_scan.h"
#include "tekom/tokenizer/tokenizer_base.h"
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace tekom {

/**
 * @brief Options for the HF `type:"Unigram"` (Viterbi) core.
 *
 * Only the HuggingFace parse path constructs this; the legacy flat
 * `type:"unigram"` tekom schema keeps the greedy UnigramTokenizer.
 */
struct UnigramViterbiOptions {
    // HF pre-tokenizer (absent in the file -> whole text is one piece).
    std::function<std::vector<std::string>(const std::string&)> pre_tokenizer;
    // `model.byte_fallback` (default false): an OOV string (only fused-UNK
    // results can miss the vocab) decodes to per-byte <0xXX> ids when every
    // byte has one, else a single unk id.
    bool byte_fallback = false;
    // `added_tokens` (all of them, special or not — pinned 0.22.2
    // semantics): encode scans for these before the pre-tokenizer; the
    // special flag drives decode's skip_special_tokens.
    std::vector<AddedTokenSpec> added_tokens;
    // The file's "decoder" (0.22.2 decode): no decoder -> token strings
    // joined with a single space; Metaspace -> every replacement char in a
    // token string becomes ' ', except the occurrences of the first
    // decoded token, which drop when the prepend scheme is not "never".
    bool decode_join_space = true;
    std::string metaspace_replacement;  // empty = no metaspace decoder
    bool metaspace_keep_first = false;  // prepend_scheme == "never"
};

/**
 * @brief Unigram tokenizer — Viterbi best path (HuggingFace `type:"Unigram"`).
 *
 * Pinned to the tokenizers 0.22.x pipeline:
 *  - added-token scan first (leftmost-longest over `added_tokens`,
 *    boundary flags applied; gaps go on to the pre-tokenizer).
 *  - Viterbi best path over ONE pre-tokenized piece
 *    (`Unigram::encode_optimized`, deterministic alpha=0): DP over UTF-8
 *    byte positions; candidates are vocab tokens matching a prefix, in
 *    increasing length (a trie walk over the input — a plain
 *    prefix-extension + map lookup is an exact equivalent); a node is
 *    updated only on a STRICTLY better path score.
 *  - No vocab token covering exactly the next character -> one UNK edge of
 *    that character's length, scored `min_score - 10` (K_UNK_PENALTY);
 *    missing `unk_id` here is an encode-time error (MissingUnkId).
 *  - Backtrack from the end; consecutive UNK nodes fuse into one
 *    concatenated string (fuse_unk, always on).
 *  - The result strings are then mapped to ids: vocab hit -> its id; miss
 *    (only fused-UNK strings) -> per-byte <0xXX> ids when byte_fallback
 *    covers every byte, else one unk id (error if there is no unk_id).
 *
 * Load-time validation mirrors the reference `Unigram::from()`:
 * empty vocab with an unk_id, unk_id out of range, and duplicate token
 * strings all throw.
 */
class UnigramViterbiTokenizer : public ITokenizer {
public:
    UnigramViterbiTokenizer(std::vector<std::pair<std::string, double>> vocab,
                            std::optional<uint32_t> unk_id,
                            UnigramViterbiOptions options = {});

    std::vector<uint32_t> encode(const std::string& text) const override;
    std::string decode(const std::vector<uint32_t>& tokens) const override;
    std::string decode(const std::vector<uint32_t>& tokens,
                       bool skip_special_tokens) const override;
    std::string type() const override { return "unigram_viterbi"; }
    size_t vocab_size() const override { return tokens_.size(); }

private:
    // One Viterbi pass over a single pre-tokenized piece.
    std::vector<std::string> viterbi(const std::string& text) const;
    // Pre-tokenize + Viterbi + id mapping for one scan gap.
    std::vector<uint32_t> encode_piece(const std::string& text) const;

    std::vector<std::string> tokens_;    // id -> string (added overrides)
    std::vector<double> scores_;         // id -> score (model vocab only)
    std::unordered_map<std::string, uint32_t> token_to_id_;  // model vocab only
    std::unordered_set<uint32_t> special_ids_;
    std::optional<uint32_t> unk_id_;
    bool byte_fallback_;
    double min_score_;
    size_t max_token_bytes_;
    std::function<std::vector<std::string>(const std::string&)> pre_tokenizer_;
    bool decode_join_space_;
    std::string metaspace_replacement_;
    bool metaspace_keep_first_;
    std::vector<AddedTokenSpec> added_specs_;
    std::vector<AddedTokenTrieNode> added_trie_;
};

}  // namespace tekom
