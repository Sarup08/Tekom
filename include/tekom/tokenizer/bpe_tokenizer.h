#pragma once
#include "tekom/tokenizer/added_token_scan.h"
#include "tekom/tokenizer/tokenizer_base.h"
#include <unordered_map>
#include <unordered_set>
#include <map>
#include <vector>
#include <string>
#include <functional>
#include <optional>
#include <cstdint>
#include <memory>
#include <array>

namespace tekom {

/**
 * @brief Optional behaviors for BPETokenizer (HF `tokenizer.json` support).
 *
 * All fields default to the legacy "llama-bpe" behavior, so existing
 * construction is unchanged.
 */
struct BPEOptions {
    /// Text -> pieces. Null = built-in LLAMA3 pretokenizer (legacy path).
    /// Built from the HF `pre_tokenizer` (Sequence of Split + ByteLevel).
    std::function<std::vector<std::string>(const std::string&)> pre_tokenizer;
    /// true = legacy fast path: skip the merge loop when the whole
    /// byte-encoded piece is a single vocab entry. HF BPE sets this from
    /// `model.ignore_merges` (false for the Qwen/Cyber fixtures, i.e. always
    /// run the merge loop — pinned tokenizers v0.22.2 semantics).
    bool ignore_merges = true;
    /// HF JSON path (as opposed to the legacy/embedded construction).
    /// Selects the pinned 0.22.2 `merge_word` resolution for pieces the merge
    /// loop leaves out of the vocab (see append_piece_ids); the legacy path
    /// keeps its one-unk-per-piece behavior.
    bool hf_mode = false;
    /// HF `model.byte_fallback` (default false): an out-of-vocab char emits
    /// its UTF-8 bytes as `<0xXX>` token IDs (uppercase hex, all-or-nothing
    /// per char) when every byte has one in the vocab; else falls through to
    /// UNK. Pinned 0.22.2 merge_word (byte chars may be 2 UTF-8 bytes:
    /// U+010A -> `<0xC4><0x8A>`, not `<0x0A>`).
    bool byte_fallback = false;
    /// HF `model.unk_token` resolved to its vocab ID. nullopt = absent:
    /// out-of-vocab chars are silently DROPPED (pinned 0.22.2 merge_word).
    /// When set, overrides the ctor `unk_token_id` (legacy 0 = none).
    std::optional<uint32_t> hf_unk_id;
    /// true = the HF file carries no decoder: 0.22.2's default decode is to
    /// join the token strings with " " (oracle-verified). false (default,
    /// legacy path) = the ByteLevel-decoder byte concatenation.
    bool decode_join_space = false;
    /// GGUF path: explicit BOS ID (tokenizer.ggml.bos_token_id). When set,
    /// encode() prepends this ID directly instead of resolving the "<s>"
    /// vocab string (llama.cpp behavior: the id comes from metadata).
    std::optional<uint32_t> bos_id;
    /// SPM-style raw-UTF-8 mode (gemma4/granite-embed-multi-311m): pieces and
    /// merges run over raw UTF-8 (NO GPT-2 byte encoding), the vocab check is
    /// skipped, and decode emits raw UTF-8 with U+2581 (▁) re-escaped as plain
    /// spaces. The pre-tokenizer is newline-split (`[^\n]+|[\n]+`) and the
    /// normalizer escapes spaces to ▁ upstream (llama.cpp's gemma4 pre-type).
    bool raw_utf8 = false;
    /// One HF added token.
    struct AddedToken {
        std::string content;
        uint32_t id = 0;
        bool special = false;
        // Boundary flags (pinned v0.22.2 added_vocabulary.rs semantics; see
        // encode_added_scan): single_word = match only when both adjacent
        // chars are not unicode \w (else the match is discarded and the
        // scan jumps past it); lstrip = absorb the preceding whitespace
        // run into the token; rstrip = absorb the following one.
        bool single_word = false;
        bool lstrip = false;
        bool rstrip = false;
    };
    /// Added tokens (HF `added_tokens`), any order. When non-empty, encode()
    /// first scans the full text for these with leftmost-longest priority
    /// (all of them, special or not — pinned Python-API semantics) and sends
    /// the unmatched gaps to the pre-tokenizer. Empty = legacy path (no
    /// added-token scan). `special` is only used by decode(skip_special_tokens).
    std::vector<AddedToken> added_tokens;
};

/**
 * @brief Byte-level BPE tokenizer (GPT-2 / LLaMA style).
 *
 * Implements the byte-level BPE algorithm used by GPT-2 and LLaMA-family
 * models (including MiniCPM, served with tokenizer.ggml.pre = "llama-bpe"):
 *
 *  1. Pretokenize the text with the LLAMA3 pretokenizer (the regex
 *     llama.cpp applies for "llama-bpe"), splitting on letters/digits/
 *     punctuation/whitespace with contraction handling.
 *  2. Byte-encode each piece using the canonical GPT-2 byte->unicode
 *     mapping (see chars_to_bytes): every UTF-8 byte becomes one
 *     vocabulary character, so the vocabulary is byte-complete and
 *     unknown text never produces UNK.
 *  3. If the whole byte-encoded piece is a single vocabulary entry, emit
 *     it directly (llama.cpp's ignore_merges fast path). Otherwise run
 *     the BPE merge loop: repeatedly merge the adjacent pair with the
 *     lowest merge rank until no merge rule applies.
 *
 * If `add_bos` is set, encode() prepends the BOS token, mirroring
 * llama.cpp behavior for the llama-bpe pretokenizer.
 *
 * Note: the unicode letter/number/space classification used by the
 * pretokenizer covers the common BMP scripts (Latin, Greek, Cyrillic,
 * CJK, Hangul, kana, Arabic, Hebrew, Devanagari, Thai, ...) plus
 * astral-plane CJK; exotic scripts fall back to the punctuation path,
 * which still round-trips losslessly via the byte table.
 */
class BPETokenizer : public ITokenizer {
public:
    /**
     * @brief Construct a BPE tokenizer from vocabulary and merge rules.
     *
     * @param vocab Map from token string (UTF-8) to token ID
     * @param merges Vector of merge pairs (left, right) in priority order
     *               (index 0 = highest priority)
     * @param unk_token_id ID emitted for byte characters missing from the
     *                     vocab (should not happen for a complete
     *                     byte-level vocab; 0 = none)
     * @param end_of_word_token Reserved (unused by byte-level BPE)
     * @param add_bos If true, encode() prepends the BOS token
     */
    BPETokenizer(
        std::unordered_map<std::string, uint32_t> vocab,
        std::vector<std::pair<std::string, std::string>> merges,
        uint32_t unk_token_id = 0,
        uint32_t end_of_word_token = 0,
        bool add_bos = false,
        BPEOptions opts = BPEOptions()
    );

    /**
     * @brief Encode text into token IDs using byte-level BPE.
     * @param text Input text (UTF-8)
     * @return Vector of token IDs (BOS prepended if enabled)
     */
    std::vector<uint32_t> encode(const std::string& text) const override;

    /**
     * @brief Decode token IDs back into text.
     * @param tokens Vector of token IDs
     * @return Decoded text (UTF-8; BOS and unknown IDs are skipped)
     */
    std::string decode(const std::vector<uint32_t>& tokens) const override;

    /**
     * @brief Decode token IDs, optionally dropping special-token contents
     *        before the byte-level decode chain.
     *
     * Pinned huggingface/tokenizers ByteLevel `decode_chain`: per token —
     * if every character is a GPT-2 byte-table character, map each to its
     * byte; otherwise emit the token's raw UTF-8 bytes. Concatenate, then
     * UTF-8 lossy-decode. The decoder's `add_prefix_space` is ignored.
     *
     * @param tokens Vector of token IDs
     * @param skip_special_tokens If true, tokens marked special in
     *        `BPEOptions::added_tokens` are dropped before decoding
     */
    std::string decode(const std::vector<uint32_t>& tokens,
                       bool skip_special_tokens) const override;

    /**
     * @brief True when decode() uses the ByteLevel byte chain (per-token
     *        byte-table mapping + lossy UTF-8 decode) rather than the
     *        no-decoder " " join.
     */
    bool uses_byte_chain_decoder() const { return !decode_join_space_; }

    /**
     * @brief Append ONE token's contribution to the ByteLevel decode
     *        chain's raw byte buffer (item 14).
     *
     * Same per-token rule as decode(): out-of-range and empty contents
     * contribute nothing; special tokens contribute nothing when
     * `skip_special_tokens` is set; all-byte-char contents map each
     * character to its byte, anything else emits its raw UTF-8 bytes.
     *
     * @param id Token ID
     * @param skip_special_tokens Drop special-token contents
     * @param out Raw byte buffer to append to
     */
    void decode_token_bytes(uint32_t id, bool skip_special_tokens,
                            std::string& out) const;

    /**
     * @brief Get tokenizer type.
     * @return "bpe"
     */
    std::string type() const override { return "bpe"; }

    /**
     * @brief Get vocabulary size.
     * @return Number of tokens in the vocabulary
     */
    size_t vocab_size() const override { return vocab_size_; }

    /**
     * @brief Convert a UTF-8 string to its GPT-2 byte-level character
     *        representation.
     *
     * Each UTF-8 byte b is mapped to a single unicode character using the
     * canonical GPT-2 table (identical to huggingface/tokenizers
     * `bytes_char` and openai/gpt-2 encoder.py):
     *   - b in '!'..'~' (0x21..0x7E)          -> chr(b)
     *   - b in 0xA1..0xAC, 0xAE..0xFF         -> chr(b)
     *   - all other bytes                      -> chr(256 + n) where n is
     *     the index of the byte among the remaining 68 bytes (incl. 0x7F),
     *     in ascending order (so space 0x20 -> U+0120 'Ġ', newline 0x0A ->
     *     U+010A 'Ċ', soft hyphen 0xAD -> U+0143)
     *
     * @param s Input UTF-8 string
     * @return Byte-level character string (UTF-8)
     */
    static std::string chars_to_bytes(const std::string& s);

    /**
     * @brief Convert a GPT-2 byte-level character string back to a UTF-8
     *        string (inverse of chars_to_bytes).
     *
     * @param bytes Byte-level character string (UTF-8)
     * @return Original UTF-8 string (invalid byte sequences map to U+FFFD)
     */
    static std::string bytes_to_chars(const std::string& bytes);

private:
    std::unordered_map<std::string, uint32_t> vocab_;
    /// Concatenated pair string -> merge priority (lower = earlier)
    std::unordered_map<std::string, size_t> merge_rank_;
    /// ID -> token string (for decode); includes added tokens; entries with
    /// no token are empty
    std::vector<std::string> inv_vocab_;
    uint32_t unk_token_id_;
    bool add_bos_;
    bool ignore_merges_;
    bool hf_mode_;
    bool byte_fallback_;
    std::optional<uint32_t> hf_unk_id_;
    bool decode_join_space_;
    std::optional<uint32_t> bos_id_;
    bool raw_utf8_ = false;
    size_t vocab_size_ = 0;
    /// Pluggable pre-tokenizer (HF `pre_tokenizer`); null = built-in
    /// LLAMA3 scanner (legacy path)
    std::function<std::vector<std::string>(const std::string&)> pre_tokenizer_;
    /// IDs of added tokens marked special (decode skip_special_tokens)
    std::unordered_set<uint32_t> special_ids_;

    /// Added-token trie (code point -> child), built when added tokens are
    /// present; `id` >= 0 marks a terminal with its index into added_tokens_.
    std::vector<AddedTokenTrieNode> added_trie_;
    /// Added tokens with their EFFECTIVE encode id (a token whose
    /// byte-encoded content is already in the vocab reuses the vocab id —
    /// pinned tokenizers BPE add_tokens semantics). The trie terminals
    /// index into this vector; the declared id stays in inv_vocab_ for
    /// decode/skip_special.
    std::vector<BPEOptions::AddedToken> added_tokens_;
    /// Specs for the shared scan (the trie terminals index these; the id
    /// is the EFFECTIVE encode id, matching added_tokens_).
    std::vector<AddedTokenSpec> added_specs_;

    /// Map one final merge-loop piece to IDs (pinned 0.22.2 `merge_word` for
    /// the HF path; see BPEOptions). Legacy path: one `unk_token_id_` for a
    /// missing piece (llama.cpp behavior, unchanged).
    void append_piece_ids(const std::string& piece,
                          std::vector<uint32_t>& ids) const;
    /**
     * @brief Run the BPE merge loop on a byte-level character string.
     *
     * Repeatedly merges the adjacent pair with the lowest merge rank
     * (classic GPT-2 algorithm). Pieces without any applicable merge
     * remain as individual byte-character tokens.
     *
     * @param s Byte-level character string; every character is expected
     *          to exist in the vocab (fall back to UNK if not)
     * @return Token IDs
     */
    std::vector<uint32_t> bpe_merge(const std::string& s) const;

    /**
     * @brief Encode one text span (added-token gap, or the whole text on the
     *        legacy path): pre-tokenize, byte-encode each piece, then the
     *        fast path or merge loop per `ignore_merges_`.
     */
    std::vector<uint32_t> encode_piece(const std::string& piece) const;

    /**
     * @brief Leftmost-longest scan of the added-token trie over `text`,
     *        appending matched token IDs and encoding the gaps.
     */
    void encode_added_scan(const std::string& text,
                           std::vector<uint32_t>& ids) const;

    /**
     * @brief LLAMA3 pretokenizer: split text into pieces.
     *
     * Hand-written scanner implementing the RE2 regex
     *   (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])
     *   |[^
\n\p{L}\p{N}]?\p{L}+
     *   |\p{N}{1,3}
     *   | ?[^\s\p{L}\p{N}]+[\r\n]*
     *   |\s*[
\n]+
     *   |\s+(?!\S)
     *   |\s+
     * with leftmost-first alternation, as used by llama.cpp for the
     * "llama-bpe" tokenizer pre. Exposed (with the classification helpers)
     * for tests and debugging.
     */
public:
    std::vector<std::string> pretokenize(const std::string& text) const;

    // Unicode classification helpers (code point level)
    static bool is_letter_cp(uint32_t cp);
    static bool is_number_cp(uint32_t cp);
    static bool is_space_cp(uint32_t cp);

private:

    /// GPT-2 byte -> codepoint table (256 entries)
    static const std::array<uint32_t, 256>& byte_table();
    /// Codepoint -> byte table (256 entries); 0xFFFFF = not a byte char
    static const std::array<uint16_t, 512>& byte_inverse();
};

/**
 * @brief Lossy UTF-8 decode of a raw byte buffer (item 14).
 *
 * Valid sequences decode to their characters; invalid sequences map to
 * U+FFFD — one per invalid start byte or maximal subpart (pinned to
 * huggingface/tokenizers' from_utf8_lossy, which the ByteLevel decode
 * chain uses). Trailing TRUNCATED sequences map to one U+FFFD per
 * remaining byte. Shared by the BPE decode chain and the orchestrator's
 * streaming decoder (which relies on it for exact chunked == whole
 * output).
 */
std::string lossy_decode_bytes(const unsigned char* data, size_t n);

} // namespace tekom
