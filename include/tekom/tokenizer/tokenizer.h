#pragma once
#include "tekom/tokenizer/tokenizer_base.h"
#include "tekom/tokenizer/normalizer.h"
#include "tekom/tokenizer/bpe_tokenizer.h"
#include "tekom/tokenizer/wordpiece_tokenizer.h"
#include "tekom/tokenizer/unigram_tokenizer.h"
#include "tekom/tokenizer/json_parser.h"
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>
#include <cstdint>

namespace tekom {

/**
 * @brief Unified tokenizer orchestrator.
 *
 * Coordinates the full tokenization pipeline:
 *   normalizer → core_tokenizer (pre-tokenization + merges) → post_processor
 *
 * Supports BPE, WordPiece, and Unigram backends loaded from JSON.
 */
class Tokenizer : public ITokenizer {
public:
    /**
     * @brief Load a tokenizer from a JSON file.
     *
     * The schema is auto-detected: HuggingFace `tokenizer.json` (root has a
     * `model` object with `model.type`), the legacy tekom custom schema
     * (root has a `type` string), or a flat vocab map (e.g. vocab.json).
     *
     * @param filepath Path to .json tokenizer config file
     * @return Owned tokenizer instance
     * @throws std::runtime_error on file read or parse failure
     */
    static std::unique_ptr<Tokenizer> from_file(const std::string& filepath);

    /**
     * @brief Load a tokenizer from a JSON file with GGUF metadata hints.
     *
     * `pre` / `model` come from the GGUF `tokenizer.ggml.pre` /
     * `tokenizer.ggml.model` metadata. Schema auto-detection still decides
     * the parser; the hints are informational for the sidecar path (tiktoken
     * files are plain byte-level BPE with byte_fallback=false and load
     * normally; the GGUF-embedded no-sidecar build is a separate entry
     * point).
     *
     * @param filepath Path to .json tokenizer config file
     * @param pre GGUF tokenizer.ggml.pre list (e.g. {"llama-bpe"})
     * @param model GGUF tokenizer.ggml.model (e.g. "llama", "vocab_only")
     * @return Owned tokenizer instance
     * @throws std::runtime_error on read/parse failure
     */
    static std::unique_ptr<Tokenizer> from_file(
        const std::string& filepath,
        const std::vector<std::string>& pre,
        const std::string& model);

    /**
     * @brief GGUF-embedded tokenizer data (tokenizer.ggml.* metadata).
     *
     * Assembled by the caller from GgufParser (string/float arrays plus
     * the scalar keys); consumed by from_gguf. `*_set` marks an explicitly
     * present bool key (absent bools fall back to the llama.cpp preset
     * defaults inside from_gguf); special ids of -1 mean "absent from the
     * metadata".
     */
    struct GgufTokenizerData {
        std::string model;                       // tokenizer.ggml.model
        std::string pre;                         // tokenizer.ggml.pre (first)
        std::vector<std::string> tokens;         // tokenizer.ggml.tokens
        std::vector<std::string> merges;         // tokenizer.ggml.merges
        std::vector<float> scores;               // tokenizer.ggml.scores
        int32_t bos_id = -1;                     // tokenizer.ggml.bos_token_id
        int32_t eos_id = -1;                     // tokenizer.ggml.eos_token_id
        int32_t unk_id = -1;                     // tokenizer.ggml.unknown_token_id
        int32_t pad_id = -1;                     // tokenizer.ggml.padding_token_id
        int32_t sep_id = -1;                     // tokenizer.ggml.seperator_token_id (sic)
        bool add_bos_set = false, add_bos = false;   // ...add_bos_token
        bool add_eos_set = false, add_eos = false;   // ...add_eos_token
        bool add_sep_set = false, add_sep = false;   // ...add_sep_token
        // tokenizer.ggml.token_type: per-token attribute (llama.cpp attr:
        // UNKNOWN=2, CONTROL=3, USER_DEFINED=4). Empty = absent (llama.cpp
        // then treats every token as NORMAL and the partition has no typed
        // specials — the metadata-id keys still mark tokens atomic).
        std::vector<int32_t> token_type;
        // Metadata-id special tokens beyond bos/unk/sep: eot/eom/pad/mask/cls/
        // fim_* (GGUF id keys, -1 = absent). These mark ids atomic pre-BPE
        // exactly like llama.cpp's cache_special_tokens.
        std::vector<int32_t> special_ids;
    };

    /**
     * @brief Build a tokenizer from GGUF-embedded metadata (no sidecar).
     *
     * Pinned to llama.cpp's vocab init: model "gpt2" / "llama" / "tiktoken"
     * -> byte-level BPE with the pre-tokenizer preset selected by `pre`
     * (llama-bpe -> the built-in LLAMA3 scanner; gpt2 / cl100k_base /
     * qwen2 / qwen35 / minicpm5 -> their pinned regexes; empty/"default"
     * -> llama.cpp's 4-regex fallback; unknown -> throw); "bert" ->
     * WordPiece with the phantom-space (WPM) scheme; "vocab_only" ->
     * per-codepoint vocab lookup (OOV throws). model "llama" WITH scores
     * is the Llama-4 SPM format and throws (score-BPE path not
     * implemented).
     *
     * @param d GGUF tokenizer metadata (see GgufTokenizerData)
     * @return Owned tokenizer instance
     * @throws std::runtime_error on empty/unknown/unsupported input
     */
    static std::unique_ptr<Tokenizer> from_gguf(const GgufTokenizerData& d);

    /**
     * @brief Build a tokenizer from the GGUF-embedded metadata of a file.
     *
     * Assembles GgufTokenizerData from the file's tokenizer.ggml.* keys via
     * GgufParser, then calls from_gguf. This is the no-sidecar load path
     * (llama_model::load_tokenizer falls back to it).
     *
     * @param filepath Path to a .gguf file
     * @return Owned tokenizer instance
     * @throws std::runtime_error if the file has no embedded tokenizer or
     *       from_gguf rejects the metadata
     */
    static std::unique_ptr<Tokenizer> from_gguf_file(const std::string& filepath);

    /**
     * @brief Load a tokenizer from a JSON string.
     *
     * @param json_str JSON string with tokenizer configuration
     * @return Owned tokenizer instance
     * @throws std::runtime_error on parse failure or unknown type
     */
    static std::unique_ptr<Tokenizer> from_json(const std::string& json_str);

    /**
     * @brief Encode text through the full pipeline.
     *
     * Pipeline: normalizer → pre_tokenizer → core tokenizer → post_processor
     *
     * @param text Input text
     * @return Vector of token IDs
     */
    std::vector<uint32_t> encode(const std::string& text) const override;

    /**
     * @brief Encode a (primary, secondary) pair through the full pipeline.
     *
     * Each sequence runs normalizer → pre_tokenizer → core, then the HF
     * post_processor PAIR template is applied (pinned v0.22.2: the
     * post-processor only runs when add_special_tokens is set, which this
     * engine always uses). Without an HF post_processor the two encoded
     * sequences are simply concatenated (oracle behavior).
     *
     * @param primary First sequence
     * @param secondary Second sequence
     * @return Vector of token IDs
     * @throws std::runtime_error if the post_processor has no pair template
     */
    std::vector<uint32_t> encode_pair(const std::string& primary,
                                      const std::string& secondary) const;

    /**
     * @brief Maximum number of entries in the encode() LRU cache (item 13).
     */
    static constexpr std::size_t kEncodeCacheMaxEntries = 1024;

    /**
     * @brief Statistics for the encode() LRU cache (item 13): current entry
     *        count and hit/miss totals since construction.
     */
    struct EncodeCacheStats {
        std::size_t size = 0;
        std::uint64_t hits = 0;
        std::uint64_t misses = 0;
    };

    /**
     * @brief Report encode() cache statistics (thread-safe snapshot).
     */
    EncodeCacheStats encode_cache_stats() const;

    /**
     * @brief Decode token IDs through the reverse pipeline.
     *
     * @param tokens Vector of token IDs
     * @return Decoded text string
     */
    std::string decode(const std::vector<uint32_t>& tokens) const override;

    /**
     * @brief Decode, optionally dropping special-token contents first.
     *
     * Forwards `skip_special_tokens` to the core tokenizer (only byte-level
     * BPE with added tokens honors it; other cores ignore it).
     *
     * @param tokens Vector of token IDs
     * @param skip_special_tokens Drop special-token contents before decoding
     * @return Decoded text string
     */
    std::string decode(const std::vector<uint32_t>& tokens,
                       bool skip_special_tokens) const override;

    /**
     * @brief Streaming (chunked) decoder (item 14).
     *
     * Feeds a token sequence in chunks as it is generated:
     *   - begin(tokens)  consumes the FIRST chunk;
     *   - append(tokens) consumes each following chunk;
     *   - finish() consumes nothing and flushes the tail.
     * Every call returns the text that became complete because of that
     * call; the concatenation of all returned strings is EXACTLY
     * decode(all tokens, skip_special_tokens) for the same tokens —
     * including a leading BOS (position 0 of the overall sequence,
     * stripped whenever it is fed, even after empty earlier chunks)
     * and a trailing EOS (stripped at finish).
     *
     * For a byte-chain BPE core (byte-level BPE with a ByteLevel
     * decoder), text is returned as soon as it is SETTLED: complete
     * lossy-decode units (valid UTF-8 sequences, complete-length
     * invalid ones, and stray bytes) emit immediately; only a sequence
     * truncated at the chunk edge is held until the next append/
     * finish. A final EOS token is held back until a later chunk proves
     * it is not the last token (it then decodes normally); an EOS mid-
     * sequence is never stripped.
     *
     * All other cores (WordPiece, Unigram, SentencePiece, and
     * decoder-less space-join BPE) use a documented whole-decode
     * fallback: begin/append return "" and finish() returns the whole
     * decode of all tokens fed — their decoders carry cross-token state
     * (e.g. the SPM byte queue) that a per-byte stream cannot express.
     *
     * One stream belongs to one consumer (not thread-safe). begin()
     * exactly once, then append() any number of times, then finish().
     */
    class DecodeStream {
    public:
        std::string begin(const std::vector<uint32_t>& tokens);
        std::string append(const std::vector<uint32_t>& tokens);
        std::string finish();

    private:
        friend class Tokenizer;
        std::string feed(const std::vector<uint32_t>& tokens, bool first);

        bool byte_chain_ = false;
        const ITokenizer* core_ = nullptr;    // whole-decode fallback target
        const BPETokenizer* bpe_ = nullptr;   // byte-chain target
        uint32_t bos_id_ = 0;
        uint32_t eos_id_ = 0;
        bool skip_special_ = false;
        bool begun_ = false;
        bool finished_ = false;              // finish() has been called
        // True once a non-empty chunk has been fed: the BOS strip is
        // gated on the OVERALL sequence start, not the first chunk.
        bool seq_started_ = false;
        // byte-chain state:
        std::string bytes_;                  // accumulated raw bytes
        size_t consumed_ = 0;                // bytes already emitted
        // True when the last fed token is an EOS held back: its bytes
        // are flushed by the next feed (it was not last) or dropped by
        // finish() (it was the final token).
        bool eos_pending_ = false;
        // whole-decode fallback state:
        std::vector<uint32_t> pending_ids_;
    };

    /**
     * @brief Create a streaming decoder for this tokenizer (see
     *        DecodeStream). The stream borrows the tokenizer's core; it
     *        must not outlive the tokenizer.
     *
     * @param skip_special_tokens Forwarded to the core decode
     * @return Owned stream
     * @throws std::runtime_error if the core tokenizer is not initialized
     */
    std::unique_ptr<DecodeStream> decode_stream(
        bool skip_special_tokens = false) const;

    /**
     * @brief Get the core tokenizer type.
     * @return Type string from the core tokenizer (e.g., "bpe", "wordpiece", "unigram")
     */
    std::string type() const override;

    /**
     * @brief Get the vocabulary size.
     * @return Number of tokens in the vocabulary
     */
    size_t vocab_size() const override;

    /**
     * @brief Get the end-of-sequence token ID (0 if unset).
     */
    int32_t eos_token_id() const override { return static_cast<int32_t>(eos_token_id_); }

private:
    std::unique_ptr<INormalizer> normalizer_;
    std::unique_ptr<ITokenizer> tokenizer_;
    uint32_t bos_token_id_ = 0;
    uint32_t eos_token_id_ = 0;
    // True when the JSON sets "add_eos": true (EOS is appended on encode)
    bool add_eos_ = false;
    // BOS is appended whenever the id is > 0 (legacy JSON semantics);
    // from_gguf narrows this to the GGUF add_bos_token flag, and the legacy
    // BPE "add_bos": true path disables it (the core owns the BOS there).
    bool add_bos_ = true;
    // GGUF bert: append this id (add_sep_token) after the post-processor.
    uint32_t sep_id_ = 0;
    // Post-processor is inline (BOS/EOS appending) rather than a separate interface

    // One HF post_processor template piece: either a whole sequence
    // (is_seq=true, seq = 0 primary / 1 secondary) or a run of fixed
    // token IDs (special tokens).
    struct PpPiece {
        bool is_seq = false;
        int seq = 0;
        std::vector<uint32_t> ids;
    };
    // HF post_processor (RobertaProcessing / BertProcessing /
    // TemplateProcessing). When pp_single_ is non-empty, encode/encode_pair
    // apply these templates INSTEAD of the legacy BOS/EOS append (the
    // template owns special-token insertion). type_id in the JSON is
    // ignored: the engine is single-vocab.
    std::vector<PpPiece> pp_single_;
    std::vector<PpPiece> pp_pair_;

    // LRU cache for encode() (item 13). Key = NORMALIZED text: every
    // pipeline stage after the normalizer is a pure function of it, so a
    // hit returns the final ids without re-normalizing or re-encoding.
    // Value = FINAL ids (after the post-processor). encode_pair()
    // deliberately bypasses the cache (its pair template differs). Bounded
    // by kEncodeCacheMaxEntries (entry count, not bytes); thread-safe; the
    // members are mutable because encode() is const.
    struct EncodeCacheEntry {
        std::string key;
        std::vector<uint32_t> ids;
    };
    mutable std::mutex encode_cache_mutex_;
    mutable std::list<EncodeCacheEntry> encode_cache_lru_;
    mutable std::unordered_map<std::string, std::list<EncodeCacheEntry>::iterator>
        encode_cache_index_;
    mutable std::uint64_t encode_cache_hits_ = 0;
    mutable std::uint64_t encode_cache_misses_ = 0;

    /**
     * @brief Encode text through steps 1-3 (normalizer, pre_tokenizer, core).
     *        No post-processing; shared by encode() and encode_pair().
     */
    std::vector<uint32_t> core_encode(const std::string& text) const;

    /**
     * @brief Normalizer step only (pipeline step 1); identity when no
     *        normalizer is set.
     */
    std::string normalize_text(const std::string& text) const;

    /**
     * @brief Pipeline steps 2-3 (pre_tokenizer, core) from ALREADY
     *        normalized text; the second half of core_encode(), shared
     *        with the encode() cache path.
     */
    std::vector<uint32_t> core_encode_normalized(const std::string& text) const;

    /**
     * @brief Apply an HF post_processor template to the encoded sequences.
     */
    std::vector<uint32_t> apply_pp_template(
        const std::vector<PpPiece>& tmpl,
        const std::vector<uint32_t>& primary,
        const std::vector<uint32_t>& secondary) const;

    /**
     * @brief Parse tokenizer configuration from a JsonValue.
     *
     * @param json Parsed JSON configuration
     * @return Configured Tokenizer instance
     * @throws std::runtime_error on invalid configuration
     */
    static std::unique_ptr<Tokenizer> parse_from_json(const JsonValue& json);

    /**
     * @brief Parse a HuggingFace `tokenizer.json` schema (root `model`
     *        object with `model.type`).
     *
     * @param json Parsed HF tokenizer JSON
     * @return Configured Tokenizer instance
     * @throws std::runtime_error on unsupported/invalid configuration
     */
    static std::unique_ptr<Tokenizer> parse_from_hf(const JsonValue& json);

    /**
     * @brief Apply BOS/EOS post-processing to token IDs.
     *
     * @param tokens Input token IDs
     * @param bos_id BOS token ID (0 if not set)
     * @param eos_id EOS token ID (0 if not set)
     * @return Processed token IDs
     */
    static std::vector<uint32_t> apply_post_processor(
        const std::vector<uint32_t>& tokens,
        uint32_t bos_id,
        uint32_t eos_id
    );
};

} // namespace tekom
