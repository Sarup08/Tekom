#pragma once
#include "tekom/tokenizer/tokenizer_base.h"
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace tekom {

// SentencePiece piece types (ModelProto.SentencePiece.Type)
constexpr uint32_t kSpmNormal = 1;
constexpr uint32_t kSpmUnknown = 2;
constexpr uint32_t kSpmControl = 3;
constexpr uint32_t kSpmUserDefined = 4;
constexpr uint32_t kSpmUnused = 5;
constexpr uint32_t kSpmByte = 6;

/**
 * @brief Minimal SentencePiece ModelProto (proto2 wire format).
 *
 * Only the fields the SPM-BPE engine needs are kept:
 * pieces{piece, score, type}, trainer_spec{model_type, byte_fallback,
 * unk_surface}, normalizer_spec{name, add_dummy_prefix,
 * remove_extra_whitespaces, escape_whitespaces}; everything else is
 * skipped. Field numbers per sentencepiece/src/sentencepiece_model.proto
 * (TrainerSpec.model_type=3, byte_fallback=35, unk_surface=44;
 * NormalizerSpec.name=1, add_dummy_prefix=3, remove_extra_whitespaces=4,
 * escape_whitespaces=5; ModelProto.pieces=1, trainer_spec=2,
 * normalizer_spec=3, denormalizer_spec=5).
 */
struct SpmModel {
    struct Piece {
        std::string piece;
        float score = 0.0f;
        uint32_t type = kSpmNormal;
    };
    std::vector<Piece> pieces;

    uint32_t model_type = 0;  // TrainerSpec.ModelType: 1 UNIGRAM, 2 BPE, 3 WORD, 4 CHAR
    bool byte_fallback = false;
    std::string unk_surface = " \xE2\x81\x87 ";  // TrainerSpec.unk_surface default (" ⁇ ")

    bool has_normalizer = false;
    std::string normalizer_name;  // "" | "identity" | "nmt_nfkc"
    // NormalizerSpec proto2 defaults are TRUE; the fields are omitted from
    // the file when left at the default.
    bool add_dummy_prefix = true;
    bool remove_extra_whitespaces = true;
    bool escape_whitespaces = true;

    // Derived at load time
    int unk_id = -1;
    std::unordered_map<std::string, uint32_t> piece_id;  // every piece
    std::vector<uint32_t> type_by_id;                    // id -> piece type
    std::vector<float> score_by_id;                      // id -> score
    std::vector<uint8_t> byte_by_id;                     // id -> byte (0 if not a byte piece)
    std::vector<uint32_t> byte_to_id;                    // 256: byte -> <0xXX> piece id
    std::vector<std::string> user_defined;  // USER_DEFINED pieces (initial matcher)
};

/**
 * @brief SentencePiece BPE tokenizer for `.model` binary sidecars.
 *
 * Pinned sentencepiece 0.2.2 semantics (oracle-verified):
 *  - normalize: NormalizerSpec "nmt_nfkc" = NFKC (with the FULLWIDTH TILDE
 *    FF5E exclusion) + the NMT code-point map (a fixed set of Unicode
 *    whitespace -> ' '; ASCII controls 0x01-0x08, 0x0B, 0x0E-0x1F, 0x7F,
 *    0x8F, 0x9F dropped) + NMT whitespace rules (drop leading run, prepend
 *    the space symbol, collapse internal runs to one, strip trailing run).
 *  - encode: initial split = longest USER_DEFINED prefix (frozen) else one
 *    UTF-8 char; merge heap keyed (piece score DESC, leftmost) with lazy
 *    invalidation; a pair merges only when the concatenated piece is in the
 *    vocab and is NORMAL/USER_DEFINED/UNUSED (CONTROL/UNKNOWN/BYTE results
 *    are never merged); UNUSED final pieces are re-segmented through the
 *    last observed decomposition. Processor post-pass: an OOV char becomes
 *    its UTF-8 bytes as <0xXX> pieces when byte_fallback is on, else a UNK
 *    token; consecutive UNKs fuse into one; CONTROL pieces pass through.
 *  - decode: byte pieces accumulate into a byte queue flushed as UTF-8
 *    (invalid bytes -> U+FFFD); CONTROL pieces are skipped; a leading space
 *    symbol is dropped on the first piece (and never emits a leading space
 *    when remove_extra_whitespaces is on); remaining space symbols become
 *    ' '; UNK emits unk_surface.
 *
 * Unsupported (fail loudly at load): UNIGRAM/WORD/CHAR model types,
 * non-nmt_nfkc/identity normalizers, non-empty denormalizer specs.
 */
class SentencePieceTokenizer : public ITokenizer {
public:
    /**
     * @brief Load and validate a SentencePiece `.model` binary.
     * @throws std::runtime_error on read/parse/validate failure
     */
    static std::unique_ptr<SentencePieceTokenizer> from_file(const std::string& path);

    std::vector<uint32_t> encode(const std::string& text) const override;
    std::string decode(const std::vector<uint32_t>& tokens) const override;
    std::string type() const override { return "sentencepiece"; }
    size_t vocab_size() const override { return model_.pieces.size(); }

private:
    explicit SentencePieceTokenizer(SpmModel m) : model_(std::move(m)) {}

    /// NormalizerSpec "nmt_nfkc" pipeline (""/identity returns the input).
    std::string nmt_normalize(const std::string& text) const;

    /// Model-level BPE + processor post-pass over already-normalized text.
    std::vector<uint32_t> encode_bpe(const std::string& normalized) const;

    SpmModel model_;
};

// Parse + validate a serialized ModelProto (throw std::runtime_error).
SpmModel parse_spm_model(const std::string& data);

}  // namespace tekom
