/**
 * @brief Shared zlib/deflate inflate (RFC 1950 / RFC 1951).
 *
 * Hand-rolled: tekom has zero package dependencies. Shared by the image
 * decoder (PNG IDAT) and the PDF decoder (FlateDecode streams). Throws
 * std::runtime_error with a useful message on malformed input.
 *
 * Handles stored blocks (byte-aligned), fixed Huffman blocks, and dynamic
 * Huffman blocks. The bitstream is packed LSB-first (RFC 1951 §7) and a
 * single persistent BitReader carries state across blocks.
 */

#include "tekom/util/inflate.h"
#include <cstdint>
#include <cstring>
#include <vector>

namespace tekom::util {
namespace {

class BitReader {
public:
    BitReader(const uint8_t* data, size_t size) : data_(data), size_(size) {}

    uint32_t read(int n) {
        uint32_t v = 0;
        for (int i = 0; i < n; ++i) {
            if (bits_left_ == 0) {
                if (pos_ >= size_)
                    throw std::runtime_error("inflate: unexpected end of data");
                bitbuf_ = data_[pos_++];
                bits_left_ = 8;
            }
            v |= static_cast<uint32_t>(bitbuf_ & 1u) << i;
            bitbuf_ >>= 1;
            --bits_left_;
        }
        return v;
    }

    /** Align to next byte boundary (discards loaded bits). */
    void align_to_byte() {
        bitbuf_ = 0;
        bits_left_ = 0;
    }

    /** Raw, byte-aligned view of the unread stream (used by stored blocks). */
    const uint8_t* aligned_bytes() const { return data_ + pos_; }
    size_t aligned_remaining() const { return size_ - pos_; }

    /** Discard raw bytes (stored block LEN/NLEN reads). */
    void skip_aligned(size_t n) { pos_ += n; }


private:
    const uint8_t* data_;
    size_t size_;
    size_t pos_ = 0;
    uint32_t bitbuf_ = 0;
    int bits_left_ = 0;
};

static uint32_t adler32(const uint8_t* data, size_t size) {
    constexpr uint32_t kMod = 65521u;
    uint32_t a = 1, b = 0;
    for (size_t i = 0; i < size; ++i) {
        a = static_cast<uint32_t>((a + data[i]) % kMod);
        b = static_cast<uint32_t>((b + a) % kMod);
    }
    return (b << 16) | a;
}

// ── Canonical Huffman decode table ────────────────────────────────────────────
// table[len][code] = symbol (0xffff = invalid). Max code length 15.
struct Huffman {
    static constexpr int kMaxLen = 15;
    std::vector<std::vector<uint16_t>> table;

    void build(const uint8_t* code_length, int n) {
        table.assign(kMaxLen + 1, {});
        int count[kMaxLen + 1] = {};
        for (int i = 0; i < n; ++i) {
            uint8_t len = code_length[i];
            if (len > kMaxLen) throw std::runtime_error("inflate: bad Huffman code length");
            if (len > 0) ++count[len];
        }
        int first_code[kMaxLen + 1] = {};
        for (int len = 2; len <= kMaxLen; ++len) {
            first_code[len] = (first_code[len - 1] + count[len - 1]) << 1;
        }
        int next[kMaxLen + 1] = {};
        for (int len = 1; len <= kMaxLen; ++len) next[len] = first_code[len];

        for (int sym = 0; sym < n; ++sym) {
            int len = code_length[sym];
            if (len == 0) continue;
            int code = next[len]++;
            if (code >= (1 << len))
                throw std::runtime_error("inflate: Huffman table over-subscribed");
            if (table[len].size() < (1 << len)) table[len].assign(1 << len, 0xffff);
            table[len][code] = static_cast<uint16_t>(sym);
        }
    }

    int decode(BitReader& br) const {
        uint32_t code = 0;
        for (int len = 1; len <= kMaxLen; ++len) {
            code = (code << 1) | br.read(1);
            if (code < table[len].size() && table[len][code] != 0xffff) {
                return table[len][code];
            }
        }
        throw std::runtime_error("inflate: invalid Huffman code");
    }
};

// ── RFC 1951 §3.2.5: length base/extra bits per length code symbol ────────────
static constexpr int kLenBase[29] = {
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
    35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
static constexpr int kLenExtra[29] = {
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3,
    4, 4, 4, 4, 5, 5, 5, 5, 0};

// ── RFC 1951 §3.2.5: distance base/extra bits per distance symbol ─────────────
static constexpr int kDistBase[30] = {
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513,
    769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
static constexpr int kDistExtra[30] = {
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8,
    9, 9, 10, 10, 11, 11, 12, 12, 13, 13};

void build_fixed_literal(uint8_t* code_length) {
    std::memset(code_length, 0, 288 * sizeof(uint8_t));
    for (int i = 0; i < 144; ++i) code_length[i] = 8;
    for (int i = 144; i < 256; ++i) code_length[i] = 9;
    for (int i = 256; i < 280; ++i) code_length[i] = 7;
    for (int i = 280; i < 288; ++i) code_length[i] = 8;
}

void build_fixed_distance(uint8_t* code_length) {
    std::memset(code_length, 0, 32 * sizeof(uint8_t));
    for (int i = 0; i < 30; ++i) code_length[i] = 5;
}

void decode_huffman_block_body(const Huffman& lit, const Huffman& dist, BitReader& br,
                              std::vector<uint8_t>& out) {
    while (true) {
        int code = lit.decode(br);
        if (code == 256) return;  // end of block
        if (code < 256) {
            out.push_back(static_cast<uint8_t>(code));
            continue;
        }
        int sym = code - 257;
        if (sym < 0 || sym >= 29)
            throw std::runtime_error("inflate: bad length code");
        uint32_t length = static_cast<uint32_t>(kLenBase[sym]);
        if (kLenExtra[sym] > 0) length += br.read(kLenExtra[sym]);
        int dsym = dist.decode(br);
        if (dsym < 0 || dsym >= 30)
            throw std::runtime_error("inflate: bad distance code");
        uint32_t d = static_cast<uint32_t>(kDistBase[dsym]);
        if (kDistExtra[dsym] > 0) d += br.read(kDistExtra[dsym]);
        if (d > out.size())
            throw std::runtime_error("inflate: distance out of range");
        for (uint32_t i = 0; i < length; ++i)
            out.push_back(out[out.size() - d]);
    }
}

}  // namespace

std::vector<uint8_t> inflate_zlib(const uint8_t* data, size_t size) {
    if (size < 6) throw std::runtime_error("inflate: zlib stream too short");
    uint8_t cmf = data[0];
    uint8_t flg = data[1];
    if ((cmf & 0x0f) != 8) throw std::runtime_error("inflate: not a zlib stream (CM != 8)");
    uint32_t check = (cmf << 8) | flg;
    if (check % 31 != 0) throw std::runtime_error("inflate: bad zlib header check");
    if ((cmf >> 4) > 7) throw std::runtime_error("inflate: unsupported window size");

    size_t deflate_end = size - 4;
    if (deflate_end < 2) throw std::runtime_error("inflate: trailer too short");

    BitReader br(data + 2, deflate_end - 2);
    std::vector<uint8_t> out;
    out.reserve(1 << 12);

    bool last = false;
    while (!last) {
        uint32_t final_flag = br.read(1);
        last = (final_flag != 0);
        uint32_t btype = br.read(2);

        if (btype == 0) {
            // Stored block: align to byte boundary then read LEN/NLEN.
            br.align_to_byte();
            if (br.aligned_remaining() < 4)
                throw std::runtime_error("inflate: truncated stored block");
            const uint8_t* p = br.aligned_bytes();
            uint16_t LEN = static_cast<uint16_t>(p[0] | (p[1] << 8));
            uint16_t NLEN = static_cast<uint16_t>(p[2] | (p[3] << 8));
            if (static_cast<uint16_t>(~LEN) != NLEN)
                throw std::runtime_error("inflate: stored block LEN/NLEN mismatch");
            if (br.aligned_remaining() < 4 + LEN)
                throw std::runtime_error("inflate: truncated stored block data");
            out.insert(out.end(), p + 4, p + 4 + LEN);
            br.skip_aligned(4 + LEN);
        } else if (btype == 1 || btype == 2) {
            uint8_t lit_len[288] = {};
            uint8_t dist_len[32] = {};
            Huffman lit, dist;
            if (btype == 1) {
                build_fixed_literal(lit_len);
                build_fixed_distance(dist_len);
                lit.build(lit_len, 288);
                dist.build(dist_len, 32);
            } else {
                // Dynamic block: decode directly and build tables.
                uint32_t hlt_field = br.read(5);
                uint32_t hdist_field = br.read(5);
                uint32_t hclen_field = br.read(4);
                int hlt = 257 + static_cast<int>(hlt_field);
                int hdist = 1 + static_cast<int>(hdist_field);
                int hclen = 4 + static_cast<int>(hclen_field);
                if (hlt < 257 || hlt > 288 || hdist < 1 || hdist > 30 || hclen < 4 || hclen > 19)
                    throw std::runtime_error("inflate: bad dynamic header");
                static const int kOrder[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5,
                                               11, 4, 12, 3, 13, 2, 14, 1, 15};
                uint8_t clen_code_len[19] = {};
                for (int i = 0; i < hclen; ++i)
                    clen_code_len[kOrder[i]] = static_cast<uint8_t>(br.read(3));
                Huffman clen_table;
                clen_table.build(clen_code_len, 19);
                uint8_t lens[288] = {};
                int total = hlt + hdist;
                int idx = 0;
                int prev_len = 0;
                while (idx < total) {
                    int sym = clen_table.decode(br);
                    if (sym < 0 || sym > 18)
                        throw std::runtime_error("inflate: bad code-length symbol");
                    if (sym < 16) {
                        lens[idx++] = static_cast<uint8_t>(sym);
                        prev_len = sym;
                    } else if (sym == 16) {
                        if (idx == 0)
                            throw std::runtime_error("inflate: length-repeat before any code length");
                        uint32_t repeat = 3 + br.read(2);
                        for (uint32_t i = 0; i < repeat && idx < total; ++i)
                            lens[idx++] = static_cast<uint8_t>(prev_len);
                    } else if (sym == 17) {
                        uint32_t repeat = 3 + br.read(3);
                        for (uint32_t i = 0; i < repeat && idx < total; ++i) lens[idx++] = 0;
                    } else {
                        uint32_t repeat = 11 + br.read(7);
                        for (uint32_t i = 0; i < repeat && idx < total; ++i) lens[idx++] = 0;
                    }
                }
                std::memset(lit_len, 0, 288 * sizeof(uint8_t));
                std::memcpy(lit_len, lens, hlt * sizeof(uint8_t));
                std::memcpy(dist_len, lens + hlt, hdist * sizeof(uint8_t));
                lit.build(lit_len, 288);
                dist.build(dist_len, 32);
            }
            decode_huffman_block_body(lit, dist, br, out);
        } else {
            throw std::runtime_error("inflate: unknown block type");
        }
    }

    uint32_t expected = static_cast<uint32_t>(data[size - 4]) << 24 |
                        static_cast<uint32_t>(data[size - 3]) << 16 |
                        static_cast<uint32_t>(data[size - 2]) << 8 |
                        static_cast<uint32_t>(data[size - 1]);
    uint32_t actual = adler32(out.data(), out.size());
    if (expected != actual)
        throw std::runtime_error("inflate: adler32 checksum mismatch");
    return out;
}

}  // namespace tekom::util
