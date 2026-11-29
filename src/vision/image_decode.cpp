/**
 * @brief Hand-rolled PNG + baseline JPEG decode — zero package dependencies.
 *
 * zlib inflate is shared (tekom::util::inflate_zlib); the PDF decoder reuses it.
 * Defensive parsing throughout: every read is bounds-checked, every structural
 * invariant is validated with a loud error carrying context.
 *
 * PNG: chunk parser (IHDR/PLTE/IDAT/IEND/tRNS), unfilter
 * (None/Sub/Up/Average/Paeth), color types 0/2/3/4/6, bit depths 8 and 16,
 * interlaced images rejected.
 * JPEG: baseline DCT (SOF0, Huffman-coded), 8-bit, YCbCr 4:2:0 or 4:2:2/4:4:4.
 *
 * Output: uint8 RGB (alpha dropped; 16-bit channels keep the high byte).
 */

#include "tekom/vision/image_decode.h"
#include "tekom/util/inflate.h"
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <fstream>
#include <sstream>

namespace tekom {
namespace {

// ────────────────────── byte-level reader ──────────────────────

struct Reader {
    const uint8_t* p;
    size_t size;
    size_t pos = 0;

    Reader(const uint8_t* data, size_t sz) : p(data), size(sz) {}

    bool remaining(size_t n) const { return size - pos >= n; }

    uint8_t byte() {
        if (pos + 1 > size) throw std::runtime_error("image decode: unexpected end of data");
        return p[pos++];
    }
    uint16_t u16be() {
        if (pos + 2 > size) throw std::runtime_error("image decode: unexpected end of data");
        uint16_t v = (static_cast<uint16_t>(p[pos]) << 8) | p[pos + 1];
        pos += 2;
        return v;
    }
    uint32_t u32be() {
        if (pos + 4 > size) throw std::runtime_error("image decode: unexpected end of data");
        uint32_t v = (static_cast<uint32_t>(p[pos]) << 24) |
                     (static_cast<uint32_t>(p[pos + 1]) << 16) |
                     (static_cast<uint32_t>(p[pos + 2]) << 8) | p[pos + 3];
        pos += 4;
        return v;
    }
    uint32_t u32le() {
        if (pos + 4 > size) throw std::runtime_error("image decode: unexpected end of data");
        uint32_t v = static_cast<uint32_t>(p[pos]) |
                     (static_cast<uint32_t>(p[pos + 1]) << 8) |
                     (static_cast<uint32_t>(p[pos + 2]) << 16) |
                     (static_cast<uint32_t>(p[pos + 3]) << 24);
        pos += 4;
        return v;
    }
    void skip(size_t n) {
        if (pos + n > size) throw std::runtime_error("image decode: unexpected end of data");
        pos += n;
    }
    std::vector<uint8_t> bytes(size_t n) {
        if (pos + n > size) throw std::runtime_error("image decode: unexpected end of data");
        std::vector<uint8_t> v(p + pos, p + pos + n);
        pos += n;
        return v;
    }
};

[[noreturn]] void fail(const std::string& what) {
    throw std::runtime_error("image decode: " + what);
}

// ────────────────────── CRC-32 (IEEE 802.3, table-driven) ──────────────────────

uint32_t crc32_of(const uint8_t* data, size_t size) {
    static uint32_t table[256] = {};
    static bool initialized = false;
    if (!initialized) {
        for (int i = 0; i < 256; ++i) {
            uint32_t c = static_cast<uint32_t>(i);
            for (int k = 0; k < 8; ++k) c = (c & 1) ? (c >> 1) ^ 0xEDB88320u : (c >> 1);
            table[i] = c;
        }
        initialized = true;
    }
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < size; ++i) crc = (crc >> 8) ^ table[(crc ^ data[i]) & 0xFF];
    return crc ^ 0xFFFFFFFFu;
}

// ════════════════════════ PNG ════════════════════════

constexpr uint8_t kPngSig[8] = {0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A};

struct PngChunk {
    std::string type;
    std::vector<uint8_t> data;
    uint32_t stored_crc = 0;
};

std::vector<PngChunk> png_parse(const uint8_t* data, size_t size) {
    Reader r(data, size);
    for (int i = 0; i < 8; ++i) {
        if (r.byte() != kPngSig[i]) fail("bad PNG magic signature");
    }
    std::vector<PngChunk> chunks;
    bool have_ihdr = false, have_iend = false;
    while (r.remaining(8)) {
        uint32_t len = r.u32be();
        if (len > r.size - r.pos - 8)
            fail("chunk length " + std::to_string(len) + " exceeds remaining bytes");
        char type[5] = {};
        for (int i = 0; i < 4; ++i) type[i] = static_cast<char>(r.byte());
        std::string type_s(type, 4);
        std::vector<uint8_t> payload = r.bytes(len);
        uint32_t stored_crc = r.u32be();
        chunks.push_back({type_s, payload, stored_crc});
        if (type_s == "IHDR") have_ihdr = true;
        if (type_s == "IEND") { have_iend = true; break; }
    }
    if (!have_ihdr) fail("missing IHDR chunk");
    if (!have_iend) fail("missing IEND chunk");
    // Validate CRCs for the chunks we consume.
    for (const auto& c : chunks) {
        if (c.type == "IHDR" || c.type == "PLTE" || c.type == "IDAT" || c.type == "IEND") {
            // CRC covers type bytes + payload.
            std::vector<uint8_t> msg;
            for (const char ch : c.type) msg.push_back(static_cast<uint8_t>(ch));
            msg.insert(msg.end(), c.data.begin(), c.data.end());
            uint32_t calc = crc32_of(msg.data(), msg.size());
            if (calc != c.stored_crc) fail("CRC mismatch in " + c.type + " chunk");
        }
    }
    return chunks;
}

DecodedImage decode_png_body(const uint8_t* data, size_t size) {
    auto chunks = png_parse(data, size);

    // IHDR
    const PngChunk* ihdr = nullptr;
    const PngChunk* plte = nullptr;
    for (const auto& c : chunks) {
        if (c.type == "IHDR") ihdr = &c;
        else if (c.type == "PLTE") plte = &c;
    }
    if (!ihdr) fail("missing IHDR");
    if (ihdr->data.size() != 13) fail("IHDR must be 13 bytes");
    Reader ir(ihdr->data.data(), ihdr->data.size());
    uint32_t width = ir.u32be();
    uint32_t height = ir.u32be();
    uint8_t bit_depth = ir.byte();
    uint8_t color_type = ir.byte();
    uint8_t compression = ir.byte();
    uint8_t filter_ = ir.byte();
    uint8_t interlace = ir.byte();
    if (width == 0 || height == 0 || width > (1u << 20) || height > (1u << 20))
        fail("implausible dimensions " + std::to_string(width) + "x" + std::to_string(height));
    if (bit_depth != 8 && bit_depth != 16)
        fail("unsupported PNG bit depth " + std::to_string(bit_depth) + " (only 8 and 16)");
    if (color_type != 0 && color_type != 2 && color_type != 3 && color_type != 4 && color_type != 6)
        fail("unsupported PNG color type " + std::to_string(color_type));
    if (compression != 0 || filter_ != 0)
        fail("unsupported PNG compression/filter method");
    if (interlace != 0) fail("interlaced (Adam7) PNG is not supported");
    if (color_type == 3 && !plte) fail("palette PNG missing PLTE chunk");

    // IDAT payload (concatenate)
    std::vector<uint8_t> idat;
    for (const auto& c : chunks)
        if (c.type == "IDAT") idat.insert(idat.end(), c.data.begin(), c.data.end());
    if (idat.empty()) fail("missing IDAT chunk");
    auto raw = util::inflate_zlib(idat.data(), idat.size());

    // Bytes per pixel (channel count × bits per channel). For palette (color type 3),
    // the data is a single index byte per pixel — not RGB triplets.
    int channels = (color_type == 0) ? 1 : (color_type == 2 ? 3 : (color_type == 3 ? 1 : (color_type == 4 ? 2 : 4)));
    int bytes_per_channel = bit_depth / 8;
    int row_bytes = width * channels * bytes_per_channel;
    // Each scanline: 1 filter byte + row_bytes.
    if (raw.size() < static_cast<size_t>(height) * (row_bytes + 1))
        fail("PNG scanline data too short: expected " + std::to_string(height * (row_bytes + 1)) +
             " bytes, got " + std::to_string(raw.size()));

    // Unfilter
    std::vector<uint8_t> buf(raw.size());
    size_t src = 0;
    for (uint32_t y = 0; y < height; ++y) {
        uint8_t filter = raw[src++];
        size_t dst = y * (size_t)row_bytes;
        for (uint32_t x = 0; x < (uint32_t)row_bytes; ++x) buf[dst + x] = raw[src++];
        if (filter == 0) continue;
        // Undo the filter in place.
        // We need the ORIGINAL row (before unfilter) for Sub/Up/Average/Paeth.
        // buf currently holds the filtered bytes; unfilter in place.
        if (filter == 1) {
            // Sub: recon = raw - left
            for (uint32_t x = 0; x < (uint32_t)row_bytes; ++x) {
                int left = (x >= (uint32_t)(channels * bytes_per_channel)) ? buf[dst + x - (channels * bytes_per_channel)] : 0;
                buf[dst + x] = static_cast<uint8_t>(buf[dst + x] + left);
            }
        } else if (filter == 2) {
            // Up: recon = raw - up
            for (uint32_t x = 0; x < (uint32_t)row_bytes; ++x) {
                int up = (y > 0) ? buf[dst - row_bytes + x] : 0;
                buf[dst + x] = static_cast<uint8_t>(buf[dst + x] + up);
            }
        } else if (filter == 3) {
            // Average: recon = raw - floor((left + up) / 2)
            for (uint32_t x = 0; x < (uint32_t)row_bytes; ++x) {
                int left = (x >= (uint32_t)(channels * bytes_per_channel)) ? buf[dst + x - (channels * bytes_per_channel)] : 0;
                int up = (y > 0) ? buf[dst - row_bytes + x] : 0;
                buf[dst + x] = static_cast<uint8_t>(buf[dst + x] + ((left + up) >> 1));
            }
        } else if (filter == 4) {
            // Paeth: recon = raw - paeth(left, up, upleft)
            for (uint32_t x = 0; x < (uint32_t)row_bytes; ++x) {
                int left = (x >= (uint32_t)(channels * bytes_per_channel)) ? buf[dst + x - (channels * bytes_per_channel)] : 0;
                int up = (y > 0) ? buf[dst - row_bytes + x] : 0;
                int upleft = (y > 0 && x >= (uint32_t)(channels * bytes_per_channel))
                                ? buf[dst - row_bytes + x - (channels * bytes_per_channel)] : 0;
                int p = left + up - upleft;
                int pa = std::abs(p - left);
                int pb = std::abs(p - up);
                int pc = std::abs(p - upleft);
                int pred = (pa <= pb && pa <= pc) ? left : (pb <= pc ? up : upleft);
                buf[dst + x] = static_cast<uint8_t>(buf[dst + x] + pred);
            }
        } else {
            fail("unknown PNG filter type " + std::to_string(filter));
        }
    }

    // Convert to RGB (drop alpha; 16-bit → high byte)
    DecodedImage out;
    out.width = (int)width;
    out.height = (int)height;
    out.rgb.assign((size_t)width * height * 3, 0);
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            size_t px = (size_t)(y * width + x);
            size_t off = px * channels * bytes_per_channel;
            uint8_t r = 0, g = 0, b = 0;
            if (color_type == 0) {
                // 16-bit channels are big-endian; high byte is the 8-bit rendering.
                uint8_t v = buf[off];
                r = g = b = v;
            } else if (color_type == 2) {
                if (bit_depth == 8) {
                    r = buf[off]; g = buf[off + 1]; b = buf[off + 2];
                } else {
                    r = buf[off]; g = buf[off + 2]; b = buf[off + 4];
                }
            } else if (color_type == 3) {
                // palette: index (1-2 bytes) into PLTE (RGB triplets)
                int index;
                if (bit_depth == 8) index = buf[off];
                else index = (buf[off] << 8) | buf[off + 1];
                if (index >= static_cast<int>(plte->data.size() / 3))
                    fail("palette index " + std::to_string(index) + " out of range");
                r = plte->data[index * 3]; g = plte->data[index * 3 + 1]; b = plte->data[index * 3 + 2];
            } else if (color_type == 4) {
                if (bit_depth == 8) {
                    r = g = b = buf[off];
                } else {
                    r = g = b = buf[off];
                }
            } else {  // color_type == 6 (RGBA)
                if (bit_depth == 8) {
                    r = buf[off]; g = buf[off + 1]; b = buf[off + 2];
                } else {
                    r = buf[off]; g = buf[off + 2]; b = buf[off + 4];
                }
            }
            out.rgb[px * 3 + 0] = r;
            out.rgb[px * 3 + 1] = g;
            out.rgb[px * 3 + 2] = b;
        }
    }
    return out;
}


// ════════════════════════ JPEG ════════════════════════

// MSB-first bit reader over the raw entropy segment, FF00-collapsed.
class JpegEntropyReader {
public:
    JpegEntropyReader(const uint8_t* data, size_t size) : data_(data), size_(size) {}

    int read_bit() {
        if (bits_left_ == 0) {
            bitbuf_ = read_raw_byte();
            bits_left_ = 8;
        }
        bits_left_--;
        int bit = (bitbuf_ >> bits_left_) & 1;
        return bit;
    }

    uint32_t read(int n) {
        uint32_t v = 0;
        for (int i = 0; i < n; ++i) v = (v << 1) | read_bit();
        return v;
    }

    struct ScanEnd : std::runtime_error {
        ScanEnd() : std::runtime_error("jpeg_scan_end") {}
    };

private:
    uint8_t read_raw_byte() {
        if (pos_ >= size_) fail("JPEG: unexpected end of entropy data");
        uint8_t b = data_[pos_++];
        if (b == 0xFF) {
            if (pos_ >= size_) fail("JPEG: unexpected end of entropy data");
            uint8_t next = data_[pos_++];
            if (next == 0x00) {
                return 0xFF;  // stuffed byte in the data — pass through
            }
            pos_--;  // marker: rewind so the marker is visible to the caller
            throw ScanEnd();
        }
        return b;
    }

    const uint8_t* data_;
    size_t size_;
    size_t pos_ = 0;
    uint32_t bitbuf_ = 0;
    int bits_left_ = 0;
};

struct JpegHuffman {
    std::vector<std::vector<uint8_t>> table;  // table[len][code] = symbol, 0xFF = invalid

    void build(const std::vector<uint8_t>& code_length) {
        table.assign(17, {});
        int count[17] = {};
        for (uint8_t l : code_length) {
            if (l > 16) fail("JPEG: bad Huffman code length " + std::to_string(l));
            if (l > 0) ++count[l];
        }
        int first_code[17] = {};
        for (int len = 2; len <= 16; ++len) {
            first_code[len] = (first_code[len - 1] + count[len - 1]) << 1;
        }
        int next[17] = {};
        for (int len = 1; len <= 16; ++len) next[len] = first_code[len];
        for (int sym = 0; sym < (int)code_length.size(); ++sym) {
            int len = code_length[sym];
            if (len == 0) continue;
            int code = next[len]++;
            if (code >= (1 << len)) fail("JPEG: Huffman table over-subscribed");
            if (table[len].size() < (1 << len)) table[len].assign(1 << len, 0xFFu);
            table[len][code] = static_cast<uint8_t>(sym);
        }
    }

    int decode(JpegEntropyReader& r) const {
        uint32_t code = 0;
        for (int len = 1; len <= 16; ++len) {
            code = (code << 1) | r.read_bit();
            if (code < table[len].size() && table[len][code] != 0xFF) {
                return table[len][code];
            }
        }
        fail("JPEG: invalid Huffman code");
    }
};

// Zigzag order helper: zigzag position (0..63) for (row, col).
inline std::vector<int> zigzag_positions() {
    std::vector<int> pos(64);
    int idx = 0;
    for (int s = 0; s < 15; ++s) {
        int r_min = std::max(0, s - 7);
        int r_max = std::min(7, s);
        if (s % 2 == 0) {
            for (int r = r_max; r >= r_min; --r) pos[r * 8 + (s - r)] = idx++;
        } else {
            for (int r = r_min; r <= r_max; ++r) pos[r * 8 + (s - r)] = idx++;
        }
    }
    return pos;
}

struct JpegComponent {
    int id = 0;
    int h = 1, v = 1;       // sampling factors
    int quant = 0;          // quantization table id
};

struct JpegScanComponent {
    int component_idx = 0;  // index into state.components
    int dc_table = 0;
    int ac_table = 0;
};

struct JpegState {
    int width = 0;
    int height = 0;
    std::vector<JpegComponent> components;
    std::vector<int> quant[4];
    // per table id: per-symbol bit length (256 entries)
    std::vector<uint8_t> dc_code_length[4];
    std::vector<uint8_t> ac_code_length[4];
    JpegHuffman dc_table_h[4];
    JpegHuffman ac_table_h[4];
};

static void jpeg_parse_dqt(const uint8_t* data, size_t size, JpegState& s) {
    Reader r(data, size);
    while (r.remaining(2)) {
        uint8_t pt = r.byte();
        int precision = (pt >> 4) & 0x0F;
        int table_id = pt & 0x0F;
        if (precision > 1) fail("JPEG: unsupported DQT precision " + std::to_string(precision));
        if (table_id > 3) fail("JPEG: bad DQT table id " + std::to_string(table_id));
        size_t needed = 64 * (precision == 1 ? 2 : 1);
        if (!r.remaining(needed)) fail("JPEG: DQT table " + std::to_string(table_id) + " truncated");
        std::vector<int>& q = s.quant[table_id];
        q.assign(64, 0);
        for (int i = 0; i < 64; ++i) {
            if (precision == 1) q[i] = r.u16be();
            else q[i] = r.byte();
        }
    }
}

static void jpeg_parse_dht(const uint8_t* data, size_t size, JpegState& s) {
    Reader r(data, size);
    while (r.remaining(1)) {
        uint8_t tcth = r.byte();
        int tc = tcth >> 4;
        int th = tcth & 0x0F;
        if (tc > 1) fail("JPEG: bad DHT class " + std::to_string(tc));
        if (th > 3) fail("JPEG: bad DHT table id " + std::to_string(th));
        uint8_t counts[17] = {};
        int total = 0;
        for (int i = 1; i <= 16; ++i) {
            if (!r.remaining(1)) fail("JPEG: DHT counts truncated");
            counts[i] = r.byte();
            total += counts[i];
        }
        if (total > 256) fail("JPEG: DHT symbol count overflow (>256)");
        if (!r.remaining(total)) fail("JPEG: DHT symbols truncated");
        std::vector<uint8_t> symbols = r.bytes(total);
        std::vector<uint8_t> code_length(256, 0);
        int idx = 0;
        for (int len = 1; len <= 16; ++len) {
            for (int j = 0; j < counts[len]; ++j) {
                int sym = symbols[idx++];
                code_length[sym] = static_cast<uint8_t>(len);
            }
        }
        if (tc == 0) s.dc_code_length[th] = code_length;
        else s.ac_code_length[th] = code_length;
    }
    for (int id = 0; id < 4; ++id) {
        if (!s.dc_code_length[id].empty()) s.dc_table_h[id].build(s.dc_code_length[id]);
        if (!s.ac_code_length[id].empty()) s.ac_table_h[id].build(s.ac_code_length[id]);
    }
}

// ── 2D IDCT-II (ITU T.81) ─────────────────────────────────────
// raw: 64 zigzag coefficients (dequantized); out: 8x8 row-major pixels (0..255).
// Pixels are zero-centered (shifted by -128 before the forward DCT), so the
// IDCT output is added back to 128. α(0)=sqrt(1/2), α(u>0)=1, normalization 1/4.
static void idct(const int* raw, float* out) {
    static constexpr double pi = 3.14159265358979323846;
    static constexpr double SQRT_HALF = 0.7071067811865476;  // sqrt(1/2)
    static const std::vector<int> kPos = zigzag_positions();
    double coeff[8][8] = {};
    for (int r = 0; r < 8; ++r) {
        for (int c = 0; c < 8; ++c) coeff[r][c] = static_cast<double>(raw[kPos[r * 8 + c]]);
    }
    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 8; ++x) {
            double sum = 0.0;
            for (int u = 0; u < 8; ++u) {
                const double cu = (u == 0) ? SQRT_HALF : 1.0;
                double sum_j = 0.0;
                for (int v = 0; v < 8; ++v) {
                    const double cv = (v == 0) ? SQRT_HALF : 1.0;
                    sum_j += coeff[v][u] * cv * std::cos((2.0 * y + 1.0) * v * pi / 16.0);
                }
                sum += cu * std::cos((2.0 * x + 1.0) * u * pi / 16.0) * sum_j;
            }
            out[y * 8 + x] = static_cast<float>(0.25 * sum + 128.0);
        }
    }
}

// ── Decode one 8x8 block ────────────────────────────────────────
// Stores 64 zigzag coefficients into raw (raw[0] = DC). Throws ScanEnd if a
// marker appears (scan boundary) — caller catches and stops the scan.
static void decode_jpeg_block(JpegEntropyReader& r, const JpegHuffman& dc_tab,
                              const JpegHuffman& ac_tab, int prev_dc, int* raw) {
    // DC coefficient
    int dc_sym = dc_tab.decode(r);
    int dc_diff = 0;
    if (dc_sym > 0) {
        int bits = dc_sym;
        int extra = r.read(bits);
        dc_diff = (extra & (1 << (bits - 1))) ? extra : (extra - (1 << bits));
    }
    int dc = prev_dc + dc_diff;
    raw[0] = dc;

    // AC coefficients
    int pos = 1;
    while (pos < 64) {
        int symbol = ac_tab.decode(r);
        if (symbol == 0x00) break;                    // EOB
        if (symbol == 0xF0) {
            pos += 16; continue;
        }
        int run = symbol >> 4;
        int size = symbol & 0x0F;
        if (size == 0) fail("JPEG: invalid AC symbol " + std::to_string(symbol));
        pos += run;
        if (pos >= 64) break;
        int extra = r.read(size);
        int value = (extra & (1 << (size - 1))) ? extra : (extra - (1 << size));
        raw[pos] = value;
        pos += 1;
    }
}

// ── Segment parser ───────────────────────────────────────────────
struct JpegScanInfo {
    std::vector<JpegScanComponent> components;
    size_t entropy_offset = 0;
    size_t entropy_size = 0;
};

static JpegScanInfo jpeg_parse_segments(const uint8_t* data, size_t size, JpegState& s) {
    JpegScanInfo info;
    // find SOS
    size_t pos = 2;  // after SOI
    bool have_sof = false;
    bool have_sos = false;
    while (pos < size) {
        if (data[pos] != 0xFF) { pos++; continue; }
        if (pos + 1 >= size) break;
        uint8_t marker = data[pos + 1];
        if (marker == 0xD8 || marker == 0xD9 || (marker >= 0xD0 && marker <= 0xD7)) { pos += 2; continue; }
        if (marker == 0xC4) {  // DHT
            if (pos + 4 > size) fail("JPEG: truncated DHT");
            uint16_t len = (static_cast<uint16_t>(data[pos + 2]) << 8) | data[pos + 3];
            if (len < 2 || pos + 2 + len > size) fail("JPEG: truncated DHT");
            jpeg_parse_dht(data + pos + 4, len - 2, s);
            pos += 2 + len;
            continue;
        }
        if (marker == 0xDB) {  // DQT
            if (pos + 4 > size) fail("JPEG: truncated DQT");
            uint16_t len = (static_cast<uint16_t>(data[pos + 2]) << 8) | data[pos + 3];
            if (len < 2 || pos + 2 + len > size) fail("JPEG: truncated DQT");
            jpeg_parse_dqt(data + pos + 4, len - 2, s);
            pos += 2 + len;
            continue;
        }
        if (marker == 0xC0) {  // SOF0
            if (pos + 4 > size) fail("JPEG: truncated SOF0");
            uint16_t len = (static_cast<uint16_t>(data[pos + 2]) << 8) | data[pos + 3];
            if (len < 2 || pos + 2 + len > size) fail("JPEG: truncated SOF0");
            const uint8_t* body = data + pos + 4;
            size_t body_size = len - 2;
            Reader rr(body, body_size);
            uint8_t precision = rr.byte();
            if (precision != 8) fail("JPEG: unsupported 16-bit precision");
            s.height = rr.u16be();
            s.width = rr.u16be();
            uint8_t num_comp = rr.byte();
            if (num_comp < 1 || num_comp > 3) fail("JPEG: unsupported component count");
            s.components.clear();
            s.components.reserve(num_comp);
            for (int i = 0; i < num_comp; ++i) {
                JpegComponent c;
                c.id = rr.byte();
                uint8_t samp = rr.byte();
                c.h = (samp >> 4) & 0x0F;
                c.v = samp & 0x0F;
                c.quant = rr.byte();
                if (c.h < 1 || c.h > 4 || c.v < 1 || c.v > 4) fail("JPEG: bad sampling factor");
                if (c.quant > 3) fail("JPEG: bad quantization table id");
                s.components.push_back(c);
            }
            have_sof = true;
            pos += 2 + len;
            continue;
        }
        if (marker == 0xDA) {  // SOS
            if (pos + 4 > size) fail("JPEG: truncated SOS");
            uint16_t len = (static_cast<uint16_t>(data[pos + 2]) << 8) | data[pos + 3];
            if (len < 2 || pos + 2 + len > size) fail("JPEG: truncated SOS");
            const uint8_t* body = data + pos + 4;
            size_t body_size = len - 2;
            Reader rr(body, body_size);
            uint8_t num_components = rr.byte();
            if (num_components < 1 || num_components > 3) fail("JPEG: bad SOS component count");
            info.components.clear();
            info.components.reserve(num_components);
            for (int i = 0; i < num_components; ++i) {
                JpegScanComponent sc;
                int component_id = rr.byte();
                uint8_t hc = rr.byte();
                sc.dc_table = (hc >> 4) & 0x0F;
                sc.ac_table = hc & 0x0F;
                // Map the SOS component id to the SOF component vector index
                int idx = -1;
                for (int j = 0; j < (int)s.components.size(); ++j) {
                    if (s.components[j].id == component_id) { idx = j; break; }
                }
                if (idx < 0)
                    fail("JPEG: SOS component id " + std::to_string(component_id) + " not in SOF");
                sc.component_idx = idx;
                if (sc.dc_table > 3 || sc.ac_table > 3) fail("JPEG: bad SOS Huffman table id");
                info.components.push_back(sc);
            }
            rr.skip(3);  // Ss, Se, Al
            info.entropy_offset = pos + 2 + len;
            info.entropy_size = size - info.entropy_offset;
            have_sos = true;
            pos = info.entropy_offset;
            break;
        }
        // Skip other segments (APP0-15, COM, etc.) — they are length-delimited.
        if (pos + 2 + 2 > size) fail("JPEG: truncated segment length");
        uint16_t len = (static_cast<uint16_t>(data[pos + 2]) << 8) | data[pos + 3];
        if (len < 2 || pos + 2 + len > size) fail("JPEG: truncated segment");
        pos += 2 + len;
    }
    if (!have_sof) fail("JPEG: missing SOF0 segment");
    if (!have_sos) fail("JPEG: missing SOS segment");
    return info;
}

// ── Main decode ─────────────────────────────────────────────────
DecodedImage decode_jpeg_body(const uint8_t* data, size_t size) {
    if (size < 2) fail("JPEG: too short");
    if (!(data[0] == 0xFF && data[1] == 0xD8)) fail("JPEG: missing SOI marker");

    JpegState s;
    JpegScanInfo info = jpeg_parse_segments(data, size, s);

    // Validate scan components reference known components
    for (const auto& sc : info.components) {
        if (sc.component_idx < 0 || sc.component_idx >= (int)s.components.size())
            fail("JPEG: invalid scan component");
        if (s.components[sc.component_idx].quant < 0 || s.components[sc.component_idx].quant > 3)
            fail("JPEG: invalid quantization table id");
        if (s.quant[s.components[sc.component_idx].quant].empty())
            fail("JPEG: missing quantization table " + std::to_string(s.components[sc.component_idx].quant));
        if (s.quant[s.components[sc.component_idx].quant].size() != 64)
            fail("JPEG: bad quantization table size");
    }

    // Determine MCU geometry
    int max_h = 1, max_v = 1;
    for (const auto& c : s.components) {
        max_h = std::max(max_h, c.h);
        max_v = std::max(max_v, c.v);
    }
    int mcu_width = max_h * 8;
    int mcu_height = max_v * 8;
    int mcu_cols = (s.width + mcu_width - 1) / mcu_width;
    int mcu_rows = (s.height + mcu_height - 1) / mcu_height;

    // Allocate planes (Y at full resolution; Cb/Cr at component resolution)
    std::vector<std::vector<float>> planes(s.components.size());
    std::vector<int> plane_w(s.components.size(), 0), plane_h(s.components.size(), 0);
    for (size_t ci = 0; ci < s.components.size(); ++ci) {
        const auto& c = s.components[ci];
        plane_w[ci] = (s.width * c.h + max_h - 1) / max_h;
        plane_h[ci] = (s.height * c.v + max_v - 1) / max_v;
        planes[ci].assign((size_t)plane_w[ci] * plane_h[ci], 0.0f);
    }

    std::vector<int> prev_dc(s.components.size(), 0);

    // Decode the scan
    JpegEntropyReader r2(data + info.entropy_offset, info.entropy_size);
    try {
        for (int my = 0; my < mcu_rows; ++my) {
            for (int mx = 0; mx < mcu_cols; ++mx) {
                for (const auto& sc : info.components) {
                    int ci = sc.component_idx;
                    const auto& comp = s.components[ci];
                    const auto& dct = s.quant[comp.quant];
                    // MCU region in component-sample space
                    int samples_w = mcu_width * comp.h / max_h;
                    int samples_h = mcu_height * comp.v / max_v;
                    int origin_x = mx * samples_w;
                    int origin_y = my * samples_h;
                    int blocks_h = samples_w / 8;
                    int blocks_v = samples_h / 8;
                    for (int by = 0; by < blocks_v; ++by) {
                        for (int bx = 0; bx < blocks_h; ++bx) {
                            int raw[64] = {0};
                            decode_jpeg_block(r2, s.dc_table_h[sc.dc_table], s.ac_table_h[sc.ac_table], prev_dc[ci], raw);
                            // The DC was already added inside decode_jpeg_block (raw[0] =
                            // prev_dc + diff) — so the raw DC is the actual value.
                            prev_dc[ci] = raw[0];
                            int dequan[64] = {0};
                            for (int i = 0; i < 64; ++i) dequan[i] = raw[i] * dct[i];
                            float block[64] = {0};
                            idct(dequan, block);
                            for (int dy = 0; dy < 8; ++dy) {
                                int py = origin_y + by * 8 + dy;
                                if (py < 0 || py >= plane_h[ci]) continue;
                                for (int dx = 0; dx < 8; ++dx) {
                                    int px = origin_x + bx * 8 + dx;
                                    if (px < 0 || px >= plane_w[ci]) continue;
                                    planes[ci][py * plane_w[ci] + px] = block[dy * 8 + dx];
                                }
                            }
                        }
                    }
                }
            }
        }
    } catch (const JpegEntropyReader::ScanEnd&) {
        // Marker reached — scan ended cleanly
    }

    // Identify Y (and Cb/Cr) components by position (SOS order)
    int y_idx = -1, cb_idx = -1, cr_idx = -1;
    if (info.components.size() == 3) {
        y_idx = info.components[0].component_idx;
        cb_idx = info.components[1].component_idx;
        cr_idx = info.components[2].component_idx;
    } else if (info.components.size() == 1) {
        y_idx = info.components[0].component_idx;
    } else {
        fail("JPEG: unsupported component count " + std::to_string(info.components.size()));
    }

    DecodedImage out;
    out.width = s.width;
    out.height = s.height;
    out.rgb.assign((size_t)s.width * s.height * 3, 0);

    const float* y_plane = planes[y_idx].data();
    int y_w = plane_w[y_idx], y_h = plane_h[y_idx];
    const float* cb_plane = cb_idx >= 0 ? planes[cb_idx].data() : nullptr;
    int cb_w = cb_idx >= 0 ? plane_w[cb_idx] : 0;
    int cb_h = cb_idx >= 0 ? plane_h[cb_idx] : 0;
    const float* cr_plane = cr_idx >= 0 ? planes[cr_idx].data() : nullptr;
    int cr_w = cr_idx >= 0 ? plane_w[cr_idx] : 0;
    int cr_h = cr_idx >= 0 ? plane_h[cr_idx] : 0;

    for (int y = 0; y < s.height; ++y) {
        for (int x = 0; x < s.width; ++x) {
            float Y = (y < y_h && x < y_w) ? y_plane[y * y_w + x] : 0.0f;
            float Cb = 128.0f, Cr = 128.0f;
            if (cb_idx >= 0) {
                int sx = (x * cb_w) / s.width;
                int sy = (y * cb_h) / s.height;
                if (sx < 0) sx = 0; if (sx >= cb_w) sx = cb_w - 1;
                if (sy < 0) sy = 0; if (sy >= cb_h) sy = cb_h - 1;
                Cb = cb_plane[sy * cb_w + sx];
            }
            if (cr_idx >= 0) {
                int sx = (x * cr_w) / s.width;
                int sy = (y * cr_h) / s.height;
                if (sx < 0) sx = 0; if (sx >= cr_w) sx = cr_w - 1;
                if (sy < 0) sy = 0; if (sy >= cr_h) sy = cr_h - 1;
                Cr = cr_plane[sy * cr_w + sx];
            }
            float R = Y + 1.402f * (Cr - 128.0f);
            float G = Y - 0.344136f * (Cb - 128.0f) - 0.714136f * (Cr - 128.0f);
            float B = Y + 1.772f * (Cb - 128.0f);
            out.rgb[(y * s.width + x) * 3 + 0] = static_cast<uint8_t>(std::clamp(R, 0.0f, 255.0f));
            out.rgb[(y * s.width + x) * 3 + 1] = static_cast<uint8_t>(std::clamp(G, 0.0f, 255.0f));
            out.rgb[(y * s.width + x) * 3 + 2] = static_cast<uint8_t>(std::clamp(B, 0.0f, 255.0f));
        }
    }
    return out;
}

// ── Public API ──────────────────────────────────────────────────

}  // namespace

DecodedImage decode_png(const uint8_t* data, size_t size) {
    return decode_png_body(data, size);
}

DecodedImage decode_jpeg(const uint8_t* data, size_t size) {
    return decode_jpeg_body(data, size);
}

DecodedImage decode_image(const uint8_t* data, size_t size) {
    if (size >= 8 && std::memcmp(data, kPngSig, 8) == 0) return decode_png(data, size);
    if (size >= 2 && data[0] == 0xFF && data[1] == 0xD8) return decode_jpeg(data, size);
    throw std::runtime_error("image decode: unsupported magic bytes (not PNG or JPEG)");
}

DecodedImage decode_image_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f.is_open()) throw std::runtime_error("image decode: cannot open file: " + path);
    size_t size = (size_t)f.tellg();
    f.seekg(0);
    std::vector<uint8_t> data(size);
    if (size > 0 && !f.read(reinterpret_cast<char*>(data.data()), size))
        throw std::runtime_error("image decode: cannot read file: " + path);
    return decode_image(data.data(), data.size());
}

}  // namespace tekom
