/**
 * @brief Hand-rolled PDF decode — page text + embedded images, zero deps.
 * (Header: include/tekom/vision/pdf_decode.h — see it for the scope and the
 * explicit limitations.)
 *
 * Strategy: xref table or xref stream -> object offsets -> recursive-descent
 * object parser -> page tree walk -> per-page content-stream parse.
 */

#include "tekom/vision/pdf_decode.h"
#include "tekom/vision/image_decode.h"
#include "tekom/util/inflate.h"
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <sstream>

namespace tekom {
namespace {

[[noreturn]] void fail(const std::string& what) {
    throw std::runtime_error("pdf decode: " + what);
}

// ────────── value model ──────────
struct Value {
    enum Type { Null, Bool, Number, Name, String, Array, Dict, Reference, Stream };
    Type type = Null;
    bool b = false;                                       // Bool
    double number = 0.0;                                   // Number
    std::string name;                                      // Name (no leading '/')
    std::string raw;                                        // String (byte-wise); Stream → raw bytes
    std::vector<Value> array;                              // Array
    std::vector<std::pair<std::string, Value>> dict;       // Dict; Stream → this + raw bytes
    long obj = 0, gen = 0;                                 // Reference
};

static Value make_value(Value::Type t) {
    Value v;
    v.type = t;
    return v;
}

const Value* dict_get(const Value& v, const std::string& key) {
    if (v.type != Value::Dict && v.type != Value::Stream) return nullptr;
    for (const auto& kv : v.dict)
        if (kv.first == key) return &kv.second;
    return nullptr;
}

// ────────── PDF parser ──────────
class PdfParser {
public:
    PdfParser(const uint8_t* data, size_t sz) : p_(data), size_(sz) {}

    // Step 1: parse the xref division. Returns the object-offset map and the
    // trailer dict (owning the /Root reference for the page tree).
    struct XrefResult {
        std::map<long, size_t> object_offset;   // obj number → file offset
        std::shared_ptr<Value> trailer;         // trailer dict
    };
    XrefResult parse_xref() {
        // Find the LAST "startxref" (start of the trailer section).
        std::string bytes(reinterpret_cast<const char*>(p_), size_);
        size_t pos = bytes.rfind("startxref");
        if (pos == std::string::npos) fail("missing 'startxref' in file");
        size_t q = pos + std::string("startxref").size();
        while (q < size_ && bytes[q] <= ' ') ++q;
        size_t nb_start = q;
        long startxref_offset = 0;
        bool any = false;
        while (q < size_ && bytes[q] >= '0' && bytes[q] <= '9') {
            startxref_offset = startxref_offset * 10 + (bytes[q] - '0'); any = true; ++q;
        }
        if (!any) fail("malformed 'startxref' offset");
        (void)nb_start;
        if (startxref_offset < 0 || static_cast<size_t>(startxref_offset) >= size_)
            fail("startxref offset out of range");

        std::string lookahead(reinterpret_cast<const char*>(p_ + static_cast<size_t>(startxref_offset)),
                             std::min<size_t>(size_ - static_cast<size_t>(startxref_offset), 4));
        bool is_table = (lookahead == "xref");

        XrefResult out;
        if (is_table) {
            parse_xref_table(static_cast<size_t>(startxref_offset), out.object_offset, out.trailer);
        } else {
            parse_xref_stream(static_cast<size_t>(startxref_offset), out.object_offset, out.trailer);
        }
        if (out.object_offset.empty()) fail("xref produced no object offsets");
        xref_offset_ = out.object_offset;
        return out;
    }

    size_t pos = 0;
    std::map<long, size_t> xref_offset_;  // public so the page walk can resolve

    std::shared_ptr<Value> parse_object(long obj_num) {
        auto cached = cache_.find(obj_num);
        if (cached != cache_.end()) return cached->second;
        auto it = xref_offset_.find(obj_num);
        if (it == xref_offset_.end()) fail("object " + std::to_string(obj_num) + " not in xref");
        auto sp = parse_object_at(obj_num, it->second);
        cache_[obj_num] = sp;
        return sp;
    }

    std::shared_ptr<Value> fetch(const Value& v) {
        if (v.type != Value::Reference) return std::make_shared<Value>(v);
        return parse_object(v.obj);
    }

private:
    // Public-for-walk helpers
    const uint8_t* p_;
    size_t size_;

    // ── shared primitives ──
    void skip_ws_comments() {
        for (;;) {
            while (pos < size_ && (p_[pos] <= ' ' || p_[pos] == 0x7F)) ++pos;
            if (pos < size_ && p_[pos] == '%') {
                while (pos < size_ && p_[pos] != '\n') ++pos;
                continue;
            }
            return;
        }
    }

    bool is_delim(uint8_t c) const {
        return c == '(' || c == ')' || c == '<' || c == '>' || c == '[' || c == ']' || c == '{' || c == '}' ||
               c == '/' || c == '%' || c == '\r' || c == '\n' || c == '\t' || c == ' ' || c == 0x7F;
    }

    std::string parse_word() {
        skip_ws_comments();
        if (pos >= size_) fail("unexpected end of data");
        size_t start = pos;
        while (pos < size_ && !is_delim(p_[pos])) ++pos;
        return std::string(reinterpret_cast<const char*>(p_ + start), pos - start);
    }

    bool hex_digit(uint8_t c) const {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
    }
    uint8_t hexval(uint8_t c) const {
        if (c >= '0' && c <= '9') return static_cast<uint8_t>(c - '0');
        if (c >= 'a' && c <= 'f') return static_cast<uint8_t>(c - 'a' + 10);
        if (c >= 'A' && c <= 'F') return static_cast<uint8_t>(c - 'A' + 10);
        return 0;
    }

    long parse_long() {
        skip_ws_comments();
        size_t start = pos;
        bool neg = false;
        if (pos < size_ && p_[pos] == '-') { neg = true; ++pos; }
        else if (pos < size_ && p_[pos] == '+') ++pos;
        uint64_t v = 0;
        bool any = false;
        if (pos + 1 < size_ && p_[pos] == '0' && (p_[pos + 1] == 'x' || p_[pos + 1] == 'X')) {
            pos += 2;
            while (pos < size_ && hex_digit(p_[pos])) { v = v * 16 + hexval(p_[pos]); any = true; ++pos; }
        } else {
            while (pos < size_ && p_[pos] >= '0' && p_[pos] <= '9') { v = v * 10 + (p_[pos] - '0'); any = true; ++pos; }
        }
        (void)start;
        if (!any) fail("expected number");
        return neg ? -static_cast<long>(v) : static_cast<long>(v);
    }

    double parse_number() {
        skip_ws_comments();
        if (pos + 1 < size_ && p_[pos] == '0' && (p_[pos + 1] == 'x' || p_[pos + 1] == 'X')) {
            pos += 2;
            uint64_t v = 0;
            bool any = false;
            while (pos < size_ && hex_digit(p_[pos])) { v = v * 16 + hexval(p_[pos]); any = true; ++pos; }
            if (!any) fail("empty hex number");
            return static_cast<double>(v);
        }
        bool neg = false;
        if (pos < size_ && p_[pos] == '-') { neg = true; ++pos; }
        else if (pos < size_ && p_[pos] == '+') ++pos;
        bool any = false, seen_dot = false;
        uint64_t ip = 0;
        double frac = 0.0, scale = 1.0;
        while (pos < size_) {
            uint8_t c = p_[pos];
            if (c >= '0' && c <= '9') {
                if (!seen_dot) { ip = ip * 10 + (c - '0'); any = true; }
                else { frac = frac * 10.0 + (c - '0'); scale *= 10.0; any = true; }
                ++pos;
                continue;
            }
            if (c == '.' && !seen_dot) { seen_dot = true; ++pos; continue; }
            break;
        }
        if (!any) fail("expected number");
        double out = static_cast<double>(ip) + (seen_dot ? frac / scale : 0.0);
        return neg ? -out : out;
    }

    std::string parse_string() {
        skip_ws_comments();
        if (pos >= size_) fail("unexpected end of data");
        char c = static_cast<char>(p_[pos]);
        if (c == '(') {
            ++pos;
            std::string s;
            int depth = 1;
            while (pos < size_ && depth > 0) {
                uint8_t ch = p_[pos++];
                if (ch == '\\') {
                    if (pos >= size_) fail("truncated literal string escape");
                    uint8_t e = p_[pos++];
                    if (e >= '0' && e <= '7') {
                        int v = e - '0', n = 1;
                        while (n < 3 && pos < size_ && p_[pos] >= '0' && p_[pos] <= '7') {
                            v = v * 8 + (p_[pos] - '0'); ++pos; ++n;
                        }
                        s.push_back(static_cast<char>(v & 0xFF));
                    } else if (e == 'n') s.push_back('\n');
                    else if (e == 'r') s.push_back('\r');
                    else if (e == 't') s.push_back('\t');
                    else if (e == 'b') s.push_back('\b');
                    else if (e == 'f') s.push_back('\f');
                    else s.push_back(static_cast<char>(e));
                } else if (ch == '(') ++depth;
                else if (ch == ')') --depth;
                else s.push_back(static_cast<char>(ch));
            }
            if (depth != 0) fail("unterminated literal string");
            return s;
        }
        if (c == '<') {
            ++pos;
            std::string hex;
            while (pos < size_ && p_[pos] != '>') {
                uint8_t ch = p_[pos++];
                if (hex_digit(ch)) hex.push_back(static_cast<char>(ch));
            }
            if (pos >= size_) fail("unterminated hex string");
            ++pos;  // consume '>'
            if (hex.size() % 2 == 1) hex.push_back('0');
            std::string s;
            for (size_t i = 0; i < hex.size(); i += 2)
                s.push_back(static_cast<char>((hexval(static_cast<uint8_t>(hex[i])) << 4) | hexval(static_cast<uint8_t>(hex[i + 1]))));
            return s;
        }
        fail("expected string");
    }

    std::string parse_name() {
        skip_ws_comments();
        if (pos >= size_ || p_[pos] != '/') fail("expected name");
        ++pos;
        size_t start = pos;
        while (pos < size_ && !is_delim(p_[pos])) {
            if (p_[pos] == '#' && pos + 2 < size_ && hex_digit(p_[pos + 1]) && hex_digit(p_[pos + 2])) {
                // keep raw; decoded later
                pos += 3;
                continue;
            }
            ++pos;
        }
        std::string name(reinterpret_cast<const char*>(p_ + start), pos - start);
        // decode #XX sequences (we kept raw bytes; the '#'+2hex chars were skipped —
        // store the decoded byte for simplicity)
        std::string out;
        for (size_t i = 0; i < name.size(); ++i) {
            if (name[i] == '#' && i + 2 < name.size() && hex_digit(static_cast<uint8_t>(name[i + 1])) && hex_digit(static_cast<uint8_t>(name[i + 2]))) {
                out.push_back(static_cast<char>(hexval(static_cast<uint8_t>(name[i + 1])) * 16 + hexval(static_cast<uint8_t>(name[i + 2]))));
                i += 2;
            } else {
                out.push_back(name[i]);
            }
        }
        return out;
    }

    Value parse_value(int depth) {
        if (depth > 100) fail("object too deeply nested");
        skip_ws_comments();
        if (pos >= size_) fail("unexpected end of data");
        char c = static_cast<char>(p_[pos]);
        if (c == '[') return parse_array(depth);
        if (c == '<' && pos + 1 < size_ && p_[pos + 1] == '<') return parse_dict(depth);
        if (c == '(' || (c == '<' && pos + 1 < size_ && p_[pos + 1] != '<')) {
            Value v = make_value(Value::String);
            v.raw = parse_string();
            return v;
        }
        if (c == '/') {
            Value v = make_value(Value::Name);
            v.name = parse_name();
            return v;
        }
        if (c == '-' || c == '+' || (c >= '0' && c <= '9') || c == '.') {
            size_t save = pos;
            long obj;
            try { obj = parse_long(); } catch (const std::runtime_error&) {
                pos = save;
                Value v = make_value(Value::Number);
                v.number = parse_number();
                return v;
            }
            skip_ws_comments();
            size_t save2 = pos;
            long gen;
            try { gen = parse_long(); } catch (const std::runtime_error&) {
                pos = save;
                Value v = make_value(Value::Number);
                v.number = parse_number();
                return v;
            }
            skip_ws_comments();
            if (pos < size_ && p_[pos] == 'R') {
                ++pos;
                Value ref = make_value(Value::Reference);
                ref.obj = obj;
                ref.gen = gen;
                return ref;
            }
            pos = save;
            Value v = make_value(Value::Number);
            v.number = parse_number();
            return v;
        }
        std::string word = parse_word();
        if (word == "true") { Value v = make_value(Value::Bool); v.b = true; return v; }
        if (word == "false") { Value v = make_value(Value::Bool); v.b = false; return v; }
        if (word == "null") return make_value(Value::Null);
        fail("unrecognized token '" + word + "'");
    }

    Value parse_array(int depth) {
        Value v = make_value(Value::Array);
        ++pos;  // consume '['
        for (;;) {
            skip_ws_comments();
            if (pos >= size_) fail("array unterminated");
            if (p_[pos] == ']') { ++pos; break; }
            v.array.push_back(parse_value(depth + 1));
        }
        return v;
    }

    Value parse_dict(int depth) {
        if (pos + 1 >= size_ || p_[pos] != '<' || p_[pos + 1] != '<') fail("expected '<<'");
        Value v = make_value(Value::Dict);
        pos += 2;
        for (;;) {
            skip_ws_comments();
            if (pos >= size_) fail("dict unterminated");
            if (pos + 1 < size_ && p_[pos] == '>' && p_[pos + 1] == '>') { pos += 2; break; }
            if (p_[pos] != '/') fail("expected name key in dict");
            std::string key = parse_name();
            v.dict.push_back({key, parse_value(depth + 1)});
        }
        return v;
    }

    std::shared_ptr<Value> parse_object_at(long obj_num, size_t offset) {
        pos = offset;
        long n = parse_long();
        long g = parse_long();
        skip_ws_comments();
        std::string w = parse_word();
        if (w != "obj") fail("expected 'obj' for object " + std::to_string(n) + " (found '" + w + "')");
        Value v = parse_value(0);
        if (v.type == Value::Dict) {
            // Possibly a stream object — check for 'stream' marker.
            skip_ws_comments();
            if (pos + 6 <= size_ && std::string(reinterpret_cast<const char*>(p_ + pos), 6) == "stream") {
                pos += 6;
                // Skip exactly one CRLF/LF/CR after 'stream'.
                if (pos + 1 < size_ && p_[pos] == '\r' && p_[pos + 1] == '\n') pos += 2;
                else if (pos < size_ && (p_[pos] == '\r' || p_[pos] == '\n')) pos += 1;
                const Value* len_v = dict_get(v, "Length");
                if (!len_v || len_v->type != Value::Number) fail("stream object missing /Length");
                size_t length = static_cast<size_t>(len_v->number);
                if (pos + length > size_) fail("stream data truncated (need " + std::to_string(length) + " bytes)");
                v.type = Value::Stream;
                v.raw.assign(reinterpret_cast<const char*>(p_ + pos), length);
                pos += length;
                skip_ws_comments();
                std::string e = parse_word();
                if (e != "endstream") fail("expected 'endstream' for object " + std::to_string(obj_num));
                skip_ws_comments();
                std::string e2 = parse_word();
                if (e2 != "endobj") fail("expected 'endobj' for object " + std::to_string(obj_num));
            } else {
                std::string e = parse_word();
                if (e != "endobj") fail("expected 'endobj' for object " + std::to_string(obj_num) + " (found '" + e + "')");
            }
        } else {
            std::string e = parse_word();
            if (e != "endobj") fail("expected 'endobj' for object " + std::to_string(obj_num) + " (found '" + e + "')");
        }
        (void)g;
        return std::make_shared<Value>(std::move(v));
    }

    // ── xref table ──
    void parse_xref_table(size_t start, std::map<long, size_t>& out_off,
                          std::shared_ptr<Value>& out_trailer) {
        pos = start;
        skip_ws_comments();
        if (size_ - pos < 4 || std::string(reinterpret_cast<const char*>(p_ + pos), 4) != "xref")
            fail("expected 'xref' at startxref offset");
        pos += 4;
        skip_ws_comments();
        for (;;) {
            skip_ws_comments();
            if (pos >= size_) fail("xref table truncated");
            // 'trailer' keyword
            if (pos + 7 <= size_ && std::string(reinterpret_cast<const char*>(p_ + pos), 7) == "trailer")
                break;
            // Otherwise: "<start> <count>"
            long start_num = parse_long();
            skip_ws_comments();
            long count = parse_long();
            if (count < 0 || count > 10'000'000L) fail("xref subsection count out of range");
            for (long i = 0; i < count; ++i) {
                skip_ws_comments();
                if (size_ - pos < 10) fail("xref entry truncated");
                uint32_t offset = 0;
                for (int k = 0; k < 10; ++k) {
                    if (p_[pos] < '0' || p_[pos] > '9') fail("xref offset not digits");
                    offset = offset * 10 + (p_[pos] - '0');
                    ++pos;
                }
                skip_ws_comments();
                if (size_ - pos < 5) fail("xref entry truncated (gen)");
                uint32_t gen = 0;
                for (int k = 0; k < 5; ++k) {
                    if (p_[pos] < '0' || p_[pos] > '9') fail("xref gen not digits");
                    gen = gen * 10 + (p_[pos] - '0');
                    ++pos;
                }
                skip_ws_comments();
                if (size_ - pos < 1) fail("xref entry truncated (type)");
                uint8_t type = p_[pos++];
                skip_ws_comments();
                if (type == 'n' && start_num + i > 0) out_off[start_num + i] = offset;
                (void)gen;
            }
        }
        // Parse the trailer dict inline
        skip_ws_comments();
        if (size_ - pos < 7 || std::string(reinterpret_cast<const char*>(p_ + pos), 7) != "trailer")
            fail("missing 'trailer' in xref table");
        pos += 7;
        skip_ws_comments();
        if (pos + 1 >= size_ || p_[pos] != '<' || p_[pos + 1] != '<') fail("expected '<<' trailer dict");
        out_trailer = std::make_shared<Value>(parse_dict(0));
    }

    // ── xref stream ──
    void parse_xref_stream(size_t start, std::map<long, size_t>& out_off,
                            std::shared_ptr<Value>& out_trailer) {
        auto xref_obj = parse_object_at(-1, start);  // obj number ignored
        const Value* xref = xref_obj.get();
        if (xref->type != Value::Stream) fail("expected xref stream object");
        const Value* w_v = dict_get(*xref, "W");
        const Value* index_v = dict_get(*xref, "Index");
        const Value* root_v = dict_get(*xref, "Root");
        if (!w_v || !index_v || !root_v) fail("xref stream missing /W, /Index or /Root");
        if (w_v->type != Value::Array || w_v->array.size() != 3) fail("xref stream /W must be 3 numbers");
        int w1 = static_cast<int>(w_v->array[0].number);
        int w2 = static_cast<int>(w_v->array[1].number);
        int w3 = static_cast<int>(w_v->array[2].number);
        if (w1 < 0 || w2 < 0 || w3 < 0 || w1 + w2 + w3 > 16) fail("xref stream /W out of range");
        if (index_v->type != Value::Array || index_v->array.size() < 2 || index_v->array.size() % 2 != 0)
            fail("xref stream /Index must be an even-length array");
        std::vector<uint8_t> raw = decode_stream_bytes(*xref);
        size_t off = 0;
        for (size_t i = 0; i + 1 < index_v->array.size(); i += 2) {
            long start_num = static_cast<long>(index_v->array[i].number);
            long count = static_cast<long>(index_v->array[i + 1].number);
            for (long j = 0; j < count; ++j) {
                long obj_num = start_num + j;
                size_t needed = static_cast<size_t>(w1 + w2 + w3);
                if (off + needed > raw.size()) fail("xref stream data truncated");
                uint32_t offset_v = 0;
                for (int k = 0; k < w1; ++k) offset_v = (offset_v << 8) | raw[off++];
                for (int k = 0; k < w2; ++k) off++;   // generation — unused
                for (int k = 0; k < w3; ++k) { uint8_t flag_v = raw[off++];
                    if (flag_v == 0 && obj_num > 0) out_off[obj_num] = offset_v; }
            }
        }
        // The trailer for an xref stream is the xref stream object itself.
        out_trailer = xref_obj;
    }

    std::vector<uint8_t> decode_stream_bytes(const Value& xref) {
        const Value* filter_v = dict_get(xref, "Filter");
        if (!filter_v) {
            return std::vector<uint8_t>(xref.raw.begin(), xref.raw.end());
        }
        std::string filter = name_value(*filter_v);
        if (filter == "FlateDecode") {
            return tekom::util::inflate_zlib(
                reinterpret_cast<const uint8_t*>(xref.raw.data()), xref.raw.size());
        }
        fail("unsupported xref stream filter '" + filter + "'");
    }

    std::string name_value(const Value& v) {
        if (v.type == Value::Name) return v.name;
        if (v.type == Value::Array && v.array.size() == 1) return name_value(v.array[0]);
        if (v.type == Value::Array) fail("multi-filter xref stream unsupported");
        fail("unexpected filter value");
    }

    std::map<long, std::shared_ptr<Value>> cache_;
};



// Forward declaration — used by parse_page (defined below).
std::pair<std::string, std::vector<std::string>> parse_content_stream(const uint8_t* data, size_t size);

// ────────── stream decode (free) ──────────
// Decodes an image/page-content stream's raw bytes (FlateDecode → inflate,
// DCTDecode → pass the embedded JPEG through untouched).
std::vector<uint8_t> decode_stream_bytes(const Value& stream_v) {
    const Value* filter_v = dict_get(stream_v, "Filter");
    if (!filter_v) {
        return std::vector<uint8_t>(stream_v.raw.begin(), stream_v.raw.end());
    }
    // Single name, or single-element array of names.
    std::string filter;
    if (filter_v->type == Value::Name) filter = filter_v->name;
    else if (filter_v->type == Value::Array && filter_v->array.size() == 1 && filter_v->array[0].type == Value::Name)
        filter = filter_v->array[0].name;
    else fail("unsupported filter value");
    if (filter == "FlateDecode") {
        return tekom::util::inflate_zlib(
            reinterpret_cast<const uint8_t*>(stream_v.raw.data()), stream_v.raw.size());
    }
    if (filter == "DCTDecode") {
        // The raw stream IS the embedded JPEG — pass it through untouched.
        return std::vector<uint8_t>(stream_v.raw.begin(), stream_v.raw.end());
    }
    fail("unsupported filter '" + filter + "' (only FlateDecode and DCTDecode)");
}

// ────────── page tree walk ──────────
std::vector<std::shared_ptr<Value>> walk_page_tree(PdfParser& parser, const Value& page_tree, int depth) {
    if (depth > 100) fail("page tree too deep");
    auto p = parser.fetch(page_tree);
    if (!p || (p->type != Value::Dict && p->type != Value::Stream)) fail("pages object is not a dictionary");
    const Value* kids = dict_get(*p, "Kids");
    if (!kids || kids->type != Value::Array) fail("pages object missing /Kids");
    std::vector<std::shared_ptr<Value>> out;
    for (const auto& kid : kids->array) {
        auto kp = parser.fetch(kid);
        if (!kp || (kp->type != Value::Dict && kp->type != Value::Stream)) fail("pages /Kids entry is not a dictionary");
        const Value* type_v = dict_get(*kp, "Type");
        if (type_v && type_v->type == Value::Name && type_v->name == "Pages") {
            auto inner = walk_page_tree(parser, *kp, depth + 1);
            out.insert(out.end(), inner.begin(), inner.end());
        } else {
            out.push_back(kp);
        }
    }
    return out;
}

// ────────── page parse ──────────
struct PdfPageBuild {
    int page_number = 0;
    std::string text;
    std::vector<std::string> image_names;
    std::vector<std::shared_ptr<Value>> images;  // decoded image objects (drawn)
    int width = 0, height = 0;
};

PdfPageBuild parse_page(PdfParser& parser, std::shared_ptr<Value> page, int page_number) {
    if (!page || (page->type != Value::Dict && page->type != Value::Stream))
        fail("page object is not a dictionary");

    // MediaBox: [x1 y1 x2 y2]
    int width = 0, height = 0;
    const Value* media = dict_get(*page, "MediaBox");
    if (media && media->type == Value::Array && media->array.size() == 4) {
        auto num = [&](size_t i) -> double {
            if (media->array[i].type != Value::Number) fail("MediaBox entry is not a number");
            return media->array[i].number;
        };
        width = static_cast<int>(num(2) - num(0));
        height = static_cast<int>(num(3) - num(1));
    }

    // Resources → /XObject dict (image name → image object)
    std::map<std::string, std::shared_ptr<Value>> images;
    const Value* resources = dict_get(*page, "Resources");
    if (resources) {
        auto rp = parser.fetch(*resources);
        if (rp && (rp->type == Value::Dict || rp->type == Value::Stream)) {
            const Value* xobj = dict_get(*rp, "XObject");
            if (xobj) {
                auto xp = parser.fetch(*xobj);
                if (xp && (xp->type == Value::Dict || xp->type == Value::Stream)) {
                    for (const auto& kv : xp->dict) {
                        auto img = parser.fetch(kv.second);
                        if (!img) continue;
                        if (img->type != Value::Dict && img->type != Value::Stream) continue;
                        const Value* subtype = dict_get(*img, "Subtype");
                        if (subtype && subtype->type == Value::Name && subtype->name == "Image") {
                            images[kv.first] = img;
                        }
                        // Non-image Form XObjects: skipped (out of scope).
                    }
                }
            }
        }
    }

    // Contents → text + Do image uses
    std::string text;
    std::vector<std::string> image_names_drawn;
    const Value* contents_v = dict_get(*page, "Contents");
    if (contents_v) {
        std::vector<std::shared_ptr<Value>> content_streams;
        if (contents_v->type == Value::Array) {
            for (const auto& c : contents_v->array) {
                auto sp = parser.fetch(c);
                if (!sp || sp->type != Value::Stream) fail("/Contents entry is not a stream");
                content_streams.push_back(sp);
            }
        } else {
            auto sp = parser.fetch(*contents_v);
            if (!sp || sp->type != Value::Stream) fail("/Contents is not a stream");
            content_streams.push_back(sp);
        }
        for (const auto& cs : content_streams) {
            auto raw = decode_stream_bytes(*cs);
            auto [t, names] = parse_content_stream(raw.data(), raw.size());
            if (!text.empty() && !t.empty() && text.back() != '\n') text += '\n';
            text += t;
            image_names_drawn.insert(image_names_drawn.end(), names.begin(), names.end());
        }
    }

    // Decode images actually drawn via Do.
    std::vector<std::shared_ptr<Value>> drawn;
    for (const auto& name : image_names_drawn) {
        auto it = images.find(name);
        if (it == images.end()) continue;  // unknown xobject name — skip
        drawn.push_back(it->second);
    }

    return {page_number, text, image_names_drawn, drawn, width, height};
}

// ────────── image xobject decode ──────────
DecodedImage build_decoded_image(const uint8_t* raw, int w, int h, int n_components, bool cmyk) {
    DecodedImage out;
    out.width = w;
    out.height = h;
    out.rgb.assign(static_cast<size_t>(w) * static_cast<size_t>(h) * 3, 0);
    if (n_components == 1) {
        for (size_t i = 0; i < static_cast<size_t>(w) * static_cast<size_t>(h); ++i) {
            uint8_t v = raw[i];
            out.rgb[i * 3 + 0] = v;
            out.rgb[i * 3 + 1] = v;
            out.rgb[i * 3 + 2] = v;
        }
    } else if (n_components == 3) {
        for (size_t i = 0; i < static_cast<size_t>(w) * static_cast<size_t>(h); ++i) {
            out.rgb[i * 3 + 0] = raw[i * 3 + 0];
            out.rgb[i * 3 + 1] = raw[i * 3 + 1];
            out.rgb[i * 3 + 2] = raw[i * 3 + 2];
        }
    } else if (n_components == 4 && cmyk) {
        for (size_t i = 0; i < static_cast<size_t>(w) * static_cast<size_t>(h); ++i) {
            double c = raw[i * 4 + 0] / 255.0;
            double m = raw[i * 4 + 1] / 255.0;
            double y = raw[i * 4 + 2] / 255.0;
            double k = raw[i * 4 + 3] / 255.0;
            int r = static_cast<int>(std::clamp(255.0 * (1.0 - std::min(1.0, c + k)), 0.0, 255.0));
            int g = static_cast<int>(std::clamp(255.0 * (1.0 - std::min(1.0, m + k)), 0.0, 255.0));
            int b = static_cast<int>(std::clamp(255.0 * (1.0 - std::min(1.0, y + k)), 0.0, 255.0));
            out.rgb[i * 3 + 0] = static_cast<uint8_t>(r);
            out.rgb[i * 3 + 1] = static_cast<uint8_t>(g);
            out.rgb[i * 3 + 2] = static_cast<uint8_t>(b);
        }
    } else {
        fail("unsupported component count " + std::to_string(n_components));
    }
    return out;
}

DecodedImage decode_image_xobject(PdfParser& parser, const Value& img) {
    auto imgp = parser.fetch(img);
    if (!imgp || (imgp->type != Value::Dict && imgp->type != Value::Stream))
        fail("image object is not a dictionary");
    const Value* subtype = dict_get(*imgp, "Subtype");
    if (!subtype || subtype->type != Value::Name || subtype->name != "Image")
        fail("image object is not /Subtype /Image");
    const Value* width_v = dict_get(*imgp, "Width");
    const Value* height_v = dict_get(*imgp, "Height");
    const Value* filter_v = dict_get(*imgp, "Filter");
    const Value* cs_v = dict_get(*imgp, "ColorSpace");
    const Value* bits_v = dict_get(*imgp, "BitsPerComponent");
    if (!width_v || !height_v || !filter_v || !cs_v)
        fail("image object missing /Width, /Height, /Filter or /ColorSpace");
    if (bits_v && (bits_v->type != Value::Number || bits_v->number != 8))
        fail("image object must have /BitsPerComponent 8");
    int img_w = static_cast<int>(width_v->number);
    int img_h = static_cast<int>(height_v->number);
    if (img_w <= 0 || img_h <= 0) fail("image object has nonpositive size");

    // ColorSpace
    std::string cs_name;
    if (cs_v->type == Value::Name) cs_name = cs_v->name;
    else fail("unsupported color space value (only device colors)");
    int n_components;
    if (cs_name == "DeviceRGB") n_components = 3;
    else if (cs_name == "DeviceGray") n_components = 1;
    else if (cs_name == "DeviceCMYK") n_components = 4;
    else fail("unsupported color space /" + cs_name + " (only DeviceRGB/DeviceGray/DeviceCMYK)");

    // Filter
    std::string filter_name;
    if (filter_v->type == Value::Name) {
        filter_name = filter_v->name;
    } else if (filter_v->type == Value::Array && filter_v->array.size() == 1 && filter_v->array[0].type == Value::Name) {
        filter_name = filter_v->array[0].name;
    } else {
        fail("unsupported filter value");
    }

    if (filter_name == "DCTDecode") {
        // The raw stream IS the embedded JPEG — hand it to the Track-1 decoder.
        if (imgp->raw.size() < 2) fail("image stream data truncated");
        return tekom::decode_jpeg(
            reinterpret_cast<const uint8_t*>(imgp->raw.data()), imgp->raw.size());
    }

    if (filter_name == "FlateDecode") {
        // No /Predictor — raw samples only (PNG-style predictors are rejected).
        const Value* dps = dict_get(*imgp, "DecodeParms");
        if (dps && dps->type == Value::Dict) {
            const Value* pred = dict_get(*dps, "Predictor");
            if (pred && pred->type == Value::Number && pred->number != 1)
                fail("unsupported FlateDecode predictor (only raw samples)");
        }
        auto raw = decode_stream_bytes(*imgp);
        size_t expected = static_cast<size_t>(img_w) * static_cast<size_t>(img_h) * static_cast<size_t>(n_components);
        if (raw.size() < expected)
            fail("FlateDecode image data too short: expected " + std::to_string(expected) +
                 " bytes, got " + std::to_string(raw.size()));
        return build_decoded_image(raw.data(), img_w, img_h, n_components, cs_name == "DeviceCMYK");
    }

    fail("unsupported filter '" + filter_name + "' (only FlateDecode and DCTDecode)");
}

// ────────── content-stream parser ──────────// ────────── content-stream parser ──────────
// Tokenizes the content stream and collects text objects + Do image uses.
// Returns {page_text, drawn_image_names}.
std::pair<std::string, std::vector<std::string>> parse_content_stream(const uint8_t* data, size_t size) {
    size_t pos = 0;

    static const std::vector<char> kHexDigits = {'0','1','2','3','4','5','6','7','8','9',
                                                  'a','b','c','d','e','f','A','B','C','D','E','F'};
    auto is_hex = [&](uint8_t c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
    };
    auto hexv = [&](uint8_t c) -> uint8_t {
        if (c >= '0' && c <= '9') return static_cast<uint8_t>(c - '0');
        if (c >= 'a' && c <= 'f') return static_cast<uint8_t>(c - 'a' + 10);
        if (c >= 'A' && c <= 'F') return static_cast<uint8_t>(c - 'A' + 10);
        return 0;
    };
    auto is_delim = [](uint8_t c) {
        return c == '(' || c == ')' || c == '<' || c == '>' || c == '[' || c == ']' || c == '{' || c == '}' ||
               c == '/' || c == '%' || c == '\r' || c == '\n' || c == '\t' || c == ' ' || c == 0x7F;
    };

    std::string text;
    std::vector<std::string> drawn_images;
    std::string current_text;     // text being built inside the current text object
    std::vector<Value> pending;    // operands waiting for an operator

    auto skip_ws = [&]() {
        for (;;) {
            while (pos < size && (data[pos] <= ' ' || data[pos] == 0x7F)) ++pos;
            if (pos < size && data[pos] == '%') {
                while (pos < size && data[pos] != '\n') ++pos;
                continue;
            }
            return;
        }
    };

    auto flush_text = [&]() {
        if (!current_text.empty()) {
            if (!text.empty() && text.back() != '\n') text += '\n';
            text += current_text;
        }
        current_text.clear();
        pending.clear();
    };

    // Parse one operand (number / string / hex string / name / array).
    std::function<void(Value&)> parse_operand;
    parse_operand = [&](Value& out) {
        skip_ws();
        if (pos >= size) fail("unexpected end of content stream");
        uint8_t c = data[pos];
        if (c == '(') {
            ++pos;
            int depth = 1;
            std::string raw;
            while (pos < size && depth > 0) {
                uint8_t ch = data[pos++];
                if (ch == '\\') {
                    if (pos >= size) fail("truncated literal string escape");
                    uint8_t e = data[pos++];
                    if (e >= '0' && e <= '7') {
                        int v = e - '0', n = 1;
                        while (n < 3 && pos < size && data[pos] >= '0' && data[pos] <= '7') {
                            v = v * 8 + (data[pos] - '0'); ++pos; ++n;
                        }
                        raw.push_back(static_cast<char>(v & 0xFF));
                    } else if (e == 'n') raw.push_back('\n');
                    else if (e == 'r') raw.push_back('\r');
                    else if (e == 't') raw.push_back('\t');
                    else if (e == 'b') raw.push_back('\b');
                    else if (e == 'f') raw.push_back('\f');
                    else raw.push_back(static_cast<char>(e));
                } else if (ch == '(') ++depth;
                else if (ch == ')') --depth;
                else raw.push_back(static_cast<char>(ch));
            }
            if (depth != 0) fail("unterminated literal string");
            out.type = Value::String;
            out.raw = raw;
            return;
        }
        if (c == '<' && (pos + 1 >= size || data[pos + 1] != '<')) {
            ++pos;
            std::string hex;
            while (pos < size && data[pos] != '>') {
                uint8_t ch = data[pos++];
                if (is_hex(ch)) hex.push_back(static_cast<char>(ch));
            }
            if (pos >= size) fail("unterminated hex string");
            ++pos;  // consume '>'
            if (hex.size() % 2 == 1) hex.push_back('0');
            std::string raw;
            for (size_t i = 0; i < hex.size(); i += 2)
                raw.push_back(static_cast<char>((hexv(static_cast<uint8_t>(hex[i])) << 4) | hexv(static_cast<uint8_t>(hex[i + 1]))));
            out.type = Value::String;
            out.raw = raw;
            return;
        }
        if (c == '/') {
            ++pos;
            size_t start = pos;
            while (pos < size && !is_delim(data[pos])) ++pos;
            out.type = Value::Name;
            out.name = std::string(reinterpret_cast<const char*>(data + start), pos - start);
            return;
        }
        if (c == '[') {
            // Array operand (TJ): parse items until ']'
            Value arr = make_value(Value::Array);
            ++pos;
            for (;;) {
                skip_ws();
                if (pos >= size) fail("array unterminated");
                if (data[pos] == ']') { ++pos; break; }
                Value item = make_value(Value::Null);
                parse_operand(item);
                arr.array.push_back(item);
            }
            out.type = Value::Array;
            out.array = arr.array;
            return;
        }
        if (c == '-' || c == '+' || (c >= '0' && c <= '9') || c == '.') {
            // number
            bool neg = false;
            if (data[pos] == '-') { neg = true; ++pos; }
            else if (data[pos] == '+') ++pos;
            bool any = false, seen_dot = false;
            double num = 0.0;
            double frac = 0.0, scale = 1.0;
            while (pos < size) {
                uint8_t ch = data[pos];
                if (ch >= '0' && ch <= '9') {
                    if (!seen_dot) num = num * 10.0 + (ch - '0');
                    else { frac = frac * 10.0 + (ch - '0'); scale *= 10.0; }
                    any = true;
                    ++pos;
                    continue;
                }
                if (ch == '.' && !seen_dot) { seen_dot = true; ++pos; continue; }
                break;
            }
            if (!any) fail("expected number");
            if (seen_dot) num += frac / scale;
            if (neg) num = -num;
            out.type = Value::Number;
            out.number = num;
            return;
        }
        // bare word — treat as an unsupported operand (skip the word)
        size_t start = pos;
        while (pos < size && !is_delim(data[pos])) ++pos;
        out.type = Value::Null;
        (void)start;
    };

    for (;;) {
        skip_ws();
        if (pos >= size) break;
        uint8_t c = data[pos];
        if (c == '(' || c == '<' || c == '/' || c == '[' || c == '-' || c == '+' || c == '.' ||
            (c >= '0' && c <= '9')) {
            // operand
            Value v = make_value(Value::Null);
            parse_operand(v);
            if (v.type != Value::Null) pending.push_back(v);
            continue;
        }
        if (c == '>' || c == ')' || c == ']' || c == '}' || c == '{') {
            // stray delimiter — skip defensively
            ++pos;
            continue;
        }
        // bare word (operator)
        size_t w_start = pos;
        while (pos < size && !is_delim(data[pos])) ++pos;
        std::string word(reinterpret_cast<const char*>(data + w_start), pos - w_start);
        if (word == "BT" || word == "ET") { flush_text(); continue; }
        if (word == "Tj") {
            for (const auto& v : pending)
                if (v.type == Value::String) current_text += v.raw;
            pending.clear();
            continue;
        }
        if (word == "TJ") {
            for (const auto& v : pending) {
                if (v.type == Value::Array) {
                    for (const auto& item : v.array)
                        if (item.type == Value::String) current_text += item.raw;
                } else if (v.type == Value::String) {
                    current_text += v.raw;
                }
            }
            pending.clear();
            continue;
        }
        if (word == "Do") {
            for (const auto& v : pending) {
                if (v.type == Value::Name) drawn_images.push_back(v.name);
            }
            pending.clear();
            continue;
        }
        // Any other operator — ignore operands.
        pending.clear();
    }
    flush_text();
    return {text, drawn_images};
}

// ────────── public API body ──────────
PdfDocument decode_pdf_body(const uint8_t* data, size_t size) {
    if (size < 8) fail("PDF file too short");
    // Header
    std::string header;
    for (size_t i = 0; i < size && i < 1024; ++i) {
        if (data[i] == '\n') break;
        header.push_back(static_cast<char>(data[i]));
    }
    if (header.size() < 5 || header.substr(0, 5) != "%PDF-") fail("bad PDF magic signature");

    PdfParser parser(data, size);
    auto xref = parser.parse_xref();

    // Trailer → /Root (catalog)
    const Value* root = dict_get(*xref.trailer, "Root");
    if (!root) fail("trailer missing /Root");
    auto catalog = parser.fetch(*root);
    if (catalog->type != Value::Dict && catalog->type != Value::Stream) fail("catalog is not a dictionary");
    const Value* pages_v = dict_get(*catalog, "Pages");
    if (!pages_v) fail("catalog missing /Pages");
    auto pages_obj = parser.fetch(*pages_v);
    if (pages_obj->type != Value::Dict && pages_obj->type != Value::Stream)
        fail("pages object is not a dictionary");

    // Walk the page tree
    auto page_objects = walk_page_tree(parser, *pages_obj, 0);

    PdfDocument doc;
    doc.page_count = static_cast<int>(page_objects.size());
    doc.pages.reserve(page_objects.size());
    int page_number = 0;
    for (const auto& page_obj : page_objects) {
        ++page_number;
        auto build = parse_page(parser, page_obj, page_number);
        PdfPage out;
        out.page_number = page_number;
        out.width = build.width;
        out.height = build.height;
        out.text = build.text;
        for (const auto& img : build.images) {
            auto decoded = decode_image_xobject(parser, *img);
            out.images.push_back(decoded);
        }
        doc.pages.push_back(out);
    }
    return doc;
}

}  // namespace

PdfDocument decode_pdf(const uint8_t* data, size_t size) {
    if (!data) fail("null data");
    return decode_pdf_body(data, size);
}

PdfDocument decode_pdf_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary | std::ios::in);
    if (!in.is_open()) fail("cannot open PDF '" + path + "'");
    std::ostringstream buf;
    buf << in.rdbuf();
    auto contents = buf.str();
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(contents.data());
    size_t size = contents.size();
    return decode_pdf_body(bytes, size);
}

DecodedImage pdf_page_image(const PdfPage& page) {
    if (page.images.empty()) throw std::runtime_error("pdf decode: page has no images");
    int best = 0;
    long best_area = -1;
    for (size_t i = 0; i < page.images.size(); ++i) {
        long area = static_cast<long>(page.images[i].width) * page.images[i].height;
        if (area > best_area) { best_area = area; best = static_cast<int>(i); }
    }
    return page.images[static_cast<size_t>(best)];
}

}  // namespace tekom
