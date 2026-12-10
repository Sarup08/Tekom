// Full Jinja port of the chat-template renderer — the doc comment in the
// header lists what is covered. This is a self-contained recursive-descent
// implementation (no external deps); it renders the exact text llama.cpp /
// HF would produce for the same template + context.
#include "tekom/tokenizer/chat_template.h"

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace tekom {
namespace {

// ---------------------------------------------------------------------------
// Values
//
// UNDEFINED is distinct from NONE (Jinja2 semantics): a missing identifier or
// attribute is UNDEFINED — renders as "", is falsy, iterates empty, has length
// 0, and `is defined` flips it to true. Explicit `none` renders as "None", is
// falsy, and raises when iterated. Objects are string-keyed maps (the templates
// only ever use string keys). Namespaces are ordinary objects — arbitrary
// dotted assignment works on any object.
// ---------------------------------------------------------------------------

struct Value {
    enum Type { UNDEFINED, NONE, BOOL, INT, DOUBLE, STRING, ARRAY, TUPLE, OBJECT } type = UNDEFINED;
    bool b = false;
    int64_t i = 0;
    double d = 0.0;
    std::string s;
    std::vector<Value> arr;
    std::map<std::string, Value> obj;
    std::string hint;   // UNDEFINED only: what was looked up (for error messages)
    bool safe = false;  // marked safe by the `safe` filter

    static Value undefined(const std::string& hint = "") {
        Value r; r.type = Value::UNDEFINED; r.hint = hint; return r;
    }
    static Value none() { Value r; r.type = Value::NONE; return r; }
    static Value boolean(bool v) { Value r; r.type = Value::BOOL; r.b = v; return r; }
    static Value integer(int64_t v) { Value r; r.type = Value::INT; r.i = v; return r; }
    static Value real(double v) { Value r; r.type = Value::DOUBLE; r.d = v; return r; }
    static Value string(std::string v) { Value r; r.type = Value::STRING; r.s = std::move(v); return r; }
    static Value array() { Value r; r.type = Value::ARRAY; return r; }
    static Value tuple() { Value r; r.type = Value::TUPLE; return r; }
    static Value object() { Value r; r.type = Value::OBJECT; return r; }

    static Value from_source(const std::string& text);
};

inline std::string trim_left_of_right(std::string s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t')) a++;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t')) b--;
    return s.substr(a, b - a);
}

inline bool truthy(const Value& v) {
    switch (v.type) {
        case Value::UNDEFINED: return false;
        case Value::NONE: return false;
        case Value::BOOL: return v.b;
        case Value::INT: return v.i != 0;
        case Value::DOUBLE: return v.d != 0.0;
        case Value::STRING: return !v.s.empty();
        case Value::ARRAY:
        case Value::TUPLE: return !v.arr.empty();
        case Value::OBJECT: return !v.obj.empty();
    }
    return false;
}

inline bool deep_equal(const Value& a, const Value& b) {
    if (a.type != b.type) {
        // numeric coercion: INT == DOUBLE
        if ((a.type == Value::INT && b.type == Value::DOUBLE) ||
            (a.type == Value::DOUBLE && b.type == Value::INT))
            return (a.type == Value::INT ? (double)a.i : a.d) == (b.type == Value::INT ? (double)b.i : b.d);
        return false;
    }
    switch (a.type) {
        case Value::UNDEFINED: case Value::NONE: return true;
        case Value::BOOL: return a.b == b.b;
        case Value::INT: return a.i == b.i;
        case Value::DOUBLE: return a.d == b.d;
        case Value::STRING: return a.s == b.s;
        case Value::ARRAY:
        case Value::TUPLE: {
            if (a.arr.size() != b.arr.size()) return false;
            for (size_t i = 0; i < a.arr.size(); ++i)
                if (!deep_equal(a.arr[i], b.arr[i])) return false;
            return true;
        }
        case Value::OBJECT: {
            if (a.obj.size() != b.obj.size()) return false;
            for (const auto& [k, va] : a.obj) {
                auto it = b.obj.find(k);
                if (it == b.obj.end()) return false;
                if (!deep_equal(va, it->second)) return false;
            }
            return true;
        }
    }
    return false;
}

// 24-bit UTF-8 decode → code point (0 on malformed input)
inline uint32_t utf8_codepoint(const std::string& s, size_t& pos) {
    const unsigned char c = static_cast<unsigned char>(s[pos]);
    if (c < 0x80) { pos++; return c; }
    if (c < 0xE0) { pos++; return 0; }  // invalid continuation start
    if (c < 0xF0) {
        if (pos + 1 >= s.size()) return 0;
        uint32_t cp = (uint32_t)(c & 0x1F) << 6 | (uint32_t)(static_cast<unsigned char>(s[pos+1]) & 0x3F);
        pos += 2; return cp;
    }
    if (c < 0xF8) {
        if (pos + 2 >= s.size()) return 0;
        uint32_t cp = (uint32_t)(c & 0x0F) << 12 | (uint32_t)(static_cast<unsigned char>(s[pos+1]) & 0x3F) << 6
                      | (uint32_t)(static_cast<unsigned char>(s[pos+2]) & 0x3F);
        pos += 3; return cp;
    }
    if (pos + 3 >= s.size()) return 0;
    uint32_t cp = (uint32_t)(c & 0x07) << 18 | (uint32_t)(static_cast<unsigned char>(s[pos+1]) & 0x3F) << 12
                  | (uint32_t)(static_cast<unsigned char>(s[pos+2]) & 0x3F) << 6
                  | (uint32_t)(static_cast<unsigned char>(s[pos+3]) & 0x3F);
    pos += 4; return cp;
}

inline size_t utf8_len(unsigned char first_byte) {
    if (first_byte < 0x80) return 1;
    if (first_byte < 0xE0) return 2;
    if (first_byte < 0xF0) return 3;
    return 4;
}

inline std::string utf8_encode(uint32_t cp) {
    if (cp < 0x80) return std::string(1, (char)cp);
    if (cp < 0x800) return {(char)(0xC0 | (cp >> 6)), (char)(0x80 | (cp & 0x3F))};
    if (cp < 0x10000) return {(char)(0xE0 | (cp >> 12)), (char)(0x80 | ((cp >> 6) & 0x3F)), (char)(0x80 | (cp & 0x3F))};
    return {(char)(0xF0 | (cp >> 18)), (char)(0x80 | ((cp >> 12) & 0x3F)), (char)(0x80 | ((cp >> 6) & 0x3F)), (char)(0x80 | (cp & 0x3F))};
}

// Python-ish repr for {{ }} output: arrays "[a, b]", tuples "(a, b)",
// objects "{'a': 1}" with single-quoted keys. Rendered recursively.
std::string render_value_repr(const Value& v);

inline std::string python_float_str(double d) {
    if (d == 0.0) return "0.0";
    if (d == std::floor(d) && d >= -1e16 && d < 1e16) return std::to_string((long long)d) + ".0";
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.10g", d);
    std::string out = buf;
    // trim trailing zeros after decimal point
    if (out.find('.') != std::string::npos) {
        while (!out.empty() && out.back() == '0') out.pop_back();
        if (!out.empty() && out.back() == '.') out.pop_back();
    }
    // Python repr would always have a decimal point; keep %.10g form.
    return out;
}

inline std::string render_value_str(const Value& v) {
    switch (v.type) {
        case Value::UNDEFINED: return "";
        case Value::NONE: return "None";
        case Value::BOOL: return v.b ? "True" : "False";
        case Value::INT: return std::to_string(v.i);
        case Value::DOUBLE: return python_float_str(v.d);
        case Value::STRING: return v.s;
        case Value::ARRAY: case Value::TUPLE: return render_value_repr(v);
        case Value::OBJECT: return render_value_repr(v);
    }
    return "";
}

inline std::string render_value_repr(const Value& v) {
    switch (v.type) {
        case Value::UNDEFINED: return "";
        case Value::NONE: return "None";
        case Value::BOOL: return v.b ? "True" : "False";
        case Value::INT: return std::to_string(v.i);
        case Value::DOUBLE: return python_float_str(v.d);
        case Value::STRING: return "'" + v.s + "'";
        case Value::ARRAY: {
            std::string out = "[";
            for (size_t i = 0; i < v.arr.size(); ++i) {
                if (i) out += ", ";
                out += render_value_repr(v.arr[i]);
            }
            out += "]";
            return out;
        }
        case Value::TUPLE: {
            std::string out = "(";
            for (size_t i = 0; i < v.arr.size(); ++i) {
                if (i) out += ", ";
                out += render_value_repr(v.arr[i]);
            }
            out += ")";
            return out;
        }
        case Value::OBJECT: {
            std::string out = "{";
            size_t i = 0;
            for (const auto& [k, val] : v.obj) {
                if (i++) out += ", ";
                out += "'";
                out += k;
                out += "': ";
                out += render_value_repr(val);
            }
            out += "}";
            return out;
        }
    }
    return "";
}

// JSON renderer for the `tojson` filter. Mirrors htmlsafe_json_dumps:
// default sort_keys=true (Jinja2 policy), 4 chars escaped (<, >, &, '),
// full ensure_ascii by default, optional indent and separators.
struct JsonWriter {
    int indent = -1;                    // <0 = compact
    bool sort_keys = true;
    bool ensure_ascii = true;
    std::string seps_item = ", ";      // compact separator between items
    std::string seps_kv = ": ";        // compact separator between key/value

    std::string dump(const Value& v, int level = 0) const {
        switch (v.type) {
            case Value::UNDEFINED: return "null";
            case Value::NONE: return "null";
            case Value::BOOL: return v.b ? "true" : "false";
            case Value::INT: return std::to_string(v.i);
            case Value::DOUBLE: return python_float_str(v.d);
            case Value::STRING: return json_escape_str(v.s);
            case Value::ARRAY: case Value::TUPLE: {
                std::string out = "[";
                for (size_t i = 0; i < v.arr.size(); ++i) {
                    if (i) out += compact_item_sep(level);
                    if (indent >= 0 && !v.arr.empty()) out += "\n" + std::string((size_t)(level + 1) * (size_t)indent, ' ');
                    out += dump(v.arr[i], level + 1);
                }
                if (indent >= 0 && !v.arr.empty()) out += "\n" + std::string((size_t)level * (size_t)indent, ' ');
                out += "]";
                return out;
            }
            case Value::OBJECT: {
                std::string out = "{";
                size_t i = 0;
                for (const auto& [k, val] : v.obj) {
                    if (i++) out += compact_item_sep(level);
                    if (indent >= 0 && !v.obj.empty()) out += "\n" + std::string((size_t)(level + 1) * (size_t)indent, ' ');
                    out += json_escape_str(k) + (indent >= 0 ? ": " : seps_kv) + dump(val, level + 1);
                }
                if (indent >= 0 && !v.obj.empty()) out += "\n" + std::string((size_t)level * (size_t)indent, ' ');
                out += "}";
                return out;
            }
        }
        return "null";
    }

    std::string compact_item_sep(int level) const {
        if (indent >= 0) return ",";
        return seps_item;
    }

    std::string json_escape_str(const std::string& s) const {
        std::string out = "\"";
        size_t pos = 0;
        while (pos < s.size()) {
            const uint32_t cp = utf8_codepoint(s, pos);
            if (cp == 0) {
                // malformed byte — emit replacement char escaped as U+FFFD
                out += "\\ufffd";
                pos++;
                continue;
            }
            char cbuf[4];
            if (cp < 0x20) {
                switch (cp) {
                    case '\b': out += "\\b"; break;
                    case '\f': out += "\\f"; break;
                    case '\n': out += "\\n"; break;
                    case '\r': out += "\\r"; break;
                    case '\t': out += "\\t"; break;
                    default: { char buf[8]; std::snprintf(buf, sizeof(buf), "\\u%04x", cp); out += buf; }
                }
            } else if (cp == '"') { out += "\\\""; }
            else if (cp == '\\') { out += "\\\\"; }
            else if (cp == '<') { out += "\\u003c"; }
            else if (cp == '>') { out += "\\u003e"; }
            else if (cp == '&') { out += "\\u0026"; }
            else if (cp == '\'') { out += "\\u0027"; }
            else if (cp < 0x7F) { out += (char)cp; }
            else if (ensure_ascii) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", cp);
                out += buf;
            } else {
                out += utf8_encode(cp);
            }
        }
        out += "\"";
        return out;
    }
};

// Numeric coercion for arithmetic/comparisons.
inline bool numeric_of(const Value& v, double& out) {
    switch (v.type) {
        case Value::INT: out = (double)v.i; return true;
        case Value::DOUBLE: out = v.d; return true;
        case Value::STRING: {
            const std::string& s = v.s;
            if (s.empty()) return false;
            char* end = nullptr;
            out = std::strtod(s.c_str(), &end);
            return end != s.c_str() && *end == '\0';
        }
        default: return false;
    }
}

inline int64_t to_int_value(const Value& v) {
    double d;
    if (numeric_of(v, d)) return (int64_t)std::llround(d);
    return 0;
}

// String helpers used by filters/methods
inline std::string trim_s(const std::string& s) {
    size_t a = 0, b = s.size();
    auto is_space = [](char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; };
    while (a < b && is_space(s[a])) a++;
    while (b > a && is_space(s[b - 1])) b--;
    return s.substr(a, b - a);
}
inline std::string ltrim_s(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\n' || s[a] == '\r')) a++;
    return s.substr(a);
}
inline std::string rstrip_s(const std::string& s) {
    size_t b = s.size();
    while (b > 0 && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\n' || s[b - 1] == '\r')) b--;
    return s.substr(0, b);
}
inline std::string upper_s(const std::string& s) {
    std::string out = s;
    for (char& c : out) c = (char)std::toupper((unsigned char)c);
    return out;
}
inline std::string lower_s(const std::string& s) {
    std::string out = s;
    for (char& c : out) c = (char)std::tolower((unsigned char)c);
    return out;
}

// Strip trailing/leading characters by a *set* of chars (strip(chars) like Python).
inline std::string strip_chars(const std::string& s, const std::string& chars) {
    size_t a = 0, b = s.size();
    auto is_char = [&](char c) { return chars.find(c) != std::string::npos; };
    while (a < b && is_char(s[a])) a++;
    while (b > a && is_char(s[b - 1])) b--;
    return s.substr(a, b - a);
}

// ---------------------------------------------------------------------------
// Template tokenizer (state-machine scanner — comments are skipped with the
// whitespace control they carry)
// ---------------------------------------------------------------------------
struct RawTok {
    enum Kind { TEXT, EXPR, TAG } kind = TEXT;
    std::string text;
};

inline std::vector<RawTok> tokenize_template(const std::string& s) {
    std::vector<RawTok> out;
    size_t pos = 0;
    auto is_space = [](char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; };
    while (pos < s.size()) {
        // find the earliest opener: "{#" (comment), "{{" (expr), "{%" (tag)
        size_t next_comment = s.find("{#", pos);
        size_t next_expr = s.find("{{", pos);
        size_t next_tag = s.find("{%", pos);
        size_t best = std::string::npos;
        std::string opener;
        if (next_comment != std::string::npos && (best == std::string::npos || next_comment < best)) { best = next_comment; opener = "{#"; }
        if (next_expr != std::string::npos && (best == std::string::npos || next_expr < best)) { best = next_expr; opener = "{{"; }
        if (next_tag != std::string::npos && (best == std::string::npos || next_tag < best)) { best = next_tag; opener = "{%"; }
        if (best == std::string::npos) {
            out.push_back({RawTok::TEXT, s.substr(pos)});
            return out;
        }
        std::string lit = s.substr(pos, best - pos);
        pos = best + 2;
        bool trim_left = false;
        if (pos < s.size() && s[pos] == '-') { trim_left = true; pos++; }
        const std::string close_pat = opener == "{{" ? "}}" : (opener == "{%" ? "%}" : "#}");
        const size_t close = s.find(close_pat, pos);
        if (close == std::string::npos) {
            throw std::runtime_error("chat template: unterminated tag at position " + std::to_string(best));
        }
        std::string content = s.substr(pos, close - pos);
        bool trim_right = false;
        if (!content.empty() && content.back() == '-') { trim_right = true; content.pop_back(); }
        pos = close + 2;
        if (trim_left) { while (!lit.empty() && is_space(lit.back())) lit.pop_back(); }
        if (!lit.empty() && opener != "{#") out.push_back({RawTok::TEXT, lit});
        if (trim_right) { while (pos < s.size() && is_space(s[pos])) pos++; }
        if (opener == "{#") continue;  // comment — dropped entirely
        // trim leading/trailing whitespace from the tag content
        auto start = content.find_first_not_of(" \t\n\r");
        if (start == std::string::npos) {
            // empty tag (whitespace only) — emit nothing
            continue;
        }
        auto end = content.find_last_not_of(" \t\n\r");
        content = content.substr(start, end - start + 1);
        out.push_back({opener == "{{" ? RawTok::EXPR : RawTok::TAG, content});
    }
    return out;
}

inline std::string tag_keyword(const std::string& content) {
    size_t i = 0;
    while (i < content.size() && (content[i] == ' ' || content[i] == '\t')) i++;
    size_t start = i;
    while (i < content.size() && (std::isalnum((unsigned char)content[i]) || content[i] == '_')) i++;
    return content.substr(start, i - start);
}

// ---------------------------------------------------------------------------
// Expression lexer (char-level token vector)
// ---------------------------------------------------------------------------
struct ETok {
    enum Type { END, IDENT, STRING, NUMBER, OP } type = END;
    std::string text;
    size_t pos = 0;      // offset of token start in the lexed source
    size_t end_pos = 0;  // offset one past the token end (== pos + raw length)
    bool is_int = false;
    double num = 0.0;
};

inline std::string escape_unescape_string(const std::string& s);

inline std::vector<ETok> lex_expr(const std::string& s) {
    std::vector<ETok> out;
    size_t pos = 0;
    auto skip_ws = [&] {
        while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\n' || s[pos] == '\r')) pos++;
    };
    while (pos < s.size()) {
        skip_ws();
        if (pos >= s.size()) break;
        const char c = s[pos];
        if (std::isalpha((unsigned char)c) || c == '_') {
            size_t start = pos;
            while (pos < s.size() && (std::isalnum((unsigned char)s[pos]) || s[pos] == '_')) pos++;
            out.push_back({ETok::IDENT, s.substr(start, pos - start), start, pos, false, 0.0});
            continue;
        }
        if (std::isdigit((unsigned char)c) ||
            (c == '.' && pos + 1 < s.size() && std::isdigit((unsigned char)s[pos + 1]))) {
            size_t start = pos;
            while (pos < s.size() && (std::isdigit((unsigned char)s[pos]) || s[pos] == '.')) pos++;
            const std::string text = s.substr(start, pos - start);
            const bool dot = text.find('.') != std::string::npos;
            out.push_back({ETok::NUMBER, text, start, pos, !dot, std::stod(text)});
            continue;
        }
        if (c == '\'' || c == '"') {
            size_t start = pos;
            pos++;
            std::string value;
            bool closed = false;
            while (pos < s.size()) {
                const char ch = s[pos];
                if (ch == '\\' && pos + 1 < s.size()) {
                    pos++;
                    switch (s[pos]) {
                        case 'n': value += '\n'; break;
                        case 't': value += '\t'; break;
                        case 'r': value += '\r'; break;
                        case 'b': value += '\b'; break;
                        case 'f': value += '\f'; break;
                        case 'a': value += '\a'; break;
                        case 'v': value += '\v'; break;
                        case 'x': {
                            if (pos + 2 < s.size()) {
                                const std::string hex = s.substr(pos + 1, 2);
                                char* endp = nullptr;
                                const long code = std::strtol(hex.c_str(), &endp, 16);
                                if (endp != hex.c_str() && *endp == '\0' && code >= 0 && code <= 0xFF) {
                                    value += (char)code; pos += 2;
                                } else { value += 'x'; }
                            } else { value += 'x'; }
                            break;
                        }
                        case 'u': {
                            if (pos + 4 < s.size()) {
                                const std::string hex = s.substr(pos + 1, 4);
                                char* endp = nullptr;
                                const long code = std::strtol(hex.c_str(), &endp, 16);
                                if (endp != hex.c_str() && *endp == '\0' && code >= 0 && code <= 0xFFFF) {
                                    value += utf8_encode((uint32_t)code);
                                    pos += 4;
                                } else { value += 'u'; }
                            } else { value += 'u'; }
                            break;
                        }
                        default: value += s[pos]; break;
                    }
                    pos++;
                    continue;
                }
                if (ch == c) { closed = true; pos++; break; }
                value += ch;
                pos++;
            }
            if (!closed) {
                throw std::runtime_error("chat template: unterminated string literal at position " + std::to_string(start));
            }
            out.push_back({ETok::STRING, value, start, pos, false, 0.0});
            continue;
        }
        // two-char operators first
        if (pos + 1 < s.size()) {
            const std::string two = s.substr(pos, 2);
            if (two == "==" || two == "!=" || two == "<=" || two == ">=" || two == "**" || two == "//") {
                out.push_back({ETok::OP, two, pos, pos + 2, false, 0.0});
                pos += 2; continue;
            }
        }
        switch (c) {
            case '+': case '-': case '*': case '/': case '%': case '~':
            case '<': case '>': case '.': case '(': case ')': case '[': case ']':
            case '{': case '}': case ':': case ',': case '|': case '=': case '!': {
                out.push_back({ETok::OP, std::string(1, c), pos, pos + 1, false, 0.0});
                pos++;
                continue;
            }
            default:
                throw std::runtime_error(std::string("chat template: invalid character '") + c + "' in expression at position " + std::to_string(pos));
        }
    }
    out.push_back({ETok::END, "", pos, pos, false, 0.0});
    return out;
}

// Split a token vector at the first top-level IDENT "if" (for filtered loops).
// Returns index of the "if" token or toks.size().
inline size_t find_top_level_if(const std::vector<ETok>& toks) {
    int depth = 0;
    for (size_t i = 0; i < toks.size(); ++i) {
        const auto& t = toks[i];
        if (t.type == ETok::OP && (t.text == "(" || t.text == "[" || t.text == "{")) depth++;
        else if (t.type == ETok::OP && (t.text == ")" || t.text == "]" || t.text == "}")) depth--;
        else if (t.type == ETok::IDENT && t.text == "if" && depth == 0) return i;
    }
    return toks.size();
}

// ---------------------------------------------------------------------------
// Template AST
// ---------------------------------------------------------------------------
struct TmplNode {
    enum Kind { LITERAL, EXPR, SET, BLOCK_SET, FOR, IF, MACRO, GENERATION, RAW } kind = LITERAL;
    std::string text;       // LITERAL/EXPR: source; SET/BLOCK_SET: var name (+ sub-attr path); FOR: loop target var names (comma-joined); MACRO: name; GENERATION: ""
    std::string expr;       // SET/FOR: expression source / iterable source
    std::vector<TmplNode> body;
    std::vector<TmplNode> else_body;
    std::vector<std::pair<std::string, std::vector<TmplNode>>> elif_branches;
    // FOR only:
    std::vector<std::string> targets;   // `for k, v in ...`
    std::string filter_cond;            // `if <cond>` (filtered loop)
    // MACRO only:
    std::vector<std::pair<std::string, TmplNode>> params;  // name + default node (empty = no default)
    // RAW: reserved (unsupported — throws at parse time)
    explicit TmplNode(Kind k) : kind(k) {}
    TmplNode() = default;
};

struct TagParseError : std::runtime_error {
    explicit TagParseError(const std::string& m) : std::runtime_error(m) {}
};

struct TemplateParser {
    const std::vector<RawTok>& toks;
    size_t idx = 0;
    std::vector<TmplNode> macros;   // top-level macros (visible everywhere)

    explicit TemplateParser(const std::vector<RawTok>& t) : toks(t) {}

    bool at_end() const { return idx >= toks.size(); }
    const RawTok& peek() const { return toks[idx]; }
    const RawTok& take() { return toks[idx++]; }

    std::vector<TmplNode> parse_body(const std::set<std::string>& end_keywords, bool stop_at_macro = false) {
        std::vector<TmplNode> nodes;
        while (!at_end()) {
            const RawTok& t = toks[idx];
            if (t.kind == RawTok::TAG && end_keywords.count(tag_keyword(t.text))) break;
            if (t.kind == RawTok::TEXT) {
                TmplNode n{TmplNode::LITERAL};
                n.text = t.text;
                nodes.push_back(n);
                idx++;
            } else if (t.kind == RawTok::EXPR) {
                TmplNode n{TmplNode::EXPR};
                n.text = t.text;
                nodes.push_back(n);
                idx++;
            } else {
                const std::string kw = tag_keyword(t.text);
                if (kw == "set") nodes.push_back(parse_set());
                else if (kw == "for") nodes.push_back(parse_for());
                else if (kw == "if") nodes.push_back(parse_if());
                else if (kw == "macro") { parse_macro(); }
                else if (kw == "generation") {
                    // transparent block: renders the body
                    take();
                    TmplNode n{TmplNode::GENERATION};
                    n.body = parse_body({"endgeneration"});
                    if (at_end() || !(toks[idx].kind == RawTok::TAG && tag_keyword(toks[idx].text) == "endgeneration"))
                        throw TagParseError("chat template: missing {% endgeneration %}");
                    take();
                    nodes.push_back(n);
                } else if (kw == "endset") throw TagParseError("chat template: unexpected {% endset %}");
                else throw TagParseError(std::string("chat template: unsupported construct {% ") + kw + " %}");
            }
        }
        return nodes;
    }

    TmplNode parse_set() {
        const RawTok& t = take();
        const std::string content = t.text;
        // strip leading "set" keyword
        auto lexed = lex_expr(content);
        // find the target: IDENT (DOT IDENT)* then optional "="
        size_t cur = 1;  // skip "set"
        while (cur < lexed.size() && lexed[cur].type != ETok::IDENT && lexed[cur].type != ETok::OP) cur++;
        if (cur >= lexed.size() || lexed[cur].type != ETok::IDENT)
            throw TagParseError("chat template: {% set %} requires a variable name");
        std::string attr_path = lexed[cur++].text;
        while (cur < lexed.size() && lexed[cur].type == ETok::OP && lexed[cur].text == ".") {
            cur++;
            if (cur >= lexed.size() || lexed[cur].type != ETok::IDENT)
                throw TagParseError("chat template: {% set %} expects an attribute name");
            attr_path += "." + lexed[cur++].text;
        }
        // optional "="
        bool is_inline = false;
        if (cur < lexed.size() && lexed[cur].type == ETok::OP && lexed[cur].text == "=") {
            is_inline = true;
            cur++;
        }
        if (is_inline) {
            // expression source = original substring starting at the first
            // token after "=" (tokens carry their offsets in the tag content).
            size_t expr_start = content.size();
            size_t expr_end = 0;
            for (size_t i = cur; i < lexed.size(); ++i) {
                const auto& tok = lexed[i];
                if (tok.type == ETok::END) continue;
                if (expr_start == content.size()) expr_start = tok.pos;
                expr_end = tok.end_pos;
            }
            if (expr_start == content.size())
                throw TagParseError("chat template: {% set %} requires an expression");
            std::string expr_src = trim_left_of_right(content.substr(expr_start, expr_end - expr_start));
            TmplNode n{TmplNode::SET};
            n.text = attr_path;
            n.expr = expr_src;
            return n;
        }
        // block set: {%- set x %} ... {%- endset %}
        TmplNode n{TmplNode::BLOCK_SET};
        n.text = attr_path;
        n.expr = "";
        n.body = parse_body({"endset"});
        if (at_end() || !(toks[idx].kind == RawTok::TAG && tag_keyword(toks[idx].text) == "endset"))
            throw TagParseError("chat template: missing {% endset %}");
        take();
        return n;
    }

    TmplNode parse_for() {
        const RawTok& t = take();
        const std::string content = t.text;
        auto lexed = lex_expr(content);
        // remove leading "for" keyword
        size_t bump = 0;
        if (toks.empty() || lexed[0].type != ETok::IDENT || lexed[0].text != "for")
            throw TagParseError("chat template: malformed {% for %}");
        bump = 1;
        // find top-level "in"
        size_t in_idx = lexed.size();
        int depth = 0;
        for (size_t i = bump; i < lexed.size(); ++i) {
            const auto& tok = lexed[i];
            if (tok.type == ETok::OP && (tok.text == "(" || tok.text == "[" || tok.text == "{")) depth++;
            else if (tok.type == ETok::OP && (tok.text == ")" || tok.text == "]" || tok.text == "}")) depth--;
            else if (tok.type == ETok::IDENT && tok.text == "in" && depth == 0) { in_idx = i; break; }
        }
        if (in_idx == lexed.size()) throw TagParseError("chat template: {% for %} expects `for VAR in EXPR`");
        // target: identifiers + commas
        std::vector<std::string> targets;
        for (size_t i = bump; i < in_idx; ++i) {
            const auto& tok = lexed[i];
            if (tok.type == ETok::IDENT) {
                targets.push_back(tok.text);
            } else if (tok.type == ETok::OP && tok.text == ",") {
                // ignore
            } else if (tok.type == ETok::END) {
                // ignore
            } else {
                throw TagParseError("chat template: {% for %} target must be a variable (or a comma-separated pair)");
            }
        }
        if (targets.empty()) throw TagParseError("chat template: {% for %} expects a loop variable");
        // remaining tokens: iterable (+ optional filtered `if cond`)
        size_t end_pos = lexed.size();
        // find top-level `if`
        size_t if_idx = lexed.size();
        depth = 0;
        for (size_t i = in_idx + 1; i < lexed.size(); ++i) {
            const auto& tok = lexed[i];
            if (tok.type == ETok::OP && (tok.text == "(" || tok.text == "[" || tok.text == "{")) depth++;
            else if (tok.type == ETok::OP && (tok.text == ")" || tok.text == "]" || tok.text == "}")) depth--;
            else if (tok.type == ETok::IDENT && tok.text == "if" && depth == 0) { if_idx = i; break; }
        }
        // Slice the original tag content by token positions (never re-join the
        // decoded token text — string literals would lose their quotes).
        auto slice_range = [&](size_t a, size_t b) -> std::string {
            size_t start = content.size(), end = 0;
            for (size_t i = a; i < b; ++i) {
                const auto& tok = lexed[i];
                if (tok.type == ETok::END) continue;
                if (start == content.size()) start = tok.pos;
                end = tok.end_pos;
            }
            if (start == content.size()) return "";
            return trim_left_of_right(content.substr(start, end - start));
        };
        std::string source = slice_range(in_idx + 1, if_idx);
        std::string filter_cond = if_idx < lexed.size() ? slice_range(if_idx + 1, lexed.size()) : "";
        if (source.empty()) throw TagParseError("chat template: {% for %} expects an iterable");
        TmplNode n{TmplNode::FOR};
        n.targets = targets;
        n.text = targets[0];
        n.expr = source;
        n.filter_cond = filter_cond;
        n.body = parse_body({"endfor", "else"});
        if (!at_end() && toks[idx].kind == RawTok::TAG && tag_keyword(toks[idx].text) == "else") {
            take();
            n.else_body = parse_body({"endfor"});
        }
        if (at_end() || toks[idx].kind != RawTok::TAG || tag_keyword(toks[idx].text) != "endfor")
            throw TagParseError("chat template: missing {% endfor %}");
        take();
        return n;
    }

    TmplNode parse_if() {
        const RawTok& t = take();
        const std::string content = t.text;
        // strip leading "if" keyword
        auto lexed = lex_expr(content);
        if (toks.empty() || lexed[0].type != ETok::IDENT || lexed[0].text != "if")
            throw TagParseError("chat template: malformed {% if %}");
        size_t isrc = content.size();
        size_t ie = 0;
        for (size_t i = 1; i < lexed.size(); ++i) {
            const auto& tok = lexed[i];
            if (tok.type == ETok::END) continue;
            if (isrc == content.size()) isrc = tok.pos;
            ie = tok.end_pos;
        }
        std::string expr_src = (isrc == content.size()) ? "" : trim_left_of_right(content.substr(isrc, ie - isrc));
        if (expr_src.empty()) throw TagParseError("chat template: {% if %} requires a condition");
        TmplNode n{TmplNode::IF};
        n.text = expr_src;
        n.body = parse_body({"elif", "else", "endif"});
        while (!at_end() && toks[idx].kind == RawTok::TAG && tag_keyword(toks[idx].text) == "elif") {
            const RawTok& ek = take();
            // strip "elif" keyword — slice by token positions
            auto e_toks = lex_expr(ek.text);
            size_t eisrc = ek.text.size();
            size_t eie = 0;
            for (size_t i = 1; i < e_toks.size(); ++i) {
                const auto& tok = e_toks[i];
                if (tok.type == ETok::END) continue;
                if (eisrc == ek.text.size()) eisrc = tok.pos;
                eie = tok.end_pos;
            }
            std::string e_expr = (eisrc == ek.text.size()) ? "" : trim_left_of_right(ek.text.substr(eisrc, eie - eisrc));
            auto blk = parse_body({"elif", "else", "endif"});
            if (trim_left_of_right(e_expr).empty()) throw TagParseError("chat template: {% elif %} requires a condition");
            n.elif_branches.emplace_back(trim_left_of_right(e_expr), std::move(blk));
        }
        if (!at_end() && toks[idx].kind == RawTok::TAG && tag_keyword(toks[idx].text) == "else") {
            take();
            n.else_body = parse_body({"endif"});
        }
        if (at_end() || toks[idx].kind != RawTok::TAG || tag_keyword(toks[idx].text) != "endif")
            throw TagParseError("chat template: missing {% endif %}");
        take();
        return n;
    }

    TmplNode parse_macro() {
        const RawTok& t = take();
        const std::string content = t.text;
        auto lexed = lex_expr(content);
        if (toks.empty() || lexed[0].type != ETok::IDENT || lexed[0].text != "macro")
            throw TagParseError("chat template: malformed {% macro %}");
        // next: macro name
        if (lexed.size() < 2 || lexed[1].type != ETok::IDENT)
            throw TagParseError("chat template: {% macro %} requires a name");
        std::string name = lexed[1].text;
        // parse signature: ( param [= default], ... )
        size_t cursor = 2;
        while (cursor < lexed.size() && lexed[cursor].type == ETok::OP && lexed[cursor].text == " ") cursor++;
        std::vector<std::pair<std::string, TmplNode>> params;
        if (cursor < lexed.size() && lexed[cursor].type == ETok::OP && lexed[cursor].text == "(") {
            cursor++;
            while (cursor < lexed.size() && !(lexed[cursor].type == ETok::OP && lexed[cursor].text == ")")) {
                // param name
                if (cursor >= lexed.size() || lexed[cursor].type != ETok::IDENT)
                    throw TagParseError("chat template: {% macro %} signature must be (name, ...)");
                std::string pname = lexed[cursor++].text;
                TmplNode def{TmplNode::LITERAL};
                def.kind = TmplNode::EXPR;
                def.text = "";
                // optional default
                if (cursor < lexed.size() && lexed[cursor].type == ETok::OP && lexed[cursor].text == "=") {
                    cursor++;
                    size_t start = cursor;
                    // find the end of the default expression: stop at the comma or ')' at depth 0
                    int depth = 0;
                    while (cursor < lexed.size()) {
                        const auto& tok = lexed[cursor];
                        if (depth == 0 && (tok.text == "," || tok.text == ")")) break;
                        if (tok.type == ETok::OP && (tok.text == "(" || tok.text == "[" || tok.text == "{")) depth++;
                        else if (tok.type == ETok::OP && (tok.text == ")" || tok.text == "]" || tok.text == "}")) depth--;
                        cursor++;
                    }
                    size_t ds = content.size(), de = 0;
                    for (size_t i = start; i < cursor; ++i) {
                        const auto& tok = lexed[i];
                        if (tok.type == ETok::END) continue;
                        if (ds == content.size()) ds = tok.pos;
                        de = tok.end_pos;
                    }
                    if (ds != content.size()) def.text = trim_left_of_right(content.substr(ds, de - ds));
                }
                params.emplace_back(pname, def);
                // skip comma
                if (cursor < lexed.size() && lexed[cursor].type == ETok::OP && lexed[cursor].text == ",") cursor++;
                else if (cursor < lexed.size() && lexed[cursor].type == ETok::OP && lexed[cursor].text == ")") break;
                else throw TagParseError("chat template: {% macro %} signature must be (name, ...)");
            }
            if (cursor >= lexed.size() || !(lexed[cursor].type == ETok::OP && lexed[cursor].text == ")"))
                throw TagParseError("chat template: {% macro %} signature missing ')'");
            cursor++;
        }
        TmplNode n{TmplNode::MACRO};
        n.text = name;
        n.params = params;
        n.body = parse_body({"endmacro"}, true);
        if (at_end() || toks[idx].kind != RawTok::TAG || tag_keyword(toks[idx].text) != "endmacro")
            throw TagParseError("chat template: missing {% endmacro %}");
        take();
        macros.push_back(n);
        // Do not emit the macro node into the body — the macro is a definition,
        // not a renderable statement.
        return n;
    }
};

// ---------------------------------------------------------------------------
// Value operations (used by the expression parser)
// ---------------------------------------------------------------------------

bool numeric_compare_helper(const Value& a, const Value& b, std::string_view op, bool& out);

inline const char* token_type_name(Value::Type t);

inline Value add_values(const Value& a, const Value& b) {
    if (a.type == Value::ARRAY && b.type == Value::ARRAY) {
        Value out = Value::array();
        out.arr.insert(out.arr.end(), a.arr.begin(), a.arr.end());
        out.arr.insert(out.arr.end(), b.arr.begin(), b.arr.end());
        return out;
    }
    if (a.type == Value::STRING || b.type == Value::STRING) {
        if (a.type != Value::STRING || b.type != Value::STRING) {
            throw std::runtime_error("chat template: can only concatenate str (not " + std::string(token_type_name(a.type)) + " / " + std::string(token_type_name(b.type)) + ") to str");
        }
        return Value::string(a.s + b.s);
    }
    double ad = 0, bd = 0;
    if (numeric_of(a, ad) && numeric_of(b, bd)) {
        if (a.type == Value::INT && b.type == Value::INT) return Value::integer(a.i + b.i);
        return Value::real(ad + bd);
    }
    throw std::runtime_error("chat template: '+' requires two numbers or strings");
}

inline Value sub_values(const Value& a, const Value& b) {
    double ad = 0, bd = 0;
    if (numeric_of(a, ad) && numeric_of(b, bd)) {
        if (a.type == Value::INT && b.type == Value::INT) return Value::integer(a.i - b.i);
        return Value::real(ad - bd);
    }
    throw std::runtime_error("chat template: '-' requires two numbers");
}

inline Value concat_values(const Value& a, const Value& b) {
    return Value::string(render_value_str(a) + render_value_str(b));
}

inline Value mul_values(const Value& a, const Value& b) {
    if (a.type == Value::STRING && b.type == Value::INT) {
        std::string out;
        for (int64_t k = 0; k < b.i; ++k) out += a.s;
        return Value::string(out);
    }
    if (b.type == Value::STRING && a.type == Value::INT) {
        std::string out;
        for (int64_t k = 0; k < a.i; ++k) out += b.s;
        return Value::string(out);
    }
    double ad = 0, bd = 0;
    if (numeric_of(a, ad) && numeric_of(b, bd)) {
        if (a.type == Value::INT && b.type == Value::INT) return Value::integer(a.i * b.i);
        return Value::real(ad * bd);
    }
    throw std::runtime_error("chat template: '*' requires two numbers (or a string times a number)");
}

inline Value div_values(const Value& a, const Value& b) {
    double ad = 0, bd = 0;
    if (numeric_of(a, ad) && numeric_of(b, bd)) {
        if (bd == 0.0) throw std::runtime_error("chat template: division by zero");
        return Value::real(ad / bd);
    }
    throw std::runtime_error("chat template: '/' requires two numbers");
}

inline Value floordiv_values(const Value& a, const Value& b) {
    double ad = 0, bd = 0;
    if (numeric_of(a, ad) && numeric_of(b, bd)) {
        if (bd == 0.0) throw std::runtime_error("chat template: division by zero");
        return Value::real(std::floor(ad / bd));
    }
    throw std::runtime_error("chat template: '//' requires two numbers");
}

inline Value mod_values(const Value& a, const Value& b) {
    double ad = 0, bd = 0;
    if (numeric_of(a, ad) && numeric_of(b, bd)) {
        if (bd == 0.0) throw std::runtime_error("chat template: modulo by zero");
        return Value::real(std::fmod(ad, bd));
    }
    throw std::runtime_error("chat template: '%' requires two numbers");
}

inline Value pow_values(const Value& a, const Value& b) {
    double ad = 0, bd = 0;
    if (numeric_of(a, ad) && numeric_of(b, bd)) {
        return Value::real(std::pow(ad, bd));
    }
    throw std::runtime_error("chat template: '**' requires two numbers");
}

inline const char* token_type_name(Value::Type t) {
    switch (t) {
        case Value::UNDEFINED: return "undefined";
        case Value::NONE: return "none";
        case Value::BOOL: return "bool";
        case Value::INT: return "int";
        case Value::DOUBLE: return "float";
        case Value::STRING: return "str";
        case Value::ARRAY: return "list";
        case Value::TUPLE: return "tuple";
        case Value::OBJECT: return "dict";
    }
    return "?";
}

inline bool compare_values(const std::string& op, const Value& a, const Value& b) {
    if (op == "==" || op == "!=") {
        const bool same = deep_equal(a, b);
        return op == "==" ? same : !same;
    }
    double ad = 0, bd = 0;
    if (numeric_of(a, ad) && numeric_of(b, bd)) {
        if (op == "<") return ad < bd;
        if (op == "<=") return ad <= bd;
        if (op == ">") return ad > bd;
        if (op == ">=") return ad >= bd;
    }
    if (a.type == Value::STRING && b.type == Value::STRING) {
        if (op == "<") return a.s < b.s;
        if (op == "<=") return a.s <= b.s;
        if (op == ">") return a.s > b.s;
        if (op == ">=") return a.s >= b.s;
    }
    throw std::runtime_error("chat template: cannot compare two values with '" + op + "'");
}

inline bool contains_value(const Value& container, const Value& elem) {
    if (container.type == Value::STRING) {
        if (elem.type != Value::STRING) {
            throw std::runtime_error("chat template: 'in' requires a string needle in a string container");
        }
        return container.s.find(elem.s) != std::string::npos;
    }
    if (container.type == Value::ARRAY || container.type == Value::TUPLE) {
        for (const auto& item : container.arr) {
            if (deep_equal(item, elem)) return true;
        }
        return false;
    }
    if (container.type == Value::OBJECT) {
        if (elem.type != Value::STRING) return false;
        return container.obj.count(elem.s) == 1;
    }
    if (container.type == Value::NONE) {
        throw std::runtime_error("chat template: argument of type 'NoneType' is not iterable");
    }
    if (container.type == Value::UNDEFINED) return false;  // iterates empty
    throw std::runtime_error("chat template: 'in' requires a sequence or mapping");
}

// ---------------------------------------------------------------------------
// Evaluator state: context frames + macro table + loop state
// ---------------------------------------------------------------------------
struct EvalCtx;
struct Evaluator;

struct EvalCtx {
    struct Frame {
        std::map<std::string, Value> vars;
    };
    std::vector<Frame> stack;
    struct MacroDef { std::string name; std::vector<std::pair<std::string, TmplNode>> params; std::vector<TmplNode> body; };
    std::map<std::string, MacroDef> macro_table;
    Evaluator* eval_owner = nullptr;   // set by render_chat_template — macros call back through this

    EvalCtx() { push(); }

    void push() { stack.push_back(Frame{}); }
    void pop() { stack.pop_back(); }

    Value lookup(const std::string& name) const {
        if (auto it = macro_table.find(name); it != macro_table.end())
            return Value::undefined(name);  // macros are callable, not values
        for (auto it = stack.rbegin(); it != stack.rend(); ++it) {
            auto f = it->vars.find(name);
            if (f != it->vars.end()) return f->second;
        }
        return Value::undefined(name);
    }

    void define(const std::string& name, const Value& v) {
        stack.back().vars[name] = v;
    }
};

// Mutate a dotted path on a copy of the root object held in the frame, then
// write the copy back. Only used by {% set ns.attr = value %}. Intermediate
// segments missing are auto-created as empty objects; the last segment is
// always written (creating the attribute if absent).
namespace {
void walk_mutate(Value& obj, const std::vector<std::string>& parts, size_t i, const Value& value) {
    if (i >= parts.size()) throw std::runtime_error("chat template: empty set target");
    if (i == parts.size() - 1) {
        obj.obj[parts[i]] = value;
        return;
    }
    if (!obj.obj.count(parts[i])) obj.obj[parts[i]] = Value::object();
    Value& child = obj.obj[parts[i]];
    if (child.type != Value::OBJECT)
        throw std::runtime_error("chat template: {% set %} path segment '" + parts[i] + "' is not a namespace object");
    walk_mutate(child, parts, i + 1, value);
}
}  // namespace

inline void assign_dotted_target(EvalCtx& ctx, const std::string& path, const Value& value) {
    std::vector<std::string> parts;
    size_t start = 0;
    for (size_t i = 0; i <= path.size(); ++i) {
        if (i == path.size() || path[i] == '.') {
            parts.push_back(path.substr(start, i - start));
            start = i + 1;
        }
    }
    if (parts.size() < 2) throw std::runtime_error("chat template: dotted set target must contain at least one attribute");
    const std::string& root = parts.front();
    // find the frame holding the root variable — mutate THAT copy in place
    size_t frame_idx = std::string::npos;
    for (size_t i = ctx.stack.size(); i-- > 0; ) {
        if (ctx.stack[i].vars.count(root)) { frame_idx = i; break; }
    }
    if (frame_idx == std::string::npos) {
        throw std::runtime_error("chat template: {% set %} requires '" + root + "' to be a namespace object (not defined)");
    }
    Value& rootv = ctx.stack[frame_idx].vars[root];
    if (rootv.type != Value::OBJECT) {
        throw std::runtime_error("chat template: {% set %} attribute assignment requires a namespace object, got " + std::string(token_type_name(rootv.type)) + " for '" + root + "'");
    }
    walk_mutate(rootv, parts, 1, value);
}

// ---------------------------------------------------------------------------
// Expression parser (token stream + recursive descent)
// ---------------------------------------------------------------------------

// Forward declarations — defined later in this file (the expression parser's
static std::string lstrip_chars(const std::string& s, const std::string& chars);
static std::string rstrip_chars(const std::string& s, const std::string& chars);
// Forward declarations — defined later in this file (the expression parser's
// inline member functions call them).
static Value apply_filter(const std::string& name, const Value& v, const std::vector<Value>& args, const std::map<std::string, Value>& kwargs);
static Value evaluate_test(const std::string& name, const Value& v, const std::vector<Value>& args);
static Value resolve_attr_path(const Value& item, const std::string& path);
static Value invoke_method(const Value& v, const std::string& method, const std::vector<Value>& args);
static Value invoke_macro(const EvalCtx& ctx, const EvalCtx::MacroDef& macro, const std::vector<Value>& args, const std::map<std::string, Value>& kwargs);
static std::string strftime_now_fmt(const std::string& fmt);
static int length_of_value(const Value& v);

struct ExprParser {
    std::vector<ETok> toks;
    size_t idx = 0;
    struct EvalCtx& ctx;

    ExprParser(std::vector<ETok> t, struct EvalCtx& c) : toks(std::move(t)), ctx(c) {}

    const ETok& peek(size_t off = 0) const {
        if (idx + off < toks.size()) return toks[idx + off];
        return toks.back();
    }
    bool at_end() const { return peek().type == ETok::END; }
    const ETok& take() { return toks[idx++]; }
    bool is_op(const std::string& s) const { return peek().type == ETok::OP && peek().text == s; }
    bool is_ident(const std::string& s) const { return peek().type == ETok::IDENT && peek().text == s; }
    bool eat_ident(const std::string& s) { if (is_ident(s)) { take(); return true; } return false; }

    [[noreturn]] void fail(const std::string& msg) const {
        throw std::runtime_error("chat template: " + msg);
    }

    // ---- top-level precedence -------------------------------------------
    Value parse() {
        Value v = parse_condexpr();
        if (!at_end()) fail("unexpected '" + peek().text + "' in expression");
        return v;
    }

    // Conditional expression: a if cond else b (else optional)
    Value parse_condexpr() {
        Value expr1 = parse_or();
        while (is_ident("if")) {
            take();
            Value cond = parse_or();
            if (eat_ident("else")) {
                Value expr3 = parse_condexpr();
                expr1 = truthy(cond) ? expr1 : expr3;
            } else {
                fail("expected 'else' in conditional expression");
            }
        }
        return expr1;
    }

    // Current nesting depth: count of unmatched open brackets from the start
    // of the token vector (strings are single tokens, so their contents are
    // never counted — correct).
    int current_depth() const {
        int d = 0;
        for (size_t i = 0; i < idx; ++i) {
            const auto& t = toks[i];
            if (t.type == ETok::OP) {
                if (t.text == "(" || t.text == "[" || t.text == "{") d++;
                else if (t.text == ")" || t.text == "]" || t.text == "}") d--;
            }
        }
        return d;
    }

    // Scan forward from the current position to the end of the right operand
    // of a short-circuited `and`/`or`. The operand's boundary is: the first
    // token at the enclosing depth that is a sibling operator (or/and/else/...)
    // or a closing bracket that closes the enclosing construct.
    size_t scan_operand_end() const {
        const int base = current_depth();
        int depth = base;
        for (size_t i = idx; i < toks.size(); ++i) {
            const auto& t = toks[i];
            if (t.type == ETok::OP) {
                if (t.text == "(" || t.text == "[" || t.text == "{") { depth++; continue; }
                if (t.text == ")" || t.text == "]" || t.text == "}") {
                    if (depth == base) return i;   // closes the enclosing construct
                    depth--; continue;
                }
                if (depth == base && (t.text == "," || t.text == ":")) return i;
            }
            if (depth == base && t.type == ETok::IDENT) {
                if (t.text == "or" || t.text == "and" || t.text == "else" || t.text == "elif" ||
                    t.text == "endif" || t.text == "endfor" || t.text == "endmacro" ||
                    t.text == "endset" || t.text == "endgeneration" || t.text == "endblock" ||
                    t.text == "endcomment" || t.text == "endfilter" || t.text == "endcall" ||
                    t.text == "if") return i;
            }
        }
        return toks.size();
    }

    Value parse_or() {
        Value v = parse_and();
        while (is_ident("or")) {
            if (truthy(v)) {
                // short-circuit: v is truthy — skip the right operand
                take();
                idx = scan_operand_end();
                continue;
            }
            take();
            v = parse_and();
        }
        return v;
    }

    Value parse_and() {
        Value v = parse_not();
        while (is_ident("and")) {
            if (!truthy(v)) {
                // short-circuit: v is falsy — skip the right operand
                take();
                idx = scan_operand_end();
                continue;
            }
            take();
            v = parse_not();
        }
        return v;
    }

    Value parse_not() {
        if (is_ident("not")) { take(); return Value::boolean(!truthy(parse_not())); }
        return parse_cmp();
    }

    Value parse_cmp() {
        Value v = parse_add();
        for (;;) {
            const ETok& t = peek();
            if (t.type == ETok::OP && (t.text == "==" || t.text == "!=" || t.text == "<" || t.text == "<=" || t.text == ">" || t.text == ">=")) {
                take();
                Value rhs = parse_add();
                v = Value::boolean(compare_values(t.text, v, rhs));
                continue;
            }
            if (is_ident("in")) {
                take();
                Value rhs = parse_add();
                v = Value::boolean(contains_value(rhs, v));
                continue;
            }
            if (is_ident("not") && peek(1).type == ETok::IDENT && peek(1).text == "in") {
                take(); take();
                Value rhs = parse_add();
                v = Value::boolean(!contains_value(rhs, v));
                continue;
            }
            return v;
        }
    }

    // + - are LOOSER than ~ and * // % (jinja2 precedence: parse_math1 > parse_concat > parse_math2)
    Value parse_add() {
        Value v = parse_concat();
        for (;;) {
            if (is_op("+")) { take(); Value rhs = parse_concat(); v = add_values(v, rhs); }
            else if (is_op("-")) { take(); Value rhs = parse_concat(); v = sub_values(v, rhs); }
            else return v;
        }
    }

    Value parse_concat() {
        Value v = parse_mul();
        while (is_op("~")) { take(); Value rhs = parse_mul(); v = concat_values(v, rhs); }
        return v;
    }

    Value parse_mul() {
        Value v = parse_pow();
        for (;;) {
            if (is_op("*")) { take(); Value rhs = parse_pow(); v = mul_values(v, rhs); }
            else if (is_op("/")) { take(); Value rhs = parse_pow(); v = div_values(v, rhs); }
            else if (is_op("%")) { take(); Value rhs = parse_pow(); v = mod_values(v, rhs); }
            else if (is_op("//")) { take(); Value rhs = parse_pow(); v = floordiv_values(v, rhs); }
            else if (is_op("**")) { take(); Value rhs = parse_unary(); v = pow_values(v, rhs); }
            else return v;
        }
    }

    Value parse_pow() {
        Value v = parse_unary();
        // `**` — left operand should be handled above; catch leftover tokens here
        while (is_op("**")) { take(); Value rhs = parse_unary(); v = pow_values(v, rhs); }
        return v;
    }

    Value parse_unary() {
        if (is_op("-")) {
            take();
            Value v = parse_unary();
            double d;
            if (numeric_of(v, d)) return Value::real(-d);
            throw std::runtime_error("chat template: unary - needs a numeric value");
        }
        if (is_op("+")) {
            take();
            return parse_unary();
        }
        return parse_postfix();
    }

    // ---- postfix: primary + subscript/attr/method/filter/test -------------
    Value parse_postfix() {
        Value v = parse_primary();
        for (;;) {
            // filters / tests
            if (is_op("|")) { take(); v = parse_filter(v); continue; }
            if (is_ident("is")) { take(); v = parse_test(v); continue; }
            // attribute access or a method call
            if (is_op(".")) {
                take();
                if (peek().type != ETok::IDENT) fail("expected a name after '.'");
                std::string name = take().text;
                if (is_op("(")) {
                    v = parse_receiver_call(v, name);
                    continue;
                }
                v = field_access(v, name);
                continue;
            }
            if (is_op("[")) {
                take();
                v = bracket_access(v);
                continue;
            }
            if (is_op("(")) {
                // call on a non-name value (e.g. a[0](...)) — not supported
                fail("cannot call on an arbitrary expression");
            }
            return v;
        }
    }

    // Method call on a reachable receiver (string/object methods, e.g. .items(), .split("-")).
    Value parse_receiver_call(const Value& v, const std::string& method_name) {
        take();  // skip '('
        std::vector<Value> args;
        std::map<std::string, Value> kwargs;
        if (!is_op(")")) {
            for (;;) {
                if (peek().type == ETok::IDENT && peek(1).type == ETok::OP && peek(1).text == "=") {
                    std::string kname = take().text; take();
                    kwargs[kname] = parse_condexpr();
                } else {
                    args.push_back(parse_condexpr());
                }
                if (is_op(",")) { take(); continue; }
                break;
            }
        }
        if (!is_op(")")) fail("expected ')' after call arguments");
        take();
        return invoke_receiver_method(v, method_name, args, kwargs);
    }

    // Field access: object attribute, namespace attribute, loop attribute.
    Value field_access(const Value& v, const std::string& name) {
        if (v.type == Value::OBJECT) {
            auto it = v.obj.find(name);
            if (it != v.obj.end()) return it->second;
            // jinja2: attribute access on a missing key → undefined
            return Value::undefined(name);
        }
        if (v.type == Value::UNDEFINED) {
            throw std::runtime_error("chat template: '" + v.hint + "' is undefined");
        }
        // string / number / bool / array / tuple / none: attribute access → undefined
        return Value::undefined(name);
    }

    // ---- subscript -------------------------------------------------------
    Value bracket_access(const Value& v) {
        // caller took '['; idx points at the first content token
        size_t close = idx;
        int depth = 1;
        while (close < toks.size()) {
            const auto& t = toks[close];
            if (t.type == ETok::OP && t.text == "[") depth++;
            else if (t.type == ETok::OP && t.text == "]") { depth--; if (depth == 0) break; }
            close++;
        }
        if (depth != 0) fail("missing ']' in bracket access");

        // count top-level ':' (slice detection)
        int colon_count = 0;
        int d = 0;
        for (size_t i = idx; i < close; ++i) {
            const auto& t = toks[i];
            if (t.type == ETok::OP && (t.text == "(" || t.text == "[" || t.text == "{")) d++;
            else if (t.type == ETok::OP && (t.text == ")" || t.text == "]" || t.text == "}")) d--;
            else if (t.type == ETok::OP && t.text == ":" && d == 0) colon_count++;
        }
        Value result;
        if (colon_count > 0) result = parse_slice_tokens(v, idx, close);
        else result = parse_index_tokens(v, idx, close);
        idx = close; take();
        return result;
    }

    Value parse_index_tokens(const Value& v, size_t start_tok, size_t end_tok) {
        std::vector<ETok> sub(toks.begin() + (std::ptrdiff_t)start_tok, toks.begin() + (std::ptrdiff_t)end_tok);
        sub.push_back({ETok::END, "", 0, 0, false, 0.0});
        ExprParser sp{sub, ctx};
        Value idx_val = sp.parse();
        return apply_index(v, idx_val);
    }

    Value apply_index(const Value& v, const Value& idx) const {
        if (v.type == Value::ARRAY || v.type == Value::TUPLE) {
            int64_t index = to_int_value(idx);
            int64_t n = (int64_t)v.arr.size();
            if (index < 0) index += n;
            if (index < 0 || index >= n) return Value::undefined("[" + render_value_str(idx) + "]");
            return v.arr[static_cast<size_t>(index)];
        }
        if (v.type == Value::STRING) {
            if (idx.type == Value::INT || idx.type == Value::DOUBLE || idx.type == Value::BOOL) {
                int64_t index = to_int_value(idx);
                int64_t n = (int64_t)v.s.size();
                if (index < 0) index += n;
                if (index < 0 || index >= n) return Value::undefined("[" + render_value_str(idx) + "]");
                const char* p = v.s.c_str() + index;
                const char* bend = v.s.c_str() + n;
                size_t byte_len = 1;
                const unsigned char c = (unsigned char)*p;
                if (c < 0x80) byte_len = 1;
                else if (c < 0xE0) byte_len = 2;
                else if (c < 0xF0) byte_len = 3;
                else byte_len = 4;
                if (p + byte_len > bend) byte_len = 1;
                return Value::string(std::string(p, byte_len));
            }
            return Value::undefined("[" + render_value_str(idx) + "]");
        }
        if (v.type == Value::OBJECT) {
            if (idx.type == Value::STRING) {
                auto it = v.obj.find(idx.s);
                if (it == v.obj.end()) return Value::undefined(idx.s);
                return it->second;
            }
            return Value::undefined("[" + render_value_str(idx) + "]");
        }
        if (v.type == Value::UNDEFINED) {
            throw std::runtime_error("chat template: '" + v.hint + "' is undefined");
        }
        return Value::undefined("[" + render_value_str(idx) + "]");
    }

    Value parse_slice_tokens(const Value& v, size_t start_tok, size_t end_tok) {
        // split the content at top-level ':'
        std::vector<std::vector<ETok>> parts;
        std::vector<ETok> cur;
        int d = 0;
        for (size_t i = start_tok; i < end_tok; ++i) {
            const auto& t = toks[i];
            if (t.type == ETok::OP && (t.text == "(" || t.text == "[" || t.text == "{")) d++;
            else if (t.type == ETok::OP && (t.text == ")" || t.text == "]" || t.text == "}")) d--;
            else if (t.type == ETok::OP && t.text == ":" && d == 0) { parts.push_back(cur); cur.clear(); continue; }
            cur.push_back(t);
        }
        parts.push_back(cur);
        if (parts.size() > 3) fail("slice step is not supported (use `a[start:end]`)");
        Value start{Value::none()}, end{Value::none()}, step{Value::integer(1)};
        bool has_start = false, has_end = false, has_step = false;
        for (size_t i = 0; i < parts.size(); ++i) {
            if (parts[i].empty()) continue;
            std::vector<ETok> sub = parts[i];
            sub.push_back({ETok::END, "", 0, 0, false, 0.0});
            ExprParser sp{sub, ctx};
            Value v2 = sp.parse();
            if (i == 0) { start = v2; has_start = true; }
            else if (i == 1) { end = v2; has_end = true; }
            else { step = v2; has_step = true; }
        }
        int64_t n = 0;
        bool is_string = false;
        if (v.type == Value::ARRAY || v.type == Value::TUPLE) n = (int64_t)v.arr.size();
        else if (v.type == Value::STRING) { n = (int64_t)v.s.size(); is_string = true; }
        else {
            return Value::undefined("[..]");
        }
        // Python slice semantics (start/stop/step defaults + negative normalization)
        int64_t st = has_step ? to_int_value(step) : 1;
        if (st == 0) fail("slice step cannot be zero");
        int64_t s = has_start ? to_int_value(start) : (st < 0 ? n - 1 : 0);
        int64_t e = has_end ? to_int_value(end) : (st < 0 ? -1 : n);
        if (s < 0) s += n;
        if (has_end && e < 0) e += n;   // explicit negative stop normalizes; default -1 stays
        if (st > 0) {
            if (s < 0) s = 0;
            if (s > n) s = n;
            if (e < 0) e = 0;
            if (e > n) e = n;
        } else {
            if (s < 0) s = 0;
            if (s > n - 1) s = n - 1;
            // e: default -1 (stops below 0); explicit normalized value is clamped to [0, n]
            if (e < -1) e = -1;
            if (e > n) e = n;
        }
        Value out = Value::array();
        if (is_string) {
            std::string joined;
            if (st > 0) {
                for (int64_t k = s; k < e; k += st) {
                    const char* p = v.s.c_str() + k;
                    size_t blen = utf8_len((unsigned char)*p);
                    if (p + blen > v.s.c_str() + n) blen = 1;
                    joined += std::string(p, blen);
                }
            } else {
                for (int64_t k = s; k > e; k += st) {
                    const char* p = v.s.c_str() + k;
                    size_t blen = utf8_len((unsigned char)*p);
                    if (p + blen > v.s.c_str() + n) blen = 1;
                    joined += std::string(p, blen);
                }
            }
            return Value::string(joined);
        }
        if (st > 0) {
            for (int64_t k = s; k < e; k += st) out.arr.push_back(v.arr[static_cast<size_t>(k)]);
        } else {
            for (int64_t k = s; k > e; k += st) out.arr.push_back(v.arr[static_cast<size_t>(k)]);
        }
        return out;
    }

    // ---- filters ----------------------------------------------------------
    Value parse_filter(const Value& v) {
        if (peek().type != ETok::IDENT) fail("expected a filter name after '|'");
        std::string name = take().text;
        std::vector<Value> args;
        std::map<std::string, Value> kwargs;
        if (is_op("(")) {
            take();
            if (!is_op(")")) {
                for (;;) {
                    // kwarg or positional
                    if (peek().type == ETok::IDENT && peek(1).type == ETok::OP && peek(1).text == "=") {
                        std::string kname = take().text; take();
                        kwargs[kname] = parse_condexpr();
                    } else {
                        args.push_back(parse_condexpr());
                    }
                    if (is_op(",")) { take(); continue; }
                    break;
                }
            }
            if (!is_op(")")) fail("expected ')' after filter arguments");
            take();
        }
        return apply_filter(name, v, args, kwargs);
    }

    // ---- tests -----------------------------------------------------------
    Value parse_test(const Value& v) {
        bool negated = false;
        if (is_ident("not")) { take(); negated = true; }
        if (peek().type != ETok::IDENT) fail("expected a test name after 'is'");
        std::string name = take().text;
        std::vector<Value> args;
        if (is_op("(")) {
            take();
            if (!is_op(")")) {
                for (;;) {
                    args.push_back(parse_condexpr());
                    if (is_op(",")) { take(); continue; }
                    break;
                }
            }
            if (!is_op(")")) fail("expected ')' after test arguments");
            take();
        } else {
            // bare argument: parse_primary + parse_postfix (single arg)
            // jinja2: `v is test arg` where arg is ONE primary value
            if (peek().type != ETok::END && !(is_op(")") || is_op("]") || is_op("}") || is_ident("else") || is_ident("or") || is_ident("and"))) {
                args.push_back(parse_postfix());
            }
        }
        Value result = evaluate_test(name, v, args);
        if (negated) return Value::boolean(!result.b);
        return result;
    }

    // ---- literals and identifiers ------------------------------------------
    Value parse_primary() {
        const ETok& t = take();
        if (t.type == ETok::STRING) return Value::string(t.text);
        if (t.type == ETok::NUMBER) {
            if (t.is_int) return Value::integer((int64_t)std::llround(t.num));
            return Value::real(t.num);
        }
        if (t.type == ETok::IDENT) {
            const std::string& txt = t.text;
            if (txt == "true" || txt == "True") return Value::boolean(true);
            if (txt == "false" || txt == "False") return Value::boolean(false);
            if (txt == "none" || txt == "None") return Value::none();
            // a call: name( args )
            if (is_op("(")) {
                take();
                std::vector<Value> args;
                std::map<std::string, Value> kwargs;
                if (!is_op(")")) {
                    for (;;) {
                        if (peek().type == ETok::IDENT && peek(1).type == ETok::OP && peek(1).text == "=") {
                            std::string kname = take().text; take();
                            kwargs[kname] = parse_condexpr();
                        } else {
                            args.push_back(parse_condexpr());
                        }
                        if (is_op(",")) { take(); continue; }
                        break;
                    }
                }
                if (!is_op(")")) fail("expected ')' after call arguments");
                take();
                return call_builtin_or_macro(txt, args, kwargs);
            }
            return ctx.lookup(txt);
        }
        if (t.type == ETok::OP && t.text == "(") return parse_paren_or_tuple();
        if (t.type == ETok::OP && t.text == "[") return parse_list();
        if (t.type == ETok::OP && t.text == "{") return parse_dict();
        if (t.type == ETok::END) fail("unexpected end of expression");
        fail("unexpected '" + t.text + "' in expression");
    }

    // (a, b) → tuple; (a) → parenthesized expr
    Value parse_paren_or_tuple() {
        // caller took '('; idx points at the first content token
        size_t close = idx;
        int depth = 1;
        while (close < toks.size()) {
            const auto& t = toks[close];
            if (t.type == ETok::OP && t.text == "(") depth++;
            else if (t.type == ETok::OP && t.text == ")") { depth--; if (depth == 0) break; }
            close++;
        }
        if (depth != 0) fail("missing ')'");
        // content tokens: the slice between the parens
        std::vector<ETok> content_toks(toks.begin() + (std::ptrdiff_t)idx, toks.begin() + (std::ptrdiff_t)close);
        // split at top-level commas
        std::vector<std::vector<ETok>> parts;
        std::vector<ETok> cur;
        int d = 0;
        for (size_t i = 0; i < content_toks.size(); ++i) {
            const auto& t = content_toks[i];
            if (t.type == ETok::OP && (t.text == "(" || t.text == "[" || t.text == "{")) d++;
            else if (t.type == ETok::OP && (t.text == ")" || t.text == "]" || t.text == "}")) d--;
            else if (d == 0 && t.type == ETok::OP && t.text == ",") { parts.push_back(cur); cur.clear(); continue; }
            cur.push_back(t);
        }
        // flush trailing part (trailing comma gives us an empty final part)
        if (!cur.empty()) parts.push_back(cur);
        // trailing comma: parts has one element followed by an empty final part
        bool trailing_comma = false;
        if (parts.size() > 1 && parts.back().empty()) { trailing_comma = true; parts.pop_back(); }
        if (parts.empty()) {
            // (empty) — no value: None
            idx = close; take(); return Value::none();
        }
        if (parts.size() == 1 && !trailing_comma) {
            // single parenthesized expression (not a tuple)
            Value out = parse_single_expr(parts[0]);
            idx = close; take(); return out;
        }
        // tuple: single element + trailing comma, or multi-element
        Value out{Value::tuple()};
        for (const auto& p : parts) {
            if (p.empty()) continue;
            out.arr.push_back(parse_single_expr(p));
        }
        idx = close; take(); return out;
    }

    Value parse_single_expr(const std::vector<ETok>& sub_toks) {
        std::vector<ETok> sub = sub_toks;
        sub.push_back({ETok::END, "", 0, 0, false, 0.0});
        ExprParser sp{sub, ctx};
        return sp.parse();
    }

    Value parse_list() {
        // scan to matching ']'
        size_t close = idx;
        int depth = 1;
        while (close < toks.size()) {
            const auto& t = toks[close];
            if (t.type == ETok::OP && (t.text == "[" || t.text == "(" || t.text == "{")) depth++;
            else if (t.type == ETok::OP && (t.text == "]" || t.text == ")" || t.text == "}")) depth--;
            if (depth == 0) break;
            close++;
        }
        if (depth != 0) fail("missing ']' in list literal");
        std::vector<ETok> content_toks(toks.begin() + (std::ptrdiff_t)idx, toks.begin() + (std::ptrdiff_t)close);
        // split at top-level commas
        std::vector<std::vector<ETok>> parts;
        std::vector<ETok> cur;
        int d = 0;
        for (size_t i = 0; i < content_toks.size(); ++i) {
            const auto& t = content_toks[i];
            if (t.type == ETok::OP && (t.text == "[" || t.text == "(" || t.text == "{")) d++;
            else if (t.type == ETok::OP && (t.text == "]" || t.text == ")" || t.text == "}")) d--;
            else if (d == 0 && t.type == ETok::OP && t.text == ",") { parts.push_back(cur); cur.clear(); continue; }
            cur.push_back(t);
        }
        if (!cur.empty()) parts.push_back(cur);
        Value out = Value::array();
        for (const auto& p : parts) {
            if (p.empty()) continue;
            out.arr.push_back(parse_single_expr(p));
        }
        idx = close; take();
        return out;
    }

    Value parse_dict() {
        // scan to matching '}'
        size_t close = idx;
        int depth = 1;
        while (close < toks.size()) {
            const auto& t = toks[close];
            if (t.type == ETok::OP && (t.text == "{" || t.text == "[" || t.text == "(")) depth++;
            else if (t.type == ETok::OP && (t.text == "}" || t.text == "]" || t.text == ")")) depth--;
            if (depth == 0) break;
            close++;
        }
        if (depth != 0) fail("missing '}' in dict literal");
        std::vector<ETok> content_toks(toks.begin() + (std::ptrdiff_t)idx, toks.begin() + (std::ptrdiff_t)close);
        // split at top-level commas
        std::vector<std::vector<ETok>> parts;
        std::vector<ETok> cur;
        int d = 0;
        for (size_t i = 0; i < content_toks.size(); ++i) {
            const auto& t = content_toks[i];
            if (t.type == ETok::OP && (t.text == "{" || t.text == "[" || t.text == "(")) d++;
            else if (t.type == ETok::OP && (t.text == "}" || t.text == "]" || t.text == ")")) d--;
            else if (d == 0 && t.type == ETok::OP && t.text == ",") { parts.push_back(cur); cur.clear(); continue; }
            cur.push_back(t);
        }
        if (!cur.empty()) parts.push_back(cur);
        Value out = Value::object();
        for (const auto& p : parts) {
            if (p.empty()) continue;
            // find top-level ':'
            size_t colon_idx = std::string::npos;
            int d2 = 0;
            for (size_t i = 0; i < p.size(); ++i) {
                const auto& t = p[i];
                if (t.type == ETok::OP && (t.text == "{" || t.text == "[" || t.text == "(")) d2++;
                else if (t.type == ETok::OP && (t.text == "}" || t.text == "]" || t.text == ")")) d2--;
                else if (d2 == 0 && t.type == ETok::OP && t.text == ":") { colon_idx = i; break; }
            }
            if (colon_idx == std::string::npos) fail("dict literal expects key: value pairs");
            // key must be a string literal
            std::vector<ETok> key_toks(p.begin(), p.begin() + (std::ptrdiff_t)colon_idx);
            std::vector<ETok> key_sub = key_toks;
            key_sub.push_back({ETok::END, "", 0, 0, false, 0.0});
            ExprParser ks{key_sub, ctx};
            Value key = ks.parse_or();
            if (key.type != Value::STRING) fail("dict literal keys must be strings");
            std::vector<ETok> val_toks(p.begin() + (std::ptrdiff_t)colon_idx + 1, p.end());
            if (val_toks.empty()) fail("dict literal expects a value");
            std::vector<ETok> val_sub = val_toks;
            val_sub.push_back({ETok::END, "", 0, 0, false, 0.0});
            ExprParser vs{val_sub, ctx};
            Value val = vs.parse_or();
            out.obj[key.s] = val;
        }
        idx = close; take();
        return out;
    }

    // Method call on a receiver (string/object/namespace/loop).
    Value invoke_receiver_method(const Value& v, const std::string& method, const std::vector<Value>& args, const std::map<std::string, Value>&) {
        return invoke_method(v, method, args);
    }

    // Builtin functions (namespace, range, raise_exception, strftime_now) and macro calls.
    Value call_builtin_or_macro(const std::string& name, const std::vector<Value>& args, const std::map<std::string, Value>& kwargs) {
        if (name == "namespace") {
            // jinja2: namespace() takes kwargs (or a positional object)
            Value out = Value::object();
            if (!args.empty()) {
                if (args[0].type == Value::OBJECT) out = args[0];
                else throw std::runtime_error("namespace: positional argument must be a mapping");
            }
            for (const auto& [k, val] : kwargs) out.obj[k] = val;
            return out;
        }
        if (name == "raise_exception") {
            std::string msg = args.empty() ? "" : render_value_str(args[0]);
            throw std::runtime_error("chat template: " + msg);
        }
        if (name == "range") {
            int64_t start = 0, stop = 0, step = 1;
            if (args.size() == 1) { stop = to_int_value(args[0]); }
            else if (args.size() == 2) { start = to_int_value(args[0]); stop = to_int_value(args[1]); }
            else if (args.size() == 3) {
                start = to_int_value(args[0]); stop = to_int_value(args[1]); step = to_int_value(args[2]);
            } else {
                throw std::runtime_error("range: expects 1-3 arguments");
            }
            if (step == 0) throw std::runtime_error("range: step cannot be zero");
            Value out = Value::array();
            if (step > 0) {
                for (int64_t k = start; k < stop; k += step) out.arr.push_back(Value::integer(k));
            } else {
                for (int64_t k = start; k > stop; k += step) out.arr.push_back(Value::integer(k));
            }
            return out;
        }
        if (name == "strftime_now") {
            std::string fmt = args.empty() ? "%Y-%m-%d" : render_value_str(args[0]);
            return Value::string(strftime_now_fmt(fmt));
        }
        if (name == "dict") {
            Value out = Value::object();
            for (const auto& [k, val] : kwargs) out.obj[k] = val;
            return out;
        }
        // macro call — look up the macro table
        auto it = ctx.macro_table.find(name);
        if (it != ctx.macro_table.end()) {
            return invoke_macro(ctx, it->second, args, kwargs);
        }
        throw std::runtime_error(std::string("chat template: unknown function '") + name + "'");
    }
};

// ---------------------------------------------------------------------------
// Filters / tests / builtins / macros
// ---------------------------------------------------------------------------

static Value truncate_str(const std::string& s, size_t n) {
    if (s.size() <= n) return Value::string(s);
    return Value::string(s.substr(0, n));
}

static Value safe_mark(Value v, bool mark = true) {
    if (v.type == Value::STRING) v.safe = mark;
    return v;
}

static bool value_string_equal(const Value& a, const Value& b) {
    return a.type == Value::STRING && b.type == Value::STRING && a.s == b.s;
}

static std::string pad_chars(const std::string& s, size_t width, char ch, bool left) {
    if (s.size() >= width) return s;
    std::string out = s;
    while (out.size() < width) {
        if (left) out = std::string(1, ch) + out;
        else out = out + std::string(1, ch);
    }
    return out;
}

static Value apply_filter(const std::string& name, const Value& v, const std::vector<Value>& args, const std::map<std::string, Value>& kwargs) {
    if (name == "trim") {
        std::string chars;
        if (!args.empty() && args[0].type == Value::STRING) chars = args[0].s;
        else chars = " \t\n\r";
        if (v.type != Value::STRING) return Value::none();
        return Value::string(strip_chars(v.s, chars));
    }
    if (name == "lstrip") {
        std::string chars = " \t\n\r";
        if (!args.empty() && args[0].type == Value::STRING) chars = args[0].s;
        if (v.type != Value::STRING) return Value::none();
        return Value::string(lstrip_chars(v.s, chars));
    }
    if (name == "rstrip") {
        std::string chars = " \t\n\r";
        if (!args.empty() && args[0].type == Value::STRING) chars = args[0].s;
        if (v.type != Value::STRING) return Value::none();
        return Value::string(rstrip_chars(v.s, chars));
    }
    if (name == "replace") {
        if (v.type != Value::STRING) throw std::runtime_error("filter replace: not a string");
        if (args.size() < 2 || args[0].type != Value::STRING || args[1].type != Value::STRING)
            throw std::runtime_error("filter replace: needs two string arguments");
        const std::string from = args[0].s, to = args[1].s;
        if (from.empty()) return v;
        std::string out = v.s;
        size_t pos = 0;
        while ((pos = out.find(from, pos)) != std::string::npos) {
            out.replace(pos, from.size(), to);
            pos += to.size();
        }
        return Value::string(out);
    }
    if (name == "upper") {
        if (v.type == Value::STRING) return Value::string(upper_s(v.s));
        return Value::string(upper_s(render_value_str(v)));
    }
    if (name == "lower") {
        if (v.type == Value::STRING) return Value::string(lower_s(v.s));
        return Value::string(lower_s(render_value_str(v)));
    }
    if (name == "capitalize") {
        std::string r = render_value_str(v);
        if (!r.empty()) { r[0] = (char)std::toupper((unsigned char)r[0]); for (size_t i = 1; i < r.size(); ++i) r[i] = (char)std::tolower((unsigned char)r[i]); }
        return Value::string(r);
    }
    if (name == "title") {
        std::string r = render_value_str(v);
        bool word_start = true;
        for (size_t i = 0; i < r.size(); ++i) {
            char c = r[i];
            if (std::isspace((unsigned char)c) || c == '-' || c == '_' || c == '(' || c == ')' || c == '{' || c == '}' || c == '<' || c == '>') {
                word_start = true;
                r[i] = (char)std::tolower((unsigned char)c);
            } else {
                if (word_start) { r[i] = (char)std::toupper((unsigned char)c); word_start = false; }
                else r[i] = (char)std::tolower((unsigned char)c);
            }
        }
        return Value::string(r);
    }
    if (name == "length") {
        if (v.type == Value::ARRAY || v.type == Value::TUPLE || v.type == Value::STRING || v.type == Value::OBJECT)
            return Value::integer((int64_t)length_of_value(v));
        if (v.type == Value::UNDEFINED) return Value::integer(0);
        throw std::runtime_error("filter length: not a string/array/object");
    }
    if (name == "join") {
        std::string sep = "";
        std::string attr_path;
        if (!args.empty() && args[0].type == Value::STRING) sep = args[0].s;
        if (kwargs.count("attribute") && kwargs.at("attribute").type == Value::STRING) attr_path = kwargs.at("attribute").s;
        if (v.type != Value::ARRAY && v.type != Value::TUPLE)
            throw std::runtime_error("filter join: not an array");
        std::string out;
        for (size_t i = 0; i < v.arr.size(); ++i) {
            Value item = v.arr[i];
            if (!attr_path.empty()) item = resolve_attr_path(item, attr_path);
            if (i) out += sep;
            out += render_value_str(item);
        }
        return Value::string(out);
    }
    if (name == "first") {
        if (v.type == Value::ARRAY || v.type == Value::TUPLE) {
            if (v.arr.empty()) return Value::undefined("No first item, sequence was empty.");
            return v.arr.front();
        }
        if (v.type == Value::STRING && !v.s.empty()) {
            size_t blen = utf8_len((unsigned char)v.s[0]);
            return Value::string(v.s.substr(0, blen));
        }
        return Value::undefined("No first item, sequence was empty.");
    }
    if (name == "last") {
        if (v.type == Value::ARRAY || v.type == Value::TUPLE) {
            if (v.arr.empty()) return Value::undefined("No last item, sequence was empty.");
            return v.arr.back();
        }
        if (v.type == Value::STRING && !v.s.empty()) {
            size_t i = v.s.size();
            while (i > 0 && (static_cast<unsigned char>(v.s[i - 1]) & 0xC0) == 0x80) i--;
            return Value::string(v.s.substr(i));
        }
        return Value::undefined("No last item, sequence was empty.");
    }
    if (name == "default") {
        Value default_value = args.empty() ? Value::string("") : args.at(0);
        bool boolean = false;
        if (args.size() >= 2 && args.at(1).type == Value::BOOL) boolean = args.at(1).b;
        if (kwargs.count("boolean") && kwargs.at("boolean").type == Value::BOOL) boolean = kwargs.at("boolean").b;
        if (v.type == Value::UNDEFINED || (boolean && !truthy(v))) return default_value;
        return v;
    }
    if (name == "tojson") {
        int indent = -1;
        bool sort_keys = true;
        std::string seps_item = ", ", seps_kv = ": ";
        bool ensure_ascii = true;
        for (const auto& [k, val] : kwargs) {
            if (k == "indent") indent = (int)to_int_value(val);
            else if (k == "sort_keys") sort_keys = truthy(val);
            else if (k == "separators") {
                if (val.type == Value::TUPLE && val.arr.size() == 2 && val.arr[0].type == Value::STRING && val.arr[1].type == Value::STRING) {
                    seps_item = val.arr[0].s; seps_kv = val.arr[1].s;
                } else throw std::runtime_error("filter tojson: separators must be a 2-string tuple");
            } else if (k == "ensure_ascii") ensure_ascii = truthy(val);
            else throw std::runtime_error("filter tojson: unsupported keyword '" + k + "'");
        }
        // indent with a non-zero indent switches to pretty-printing and 2-space unit
        JsonWriter w{indent, sort_keys, ensure_ascii, seps_item, seps_kv};
        Value s = v; s.safe = true;
        return safe_mark(Value::string(w.dump(s, 0)), true);
    }
    if (name == "dictsort") {
        bool case_sensitive = false;
        std::string by = "key";
        bool reverse = false;
        if (!args.empty() && args[0].type == Value::BOOL) case_sensitive = args[0].b;
        if (kwargs.count("case_sensitive") && kwargs.at("case_sensitive").type == Value::BOOL) case_sensitive = kwargs.at("case_sensitive").b;
        if (!args.empty() && args.size() >= 2 && args[1].type == Value::STRING) by = args[1].s;
        if (kwargs.count("by") && kwargs.at("by").type == Value::STRING) by = kwargs.at("by").s;
        if (kwargs.count("reverse") && kwargs.at("reverse").type == Value::BOOL) reverse = kwargs.at("reverse").b;
        if (v.type != Value::OBJECT) throw std::runtime_error("filter dictsort: not a mapping");
        if (by != "key" && by != "value") throw std::runtime_error("filter dictsort: by must be 'key' or 'value'");
        std::vector<std::pair<std::string, Value>> items(v.obj.begin(), v.obj.end());
        auto sort_key = [&](const std::pair<std::string, Value>& it) -> std::string {
            if (by == "key") return case_sensitive ? it.first : lower_s(it.first);
            if (it.second.type == Value::STRING) return case_sensitive ? it.second.s : lower_s(it.second.s);
            return render_value_str(it.second);
        };
        std::sort(items.begin(), items.end(), [&](const std::pair<std::string, Value>& a, const std::pair<std::string, Value>& b) {
            return reverse ? sort_key(a) > sort_key(b) : sort_key(a) < sort_key(b);
        });
        Value out = Value::array();
        for (const auto& [k, val] : items) {
            Value pair = Value::array();
            pair.arr.push_back(Value::string(k));
            pair.arr.push_back(val);
            out.arr.push_back(pair);
        }
        return out;
    }
    if (name == "safe") {
        if (v.type == Value::STRING) { Value r = v; r.safe = true; return r; }
        return v;
    }
    if (name == "string") {
        if (v.type == Value::STRING) { Value r = v; r.safe = v.safe; return r; }
        return Value::string(render_value_str(v));
    }
    if (name == "min" || name == "max") {
        std::string attr_path;
        bool case_sensitive = false;
        if (!args.empty() && args[0].type == Value::BOOL) case_sensitive = args[0].b;
        if (kwargs.count("case_sensitive") && kwargs.at("case_sensitive").type == Value::BOOL) case_sensitive = kwargs.at("case_sensitive").b;
        if (kwargs.count("attribute") && kwargs.at("attribute").type == Value::STRING) attr_path = kwargs.at("attribute").s;
        if (v.type != Value::ARRAY && v.type != Value::TUPLE) throw std::runtime_error("filter " + name + ": not a sequence");
        if (v.arr.empty()) return Value::undefined("No aggregated item, sequence was empty.");
        auto key_of = [&](const Value& item) -> Value {
            if (attr_path.empty()) return item;
            return resolve_attr_path(item, attr_path);
        };
        Value best = key_of(v.arr.front());
        for (size_t i = 1; i < v.arr.size(); ++i) {
            Value cur = key_of(v.arr[i]);
            bool better;
            if (best.type == Value::STRING && cur.type == Value::STRING) {
                std::string a = case_sensitive ? best.s : lower_s(best.s);
                std::string b = case_sensitive ? cur.s : lower_s(cur.s);
                better = name == "min" ? (a < b) : (a > b);
            } else {
                double bd = 0, cd = 0;
                if (numeric_of(best, bd) && numeric_of(cur, cd))
                    better = name == "min" ? (bd < cd) : (bd > cd);
                else
                    better = name == "min" ? (render_value_str(best) < render_value_str(cur)) : (render_value_str(best) > render_value_str(cur));
            }
            if (better) best = cur;
        }
        return best;
    }
    if (name == "map") {
        // two forms: map('filter_name', arg, ...) or map(attribute='path')
        if (kwargs.count("attribute")) {
            std::string attr_path = kwargs.at("attribute").type == Value::STRING ? kwargs.at("attribute").s : render_value_str(kwargs.at("attribute"));
            Value out = Value::array();
            if (v.type != Value::ARRAY && v.type != Value::TUPLE) return out;
            for (const auto& item : v.arr) {
                Value resolved = resolve_attr_path(item, attr_path);
                out.arr.push_back(resolved);
            }
            return out;
        }
        if (args.empty() || args[0].type != Value::STRING) throw std::runtime_error("filter map: requires a filter name or attribute=");
        std::string filter_name = args[0].s;
        std::vector<Value> filter_args(args.begin() + 1, args.end());
        if (v.type != Value::ARRAY && v.type != Value::TUPLE) return Value::array();
        Value out = Value::array();
        for (const auto& item : v.arr) {
            Value mapped = apply_filter(filter_name, item, filter_args, {});
            out.arr.push_back(mapped);
        }
        return out;
    }
    if (name == "items") {
        Value out = Value::array();
        if (v.type == Value::OBJECT) {
            for (const auto& [k, val] : v.obj) {
                Value pair = Value::array();
                pair.arr.push_back(Value::string(k));
                pair.arr.push_back(val);
                out.arr.push_back(pair);
            }
        } else if (v.type == Value::UNDEFINED) {
            // undefined → empty iterator
        } else {
            throw std::runtime_error("filter items: not a mapping");
        }
        return out;
    }
    if (name == "list") {
        Value out = Value::array();
        if (v.type == Value::ARRAY || v.type == Value::TUPLE) {
            for (const auto& item : v.arr) out.arr.push_back(item);
        } else if (v.type == Value::STRING) {
            // list of chars? jinja2 list(str) yields chars — keep for parity
            size_t i = 0;
            while (i < v.s.size()) {
                size_t blen = utf8_len((unsigned char)v.s[i]);
                out.arr.push_back(Value::string(v.s.substr(i, blen)));
                i += blen;
            }
        } else if (v.type == Value::OBJECT) {
            for (const auto& [k, val] : v.obj) out.arr.push_back(Value::string(k));
        } else if (v.type == Value::UNDEFINED) {
            // empty
        } else {
            throw std::runtime_error("filter list: not iterable");
        }
        return out;
    }
    if (name == "int") {
        int base = 10;
        if (args.size() >= 2 && args[1].type == Value::INT) base = (int)args[1].i;
        double d;
        if (numeric_of(v, d)) return Value::integer((int64_t)std::llround(d));
        if (v.type == Value::STRING) {
            try {
                if (base == 16) return Value::integer((int64_t)std::strtoll(v.s.c_str(), nullptr, 16));
                if (base == 8) return Value::integer((int64_t)std::strtoll(v.s.c_str(), nullptr, 8));
                if (base == 2) return Value::integer((int64_t)std::strtoll(v.s.c_str(), nullptr, 2));
                return Value::integer((int64_t)std::strtoll(v.s.c_str(), nullptr, 10));
            } catch (const std::exception&) {
                return Value::integer(0);
            }
        }
        return Value::integer(0);
    }
    if (name == "float") {
        double d;
        if (numeric_of(v, d)) return Value::real(d);
        return Value::real(0.0);
    }
    if (name == "selectattr") {
        if (args.empty() || args[0].type != Value::STRING) throw std::runtime_error("filter selectattr: requires an attribute name");
        std::string attr_path = args[0].s;
        if (args.size() < 2 || args[1].type != Value::STRING) throw std::runtime_error("filter selectattr: requires a test name");
        std::string test_name = args[1].s;
        std::vector<Value> test_args(args.begin() + 2, args.end());
        if (v.type != Value::ARRAY && v.type != Value::TUPLE) throw std::runtime_error("filter selectattr: not a sequence");
        Value out = Value::array();
        for (const auto& item : v.arr) {
            Value attr = resolve_attr_path(item, attr_path);
            Value pass = evaluate_test(test_name, attr, test_args);
            if (pass.b) out.arr.push_back(item);
        }
        return out;
    }
    if (name == "sort") {
        // simplified: sort by key string (like dictsort)
        bool reverse = false;
        if (!args.empty() && args[0].type == Value::BOOL) reverse = args[0].b;
        if (v.type != Value::ARRAY && v.type != Value::TUPLE) throw std::runtime_error("filter sort: not a sequence");
        std::vector<Value> items(v.arr.begin(), v.arr.end());
        std::sort(items.begin(), items.end(), [&](const Value& a, const Value& b) {
            if (a.type == Value::STRING && b.type == Value::STRING) {
                return reverse ? a.s > b.s : a.s < b.s;
            }
            double ad = 0, bd = 0;
            if (numeric_of(a, ad) && numeric_of(b, bd)) return reverse ? ad > bd : ad < bd;
            return reverse ? render_value_str(a) > render_value_str(b) : render_value_str(a) < render_value_str(b);
        });
        Value out = Value::array();
        for (auto& it : items) out.arr.push_back(it);
        return out;
    }
    if (name == "reverse") {
        Value out = Value::array();
        if (v.type == Value::STRING) return Value::string(std::string(v.s.rbegin(), v.s.rend()));
        if (v.type != Value::ARRAY && v.type != Value::TUPLE) throw std::runtime_error("filter reverse: not an array");
        for (auto it = v.arr.rbegin(); it != v.arr.rend(); ++it) out.arr.push_back(*it);
        return out;
    }
    throw std::runtime_error(std::string("chat template: unsupported filter '") + name + "'");
}

static Value resolve_attr_path(const Value& item, const std::string& path) {
    std::vector<std::string> parts;
    size_t start = 0;
    for (size_t i = 0; i <= path.size(); ++i) {
        if (i == path.size() || path[i] == '.') {
            parts.push_back(path.substr(start, i - start));
            start = i + 1;
        }
    }
    Value cur = item;
    for (const auto& p : parts) {
        if (cur.type == Value::ARRAY || cur.type == Value::TUPLE) {
            int64_t idx = -1;
            try { idx = std::atoll(p.c_str()); } catch (...) { }
            // jinja2 numeric parts in paths are looked up as integers
            try {
                size_t endpos = 0;
                int64_t n = std::atoll(p.c_str());
                (void)endpos;
                idx = n;
            } catch (...) { }
            if (idx < 0) {
                // try as object key
                if (cur.type == Value::OBJECT) { auto it = cur.obj.find(p); if (it == cur.obj.end()) return Value::undefined(p); return it->second; }
                return Value::undefined(p);
            }
            if (idx < 0 || idx >= (int64_t)cur.arr.size()) return Value::undefined(p);
            cur = cur.arr[static_cast<size_t>(idx)];
        } else if (cur.type == Value::OBJECT) {
            auto it = cur.obj.find(p);
            if (it == cur.obj.end()) return Value::undefined(p);
            cur = it->second;
        } else {
            return Value::undefined(p);
        }
    }
    return cur;
}

static std::string lstrip_chars(const std::string& s, const std::string& chars) {
    size_t a = 0;
    auto is_char = [&](char c) { return chars.find(c) != std::string::npos; };
    while (a < s.size() && is_char(s[a])) a++;
    return s.substr(a);
}

static std::string rstrip_chars(const std::string& s, const std::string& chars) {
    size_t b = s.size();
    auto is_char = [&](char c) { return chars.find(c) != std::string::npos; };
    while (b > 0 && is_char(s[b - 1])) b--;
    return s.substr(0, b);
}

static int length_of_value(const Value& v) {
    switch (v.type) {
        case Value::STRING: return (int)v.s.size();
        case Value::ARRAY: case Value::TUPLE: return (int)v.arr.size();
        case Value::OBJECT: return (int)v.obj.size();
        default: return 0;
    }
}

static bool is_numeric_type(Value::Type t) { return t == Value::INT || t == Value::DOUBLE || t == Value::BOOL; }

static Value evaluate_test(const std::string& name, const Value& v, const std::vector<Value>& args) {
    if (name == "defined") return Value::boolean(v.type != Value::UNDEFINED);
    if (name == "undefined") return Value::boolean(v.type == Value::UNDEFINED);
    if (name == "none") return Value::boolean(v.type == Value::NONE);
    if (name == "boolean") return Value::boolean(v.type == Value::BOOL);
    if (name == "true") return Value::boolean(v.type == Value::BOOL && v.b);
    if (name == "false") return Value::boolean(v.type == Value::BOOL && !v.b);
    if (name == "integer") return Value::boolean(v.type == Value::INT);
    if (name == "float") return Value::boolean(v.type == Value::DOUBLE);
    if (name == "number") return Value::boolean(v.type == Value::INT || v.type == Value::DOUBLE || v.type == Value::BOOL);
    if (name == "string") return Value::boolean(v.type == Value::STRING);
    if (name == "mapping") return Value::boolean(v.type == Value::OBJECT);
    if (name == "sequence") return Value::boolean(v.type == Value::ARRAY || v.type == Value::TUPLE || v.type == Value::STRING);
    if (name == "iterable") {
        switch (v.type) {
            case Value::STRING: case Value::ARRAY: case Value::TUPLE: case Value::OBJECT: case Value::UNDEFINED:
                return Value::boolean(true);
            default: return Value::boolean(false);
        }
    }
    if (name == "escaped") return Value::boolean(v.type == Value::STRING && v.safe);
    if (name == "sameas") {
        if (args.empty()) throw std::runtime_error("test sameas: missing argument");
        return Value::boolean(deep_equal(v, args[0]));
    }
    if (name == "in") {
        if (args.empty()) throw std::runtime_error("test in: missing argument");
        return Value::boolean(contains_value(args[0], v));
    }
    if (name == "divisibleby") {
        if (args.empty()) throw std::runtime_error("test divisibleby: missing argument");
        double ad = 0, bd = 0;
        if (numeric_of(v, ad) && numeric_of(args[0], bd) && bd != 0.0)
            return Value::boolean(std::fmod(ad, bd) == 0.0);
        return Value::boolean(false);
    }
    if (name == "odd") {
        double d; if (numeric_of(v, d)) return Value::boolean((int64_t)d % 2 == 1);
        return Value::boolean(false);
    }
    if (name == "even") {
        double d; if (numeric_of(v, d)) return Value::boolean((int64_t)d % 2 == 0);
        return Value::boolean(false);
    }
    if (name == "lower") {
        std::string r = render_value_str(v);
        return Value::boolean(r.size() == lower_s(r).size() && r == lower_s(r));
    }
    if (name == "upper") {
        std::string r = render_value_str(v);
        return Value::boolean(r.size() == upper_s(r).size() && r == upper_s(r) && r.size() > 0);
    }
    if (name == "callable") return Value::boolean(false);
    if (name == "filter") return Value::boolean(false);  // unknown to this renderer
    if (name == "test") return Value::boolean(false);
    if (name == "==" || name == "eq" || name == "equalto") {
        if (args.empty()) throw std::runtime_error("test eq: missing argument");
        return Value::boolean(deep_equal(v, args[0]));
    }
    if (name == "!=" || name == "ne" || name == "notequalto") {
        if (args.empty()) throw std::runtime_error("test ne: missing argument");
        return Value::boolean(!deep_equal(v, args[0]));
    }
    if (name == "gt" || name == ">" || name == "greaterthan") {
        if (args.empty()) throw std::runtime_error("test gt: missing argument");
        return Value::boolean(compare_values(">", v, args[0]));
    }
    if (name == "lt" || name == "<" || name == "lessthan") {
        if (args.empty()) throw std::runtime_error("test lt: missing argument");
        return Value::boolean(compare_values("<", v, args[0]));
    }
    if (name == "ge" || name == ">=") {
        if (args.empty()) throw std::runtime_error("test ge: missing argument");
        return Value::boolean(compare_values(">=", v, args[0]));
    }
    if (name == "le" || name == "<=") {
        if (args.empty()) throw std::runtime_error("test le: missing argument");
        return Value::boolean(compare_values("<=", v, args[0]));
    }
    throw std::runtime_error("chat template: unknown test '" + name + "'");
}

// ---------------------------------------------------------------------------
// Receiver methods (object/string) — invoke_method
// ---------------------------------------------------------------------------
static Value invoke_method(const Value& v, const std::string& method, const std::vector<Value>& args) {
    if (v.type == Value::STRING) {
        if (method == "startswith") {
            if (args.empty() || args[0].type != Value::STRING) throw std::runtime_error("startswith: expected a string argument");
            return Value::boolean(v.s.size() >= args[0].s.size() && v.s.substr(0, args[0].s.size()) == args[0].s);
        }
        if (method == "endswith") {
            if (args.empty() || args[0].type != Value::STRING) throw std::runtime_error("endswith: expected a string argument");
            return Value::boolean(v.s.size() >= args[0].s.size() && v.s.substr(v.s.size() - args[0].s.size()) == args[0].s);
        }
        if (method == "split") {
            std::string sep = " ";
            bool has_sep = false;
            if (!args.empty() && args[0].type == Value::STRING) { sep = args[0].s; has_sep = true; }
            Value out = Value::array();
            if (!has_sep) {
                // split on any whitespace run
                size_t i = 0;
                while (i < v.s.size()) {
                    while (i < v.s.size() && (v.s[i] == ' ' || v.s[i] == '\t' || v.s[i] == '\n' || v.s[i] == '\r')) i++;
                    if (i >= v.s.size()) break;
                    size_t start = i;
                    while (i < v.s.size() && !(v.s[i] == ' ' || v.s[i] == '\t' || v.s[i] == '\n' || v.s[i] == '\r')) i++;
                    out.arr.push_back(Value::string(v.s.substr(start, i - start)));
                }
            } else if (sep.empty()) {
                for (size_t i = 0; i < v.s.size(); ++i) out.arr.push_back(Value::string(std::string(1, v.s[i])));
            } else {
                size_t pos = 0;
                while (true) {
                    size_t found = v.s.find(sep, pos);
                    if (found == std::string::npos) { out.arr.push_back(Value::string(v.s.substr(pos))); break; }
                    out.arr.push_back(Value::string(v.s.substr(pos, found - pos)));
                    pos = found + sep.size();
                }
            }
            return out;
        }
        if (method == "rsplit") {
            std::string sep = " ";
            if (!args.empty() && args[0].type == Value::STRING) sep = args[0].s;
            Value out = Value::array();
            if (sep.empty()) {
                for (size_t i = 0; i < v.s.size(); ++i) out.arr.push_back(Value::string(std::string(1, v.s[i])));
                return out;
            }
            std::vector<std::string> collected;
            size_t end_pos = v.s.size();
            while (end_pos > 0) {
                size_t found = v.s.rfind(sep, end_pos - 1);
                if (found == std::string::npos) break;
                collected.push_back(v.s.substr(found + sep.size(), end_pos - found - sep.size()));
                end_pos = found;
            }
            collected.push_back(v.s.substr(0, end_pos));
            for (auto it = collected.rbegin(); it != collected.rend(); ++it)
                out.arr.push_back(Value::string(*it));
            return out;
        }
        if (method == "rstrip") {
            std::string chars = " \t\n\r";
            if (!args.empty() && args[0].type == Value::STRING) chars = args[0].s;
            return Value::string(rstrip_chars(v.s, chars));
        }
        if (method == "lstrip") {
            std::string chars = " \t\n\r";
            if (!args.empty() && args[0].type == Value::STRING) chars = args[0].s;
            return Value::string(lstrip_chars(v.s, chars));
        }
        if (method == "strip") {
            std::string chars = " \t\n\r";
            if (!args.empty() && args[0].type == Value::STRING) chars = args[0].s;
            return Value::string(strip_chars(v.s, chars));
        }
        if (method == "replace") {
            if (args.size() < 2 || args[0].type != Value::STRING || args[1].type != Value::STRING)
                throw std::runtime_error("replace: needs two string arguments");
            std::string out = v.s;
            const std::string& from = args[0].s;
            const std::string& to = args[1].s;
            if (from.empty()) return v;
            size_t pos = 0;
            while ((pos = out.find(from, pos)) != std::string::npos) {
                out.replace(pos, from.size(), to);
                pos += to.size();
            }
            return Value::string(out);
        }
        if (method == "count") {
            if (args.empty() || args[0].type != Value::STRING) throw std::runtime_error("count: expected a string argument");
            const std::string& needle = args[0].s;
            if (needle.empty()) return Value::integer(0);
            int64_t c = 0; size_t pos = 0;
            while ((pos = v.s.find(needle, pos)) != std::string::npos) { c++; pos += needle.size(); }
            return Value::integer(c);
        }
        if (method == "upper") return Value::string(upper_s(v.s));
        if (method == "lower") return Value::string(lower_s(v.s));
        if (method == "title") {
            std::string r = v.s;
            bool word_start = true;
            for (size_t i = 0; i < r.size(); ++i) {
                char c = r[i];
                if (std::isspace((unsigned char)c) || c == '-' || c == '_' || c == '(' || c == ')' || c == '{' || c == '}' || c == '<' || c == '>') {
                    word_start = true;
                    r[i] = (char)std::tolower((unsigned char)c);
                } else {
                    if (word_start) { r[i] = (char)std::toupper((unsigned char)c); word_start = false; }
                    else r[i] = (char)std::tolower((unsigned char)c);
                }
            }
            return Value::string(r);
        }
        throw std::runtime_error(std::string("chat template: unsupported string method '") + method + "'");
    }
    if (v.type == Value::OBJECT) {
        if (method == "items") {
            Value out = Value::array();
            for (const auto& [k, val] : v.obj) {
                Value pair = Value::array();
                pair.arr.push_back(Value::string(k));
                pair.arr.push_back(val);
                out.arr.push_back(pair);
            }
            return out;
        }
        if (method == "keys") {
            Value out = Value::array();
            for (const auto& [k, val] : v.obj) out.arr.push_back(Value::string(k));
            return out;
        }
        if (method == "values") {
            Value out = Value::array();
            for (const auto& [k, val] : v.obj) out.arr.push_back(val);
            return out;
        }
        if (method == "get") {
            if (args.empty() || args[0].type != Value::STRING)
                throw std::runtime_error("get: expected a string key");
            auto it = v.obj.find(args[0].s);
            if (it != v.obj.end()) return it->second;
            if (args.size() >= 2) return args[1];
            // jinja2: dict.get returns None for a missing key
            return Value::none();
        }
        if (method == "has_key" || method == "contains") {
            if (args.empty() || args[0].type != Value::STRING) return Value::boolean(false);
            return Value::boolean(v.obj.count(args[0].s) == 1);
        }
        throw std::runtime_error(std::string("chat template: unsupported object method '") + method + "'");
    }
    if (v.type == Value::UNDEFINED) {
        throw std::runtime_error("chat template: '" + v.hint + "' is undefined");
    }
    throw std::runtime_error(std::string("chat template: unsupported method '") + method + "'");
}

// strftime_now: current local date rendered with common strftime specs.
static std::string strftime_now_fmt(const std::string& fmt) {
    auto now = std::chrono::system_clock::now();
    auto time_t = std::chrono::system_clock::to_time_t(now);
    std::tm tmv{};
    #ifdef _WIN32
        localtime_s(&tmv, &time_t);
    #else
        localtime_r(&time_t, &tmv);
    #endif
    std::string out;
    for (size_t i = 0; i < fmt.size(); ++i) {
        if (fmt[i] != '%' || i + 1 >= fmt.size()) { out += fmt[i]; continue; }
        switch (fmt[i + 1]) {
            case 'Y': { char b[8]; std::snprintf(b, sizeof(b), "%04d", tmv.tm_year + 1900); out += b; i++; break; }
            case 'y': { char b[8]; std::snprintf(b, sizeof(b), "%02d", tmv.tm_year % 100); out += b; i++; break; }
            case 'm': { char b[8]; std::snprintf(b, sizeof(b), "%02d", tmv.tm_mon + 1); out += b; i++; break; }
            case 'd': { char b[8]; std::snprintf(b, sizeof(b), "%02d", tmv.tm_mday); out += b; i++; break; }
            case 'H': { char b[8]; std::snprintf(b, sizeof(b), "%02d", tmv.tm_hour); out += b; i++; break; }
            case 'M': { char b[8]; std::snprintf(b, sizeof(b), "%02d", tmv.tm_min); out += b; i++; break; }
            case 'S': { char b[8]; std::snprintf(b, sizeof(b), "%02d", tmv.tm_sec); out += b; i++; break; }
            case 'w': { char b[8]; std::snprintf(b, sizeof(b), "%d", tmv.tm_wday); out += b; i++; break; }
            case 'j': {
                // day of year
                std::tm year_start = tmv;
                year_start.tm_yday = 0; year_start.tm_mday = 1; year_start.tm_hour = 0; year_start.tm_min = 0; year_start.tm_sec = 0;
                auto ns = std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::from_time_t(std::mktime(&tmv)) - std::chrono::system_clock::from_time_t(std::mktime(&year_start))).count();
                int day_of_year = static_cast<int>(ns / 86400) + 1;
                char b[8]; std::snprintf(b, sizeof(b), "%03d", day_of_year); out += b; i++;
                break;
            }
            case 'T': { char b[16]; std::snprintf(b, sizeof(b), "%02d:%02d:%02d", tmv.tm_hour, tmv.tm_min, tmv.tm_sec); out += b; i++; break; }
            case 'F': { char b[16]; std::snprintf(b, sizeof(b), "%04d-%02d-%02d", tmv.tm_year + 1900, tmv.tm_mon + 1, tmv.tm_mday); out += b; i++; break; }
            case 'c': { char b[32]; std::snprintf(b, sizeof(b), "%04d-%02d-%02d %02d:%02d:%02d", tmv.tm_year + 1900, tmv.tm_mon + 1, tmv.tm_mday, tmv.tm_hour, tmv.tm_min, tmv.tm_sec); out += b; i++; break; }
            case 'A': { char b[9]; std::snprintf(b, sizeof(b), "%s", tmv.tm_hour >= 12 ? "PM" : "AM"); out += b; i++; break; }
            case 'p': { char b[3]; std::snprintf(b, sizeof(b), "%s", tmv.tm_hour >= 12 ? "pm" : "am"); out += b; i++; break; }
            case 'n': out += '\n'; i++; break;
            case 't': out += '\t'; i++; break;
            case '%': out += '%'; i++; break;
            default:
                throw std::runtime_error(std::string("chat template: unsupported strftime specifier '%") + fmt[i + 1] + "'");
        }
    }
    return out;
}


// ---------------------------------------------------------------------------
// Macro invocation + the tree Evaluator
// ---------------------------------------------------------------------------

struct Evaluator {
    EvalCtx& ctx;
    const std::vector<TmplNode>& macros;

    explicit Evaluator(EvalCtx& c, const std::vector<TmplNode>& macro_nodes) : ctx(c), macros(macro_nodes) {}

    std::string eval_nodes(const std::vector<TmplNode>& nodes) {
        std::string out;
        for (const auto& node : nodes) {
            switch (node.kind) {
                case TmplNode::LITERAL:
                    out += node.text;
                    break;
                case TmplNode::EXPR: {
                    ExprParser p{lex_expr(node.text), ctx};
                    Value v;
                    try {
                        v = p.parse();
                    } catch (const std::runtime_error& e) {
                        throw std::runtime_error("in expression `" + node.text + "`: " + e.what());
                    }
                    out += render_value_str(v);
                    break;
                }
                case TmplNode::SET: {
                    ExprParser p{lex_expr(node.expr), ctx};
                    Value v;
                    try {
                        v = p.parse();
                    } catch (const std::runtime_error& e) {
                        throw std::runtime_error("in set `" + node.text + " = " + node.expr + "`: " + e.what());
                    }
                    assign_set(node.text, v);
                    break;
                }
                case TmplNode::BLOCK_SET: {
                    std::string rendered = eval_nodes(node.body);
                    assign_set(node.text, Value::string(rendered));
                    break;
                }
                case TmplNode::FOR:
                    out += eval_for(node);
                    break;
                case TmplNode::IF:
                    out += eval_if(node);
                    break;
                case TmplNode::MACRO:
                    // macro definition — no rendering (it defines a reusable fn)
                    break;
                case TmplNode::GENERATION: {
                    // transparent block: renders its body
                    out += eval_nodes(node.body);
                    break;
                }
                case TmplNode::RAW:
                    out += node.text;
                    break;
            }
        }
        return out;
    }

    std::string eval_if(const TmplNode& node) {
        ExprParser p{lex_expr(node.text), ctx};
        if (truthy(p.parse())) return eval_nodes(node.body);
        for (const auto& [expr, body] : node.elif_branches) {
            ExprParser ep{lex_expr(expr), ctx};
            if (truthy(ep.parse())) return eval_nodes(body);
        }
        return eval_nodes(node.else_body);
    }

    std::string eval_for(const TmplNode& node) {
        ExprParser p{lex_expr(node.expr), ctx};
        Value iterable = p.parse();
        // normalize: strings iterate as single-char segments? (Jinja2: strings iterate char-wise)
        if (iterable.type == Value::STRING) {
            Value chars = Value::array();
            size_t i = 0;
            while (i < iterable.s.size()) {
                size_t blen = utf8_len((unsigned char)iterable.s[i]);
                chars.arr.push_back(Value::string(iterable.s.substr(i, blen)));
                i += blen;
            }
            iterable = chars;
        } else if (iterable.type == Value::OBJECT) {
            Value keys = Value::array();
            for (const auto& [k, val] : iterable.obj) keys.arr.push_back(Value::string(k));
            iterable = keys;
        } else if (iterable.type == Value::NONE) {
            throw std::runtime_error("chat template: 'NoneType' object is not iterable");
        } else if (iterable.type == Value::UNDEFINED) {
            iterable = Value::array();
        } else if (iterable.type != Value::ARRAY && iterable.type != Value::TUPLE) {
            throw std::runtime_error("chat template: {% for %} requires an array, string, or object");
        }
        const int64_t n = (int64_t)iterable.arr.size();
        if (n == 0) {
            return eval_nodes(node.else_body);
        }
        // iterate with `if` filter condition
        std::vector<int64_t> indices;
        for (int64_t i = 0; i < n; ++i) {
            bool pass = true;
            if (!node.filter_cond.empty()) {
                ctx.push();
                // bind loop vars for the filter condition (loop over filtered element)
                set_loop_bindings(node, i, n, iterable, i);
                ExprParser cp{lex_expr(node.filter_cond), ctx};
                pass = truthy(cp.parse());
                ctx.pop();
            } else {
                pass = true;
            }
            if (pass) indices.push_back(i);
        }
        const int64_t filtered_n = (int64_t)indices.size();
        if (filtered_n == 0) return eval_nodes(node.else_body);
        std::string out;
        for (size_t k = 0; k < indices.size(); ++k) {
            int64_t i = indices[k];
            ctx.push();
            set_loop_bindings(node, i, (int64_t)indices.size(), iterable, (int64_t)k);
            assign_loop_prev_next(k, indices.size(), iterable, indices);
            out += eval_nodes(node.body);
            ctx.pop();
        }
        return out;
    }

    // Bind loop variables for iteration i (targets[0] = iterable.arr[i], or unpack pair/tuple)
    void set_loop_bindings(const TmplNode& node, int64_t i, int64_t filtered_n, const Value& iterable, int64_t filtered_pos) {
        if (node.targets.size() == 1) {
            ctx.define(node.targets[0], iterable.arr[static_cast<size_t>(i)]);
        } else {
            const auto& item = iterable.arr[static_cast<size_t>(i)];
            // multi-target: item must be an array/tuple/sequence of the right length
            if (item.type == Value::ARRAY || item.type == Value::TUPLE) {
                if ((size_t)item.arr.size() != node.targets.size())
                    throw std::runtime_error("chat template: {% for %} target arity mismatch");
                for (size_t t = 0; t < node.targets.size(); ++t)
                    ctx.define(node.targets[t], item.arr[t]);
            } else {
                throw std::runtime_error("chat template: {% for %} multi-target unpacking requires a sequence");
            }
        }
        // loop object
        Value loop = Value::object();
        loop.obj["index"] = Value::integer(filtered_pos + 1);
        loop.obj["index0"] = Value::integer(filtered_pos);
        loop.obj["length"] = Value::integer(filtered_n);
        loop.obj["first"] = Value::boolean(filtered_pos == 0);
        loop.obj["last"] = Value::boolean(filtered_pos == filtered_n - 1);
        ctx.define("loop", loop);
    }

    // Attach loop.previtem / loop.nextitem based on the FILTERED iteration sequence.
    void assign_loop_prev_next(size_t filtered_pos, size_t filtered_n, const Value& iterable, const std::vector<int64_t>& indices) {
        Value loop = ctx.lookup("loop");
        Value prev_item {Value::undefined()}, next_item {Value::undefined()};
        if (filtered_pos > 0) prev_item = iterable.arr[static_cast<size_t>(indices[filtered_pos - 1])];
        if (filtered_pos < filtered_n - 1) next_item = iterable.arr[static_cast<size_t>(indices[filtered_pos + 1])];
        loop.obj["previtem"] = prev_item;
        loop.obj["nextitem"] = next_item;
        ctx.define("loop", loop);
    }

    // Inline set: assign to a root or dotted attribute
    void assign_set(const std::string& attr_path, const Value& value) {
        if (attr_path.find('.') == std::string::npos) {
            ctx.define(attr_path, value);
        } else {
            assign_dotted_target(ctx, attr_path, value);
        }
    }

    // Macro invocation with full context access
    Value eval_macro(const EvalCtx::MacroDef& macro, const std::vector<Value>& args, const std::map<std::string, Value>& kwargs) {
        // bind positional + kwarg args
        std::vector<const TmplNode*> defaults;
        std::map<std::string, Value> bound;
        size_t pos = 0;
        for (size_t i = 0; i < macro.params.size(); ++i) {
            const auto& [pname, def] = macro.params[i];
            if (kwargs.count(pname)) { bound[pname] = kwargs.at(pname); continue; }
            if (pos < args.size()) { bound[pname] = args[pos++]; continue; }
            if (!def.text.empty()) {
                // evaluate default in the caller's context
                ExprParser dp{lex_expr(def.text), ctx};
                bound[pname] = dp.parse();
            } else {
                bound[pname] = Value::undefined(pname);
            }
        }
        if (pos < args.size())
            throw std::runtime_error("chat template: macro '" + macro.name + "' takes not more than " + std::to_string(macro.params.size()) + " argument(s)");
        for (const auto& [k, val] : kwargs) {
            if (!bound.count(k))
                throw std::runtime_error("chat template: macro '" + macro.name + "' takes no keyword argument '" + k + "'");
        }
        // evaluate the body in a new frame, layered on the caller's context
        ctx.push();
        for (const auto& [pname, val] : bound) ctx.define(pname, val);
        std::string body = eval_nodes(macro.body);
        ctx.pop();
        return Value::string(body);
    }
};

// Invoke a macro — public entry used by the ExprParser's call_builtin_or_macro.
static Value invoke_macro(const EvalCtx& ctx, const EvalCtx::MacroDef& macro, const std::vector<Value>& args, const std::map<std::string, Value>& kwargs) {
    // Macros evaluate against the SAME context as the caller (messages, loop vars,
    // namespaces), so we call back into the owner Evaluator.
    if (ctx.eval_owner != nullptr) {
        return ctx.eval_owner->eval_macro(macro, args, kwargs);
    }
    // fallback (shouldn't happen in the template render path)
    EvalCtx fresh;
    Evaluator ev(fresh, {});
    return ev.eval_macro(macro, args, kwargs);
}

// ---------------------------------------------------------------------------
// chat_template_kwargs: minimal JSON object parser -> Value.
//
// The server forwards the request's `chat_template_kwargs` field verbatim
// (JSON object text); upstream llama.cpp json::parse's every member into the
// template context (common/chat.cpp, extra_context). Same conversion here,
// into the renderer's own Value model. Accepts exactly what JSON allows:
// objects, arrays, strings (\uXXXX escapes incl. surrogate pairs),
// true/false/null, numbers (integral -> INT, fractional/exponent -> DOUBLE).
// Fails loudly on anything malformed — the kwargs come from a request body,
// a trust boundary.
// ---------------------------------------------------------------------------

struct JsonParser {
    const std::string& s;
    size_t pos = 0;
    int nest = 0;  // recursion depth guard — request bodies are untrusted input
    explicit JsonParser(const std::string& text) : s(text) {}

    [[noreturn]] void fail(const std::string& what) const {
        throw std::runtime_error("chat template: chat_template_kwargs: " + what +
                                 " at offset " + std::to_string(pos));
    }
    void ws() { while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\n' || s[pos] == '\r')) pos++; }
    char peek() { if (pos >= s.size()) fail("unexpected end of JSON"); return s[pos]; }
    void expect(char c) { if (peek() != c) fail(std::string("expected '") + c + "'"); pos++; }

    Value parse() {
        ws();
        Value v = parse_value();
        ws();
        if (pos != s.size()) fail("trailing characters after JSON value");
        return v;
    }

    Value parse_value() {
        ws();  // leading whitespace before any value (every recursion point lands here)
        if (++nest > 64) fail("nesting too deep");
        struct NestGuard { int& n; ~NestGuard() { --n; } } guard{nest};
        char c = peek();
        if (c == '{') return parse_object();
        if (c == '[') return parse_array();
        if (c == '"') return Value::string(parse_string());
        if (s.compare(pos, 4, "true") == 0) { pos += 4; return Value::boolean(true); }
        if (s.compare(pos, 5, "false") == 0) { pos += 5; return Value::boolean(false); }
        if (s.compare(pos, 4, "null") == 0) { pos += 4; return Value::none(); }
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
        fail(std::string("unexpected character '") + c + "'");
    }

    Value parse_object() {
        expect('{');
        Value obj = Value::object();
        ws();
        if (peek() == '}') { pos++; return obj; }
        while (true) {
            ws();
            if (peek() != '"') fail("object key must be a string");
            const std::string key = parse_string();
            ws();
            expect(':');
            obj.obj[key] = parse_value();  // duplicate keys: last wins (JSON convention)
            ws();
            const char c = peek();
            if (c == ',') { pos++; continue; }
            if (c == '}') { pos++; return obj; }
            fail("expected ',' or '}' in object");
        }
    }

    Value parse_array() {
        expect('[');
        Value arr = Value::array();
        ws();
        if (peek() == ']') { pos++; return arr; }
        while (true) {
            arr.arr.push_back(parse_value());
            ws();
            const char c = peek();
            if (c == ',') { pos++; continue; }
            if (c == ']') { pos++; return arr; }
            fail("expected ',' or ']' in array");
        }
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp < 0x80) {
            out += static_cast<char>(cp);
        } else if (cp < 0x800) {
            out += static_cast<char>(0xC0 | (cp >> 6));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        } else if (cp < 0x10000) {
            out += static_cast<char>(0xE0 | (cp >> 12));
            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        } else {
            out += static_cast<char>(0xF0 | (cp >> 18));
            out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        }
    }

    uint32_t parse_hex4() {
        if (pos + 4 > s.size()) fail("truncated \\u escape");
        uint32_t cp = 0;
        for (int i = 0; i < 4; i++) {
            const char c = s[pos++];
            cp <<= 4;
            if (c >= '0' && c <= '9') cp |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') cp |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') cp |= static_cast<uint32_t>(c - 'A' + 10);
            else { pos--; fail("invalid hex digit in \\u escape"); }
        }
        return cp;
    }

    std::string parse_string() {
        expect('"');
        std::string out;
        while (true) {
            if (pos >= s.size()) fail("unterminated string");
            const char c = s[pos++];
            if (c == '"') return out;
            if (c == '\\') {
                if (pos >= s.size()) fail("unterminated escape");
                const char e = s[pos++];
                switch (e) {
                    case '"': out += '"'; break;
                    case '\\': out += '\\'; break;
                    case '/': out += '/'; break;
                    case 'b': out += '\b'; break;
                    case 'f': out += '\f'; break;
                    case 'n': out += '\n'; break;
                    case 'r': out += '\r'; break;
                    case 't': out += '\t'; break;
                    case 'u': {
                        uint32_t cp = parse_hex4();
                        if (cp >= 0xD800 && cp <= 0xDBFF) {
                            // High surrogate: a matching low surrogate must follow.
                            if (pos + 1 < s.size() && s[pos] == '\\' && s[pos + 1] == 'u') {
                                const size_t save = pos;
                                pos += 2;
                                const uint32_t lo = parse_hex4();
                                if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                    cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                                } else {
                                    pos = save;
                                    fail("invalid low surrogate after high surrogate");
                                }
                            } else {
                                fail("lone high surrogate in \\u escape");
                            }
                        } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                            fail("lone low surrogate in \\u escape");
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: fail(std::string("invalid escape '\\") + e + "'");
                }
                continue;
            }
            if (static_cast<unsigned char>(c) < 0x20) fail("unescaped control character in string");
            out += c;
        }
    }

    Value parse_number() {
        const size_t start = pos;
        if (pos < s.size() && s[pos] == '-') pos++;
        while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') pos++;
        bool is_float = false;
        if (pos < s.size() && s[pos] == '.') {
            is_float = true;
            pos++;
            while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') pos++;
        }
        if (pos < s.size() && (s[pos] == 'e' || s[pos] == 'E')) {
            is_float = true;
            pos++;
            if (pos < s.size() && (s[pos] == '+' || s[pos] == '-')) pos++;
            while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') pos++;
        }
        const std::string tok = s.substr(start, pos - start);
        if (!tok.empty() && tok != "-" && tok != ".") {
            if (!is_float) {
                try {
                    size_t end = 0;
                    const long long iv = std::stoll(tok, &end);
                    if (end == tok.size()) return Value::integer(static_cast<int64_t>(iv));
                } catch (const std::exception&) {
                    // out of int64 range — fall through to double
                }
            }
            try {
                size_t end = 0;
                const double dv = std::stod(tok, &end);
                if (end == tok.size()) return Value::real(dv);
            } catch (const std::exception&) {
                // malformed — fail loudly below
            }
        }
        fail("malformed number '" + tok + "'");
    }
};

// The top level must be a JSON object (upstream: json_value(..., json::object())).
static Value parse_template_kwargs(const std::string& text) {
    JsonParser p(text);
    Value v = p.parse();
    if (v.type != Value::OBJECT) {
        throw std::runtime_error("chat template: chat_template_kwargs: top level must be a JSON object");
    }
    return v;
}

// ---------------------------------------------------------------------------
// Public entry points
// ---------------------------------------------------------------------------

}  // namespace

std::string render_chat_template(const std::string& tmpl,
                                 const std::vector<ChatTemplateMessage>& messages,
                                 bool add_generation_prompt,
                                 bool add_special_tokens,
                                 const std::string& template_kwargs_json) {
    if (tmpl.empty()) return "";
    // Jinja2 drops exactly one trailing newline from the template text.
    if (!tmpl.empty() && tmpl.back() == '\n') {
        const std::string trimmed = tmpl.substr(0, tmpl.size() - 1);
        return render_chat_template(trimmed, messages, add_generation_prompt, add_special_tokens,
                                    template_kwargs_json);
    }
    auto raw = tokenize_template(tmpl);
    TemplateParser parser{raw};
    auto nodes = parser.parse_body({"endfor", "endif", "elif", "else", "endset", "endmacro", "endgeneration"});
    if (!parser.at_end()) {
        throw std::runtime_error(std::string("chat template: unexpected {% ") + tag_keyword(parser.take().text) + " %}");
    }

    EvalCtx ctx;
    for (const auto& m : parser.macros) {
        EvalCtx::MacroDef def{m.text, m.params, m.body};
        ctx.macro_table[m.text] = def;
    }

    Value msgs = Value::array();
    for (const auto& m : messages) {
        Value msg = Value::object();
        msg.obj["role"] = Value::string(m.role);
        msg.obj["content"] = Value::string(m.content);
        msgs.arr.push_back(msg);
    }
    ctx.define("messages", msgs);
    ctx.define("add_generation_prompt", Value::boolean(add_generation_prompt));
    ctx.define("add_special_tokens", Value::boolean(add_special_tokens));
    // Extra context from the request's chat_template_kwargs (llama.cpp parity):
    // merged after the built-ins, so same-named kwargs override them.
    if (!template_kwargs_json.empty()) {
        const Value kw = parse_template_kwargs(template_kwargs_json);
        for (const auto& [k, v] : kw.obj) ctx.define(k, v);
    }

    Evaluator ev(ctx, parser.macros);
    ctx.eval_owner = &ev;
    return ev.eval_nodes(nodes);
}

std::string build_chat_prompt(const std::string& chat_template,
                             const std::vector<ChatTemplateMessage>& messages,
                             const std::string& template_kwargs_json) {
    // Legacy hardcoded format: the pre-template behavior.
    std::string hardcoded;
    for (const auto& m : messages) {
        hardcoded += m.role + ": " + m.content + "\n";
    }
    if (chat_template.empty()) return hardcoded;
    try {
        return render_chat_template(chat_template, messages,
                                    /*add_generation_prompt=*/true,
                                    /*add_special_tokens=*/false,
                                    template_kwargs_json);
    } catch (const std::exception&) {
        // Template rendering failed (unsupported construct, malformed tag, ...);
        // the caller keeps the legacy format and logs the reason.
        return hardcoded;
    }
}

}  // namespace tekom
