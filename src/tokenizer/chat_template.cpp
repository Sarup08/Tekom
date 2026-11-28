#include "tekom/tokenizer/chat_template.h"

#include <cctype>
#include <cmath>
#include <cstdlib>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace tekom {
namespace {

// ---------------------------------------------------------------------------
// Values
// ---------------------------------------------------------------------------

struct Value {
    enum Type { NONE, BOOL, INT, DOUBLE, STRING, ARRAY, OBJECT } type = NONE;
    bool b = false;
    int64_t i = 0;
    double d = 0.0;
    std::string s;
    std::vector<Value> arr;
    std::map<std::string, Value> obj;

    static Value none() { return Value{}; }
    static Value boolean(bool v) { Value r; r.type = Value::BOOL; r.b = v; return r; }
    static Value integer(int64_t v) { Value r; r.type = Value::INT; r.i = v; return r; }
    static Value real(double v) { Value r; r.type = Value::DOUBLE; r.d = v; return r; }
    static Value string(std::string v) { Value r; r.type = Value::STRING; r.s = std::move(v); return r; }
    static Value array() { Value r; r.type = Value::ARRAY; return r; }
    static Value object() { Value r; r.type = Value::OBJECT; return r; }
};

inline bool truthy(const Value& v) {
    switch (v.type) {
        case Value::NONE: return false;
        case Value::BOOL: return v.b;
        case Value::INT: return v.i != 0;
        case Value::DOUBLE: return v.d != 0.0;
        case Value::STRING: return !v.s.empty();
        case Value::ARRAY: return !v.arr.empty();
        case Value::OBJECT: return !v.obj.empty();
    }
    return false;
}

inline std::string json_escape(const std::string& s) {
    std::string out = "\"";
    for (char raw : s) {
        const unsigned char c = static_cast<unsigned char>(raw);
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out += static_cast<char>(c);
                }
        }
    }
    out += "\"";
    return out;
}

std::string value_to_json(const Value& v);

inline std::string value_to_string(const Value& v) {
    switch (v.type) {
        case Value::NONE: return "";
        case Value::BOOL: return v.b ? "True" : "False";
        case Value::INT: return std::to_string(v.i);
        case Value::DOUBLE: {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%g", v.d);
            return buf;
        }
        case Value::STRING: return v.s;
        case Value::ARRAY:
        case Value::OBJECT: return value_to_json(v);
    }
    return "";
}

inline std::string value_to_json(const Value& v) {
    switch (v.type) {
        case Value::NONE: return "null";
        case Value::BOOL: return v.b ? "true" : "false";
        case Value::INT: return std::to_string(v.i);
        case Value::DOUBLE: {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%g", v.d);
            return buf;
        }
        case Value::STRING: return json_escape(v.s);
        case Value::ARRAY: {
            std::string out = "[";
            for (size_t i = 0; i < v.arr.size(); ++i) {
                if (i) out += ",";
                out += value_to_json(v.arr[i]);
            }
            out += "]";
            return out;
        }
        case Value::OBJECT: {
            std::string out = "{";
            size_t i = 0;
            for (const auto& [k, val] : v.obj) {
                if (i++) out += ",";
                out += json_escape(k) + ":" + value_to_json(val);
            }
            out += "}";
            return out;
        }
    }
    return "null";
}

inline bool numeric_of(const Value& v, double& out) {
    switch (v.type) {
        case Value::INT: out = static_cast<double>(v.i); return true;
        case Value::DOUBLE: out = v.d; return true;
        case Value::STRING: {
            char* end = nullptr;
            out = std::strtod(v.s.c_str(), &end);
            return end != v.s.c_str() && *end == '\0';
        }
        default: return false;
    }
}

inline int64_t to_int_value(const Value& v) {
    double d;
    if (numeric_of(v, d)) return static_cast<int64_t>(std::llround(d));
    return 0;
}

// ---------------------------------------------------------------------------
// Expression lexer (char-level token vector)
// ---------------------------------------------------------------------------

struct ETok {
    enum Type { END, IDENT, STRING, NUMBER, OP } type = END;
    std::string text;
    size_t pos = 0;
    bool is_int = false;
    double num = 0.0;
};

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
        if (std::isalpha(static_cast<unsigned char>(c)) || c == '_') {
            size_t start = pos;
            while (pos < s.size() && (std::isalnum(static_cast<unsigned char>(s[pos])) || s[pos] == '_')) pos++;
            out.push_back({ETok::IDENT, s.substr(start, pos - start), start, false, 0.0});
            continue;
        }
        if (std::isdigit(static_cast<unsigned char>(c)) ||
            (c == '.' && pos + 1 < s.size() && std::isdigit(static_cast<unsigned char>(s[pos + 1])))) {
            size_t start = pos;
            while (pos < s.size() && (std::isdigit(static_cast<unsigned char>(s[pos])) || s[pos] == '.')) pos++;
            const std::string text = s.substr(start, pos - start);
            const bool dot = text.find('.') != std::string::npos;
            out.push_back({ETok::NUMBER, text, start, !dot, std::stod(text)});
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
                        case 'x':
                            if (pos + 2 < s.size()) {
                                const std::string hex = s.substr(pos + 1, 2);
                                char* endp = nullptr;
                                const long code = std::strtol(hex.c_str(), &endp, 16);
                                if (endp != hex.c_str() && *endp == '\0' && code >= 0 && code <= 0xFF) {
                                    value += static_cast<char>(code);
                                    pos += 2;
                                } else {
                                    value += 'x';
                                }
                            } else {
                                value += 'x';
                            }
                            break;
                        case 'u':
                            if (pos + 4 < s.size()) {
                                const std::string hex = s.substr(pos + 1, 4);
                                char* endp = nullptr;
                                const long code = std::strtol(hex.c_str(), &endp, 16);
                                if (endp != hex.c_str() && *endp == '\0' && code >= 0 && code <= 0xFFFF) {
                                    if (code < 0x80) {
                                        value += static_cast<char>(code);
                                    } else if (code < 0x800) {
                                        value += static_cast<char>(0xC0 | (code >> 6));
                                        value += static_cast<char>(0x80 | (code & 0x3F));
                                    } else if (code < 0x10000) {
                                        value += static_cast<char>(0xE0 | (code >> 12));
                                        value += static_cast<char>(0x80 | ((code >> 6) & 0x3F));
                                        value += static_cast<char>(0x80 | (code & 0x3F));
                                    } else {
                                        value += static_cast<char>(0xF0 | (code >> 18));
                                        value += static_cast<char>(0x80 | ((code >> 12) & 0x3F));
                                        value += static_cast<char>(0x80 | ((code >> 6) & 0x3F));
                                        value += static_cast<char>(0x80 | (code & 0x3F));
                                    }
                                    pos += 4;
                                } else {
                                    value += 'u';
                                }
                            } else {
                                value += 'u';
                            }
                            break;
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
            out.push_back({ETok::STRING, value, start, false, 0.0});
            continue;
        }
        // two-char operators first
        if (pos + 1 < s.size()) {
            const std::string two = s.substr(pos, 2);
            if (two == "==" || two == "!=" || two == "<=" || two == ">=") {
                out.push_back({ETok::OP, two, pos, false, 0.0});
                pos += 2;
                continue;
            }
        }
        switch (c) {
            case '+': case '-': case '*': case '/': case '%': case '~':
            case '<': case '>': case '.': case '(': case ')': case '[': case ']':
            case ':': case ',': case '|': {
                out.push_back({ETok::OP, std::string(1, c), pos, false, 0.0});
                pos++;
                continue;
            }
            default:
                throw std::runtime_error(std::string("chat template: invalid character '") + c + "' in expression at position " + std::to_string(pos));
        }
    }
    out.push_back({ETok::END, "", pos, false, 0.0});
    return out;
}

// ---------------------------------------------------------------------------
// Template AST (parser over the RawTok stream)
// ---------------------------------------------------------------------------

struct TmplNode {
    enum Kind { LITERAL, EXPR, SET, FOR, IF } kind = LITERAL;
    std::string text;    // LITERAL: text; EXPR: expression source; SET: var name;
                        // FOR: loop variable; IF: condition source
    std::string expr;    // FOR: iterable source
    std::vector<TmplNode> body;
    std::vector<TmplNode> else_body;
    std::vector<std::pair<std::string, std::vector<TmplNode>>> elif_branches;  // IF only
    TmplNode() = default;
    explicit TmplNode(Kind k) : kind(k) {}
};

struct RawTok {
    enum Kind { TEXT, EXPR, TAG } kind;
    std::string text;
};

inline std::vector<RawTok> tokenize_template(const std::string& s) {
    std::vector<RawTok> out;
    size_t pos = 0;
    auto is_space = [](char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; };
    while (pos < s.size()) {
        const size_t t_expr = s.find("{{", pos);
        const size_t t_tag = s.find("{%", pos);
        size_t tag = std::string::npos;
        bool is_expr = false;
        if (t_expr != std::string::npos && (t_tag == std::string::npos || t_expr < t_tag)) {
            tag = t_expr; is_expr = true;
        } else if (t_tag != std::string::npos) {
            tag = t_tag;
        }
        if (tag == std::string::npos) {
            out.push_back({RawTok::TEXT, s.substr(pos)});
            return out;
        }
        std::string lit = s.substr(pos, tag - pos);
        pos = tag + 2;
        bool trim_left = false;
        if (pos < s.size() && s[pos] == '-') { trim_left = true; pos++; }
        const std::string close_pat = is_expr ? "}}" : "%}";
        const size_t close = s.find(close_pat, pos);
        if (close == std::string::npos) {
            throw std::runtime_error("chat template: unterminated tag at position " + std::to_string(tag));
        }
        std::string content = s.substr(pos, close - pos);
        bool trim_right = false;
        if (!content.empty() && content.back() == '-') { trim_right = true; content.pop_back(); }
        pos = close + 2;
        if (trim_left) {
            while (!lit.empty() && is_space(lit.back())) lit.pop_back();
        }
        if (!lit.empty()) out.push_back({RawTok::TEXT, lit});
        if (trim_right) {
            while (pos < s.size() && is_space(s[pos])) pos++;
        }
        // trim leading/trailing whitespace from the tag content (the
        // whitespace control handled above owns the surrounding literals)
        auto start = content.find_first_not_of(" \t\n\r");
        if (start == std::string::npos) {
            content.clear();
        } else {
            auto end = content.find_last_not_of(" \t\n\r");
            content = content.substr(start, end - start + 1);
        }
        out.push_back({is_expr ? RawTok::EXPR : RawTok::TAG, content});
    }
    return out;
}

inline std::string tag_keyword(const std::string& content) {
    size_t i = 0;
    while (i < content.size() && (content[i] == ' ' || content[i] == '\t')) i++;
    size_t start = i;
    while (i < content.size() && (std::isalnum(static_cast<unsigned char>(content[i])) || content[i] == '_')) i++;
    return content.substr(start, i - start);
}

inline std::string trim_left_of_right(std::string s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t')) a++;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t')) b--;
    return s.substr(a, b - a);
}

struct TemplateParser {
    const std::vector<RawTok>& toks;
    size_t idx = 0;

    explicit TemplateParser(const std::vector<RawTok>& t) : toks(t) {}

    bool at_end() const { return idx >= toks.size(); }
    const RawTok& peek() const { return toks[idx]; }
    const RawTok& take() { return toks[idx++]; }

    std::vector<TmplNode> parse_body(const std::set<std::string>& end_keywords) {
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
                if (kw == "set") {
                    nodes.push_back(parse_set());
                } else if (kw == "for") {
                    nodes.push_back(parse_for());
                } else if (kw == "if") {
                    nodes.push_back(parse_if());
                } else {
                    throw std::runtime_error(std::string("chat template: unsupported construct {% ") + kw + " %} (supported: if/for/set)");
                }
            }
        }
        return nodes;
    }

    TmplNode parse_set() {
        const RawTok& t = take();
        const std::string rest = t.text;
        const size_t eq = rest.find('=');
        if (eq == std::string::npos) throw std::runtime_error("chat template: {% set %} missing '='");
        std::string head = rest.substr(0, eq);
        // remove the leading "set" keyword
        size_t i = 0;
        while (i < head.size() && head[i] != ' ' && head[i] != '\t') i++;
        head = head.substr(i);
        std::string var = trim_left_of_right(head);
        std::string expr = trim_left_of_right(rest.substr(eq + 1));
        if (var.empty() || expr.empty()) throw std::runtime_error("chat template: {% set %} expects `VAR = EXPR`");
        TmplNode n{TmplNode::SET};
        n.text = var;
        n.expr = expr;
        return n;
    }

    TmplNode parse_for() {
        const RawTok& t = take();
        const std::string rest = t.text;
        const size_t in_pos = rest.find(" in ");
        if (in_pos == std::string::npos) throw std::runtime_error("chat template: {% for %} expects `for VAR in EXPR`");
        std::string head = rest.substr(0, in_pos);
        // strip leading "for" keyword
        size_t i = 0;
        while (i < head.size() && head[i] != ' ' && head[i] != '\t') i++;
        head = head.substr(i);
        std::string var = trim_left_of_right(head);
        std::string source = trim_left_of_right(rest.substr(in_pos + 4));
        if (var.empty() || source.empty()) throw std::runtime_error("chat template: {% for %} expects `for VAR in EXPR`");
        TmplNode n{TmplNode::FOR};
        n.text = var;
        n.expr = source;
        n.body = parse_body({"endfor", "else"});
        if (!at_end() && toks[idx].kind == RawTok::TAG && tag_keyword(toks[idx].text) == "else") {
            take();
            n.else_body = parse_body({"endfor"});
        }
        if (at_end() || toks[idx].kind != RawTok::TAG || tag_keyword(toks[idx].text) != "endfor") {
            throw std::runtime_error("chat template: missing {% endfor %}");
        }
        take();  // endfor
        return n;
    }

    TmplNode parse_if() {
        const RawTok& t = take();
        const std::string rest = t.text;
        size_t i = 0;
        while (i < rest.size() && rest[i] != ' ' && rest[i] != '\t') i++;
        std::string kw = rest.substr(0, i);
        if (kw != "if") throw std::runtime_error("chat template: malformed {% if %}");
        std::string expr = trim_left_of_right(rest.substr(i));
        if (expr.empty()) throw std::runtime_error("chat template: {% if %} requires a condition");
        TmplNode n{TmplNode::IF};
        n.text = expr;
        n.body = parse_body({"elif", "else", "endif"});
        while (!at_end() && toks[idx].kind == RawTok::TAG && tag_keyword(toks[idx].text) == "elif") {
            const RawTok& ek = take();
            std::string erest = trim_left_of_right(ek.text.substr(ek.text.find(' ') + 1));
            auto blk = parse_body({"elif", "else", "endif"});
            if (erest.empty()) throw std::runtime_error("chat template: {% elif %} requires a condition");
            n.elif_branches.emplace_back(erest, std::move(blk));
        }
        if (!at_end() && toks[idx].kind == RawTok::TAG && tag_keyword(toks[idx].text) == "else") {
            take();
            n.else_body = parse_body({"endif"});
        }
        if (at_end() || toks[idx].kind != RawTok::TAG || tag_keyword(toks[idx].text) != "endif") {
            throw std::runtime_error("chat template: missing {% endif %}");
        }
        take();  // endif
        return n;
    }
};

// ---------------------------------------------------------------------------
// Expression evaluation. Each call parses and immediately evaluates.
// ---------------------------------------------------------------------------

struct EvalCtx {
    struct Frame {
        std::map<std::string, Value> vars;
    };
    std::vector<Frame> stack;

    void push() { stack.push_back(Frame{}); }
    void pop() { stack.pop_back(); }

    Value lookup(const std::string& name) const {
        for (auto it = stack.rbegin(); it != stack.rend(); ++it) {
            auto f = it->vars.find(name);
            if (f != it->vars.end()) return f->second;
        }
        return Value::none();
    }

    void define(const std::string& name, const Value& v) {
        stack.back().vars[name] = v;
    }
};

// Small string helpers
static std::string trim_s(const std::string& s) {
    size_t a = 0, b = s.size();
    auto is_space = [](char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; };
    while (a < b && is_space(s[a])) a++;
    while (b > a && is_space(s[b - 1])) b--;
    return s.substr(a, b - a);
}
static std::string ltrim_s(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\n' || s[a] == '\r')) a++;
    return s.substr(a);
}
static std::string rstrip_s(const std::string& s) {
    size_t b = s.size();
    while (b > 0 && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\n' || s[b - 1] == '\r')) b--;
    return s.substr(0, b);
}
static std::string upper_s(const std::string& s) {
    std::string out = s;
    for (char& c : out) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    return out;
}
static std::string lower_s(const std::string& s) {
    std::string out = s;
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

inline Value add_values(const Value& a, const Value& b) {
    if (a.type == Value::STRING || b.type == Value::STRING) {
        if (a.type == Value::ARRAY || a.type == Value::OBJECT || b.type == Value::ARRAY || b.type == Value::OBJECT) {
            throw std::runtime_error("chat template: cannot mix a string with a list/object");
        }
        return Value::string(value_to_string(a) + value_to_string(b));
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
    if (a.type == Value::ARRAY || a.type == Value::OBJECT || b.type == Value::ARRAY || b.type == Value::OBJECT) {
        throw std::runtime_error("chat template: '~' requires two values");
    }
    if (a.type == Value::STRING && b.type == Value::STRING) return Value::string(a.s + b.s);
    double ad = 0, bd = 0;
    if (numeric_of(a, ad) && numeric_of(b, bd)) return Value::real(ad + bd);
    return Value::string(value_to_string(a) + value_to_string(b));
}

inline Value mul_values(const Value& a, const Value& b) {
    if (a.type == Value::STRING && (b.type == Value::INT || b.type == Value::DOUBLE)) {
        double reps = b.type == Value::INT ? static_cast<double>(b.i) : b.d;
        std::string out;
        for (double k = 0; k < reps; ++k) out += a.s;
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

inline Value mod_values(const Value& a, const Value& b) {
    double ad = 0, bd = 0;
    if (numeric_of(a, ad) && numeric_of(b, bd)) {
        if (bd == 0.0) throw std::runtime_error("chat template: modulo by zero");
        return Value::real(std::fmod(ad, bd));
    }
    throw std::runtime_error("chat template: '%' requires two numbers");
}

inline bool value_equal(const Value& a, const Value& b) {
    if (a.type == Value::INT && b.type == Value::INT) return a.i == b.i;
    if (a.type == Value::INT && b.type == Value::DOUBLE) return (double)a.i == b.d;
    if (a.type == Value::DOUBLE && b.type == Value::INT) return a.d == (double)b.i;
    if (a.type == Value::DOUBLE && b.type == Value::DOUBLE) return a.d == b.d;
    if (a.type == Value::STRING && b.type == Value::STRING) return a.s == b.s;
    if (a.type == Value::BOOL && b.type == Value::BOOL) return a.b == b.b;
    if (a.type == Value::NONE && b.type == Value::NONE) return true;
    return false;
}

inline bool compare_values(const std::string& op, const Value& a, const Value& b) {
    if (op == "==" || op == "!=") {
        const bool same = value_equal(a, b);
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
        std::string needle;
        switch (elem.type) {
            case Value::STRING: needle = elem.s; break;
            case Value::INT: needle = std::to_string(elem.i); break;
            case Value::DOUBLE: { char buf[64]; std::snprintf(buf, sizeof(buf), "%g", elem.d); needle = buf; break; }
            case Value::BOOL: needle = elem.b ? "true" : "false"; break;
            default: needle = value_to_string(elem); break;
        }
        return container.s.find(needle) != std::string::npos;
    }
    if (container.type == Value::ARRAY) {
        for (const auto& item : container.arr) {
            if (value_equal(item, elem)) return true;
        }
        return false;
    }
    if (container.type == Value::OBJECT) {
        return container.obj.count(value_to_string(elem)) == 1;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Expression parser (token stream + recursive descent)
// ---------------------------------------------------------------------------

struct ExprParser {
    std::vector<ETok> toks;
    size_t idx = 0;
    EvalCtx& ctx;

    ExprParser(std::vector<ETok> t, EvalCtx& c) : toks(std::move(t)), ctx(c) {}

    const ETok& peek(size_t off = 0) const {
        if (idx + off < toks.size()) return toks[idx + off];
        return toks.back();
    }
    bool at_end() const { return peek().type == ETok::END; }
    const ETok& take() { return toks[idx++]; }
    bool is_op(const std::string& s) const {
        return peek().type == ETok::OP && peek().text == s;
    }
    bool is_ident(const std::string& s) const {
        return peek().type == ETok::IDENT && peek().text == s;
    }

    [[noreturn]] void fail(const std::string& msg) const {
        throw std::runtime_error("chat template: " + msg);
    }

    Value parse() {
        Value v = parse_or();
        if (!at_end()) fail("unexpected '" + peek().text + "' in expression");
        return v;
    }

    Value parse_or() {
        Value v = parse_and();
        while (is_ident("or")) {
            take();
            Value rhs = parse_and();
            v = Value::boolean(truthy(v) || truthy(rhs));
        }
        return v;
    }

    Value parse_and() {
        Value v = parse_not();
        while (is_ident("and")) {
            take();
            Value rhs = parse_not();
            v = Value::boolean(truthy(v) && truthy(rhs));
        }
        return v;
    }

    Value parse_not() {
        if (is_ident("not")) {
            take();
            return Value::boolean(!truthy(parse_not()));
        }
        return parse_cmp();
    }

    Value parse_cmp() {
        Value v = parse_add();
        const ETok& t = peek();
        if (t.type == ETok::OP && (t.text == "==" || t.text == "!=" || t.text == "<" ||
                                   t.text == "<=" || t.text == ">" || t.text == ">=")) {
            take();
            Value rhs = parse_add();
            return Value::boolean(compare_values(t.text, v, rhs));
        }
        if (is_ident("in")) {
            take();
            Value rhs = parse_add();
            return Value::boolean(contains_value(rhs, v));
        }
        if (is_ident("not") && peek(1).type == ETok::IDENT && peek(1).text == "in") {
            take(); take();
            Value rhs = parse_add();
            return Value::boolean(!contains_value(rhs, v));
        }
        return v;
    }

    Value parse_add() {
        Value v = parse_mul();
        for (;;) {
            if (is_op("+")) {
                take();
                Value rhs = parse_mul();
                v = add_values(v, rhs);
            } else if (is_op("-")) {
                take();
                Value rhs = parse_mul();
                v = sub_values(v, rhs);
            } else if (is_op("~")) {
                take();
                Value rhs = parse_mul();
                v = concat_values(v, rhs);
            } else {
                return v;
            }
        }
    }

    Value parse_mul() {
        Value v = parse_unary();
        for (;;) {
            if (is_op("*")) {
                take();
                Value rhs = parse_unary();
                v = mul_values(v, rhs);
            } else if (is_op("/")) {
                take();
                Value rhs = parse_unary();
                v = div_values(v, rhs);
            } else if (is_op("%")) {
                take();
                Value rhs = parse_unary();
                v = mod_values(v, rhs);
            } else {
                return v;
            }
        }
    }

    Value parse_unary() {
        if (is_op("-")) {
            take();
            Value v = parse_unary();
            double d;
            if (numeric_of(v, d)) return Value::real(-d);
            throw std::runtime_error("chat template: unary - needs a numeric value");
        }
        return parse_postfix();
    }

    Value parse_postfix() {
        Value v = parse_primary();
        for (;;) {
            if (is_op(".")) {
                take();
                if (peek().type != ETok::IDENT) fail("expected a name after '.'");
                const std::string name = take().text;
                v = dot_access(v, name);
                continue;
            }
            if (is_op("[")) {
                take();
                v = bracket_access(v);
                continue;
            }
            if (is_op("|")) {
                take();
                v = filter_call(v);
                continue;
            }
            return v;
        }
    }

    Value dot_access(const Value& v, const std::string& name) {
        if (v.type == Value::OBJECT) {
            auto it = v.obj.find(name);
            if (it == v.obj.end()) return Value::none();
            return it->second;
        }
        return Value::none();
    }

    Value bracket_access(const Value& v) {
        // Find the matching ']' (nested '[' counted).
        size_t close = idx;
        int depth = 1;
        while (close < toks.size()) {
            const auto& t = toks[close];
            if (t.type == ETok::OP && t.text == "[") depth++;
            else if (t.type == ETok::OP && t.text == "]") {
                depth--;
                if (depth == 0) break;  // close points AT the ']' token
            }
            close++;
        }
        if (depth != 0) fail("missing ']' in bracket access");
        // content tokens: toks[idx .. close-1]
        bool has_colon = false;
        for (size_t i = idx; i < close; ++i) {
            if (toks[i].type == ETok::OP && toks[i].text == ":") has_colon = true;
        }
        Value result;
        if (has_colon) {
            // slice — split content at the ':' OP tokens.
            std::vector<std::vector<ETok>> parts;
            std::vector<ETok> cur;
            for (size_t i = idx; i < close; ++i) {
                if (toks[i].type == ETok::OP && toks[i].text == ":") {
                    parts.push_back(cur);
                    cur.clear();
                } else {
                    cur.push_back(toks[i]);
                }
            }
            parts.push_back(cur);
            if (parts.size() > 3) fail("slice step is not supported (use `a[start:end]`)");
            std::vector<Value> bounds(parts.size(), Value::none());
            for (size_t i = 0; i < parts.size(); ++i) {
                if (parts[i].empty()) continue;
                std::vector<ETok> sub = parts[i];
                sub.push_back({ETok::END, "", 0, false, 0.0});
                ExprParser sp{sub, ctx};
                bounds[i] = sp.parse_or();
            }
            const int64_t n = v.type == Value::ARRAY ? (int64_t)v.arr.size() : 0;
            bool has_start = bounds[0].type != Value::NONE;
            bool has_end = bounds.size() >= 2 && bounds[1].type != Value::NONE;
            int64_t start = 0, end = n;
            if (has_start) start = to_int_value(bounds[0]);
            if (has_end) end = to_int_value(bounds[1]);
            if (v.type != Value::ARRAY) {
                // slicing a non-array is meaningless — render nothing.
                result = Value::none();
                idx = close;
                return result;
            }
            if (start < 0) start = std::max<int64_t>(0, n + start);
            if (end < 0) end = std::max<int64_t>(0, n + end);
            if (end > n) end = n;
            if (start > end) start = end;
            Value out = Value::array();
            for (int64_t k = start; k < end; ++k) out.arr.push_back(v.arr[static_cast<size_t>(k)]);
            result = out;
        } else {
            const size_t content_start = idx;
            const Value v2 = parse_or();
            // parse_or stopped at ']'; content was consumed.
            if (v2.type == Value::STRING) {
                if (v.type == Value::OBJECT) {
                    auto it = v.obj.find(v2.s);
                    result = (it == v.obj.end()) ? Value::none() : it->second;
                } else {
                    result = Value::none();
                }
            } else if (v2.type == Value::INT || v2.type == Value::DOUBLE || v2.type == Value::BOOL) {
                if (v.type == Value::ARRAY) {
                    int64_t index = to_int_value(v2);
                    if (index < 0) index += (int64_t)v.arr.size();
                    if (index < 0 || index >= (int64_t)v.arr.size()) result = Value::none();
                    else result = v.arr[static_cast<size_t>(index)];
                } else if (v.type == Value::OBJECT) {
                    auto it = v.obj.find(value_to_string(v2));
                    result = (it == v.obj.end()) ? Value::none() : it->second;
                } else {
                    result = Value::none();
                }
            } else {
                // complex expression (e.g. a[x+1]) resolved above; for anything
                // else (array indexing a non-array, etc.) render nothing.
                result = Value::none();
            }
            (void)content_start;
        }
        idx = close;
        take();  // skip ']'
        return result;
    }

    Value filter_call(const Value& v) {
        if (peek().type != ETok::IDENT) fail("expected a filter name after '|'");
        const std::string name = take().text;
        std::vector<Value> args;
        if (is_op("(")) {
            take();
            if (!is_op(")")) {
                args.push_back(parse_or());
                while (is_op(",")) {
                    take();
                    args.push_back(parse_or());
                }
            }
            if (!is_op(")")) fail("expected ')' after filter arguments");
            take();
        }
        if (name == "trim") {
            if (v.type == Value::STRING) return Value::string(trim_s(v.s));
            return v;
        } else if (name == "lstrip") {
            if (v.type == Value::STRING) return Value::string(ltrim_s(v.s));
            return v;
        } else if (name == "rstrip") {
            if (v.type == Value::STRING) return Value::string(rstrip_s(v.s));
            return v;
        } else if (name == "upper") {
            if (v.type == Value::STRING) return Value::string(upper_s(v.s));
            return v;
        } else if (name == "lower") {
            if (v.type == Value::STRING) return Value::string(lower_s(v.s));
            return v;
        } else if (name == "length") {
            if (v.type == Value::ARRAY) return Value::integer((int64_t)v.arr.size());
            if (v.type == Value::OBJECT) return Value::integer((int64_t)v.obj.size());
            if (v.type == Value::STRING) return Value::integer((int64_t)v.s.size());
            fail("filter length: not a string/array/object");
        } else if (name == "join") {
            if (v.type != Value::ARRAY) fail("filter join: not an array");
            std::string sep = "";
            if (args.size() >= 1 && args[0].type == Value::STRING) sep = args[0].s;
            std::string out;
            for (size_t i = 0; i < v.arr.size(); ++i) {
                if (i) out += sep;
                out += value_to_string(v.arr[i]);
            }
            return Value::string(out);
        } else if (name == "first") {
            if (v.type == Value::ARRAY && !v.arr.empty()) return v.arr.front();
            if (v.type == Value::STRING && !v.s.empty()) {
                const unsigned char c = static_cast<unsigned char>(v.s[0]);
                size_t n = 1;
                if (c >= 0xF0) n = 4;
                else if (c >= 0xE0) n = 3;
                else if (c >= 0xC0) n = 2;
                return Value::string(v.s.substr(0, n));
            }
            return Value::none();
        } else if (name == "last") {
            if (v.type == Value::ARRAY && !v.arr.empty()) return v.arr.back();
            if (v.type == Value::STRING && !v.s.empty()) {
                size_t n = v.s.size();
                size_t i = n;
                while (i > 0 && (static_cast<unsigned char>(v.s[i - 1]) & 0xC0) == 0x80) i--;
                return Value::string(v.s.substr(i));
            }
            return Value::none();
        } else if (name == "replace") {
            if (v.type != Value::STRING) fail("filter replace: not a string");
            if (args.size() < 2) fail("filter replace: needs two arguments");
            const std::string& from = args[0].s;
            const std::string& to = args[1].s;
            if (from.empty()) return v;
            std::string out = v.s;
            size_t pos = 0;
            while ((pos = out.find(from, pos)) != std::string::npos) {
                out.replace(pos, from.size(), to);
                pos += to.size();
            }
            return Value::string(out);
        } else if (name == "default") {
            if (truthy(v)) return v;
            if (args.empty()) return Value::string("");
            return args[0];
        }
        throw std::runtime_error(std::string("chat template: unsupported filter '") + name + "'");
    }

    Value parse_primary() {
        const ETok& t = take();
        if (t.type == ETok::STRING) return Value::string(t.text);
        if (t.type == ETok::NUMBER) {
            if (t.is_int) return Value::integer(static_cast<int64_t>(std::llround(t.num)));
            return Value::real(t.num);
        }
        if (t.type == ETok::IDENT) {
            if (t.text == "true") return Value::boolean(true);
            if (t.text == "false") return Value::boolean(false);
            if (t.text == "none" || t.text == "null" || t.text == "undefined") return Value::none();
            return ctx.lookup(t.text);
        }
        if (t.type == ETok::OP && t.text == "(") {
            Value v = parse_or();
            if (!is_op(")")) fail("expected ')'");
            take();
            return v;
        }
        if (t.type == ETok::END) fail("unexpected end of expression");
        fail("unexpected '" + t.text + "' in expression");
    }
};

// ---------------------------------------------------------------------------
// Tree evaluation
// ---------------------------------------------------------------------------

struct Evaluator {
    EvalCtx& ctx;

    std::string eval_nodes(const std::vector<TmplNode>& nodes) {
        std::string out;
        for (const auto& node : nodes) {
            switch (node.kind) {
                case TmplNode::LITERAL:
                    out += node.text;
                    break;
                case TmplNode::EXPR: {
                    ExprParser p{lex_expr(node.text), ctx};
                    out += value_to_string(p.parse());
                    break;
                }
                case TmplNode::SET: {
                    ExprParser p{lex_expr(node.expr), ctx};
                    ctx.define(node.text, p.parse());
                    break;
                }
                case TmplNode::FOR:
                    out += eval_for(node);
                    break;
                case TmplNode::IF:
                    out += eval_if(node);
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
        if (iterable.type == Value::STRING) {
            // Iterate the string's character-ish chunks (UTF-8-safe).
            Value chars = Value::array();
            size_t i = 0;
            while (i < iterable.s.size()) {
                const unsigned char c = static_cast<unsigned char>(iterable.s[i]);
                size_t j;
                if (c < 0x80) j = i + 1;
                else if (c < 0xE0) j = i + 2;
                else if (c < 0xF0) j = i + 3;
                else j = i + 4;
                chars.arr.push_back(Value::string(iterable.s.substr(i, j - i)));
                i = j;
            }
            iterable = chars;
        } else if (iterable.type == Value::OBJECT) {
            // Object iterates its keys (values are the key strings).
            Value keys = Value::array();
            for (const auto& [k, v] : iterable.obj) keys.arr.push_back(Value::string(k));
            iterable = keys;
        }
        if (iterable.type != Value::ARRAY) {
            throw std::runtime_error("chat template: {% for %} requires an array, string, or object");
        }
        const int64_t n = (int64_t)iterable.arr.size();
        if (n == 0) return eval_nodes(node.else_body);
        std::string out;
        for (int64_t i = 0; i < n; ++i) {
            ctx.push();
            ctx.define(node.text, iterable.arr[static_cast<size_t>(i)]);
            Value loop = Value::object();
            loop.obj["index"] = Value::integer(i + 1);
            loop.obj["index0"] = Value::integer(i);
            loop.obj["length"] = Value::integer(n);
            loop.obj["first"] = Value::boolean(i == 0);
            loop.obj["last"] = Value::boolean(i == n - 1);
            ctx.define("loop", loop);
            out += eval_nodes(node.body);
            ctx.pop();
        }
        return out;
    }
};

}  // namespace

std::string build_chat_prompt(const std::string& chat_template,
                             const std::vector<ChatTemplateMessage>& messages) {
    // Legacy hardcoded format: the pre-template behavior.
    std::string hardcoded;
    for (const auto& m : messages) {
        hardcoded += m.role + ": " + m.content + "\n";
    }
    if (chat_template.empty()) return hardcoded;
    try {
        return render_chat_template(chat_template, messages,
                                    /*add_generation_prompt=*/true);
    } catch (const std::exception&) {
        // Template rendering failed (unsupported construct, malformed tag, ...);
        // the caller keeps the legacy format and logs the reason.
        return hardcoded;
    }
}

std::string render_chat_template(const std::string& tmpl,
                                 const std::vector<ChatTemplateMessage>& messages,
                                 bool add_generation_prompt,
                                 bool add_special_tokens) {
    if (tmpl.empty()) return "";
    auto raw = tokenize_template(tmpl);
    TemplateParser parser{raw};
    auto nodes = parser.parse_body({"endfor", "endif", "elif", "else"});
    if (!parser.at_end()) {
        throw std::runtime_error(std::string("chat template: unexpected {% ") + tag_keyword(parser.take().text) + " %}");
    }

    EvalCtx ctx;
    ctx.push();  // bottom frame holds the top-level context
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

    Evaluator ev{ctx};
    return ev.eval_nodes(nodes);
}

}  // namespace tekom
