#pragma once
#include <string>
#include <vector>
#include <map>
#include <variant>
#include <stdexcept>
#include <sstream>
#include <cctype>

namespace tekom {

/**
 * @brief Type-safe JSON value representation.
 *
 * Uses std::variant for zero-overhead, type-safe storage of JSON values.
 * Default-constructed values are null.
 */
class JsonValue {
public:
    using NullType = std::nullptr_t;
    using BoolType = bool;
    using NumberType = double;
    using StringType = std::string;
    using ArrayType = std::vector<JsonValue>;
    using ObjectType = std::map<std::string, JsonValue>;

    using VariantType = std::variant<NullType, BoolType, NumberType, StringType, ArrayType, ObjectType>;

private:
    VariantType data_;

public:
    /**
     * @brief Default constructor initializes to null.
     */
    JsonValue() : data_(NullType{}) {}

    /**
     * @brief Construct from null.
     */
    JsonValue(std::nullptr_t) : data_(NullType{}) {}

    /**
     * @brief Construct from bool.
     */
    JsonValue(bool b) : data_(BoolType{b}) {}

    /**
     * @brief Construct from integer (stored as double).
     */
    template <typename T, typename = std::enable_if_t<std::is_integral_v<T> && !std::is_same_v<T, bool>>>
    JsonValue(T val) : data_(NumberType{static_cast<double>(val)}) {}

    /**
     * @brief Construct from floating-point number.
     */
    JsonValue(double val) : data_(NumberType{val}) {}

    /**
     * @brief Construct from string.
     */
    JsonValue(const std::string& str) : data_(StringType{str}) {}
    JsonValue(std::string&& str) : data_(StringType{std::move(str)}) {}
    JsonValue(const char* str) : data_(StringType{str}) {}

    /**
     * @brief Construct from array.
     */
    JsonValue(std::vector<JsonValue> arr) : data_(std::move(arr)) {}

    /**
     * @brief Construct from object.
     */
    JsonValue(std::map<std::string, JsonValue> obj) : data_(ObjectType{std::move(obj)}) {}

    // --- Type checks ---

    bool is_null() const { return std::holds_alternative<NullType>(data_); }
    bool is_bool() const { return std::holds_alternative<BoolType>(data_); }
    bool is_number() const { return std::holds_alternative<NumberType>(data_); }
    bool is_string() const { return std::holds_alternative<StringType>(data_); }
    bool is_array() const { return std::holds_alternative<ArrayType>(data_); }
    bool is_object() const { return std::holds_alternative<ObjectType>(data_); }

    // --- Type-safe accessors ---

    bool as_bool(bool default_val = false) const {
        if (auto* v = std::get_if<BoolType>(&data_)) return *v;
        return default_val;
    }

    double as_double(double default_val = 0.0) const {
        if (auto* v = std::get_if<NumberType>(&data_)) return *v;
        return default_val;
    }

    int64_t as_int(int64_t default_val = 0) const {
        if (auto* v = std::get_if<NumberType>(&data_)) return static_cast<int64_t>(*v);
        return default_val;
    }

    std::string as_string(const std::string& default_val = "") const {
        if (auto* v = std::get_if<StringType>(&data_)) return *v;
        return default_val;
    }

    const ArrayType& as_array() const {
        if (auto* v = std::get_if<ArrayType>(&data_)) return *v;
        throw std::runtime_error("JsonValue: not an array");
    }

    const ObjectType& as_object() const {
        if (auto* v = std::get_if<ObjectType>(&data_)) return *v;
        throw std::runtime_error("JsonValue: not an object");
    }

    // --- Convenience accessors ---

    /**
     * @brief Access object member by key. Returns null if not found or not an object.
     */
    const JsonValue& operator[](const std::string& key) const {
        static thread_local JsonValue null_value;
        if (auto* v = std::get_if<ObjectType>(&data_)) {
            auto it = v->find(key);
            if (it != v->end()) return it->second;
        }
        return null_value;
    }

    /**
     * @brief Access array element by index. Returns null if out of bounds or not an array.
     */
    const JsonValue& operator[](size_t index) const {
        static thread_local JsonValue null_value;
        if (auto* v = std::get_if<ArrayType>(&data_)) {
            if (index < v->size()) return (*v)[index];
        }
        return null_value;
    }

    /**
     * @brief Check if object contains key.
     */
    bool has_key(const std::string& key) const {
        if (auto* v = std::get_if<ObjectType>(&data_)) {
            return v->count(key) > 0;
        }
        return false;
    }

    /**
     * @brief Get array size or 0 if not an array.
     */
    size_t size() const {
        if (auto* v = std::get_if<ArrayType>(&data_)) return v->size();
        if (auto* v = std::get_if<ObjectType>(&data_)) return v->size();
        return 0;
    }

    // --- Mutation (for parser use) ---

    void set_null() { data_ = NullType{}; }
    void set_bool(bool b) { data_ = BoolType{b}; }
    void set_number(double val) { data_ = NumberType{val}; }
    void set_string(std::string str) { data_ = StringType{std::move(str)}; }
    void set_array(ArrayType arr) { data_ = std::move(arr); }
    void set_object(ObjectType obj) { data_ = std::move(obj); }

    void push_back(const JsonValue& val) {
        if (auto* v = std::get_if<ArrayType>(&data_)) {
            v->push_back(val);
        } else {
            ArrayType new_arr;
            new_arr.push_back(val);
            data_ = std::move(new_arr);
        }
    }

    void set_member(const std::string& key, const JsonValue& val) {
        if (auto* v = std::get_if<ObjectType>(&data_)) {
            (*v)[key] = val;
        } else {
            data_ = ObjectType{{key, val}};
        }
    }
};

/**
 * @brief Recursive-descent JSON parser.
 *
 * Parses JSON strings into JsonValue trees. Throws std::runtime_error on syntax errors.
 */
class JsonParser {
public:
    /**
     * @brief Parse a JSON string.
     * @param json Input JSON string
     * @return Parsed JsonValue tree
     */
    static JsonValue parse(const std::string& json) {
        JsonParser parser(json);
        return parser.parse_value();
    }

private:
    const std::string& data_;
    size_t pos_;
    size_t depth_;

    // Nesting ceiling: real tokenizer.json files are 3-4 levels deep; 256 is a
    // 64x margin, and it bounds the recursive-descent stack on hostile input
    // (a 1M-deep "[[[[..." used to blow the stack -> SIGSEGV, uncatchable).
    static constexpr size_t kMaxDepth = 256;

    explicit JsonParser(const std::string& json) : data_(json), pos_(0), depth_(0) {}

    JsonValue parse_value() {
        if (depth_ > kMaxDepth) {
            throw std::runtime_error("JSON nesting too deep");
        }
        ++depth_;
        struct DepthGuard { size_t* d; ~DepthGuard() { --*d; } } guard{&depth_};
        skip_whitespace();
        if (pos_ >= data_.size()) {
            throw std::runtime_error("Unexpected end of JSON");
        }

        char c = data_[pos_];
        if (c == '"') return parse_string_value();
        if (c == '{') return parse_object();
        if (c == '[') return parse_array();
        if (c == 't' || c == 'f') return parse_bool();
        if (c == 'n') return parse_null();
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) return parse_number();

        throw std::runtime_error(std::string("Unexpected character: '") + c + "'");
    }

    void skip_whitespace() {
        while (pos_ < data_.size() && std::isspace(static_cast<unsigned char>(data_[pos_]))) {
            pos_++;
        }
    }

    JsonValue parse_string_value() {
        std::string str = parse_string();
        return JsonValue(std::move(str));
    }

    std::string parse_string() {
        if (pos_ >= data_.size() || data_[pos_] != '"') {
            throw std::runtime_error("Expected '\"'");
        }
        pos_++; // skip opening quote

        std::string result;
        result.reserve(32);

        while (pos_ < data_.size()) {
            char c = data_[pos_];
            if (c == '"') {
                pos_++; // skip closing quote
                return result;
            }
            if (c == '\\') {
                pos_++;
                if (pos_ >= data_.size()) {
                    throw std::runtime_error("Unterminated escape sequence");
                }
                char esc = data_[pos_];
                switch (esc) {
                    case '"': result += '"'; break;
                    case '\\': result += '\\'; break;
                    case '/': result += '/'; break;
                    case 'b': result += '\b'; break;
                    case 'f': result += '\f'; break;
                    case 'n': result += '\n'; break;
                    case 'r': result += '\r'; break;
                    case 't': result += '\t'; break;
                    case 'u': {
                        // Parse 4 hex digits at pos_+1..pos_+4
                        auto hex4 = [&](size_t at) -> uint32_t {
                            uint32_t v = 0;
                            for (size_t i = 1; i <= 4; i++) {
                                const char hex = data_[at + i];
                                v <<= 4;
                                if (hex >= '0' && hex <= '9')
                                    v |= static_cast<uint32_t>(hex - '0');
                                else if (hex >= 'a' && hex <= 'f')
                                    v |= static_cast<uint32_t>(hex - 'a' + 10);
                                else if (hex >= 'A' && hex <= 'F')
                                    v |= static_cast<uint32_t>(hex - 'A' + 10);
                                else throw std::runtime_error("Invalid hex digit in unicode escape");
                            }
                            return v;
                        };
                        if (pos_ + 4 >= data_.size()) {
                            throw std::runtime_error("Invalid unicode escape");
                        }
                        uint32_t codepoint = hex4(pos_);
                        pos_ += 4;
                        // UTF-16 surrogate pair: a high surrogate (D800..DBFF)
                        // immediately followed by \uDC00..\uDFFF combines into
                        // one astral code point (JSON escapes astral chars this
                        // way, e.g. emoji as \ud83d\ude00).
                        if (codepoint >= 0xD800 && codepoint <= 0xDBFF &&
                            pos_ + 6 < data_.size() &&
                            data_[pos_ + 1] == '\\' && data_[pos_ + 2] == 'u') {
                            const uint32_t lo = hex4(pos_ + 2);
                            if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                codepoint = 0x10000 + ((codepoint - 0xD800) << 10) + (lo - 0xDC00);
                                pos_ += 6;  // pos_ is at the high surrogate's last hex digit
                            }
                        }
                        // UTF-8 encoding (1-4 bytes)
                        if (codepoint < 0x80) {
                            result += static_cast<char>(codepoint);
                        } else if (codepoint < 0x800) {
                            result += static_cast<char>(0xC0 | (codepoint >> 6));
                            result += static_cast<char>(0x80 | (codepoint & 0x3F));
                        } else if (codepoint < 0x10000) {
                            result += static_cast<char>(0xE0 | (codepoint >> 12));
                            result += static_cast<char>(0x80 | ((codepoint >> 6) & 0x3F));
                            result += static_cast<char>(0x80 | (codepoint & 0x3F));
                        } else {
                            result += static_cast<char>(0xF0 | (codepoint >> 18));
                            result += static_cast<char>(0x80 | ((codepoint >> 12) & 0x3F));
                            result += static_cast<char>(0x80 | ((codepoint >> 6) & 0x3F));
                            result += static_cast<char>(0x80 | (codepoint & 0x3F));
                        }
                        break;
                    }
                    default:
                        throw std::runtime_error(std::string("Invalid escape sequence: \\") + esc);
                }
                pos_++;
            } else {
                result += c;
                pos_++;
            }
        }

        throw std::runtime_error("Unterminated string");
    }

    JsonValue parse_number() {
        size_t start = pos_;
        if (data_[pos_] == '-') pos_++;
        while (pos_ < data_.size() && std::isdigit(static_cast<unsigned char>(data_[pos_]))) pos_++;
        if (pos_ < data_.size() && data_[pos_] == '.') {
            pos_++;
            while (pos_ < data_.size() && std::isdigit(static_cast<unsigned char>(data_[pos_]))) pos_++;
        }
        if (pos_ < data_.size() && (data_[pos_] == 'e' || data_[pos_] == 'E')) {
            pos_++;
            if (pos_ < data_.size() && (data_[pos_] == '+' || data_[pos_] == '-')) pos_++;
            while (pos_ < data_.size() && std::isdigit(static_cast<unsigned char>(data_[pos_]))) pos_++;
        }

        std::string num_str = data_.substr(start, pos_ - start);
        try {
            double val = std::stod(num_str);
            return JsonValue(val);
        } catch (...) {
            throw std::runtime_error("Invalid number: " + num_str);
        }
    }

    JsonValue parse_bool() {
        if (data_.substr(pos_, 4) == "true") {
            pos_ += 4;
            return JsonValue(true);
        }
        if (data_.substr(pos_, 5) == "false") {
            pos_ += 5;
            return JsonValue(false);
        }
        throw std::runtime_error("Invalid boolean literal");
    }

    JsonValue parse_null() {
        if (data_.substr(pos_, 4) == "null") {
            pos_ += 4;
            return JsonValue(nullptr);
        }
        throw std::runtime_error("Invalid null literal");
    }

    JsonValue parse_array() {
        if (pos_ >= data_.size() || data_[pos_] != '[') {
            throw std::runtime_error("Expected '['");
        }
        pos_++; // skip '['
        skip_whitespace();

        JsonValue arr(JsonValue::ArrayType{});

        if (pos_ < data_.size() && data_[pos_] == ']') {
            pos_++;
            return arr;
        }

        while (true) {
            arr.push_back(parse_value());
            skip_whitespace();
            if (pos_ >= data_.size()) {
                throw std::runtime_error("Unterminated array");
            }
            if (data_[pos_] == ']') {
                pos_++;
                return arr;
            }
            if (data_[pos_] != ',') {
                throw std::runtime_error("Expected ',' or ']' in array");
            }
            pos_++; // skip ','
            skip_whitespace();
        }
    }

    JsonValue parse_object() {
        if (pos_ >= data_.size() || data_[pos_] != '{') {
            throw std::runtime_error("Expected '{'");
        }
        pos_++; // skip '{'
        skip_whitespace();

        JsonValue obj(JsonValue::ObjectType{});

        if (pos_ < data_.size() && data_[pos_] == '}') {
            pos_++;
            return obj;
        }

        while (true) {
            skip_whitespace();
            if (pos_ >= data_.size() || data_[pos_] != '"') {
                throw std::runtime_error("Expected string key in object");
            }
            std::string key = parse_string();

            skip_whitespace();
            if (pos_ >= data_.size() || data_[pos_] != ':') {
                throw std::runtime_error("Expected ':' after key");
            }
            pos_++; // skip ':'

            JsonValue value = parse_value();
            obj.set_member(key, value);

            skip_whitespace();
            if (pos_ >= data_.size()) {
                throw std::runtime_error("Unterminated object");
            }
            if (data_[pos_] == '}') {
                pos_++;
                return obj;
            }
            if (data_[pos_] != ',') {
                throw std::runtime_error("Expected ',' or '}' in object");
            }
            pos_++; // skip ','
        }
    }
};

} // namespace tekom
