#include "mlx_engine/ir/safetensors_parser.h"
#include <fstream>
#include <iostream>
#include <cstring>
#include <sstream>
#include <algorithm>

namespace mlx_engine {

namespace {

class JsonParser {
public:
    explicit JsonParser(const std::string& json) : data_(json) {}

    std::map<std::string, std::string> parse() {
        std::map<std::string, std::string> result;
        skip_whitespace();

        if (pos_ >= data_.size() || data_[pos_] != '{') {
            throw std::runtime_error("Expected '{' at start of JSON");
        }
        pos_++;
        skip_whitespace();

        while (pos_ < data_.size() && data_[pos_] != '}') {
            if (data_[pos_] != '"') {
                throw std::runtime_error("Expected '\"' for key");
            }
            pos_++;
            std::string key = read_string();

            skip_whitespace();
            if (pos_ >= data_.size() || data_[pos_] != ':') {
                throw std::runtime_error("Expected ':' after key");
            }
            pos_++;
            skip_whitespace();

            std::string value = parse_value();
            result[key] = value;

            skip_whitespace();
            if (pos_ < data_.size() && data_[pos_] == ',') {
                pos_++;
            }
        }

        if (pos_ < data_.size() && data_[pos_] == '}') {
            pos_++;
        }

        return result;
    }

private:
    std::string data_;
    size_t pos_ = 0;

    void skip_whitespace() {
        while (pos_ < data_.size() && std::isspace(data_[pos_])) {
            pos_++;
        }
    }

    std::string read_string() {
        std::string result;
        while (pos_ < data_.size() && data_[pos_] != '"') {
            if (data_[pos_] == '\\') {
                pos_++;
                // Bounds check after escape sequence increment
                if (pos_ >= data_.size()) {
                    throw std::runtime_error("Unterminated string escape sequence");
                }
            }
            result += data_[pos_];
            pos_++;
        }
        if (pos_ < data_.size()) {
            pos_++;
        }
        return result;
    }

    std::string parse_value() {
        skip_whitespace();

        if (pos_ >= data_.size()) {
            throw std::runtime_error("Unexpected end of JSON");
        }

        char c = data_[pos_];

        if (c == '"') {
            pos_++;
            return read_string();
        } else if (c == '{') {
            return parse_object();
        } else if (c == '[') {
            return parse_array();
        } else if (c == 't' || c == 'f') {
            std::string result;
            while (pos_ < data_.size() && std::isalpha(data_[pos_])) {
                result += data_[pos_];
                pos_++;
            }
            return result;
        } else if (c == 'n') {
            std::string result;
            while (pos_ < data_.size() && std::isalpha(data_[pos_])) {
                result += data_[pos_];
                pos_++;
            }
            return result;
        } else if (c == '-' || std::isdigit(c)) {
            std::string result;
            while (pos_ < data_.size() && (std::isdigit(data_[pos_]) || data_[pos_] == '-' ||
                   data_[pos_] == '.' || data_[pos_] == 'e' || data_[pos_] == 'E' ||
                   data_[pos_] == '+')) {
                result += data_[pos_];
                pos_++;
            }
            return result;
        } else {
            throw std::runtime_error("Unexpected character in JSON: " + std::string(1, c));
        }
    }

    std::string parse_object() {
        int depth = 0;
        bool in_string = false;
        std::string result;

        while (pos_ < data_.size()) {
            char ch = data_[pos_];

            if (ch == '"' && (pos_ == 0 || data_[pos_ - 1] != '\\')) {
                in_string = !in_string;
            }

            if (!in_string) {
                if (ch == '{') depth++;
                else if (ch == '}') {
                    depth--;
                    if (depth == 0) {
                        result += ch;
                        pos_++;
                        return result;
                    }
                }
            }

            result += ch;
            pos_++;
        }

        throw std::runtime_error("Unterminated nested object");
    }

    std::string parse_array() {
        int depth = 0;
        bool in_string = false;
        std::string result;

        while (pos_ < data_.size()) {
            char ch = data_[pos_];

            if (ch == '"' && (pos_ == 0 || data_[pos_ - 1] != '\\')) {
                in_string = !in_string;
            }

            if (!in_string) {
                if (ch == '[') depth++;
                else if (ch == ']') {
                    depth--;
                    if (depth == 0) {
                        result += ch;
                        pos_++;
                        return result;
                    }
                }
            }

            result += ch;
            pos_++;
        }

        throw std::runtime_error("Unterminated array");
    }
};

} // namespace

IRGraph SafetensorsParser::parse(const std::string& filepath) {
    std::ifstream file(filepath, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open safetensors file: " + filepath);
    }

    auto size = file.tellg();
    file.seekg(0, std::ios::beg);

    auto buffer = std::make_unique<uint8_t[]>(size);
    file.read(reinterpret_cast<char*>(buffer.get()), size);

    return parse_bytes(buffer.get(), size);
}

IRGraph SafetensorsParser::parse_bytes(const void* data, size_t size) {
    const uint8_t* ptr = static_cast<const uint8_t*>(data);

    if (size < 8) {
        throw std::runtime_error("Safetensors file too small: " + std::to_string(size) + " bytes");
    }

    uint64_t header_len = 0;
    std::memcpy(&header_len, ptr, 8);

    if (header_len > size - 8) {
        throw std::runtime_error("Header length exceeds file size: " + std::to_string(header_len));
    }

    std::string header_json(reinterpret_cast<const char*>(ptr + 8), header_len);
    JsonParser parser(header_json);
    auto json_data = parser.parse();

    IRGraph graph;
    graph.name = "safetensors_model";

    for (auto& [name, value] : json_data) {
        if (name == "__metadata__") {
            continue;
        }

        std::cout << "[Safetensors] Parsing tensor: " << name << std::endl;
        std::cout << "[Safetensors] Value: " << value << std::endl;
        
        JsonParser tensor_parser(value);
        auto tensor_info = tensor_parser.parse();

        IRLayer layer;
        layer.name = name;
        layer.op_type = IRLayer::OpType::WEIGHT;
        layer.input_names = {};
        layer.output_names = {name};

        std::string dtype = tensor_info["dtype"];
        std::cout << "[Safetensors] dtype: " << dtype << std::endl;

        if (tensor_info.count("shape")) {
            std::string shape_str = tensor_info["shape"];
            // Strip brackets
            if (!shape_str.empty() && shape_str[0] == '[') shape_str = shape_str.substr(1);
            if (!shape_str.empty() && shape_str.back() == ']') shape_str.pop_back();
            std::cout << "[Safetensors] shape string (cleaned): " << shape_str << std::endl;
            std::istringstream iss(shape_str);
            std::string token;
            while (std::getline(iss, token, ',')) {
                try {
                    layer.weight_shape.push_back(std::stoll(token));
                } catch (...) {
                    // Skip invalid tokens
                }
            }
        }
        std::cout << "[Safetensors] weight_shape: ";
        for (auto d : layer.weight_shape) std::cout << d << " ";
        std::cout << std::endl;

        size_t offset = 0;
        size_t length = 0;
        if (tensor_info.count("data_offsets")) {
            std::string offsets_str = tensor_info["data_offsets"];
            if (!offsets_str.empty() && offsets_str[0] == '[') offsets_str = offsets_str.substr(1);
            if (!offsets_str.empty() && offsets_str.back() == ']') offsets_str.pop_back();
            std::cout << "[Safetensors] data_offsets string (cleaned): " << offsets_str << std::endl;
            std::istringstream iss(offsets_str);
            std::string token;
            std::vector<size_t> offsets;
            while (std::getline(iss, token, ',')) {
                try {
                    offsets.push_back(std::stoll(token));
                } catch (...) {
                    // Skip invalid tokens
                }
            }
            if (offsets.size() >= 2) {
                offset = offsets[0];
                length = offsets[1] - offsets[0];
            }
        }
        std::cout << "[Safetensors] offset: " << offset << " length: " << length << std::endl;

        int64_t nelem = 1;
        for (auto dim : layer.weight_shape) {
            if (dim == 0) { nelem = 0; break; }
            if (nelem > INT64_MAX / dim) {
                throw std::runtime_error("Tensor dimension overflow in " + name);
            }
            nelem *= dim;
        }

        // Check for overflow in offset + length addition
        if (offset > 0 && length > static_cast<size_t>(-1) - offset) {
            throw std::runtime_error("Tensor offset+length overflow in " + name);
        }
        if (offset + length > size) {
            throw std::runtime_error("Tensor data exceeds file size: " + name +
                " (offset=" + std::to_string(offset) +
                ", length=" + std::to_string(length) +
                ", file_size=" + std::to_string(size) + ")");
        }
        const uint8_t* tensor_data = ptr + offset;

        layer.weight_data.resize(nelem, 0.0f);

        if (dtype == "F32") {
            auto* in = reinterpret_cast<const float*>(tensor_data);
            for (int64_t i = 0; i < nelem; ++i) {
                layer.weight_data[i] = in[i];
            }
        } else if (dtype == "F16") {
            auto* in = reinterpret_cast<const uint16_t*>(tensor_data);
            for (int64_t i = 0; i < nelem; ++i) {
                uint32_t bits = static_cast<uint32_t>(in[i]) << 16;
                std::memcpy(&layer.weight_data[i], &bits, sizeof(float));
            }
        } else if (dtype == "BF16") {
            auto* in = reinterpret_cast<const uint16_t*>(tensor_data);
            for (int64_t i = 0; i < nelem; ++i) {
                uint32_t bits = static_cast<uint32_t>(in[i]) << 16;
                std::memcpy(&layer.weight_data[i], &bits, sizeof(float));
            }
        } else if (dtype == "I32") {
            auto* in = reinterpret_cast<const int32_t*>(tensor_data);
            for (int64_t i = 0; i < nelem; ++i) {
                layer.weight_data[i] = static_cast<float>(in[i]);
            }
        } else if (dtype == "I64") {
            auto* in = reinterpret_cast<const int64_t*>(tensor_data);
            for (int64_t i = 0; i < nelem; ++i) {
                layer.weight_data[i] = static_cast<float>(in[i]);
            }
        } else if (dtype == "UINT8") {
            auto* in = reinterpret_cast<const uint8_t*>(tensor_data);
            for (int64_t i = 0; i < nelem; ++i) {
                layer.weight_data[i] = static_cast<float>(in[i]);
            }
        } else if (dtype == "INT8") {
            auto* in = reinterpret_cast<const int8_t*>(tensor_data);
            for (int64_t i = 0; i < nelem; ++i) {
                layer.weight_data[i] = static_cast<float>(in[i]);
            }
        } else {
            throw std::runtime_error("Unsupported safetensors dtype: " + dtype);
        }

        graph.layers.push_back(std::move(layer));
    }

    if (!json_data.empty()) {
        auto last_it = json_data.end();
        --last_it;
        graph.outputs.push_back(last_it->first);
    }

    return graph;
}

std::vector<std::string> SafetensorsParser::list_tensors(const std::string& filepath) {
    std::ifstream file(filepath, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open safetensors file: " + filepath);
    }

    auto size = file.tellg();
    file.seekg(0, std::ios::beg);

    auto buffer = std::make_unique<uint8_t[]>(size);
    file.read(reinterpret_cast<char*>(buffer.get()), size);

    const uint8_t* ptr = buffer.get();
    if (size < 8) {
        throw std::runtime_error("Safetensors file too small: " + std::to_string(size) + " bytes");
    }

    uint64_t header_len = 0;
    std::memcpy(&header_len, ptr, 8);

    std::string header_json(reinterpret_cast<const char*>(ptr + 8), header_len);
    JsonParser parser(header_json);
    auto json_data = parser.parse();

    std::vector<std::string> names;
    for (auto& [name, _] : json_data) {
        if (name != "__metadata__") {
            names.push_back(name);
        }
    }
    return names;
}

} // namespace mlx_engine
