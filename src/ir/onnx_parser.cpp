#include "mlx_engine/ir/onnx_parser.h"
#include <fstream>
#include <iostream>
#include <cstring>
#include <algorithm>

namespace mlx_engine {

// Simplified ONNX parser - handles basic models without full protobuf dependency
// Parses the ONNX protobuf wire format directly for common operations

namespace onnx_internal {

// ONNX protobuf field numbers
enum Field : uint8_t {
    GRAPH = 1,
    INPUT = 2,
    OUTPUT = 3,
    NODE = 4,
    INITIALIZER = 5,
    NAME = 1,
    DIMS = 2,
    OP_TYPE = 3,
    INPUTS = 4,
    OUTPUTS = 5,
    ATTRIBUTE = 6,
    DATA_TYPE = 1,
    INTS = 3,
    FLOATS = 5,
    NAME_ATTR = 1,
    FLOAT_ATTR = 3,
    INT_ATTR = 4,
    STR_ATTR = 11,
    TENSOR_PROTO = 1,
    TENSOR_DATA = 11,
    TENSOR_DIMS = 1,
    TENSOR_DATA_TYPE = 4,
    TENSOR_RAW_DATA = 5,
    // TensorProto sub-fields
    TP_NAME = 1,
    TP_DIMS = 2,
    TP_DATA_TYPE = 3,
    TP_RAW_DATA = 4,
    TP_FLOAT_DATA = 5,
    TP_INT_DATA = 6,
    TP_STRING_DATA = 7,
    TP_TENSOR_CONTENT = 8,
    TP_INT64_DATA = 9,
    TP_DOUBLE_DATA = 10
};

enum WireType : uint8_t {
    VARINT = 0,
    I64 = 1,
    LEN_DELIM = 2,
    START_GROUP = 3,
    END_GROUP = 4,
    I32 = 5
};

struct ParserState {
    const uint8_t* data;
    const uint8_t* end;
    const uint8_t* pos;
    
    bool ok() const { return pos < end; }
    
    uint32_t read_tag() {
        uint32_t tag = 0;
        uint32_t shift = 0;
        while (ok() && (*pos & 0x80)) {
            tag |= (*pos & 0x7F) << shift;
            ++pos;
            shift += 7;
        }
        if (ok()) {
            tag |= (*pos & 0x7F) << shift;
            ++pos;
        }
        return tag;
    }
    
    uint64_t read_varint() {
        uint64_t val = 0;
        uint32_t shift = 0;
        while (ok() && (*pos & 0x80)) {
            val |= (uint64_t)(*pos & 0x7F) << shift;
            ++pos;
            shift += 7;
        }
        if (ok()) {
            val |= (uint64_t)(*pos & 0x7F) << shift;
            ++pos;
        }
        return val;
    }
    
    std::string read_string() {
        uint64_t len = read_varint();
        std::string s(reinterpret_cast<const char*>(pos), std::min(len, (uint64_t)(end - pos)));
        pos += len;
        return s;
    }
    
    const uint8_t* skip_field() {
        uint64_t len = read_varint();
        pos += len;
        return pos;
    }
    
    const uint8_t* skip_message() {
        uint64_t len = read_varint();
        pos += len;
        return pos;
    }
};

} // namespace onnx_internal

// Parse a TensorProto and return (name, dims, weight_data)
static std::tuple<std::string, std::vector<int64_t>, std::vector<float>>
parse_tensor_proto(onnx_internal::ParserState& state) {
    std::string name;
    std::vector<int64_t> dims;
    std::vector<float> weights;

    while (state.ok()) {
        uint32_t tag = state.read_tag();
        uint8_t field = tag >> 3;
        uint8_t type = tag & 0x07;

        if (field == onnx_internal::Field::TP_NAME && type == onnx_internal::LEN_DELIM) {
            name = state.read_string();
        } else if (field == onnx_internal::Field::TP_DIMS && type == onnx_internal::LEN_DELIM) {
            uint64_t len = state.read_varint();
            auto end = state.pos + len;
            while (state.pos < end && state.ok()) {
                dims.push_back(static_cast<int64_t>(state.read_varint()));
            }
        } else if (field == onnx_internal::Field::TP_FLOAT_DATA && type == onnx_internal::LEN_DELIM) {
            uint64_t len = state.read_varint();
            int n = static_cast<int>(len / sizeof(float));
            weights.resize(n);
            std::memcpy(weights.data(), state.pos, len);
            state.pos += len;
        } else if (field == onnx_internal::Field::TP_RAW_DATA && type == onnx_internal::LEN_DELIM) {
            uint64_t len = state.read_varint();
            int n = static_cast<int>(len / sizeof(float));
            weights.resize(n);
            std::memcpy(weights.data(), state.pos, len);
            state.pos += len;
        } else if (field == onnx_internal::Field::TP_DATA_TYPE && type == onnx_internal::VARINT) {
            uint64_t dt = state.read_varint();
            // Data type 1 = FLOAT, skip raw data as float32
            if (dt == 1) {
                uint64_t raw_len = state.read_varint();
                int n = static_cast<int>(raw_len / sizeof(float));
                weights.resize(n);
                std::memcpy(weights.data(), state.pos, raw_len);
                state.pos += raw_len;
            } else {
                state.skip_field();
            }
        } else {
            state.skip_field();
        }
    }
    return {name, dims, weights};
}

IRGraph OnnxParser::parse(const std::string& filepath) {
    std::ifstream file(filepath, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open ONNX file: " + filepath);
    }
    
    auto size = file.tellg();
    file.seekg(0, std::ios::beg);
    
    auto buffer = std::make_unique<uint8_t[]>(size);
    file.read(reinterpret_cast<char*>(buffer.get()), size);
    
    return parse_bytes(buffer.get(), size);
}

IRGraph OnnxParser::parse_bytes(const void* data, size_t size) {
    return parse_model_proto(data, size);
}

IRGraph OnnxParser::parse_model_proto(const void* data, size_t size) {
    IRGraph graph;
    onnx_internal::ParserState state{
        static_cast<const uint8_t*>(data),
        static_cast<const uint8_t*>(data) + size,
        static_cast<const uint8_t*>(data)
    };
    
    // Parse model proto
    while (state.ok()) {
        uint32_t tag = state.read_tag();
        uint8_t field = tag >> 3;
        uint8_t type = tag & 0x07;
        
        if (field == onnx_internal::Field::GRAPH && type == onnx_internal::LEN_DELIM) {
            auto graph_len = state.read_varint();
            auto graph_end = state.pos + graph_len;
            
            // Parse graph
            while (state.pos < graph_end && state.ok()) {
                tag = state.read_tag();
                field = tag >> 3;
                type = tag & 0x07;
                
                if (field == onnx_internal::Field::INPUT && type == onnx_internal::LEN_DELIM) {
                    auto input_len = state.read_varint();
                    auto input_end = state.pos + input_len;
                    
                    while (state.pos < input_end && state.ok()) {
                        tag = state.read_tag();
                        field = tag >> 3;
                        type = tag & 0x07;
                        
                        if (field == onnx_internal::Field::NAME && type == onnx_internal::LEN_DELIM) {
                            auto name = state.read_string();
                            // Skip dims
                            state.skip_message();
                            graph.inputs.push_back(name);
                        } else {
                            state.skip_field();
                        }
                    }
                } else if (field == onnx_internal::Field::OUTPUT && type == onnx_internal::LEN_DELIM) {
                    auto output_len = state.read_varint();
                    auto output_end = state.pos + output_len;
                    
                    while (state.pos < output_end && state.ok()) {
                        tag = state.read_tag();
                        field = tag >> 3;
                        type = tag & 0x07;
                        
                        if (field == onnx_internal::Field::NAME && type == onnx_internal::LEN_DELIM) {
                            auto name = state.read_string();
                            state.skip_message();
                            graph.outputs.push_back(name);
                        } else {
                            state.skip_field();
                        }
                    }
                } else if (field == onnx_internal::Field::NODE && type == onnx_internal::LEN_DELIM) {
                    auto node_len = state.read_varint();
                    auto node_end = state.pos + node_len;
                    
                    IRLayer layer;
                    while (state.pos < node_end && state.ok()) {
                        tag = state.read_tag();
                        field = tag >> 3;
                        type = tag & 0x07;
                        
                        if (field == onnx_internal::Field::NAME && type == onnx_internal::LEN_DELIM) {
                            layer.name = state.read_string();
                        } else if (field == onnx_internal::Field::OP_TYPE && type == onnx_internal::LEN_DELIM) {
                            auto op_type_str = state.read_string();
                            // Map ONNX op types to internal types
                            if (op_type_str == "Add") layer.op_type = IRLayer::OpType::ADD;
                            else if (op_type_str == "Mul") layer.op_type = IRLayer::OpType::MUL;
                            else if (op_type_str == "MatMul") layer.op_type = IRLayer::OpType::MATMUL;
                            else if (op_type_str == "Relu") layer.op_type = IRLayer::OpType::RELU;
                            else if (op_type_str == "Conv") layer.op_type = IRLayer::OpType::CONV2D;
                            else if (op_type_str == "Reshape") layer.op_type = IRLayer::OpType::RESHAPE;
                            else if (op_type_str == "Transpose") layer.op_type = IRLayer::OpType::TRANSPOSE;
                            else if (op_type_str == "Concat") layer.op_type = IRLayer::OpType::CONCAT;
                            else if (op_type_str == "Constant") layer.op_type = IRLayer::OpType::IDENTITY;
                            else layer.op_type = IRLayer::OpType::IDENTITY;
                        } else if (field == onnx_internal::Field::INPUTS && type == onnx_internal::LEN_DELIM) {
                            layer.input_names.push_back(state.read_string());
                        } else if (field == onnx_internal::Field::OUTPUTS && type == onnx_internal::LEN_DELIM) {
                            layer.output_names.push_back(state.read_string());
                        } else if (field == onnx_internal::Field::ATTRIBUTE && type == onnx_internal::LEN_DELIM) {
                            auto attr_len = state.read_varint();
                            auto attr_end = state.pos + attr_len;
                            
                            while (state.pos < attr_end && state.ok()) {
                                tag = state.read_tag();
                                field = tag >> 3;
                                type = tag & 0x07;
                                
                                if (field == onnx_internal::Field::NAME_ATTR && type == onnx_internal::LEN_DELIM) {
                                    auto attr_name = state.read_string();
                                    // Read attribute value
                                    if (state.ok()) {
                                        auto val_tag = state.read_tag();
                                        auto val_field = val_tag >> 3;
                                        auto val_type = val_tag & 0x07;
                                        
                                        if (val_field == onnx_internal::Field::FLOAT_ATTR && val_type == onnx_internal::I32) {
                                            float val = 0;
                                            std::memcpy(&val, state.pos, 4);
                                            state.pos += 4;
                                            layer.attrs[attr_name] = std::to_string(val);
                                        } else if (val_field == onnx_internal::Field::INT_ATTR && val_type == onnx_internal::VARINT) {
                                            layer.attrs[attr_name] = std::to_string(state.read_varint());
                                        } else if (val_field == onnx_internal::Field::STR_ATTR && val_type == onnx_internal::LEN_DELIM) {
                                            layer.attrs[attr_name] = state.read_string();
                                        } else {
                                            state.skip_field();
                                        }
                                    }
                                } else {
                                    state.skip_field();
                                }
                            }
                        } else {
                            state.skip_field();
                        }
                    }
                    graph.layers.push_back(std::move(layer));
                } else if (field == onnx_internal::Field::INITIALIZER && type == onnx_internal::LEN_DELIM) {
                    // Parse TensorProto initializer → weight tensor
                    auto [wname, wdims, wdata] = parse_tensor_proto(state);
                    if (!wdata.empty()) {
                        IRLayer wlayer;
                        wlayer.name = wname;
                        wlayer.op_type = IRLayer::OpType::WEIGHT;
                        wlayer.output_names = {wname};
                        wlayer.weight_data = std::move(wdata);
                        wlayer.weight_shape = wdims;
                        graph.layers.push_back(std::move(wlayer));
                    }
                } else {
                    state.skip_field();
                }
            }
            state.pos = graph_end;
        } else {
            state.skip_field();
        }
    }
    
    return graph;
}

} // namespace mlx_engine
