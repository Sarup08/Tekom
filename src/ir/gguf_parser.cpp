#include "tekom/ir/gguf_parser.h"
#include "tekom/core/quant_block.h"
#include <fstream>
#include <iostream>
#include <cstring>
#include <algorithm>
#include <stdexcept>

#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

namespace tekom {

namespace {

struct MappedFile {
    int fd = -1;
    void* data = MAP_FAILED;
    size_t size = 0;

    MappedFile(const std::string& filepath) {
        fd = open(filepath.c_str(), O_RDONLY);
        if (fd == -1) throw std::runtime_error("Cannot open GGUF file: " + filepath);
        struct stat sb;
        if (fstat(fd, &sb) == -1) {
            close(fd);
            throw std::runtime_error("Cannot stat GGUF file: " + filepath);
        }
        size = sb.st_size;
        data = mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
        if (data == MAP_FAILED) {
            close(fd);
            throw std::runtime_error("mmap failed for GGUF file: " + filepath);
        }
    }

    ~MappedFile() {
        if (data != MAP_FAILED) {
            munmap(data, size);
        }
        if (fd != -1) {
            close(fd);
        }
    }

    const uint8_t* bytes() const { return static_cast<const uint8_t*>(data); }
};

} // namespace

namespace gguf_internal {

// GGUF field types
enum GgufFieldType : uint32_t {
    UINT8 = 0,
    INT8 = 1,
    UINT16 = 2,
    INT16 = 3,
    UINT32 = 4,
    INT32 = 5,
    FLOAT32 = 6,
    BOOL = 7,
    STRING = 8,
    ARRAY = 9,
    UINT64 = 10,
    INT64 = 11,
    FLOAT64 = 12,
};

struct ParserState {
    const uint8_t* data;
    const uint8_t* end;
    const uint8_t* pos;

    bool ok() const { return pos < end; }

    // Bounds checking helper — throws if not enough data available
    void ensure_available(size_t n) {
        if (pos + n > end) {
            fprintf(stderr, "DEBUG ensure_available FAIL: n=%lu pos=%ld end=%ld diff=%ld\n",
                    (unsigned long)n, (long)(pos - data), (long)(end - data), (long)((end - data) - (pos - data)));
            throw std::runtime_error("GGUF parser buffer overrun: unexpected end of data");
        }
    }

    uint64_t read_u64() {
        ensure_available(8);
        uint64_t val = 0;
        std::memcpy(&val, pos, 8);
        pos += 8;
        return val;
    }

    int64_t read_i64() {
        ensure_available(8);
        int64_t val = 0;
        std::memcpy(&val, pos, 8);
        pos += 8;
        return val;
    }

    uint32_t read_u32() {
        ensure_available(4);
        uint32_t val = 0;
        std::memcpy(&val, pos, 4);
        pos += 4;
        return val;
    }

    int32_t read_i32() {
        ensure_available(4);
        int32_t val = 0;
        std::memcpy(&val, pos, 4);
        pos += 4;
        return val;
    }

    float read_f32() {
        ensure_available(4);
        float val = 0;
        std::memcpy(&val, pos, 4);
        pos += 4;
        return val;
    }

    std::string read_string() {
        uint64_t len = read_u64();
        fprintf(stderr, "DEBUG read_string: len=%lu pos=%ld end=%ld\n", (unsigned long)len, (long)(pos - data), (long)(end - data));
        ensure_available(len);
        std::string s(reinterpret_cast<const char*>(pos), len);
        pos += len;
        return s;
    }
};

} // namespace gguf_internal

std::map<std::string, std::string> GgufParser::get_metadata(const std::string& filepath) {
    MappedFile file(filepath);
    auto parsed = parse_header(file.bytes(), file.size);
    return parsed.metadata;
}

std::vector<std::string> GgufParser::list_tensors(const std::string& filepath) {
    MappedFile file(filepath);
    auto parsed = parse_header(file.bytes(), file.size);
    std::vector<std::string> names;
    for (auto& t : parsed.tensors) {
        names.push_back(t.name);
    }
    return names;
}

IRGraph GgufParser::parse(const std::string& filepath) {
    MappedFile file(filepath);
    auto parsed = parse_header(file.bytes(), file.size);

    IRGraph graph;
    graph.name = "gguf_model";

    // Add metadata as shape bindings
    for (auto& [key, value] : parsed.metadata) {
        try {
            graph.shape_bindings[key] = std::stoll(value);
        } catch (...) {
            // Skip non-numeric metadata
        }
    }

    // Create tensor layers for each weight with actual data
    for (auto& t : parsed.tensors) {
        IRLayer layer;
        layer.name = t.name;
        layer.op_type = IRLayer::OpType::WEIGHT;
        layer.input_names = {};
        layer.output_names = {t.name};

        // Calculate number of elements (with overflow check)
        int64_t nelem = 1;
        for (auto dim : t.shape) {
            if (dim == 0) { nelem = 0; break; }
            if (nelem > INT64_MAX / dim) {
                throw std::runtime_error("Tensor dimension overflow in " + t.name);
            }
            nelem *= dim;
        }

        // Read tensor data from mmap buffer at offset
        if (t.offset > 0 && t.size > static_cast<size_t>(-1) - t.offset) {
            throw std::runtime_error("Tensor offset+size overflow in " + t.name);
        }
        if (t.offset + t.size > file.size) {
            throw std::runtime_error("Tensor data exceeds file size: " + t.name +
                " (offset=" + std::to_string(t.offset) +
                ", size=" + std::to_string(t.size) +
                ", file_size=" + std::to_string(file.size) + ")");
        }
        const uint8_t* tensor_data = file.bytes() + t.offset;

        // Preserve the raw bytes verbatim so the backend can run a matching
        // GEMV kernel instead of dequantizing to FP32.
        layer.raw_data.assign(tensor_data, tensor_data + t.size);
        layer.quant = static_cast<QuantType>(static_cast<uint8_t>(t.quant));

        // Dequantize to float32 (kept as a fallback for backends without a
        // matching kernel and for the non-GEMV dispatch path).
        layer.weight_data = dequantize(tensor_data, t.size, t.quant, nelem);
        layer.weight_shape = t.shape;

        graph.layers.push_back(std::move(layer));
    }

    // Set outputs to the last tensor (logits)
    if (!parsed.tensors.empty()) {
        graph.outputs.push_back(parsed.tensors.back().name);
    }

    return graph;
}

GgufParser::ParsedGguf GgufParser::parse_header(const void* data, size_t size) {
    ParsedGguf result;
    gguf_internal::ParserState state{
        static_cast<const uint8_t*>(data),
        static_cast<const uint8_t*>(data) + size,
        static_cast<const uint8_t*>(data)
    };

    // Read magic
    uint32_t magic = state.read_u32();
    fprintf(stderr, "DEBUG: magic=0x%x\n", magic);
    if (magic != GGUF_MAGIC) {
        throw std::runtime_error("Invalid GGUF magic: expected 0x46554747, got 0x" +
                                 std::to_string(magic));
    }

    // Read version
    result.version = state.read_u32();
    fprintf(stderr, "DEBUG: version=%u\n", result.version);

    // Read tensor count and metadata count
    uint64_t tensor_count = state.read_u64();
    uint64_t metadata_count = state.read_u64();
    fprintf(stderr, "DEBUG: tensors=%lu metadata=%lu\n", (unsigned long)tensor_count, (unsigned long)metadata_count);

    // Read metadata
    fprintf(stderr, "DEBUG: metadata_count=%lu\n", (unsigned long)metadata_count);
    for (uint64_t i = 0; i < metadata_count; ++i) {
        fprintf(stderr, "DEBUG: reading meta[%lu] at pos=%ld\n", (unsigned long)i, (long)(state.pos - state.data));
        std::string key = state.read_string();
        fprintf(stderr, "DEBUG:   key='%s' pos=%ld\n", key.c_str(), (long)(state.pos - state.data));
        uint32_t field_type = state.read_u32();
        std::string value;
        fprintf(stderr, "DEBUG: meta[%lu] type=%u pos=%ld end=%ld\n", (unsigned long)i, field_type, (long)(state.pos - state.data), (long)(state.end - state.data));

        switch (field_type) {
            case gguf_internal::UINT8:
            case gguf_internal::INT8:
            case gguf_internal::BOOL:
                state.ensure_available(1);
                state.pos += 1; // Skip value
                break;
            case gguf_internal::UINT16:
            case gguf_internal::INT16:
                state.ensure_available(2);
                state.pos += 2; // Skip value
                break;
            case gguf_internal::UINT32:
            case gguf_internal::INT32:
            case gguf_internal::FLOAT32:
                state.ensure_available(4);
                state.pos += 4; // Skip value
                break;
            case gguf_internal::STRING:
                value = state.read_string();
                break;
            case gguf_internal::ARRAY: {
                uint32_t array_type = state.read_u32();
                uint64_t array_len = state.read_u64();
                fprintf(stderr, "DEBUG:   ARRAY type=%u len=%lu\n", array_type, (unsigned long)array_len);

                // Serialize array to JSON-like string for metadata storage
                std::string arr_str = "[";
                bool first = true;
                switch (array_type) {
                    case gguf_internal::UINT8:
                    case gguf_internal::INT8:
                    case gguf_internal::BOOL: {
                        state.ensure_available(array_len);
                        for (uint64_t j = 0; j < array_len; ++j) {
                            if (!first) arr_str += ",";
                            arr_str += std::to_string((int)state.pos[j]);
                            first = false;
                        }
                        state.pos += array_len;
                        break;
                    }
                    case gguf_internal::UINT16:
                    case gguf_internal::INT16: {
                        state.ensure_available(array_len * 2);
                        for (uint64_t j = 0; j < array_len; ++j) {
                            if (!first) arr_str += ",";
                            uint16_t v;
                            std::memcpy(&v, state.pos + j * 2, 2);
                            arr_str += std::to_string(v);
                            first = false;
                        }
                        state.pos += array_len * 2;
                        break;
                    }
                    case gguf_internal::UINT32:
                    case gguf_internal::INT32:
                    case gguf_internal::FLOAT32: {
                        state.ensure_available(array_len * 4);
                        for (uint64_t j = 0; j < array_len; ++j) {
                            if (!first) arr_str += ",";
                            if (array_type == gguf_internal::FLOAT32) {
                                float fv;
                                std::memcpy(&fv, state.pos + j * 4, 4);
                                char buf[64];
                                std::snprintf(buf, sizeof(buf), "%g", fv);
                                arr_str += buf;
                            } else {
                                uint32_t v;
                                std::memcpy(&v, state.pos + j * 4, 4);
                                arr_str += std::to_string(v);
                            }
                            first = false;
                        }
                        state.pos += array_len * 4;
                        break;
                    }
                    case gguf_internal::UINT64:
                    case gguf_internal::INT64:
                    case gguf_internal::FLOAT64: {
                        state.ensure_available(array_len * 8);
                        for (uint64_t j = 0; j < array_len; ++j) {
                            if (!first) arr_str += ",";
                            if (array_type == gguf_internal::FLOAT64) {
                                double dv;
                                std::memcpy(&dv, state.pos + j * 8, 8);
                                char buf[64];
                                std::snprintf(buf, sizeof(buf), "%g", dv);
                                arr_str += buf;
                            } else {
                                uint64_t v;
                                std::memcpy(&v, state.pos + j * 8, 8);
                                arr_str += std::to_string(v);
                            }
                            first = false;
                        }
                        state.pos += array_len * 8;
                        break;
                    }
                    case gguf_internal::STRING: {
                        for (uint64_t j = 0; j < array_len; ++j) {
                            uint64_t str_len = state.read_u64();
                            state.ensure_available(str_len);
                            if (!first) arr_str += ",";
                            arr_str += "\"";
                            // Escape quotes in string
                            for (uint64_t k = 0; k < str_len; ++k) {
                                if (state.pos[k] == '"') arr_str += "\\\"";
                                else if (state.pos[k] == '\\') arr_str += "\\\\";
                                else arr_str += state.pos[k];
                            }
                            arr_str += "\"";
                            state.pos += str_len;
                            first = false;
                        }
                        break;
                    }
                    default:
                        throw std::runtime_error("Unknown array element type: " + std::to_string(array_type));
                }
                arr_str += "]";
                value = arr_str;
                break;
            }
            case gguf_internal::UINT64:
            case gguf_internal::INT64:
                state.ensure_available(8);
                state.pos += 8; // Skip value
                break;
            case gguf_internal::FLOAT64:
                state.ensure_available(8);
                state.pos += 8; // Skip value
                break;
            default:
                throw std::runtime_error("Unknown metadata field type: " + std::to_string(field_type));
        }

        if (!value.empty()) {
            result.metadata[key] = value;
        }
    }

    // Read tensor info
    for (uint64_t i = 0; i < tensor_count; ++i) {
        fprintf(stderr, "DEBUG: tensor[%lu] pos=%ld\n", (unsigned long)i, (long)(state.pos - state.data));
        ParsedGguf::TensorInfo info;
        info.name = state.read_string();
        fprintf(stderr, "DEBUG:   name='%s'\n", info.name.c_str());

        // Read shape (NDIM)
        uint32_t ndim = state.read_u32();
        fprintf(stderr, "DEBUG:   ndim=%u\n", ndim);
        for (uint32_t j = 0; j < ndim; ++j) {
            int64_t dim = state.read_i64();
            info.shape.push_back(dim);
            fprintf(stderr, "DEBUG:     dim[%u]=%lld\n", j, (long long)dim);
        }

        // Read quantization type
        uint32_t q = state.read_u32();
        info.quant = static_cast<GgufQuant>(q);
        fprintf(stderr, "DEBUG:   quant=%u\n", q);

        // Read offset
        info.offset = state.read_u64();

        // Calculate size based on shape and quant
        int64_t nelem = 1;
        for (auto dim : info.shape) {
            if (dim == 0) { nelem = 0; break; }
            nelem *= dim;
        }
        // Byte size per quantization type comes from the shared block geometry
        // (quant_layout): (ceil(nelem/qk) * block_bytes). Every dequant-capable type
        // (33, incl. Q4_K and the floats) has a known layout and is decoded via
        // quant_block::dequant_element. qk==0 marks an unimplemented type byte ->
        // fall back to the fp32 size (nelem*4); dequantize() throws for those.
        QuantType qt = static_cast<QuantType>(static_cast<uint8_t>(info.quant));
        QuantLayout L = quant_layout(qt);
        if (!can_dequant(qt)) {
            static bool warned[256] = {false};
            uint8_t byte = static_cast<uint8_t>(info.quant);
            if (!warned[byte]) {
                warned[byte] = true;
                fprintf(stderr, "[gguf] tensor '%s' has quant dtype %d (QuantType %d) with no verified dequant; load will fail\n",
                        info.name.c_str(), static_cast<int>(byte), static_cast<int>(qt));
            }
        }
        info.size = (L.qk > 0)
            ? static_cast<size_t>((nelem + L.qk - 1) / L.qk) * static_cast<size_t>(L.block_bytes)
            : static_cast<size_t>(nelem) * 4;
        fprintf(stderr, "DEBUG:   offset=%lu computed_size=%lu\n", (unsigned long)info.offset, (unsigned long)info.size);

        result.tensors.push_back(std::move(info));
    }

    return result;
}

std::vector<float> GgufParser::dequantize(const uint8_t* data, size_t /*size*/,
                                           GgufQuant quant, int64_t nelem) {
    std::vector<float> result(nelem, 0.0f);

    QuantType qt = static_cast<QuantType>(static_cast<uint8_t>(quant));
    if (!can_dequant(qt)) {
        throw std::runtime_error("Unsupported GGUF quantization type");
    }
    QuantLayout L = quant_layout(qt);
    // Uniform per-element dequant: iterate blocks, decode each element through the
    // shared dequant_element (qk==1 for F32/F16/BF16, 32 or 64 for block quants).
    for (int64_t b = 0; b < (nelem + L.qk - 1) / L.qk; ++b) {
        const uint8_t* blk = data + b * L.block_bytes;
        int64_t start = b * L.qk;
        int64_t end = std::min(start + L.qk, nelem);
        for (int64_t i = start; i < end; ++i) {
            result[i] = dequant_element(qt, blk, static_cast<int>(i - start));
        }
    }

    return result;
}

} // namespace tekom
