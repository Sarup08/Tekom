#include "tekom/ir/gguf_parser.h"
#include <fstream>
#include <iostream>
#include <cstring>
#include <algorithm>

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

        // Dequantize to float32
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
        // Byte size per quantization type. Values match ggml-common.h block
        // layouts (each has a static_assert(sizeof(...) == ...)):
        //   Q4_0 = 2 + 16 = 18; Q4_1 = 4 + 16 = 20; Q5_0 = 2 + 4 + 16 = 22;
        //   Q5_1 = 4 + 4 + 16 = 24; Q8_0 = 2 + 32 = 34; Q8_1 = 4 + 32 = 36;
        //   Q4_K = 4 + 12 + 128 = 144 per 256 elements (QK_K=256,
        //   K_SCALE_SIZE=12). (Phase 6.16: Q8_0 was 33, Q4_1 was 18, and
        //   Q5_0/Q5_1/Q8_1/Q4_K all fell through to the wrong nelem*4 default.)
        switch (info.quant) {
            case GgufQuant::F32: info.size = nelem * 4; break;
            case GgufQuant::F16:
            case GgufQuant::BF16: info.size = nelem * 2; break;
            case GgufQuant::Q8_0: info.size = ((nelem + 31) / 32) * 34; break;
            case GgufQuant::Q4_0: info.size = ((nelem + 31) / 32) * 18; break;
            case GgufQuant::Q4_1: info.size = ((nelem + 31) / 32) * 20; break;
            case GgufQuant::Q5_0: info.size = ((nelem + 31) / 32) * 22; break;
            case GgufQuant::Q5_1: info.size = ((nelem + 31) / 32) * 24; break;
            case GgufQuant::Q8_1: info.size = ((nelem + 31) / 32) * 36; break;
            case GgufQuant::Q4_K: info.size = ((nelem + 255) / 256) * 144; break;
            default: info.size = nelem * 4; break;
        }
        fprintf(stderr, "DEBUG:   offset=%lu computed_size=%lu\n", (unsigned long)info.offset, (unsigned long)info.size);

        result.tensors.push_back(std::move(info));
    }

    return result;
}

std::vector<float> GgufParser::dequantize(const uint8_t* data, size_t /*size*/,
                                           GgufQuant quant, int64_t nelem) {
    std::vector<float> result(nelem, 0.0f);

    switch (quant) {
        case GgufQuant::F32: {
            auto* in = reinterpret_cast<const float*>(data);
            for (int64_t i = 0; i < nelem; ++i) {
                result[i] = in[i];
            }
            break;
        }

        case GgufQuant::F16: {
            // IEEE-754 binary16 -> binary32 conversion.
            // Phase 6.16 bug fix: the old code did `bits << 16`, which is the
            // BFloat16 conversion and produces wrong values for real F16
            // tensors (different exponent bias and mantissa width).
            // All branches are exact in float32:
            //   normal:   (1 + m/1024) * 2^(e-15)
            //   subnormal: m * 2^-24
            auto* in = reinterpret_cast<const uint16_t*>(data);
            for (int64_t i = 0; i < nelem; ++i) {
                uint32_t h = in[i];
                uint32_t sign = (h >> 15) & 1;
                uint32_t exp = (h >> 10) & 0x1f;
                uint32_t mant = h & 0x3ff;
                float v;
                if (exp == 0) {
                    if (mant == 0) {
                        v = sign ? -0.0f : 0.0f;
                    } else {
                        v = std::ldexpf(static_cast<float>(mant), -24);
                    }
                } else if (exp == 31) {
                    v = mant ? std::nanf("f16")
                             : (sign ? -INFINITY : INFINITY);
                } else {
                    v = std::ldexpf(1.0f + static_cast<float>(mant) / 1024.0f,
                                    static_cast<int>(exp) - 15);
                }
                if (sign && !std::isnan(v)) v = -v;
                result[i] = v;
            }
            break;
        }

        case GgufQuant::Q4_0: {
            // Block-wise Q4_0 dequantization, matching ggml dequantize_row_q4_0:
            //   block = { ggml_half d; uint8_t qs[16]; } (18 bytes / 32 elems)
            //   y[j]      = (qs[j/2] & 0x0F) - 8  times d
            //   y[j + 16]  = (qs[j/2] >> 4) - 8   times d
            // Phase 6.16 bug fixes: the scale is a BFloat16 (bits << 16), not
            // F16, and the low nibble is the first half of the block (the old
            // code decoded the scale as F16 and swapped the nibble halves).
            int num_blocks = (nelem + 31) / 32;
            for (int64_t b = 0; b < num_blocks; ++b) {
                uint16_t d16;
                std::memcpy(&d16, data + b * 18, 2);
                uint32_t bits = static_cast<uint32_t>(d16) << 16;
                float scale;
                std::memcpy(&scale, &bits, sizeof(float));
                int64_t start = b * 32;
                int64_t end = std::min(start + 32, nelem);
                const uint8_t* qs = data + b * 18 + 2;
                for (int64_t i = start; i < end; ++i) {
                    int idx = static_cast<int>(i - start);
                    // ggml layout: qs[j] low nibble -> element j,
                    // qs[j] high nibble -> element j + 16.
                    int byte_idx = (idx < 16) ? idx : idx - 16;
                    uint8_t byte = qs[byte_idx];
                    int val = (idx < 16) ? (byte & 0x0f) : (byte >> 4);
                    result[i] = (static_cast<float>(val) - 8.0f) * scale;
                }
            }
            break;
        }

        case GgufQuant::Q8_0: {
            // Block-wise Q8_0 dequantization, matching ggml dequantize_row_q8_0:
            //   block = { ggml_half d; int8_t qs[32]; } (34 bytes / 32 elems)
            //   y[j] = qs[j] * d
            int num_blocks = (nelem + 31) / 32;
            for (int64_t b = 0; b < num_blocks; ++b) {
                uint16_t d16;
                std::memcpy(&d16, data + b * 34, 2);
                uint32_t bits = static_cast<uint32_t>(d16) << 16;
                float scale;
                std::memcpy(&scale, &bits, sizeof(float));
                int64_t start = b * 32;
                int64_t end = std::min(start + 32, nelem);
                const int8_t* qs = reinterpret_cast<const int8_t*>(data + b * 34 + 2);
                for (int64_t i = start; i < end; ++i) {
                    result[i] = static_cast<float>(qs[i - start]) * scale;
                }
            }
            break;
        }

        case GgufQuant::BF16: {
            auto* in = reinterpret_cast<const uint16_t*>(data);
            for (int64_t i = 0; i < nelem; ++i) {
                uint32_t bits = static_cast<uint32_t>(in[i]) << 16;
                std::memcpy(&result[i], &bits, sizeof(float));
            }
            break;
        }

        default:
            throw std::runtime_error("Unsupported GGUF quantization type");
    }

    return result;
}

} // namespace tekom
