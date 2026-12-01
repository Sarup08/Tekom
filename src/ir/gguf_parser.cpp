#include "tekom/ir/gguf_parser.h"
#include "tekom/core/quant_block.h"
#include "tekom/core/log.h"
#include <fstream>
#include <iostream>
#include <cstring>
#include <algorithm>
#include <cctype>
#include <filesystem>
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

    explicit MappedFile(const std::string& filepath) {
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

    // Bounds checking helper — throws if not enough data available.
    // Compared in integer space (n > remaining) so a huge n from a corrupt
    // header cannot wrap pos + n back below end.
    void ensure_available(size_t n) {
        if (n > static_cast<size_t>(end - pos)) {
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
        ensure_available(len);
        std::string s(reinterpret_cast<const char*>(pos), len);
        pos += len;
        return s;
    }
};

} // namespace gguf_internal

namespace {
// Reverse the metadata reader's string-array flattening (["a","b"] with
// only " and \ escaped); every other byte (commas, newlines, non-ASCII)
// is preserved verbatim.
std::vector<std::string> parse_gguf_string_array(const std::string& csv) {
    if (csv.size() < 2 || csv.front() != '[' || csv.back() != ']') {
        throw std::runtime_error("GGUF: not a string array");
    }
    std::vector<std::string> out;
    std::string cur;
    bool in_str = false;
    for (size_t i = 1; i + 1 < csv.size(); ++i) {
        const char c = csv[i];
        if (!in_str) {
            if (c == '"') in_str = true;
            continue;
        }
        if (c == '\\') {
            // The writer escapes only quotes and backslashes.
            cur += csv[i + 1];
            ++i;
            continue;
        }
        if (c == '"') {
            in_str = false;
            out.push_back(std::move(cur));
            cur.clear();
            continue;
        }
        cur += c;
    }
    if (in_str) {
        throw std::runtime_error("GGUF: unterminated string in array");
    }
    return out;
}

std::vector<float> parse_gguf_float_array(const std::string& csv) {
    if (csv.size() < 2 || csv.front() != '[' || csv.back() != ']' ||
        csv.find('"') != std::string::npos) {
        throw std::runtime_error("GGUF: not a float array");
    }
    std::vector<float> out;
    std::string cur;
    for (size_t i = 1; i + 1 < csv.size(); ++i) {
        if (csv[i] == ',') {
            out.push_back(std::stof(cur));
            cur.clear();
            continue;
        }
        cur += csv[i];
    }
    if (!cur.empty()) out.push_back(std::stof(cur));
    return out;
}
}  // namespace

std::map<std::string, std::string> GgufParser::get_metadata(const std::string& filepath) {
    MappedFile file(filepath);
    auto parsed = parse_header(file.bytes(), file.size);
    return parsed.metadata;
}

std::vector<std::string> GgufParser::get_string_array(const std::string& filepath,
                                                      const std::string& key) {
    auto metadata = get_metadata(filepath);
    auto it = metadata.find(key);
    if (it == metadata.end()) {
        throw std::runtime_error("GGUF: metadata key not found: " + key);
    }
    return parse_gguf_string_array(it->second);
}

std::vector<float> GgufParser::get_float_array(const std::string& filepath,
                                               const std::string& key) {
    auto metadata = get_metadata(filepath);
    auto it = metadata.find(key);
    if (it == metadata.end()) {
        throw std::runtime_error("GGUF: metadata key not found: " + key);
    }
    return parse_gguf_float_array(it->second);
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

IRGraph GgufParser::parse(const std::string& filepath, bool zero_copy) {
    // Shared ownership: eager mode copies raw bytes eagerly and never borrows;
    // zero-copy mode keeps the mmap alive inside each tensor's borrowed RawBytes
    // so the borrowed slices stay valid after parse() returns.
    auto file = std::make_shared<MappedFile>(filepath);
    auto parsed = parse_header(file->bytes(), file->size);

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

        // Read tensor data. Per the GGUF spec the table offset is RELATIVE to the
        // tensor data section (parsed.tensor_data_start), not to the file start.
        size_t base = parsed.tensor_data_start;
        if (base > file->size || t.offset > file->size - base) {
            throw std::runtime_error("Tensor data start exceeds file size: " + t.name +
                " (data_start=" + std::to_string(base) +
                ", offset=" + std::to_string(t.offset) +
                ", file_size=" + std::to_string(file->size) + ")");
        }
        if (t.size > file->size - base - t.offset) {
            throw std::runtime_error("Tensor data exceeds file size: " + t.name +
                " (offset=" + std::to_string(t.offset) +
                ", size=" + std::to_string(t.size) +
                ", file_size=" + std::to_string(file->size) + ")");
        }
        const uint8_t* tensor_data = file->bytes() + base + t.offset;

        layer.quant = static_cast<QuantType>(static_cast<uint8_t>(t.quant));
        layer.weight_shape = t.shape;

        // Float tensors (F32/F16/BF16) are dequantized to FP32 eagerly: they are
        // consumed as FP32 (elementwise or native matmul) and have no GEMV kernel
        // path. raw_data is intentionally NOT kept for them — it would be a
        // duplicate of the same bytes.
        //
        // Quantized tensors (Q*/IQ*/FP8) keep only their raw bytes: the FP32
        // dequant used to be computed here for every tensor, which is what made a
        // 9 GB Q8_0 model balloon to ~40 GB host + ~40 GB device. The
        // WeightDispatcher dequantizes on demand from layer.raw_data (native GEMV
        // for M==1, shared scratch for M>1).
        bool is_float = (layer.quant == QuantType::FP32 || layer.quant == QuantType::F16 ||
                         layer.quant == QuantType::BF16);
        if (is_float) {
            layer.weight_data = dequantize(tensor_data, t.size, layer.quant, nelem);
            LOG_INFO("Parsed tensor '%s': %lld elements, FP32 %zu bytes",
                     layer.name.c_str(), (long long)nelem, layer.weight_data.size() * 4);
        } else if (can_dequant(layer.quant)) {
            if (zero_copy) {
                // Borrow the file's bytes: no host copy, the mmap is kept alive
                // by the owner shared_ptr inside the borrowed RawBytes.
                layer.raw_data.borrowed = tensor_data;
                layer.raw_data.borrowed_size = t.size;
                layer.raw_data.owner = file;
            } else {
                layer.raw_data.owned.assign(tensor_data, tensor_data + t.size);
            }
            LOG_INFO("Parsed tensor '%s': %lld elements, %zu bytes raw (quantized, no FP32 copy)",
                     layer.name.c_str(), (long long)nelem, t.size);
        } else {
            throw std::runtime_error("Unsupported GGUF quantization type for tensor '" +
                                     layer.name + "': " + std::to_string(static_cast<int>(t.quant)));
        }

        graph.layers.push_back(std::move(layer));
    }

    // Set outputs to the last tensor (logits)
    if (!parsed.tensors.empty()) {
        graph.outputs.push_back(parsed.tensors.back().name);
    }

    return graph;
}
// Checked multiply for untrusted element counts: a hostile count * elem would
// wrap mod 2^64 and slip past ensure_available(), letting the element loop read
// out of the mapped file. Throw instead.
static uint64_t checked_array_bytes(uint64_t count, uint64_t elem) {
    if (count > SIZE_MAX / elem) {
        throw std::runtime_error("GGUF: array element count overflows size computation");
    }
    return count * elem;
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
    if (magic != GGUF_MAGIC) {
        throw std::runtime_error("Invalid GGUF magic: expected 0x46554747, got 0x" +
                                 std::to_string(magic));
    }

    // Read version
    result.version = state.read_u32();

    // Read tensor count and metadata count
    uint64_t tensor_count = state.read_u64();
    uint64_t metadata_count = state.read_u64();

    // Read metadata. Every key is stored — scalar values as their decimal / short
    // float string form, strings verbatim, arrays as a JSON-like list — so
    // downstream consumers (llama_model::extract_metadata) can see numeric
    // hyperparameters (block_count, embedding_length, rope.freq_base, ...).
    for (uint64_t i = 0; i < metadata_count; ++i) {
        std::string key = state.read_string();
        uint32_t field_type = state.read_u32();
        std::string value;

        switch (field_type) {
            case gguf_internal::UINT8:
                state.ensure_available(1);
                value = std::to_string(state.pos[0]);
                state.pos += 1;
                break;
            case gguf_internal::INT8:
            case gguf_internal::BOOL:
                state.ensure_available(1);
                if (field_type == gguf_internal::BOOL) {
                    value = (state.pos[0] != 0) ? "true" : "false";
                } else {
                    value = std::to_string(static_cast<int8_t>(state.pos[0]));
                }
                state.pos += 1;
                break;
            case gguf_internal::UINT16: {
                state.ensure_available(2);
                uint16_t v;
                std::memcpy(&v, state.pos, 2);
                value = std::to_string(v);
                state.pos += 2;
                break;
            }
            case gguf_internal::INT16: {
                state.ensure_available(2);
                int16_t v;
                std::memcpy(&v, state.pos, 2);
                value = std::to_string(v);
                state.pos += 2;
                break;
            }
            case gguf_internal::UINT32: {
                state.ensure_available(4);
                uint32_t v;
                std::memcpy(&v, state.pos, 4);
                value = std::to_string(v);
                state.pos += 4;
                break;
            }
            case gguf_internal::INT32: {
                state.ensure_available(4);
                int32_t v;
                std::memcpy(&v, state.pos, 4);
                value = std::to_string(v);
                state.pos += 4;
                break;
            }
            case gguf_internal::FLOAT32: {
                state.ensure_available(4);
                float v;
                std::memcpy(&v, state.pos, 4);
                char buf[32];
                std::snprintf(buf, sizeof(buf), "%.9g", v);
                value = buf;
                state.pos += 4;
                break;
            }
            case gguf_internal::STRING:
                value = state.read_string();
                break;
            case gguf_internal::ARRAY: {
                uint32_t array_type = state.read_u32();
                uint64_t array_len = state.read_u64();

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
                        uint64_t bytes = checked_array_bytes(array_len, 2);
                        state.ensure_available(bytes);
                        for (uint64_t j = 0; j < array_len; ++j) {
                            if (!first) arr_str += ",";
                            uint16_t v;
                            std::memcpy(&v, state.pos + j * 2, 2);
                            arr_str += std::to_string(v);
                            first = false;
                        }
                        state.pos += bytes;
                        break;
                    }
                    case gguf_internal::UINT32:
                    case gguf_internal::INT32:
                    case gguf_internal::FLOAT32: {
                        uint64_t bytes = checked_array_bytes(array_len, 4);
                        state.ensure_available(bytes);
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
                        state.pos += bytes;
                        break;
                    }
                    case gguf_internal::UINT64:
                    case gguf_internal::INT64:
                    case gguf_internal::FLOAT64: {
                        uint64_t bytes = checked_array_bytes(array_len, 8);
                        state.ensure_available(bytes);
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
                        state.pos += bytes;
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
            case gguf_internal::UINT64: {
                state.ensure_available(8);
                uint64_t v;
                std::memcpy(&v, state.pos, 8);
                value = std::to_string(v);
                state.pos += 8;
                break;
            }
            case gguf_internal::INT64: {
                state.ensure_available(8);
                int64_t v;
                std::memcpy(&v, state.pos, 8);
                value = std::to_string(v);
                state.pos += 8;
                break;
            }
            case gguf_internal::FLOAT64: {
                state.ensure_available(8);
                double v;
                std::memcpy(&v, state.pos, 8);
                char buf[40];
                std::snprintf(buf, sizeof(buf), "%.17g", v);
                value = buf;
                state.pos += 8;
                break;
            }
            default:
                throw std::runtime_error("Unknown metadata field type: " + std::to_string(field_type));
        }

        result.metadata[key] = value;
    }

    // Read tensor info
    for (uint64_t i = 0; i < tensor_count; ++i) {
        ParsedGguf::TensorInfo info;
        info.name = state.read_string();

        // Read shape (NDIM)
        uint32_t ndim = state.read_u32();
        for (uint32_t j = 0; j < ndim; ++j) {
            info.shape.push_back(state.read_i64());
        }

        // Read quantization type
        uint32_t q = state.read_u32();
        info.quant = static_cast<GgufQuant>(q);

        // Read offset (relative to the tensor data section, not the file start —
        // see ParsedGguf::tensor_data_start).
        info.offset = state.read_u64();

        // Calculate size based on shape and quant (with overflow check)
        int64_t nelem = 1;
        for (auto dim : info.shape) {
            if (dim == 0) { nelem = 0; break; }
            if (nelem > INT64_MAX / dim) {
                throw std::runtime_error("GGUF: tensor element count overflows: " + info.name);
            }
            nelem *= dim;
        }
        // Byte size per quantization type comes from the shared block geometry
        // (quant_layout): (ceil(nelem/qk) * block_bytes). Every dequant-capable type
        // (44, incl. the K-quants, ternary, and the floats) has a known layout and is
        // decoded via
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
        // Overflow-checked byte size: (n-1)/qk+1 is the same ceil-div without the
        // +qk-1 overflow, and the final product is checked so a hostile shape can't
        // wrap it mod 2^64 (previously surfaced as a multi-PB vector length_error
        // at load). nelem==0 (a zero dimension) stays size 0.
        if (nelem > 0) {
            uint64_t n = static_cast<uint64_t>(nelem);
            uint64_t blocks = (L.qk > 0) ? (n - 1) / static_cast<uint64_t>(L.qk) + 1 : n;
            uint64_t per = (L.qk > 0) ? static_cast<uint64_t>(L.block_bytes) : 4;
            if (blocks > SIZE_MAX / per) {
                throw std::runtime_error("GGUF: tensor byte size overflows: " + info.name);
            }
            info.size = static_cast<size_t>(blocks * per);
        }

        result.tensors.push_back(std::move(info));
    }

    // Compute where the tensor data section begins: the end of the header +
    // tensor-info table, padded up to the global alignment. Per the GGUF spec the
    // tensor offsets are relative to this point, so callers locate tensor data at
    //   file_bytes + result.tensor_data_start + tensor.offset.
    // The alignment comes from general.alignment (a multiple of 8); default 32.
    uint64_t infos_end = state.pos - state.data;
    uint64_t align = 32;
    if (result.metadata.count("general.alignment")) {
        try {
            uint64_t a = std::stoul(result.metadata["general.alignment"]);
            if (a >= 8) align = a;
        } catch (...) { /* keep default 32 */ }
    }
    result.tensor_data_start = static_cast<size_t>((infos_end + align - 1) / align * align);

    return result;
}

std::vector<float> GgufParser::dequantize(const uint8_t* data, size_t /*size*/,
                                           QuantType quant, int64_t nelem) {
    std::vector<float> result(nelem, 0.0f);

    QuantType qt = quant;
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

std::vector<std::string> GgufParser::resolve_shards(const std::string& filepath) {
    // Split naming: `<prefix>-<idx>-of-<total>.gguf`, zero-padded idx/total.
    // Anything that does not match resolves to the single file (unchanged).
    const std::string EXT = ".gguf";
    const std::string SEP = "-of-";
    const size_t ext_pos = filepath.rfind(EXT);
    if (ext_pos != filepath.size() - EXT.size()) return {filepath};
    const size_t of_pos = filepath.rfind(SEP, ext_pos);
    if (of_pos == std::string::npos) return {filepath};
    const size_t total_start = of_pos + SEP.size();
    // 9 digits is a generous shard-count cap; longer runs are not shard names.
    if (ext_pos - total_start == 0 || ext_pos - total_start > 9) return {filepath};
    for (size_t i = total_start; i < ext_pos; ++i) {
        if (!std::isdigit(static_cast<unsigned char>(filepath[i]))) return {filepath};
    }
    const unsigned long total = std::stoul(filepath.substr(total_start, ext_pos - total_start));
    size_t idx_start = of_pos;
    while (idx_start > 0 && of_pos - idx_start < 9 &&
           std::isdigit(static_cast<unsigned char>(filepath[idx_start - 1]))) {
        --idx_start;
    }
    if (idx_start == of_pos) return {filepath};
    const unsigned long idx = std::stoul(filepath.substr(idx_start, of_pos - idx_start));
    if (idx < 1 || idx > total) return {filepath};

    const std::string dir_prefix = filepath.substr(0, idx_start);
    const size_t width = of_pos - idx_start;
    const std::string total_str = filepath.substr(total_start, ext_pos - total_start);
    std::vector<std::string> shards;
    for (unsigned long i = 1; i <= total; ++i) {
        const std::string num = std::to_string(i);
        if (num.size() > width) return {filepath};  // inconsistent padding: not a set
        shards.push_back(dir_prefix + std::string(width - num.size(), '0') + num +
                         SEP + total_str + ".gguf");
    }
    for (const auto& shard : shards) {
        if (!std::filesystem::exists(shard)) {
            throw std::runtime_error("GGUF shard set incomplete: " + shard +
                " is missing (referenced by " + filepath + ")");
        }
    }
    return shards;
}

IRGraph GgufParser::parse_shards(const std::string& filepath, bool zero_copy) {
    const std::vector<std::string> shards = resolve_shards(filepath);
    IRGraph graph = parse(shards.front(), zero_copy);
    for (size_t s = 1; s < shards.size(); ++s) {
        IRGraph shard = parse(shards[s], zero_copy);
        for (auto& [key, value] : shard.shape_bindings) {
            graph.shape_bindings.emplace(key, value);  // first shard wins
        }
        for (auto& layer : shard.layers) {
            const bool dup = std::any_of(graph.layers.begin(), graph.layers.end(),
                [&](const IRLayer& l) { return l.name == layer.name; });
            if (dup) {
                throw std::runtime_error("GGUF: tensor '" + layer.name +
                    "' is present in more than one shard");
            }
            graph.layers.push_back(std::move(layer));
        }
    }
    // Logits convention: the last tensor in the merged (shard, then file) order.
    if (!graph.layers.empty()) {
        graph.outputs.clear();
        graph.outputs.push_back(graph.layers.back().name);
    }
    return graph;
}

} // namespace tekom
