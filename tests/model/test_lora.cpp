// B5: LoRA adapter application at load time.
//
// The adapter is a GGUF file whose tensors are named <base>.lora_a /
// <base>.lora_b (llama.cpp adapter convention). load() folds each pair into
// the base weight in FP32: W' = W + s * (B^T A^T) for linear targets
// (W@x + s * B@(A@x), the llama.cpp graph semantics) and the transposed form
// for embedding targets; s = lora_scales[path] (default 1.0) * alpha/rank
// when the adapter carries adapter.lora.alpha. Non-F32 base tensors are
// re-quantized into raw_data (the device keeps quantized weights as raw
// bytes only). All expectations below are hand-computed.
//
// Run: ctest --output-on-failure
#include "tekom/model/llama_model.h"
#include "tekom/core/quant_block.h"
#include "tekom/test/test_common.h"

#include <cstring>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

using namespace tekom;

namespace {

struct TensorSpec {
    std::string name;
    std::vector<int64_t> shape;  // GGUF order (innermost first)
    uint32_t ggml_type;
    std::string data;
};

std::string f32_bytes(const std::vector<float>& v) {
    std::string s(reinterpret_cast<const char*>(v.data()), v.size() * 4);
    return s;
}

// Minimal GGUF v2 writer (header + tensor info, 32-byte-aligned data section,
// offsets relative to the data start — same conventions as test_gguf_parser).
std::string build_gguf(const std::vector<std::pair<std::string, std::string>>& strings,
                       const std::vector<std::pair<std::string, float>>& floats,
                       const std::vector<TensorSpec>& tensors) {
    std::string buf;
    auto push_u32 = [&](uint32_t v) { buf.append(reinterpret_cast<const char*>(&v), 4); };
    auto push_u64 = [&](uint64_t v) { buf.append(reinterpret_cast<const char*>(&v), 8); };
    auto push_i64 = [&](int64_t v) { buf.append(reinterpret_cast<const char*>(&v), 8); };
    auto push_str = [&](const std::string& s) { push_u64(s.size()); buf.append(s); };

    push_u32(0x46554747);  // "GGUF"
    push_u32(2);           // version
    push_u64(tensors.size());                    // tensor_count (before kv_count)
    push_u64(strings.size() + floats.size());    // kv_count
    for (const auto& [k, v] : strings) { push_str(k); push_u32(8); push_str(v); }  // 8 = GGUF_TYPE_STRING
    for (const auto& [k, v] : floats) {
        push_str(k); push_u32(6);
        buf.append(reinterpret_cast<const char*>(&v), 4);
    }
    std::vector<size_t> offset_positions;
    for (const auto& t : tensors) {
        push_str(t.name);
        push_u32(static_cast<uint32_t>(t.shape.size()));
        for (int64_t d : t.shape) push_i64(d);
        push_u32(t.ggml_type);
        offset_positions.push_back(buf.size());
        push_u64(0);
    }
    const size_t data_start = (buf.size() + 31) & ~static_cast<size_t>(31);
    buf.append(data_start - buf.size(), '\0');
    size_t off = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        const uint64_t o = off;
        std::memcpy(&buf[offset_positions[i]], &o, 8);
        buf.append(tensors[i].data);
        off += tensors[i].data.size();
    }
    return buf;
}

void write_file(const std::string& path, const std::string& bytes) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

// Base model: an F32 linear target (blk.0.attn_q.weight, GGUF shape [2,3] →
// row-major [3,2]), an F32 embedding (token_embd.weight, [n_embd=2, n_vocab=3]
// → row-major [3,2]), and a Q8_0 tensor (blk.1.ffn_down.weight, [32,4] →
// row-major [4,32]) whose rows are [1 x16, 0 x16] — values that Q8_0
// represents exactly (codes 127/0, scale f16(1/127)).
const std::string kBase = "/tmp/lora_base.gguf";
const std::string kAdapter = "/tmp/lora_adapter.gguf";
const std::string kAdapterNoAlpha = "/tmp/lora_adapter_noalpha.gguf";
const std::string kAdapterUnpaired = "/tmp/lora_adapter_unpaired.gguf";
const std::string kAdapterUnknown = "/tmp/lora_adapter_unknown.gguf";
const std::string kAdapterBadShape = "/tmp/lora_adapter_badshape.gguf";
const std::string kAdapterWrongType = "/tmp/lora_adapter_wrongtype.gguf";

void setup_files() {
    // base weights
    const std::vector<float> attn_q = {1, 2, 3, 4, 5, 6};
    const std::vector<float> emb = {10, 11, 12, 13, 14, 15};
    std::vector<float> ffn(128, 0.0f);
    for (size_t row = 0; row < 4; ++row)
        for (size_t i = 0; i < 16; ++i) ffn[row * 32 + i] = 1.0f;

    // Q8_0 raw bytes for the ffn tensor, via the repo's own encoder.
    const QuantLayout L = quant_layout(QuantType::Q8_0);
    std::string ffn_raw(4 * static_cast<size_t>(L.block_bytes), '\0');
    uint8_t* q8 = reinterpret_cast<uint8_t*>(&ffn_raw[0]);
    for (size_t b = 0; b < 4; ++b) {
        quantize_block(QuantType::Q8_0, ffn.data() + b * static_cast<size_t>(L.qk),
                       q8 + b * static_cast<size_t>(L.block_bytes));
    }

    write_file(kBase, build_gguf(
        {{"general.architecture", "llama"}}, {},
        {{"blk.0.attn_q.weight", {2, 3}, 0, f32_bytes(attn_q)},
         {"token_embd.weight", {2, 3}, 0, f32_bytes(emb)},
         {"blk.1.ffn_down.weight", {32, 4}, 8, std::move(ffn_raw)}}));

    // Adapter with alpha=4 (rank 2 → alpha/rank = 2):
    //   attn_q:   A row-major [2,2] = [1,2 / 3,4]; B row-major [2,3] = [1,4,7 / 2,5,8]
    //   token_embd: A row-major [3,2] = [1,2 / 3,4 / 5,6]; B row-major [2,2] = [7,9 / 8,10]
    write_file(kAdapter, build_gguf(
        {{"general.type", "adapter"}, {"adapter.type", "lora"}},
        {{"adapter.lora.alpha", 4.0f}},
        {{"blk.0.attn_q.weight.lora_a", {2, 2}, 0, f32_bytes({1, 2, 3, 4})},
         {"blk.0.attn_q.weight.lora_b", {3, 2}, 0, f32_bytes({1, 4, 7, 2, 5, 8})},
         {"token_embd.weight.lora_a", {2, 3}, 0, f32_bytes({1, 2, 3, 4, 5, 6})},
         {"token_embd.weight.lora_b", {2, 2}, 0, f32_bytes({7, 9, 8, 10})}}));

    // Adapter with NO alpha key, targeting only the Q8_0 tensor:
    //   ffn_down: A row-major [32,1] = [0 x16, 1 x16]; B row-major [1,4] = [1,1,1,1]
    //   fold adds 1.0 exactly where the base is 0 → every row becomes all-1.
    std::vector<float> ffn_a(32, 0.0f);
    for (size_t i = 16; i < 32; ++i) ffn_a[i] = 1.0f;
    write_file(kAdapterNoAlpha, build_gguf(
        {{"general.type", "adapter"}, {"adapter.type", "lora"}}, {},
        {{"blk.1.ffn_down.weight.lora_a", {1, 32}, 0, f32_bytes(ffn_a)},
         {"blk.1.ffn_down.weight.lora_b", {4, 1}, 0, f32_bytes({1, 1, 1, 1})}}));

    // Error adapters.
    write_file(kAdapterUnpaired, build_gguf(
        {{"general.type", "adapter"}, {"adapter.type", "lora"}}, {},
        {{"blk.0.attn_q.weight.lora_a", {2, 2}, 0, f32_bytes({1, 2, 3, 4})}}));
    write_file(kAdapterUnknown, build_gguf(
        {{"general.type", "adapter"}, {"adapter.type", "lora"}}, {},
        {{"blk.9.attn_q.weight.lora_a", {2, 2}, 0, f32_bytes({1, 2, 3, 4})},
         {"blk.9.attn_q.weight.lora_b", {3, 2}, 0, f32_bytes({1, 4, 7, 2, 5, 8})}}));
    // A claims in=5 but the base has in=2 → neither orientation fits.
    write_file(kAdapterBadShape, build_gguf(
        {{"general.type", "adapter"}, {"adapter.type", "lora"}}, {},
        {{"blk.0.attn_q.weight.lora_a", {2, 5}, 0, f32_bytes(std::vector<float>(10, 1.0f))},
         {"blk.0.attn_q.weight.lora_b", {3, 2}, 0, f32_bytes({1, 4, 7, 2, 5, 8})}}));
    write_file(kAdapterWrongType, build_gguf(
        {{"general.type", "adapter"}, {"adapter.type", "cvec"}}, {},
        {{"blk.0.attn_q.weight.lora_a", {2, 2}, 0, f32_bytes({1, 2, 3, 4})},
         {"blk.0.attn_q.weight.lora_b", {3, 2}, 0, f32_bytes({1, 4, 7, 2, 5, 8})}}));
}

}  // namespace

TEST(lora_folds_linear_and_embedding_targets) {
    setup_files();
    llama_model_config cfg;
    cfg.model_path = kBase;
    cfg.lora_path = kAdapter;
    llama_model m(cfg);
    m.load();

    // alpha=4, rank=2, default scale 1 → factor 2.
    // Linear: W'[o][i] = W + 2 * sum_j B[j][o] * A[i][j]
    const auto* q = m.get_weight("blk.0.attn_q.weight");
    REQUIRE(q && q->size() == 6);
    const float qexp[6] = {11, 24, 31, 68, 51, 112};
    for (size_t i = 0; i < 6; ++i) CHECK((*q)[i] == qexp[i]);

    // Embedding: E'[t][e] = E + 2 * sum_j A[t][j] * B[e][j]
    const auto* e = m.get_weight("token_embd.weight");
    REQUIRE(e && e->size() == 6);
    const float eexp[6] = {60, 67, 126, 141, 192, 215};
    for (size_t i = 0; i < 6; ++i) CHECK((*e)[i] == eexp[i]);

    // The Q8_0 tensor has no pair in this adapter: its raw bytes are untouched
    // (quantized tensors carry no FP32 copy, so check the device-visible bytes).
    const auto* fi = m.get_tensor_info("blk.1.ffn_down.weight");
    const QuantLayout Lf = quant_layout(QuantType::Q8_0);
    REQUIRE(fi && fi->raw_data.size() == 4 * static_cast<size_t>(Lf.block_bytes));
    CHECK(dequant_element(QuantType::Q8_0, fi->raw_data.data(), 0) > 0.99f);    // was 1
    CHECK(dequant_element(QuantType::Q8_0, fi->raw_data.data(), 16) == 0.0f);   // was 0
}

TEST(lora_scale_from_config) {
    setup_files();
    llama_model_config cfg;
    cfg.model_path = kBase;
    cfg.lora_path = kAdapter;
    cfg.lora_scales[kAdapter] = 0.5f;  // 0.5 * (4/2) = factor 1
    llama_model m(cfg);
    m.load();

    const auto* q = m.get_weight("blk.0.attn_q.weight");
    REQUIRE(q && q->size() == 6);
    const float qexp[6] = {6, 13, 17, 36, 28, 59};
    for (size_t i = 0; i < 6; ++i) CHECK((*q)[i] == qexp[i]);

    const auto* e = m.get_weight("token_embd.weight");
    CHECK(e && (*e)[0] == 35.0f && (*e)[5] == 115.0f);
}

TEST(lora_no_alpha_fold_requantizes_q8_target) {
    setup_files();
    llama_model_config cfg;
    cfg.model_path = kBase;
    cfg.lora_path = kAdapterNoAlpha;  // no alpha key → factor = scale = 1
    llama_model m(cfg);
    m.load();

    // Base rows were [1 x16, 0 x16]; the fold adds 1 exactly where it was 0.
    const auto* f = m.get_weight("blk.1.ffn_down.weight");
    REQUIRE(f && f->size() == 128);
    CHECK((*f)[16] == 1.0f);          // 0 + 1, exact
    CHECK((*f)[0] < 1.0f);            // original 127 * f16(1/127), unchanged
    CHECK((*f)[0] > 0.99f);

    // The device reads raw bytes for quantized tensors: re-quantization must
    // have moved the zero half to ~1 in raw_data too.
    const auto* info = m.get_tensor_info("blk.1.ffn_down.weight");
    const QuantLayout L = quant_layout(QuantType::Q8_0);
    CHECK(info && info->raw_data.size() == 4 * static_cast<size_t>(L.block_bytes));
    for (size_t blk = 0; blk < 4; ++blk)
        for (int i = 0; i < L.qk; ++i) {
            const float v = dequant_element(QuantType::Q8_0,
                                            info->raw_data.data() +
                                                blk * static_cast<size_t>(L.block_bytes),
                                            i);
            CHECK(v > 0.99f);  // before the fold half of these were 0
        }
}

TEST(lora_unpaired_adapter_throws) {
    setup_files();
    llama_model_config cfg;
    cfg.model_path = kBase;
    cfg.lora_path = kAdapterUnpaired;
    llama_model m(cfg);
    EXPECT_THROW(m.load(), std::runtime_error);
}

TEST(lora_unknown_base_throws) {
    setup_files();
    llama_model_config cfg;
    cfg.model_path = kBase;
    cfg.lora_path = kAdapterUnknown;
    llama_model m(cfg);
    EXPECT_THROW(m.load(), std::runtime_error);
}

TEST(lora_shape_mismatch_throws) {
    setup_files();
    llama_model_config cfg;
    cfg.model_path = kBase;
    cfg.lora_path = kAdapterBadShape;
    llama_model m(cfg);
    EXPECT_THROW(m.load(), std::runtime_error);
}

TEST(lora_wrong_adapter_type_throws) {
    setup_files();
    llama_model_config cfg;
    cfg.model_path = kBase;
    cfg.lora_path = kAdapterWrongType;
    llama_model m(cfg);
    EXPECT_THROW(m.load(), std::runtime_error);
}

TEST(lora_absent_config_leaves_weights_unchanged) {
    setup_files();
    llama_model_config cfg;
    cfg.model_path = kBase;
    llama_model m(cfg);
    m.load();
    const auto* q = m.get_weight("blk.0.attn_q.weight");
    CHECK(q && q->size() == 6);
    const float exp[6] = {1, 2, 3, 4, 5, 6};
    for (size_t i = 0; i < 6; ++i) CHECK((*q)[i] == exp[i]);
}

TEST_MAIN();
