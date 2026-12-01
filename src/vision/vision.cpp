/**
 * @brief Vision / mmproj implementation (Gemma-4 / Qwen3-VL / MiniCPM-V).
 *
 * Architecture:
 *   1. VisionModel::load() parses an mmproj-*.gguf (metadata + FP32 tensors).
 *   2. VisionEncoder::encode() runs: resize -> normalize -> patch embed
 *      (im2col+GEMM) -> [per-arch] positional params -> N x ViT block ->
 *      per-arch pool/merge -> projector -> output rows.
 *
 * Numerics: CPU FP32 loops (the CPU backend is tekom's reference). When Metal
 * is enabled (VisionEncoder's use_metal flag, capability-gated), the heavy
 * loops dispatch onto MetalBackend kernels; host-side ops (im2col build, rope,
 * elementwise GELU, pixel-shuffle, avg-pool, sinusoidal pos-embed, RMS/LayerNorm
 * for LayerNorm paths) stay on host. The pure-CPU path is byte-identical.
 */

#include "tekom/vision/vision.h"
#include "tekom/ir/gguf_parser.h"
#ifdef HAVE_METAL
#include "tekom/backend/metal/metal_backend.h"
#endif
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace tekom {

namespace {

// ──────────────────────────── math primitives ────────────────────────────

inline float gelu_tanh(float x) {
    // ggml_gelu = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 x^3)))
    constexpr float k0 = 0.7978845608028654f;  // sqrt(2/pi)
    constexpr float k1 = 0.044715f;
    return 0.5f * x * (1.0f + std::tanh(k0 * (x + k1 * x * x * x)));
}

/**
 * GEMM: out[m, n] = sum_k x[m, k] * W[k, n]
 * x is [M, K] row-major; W is [K, N] row-major (GGUF ne[0]-innermost weight
 * layout, where ne[0] = K and ne[1] = N is exactly [K, N] with the inner dim
 * being the contraction); out is [M, N] row-major.
 */
void matmul_cpu(const float* x, size_t M, size_t K, const float* W, size_t N, float* out) {
    for (size_t m = 0; m < M; ++m) {
        float* out_m = out + m * N;
        const float* x_m = x + m * K;
        for (size_t n = 0; n < N; ++n) out_m[n] = 0.0f;
        for (size_t k = 0; k < K; ++k) {
            float xv = x_m[k];
            const float* W_k = W + k * N;
            for (size_t n = 0; n < N; ++n) out_m[n] += xv * W_k[n];
        }
    }
}

/** Same as matmul + optional clamp before and after the GEMM (Gemma-4). */
void matmul_clamped_cpu(const float* x, size_t M, size_t K, const float* W, size_t N,
                        float inp_min, float inp_max, float out_min, float out_max,
                        float* out) {
    for (size_t m = 0; m < M; ++m) {
        float* out_m = out + m * N;
        const float* x_m = x + m * K;
        for (size_t n = 0; n < N; ++n) out_m[n] = 0.0f;
        for (size_t k = 0; k < K; ++k) {
            float xv = x_m[k];
            xv = std::clamp(xv, inp_min, inp_max);
            const float* W_k = W + k * N;
            for (size_t n = 0; n < N; ++n) out_m[n] += xv * W_k[n];
        }
        for (size_t n = 0; n < N; ++n) out_m[n] = std::clamp(out_m[n], out_min, out_max);
    }
}

/** GELU activation (tanh approximation) applied in place. */
/** GeGLU (gated GELU): tmp = gelu(cur) * tmp. */
/**
 * [n, d] RMS-norm along the d axis. Returns new tensor [n, d].
 * (Weighted, per the reference build_norm with RMS norm.)
 */
std::vector<float> rms_norm_rows_cpu(const float* x, size_t n, size_t d, const float* w, float eps) {
    std::vector<float> out(n * d);
    for (size_t i = 0; i < n; ++i) {
        double sum = 0.0;
        for (size_t j = 0; j < d; ++j) { double v = static_cast<double>(x[i * d + j]); sum += v * v; }
        float scale = 1.0f / std::sqrt(static_cast<float>(sum / static_cast<double>(d)) + eps);
        for (size_t j = 0; j < d; ++j) out[i * d + j] = x[i * d + j] * scale * (w ? w[j] : 1.0f);
    }
    return out;
}

/**
 * Unmasked (non-causal) scaled-dot-product attention over every head, token-major:
 * q/k/v/out are [n_tokens, n_head * d_head]. Softmax is per query row (max-subtracted,
 * in-place on scores). Byte-identical to the inline per-head loops this helper replaces.
 */
void attention_cpu(const float* q, const float* k, const float* v, float* out,
                   size_t n_q, size_t n_kv, size_t n_head, size_t d_head, float scale) {
    std::vector<float> scores(n_q * n_kv);
    for (size_t hh = 0; hh < n_head; ++hh) {
        for (size_t i = 0; i < n_q; ++i) {
            for (size_t j = 0; j < n_kv; ++j) {
                float s = 0.0f;
                const float* qp = q + (i * n_head + hh) * d_head;
                const float* kp = k + (j * n_head + hh) * d_head;
                for (size_t d = 0; d < d_head; ++d) s += qp[d] * kp[d];
                scores[i * n_kv + j] = s * scale;
            }
        }
        for (size_t i = 0; i < n_q; ++i) {
            float* row = scores.data() + i * n_kv;
            float maxv = *std::max_element(row, row + n_kv);
            float sum = 0.0f;
            for (size_t j = 0; j < n_kv; ++j) { row[j] = std::exp(row[j] - maxv); sum += row[j]; }
            for (size_t j = 0; j < n_kv; ++j) row[j] /= sum;
        }
        for (size_t i = 0; i < n_q; ++i) {
            for (size_t d = 0; d < d_head; ++d) {
                float s = 0.0f;
                for (size_t j = 0; j < n_kv; ++j) s += scores[i * n_kv + j] * v[(j * n_head + hh) * d_head + d];
                out[(i * n_head + hh) * d_head + d] = s;
            }
        }
    }
}

/**
 * Heavy-op dispatcher: routes each encoder op to a Metal kernel when `metal`
 * is non-null (opt-in, capability-gated), otherwise runs the exact CPU reference
 * (byte-identical to the pre-Metal implementation).
 *
 * Layout assumptions (matching the CPU reference):
 *   matmul / matmul_clamped: W is [K, N] row-major (ne[0] = K inner)
 *   matmul_nk:               W is [N, K] row-major (patch-embed layout)
 *   attention:               q/k/v/out are [n_tokens, n_head * d_head]
 *   rms_norm_rows:           x/out are [n, d]
 */
struct Ops {
    MetalBackend* metal = nullptr;  // nullptr = pure-CPU path

    void matmul(const float* x, size_t M, size_t K, const float* W, size_t N, float* out) const {
#ifdef HAVE_METAL
        if (metal) { metal->dispatch_matmul(x, W, out, M, K, N); return; }
#endif
        matmul_cpu(x, M, K, W, N, out);
    }

    void matmul_nk(const float* x, size_t M, size_t K, const float* W, size_t N, float* out) const {
#ifdef HAVE_METAL
        if (metal) { metal->dispatch_matmul_nk(x, W, out, M, K, N); return; }
#endif
        for (size_t m = 0; m < M; ++m) {
            for (size_t n = 0; n < N; ++n) {
                float sum = 0.0f;
                for (size_t k = 0; k < K; ++k) sum += x[m * K + k] * W[n * K + k];
                out[m * N + n] = sum;
            }
        }
    }

    void matmul_clamped(const float* x, size_t M, size_t K, const float* W, size_t N,
                        float inp_min, float inp_max, float out_min, float out_max,
                        float* out) const {
#ifdef HAVE_METAL
        if (metal) { metal->dispatch_matmul_clamped(x, W, out, M, K, N, inp_min, inp_max, out_min, out_max); return; }
#endif
        matmul_clamped_cpu(x, M, K, W, N, inp_min, inp_max, out_min, out_max, out);
    }

    void rms_norm_rows(const float* x, size_t n, size_t d, const float* w, float eps, float* out) const {
#ifdef HAVE_METAL
        if (metal && w) { metal->dispatch_rms_norm_with_weights(x, w, out, n, d, eps); return; }
#endif
        auto t = rms_norm_rows_cpu(x, n, d, w, eps);
        std::memcpy(out, t.data(), n * d * sizeof(float));
    }

    void attention(const float* q, const float* k, const float* v, float* out,
                   size_t n_q, size_t n_kv, size_t n_head, size_t d_head, float scale) const {
#ifdef HAVE_METAL
        if (metal) {
            metal->dispatch_flash_attention(q, k, v, out, 1, n_head, n_head, n_q, n_kv, d_head, scale, false);
            return;
        }
#endif
        attention_cpu(q, k, v, out, n_q, n_kv, n_head, d_head, scale);
    }
};

std::vector<float> layer_norm_rows(const float* x, size_t n, size_t d, const float* w, const float* b, float eps) {
    std::vector<float> out(n * d);
    for (size_t i = 0; i < n; ++i) {
        double mean = 0.0;
        for (size_t j = 0; j < d; ++j) mean += static_cast<double>(x[i * d + j]);
        mean /= static_cast<double>(d);
        double var = 0.0;
        for (size_t j = 0; j < d; ++j) { double diff = static_cast<double>(x[i * d + j]) - mean; var += diff * diff; }
        var /= static_cast<double>(d);
        float scale = 1.0f / std::sqrt(static_cast<float>(var) + eps);
        for (size_t j = 0; j < d; ++j) {
            float v = (static_cast<float>(x[i * d + j]) - static_cast<float>(mean)) * scale;
            v = w ? v * w[j] : v;
            v = b ? v + b[j] : v;
            out[i * d + j] = v;
        }
    }
    return out;
}

// ──────────────────────────── resize (bilinear) ────────────────────────────

std::vector<float> resize_bilinear_impl(const float* rgb, int width, int height,
                                        int out_w, int out_h) {
    std::vector<float> out(static_cast<size_t>(out_w * out_h * 3));
    const float scale_x = static_cast<float>(width) / static_cast<float>(out_w);
    const float scale_y = static_cast<float>(height) / static_cast<float>(out_h);
    for (int y = 0; y < out_h; ++y) {
        float src_y = (static_cast<float>(y) + 0.5f) * scale_y - 0.5f;
        int y0 = static_cast<int>(std::floor(src_y));
        int y1 = y0 + 1;
        float ly = src_y - static_cast<float>(y0);
        y0 = std::clamp(y0, 0, height - 1);
        y1 = std::clamp(y1, 0, height - 1);
        for (int x = 0; x < out_w; ++x) {
            float src_x = (static_cast<float>(x) + 0.5f) * scale_x - 0.5f;
            int x0 = static_cast<int>(std::floor(src_x));
            int x1 = x0 + 1;
            float lx = src_x - static_cast<float>(x0);
            x0 = std::clamp(x0, 0, width - 1);
            x1 = std::clamp(x1, 0, width - 1);
            for (int c = 0; c < 3; ++c) {
                size_t src0 = static_cast<size_t>(y0 * width + x0) * 3 + static_cast<size_t>(c);
                size_t src1 = static_cast<size_t>(y1 * width + x0) * 3 + static_cast<size_t>(c);
                size_t src2 = static_cast<size_t>(y0 * width + x1) * 3 + static_cast<size_t>(c);
                size_t src3 = static_cast<size_t>(y1 * width + x1) * 3 + static_cast<size_t>(c);
                float v00 = rgb[src0];
                float v01 = rgb[src1];
                float v10 = rgb[src2];
                float v11 = rgb[src3];
                float top = v00 + (v10 - v00) * lx;
                float bot = v01 + (v11 - v01) * lx;
                out[static_cast<size_t>(y * out_w + x) * 3 + static_cast<size_t>(c)] = top + (bot - top) * ly;
            }
        }
    }
    return out;
}

// ──────────────────────────── metadata helpers ────────────────────────────

static int u32_meta(const std::map<std::string, std::string>& meta, const std::string& key, int default_v) {
    auto it = meta.find(key);
    if (it == meta.end()) return default_v;
    try { return std::stoi(it->second); } catch (...) { return default_v; }
}

static float f32_meta(const std::map<std::string, std::string>& meta, const std::string& key, float default_v) {
    auto it = meta.find(key);
    if (it == meta.end()) return default_v;
    try { return std::stof(it->second); } catch (...) { return default_v; }
}

static std::string string_meta(const std::map<std::string, std::string>& meta, const std::string& key, const std::string& default_v) {
    auto it = meta.find(key);
    if (it == meta.end()) return default_v;
    return it->second;
}

/** Parse the generic [1,2,3] int array; the float array parse is delegated to
 * the GGUF parser's own get_float_array. */
}  // namespace

// ──────────────────────────── VisionModel::load ────────────────────────────

VisionModel VisionModel::load(const std::string& path) {
    auto meta = GgufParser::get_metadata(path);

    VisionSpec spec;
    spec.image_size         = u32_meta(meta, "clip.vision.image_size", 224);
    spec.patch_size         = u32_meta(meta, "clip.vision.patch_size", 16);
    spec.embedding_length   = u32_meta(meta, "clip.vision.embedding_length", 768);
    spec.feed_forward_length = u32_meta(meta, "clip.vision.feed_forward_length", 3072);
    spec.block_count        = u32_meta(meta, "clip.vision.block_count", 16);
    spec.head_count         = u32_meta(meta, "clip.vision.attention.head_count", 12);
    spec.projection_dim     = u32_meta(meta, "clip.vision.projection_dim", 1536);
    spec.epsilon            = f32_meta(meta, "clip.vision.attention.layer_norm_epsilon", 1e-6f);
    spec.projector_type     = string_meta(meta, "clip.vision.projector_type",
                                          string_meta(meta, "clip.projector_type", "gemma4v"));
    // image_mean/std: float arrays
    try { spec.image_mean = GgufParser::get_float_array(path, "clip.vision.image_mean"); } catch (...) {}
    try { spec.image_std  = GgufParser::get_float_array(path, "clip.vision.image_std"); } catch (...) {}
    if (spec.image_mean.empty()) spec.image_mean = {0.0f, 0.0f, 0.0f};
    if (spec.image_std.empty())  spec.image_std  = {1.0f, 1.0f, 1.0f};

    // n_merge: gemma4v -> default 3, minicpmv -> default 2 (or 4), qwen3vl -> 2
    spec.n_merge = u32_meta(meta, "clip.vision.projector.scale_factor", 0);
    if (spec.n_merge <= 0) {
        // default by family
        if (spec.projector_type.find("gemma4v") != std::string::npos)       spec.n_merge = 3;
        else if (spec.projector_type.find("minicpmv") != std::string::npos) spec.n_merge = 4;
        else if (spec.projector_type.find("qwen3vl")  != std::string::npos) spec.n_merge = 2;
        else if (spec.projector_type.find("llava") != std::string::npos)     spec.n_merge = 2;
        else                                                            spec.n_merge = 1;
    }
    // qwen3vl also has the spatial_merge_size key
    int spatial = u32_meta(meta, "clip.vision.spatial_merge_size", 0);
    if (spatial > 0) spec.n_merge = spatial;

    // rope_theta from the reference: gemma4v uses 100.0, qwen3vl/mrope uses 10000
    spec.rope_theta = 100.0f;
    if (spec.projector_type.find("qwen") != std::string::npos) spec.rope_theta = 10000.0f;

    // use_gelu: gemma4 uses GELU; qwen3vl uses use_gelu=1 (default gelu too)
    spec.use_gelu = true;
    {
        auto it = meta.find("clip.use_gelu");
        if (it != meta.end()) spec.use_gelu = (it->second == "true" || it->second == "1" || it->second == "1.0");
    }

    // Load tensors via the GGUF parser (float tensors are dequantized eagerly).
    VisionModel vm;
    vm.spec_ = spec;

    IRGraph graph = GgufParser::parse_shards(path);
    for (const auto& layer : graph.layers) {
        const std::string& name = layer.name;
        // Vision tensors only: v.* (encoder), mm.* (projector), resampler.*
        // (minicpmv projector). Skip audio/text tensors.
        const bool vision = name.rfind("v.", 0) == 0
                         || name.rfind("mm.", 0) == 0
                         || name.rfind("resampler.", 0) == 0;
        if (!vision) continue;
        if (layer.weight_data.empty()) {
            if (!layer.raw_data.empty()) {
                // quantized tensor — reject for vision (shouldn't happen)
                throw std::runtime_error("Vision tensor is quantized (unsupported): " + name);
            }
            continue;  // zero-element scalar (e.g. some metadata-only tensors)
        }
        VisionTensor vt;
        vt.data = layer.weight_data;
        vt.shape = layer.weight_shape;
        vm.tensors_[name] = std::move(vt);
    }
    if (vm.tensors_.empty()) {
        throw std::runtime_error("VisionModel: no vision tensors found in " + path);
    }
    // Sanity: the model must have patch_embd and (for gemma4v) mm projection.
    if (!vm.has_tensor("v.patch_embd.weight")) {
        throw std::runtime_error("VisionModel: missing v.patch_embd.weight in " + path);
    }
    return vm;
}

const VisionTensor& VisionModel::tensor(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        throw std::runtime_error("VisionModel: tensor not found: " + name);
    }
    return it->second;
}

std::vector<std::string> VisionModel::tensor_names() const {
    std::vector<std::string> out;
    for (const auto& [name, _] : tensors_) out.push_back(name);
    return out;
}

// ──────────────────────────── preprocessing ────────────────────────────

std::vector<float> resize_bilinear(const float* rgb, int width, int height,
                                   int out_w, int out_h) {
    return resize_bilinear_impl(rgb, width, height, out_w, out_h);
}

std::vector<float> normalize_image(const float* resized, size_t size,
                                   const std::vector<float>& mean,
                                   const std::vector<float>& stdv) {
    size_t n = size * size * 3;
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) {
        size_t c = i % 3;
        float m = mean.size() >= 3 ? mean[c] : 0.0f;
        float st = stdv.size() >= 3 ? stdv[c] : 1.0f;
        out[i] = (resized[i] - m) / st;
    }
    return out;
}

// ──────────────────────────── VisionEncoder ────────────────────────────

namespace {

/** Load gemma4v per-layer clamp info: (weight_name) -> [inp_min, inp_max, out_min, out_max]. */
std::map<std::string, std::vector<float>> load_gemma4v_clamps(const VisionModel& model) {
    std::map<std::string, std::vector<float>> out;
    for (const auto& name : model.tensor_names()) {
        if (name.find(".weight") == std::string::npos) continue;
        std::string inp_min  = name.substr(0, name.size() - 7) + ".input_min";
        std::string inp_max  = name.substr(0, name.size() - 7) + ".input_max";
        std::string out_min  = name.substr(0, name.size() - 7) + ".output_min";
        std::string out_max  = name.substr(0, name.size() - 7) + ".output_max";
        auto get = [&](const std::string& n) {
            if (!model.has_tensor(n)) return std::numeric_limits<float>::quiet_NaN();
            const auto& t = model.tensor(n);
            return t.data.empty() ? std::numeric_limits<float>::quiet_NaN() : t.data[0];
        };
        float imn = get(inp_min);
        float imax = get(inp_max);
        float omn = get(out_min);
        float omax = get(out_max);
        // Missing clamp entries => no clamping for this weight
        if (std::isnan(imn) && std::isnan(imax) && std::isnan(omn) && std::isnan(omax)) continue;
        float lo_in  = std::isnan(imn)  ? -std::numeric_limits<float>::max() : imn;
        float hi_in  = std::isnan(imax) ?  std::numeric_limits<float>::max() : imax;
        float lo_out = std::isnan(omn)  ? -std::numeric_limits<float>::max() : omn;
        float hi_out = std::isnan(omax) ?  std::numeric_limits<float>::max() : omax;
        out[name] = {lo_in, hi_in, lo_out, hi_out};
    }
    return out;
}


/**
 * m-rope for qwen3vl-style vision encoders:
 * - mode VISION, sections [d_head/4, d_head/4, d_head/4, d_head/4]
 * - indep_sects = true (vision)
 * - NEOX pairs (i, i + d_head/2) for i in [0, d_head/2)
 * - pair ic uses angle = (ic<16 ? h : w) * theta_scale^(ic % 16)
 * Q and K point to [n_patches * n_head * d_head] buffers (row-major per patch).
 */
inline void mrope_apply(float* q, float* k, size_t n_patches, size_t n_head, size_t d_head,
                       const std::vector<int32_t>& h_of,
                       const std::vector<int32_t>& w_of, float theta_scale) {
    const size_t half = d_head / 2;    // pairs = half (e.g. 32)
    for (size_t i = 0; i < n_patches; ++i) {
        int h = h_of[i];
        int w = w_of[i];
        for (size_t hh = 0; hh < n_head; ++hh) {
            float* qp = q + (i * n_head + hh) * d_head;
            float* kp = k + (i * n_head + hh) * d_head;
            for (size_t j = 0; j < half; ++j) {
                int sector = static_cast<int>(j % 32);  // pairs are i in 0..31 (half=32)
                float theta = (sector < 16 ? static_cast<float>(h) : static_cast<float>(w)) *
                              std::pow(theta_scale, static_cast<float>(sector % 16));
                float c = std::cos(theta);
                float s = std::sin(theta);
                {
                    float x0 = qp[j], x1 = qp[j + half];
                    qp[j] = x0 * c - x1 * s;
                    qp[j + half] = x0 * s + x1 * c;
                }
                {
                    float x0 = kp[j], x1 = kp[j + half];
                    kp[j] = x0 * c - x1 * s;
                    kp[j + half] = x0 * s + x1 * c;
                }
            }
        }
    }
}

/** RMS-norm along the head dim (per-vector), with optional weight. */
inline void rms_norm_inplace_small(float* x, size_t d, const float* w, float eps) {
    double sum = 0.0;
    for (size_t j = 0; j < d; ++j) { double v = static_cast<double>(x[j]); sum += v * v; }
    float scale = 1.0f / std::sqrt(static_cast<float>(sum / static_cast<double>(d)) + eps);
    for (size_t j = 0; j < d; ++j) x[j] = x[j] * scale * (w ? w[j] : 1.0f);
}

/** 2D NEOX rope for one head: first half (dims [0,h/2)) rotated by pos_x,
 *  second half (dims [h/2,h)) rotated by pos_y. Rotation pairs dims (i, i+h/2). */
inline void rope_2d_neox(float* x, size_t d, int pos_x, int pos_y, float theta_scale) {
    size_t half = d / 2;
    size_t pairs = half / 2;
    // first half dims [0, half): pairs (i, i + pairs)
    for (size_t i = 0; i < pairs; ++i) {
        float angle = static_cast<float>(pos_x) * std::pow(theta_scale, static_cast<float>(i));
        float c = std::cos(angle), s = std::sin(angle);
        float x0 = x[i], x1 = x[i + pairs];
        x[i] = x0 * c - x1 * s;
        x[i + pairs] = x0 * s + x1 * c;
    }
    // second half dims [half, d): pairs (half+i, half+pairs+i)
    for (size_t i = 0; i < pairs; ++i) {
        float angle = static_cast<float>(pos_y) * std::pow(theta_scale, static_cast<float>(i));
        float c = std::cos(angle), s = std::sin(angle);
        size_t base = half + i;
        float x0 = x[base], x1 = x[base + pairs];
        x[base] = x0 * c - x1 * s;
        x[base + pairs] = x0 * s + x1 * c;
    }
}

/** Clamp map lookup for the projector input weight ("mm.input_projection.weight"). */
inline std::vector<float> clamps_for_projector(const VisionModel& model) {
    auto clamps = load_gemma4v_clamps(model);
    auto it = clamps.find("mm.input_projection.weight");
    return it != clamps.end() ? it->second : std::vector<float>{};
}

/** Read the scaler + std_bias/scale tensors. */
struct Gemma4Std {
    bool has_std = false;
    float std_bias = 0.0f;
    float std_scale = 1.0f;
};

Gemma4Std load_std(const VisionModel& model) {
    Gemma4Std s;
    auto get_scalar = [&](const std::string& n) {
        if (!model.has_tensor(n)) return std::numeric_limits<float>::quiet_NaN();
        const auto& t = model.tensor(n);
        return t.data.empty() ? std::numeric_limits<float>::quiet_NaN() : t.data[0];
    };
    float bias = get_scalar("v.std_bias");
    float scale = get_scalar("v.std_scale");
    if (!std::isnan(bias) && !std::isnan(scale)) {
        s.has_std = true;
        s.std_bias = bias;
        s.std_scale = scale;
    }
    return s;
}

/**
 * Generic ViT core: runs the patch embed, per-layer attention+FFN, plus
 * optional final norm. Rope/pos handling is supplied per-arch via callback.
 *
 * Inputs (all row-major):
 *   x_tokens  [n_patches x embd] — after patch embed + pos add
 * Layers get:
 *   ln1/ln2 weights (RMS/LayerNorm), attn weights (separate or fused), ffn weights
 *   Optional gemma4v-style clamping + layer scales + V rms-norm after Q/K/V.
 */
struct ViTLayer {
    // norm (RMS or LayerNorm per config)
    std::vector<float> ln1_w, ln1_b;
    std::vector<float> ln2_w, ln2_b;
    // attention: separate q/k/v (ne[0]=in dim, ne[1]=out dim)
    std::vector<float> attn_q_w, attn_k_w, attn_v_w, attn_out_w;
    std::vector<float> attn_q_norm_w, attn_k_norm_w;  // per-head (optional)
    // FFN (up/gate/down)
    std::vector<float> ffn_up_w, ffn_gate_w, ffn_down_w;
    // gemma4v post norms (RMS, no bias)
    std::vector<float> attn_post_norm_w, ffn_post_norm_w;
};

}  // namespace

// ──────────────────────────── VisionEncoder ctor ────────────────────────────

VisionEncoder::VisionEncoder(const VisionModel& model, bool use_metal)
    : model_(model), spec_(model.spec()) {
#ifdef HAVE_METAL
    if (use_metal) {
        if (MetalBackend::is_available()) {
            metal_ = std::make_unique<MetalBackend>();
        } else {
            std::cerr << "[VisionEncoder] use_metal=true but Metal is unavailable; "
                      << "falling back to the pure-CPU path" << std::endl;
        }
    }
#else
    (void)use_metal;
#endif
    // derive head dim
    (void)0;
    if (spec_.head_count <= 0) {
        throw std::runtime_error("VisionEncoder: head_count must be > 0");
    }
    if (spec_.embedding_length % spec_.head_count != 0) {
        throw std::runtime_error("VisionEncoder: embedding_length must be divisible by head_count");
    }
    if (spec_.projector_type == "gemma4v" || spec_.projector_type == "gemma4uv") {
        // gemma4v: image 224 -> grid 14x14 -> 196 patches; pool k=n_merge stride=n_merge
        int grid = spec_.image_size / spec_.patch_size;
        int pooled = (grid - spec_.n_merge) / spec_.n_merge + 1;
        output_tokens_ = pooled * pooled;
    } else if (spec_.projector_type == "qwen3vl_merger") {
        // qwen3vl: window-major tokens = n_patches (48x48 = 2304), then pixel-shuffle
        // to n_patches/(n_merge*n_merge) tokens.
        int grid = spec_.image_size / spec_.patch_size;
        output_tokens_ = (grid * grid) / (spec_.n_merge * spec_.n_merge);
    } else if (spec_.projector_type == "minicpmv") {
        // minicpmv resampler: fixed number of queries (default 64/96, use n_merge
        // fallback for now). We use the fixed n_merge-based count for the simple path.
        output_tokens_ = 64;
    } else {
        throw std::runtime_error("VisionEncoder: unsupported projector_type: " + spec_.projector_type);
    }
}

VisionEncoder::~VisionEncoder() = default;


// ──────────────────────────── gemma4v ────────────────────────────

void VisionEncoder::encode_gemma4v(const float* resized, size_t grid, std::vector<float>& out) {
    const VisionModel& model = model_;
#ifdef HAVE_METAL
    Ops ops{metal_.get()};
#else
    Ops ops{nullptr};
#endif
    const VisionSpec& spec = spec_;
    const size_t n_embd = static_cast<size_t>(spec.embedding_length);
    const size_t n_head = static_cast<size_t>(spec.head_count);
    const size_t d_head = n_embd / n_head;
    const size_t n_layer = static_cast<size_t>(spec.block_count);
    const size_t n_ff = static_cast<size_t>(spec.feed_forward_length);
    const size_t patch = static_cast<size_t>(spec.patch_size);
    const size_t grid_size = grid;
    const size_t n_patches = grid_size * grid_size;
    const float eps = spec.epsilon;
    const float theta_base = 100.0f;
    const float theta_scale = std::pow(theta_base, -2.0f / 32.0f);
    const float kq_scale = 1.0f;  // gemma4v: QK norms make un-scaled attention

    auto clamps = load_gemma4v_clamps(model);

    // ── 1. patch embed (img -> patches), with the 2x-1 scale ──
    const auto& patch_w = model.tensor("v.patch_embd.weight").data;
    const size_t patch_in = patch * patch * 3;
    std::vector<float> tokens(static_cast<size_t>(n_patches) * n_embd);
    if (ops.metal) {
        // im2col on host (small), the GEMM itself on Metal.
        std::vector<float> im2col(n_patches * patch_in);
        for (size_t py = 0; py < grid_size; ++py) {
            for (size_t px = 0; px < grid_size; ++px) {
                size_t t_idx = py * grid_size + px;
                size_t img_x = px * patch;
                size_t img_y = py * patch;
                for (size_t h = 0; h < patch; ++h) {
                    for (size_t w = 0; w < patch; ++w) {
                        for (size_t c = 0; c < 3; ++c) {
                            float raw = resized[((img_y + h) * static_cast<size_t>(spec.image_size) + (img_x + w)) * 3 + c];
                            im2col[t_idx * patch_in + (w + patch * h + patch * patch * c)] = raw * 2.0f - 1.0f;
                        }
                    }
                }
            }
        }
        ops.matmul_nk(im2col.data(), n_patches, patch_in, patch_w.data(), n_embd, tokens.data());
    } else {
        for (size_t py = 0; py < grid_size; ++py) {
            for (size_t px = 0; px < grid_size; ++px) {
                size_t t_idx = py * grid_size + px;
                size_t img_x = px * patch;
                size_t img_y = py * patch;
                for (size_t n = 0; n < n_embd; ++n) {
                    const float* pw = patch_w.data() + n * (patch * patch * 3);
                    float sum = 0.0f;
                    for (size_t h = 0; h < patch; ++h) {
                        for (size_t w = 0; w < patch; ++w) {
                            for (size_t c = 0; c < 3; ++c) {
                                float raw = resized[((img_y + h) * static_cast<size_t>(spec.image_size) + (img_x + w)) * 3 + c];
                                float scaled = raw * 2.0f - 1.0f;
                                sum += scaled * pw[w + patch * h + patch * patch * c];
                            }
                        }
                    }
                    tokens[t_idx * n_embd + n] = sum;
                }
            }
        }
    }

    // ── 2. positional add (2 lookup tables: x and y) ──
    const auto& pos_shape = model.tensor("v.position_embd.weight").shape;
    const int pos_size_x = static_cast<int>(pos_shape[1]);  // 10240 (positions per table)
    const float* pos_w = model.tensor("v.position_embd.weight").data.data();
    const size_t grid_w = grid_size;  // n_cols
    std::vector<int32_t> pos_x(n_patches), pos_y(n_patches);
    for (size_t i = 0; i < n_patches; ++i) { pos_x[i] = static_cast<int32_t>(i % grid_w); pos_y[i] = static_cast<int32_t>(i / grid_w); }
    for (size_t i = 0; i < n_patches; ++i) {
        for (size_t d = 0; d < n_embd; ++d) {
            float v = tokens[i * n_embd + d];
            v += pos_w[d + n_embd * static_cast<size_t>(pos_x[i])];
            v += pos_w[d + n_embd * (static_cast<size_t>(pos_y[i]) + static_cast<size_t>(pos_size_x))];
            tokens[i * n_embd + d] = v;
        }
    }

    // ── 3. ViT blocks ──
    // gemma4v: RMS norm, separate q/k/v + per-head q/k_norm, 2D NEOX rope,
    // V rms-norm, unmasked attention, RMS attn/ffn post-norms, GELU-gated FFN,
    // clamped linear on every weight.
    std::vector<float> inp_l = tokens;   // residual

    auto layer_weight = [&](size_t il, const std::string& leaf) {
        return model.tensor("v.blk." + std::to_string(il) + "." + leaf);
    };

    for (size_t il = 0; il < n_layer; ++il) {
        // ln1: RMS norm
        auto ln1_w = layer_weight(il, "ln1.weight").data;
        std::vector<float> cur(n_patches * n_embd);
        ops.rms_norm_rows(inp_l.data(), n_patches, n_embd, ln1_w.data(), eps, cur.data());

        // Q/K/V (separate; no bias)
        auto q_w = layer_weight(il, "attn_q.weight").data;
        auto k_w = layer_weight(il, "attn_k.weight").data;
        auto v_w = layer_weight(il, "attn_v.weight").data;
        auto o_w = layer_weight(il, "attn_out.weight").data;
        std::vector<float> q(n_patches * n_embd), k(n_patches * n_embd), v(n_patches * n_embd);
        {
            auto it = clamps.find("v.blk." + std::to_string(il) + ".attn_q.weight");
            if (it != clamps.end()) {
                ops.matmul_clamped(cur.data(), n_patches, n_embd, q_w.data(), n_embd,
                                   it->second[0], it->second[1], it->second[2], it->second[3], q.data());
            } else {
                ops.matmul(cur.data(), n_patches, n_embd, q_w.data(), n_embd, q.data());
            }
            it = clamps.find("v.blk." + std::to_string(il) + ".attn_k.weight");
            if (it != clamps.end()) {
                ops.matmul_clamped(cur.data(), n_patches, n_embd, k_w.data(), n_embd,
                                   it->second[0], it->second[1], it->second[2], it->second[3], k.data());
            } else {
                ops.matmul(cur.data(), n_patches, n_embd, k_w.data(), n_embd, k.data());
            }
            it = clamps.find("v.blk." + std::to_string(il) + ".attn_v.weight");
            if (it != clamps.end()) {
                ops.matmul_clamped(cur.data(), n_patches, n_embd, v_w.data(), n_embd,
                                   it->second[0], it->second[1], it->second[2], it->second[3], v.data());
            } else {
                ops.matmul(cur.data(), n_patches, n_embd, v_w.data(), n_embd, v.data());
            }
        }

        // per-head q/k norm (RMS, no bias) + 2D NEOX rope
        auto q_norm = layer_weight(il, "attn_q_norm.weight").data;
        auto k_norm = layer_weight(il, "attn_k_norm.weight").data;
        std::vector<float> q_h(q), k_h(k), v_h(v);
        // q/k biased by per-head norm, then rope
        for (size_t i = 0; i < n_patches; ++i) {
            size_t t = i;
            for (size_t hh = 0; hh < n_head; ++hh) {
                float* qp = &q_h[(t * n_head + hh) * d_head];
                float* kp = &k_h[(t * n_head + hh) * d_head];
                rms_norm_inplace_small(qp, d_head, q_norm.data(), eps);
                rms_norm_inplace_small(kp, d_head, k_norm.data(), eps);
            }
        }
        // 2D NEOX rope: first half (dims 0..d_head/2-1) rotated by pos_x,
        // second half (dims d_head/2..d_head-1) by pos_y.
        for (size_t i = 0; i < n_patches; ++i) {
            for (size_t hh = 0; hh < n_head; ++hh) {
                float* qp = &q_h[(i * n_head + hh) * d_head];
                float* kp = &k_h[(i * n_head + hh) * d_head];
                rope_2d_neox(qp, d_head, pos_x[i], pos_y[i], theta_scale);
                rope_2d_neox(kp, d_head, pos_x[i], pos_y[i], theta_scale);
            }
        }

        // V rms-norm (per head, no weight)
        for (size_t i = 0; i < n_patches; ++i) {
            for (size_t hh = 0; hh < n_head; ++hh) {
                float* vp = &v_h[(i * n_head + hh) * d_head];
                rms_norm_inplace_small(vp, d_head, nullptr, eps);
            }
        }

        // attention (non-causal, no mask) — unified dispatch (Metal or CPU)
        std::vector<float> attn_out(n_patches * n_embd, 0.0f);
        ops.attention(q_h.data(), k_h.data(), v_h.data(), attn_out.data(),
                      n_patches, n_patches, n_head, d_head, kq_scale);

        // O proj + attn post-norm + residual
        auto o_it = clamps.find("v.blk." + std::to_string(il) + ".attn_out.weight");
        std::vector<float> o_out(n_patches * n_embd);
        if (o_it != clamps.end()) {
            ops.matmul_clamped(attn_out.data(), n_patches, n_embd, o_w.data(), n_embd,
                               o_it->second[0], o_it->second[1], o_it->second[2], o_it->second[3], o_out.data());
        } else {
            ops.matmul(attn_out.data(), n_patches, n_embd, o_w.data(), n_embd, o_out.data());
        }
        auto attn_post = layer_weight(il, "attn_post_norm.weight").data;
        std::vector<float> o_normed(n_patches * n_embd);
        ops.rms_norm_rows(o_out.data(), n_patches, n_embd, attn_post.data(), eps, o_normed.data());
        for (size_t i = 0; i < n_patches * n_embd; ++i) o_normed[i] += inp_l[i];
        inp_l = o_normed;

        // ln2
        auto ln2_w = layer_weight(il, "ln2.weight").data;
        ops.rms_norm_rows(inp_l.data(), n_patches, n_embd, ln2_w.data(), eps, cur.data());

        // FFN: up + gate → GeGLU → down (GELU with gate)
        auto up_w = layer_weight(il, "ffn_up.weight").data;
        auto gate_w = layer_weight(il, "ffn_gate.weight").data;
        auto down_w = layer_weight(il, "ffn_down.weight").data;
        std::vector<float> up(n_patches * n_ff), gate(n_patches * n_ff);
        auto up_it = clamps.find("v.blk." + std::to_string(il) + ".ffn_up.weight");
        auto gate_it = clamps.find("v.blk." + std::to_string(il) + ".ffn_gate.weight");
        auto down_it = clamps.find("v.blk." + std::to_string(il) + ".ffn_down.weight");
        if (up_it != clamps.end()) {
            ops.matmul_clamped(cur.data(), n_patches, n_embd, up_w.data(), n_ff,
                               up_it->second[0], up_it->second[1], up_it->second[2], up_it->second[3], up.data());
        } else {
            ops.matmul(cur.data(), n_patches, n_embd, up_w.data(), n_ff, up.data());
        }
        if (gate_it != clamps.end()) {
            ops.matmul_clamped(cur.data(), n_patches, n_embd, gate_w.data(), n_ff,
                               gate_it->second[0], gate_it->second[1], gate_it->second[2], gate_it->second[3], gate.data());
        } else {
            ops.matmul(cur.data(), n_patches, n_embd, gate_w.data(), n_ff, gate.data());
        }
        // geglu: tmp = gelu(gate) * up
        for (size_t i = 0; i < n_patches * n_ff; ++i) gate[i] = gelu_tanh(gate[i]) * up[i];
        std::vector<float> down(n_patches * n_embd);
        if (down_it != clamps.end()) {
            ops.matmul_clamped(gate.data(), n_patches, n_ff, down_w.data(), n_embd,
                               down_it->second[0], down_it->second[1], down_it->second[2], down_it->second[3], down.data());
        } else {
            ops.matmul(gate.data(), n_patches, n_ff, down_w.data(), n_embd, down.data());
        }
        auto ffn_post = layer_weight(il, "ffn_post_norm.weight").data;
        std::vector<float> dn(n_patches * n_embd);
        ops.rms_norm_rows(down.data(), n_patches, n_embd, ffn_post.data(), eps, dn.data());
        for (size_t i = 0; i < n_patches * n_embd; ++i) dn[i] += inp_l[i];
        inp_l = dn;
    }

    // ── 4. pool (avg over 3x3 cells) ──
    const int n_merge = spec.n_merge;
    const size_t out_grid = (grid_size - static_cast<size_t>(n_merge)) / static_cast<size_t>(n_merge) + 1;
    std::vector<float> pooled(out_grid * out_grid * n_embd, 0.0f);
    for (size_t by = 0; by < out_grid; ++by) {
        for (size_t bx = 0; bx < out_grid; ++bx) {
            size_t out_idx = by * out_grid + bx;
            for (size_t d = 0; d < n_embd; ++d) {
                float sum = 0.0f;
                for (size_t dy = 0; dy < static_cast<size_t>(n_merge); ++dy) {
                    for (size_t dx = 0; dx < static_cast<size_t>(n_merge); ++dx) {
                        size_t py = by * static_cast<size_t>(n_merge) + dy;
                        size_t px = bx * static_cast<size_t>(n_merge) + dx;
                        sum += inp_l[(py * grid_size + px) * n_embd + d];
                    }
                }
                pooled[out_idx * n_embd + d] = sum / static_cast<float>(n_merge * n_merge);
            }
        }
    }
    // scale by sqrt(n_embd)
    float pool_scale = std::sqrt(static_cast<float>(n_embd));
    for (auto& v : pooled) v *= pool_scale;

    // ── 5. std normalization ──
    auto std_info = load_std(model);
    if (std_info.has_std) {
        for (size_t i = 0; i < pooled.size(); ++i)
            pooled[i] = (pooled[i] - std_info.std_bias) * std_info.std_scale;
    }

    // ── 6. pre-projection RMSNorm + projector (clamped linear) ──
    std::vector<float> proj(out_grid * out_grid * n_embd);
    ops.rms_norm_rows(pooled.data(), out_grid * out_grid, n_embd, nullptr, eps, proj.data());
    const auto& mm_w = model.tensor("mm.input_projection.weight").data;
    const size_t proj_dim = static_cast<size_t>(spec.projection_dim);
    std::vector<float> projector_clamps = clamps_for_projector(model);
    std::vector<float> out_final(out_grid * out_grid * proj_dim);
    if (projector_clamps.size() == 4) {
        ops.matmul_clamped(proj.data(), out_grid * out_grid, n_embd, mm_w.data(), proj_dim,
                           projector_clamps[0], projector_clamps[1], projector_clamps[2], projector_clamps[3],
                           out_final.data());
    } else {
        ops.matmul(proj.data(), out_grid * out_grid, n_embd, mm_w.data(), proj_dim, out_final.data());
    }
    out = out_final;
}

// ──────────────────────────── qwen3vl ────────────────────────────

void VisionEncoder::encode_qwen3vl(const float* resized, size_t grid, std::vector<float>& out) {
    const VisionModel& model = model_;
#ifdef HAVE_METAL
    Ops ops{metal_.get()};
#else
    Ops ops{nullptr};
#endif
    const VisionSpec& spec = spec_;
    const size_t n_embd = static_cast<size_t>(spec.embedding_length);
    const size_t n_head = static_cast<size_t>(spec.head_count);
    const size_t d_head = n_embd / n_head;
    const size_t n_layer = static_cast<size_t>(spec.block_count);
    const size_t n_ff = static_cast<size_t>(spec.feed_forward_length);
    const size_t patch = static_cast<size_t>(spec.patch_size);
    const size_t grid_size = grid;   // 48
    const size_t n_patches = grid_size * grid_size;  // 2304
    const float eps = spec.epsilon;
    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(d_head));
    const float theta_scale = std::pow(10000.0f, -2.0f / 32.0f);

    // ── 1. patch embed: conv(x, w0) + conv(x, w1) (temporal merge), + patch bias ──
    const auto& w0 = model.tensor("v.patch_embd.weight");
    const auto& w1 = model.tensor("v.patch_embd.weight.1");
    const auto& patch_bias = model.tensor("v.patch_embd.bias");
    const size_t patch_in = patch * patch * 3;
    // Token layout: window-major (2x2 blocks, (dy,dx) sub-order).
    const size_t block_grid = grid_size / 2;
    std::vector<float> tokens(n_patches * n_embd);
    if (ops.metal) {
        // im2col on host (small), the two GEMMs on Metal.
        std::vector<float> im2col(n_patches * patch_in);
        for (size_t by = 0; by < block_grid; ++by) {
            for (size_t bx = 0; bx < block_grid; ++bx) {
                for (size_t dy = 0; dy < 2; ++dy) {
                    for (size_t dx = 0; dx < 2; ++dx) {
                        size_t py = by * 2 + dy;
                        size_t px = bx * 2 + dx;
                        size_t t_idx = (by * block_grid + bx) * 4 + dy * 2 + dx;
                        for (size_t h = 0; h < patch; ++h) {
                            for (size_t w = 0; w < patch; ++w) {
                                for (size_t c = 0; c < 3; ++c) {
                                    float actual = resized[((py * patch + h) * static_cast<size_t>(spec.image_size) + (px * patch + w)) * 3 + c];
                                    im2col[t_idx * patch_in + (w + patch * h + patch * patch * c)] = actual;
                                }
                            }
                        }
                    }
                }
            }
        }
        std::vector<float> a(n_patches * n_embd), b(n_patches * n_embd);
        ops.matmul_nk(im2col.data(), n_patches, patch_in, w0.data.data(), n_embd, a.data());
        ops.matmul_nk(im2col.data(), n_patches, patch_in, w1.data.data(), n_embd, b.data());
        for (size_t i = 0; i < n_patches * n_embd; ++i) {
            tokens[i] = a[i] + b[i] + patch_bias.data[i % n_embd];
        }
    } else {
        auto conv_patch_embed = [&](const VisionTensor& w, size_t py, size_t px, const float* img) {
            std::vector<float> conv_out(n_embd, 0.0f);
            const float* wd = w.data.data();
            for (size_t h = 0; h < patch; ++h) {
                for (size_t w = 0; w < patch; ++w) {
                    for (size_t c = 0; c < 3; ++c) {
                        float actual = img[((py * patch + h) * static_cast<size_t>(spec.image_size) + (px * patch + w)) * 3 + c];
                        for (size_t n = 0; n < n_embd; ++n) {
                            conv_out[n] += actual * wd[w + patch * h + patch * patch * c + n * patch_in];
                        }
                    }
                }
            }
            return conv_out;
        };
        for (size_t by = 0; by < block_grid; ++by) {
            for (size_t bx = 0; bx < block_grid; ++bx) {
                size_t block = by * block_grid + bx;
                for (size_t dy = 0; dy < 2; ++dy) {
                    for (size_t dx = 0; dx < 2; ++dx) {
                        size_t py = by * 2 + dy;
                        size_t px = bx * 2 + dx;
                        size_t t_idx = block * 4 + dy * 2 + dx;
                        auto a = conv_patch_embed(w0, py, px, resized);
                        auto b = conv_patch_embed(w1, py, px, resized);
                        for (size_t n = 0; n < n_embd; ++n) {
                            tokens[t_idx * n_embd + n] = a[n] + b[n] + patch_bias.data[n];
                        }
                    }
                }
            }
        }
    }

    // ── 2. position embedding (same window-major layout) ──
    const auto& pos_w = model.tensor("v.position_embd.weight").data;
    // table is [n_embd, n_patches]: flat = c + n_embd * tok (row-major [tok][c])
    for (size_t t = 0; t < n_patches; ++t) {
        size_t block = t / 4;
        size_t sub = t % 4;
        size_t by = block / block_grid;
        size_t bx = block % block_grid;
        size_t h = 2 * by + sub / 2;
        size_t w = 2 * bx + sub % 2;
        size_t patch_idx = w + grid_size * h;
        for (size_t c = 0; c < n_embd; ++c) {
            tokens[t * n_embd + c] += pos_w[c + patch_idx * n_embd];
        }
    }

    // window-major token metadata (for m-rope positions)
    std::vector<int32_t> h_of(n_patches), w_of(n_patches);
    for (size_t t = 0; t < n_patches; ++t) {
        size_t block = t / 4;
        size_t sub = t % 4;
        h_of[t] = static_cast<int32_t>(2 * (block / block_grid) + sub / 2);
        w_of[t] = static_cast<int32_t>(2 * (block % block_grid) + sub % 2);
    }

    // ── 3. ViT blocks ──
    std::vector<float> inp_l = tokens;

    auto layer_weight = [&](size_t il, const std::string& leaf) {
        return model.tensor("v.blk." + std::to_string(il) + "." + leaf);
    };

    for (size_t il = 0; il < n_layer; ++il) {
        // ln1 (LayerNorm with bias)
        auto ln1_w = layer_weight(il, "ln1.weight").data;
        auto ln1_b = layer_weight(il, "ln1.bias").data;
        std::vector<float> cur = layer_norm_rows(inp_l.data(), n_patches, n_embd, ln1_w.data(), ln1_b.data(), eps);

        // fused QKV
        auto qkv_w = layer_weight(il, "attn_qkv.weight").data;
        auto qkv_b = layer_weight(il, "attn_qkv.bias").data;
        const size_t qkv_out = 3 * n_embd;
        std::vector<float> qkv(static_cast<size_t>(n_patches) * qkv_out);
        ops.matmul(cur.data(), n_patches, n_embd, qkv_w.data(), qkv_out, qkv.data());
        for (size_t i = 0; i < n_patches; ++i) {
            for (size_t n = 0; n < qkv_out; ++n) qkv[i * qkv_out + n] += qkv_b[n];
        }
        // split Q/K/V
        std::vector<float> q(static_cast<size_t>(n_patches) * n_embd), k(static_cast<size_t>(n_patches) * n_embd),
                        v(static_cast<size_t>(n_patches) * n_embd);
        for (size_t i = 0; i < n_patches; ++i) {
            for (size_t n = 0; n < n_embd; ++n) {
                q[i * n_embd + n] = qkv[i * qkv_out + n];
                k[i * n_embd + n] = qkv[i * qkv_out + n_embd + n];
                v[i * n_embd + n] = qkv[i * qkv_out + 2 * n_embd + n];
            }
        }

        // m-rope on Q, K
        mrope_apply(q.data(), k.data(), n_patches, n_head, d_head, h_of, w_of, theta_scale);

        // attention (non-causal) — unified dispatch (Metal or CPU)
        std::vector<float> attn_out(n_patches * n_embd, 0.0f);
        ops.attention(q.data(), k.data(), v.data(), attn_out.data(),
                      n_patches, n_patches, n_head, d_head, kq_scale);

        // O proj
        auto o_w = layer_weight(il, "attn_out.weight").data;
        auto o_b = layer_weight(il, "attn_out.bias").data;
        std::vector<float> o_out(static_cast<size_t>(n_patches) * n_embd);
        ops.matmul(attn_out.data(), n_patches, n_embd, o_w.data(), n_embd, o_out.data());
        for (size_t i = 0; i < n_patches; ++i) {
            for (size_t n = 0; n < n_embd; ++n) o_out[i * n_embd + n] += o_b[n];
        }
        for (size_t i = 0; i < n_patches * n_embd; ++i) o_out[i] += inp_l[i];
        inp_l = o_out;

        // ln2 (LayerNorm with bias)
        auto ln2_w = layer_weight(il, "ln2.weight").data;
        auto ln2_b = layer_weight(il, "ln2.bias").data;
        cur = layer_norm_rows(inp_l.data(), n_patches, n_embd, ln2_w.data(), ln2_b.data(), eps);

        // FFN (un-gated, gelu)
        auto up_w = layer_weight(il, "ffn_up.weight").data;
        auto up_b = layer_weight(il, "ffn_up.bias").data;
        auto down_w = layer_weight(il, "ffn_down.weight").data;
        auto down_b = layer_weight(il, "ffn_down.bias").data;
        std::vector<float> up(static_cast<size_t>(n_patches) * n_ff);
        ops.matmul(cur.data(), n_patches, n_embd, up_w.data(), n_ff, up.data());
        for (size_t i = 0; i < n_patches; ++i) {
            for (size_t n = 0; n < n_ff; ++n) up[i * n_ff + n] += up_b[n];
        }
        for (auto& val : up) val = gelu_tanh(val);
        std::vector<float> down(static_cast<size_t>(n_patches) * n_embd);
        ops.matmul(up.data(), n_patches, n_ff, down_w.data(), n_embd, down.data());
        for (size_t i = 0; i < n_patches; ++i) {
            for (size_t n = 0; n < n_embd; ++n) down[i * n_embd + n] += down_b[n];
        }
        for (size_t i = 0; i < n_patches * n_embd; ++i) down[i] += inp_l[i];
        inp_l = down;
        // NOTE: no deepstack features collected (model has none)
    }

    // post-norm (LayerNorm with bias)
    auto post_w = model.tensor("v.post_ln.weight").data;
    auto post_b = model.tensor("v.post_ln.bias").data;
    inp_l = layer_norm_rows(inp_l.data(), n_patches, n_embd, post_w.data(), post_b.data(), eps);

    // projector: pixel-shuffle -> [merge_factor*n_embd, n_patches/merge_factor] then MLP
    const size_t merge_factor = static_cast<size_t>(spec.n_merge) * static_cast<size_t>(spec.n_merge);   // 4
    const size_t out_patches = n_patches / merge_factor;   // 576
    std::vector<float> shuffled(static_cast<size_t>(out_patches) * (n_embd * merge_factor));
    for (size_t p = 0; p < out_patches; ++p) {
        for (size_t g = 0; g < merge_factor; ++g) {
            size_t src_t = p * merge_factor + g;
            for (size_t c = 0; c < n_embd; ++c) {
                shuffled[(p * (n_embd * merge_factor)) + g * n_embd + c] =
                    inp_l[src_t * n_embd + c];
            }
        }
    }
    // MLP: mm.0 (4096→4096) → gelu → mm.2 (4096→2560)
    const auto& mm0_w = model.tensor("mm.0.weight").data;
    const auto& mm0_b = model.tensor("mm.0.bias").data;
    const auto& mm2_w = model.tensor("mm.2.weight").data;
    const auto& mm2_b = model.tensor("mm.2.bias").data;
    std::vector<float> mlp_tmp(static_cast<size_t>(out_patches) * (n_embd * merge_factor));
    ops.matmul(shuffled.data(), out_patches, n_embd * merge_factor, mm0_w.data(), n_embd * merge_factor, mlp_tmp.data());
    for (size_t i = 0; i < out_patches; ++i) {
        for (size_t n = 0; n < n_embd * merge_factor; ++n) mlp_tmp[i * (n_embd * merge_factor) + n] += mm0_b[n];
    }
    for (auto& val : mlp_tmp) val = gelu_tanh(val);
    const size_t proj_dim = static_cast<size_t>(spec.projection_dim);
    std::vector<float> out_final(static_cast<size_t>(out_patches) * proj_dim);
    ops.matmul(mlp_tmp.data(), out_patches, n_embd * merge_factor, mm2_w.data(), proj_dim, out_final.data());
    for (size_t i = 0; i < out_patches; ++i) {
        for (size_t n = 0; n < proj_dim; ++n) out_final[i * proj_dim + n] += mm2_b[n];
    }
    out = out_final;
}

// ──────────────────────────── minicpmv ────────────────────────────

void VisionEncoder::encode_minicpmv(const float* resized, size_t grid, std::vector<float>& out) {
    const VisionModel& model = model_;
#ifdef HAVE_METAL
    Ops ops{metal_.get()};
#else
    Ops ops{nullptr};
#endif
    const VisionSpec& spec = spec_;
    const size_t n_embd = static_cast<size_t>(spec.embedding_length);
    const size_t n_head = static_cast<size_t>(spec.head_count);
    const size_t d_head = n_embd / n_head;
    const size_t n_layer = static_cast<size_t>(spec.block_count);
    const size_t n_ff = static_cast<size_t>(spec.feed_forward_length);
    const size_t patch = static_cast<size_t>(spec.patch_size);
    const size_t grid_size = grid;
    const size_t n_patches = grid_size * grid_size;
    const float eps = spec.epsilon;
    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(d_head));

    // ── 1. patch embed (single conv, llava-uhd style: square resize) ──
    const auto& patch_w = model.tensor("v.patch_embd.weight");
    const size_t patch_in = patch * patch * 3;
    std::vector<float> tokens(n_patches * n_embd);
    if (ops.metal) {
        // im2col on host (small), the GEMM itself on Metal.
        std::vector<float> im2col(n_patches * patch_in);
        for (size_t py = 0; py < grid_size; ++py) {
            for (size_t px = 0; px < grid_size; ++px) {
                size_t t_idx = py * grid_size + px;
                for (size_t h = 0; h < patch; ++h) {
                    for (size_t w = 0; w < patch; ++w) {
                        for (size_t c = 0; c < 3; ++c) {
                            float actual = resized[((py * patch + h) * static_cast<size_t>(spec.image_size) + (px * patch + w)) * 3 + c];
                            im2col[t_idx * patch_in + (w + patch * h + patch * patch * c)] = actual;
                        }
                    }
                }
            }
        }
        ops.matmul_nk(im2col.data(), n_patches, patch_in, patch_w.data.data(), n_embd, tokens.data());
    } else {
        for (size_t py = 0; py < grid_size; ++py) {
            for (size_t px = 0; px < grid_size; ++px) {
                size_t t_idx = py * grid_size + px;
                const float* wd = patch_w.data.data();
                for (size_t n = 0; n < n_embd; ++n) {
                    float sum = 0.0f;
                    for (size_t h = 0; h < patch; ++h) {
                        for (size_t w = 0; w < patch; ++w) {
                            for (size_t c = 0; c < 3; ++c) {
                                float actual = resized[((py * patch + h) * static_cast<size_t>(spec.image_size) + (px * patch + w)) * 3 + c];
                                sum += actual * wd[w + patch * h + patch * patch * c + n * patch_in];
                            }
                        }
                    }
                    tokens[static_cast<size_t>(t_idx) * n_embd + n] = sum;
                }
            }
        }
    }

    // ── 2. learned position embeddings (arange positions) ──
    const auto& pos_w = model.tensor("v.position_embd.weight").data;
    // table is [n_embd, n_positions]
    for (size_t t = 0; t < n_patches; ++t) {
        for (size_t c = 0; c < n_embd; ++c) tokens[static_cast<size_t>(t) * n_embd + c] += pos_w[c + static_cast<size_t>(t) * n_embd];
    }

    // ── 3. ViT blocks (LayerNorm, separate q/k/v, unmasked attention, FFN) ──
    std::vector<float> inp_l = tokens;
    auto layer_weight = [&](size_t il, const std::string& leaf) {
        return model.tensor("v.blk." + std::to_string(il) + "." + leaf);
    };

    for (size_t il = 0; il < n_layer; ++il) {
        auto ln1_w = layer_weight(il, "ln1.weight").data;
        auto ln1_b = layer_weight(il, "ln1.bias").data;
        std::vector<float> cur = layer_norm_rows(inp_l.data(), n_patches, n_embd, ln1_w.data(), ln1_b.data(), eps);

        // separate q/k/v
        auto q_w = layer_weight(il, "attn_q.weight").data;
        auto k_w = layer_weight(il, "attn_k.weight").data;
        auto v_w = layer_weight(il, "attn_v.weight").data;
        auto q_b = layer_weight(il, "attn_q.bias").data;
        auto k_b = layer_weight(il, "attn_k.bias").data;
        auto v_b = layer_weight(il, "attn_v.bias").data;
        std::vector<float> q(static_cast<size_t>(n_patches) * n_embd, 0.0f);
        std::vector<float> k(static_cast<size_t>(n_patches) * n_embd, 0.0f);
        std::vector<float> v(static_cast<size_t>(n_patches) * n_embd, 0.0f);
        ops.matmul(cur.data(), n_patches, n_embd, q_w.data(), n_embd, q.data());
        ops.matmul(cur.data(), n_patches, n_embd, k_w.data(), n_embd, k.data());
        ops.matmul(cur.data(), n_patches, n_embd, v_w.data(), n_embd, v.data());
        if (!q_b.empty()) for (size_t i = 0; i < n_patches; ++i) for (size_t n = 0; n < n_embd; ++n) q[static_cast<size_t>(i)*n_embd+n] += q_b[n];
        if (!k_b.empty()) for (size_t i = 0; i < n_patches; ++i) for (size_t n = 0; n < n_embd; ++n) k[static_cast<size_t>(i)*n_embd+n] += k_b[n];
        if (!v_b.empty()) for (size_t i = 0; i < n_patches; ++i) for (size_t n = 0; n < n_embd; ++n) v[static_cast<size_t>(i)*n_embd+n] += v_b[n];

        // attention (non-causal) — unified dispatch (Metal or CPU)
        std::vector<float> attn_out(static_cast<size_t>(n_patches) * n_embd, 0.0f);
        ops.attention(q.data(), k.data(), v.data(), attn_out.data(),
                      n_patches, n_patches, n_head, d_head, kq_scale);

        auto o_w = layer_weight(il, "attn_out.weight").data;
        auto o_b = layer_weight(il, "attn_out.bias").data;
        std::vector<float> o_out(static_cast<size_t>(n_patches) * n_embd);
        ops.matmul(attn_out.data(), n_patches, n_embd, o_w.data(), n_embd, o_out.data());
        if (!o_b.empty()) for (size_t i = 0; i < n_patches; ++i) for (size_t n = 0; n < n_embd; ++n) o_out[static_cast<size_t>(i)*n_embd+n] += o_b[n];
        for (size_t i = 0; i < n_patches * n_embd; ++i) o_out[i] += inp_l[i];
        inp_l = o_out;

        // ln2
        auto ln2_w = layer_weight(il, "ln2.weight").data;
        auto ln2_b = layer_weight(il, "ln2.bias").data;
        cur = layer_norm_rows(inp_l.data(), n_patches, n_embd, ln2_w.data(), ln2_b.data(), eps);

        // FFN (un-gated, gelu). Handle the storage swapped case (reference swaps
        // when ffn_down->ne[0] == n_embd).
        auto up_t = layer_weight(il, "ffn_up.weight");
        auto down_t = layer_weight(il, "ffn_down.weight");
        auto up_b = layer_weight(il, "ffn_up.bias").data;
        auto down_b = layer_weight(il, "ffn_down.bias").data;
        // swap if stored transposed (ffn_down.weight ne[0] == n_embd)
        std::vector<float> up_w = up_t.data;
        std::vector<float> down_w = down_t.data;
        if (!down_t.shape.empty() && static_cast<size_t>(down_t.shape[0]) == n_embd) {
            std::swap(up_w, down_w);
            std::swap(up_b, down_b);
        }
        std::vector<float> up(static_cast<size_t>(n_patches) * n_ff);
        ops.matmul(cur.data(), n_patches, n_embd, up_w.data(), n_ff, up.data());
        if (!up_b.empty()) for (size_t i = 0; i < n_patches; ++i) for (size_t n = 0; n < n_ff; ++n) up[static_cast<size_t>(i)*n_ff+n] += up_b[n];
        for (auto& v : up) v = gelu_tanh(v);
        std::vector<float> down(static_cast<size_t>(n_patches) * n_embd);
        ops.matmul(up.data(), n_patches, n_ff, down_w.data(), n_embd, down.data());
        if (!down_b.empty()) for (size_t i = 0; i < n_patches; ++i) for (size_t n = 0; n < n_embd; ++n) down[static_cast<size_t>(i)*n_embd+n] += down_b[n];
        for (size_t i = 0; i < n_patches * n_embd; ++i) down[i] += inp_l[i];
        inp_l = down;
    }

    // post-norm
    auto post_w = model.tensor("v.post_ln.weight").data;
    auto post_b = model.tensor("v.post_ln.bias").data;
    inp_l = layer_norm_rows(inp_l.data(), n_patches, n_embd, post_w.data(), post_b.data(), eps);

    // ── 4. resampler projector ──
    const auto& q_query = model.tensor("resampler.query").data;   // [n_embd_proj, num_query]
    const auto& kv_w    = model.tensor("resampler.kv.weight").data;   // [n_embd, n_embd_proj]
    const auto& ln_q_w  = model.tensor("resampler.ln_q.weight").data;
    const auto& ln_q_b  = model.tensor("resampler.ln_q.bias").data;
    const auto& ln_kv_w = model.tensor("resampler.ln_kv.weight").data;
    const auto& ln_kv_b = model.tensor("resampler.ln_kv.bias").data;
    const auto& attn_q_w = model.tensor("resampler.attn.q.weight").data;
    const auto& attn_q_b = model.tensor("resampler.attn.q.bias").data;
    const auto& attn_k_w = model.tensor("resampler.attn.k.weight").data;
    const auto& attn_k_b = model.tensor("resampler.attn.k.bias").data;
    const auto& attn_v_w = model.tensor("resampler.attn.v.weight").data;
    const auto& attn_v_b = model.tensor("resampler.attn.v.bias").data;
    const auto& attn_o_w = model.tensor("resampler.attn.out.weight").data;
    const auto& attn_o_b = model.tensor("resampler.attn.out.bias").data;
    const auto& ln_post_w = model.tensor("resampler.ln_post.weight").data;
    const auto& ln_post_b = model.tensor("resampler.ln_post.bias").data;
    const auto& proj_w = model.tensor("resampler.proj.weight").data;

    // n_embd_proj: the resampler's projection hidden dim = kv_w's output dim
    const size_t n_upd_proj = static_cast<size_t>(model.tensor("resampler.kv.weight").shape[1]);
    const size_t num_query = static_cast<size_t>(model.tensor("resampler.query").shape[1]);
    const size_t d_head_proj = 128;
    const size_t n_head_proj = n_upd_proj / d_head_proj;

    // q [n_embd_proj, num_query] — transpose to [num_query][n_embd_proj] then norm
    std::vector<float> q_rows(static_cast<size_t>(num_query) * n_upd_proj);
    for (size_t p = 0; p < num_query; ++p) {
        for (size_t c = 0; c < n_upd_proj; ++c) q_rows[p * n_upd_proj + c] = q_query[c * num_query + p];
    }
    q_rows = layer_norm_rows(q_rows.data(), num_query, n_upd_proj, ln_q_w.data(), ln_q_b.data(), eps);
    // v [n_embd_proj, n_pos] — norm
    std::vector<float> v(static_cast<size_t>(n_patches) * n_upd_proj);
    ops.matmul(inp_l.data(), n_patches, n_embd, kv_w.data(), n_upd_proj, v.data());
    v = layer_norm_rows(v.data(), n_patches, n_upd_proj, ln_kv_w.data(), ln_kv_b.data(), eps);

    // k = v + sinusoidal pos embed
    // pos_w = col index, pos_h = row index
    const size_t grid_cols = grid_size;
    std::vector<float> pos_h(n_patches), pos_w_(n_patches);
    for (size_t i = 0; i < n_patches; ++i) {
        pos_h[i] = static_cast<float>(i / grid_cols);
        pos_w_[i] = static_cast<float>(i % grid_cols);
    }
    // omega [n_upd_proj / 4]
    size_t omega_size = n_upd_proj / 4;
    std::vector<float> omega(omega_size);
    for (size_t i = 0; i < omega_size; ++i) {
        omega[i] = 1.0f / std::pow(10000.0f, static_cast<float>(i) / static_cast<float>(omega_size));
    }
    // pos_embed = concat([sin(omega*pos_w), cos(omega*pos_w)], [sin(omega*pos_h), cos(omega*pos_h)])
    // = [n_upd_proj / 2, n_pos] for x + [n_upd_proj/2] for y = [n_upd_proj, n_pos]
    std::vector<float> pos_embed(static_cast<size_t>(n_upd_proj) * n_patches);
    for (size_t p = 0; p < n_patches; ++p) {
        for (size_t i = 0; i < omega_size; ++i) {
            float theta_x = omega[i] * pos_w_[p];
            float theta_y = omega[i] * pos_h[p];
            pos_embed[i * n_patches + p] = std::sin(theta_x);
            pos_embed[(i + omega_size) * n_patches + p] = std::cos(theta_x);
            pos_embed[(i + 2 * omega_size) * n_patches + p] = std::sin(theta_y);
            pos_embed[(i + 3 * omega_size) * n_patches + p] = std::cos(theta_y);
        }
    }
    // v/k are stored row-major [tok][ch] — pos_embed is [ch][tok]; transpose for k
    std::vector<float> k(static_cast<size_t>(n_patches) * n_upd_proj);
    for (size_t p = 0; p < n_patches; ++p) {
        for (size_t c = 0; c < n_upd_proj; ++c) {
            k[p * n_upd_proj + c] = v[p * n_upd_proj + c] + pos_embed[c * n_patches + p];
        }
    }

    // Q,K,V
    std::vector<float> q_proj(static_cast<size_t>(num_query) * d_head_proj * n_head_proj, 0.0f);
    std::vector<float> k_proj(static_cast<size_t>(n_patches) * d_head_proj * n_head_proj, 0.0f);
    std::vector<float> v_proj(static_cast<size_t>(n_patches) * d_head_proj * n_head_proj, 0.0f);
    std::vector<float> q_out(static_cast<size_t>(num_query) * (n_head_proj * d_head_proj));
    ops.matmul(q_rows.data(), num_query, n_upd_proj, attn_q_w.data(), n_head_proj * d_head_proj, q_out.data());
    for (size_t p = 0; p < num_query; ++p) for (size_t n = 0; n < n_head_proj * d_head_proj; ++n) q_out[p*(n_head_proj*d_head_proj)+n] += attn_q_b[n];

    std::vector<float> k_out(static_cast<size_t>(n_patches) * (n_head_proj * d_head_proj), 0.0f);
    ops.matmul(k.data(), n_patches, n_upd_proj, attn_k_w.data(), n_head_proj * d_head_proj, k_out.data());
    for (size_t p = 0; p < n_patches; ++p) for (size_t n = 0; n < n_head_proj * d_head_proj; ++n) k_out[p*(n_head_proj*d_head_proj)+n] += attn_k_b[n];

    std::vector<float> v_out(static_cast<size_t>(n_patches) * (n_head_proj * d_head_proj), 0.0f);
    ops.matmul(v.data(), n_patches, n_upd_proj, attn_v_w.data(), n_head_proj * d_head_proj, v_out.data());
    for (size_t p = 0; p < n_patches; ++p) for (size_t n = 0; n < n_head_proj * d_head_proj; ++n) v_out[p*(n_head_proj*d_head_proj)+n] += attn_v_b[n];

    // attention: Q[num_query] (n_head_proj heads), K/V [n_pos] — unified dispatch
    const float kq_scale_res = 1.0f / std::sqrt(static_cast<float>(d_head_proj));
    std::vector<float> out_res(static_cast<size_t>(num_query) * (n_head_proj * d_head_proj), 0.0f);
    ops.attention(q_out.data(), k_out.data(), v_out.data(), out_res.data(),
                  num_query, n_patches, n_head_proj, d_head_proj, kq_scale_res);

    // out proj + norm + projector
    std::vector<float> attn_proj(static_cast<size_t>(num_query) * n_upd_proj);
    ops.matmul(out_res.data(), num_query, n_head_proj * d_head_proj, attn_o_w.data(), n_upd_proj, attn_proj.data());
    for (size_t p = 0; p < num_query; ++p) for (size_t n = 0; n < n_upd_proj; ++n) attn_proj[p*n_upd_proj+n] += attn_o_b[n];
    attn_proj = layer_norm_rows(attn_proj.data(), num_query, n_upd_proj, ln_post_w.data(), ln_post_b.data(), eps);

    const size_t proj_dim = static_cast<size_t>(spec.projection_dim);
    std::vector<float> out_final(num_query * proj_dim);
    ops.matmul(attn_proj.data(), num_query, n_upd_proj, proj_w.data(), proj_dim, out_final.data());
    out = out_final;
}

// ──────────────────────────── encode() ────────────────────────────

int VisionEncoder::encode(const uint8_t* rgb, int width, int height, std::vector<float>& out) {
    out.clear();
    if (rgb == nullptr || width <= 0 || height <= 0) {
        throw std::runtime_error("VisionEncoder::encode: invalid image");
    }
    // 1. Convert to float 0..1
    int w = width, h = height;
    std::vector<float> fimg(static_cast<size_t>(w * h * 3));
    for (size_t i = 0; i < fimg.size(); ++i) fimg[i] = static_cast<float>(rgb[i]) / 255.0f;
    // 2. Resize to image_size square
    auto resized = resize_bilinear_impl(fimg.data(), w, h, spec_.image_size, spec_.image_size);
    // 3. Normalize
    resized = normalize_image(resized.data(), static_cast<size_t>(spec_.image_size), spec_.image_mean, spec_.image_std);

    const size_t grid_size = static_cast<size_t>(spec_.image_size) / static_cast<size_t>(spec_.patch_size);

    // 4. Dispatch
    if (spec_.projector_type == "gemma4v" || spec_.projector_type == "gemma4uv") {
        encode_gemma4v(resized.data(), grid_size, out);
    } else if (spec_.projector_type == "qwen3vl_merger") {
        encode_qwen3vl(resized.data(), grid_size, out);
    } else if (spec_.projector_type == "minicpmv") {
        encode_minicpmv(resized.data(), grid_size, out);
    } else {
        throw std::runtime_error("VisionEncoder: unsupported projector_type: " + spec_.projector_type);
    }

    int n_tokens = static_cast<int>(out.size()) / spec_.projection_dim;
    return n_tokens;
}

}  // namespace tekom
