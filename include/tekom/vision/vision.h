#pragma once

/**
 * @brief Vision / mmproj subsystem.
 *
 * Loads an `mmproj-*.gguf` file (clip.vision.* metadata + FP32-resident
 * vision tensors) and runs the model's vision encoder: image -> patches ->
 * ViT blocks -> pool -> projector -> [n_out_tokens, projection_dim] embeddings
 * ready to interleave with text tokens.
 *
 * Scope: gemma4v, qwen3vl, minicpmv encoder graphs on CPU (FP32 loops; the CPU
 * backend is the reference). Metal vision kernels (opt-in, capability-gated) are
 * available on Apple platforms — see VisionEncoder's use_metal flag.
 *
 * Image input is an in-memory RGB buffer (width, height, 3 bytes/pixel).
 * Preprocessing is fixed-size square (resize to image_size, normalize).
 */

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace tekom {

class MetalBackend;  // opt-in only (HAVE_METAL builds); opaque here

/** Metadata + structure parsed from an mmproj GGUF file. */
struct VisionSpec {
    int image_size = 224;        // input image size (square)
    int patch_size = 16;         // patch size in pixels
    int embedding_length = 768;  // vision hidden size
    int feed_forward_length = 3072;
    int block_count = 16;
    int head_count = 12;
    int projection_dim = 1536;   // text-space width of the projector output
    int n_merge = 3;             // gemma4v avg-pool kernel; qwen3vl spatial merge; minicpmv merge
    float epsilon = 1e-6f;
    float rope_theta = 100.0f;   // gemma4v uses 100.0f
    std::string projector_type;  // "gemma4v" | "gemma4uv" | "qwen3vl_merger" | "minicpmv" ...
    std::vector<float> image_mean = {0.0f, 0.0f, 0.0f};
    std::vector<float> image_std  = {1.0f, 1.0f, 1.0f};
    bool use_gelu = true;        // FFN activation: GELU vs SiLU
};

/** One loaded vision tensor (FP32, row-major in GGUF ne[0]-innermost layout). */
struct VisionTensor {
    std::vector<float> data;
    std::vector<int64_t> shape;  // GGUF ne[0..n] (innermost first)
};

/** Loaded mmproj model with all vision tensors as FP32. */
class VisionModel {
public:
    VisionModel() = default;

    /** Parse and load `mmproj-*.gguf`. Throws std::runtime_error on failure. */
    static VisionModel load(const std::string& path);

    const VisionSpec& spec() const { return spec_; }

    bool has_tensor(const std::string& name) const { return tensors_.find(name) != tensors_.end(); }
    /** Missing tensor: throws std::runtime_error (loud load). */
    const VisionTensor& tensor(const std::string& name) const;

    /** All tensor names as stored (v.*, mm.*, resampler.*). */
    std::vector<std::string> tensor_names() const;

private:
    VisionSpec spec_;
    std::map<std::string, VisionTensor> tensors_;
};

/**
 * Runs the vision encoder. CPU/FP32 by default (the reference); pass
 * use_metal=true to route the heavy loops (patch-embed conv, Q/K/V + O
 * projections, unmasked attention, FFN, projector) onto MetalBackend kernels.
 * Metal is opt-in and capability-gated: when Metal is unavailable the encoder
 * falls back to the pure-CPU path (warning to stderr). The pure-CPU path is
 * byte-identical to the pre-Metal implementation.
 *
 * The output is a row-major [n_out_tokens * projection_dim] buffer.
 */
class VisionEncoder {
public:
    /** Construct from a loaded model; throws std::runtime_error on unsupported type. */
    explicit VisionEncoder(const VisionModel& model, bool use_metal = false);
    ~VisionEncoder();  // out-of-line: unique_ptr<MetalBackend> with incomplete type

    /**
     * Encode one image.
     * @param rgb RGB image (3 bytes/pixel, row-major).
     * @param width  Source width (pixels).
     * @param height Source height (pixels).
     * @param out   Output: row-major [n_out_tokens * projection_dim] FP32.
     * @return     Number of output tokens (out has that many rows).
     */
    int encode(const uint8_t* rgb, int width, int height, std::vector<float>& out);

    /** Number of output tokens this encoder produces for image_size. */
    int output_tokens() const { return output_tokens_; }

private:
    const VisionModel& model_;
    VisionSpec spec_;
    int output_tokens_ = 0;
#ifdef HAVE_METAL
    std::unique_ptr<MetalBackend> metal_;  // nullptr = pure-CPU path
#endif

    void encode_gemma4v(const float* resized, size_t grid, std::vector<float>& out);
    void encode_qwen3vl(const float* resized, size_t grid, std::vector<float>& out);
    void encode_minicpmv(const float* resized, size_t grid, std::vector<float>& out);
};

/** Bilinear resize, FP32 in/out, nearest-edge clamp. */
std::vector<float> resize_bilinear(const float* rgb, int width, int height,
                                   int out_w, int out_h);

/** Normalize with mean/std; returns [out_w*out_h*3] row-major FP32. */
std::vector<float> normalize_image(const float* resized, size_t size,
                                   const std::vector<float>& mean,
                                   const std::vector<float>& stdv);

}  // namespace tekom
