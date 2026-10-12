// Coverage:
//   gpu_validation RMSNorm across CPU (always) + CUDA/Metal (if available) vs CPU reference
// Run: ctest --output-on-failure
#include "tekom/backend/cpu/cpu_backend.h"

#include <iostream>
#include <iomanip>
#include <vector>
#include <cmath>
#include <random>
#include <memory>
#include <algorithm>
#include <numeric>

#include "tekom/test/test_common.h"
#include "tekom/core/types.h"
#include "tekom/core/tensor.h"
#include "tekom/core/memory.h"
#include "tekom/backend/cpu/cpu_allocator.h"
#ifdef HAVE_CUDA
#include "tekom/backend/cuda/cuda_backend.h"
#endif
#ifdef HAVE_METAL
#include "tekom/backend/metal/metal_backend.h"
#endif

using namespace tekom;
using namespace tekom::test;

static void print_stats(const char* name, const float* ref, const float* out, int64_t n) {
    float max_err = 0.0f;
    float mean_err = 0.0f;
    float max_val = 0.0f;
    int nan_count = 0;
    int inf_count = 0;
    int zero_count = 0;

    for (int64_t i = 0; i < n; ++i) {
        float err = std::abs(ref[i] - out[i]);
        max_err = std::max(max_err, err);
        mean_err += err;
        max_val = std::max(max_val, std::abs(out[i]));

        if (std::isnan(out[i])) nan_count++;
        if (std::isinf(out[i])) inf_count++;
        if (std::abs(out[i]) < 1e-6f) zero_count++;
    }
    mean_err /= n;

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "  " << name << ":" << std::endl;
    std::cout << "    max_err=" << max_err << ", mean_err=" << mean_err << std::endl;
    std::cout << "    max_val=" << max_val << std::endl;
    std::cout << "    NaN=" << nan_count << ", Inf=" << inf_count << ", zero=" << zero_count << std::endl;
}

static void cpu_reference_rms_norm_with_weights(
    const float* x, const float* weights, float* y,
    int64_t n_tokens, int64_t hidden_dim, float eps) {
    for (int64_t t = 0; t < n_tokens; ++t) {
        const float* row = x + t * hidden_dim;
        float* out_row = y + t * hidden_dim;
        float sum_sq = 0.0f;
        for (int64_t i = 0; i < hidden_dim; ++i) {
            sum_sq += row[i] * row[i];
        }
        float rms = 1.0f / std::sqrt(sum_sq / hidden_dim + eps);
        for (int64_t i = 0; i < hidden_dim; ++i) {
            out_row[i] = row[i] * rms * weights[i];
        }
    }
}

static bool test_backend_rmsnorm(IBackend* backend, const char* backend_name) {
    if (!backend) {
        std::cout << "  " << backend_name << ": Backend not available" << std::endl;
        return false;
    }

    std::cout << "  " << backend_name << ": Testing..." << std::endl;

    const int64_t n_tokens = 4;
    const int64_t hidden_dim = 64;
    const float eps = 1e-6f;

    std::vector<float> x(n_tokens * hidden_dim);
    std::vector<float> weights(hidden_dim);
    std::vector<float> ref(n_tokens * hidden_dim);
    std::vector<float> out(n_tokens * hidden_dim);

    // Deterministic input
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (int64_t i = 0; i < n_tokens * hidden_dim; ++i) {
        x[i] = dist(gen);
    }
    for (int64_t i = 0; i < hidden_dim; ++i) {
        weights[i] = 0.5f + 0.5f * dist(gen);
    }

    // CPU reference
    cpu_reference_rms_norm_with_weights(x.data(), weights.data(), ref.data(), n_tokens, hidden_dim, eps);

    // Backend dispatch
    backend->dispatch_rms_norm_with_weights(x.data(), weights.data(), out.data(), n_tokens, hidden_dim, eps);

    // Compare
    float max_err = 0.0f;
    for (int64_t i = 0; i < n_tokens * hidden_dim; ++i) {
        max_err = std::max(max_err, std::abs(ref[i] - out[i]));
    }

    print_stats(backend_name, ref.data(), out.data(), n_tokens * hidden_dim);

    bool pass = max_err < 1e-4f;
    CHECK(pass);

    return pass;
}

TEST(cpu_backend_validation) {
    CpuBackend cpu_backend;
    std::cout << "  Backend ID: " << cpu_backend.backend_id() << std::endl;
    std::cout << "  Device Type: " << (int)cpu_backend.device_type() << std::endl;
    test_backend_rmsnorm(&cpu_backend, "CPU");
}

#ifdef HAVE_METAL
TEST(metal_backend_validation) {
    try {
        MetalBackend metal_backend;
        std::cout << "  Backend ID: " << metal_backend.backend_id() << std::endl;
        std::cout << "  Device Type: " << (int)metal_backend.device_type() << std::endl;
        std::cout << "  Available: " << (MetalBackend::is_available() ? "yes" : "no") << std::endl;

        if (MetalBackend::is_available()) {
            test_backend_rmsnorm(&metal_backend, "Metal");
        } else {
            std::cout << "  Metal backend not available" << std::endl;
        }
    } catch (const std::exception& e) {
        std::cout << "  Metal backend initialization failed: " << e.what() << std::endl;
    }
}
#endif

#ifdef HAVE_CUDA
TEST(cuda_backend_validation) {
    try {
        CudaBackend cuda_backend;
        std::cout << "  Backend ID: " << cuda_backend.backend_id() << std::endl;
        std::cout << "  Device Type: " << (int)cuda_backend.device_type() << std::endl;
        std::cout << "  Available: " << (CudaBackend::is_available() ? "yes" : "no") << std::endl;

        if (CudaBackend::is_available()) {
            test_backend_rmsnorm(&cuda_backend, "CUDA");
        } else {
            std::cout << "  CUDA backend not available (no NVIDIA GPU)" << std::endl;
        }
    } catch (const std::exception& e) {
        std::cout << "  CUDA backend initialization failed: " << e.what() << std::endl;
    }
}
#endif

TEST_MAIN()
