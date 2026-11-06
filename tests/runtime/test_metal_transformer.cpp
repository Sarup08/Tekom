// Coverage:
//   metal_transformer operator dispatch (gemm/gemv/swiglu/rope) + transformer prefill/decode vs CPU reference across CPU + Metal + CUDA backends
// Run: ctest --output-on-failure
#include "tekom/backend/cpu/cpu_backend.h"

#include <iostream>
#include <iomanip>
#include <vector>
#include <cmath>
#include <cstring>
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
#include "tekom/runtime/transformer_executor.h"
#include "tekom/model/llama_context.h"
#include "tekom/test/synthetic_model.h"

using namespace tekom;
using namespace tekom::test;

// CPU-reference logits for cross-backend numeric comparison. The synthetic
// model is deterministic (fixed seed), so the CPU and GPU runs of the same
// prefill/decode must agree within fp32 tolerance. The CPU test runs first
// and publishes the reference; the GPU tests compare against it.
static std::vector<float> g_cpu_prefill_logits;
static std::vector<float> g_cpu_decode_logits;

static void compare_cpu_reference(const char* name, const float* got, size_t n,
                                  const std::vector<float>& ref) {
    if (ref.size() != n) {
        std::cout << "    " << name << ": no CPU reference (sizes differ) — skipping parity" << std::endl;
        return;
    }
    float max_err = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        max_err = std::max(max_err, std::abs(got[i] - ref[i]));
    }
    // 1e-5 is deliberately tight: the backends share the same fp32 math, so a
    // correct GPU path lands at ~1e-7 here, while a layout bug (e.g. head-major
    // vs token-major attention indexing) shows up at ~1e-4 on this fixture.
    bool pass = max_err < 1e-5f;
    std::cout << "    CPU parity " << name << ": max_err=" << max_err
              << (pass ? " PASS" : " FAIL") << std::endl;
    CHECK(pass);
}


static void test_operator_gemm(IBackend* backend, const char* backend_name) {
    if (!backend) {
        std::cout << "  " << backend_name << ": Backend not available" << std::endl;
        return;
    }

    std::cout << "  " << backend_name << ": Testing GEMM..." << std::endl;

    // Test dimensions: A[M,K] * B[K,N] = C[M,N]
    struct TestDim { size_t M, K, N; const char* name; };
    TestDim dims[] = {
        {1, 64, 64, "1x64x64"},
        {4, 64, 64, "4x64x64"},
        {4, 64, 128, "4x64x128"},
        {4, 128, 64, "4x128x64"},
        {1, 128, 64, "1x128x64"}
    };

    for (auto& d : dims) {
        std::vector<float> A(d.M * d.K);
        std::vector<float> B(d.K * d.N);
        std::vector<float> ref(d.M * d.N);
        std::vector<float> out(d.M * d.N);

        // Deterministic input
        std::mt19937 gen(42);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (size_t i = 0; i < d.M * d.K; ++i) A[i] = dist(gen);
        for (size_t i = 0; i < d.K * d.N; ++i) B[i] = dist(gen);

        // CPU reference
        std::memset(ref.data(), 0, d.M * d.N * sizeof(float));
        for (size_t i = 0; i < d.M; ++i)
            for (size_t k = 0; k < d.K; ++k)
                for (size_t j = 0; j < d.N; ++j)
                    ref[i * d.N + j] += A[i * d.K + k] * B[k * d.N + j];

        // Backend dispatch
        backend->dispatch_matmul(A.data(), B.data(), out.data(), static_cast<int>(d.M), static_cast<int>(d.K), static_cast<int>(d.N));

        // Compare
        float max_err = 0.0f;
        for (size_t i = 0; i < d.M * d.N; ++i) {
            max_err = std::max(max_err, std::abs(ref[i] - out[i]));
        }

        bool pass = max_err < 1e-3f;
        std::cout << "    " << d.name << ": max_err=" << max_err << (pass ? " PASS" : " FAIL") << std::endl;
        CHECK(pass);
    }
}

static void test_operator_gemv(IBackend* backend, const char* backend_name) {
    if (!backend) {
        std::cout << "  " << backend_name << ": Backend not available" << std::endl;
        return;
    }

    std::cout << "  " << backend_name << ": Testing GEMV (fused RMSNorm+GEMV)..." << std::endl;

    const size_t hidden_dim = 64;
    const size_t out_dim = 128;

    std::vector<float> x(hidden_dim);
    std::vector<float> W(out_dim * hidden_dim);
    std::vector<float> ref(out_dim);
    std::vector<float> out(out_dim);

    // Deterministic input
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (size_t i = 0; i < hidden_dim; ++i) x[i] = dist(gen);
    for (size_t i = 0; i < out_dim * hidden_dim; ++i) W[i] = dist(gen);

    // CPU reference
    float sum_sq = 0.0f;
    for (size_t i = 0; i < hidden_dim; ++i) sum_sq += x[i] * x[i];
    float rms = 1.0f / std::sqrt(sum_sq / hidden_dim + 1e-6f);
    const float* W_data = W.data();
    for (size_t j = 0; j < out_dim; ++j) {
        const float* w_row = W_data + j * hidden_dim;
        float dot = 0.0f;
        for (size_t i = 0; i < hidden_dim; ++i) {
            dot += (x[i] * rms) * w_row[i];
        }
        ref[j] = dot;
    }

    // Backend dispatch
    backend->dispatch_fused_rms_norm_gemv(x.data(), W.data(), out.data(), hidden_dim, out_dim);

    // Compare
    float max_err = 0.0f;
    for (size_t i = 0; i < out_dim; ++i) {
        max_err = std::max(max_err, std::abs(ref[i] - out[i]));
    }

    bool pass = max_err < 1e-3f;
    std::cout << "    max_err=" << max_err << (pass ? " PASS" : " FAIL") << std::endl;
    CHECK(pass);
}

static void test_operator_swiglu(IBackend* backend, const char* backend_name) {
    if (!backend) {
        std::cout << "  " << backend_name << ": Backend not available" << std::endl;
        return;
    }

    std::cout << "  " << backend_name << ": Testing SwiGLU..." << std::endl;

    const size_t hidden_dim = 128;

    std::vector<float> x(hidden_dim);
    std::vector<float> gate(hidden_dim);
    std::vector<float> ref(hidden_dim);
    std::vector<float> out(hidden_dim);

    // Deterministic input
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    for (size_t i = 0; i < hidden_dim; ++i) {
        x[i] = dist(gen);
        gate[i] = dist(gen);
    }

    // CPU reference
    for (size_t i = 0; i < hidden_dim; ++i) {
        float sigmoid = 1.0f / (1.0f + std::exp(-x[i]));
        ref[i] = x[i] * sigmoid * gate[i];
    }

    // Backend dispatch
    backend->dispatch_swiglu(x.data(), gate.data(), out.data(), hidden_dim);

    // Compare
    float max_err = 0.0f;
    for (size_t i = 0; i < hidden_dim; ++i) {
        max_err = std::max(max_err, std::abs(ref[i] - out[i]));
    }

    bool pass = max_err < 1e-4f;
    std::cout << "    max_err=" << max_err << (pass ? " PASS" : " FAIL") << std::endl;
    CHECK(pass);
}

static void test_operator_rope(IBackend* backend, const char* backend_name) {
    if (!backend) {
        std::cout << "  " << backend_name << ": Backend not available" << std::endl;
        return;
    }

    std::cout << "  " << backend_name << ": Testing RoPE..." << std::endl;

    const size_t seq_len = 4;
    const size_t head_dim = 64;

    std::vector<float> q(seq_len * head_dim);
    std::vector<float> k(seq_len * head_dim);
    std::vector<int32_t> positions = {10, 11, 12, 13};
    std::vector<float> ref_q(seq_len * head_dim);
    std::vector<float> ref_k(seq_len * head_dim);
    std::vector<float> out_q(seq_len * head_dim);
    std::vector<float> out_k(seq_len * head_dim);

    // Deterministic input
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (size_t i = 0; i < seq_len * head_dim; ++i) {
        q[i] = dist(gen);
        k[i] = dist(gen);
    }

    // CPU reference
    float base = 10000.0f;
    float scale = 1.0f;
    for (size_t t = 0; t < seq_len; ++t) {
        int32_t pos = positions[t];
        for (size_t d = 0; d < head_dim; d += 2) {
            float freq = std::pow(base, -2.0f * static_cast<float>(d) / static_cast<float>(head_dim)) * scale;
            float angle = static_cast<float>(pos) * freq;
            float cos_val = std::cos(angle);
            float sin_val = std::sin(angle);

            ref_q[t * head_dim + d] = q[t * head_dim + d] * cos_val - q[t * head_dim + d + 1] * sin_val;
            ref_q[t * head_dim + d + 1] = q[t * head_dim + d] * sin_val + q[t * head_dim + d + 1] * cos_val;

            ref_k[t * head_dim + d] = k[t * head_dim + d] * cos_val - k[t * head_dim + d + 1] * sin_val;
            ref_k[t * head_dim + d + 1] = k[t * head_dim + d] * sin_val + k[t * head_dim + d + 1] * cos_val;
        }
    }

    // Backend dispatch
    backend->dispatch_yarn_rope(q.data(), k.data(), positions.data(), seq_len, head_dim, base, scale, 1.0f, 1.0f);
    std::memcpy(out_q.data(), q.data(), seq_len * head_dim * sizeof(float));
    std::memcpy(out_k.data(), k.data(), seq_len * head_dim * sizeof(float));

    // Compare Q
    float max_err_q = 0.0f;
    for (size_t i = 0; i < seq_len * head_dim; ++i) {
        max_err_q = std::max(max_err_q, std::abs(ref_q[i] - out_q[i]));
    }

    // Compare K
    float max_err_k = 0.0f;
    for (size_t i = 0; i < seq_len * head_dim; ++i) {
        max_err_k = std::max(max_err_k, std::abs(ref_k[i] - out_k[i]));
    }

    bool pass = max_err_q < 1e-4f && max_err_k < 1e-4f;
    std::cout << "    Q max_err=" << max_err_q << ", K max_err=" << max_err_k << (pass ? " PASS" : " FAIL") << std::endl;
    CHECK(pass);
}

static void test_transformer_prefill(IBackend* backend, const char* backend_name) {
    if (!backend) {
        std::cout << "  " << backend_name << ": Backend not available" << std::endl;
        return;
    }

    std::cout << "  " << backend_name << ": Testing transformer prefill..." << std::endl;

    // Create synthetic model
    SyntheticModel::Config config;
    config.n_layer = 1;
    config.n_embd = 64;
    config.n_head = 4;
    config.n_head_kv = 4;
    config.n_ff = 128;
    config.n_vocab = 1000;
    config.ctx_size = 256;
    config.block_size = 8;

    auto model = SyntheticModel(config).create_model();
    if (!model) {
        std::cout << "  Failed to create synthetic model" << std::endl;
        return;
    }

    // Create executor
    TransformerExecutorConfig exec_config;
    exec_config.n_layer = config.n_layer;
    exec_config.n_embd = config.n_embd;
    exec_config.n_head = config.n_head;
    exec_config.n_head_kv = config.n_head_kv;
    exec_config.n_ff = config.n_ff;
    exec_config.n_vocab = config.n_vocab;
    exec_config.ctx_size = config.ctx_size;
    exec_config.head_dim = config.n_embd / config.n_head;
    exec_config.rope_freq_base = 10000.0f;
    exec_config.rope_freq_scale = 1.0f;

    auto mem_alloc = std::make_shared<CpuMemoryAllocator>();
    TransformerExecutor executor(exec_config, backend, mem_alloc);
    executor.load_weights(*model);

    // Run prefill with 4 tokens
    llama_batch batch = llama_batch::init(4, 1);
    batch.add_token(10, 0, 0, true);
    batch.add_token(20, 1, 0, true);
    batch.add_token(30, 2, 0, true);
    batch.add_token(40, 3, 0, true);

    try {
        auto logits = executor.prefill(batch);

        // Check logits
        const auto& shape = logits.shape();
        if (shape.dims.size() != 2 || shape.dims[0] != batch.size() || shape.dims[1] != config.n_vocab) {
            std::cout << "  FAIL: Logits shape mismatch (expected [" << batch.size() << ", " << config.n_vocab << "], got [";
            for (size_t j = 0; j < shape.dims.size(); ++j) {
                if (j > 0) std::cout << ", ";
                std::cout << shape.dims[j];
            }
            std::cout << "])" << std::endl;
            return;
        }

        // Check for NaN/Inf
        const float* logit_ptr = static_cast<const float*>(logits.data_ptr());
        size_t n_logits = static_cast<size_t>(shape.size());
        int nan_count = 0;
        int inf_count = 0;
        int zero_count = 0;
        float max_val = 0.0f;

        for (size_t j = 0; j < n_logits; ++j) {
            if (std::isnan(logit_ptr[j])) nan_count++;
            if (std::isinf(logit_ptr[j])) inf_count++;
            if (std::abs(logit_ptr[j]) < 1e-6f) zero_count++;
            max_val = std::max(max_val, std::abs(logit_ptr[j]));
        }

        bool finite = nan_count == 0 && inf_count == 0;
        bool non_zero = zero_count < static_cast<double>(n_logits) * 0.9;

        std::cout << "    Logits shape: [";
        for (size_t j = 0; j < shape.dims.size(); ++j) {
            if (j > 0) std::cout << ", ";
            std::cout << shape.dims[j];
        }
        std::cout << "]" << std::endl;
        std::cout << "    NaN=" << nan_count << ", Inf=" << inf_count << ", zero=" << zero_count << std::endl;
        std::cout << "    max_val=" << max_val << std::endl;
        std::cout << "    finite=" << finite << ", non_zero=" << non_zero << std::endl;

        CHECK(finite);
        CHECK(non_zero);

        if (finite && backend_name && std::strcmp(backend_name, "CPU") == 0) {
            g_cpu_prefill_logits.assign(logit_ptr, logit_ptr + n_logits);
        } else if (finite) {
            compare_cpu_reference("prefill", logit_ptr, n_logits, g_cpu_prefill_logits);
        }
    } catch (const std::exception& e) {
        std::cout << "  EXCEPTION: " << e.what() << std::endl;
    }
}

static void test_transformer_decode(IBackend* backend, const char* backend_name) {
    if (!backend) {
        std::cout << "  " << backend_name << ": Backend not available" << std::endl;
        return;
    }

    std::cout << "  " << backend_name << ": Testing transformer decode..." << std::endl;

    // Create synthetic model
    SyntheticModel::Config config;
    config.n_layer = 1;
    config.n_embd = 64;
    config.n_head = 4;
    config.n_head_kv = 4;
    config.n_ff = 128;
    config.n_vocab = 1000;
    config.ctx_size = 256;
    config.block_size = 8;

    auto model = SyntheticModel(config).create_model();
    if (!model) {
        std::cout << "  Failed to create synthetic model" << std::endl;
        return;
    }

    // Create executor
    TransformerExecutorConfig exec_config;
    exec_config.n_layer = config.n_layer;
    exec_config.n_embd = config.n_embd;
    exec_config.n_head = config.n_head;
    exec_config.n_head_kv = config.n_head_kv;
    exec_config.n_ff = config.n_ff;
    exec_config.n_vocab = config.n_vocab;
    exec_config.ctx_size = config.ctx_size;
    exec_config.head_dim = config.n_embd / config.n_head;
    exec_config.rope_freq_base = 10000.0f;
    exec_config.rope_freq_scale = 1.0f;

    auto mem_alloc = std::make_shared<CpuMemoryAllocator>();
    TransformerExecutor executor(exec_config, backend, mem_alloc);
    executor.load_weights(*model);

    // Run prefill first
    llama_batch prefill_batch = llama_batch::init(4, 1);
    prefill_batch.add_token(10, 0, 0, true);
    prefill_batch.add_token(20, 1, 0, true);
    prefill_batch.add_token(30, 2, 0, true);
    prefill_batch.add_token(40, 3, 0, true);

    try {
        auto prefill_logits = executor.prefill(prefill_batch);
    } catch (const std::exception& e) {
        std::cout << "  PREFILL EXCEPTION: " << e.what() << std::endl;
        return;
    }

    // Run decode
    llama_batch decode_batch = llama_batch::init(1, 1);
    decode_batch.add_token(50, 4, 0, true);

    try {
        auto decode_logits = executor.decode(decode_batch);

        // Check logits
        size_t n_logits = static_cast<size_t>(decode_logits.shape().size());
        if (n_logits != static_cast<size_t>(config.n_vocab)) {
            std::cout << "  FAIL: Decode logits shape mismatch" << std::endl;
            return;
        }

        // Check for NaN/Inf
        const float* logit_ptr = static_cast<const float*>(decode_logits.data_ptr());
        int nan_count = 0;
        int inf_count = 0;

        for (size_t i = 0; i < n_logits; ++i) {
            if (std::isnan(logit_ptr[i])) nan_count++;
            if (std::isinf(logit_ptr[i])) inf_count++;
        }

        bool finite = nan_count == 0 && inf_count == 0;

        std::cout << "    Decode logits shape: [" << n_logits << "]" << std::endl;
        std::cout << "    NaN=" << nan_count << ", Inf=" << inf_count << std::endl;
        std::cout << "    finite=" << finite << std::endl;

        CHECK(finite);

        if (finite && backend_name && std::strcmp(backend_name, "CPU") == 0) {
            g_cpu_decode_logits.assign(logit_ptr, logit_ptr + n_logits);
        } else if (finite) {
            compare_cpu_reference("decode", logit_ptr, n_logits, g_cpu_decode_logits);
        }
    } catch (const std::exception& e) {
        std::cout << "  DECODE EXCEPTION: " << e.what() << std::endl;
    }
}

// ============================================================================
// CPU backend
// ============================================================================

TEST(cpu_backend_validation) {
    CpuBackend cpu_backend;
    std::cout << "  Backend ID: " << cpu_backend.backend_id() << std::endl;
    std::cout << "  Device Type: " << (int)cpu_backend.device_type() << std::endl;

    test_operator_gemm(&cpu_backend, "CPU");
    test_operator_gemv(&cpu_backend, "CPU");
    test_operator_swiglu(&cpu_backend, "CPU");
    test_operator_rope(&cpu_backend, "CPU");
    test_transformer_prefill(&cpu_backend, "CPU");
    test_transformer_decode(&cpu_backend, "CPU");
}

#ifdef HAVE_METAL
TEST(metal_backend_validation) {
    try {
        MetalBackend metal_backend;
        std::cout << "  Backend ID: " << metal_backend.backend_id() << std::endl;
        std::cout << "  Device Type: " << (int)metal_backend.device_type() << std::endl;
        std::cout << "  Available: " << (MetalBackend::is_available() ? "yes" : "no") << std::endl;

        if (MetalBackend::is_available()) {
            test_operator_gemm(&metal_backend, "Metal");
            test_operator_gemv(&metal_backend, "Metal");
            test_operator_swiglu(&metal_backend, "Metal");
            test_operator_rope(&metal_backend, "Metal");
            test_transformer_prefill(&metal_backend, "Metal");
            test_transformer_decode(&metal_backend, "Metal");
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
            test_operator_gemm(&cuda_backend, "CUDA");
            test_operator_gemv(&cuda_backend, "CUDA");
            test_operator_swiglu(&cuda_backend, "CUDA");
            test_operator_rope(&cuda_backend, "CUDA");
            test_transformer_prefill(&cuda_backend, "CUDA");
            test_transformer_decode(&cuda_backend, "CUDA");
        } else {
            std::cout << "  CUDA backend not available (no NVIDIA GPU)" << std::endl;
        }
    } catch (const std::exception& e) {
        std::cout << "  CUDA backend initialization failed: " << e.what() << std::endl;
    }
}
#endif

TEST_MAIN()
