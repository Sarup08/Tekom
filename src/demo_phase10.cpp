#include <iostream>
#include <memory>
#include <iomanip>
#include <cmath>
#include <vector>
#include <cassert>
#include "mlx_engine/core/types.h"
#include "mlx_engine/core/memory.h"
#include "mlx_engine/core/tensor.h"
#include "mlx_engine/core/program.h"
#include "mlx_engine/core/ops.h"
#include "mlx_engine/core/memory_planner.h"
#include "mlx_engine/backend/backend.h"
#include "mlx_engine/backend/cpu_backend.h"
#include "mlx_engine/backend/cpu_allocator.h"
#include "mlx_engine/ir/ir.h"
#include "mlx_engine/ir/ir_executor.h"

using namespace mlx_engine;

// ============================================================================
// Test Helpers
// ============================================================================

static bool arrays_equal(const float* a, const float* b, int64_t n, float tol = 1e-4f) {
    for (int64_t i = 0; i < n; ++i) {
        if (std::abs(a[i] - b[i]) > tol) {
            std::cout << "  Mismatch at [" << i << "]: " << a[i] << " vs " << b[i] << std::endl;
            return false;
        }
    }
    return true;
}

static void print_result(const char* label, bool passed) {
    std::cout << "  " << (passed ? "PASS" : "FAIL") << ": " << label << std::endl;
}

// ============================================================================
// Demo 1: Graph Optimizer — Pattern Detection & Fusion
// ============================================================================

static void demo_graph_optimizer() {
    std::cout << "\n=== Demo 1: Graph Optimizer — Pattern Detection & Fusion ===" << std::endl;

    // Build an IRGraph with RMS_NORM + MATMUL pattern
    IRGraph graph;
    graph.name = "test_fusion_rms_gemv";

    // Input tensor
    IRLayer input_layer;
    input_layer.name = "input_x";
    input_layer.op_type = IRLayer::OpType::WEIGHT;
    input_layer.output_names = {"x"};
    input_layer.weight_shape = {8};
    input_layer.weight_data = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
    graph.layers.push_back(input_layer);
    graph.inputs.push_back("x");

    // Weight tensor
    IRLayer weight_layer;
    weight_layer.name = "weight_W";
    weight_layer.op_type = IRLayer::OpType::WEIGHT;
    weight_layer.output_names = {"W"};
    weight_layer.weight_shape = {4, 8};
    // Simple identity-like weight for testing
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 8; ++j) {
            weight_layer.weight_data.push_back((i == j % 4) ? 1.0f : 0.0f);
        }
    }
    graph.layers.push_back(weight_layer);

    // RMSNorm layer
    IRLayer rms_layer;
    rms_layer.name = "rms_norm";
    rms_layer.op_type = IRLayer::OpType::RMS_NORM;
    rms_layer.input_names = {"x"};
    rms_layer.output_names = {"x_norm"};
    graph.layers.push_back(rms_layer);

    // MatMul layer (GEMV)
    IRLayer matmul_layer;
    matmul_layer.name = "gemv";
    matmul_layer.op_type = IRLayer::OpType::MATMUL;
    matmul_layer.input_names = {"x_norm", "W"};
    matmul_layer.output_names = {"output"};
    graph.layers.push_back(matmul_layer);

    graph.outputs.push_back("output");

    std::cout << "  Before fusion: " << graph.layers.size() << " layers" << std::endl;
    for (auto& l : graph.layers) {
        std::cout << "    - " << l.name << " ("
                  << static_cast<int>(l.op_type) << ")" << std::endl;
    }

    // Run fusion
    IRExecutor executor(std::make_shared<CpuMemoryAllocator>());
    auto prog = executor.compile(graph);

    std::cout << "  After fusion: " << prog->op_count() << " ops" << std::endl;

    // Execute
    prog->sync();

    // Verify output
    auto output = executor.get_output("output");
    auto* data = static_cast<float*>(output.data_ptr());
    std::cout << "  Output: [";
    for (int64_t i = 0; i < 4; ++i) {
        std::cout << std::fixed << std::setprecision(2) << data[i];
        if (i < 3) std::cout << ", ";
    }
    std::cout << "]" << std::endl;
    std::cout << "  Tensor device: " << output.device_id() << std::endl;
    std::cout << "  Tensor device_type: " << device_type_to_string(output.device_type()) << std::endl;
    std::cout << "  Tensor residency: " << residency_state_to_string(output.residency()) << std::endl;
}

// ============================================================================
// Demo 2: Graph Optimizer — ADD + SWIGLU Fusion
// ============================================================================

static void demo_add_swiglu_fusion() {
    std::cout << "\n=== Demo 2: Graph Optimizer — ADD + SWIGLU Fusion ===" << std::endl;

    IRGraph graph;
    graph.name = "test_fusion_add_swiglu";

    // Input x
    IRLayer x_layer;
    x_layer.name = "input_x";
    x_layer.op_type = IRLayer::OpType::WEIGHT;
    x_layer.output_names = {"x"};
    x_layer.weight_shape = {4};
    x_layer.weight_data = {1.0f, -1.0f, 2.0f, -2.0f};
    graph.layers.push_back(x_layer);
    graph.inputs.push_back("x");

    // Bias
    IRLayer bias_layer;
    bias_layer.name = "bias";
    bias_layer.op_type = IRLayer::OpType::WEIGHT;
    bias_layer.output_names = {"bias"};
    bias_layer.weight_shape = {4};
    bias_layer.weight_data = {0.1f, 0.2f, 0.3f, 0.4f};
    graph.layers.push_back(bias_layer);

    // Gate
    IRLayer gate_layer;
    gate_layer.name = "gate";
    gate_layer.op_type = IRLayer::OpType::WEIGHT;
    gate_layer.output_names = {"gate"};
    gate_layer.weight_shape = {4};
    gate_layer.weight_data = {0.5f, 0.5f, 0.5f, 0.5f};
    graph.layers.push_back(gate_layer);

    // Add layer
    IRLayer add_layer;
    add_layer.name = "add_residual";
    add_layer.op_type = IRLayer::OpType::ADD;
    add_layer.input_names = {"x", "bias"};
    add_layer.output_names = {"x_plus_bias"};
    graph.layers.push_back(add_layer);

    // SwiGLU layer
    IRLayer swiglu_layer;
    swiglu_layer.name = "swiglu";
    swiglu_layer.op_type = IRLayer::OpType::SWIGLU;
    swiglu_layer.input_names = {"x_plus_bias", "gate"};
    swiglu_layer.output_names = {"output"};
    graph.layers.push_back(swiglu_layer);

    graph.outputs.push_back("output");

    std::cout << "  Before fusion: " << graph.layers.size() << " layers" << std::endl;

    // Run fusion
    IRExecutor executor(std::make_shared<CpuMemoryAllocator>());
    auto prog = executor.compile(graph);

    std::cout << "  After fusion: " << prog->op_count() << " ops" << std::endl;

    // Execute
    prog->sync();

    // Verify output
    auto output = executor.get_output("output");
    auto* data = static_cast<float*>(output.data_ptr());
    std::cout << "  Output: [";
    for (int64_t i = 0; i < 4; ++i) {
        std::cout << std::fixed << std::setprecision(4) << data[i];
        if (i < 3) std::cout << ", ";
    }
    std::cout << "]" << std::endl;
}

// ============================================================================
// Demo 3: MemoryPlanner — Scratch Buffer Management
// ============================================================================

static void demo_memory_planner() {
    std::cout << "\n=== Demo 3: MemoryPlanner — Scratch Buffer Management ===" << std::endl;

    auto allocator = std::make_shared<CpuMemoryAllocator>();
    MemoryPlanner planner(allocator, DeviceType::CPU);

    std::cout << "  Initial scratch buffers:" << std::endl;
    std::cout << "    GEMV: " << planner.scratch_size(ScratchType::GEMV) << " bytes" << std::endl;
    std::cout << "    FlashAttention: " << planner.scratch_size(ScratchType::FLASH_ATTENTION) << " bytes" << std::endl;
    std::cout << "    RoPE: " << planner.scratch_size(ScratchType::ROPE) << " bytes" << std::endl;
    std::cout << "  Total allocated: " << planner.total_allocated() << " bytes" << std::endl;
    std::cout << "  Peak allocated: " << planner.peak_allocated() << " bytes" << std::endl;

    // Allocate a custom scratch buffer
    void* custom = planner.allocate_scratch(ScratchType::CUSTOM, 1024);
    std::cout << "  Allocated custom scratch: " << (custom ? "OK" : "FAIL") << std::endl;
    std::cout << "  Active scratch count: " << planner.active_scratch_count() << std::endl;

    // Free it
    planner.free_scratch(custom);
    std::cout << "  After free, active scratch count: " << planner.active_scratch_count() << std::endl;

    // Staging buffer
    void* staging = planner.allocate_staging_buffer(512);
    std::cout << "  Allocated staging buffer: " << (staging ? "OK" : "FAIL") << std::endl;
    planner.free_staging_buffer(staging);
}

// ============================================================================
// Demo 4: Tensor Residency Tracking
// ============================================================================

static void demo_tensor_residency() {
    std::cout << "\n=== Demo 4: Tensor Residency Tracking ===" << std::endl;

    auto allocator = std::make_shared<CpuMemoryAllocator>();

    // Create a tensor
    auto x = make_filled_tensor(1.5f, Shape{4, 4}, DType::FLOAT32, allocator);

    std::cout << "  Tensor info:" << std::endl;
    std::cout << "    Device ID: " << x.device_id() << std::endl;
    std::cout << "    Device Type: " << device_type_to_string(x.device_type()) << std::endl;
    std::cout << "    Residency: " << residency_state_to_string(x.residency()) << std::endl;
    std::cout << "    Pinned: " << (x.is_pinned() ? "yes" : "no") << std::endl;
    std::cout << "    Scratch: " << (x.is_scratch() ? "yes" : "no") << std::endl;
    std::cout << "    Staging: " << (x.is_staging() ? "yes" : "no") << std::endl;
    std::cout << "    Shape: [";
    for (size_t i = 0; i < x.shape().dims.size(); ++i) {
        std::cout << x.shape().dims[i];
        if (i < x.shape().dims.size() - 1) std::cout << ", ";
    }
    std::cout << "]" << std::endl;
    std::cout << "    NBytes: " << x.nbytes() << std::endl;
}

// ============================================================================
// Demo 5: CPU Backend Fused Dispatch Verification
// ============================================================================

static void demo_cpu_fused_dispatch() {
    std::cout << "\n=== Demo 5: CPU Backend Fused Dispatch Verification ===" << std::endl;

    CpuBackend cpu;
    auto allocator = std::make_shared<CpuMemoryAllocator>();

    // Test fused_rms_norm_gemv
    {
        const int hidden_dim = 4;
        const int out_dim = 3;

        std::vector<float> x = {1.0f, 2.0f, 3.0f, 4.0f};
        std::vector<float> W = {
            1.0f, 0.0f, 0.0f, 0.0f,
            0.0f, 1.0f, 0.0f, 0.0f,
            0.0f, 0.0f, 1.0f, 0.0f
        };
        std::vector<float> expected(out_dim, 0.0f);

        // Compute expected: RMSNorm(x) then matmul with W
        float sum_sq = 0.0f;
        for (auto v : x) sum_sq += v * v;
        float rms = 1.0f / std::sqrt(sum_sq / hidden_dim + 1e-6f);

        for (int j = 0; j < out_dim; ++j) {
            float dot = 0.0f;
            for (int i = 0; i < hidden_dim; ++i) {
                dot += (x[i] * rms) * W[j * hidden_dim + i];
            }
            expected[j] = dot;
        }

        std::vector<float> out(out_dim, 0.0f);
        cpu.dispatch_fused_rms_norm_gemv(x.data(), W.data(), out.data(),
                                          hidden_dim, out_dim);

        bool correct = arrays_equal(out.data(), expected.data(), out_dim);
        print_result("fused_rms_norm_gemv", correct);
    }

    // Test fused_add_swiglu
    {
        const int hidden_dim = 4;

        std::vector<float> x = {1.0f, -1.0f, 2.0f, -2.0f};
        std::vector<float> bias = {0.1f, 0.2f, 0.3f, 0.4f};
        std::vector<float> gate = {0.5f, 0.5f, 0.5f, 0.5f};
        std::vector<float> expected(hidden_dim, 0.0f);

        for (int i = 0; i < hidden_dim; ++i) {
            float val = x[i] + bias[i];
            float sigmoid = 1.0f / (1.0f + std::exp(-val));
            expected[i] = val * sigmoid * gate[i];
        }

        std::vector<float> out(hidden_dim, 0.0f);
        cpu.dispatch_fused_add_swiglu(x.data(), bias.data(), gate.data(),
                                       out.data(), hidden_dim);

        bool correct = arrays_equal(out.data(), expected.data(), hidden_dim);
        print_result("fused_add_swiglu", correct);
    }

    // Test fused_add_swiglu without bias
    {
        const int hidden_dim = 4;

        std::vector<float> x = {1.0f, -1.0f, 2.0f, -2.0f};
        std::vector<float> gate = {0.5f, 0.5f, 0.5f, 0.5f};
        std::vector<float> expected(hidden_dim, 0.0f);

        for (int i = 0; i < hidden_dim; ++i) {
            float val = x[i];
            float sigmoid = 1.0f / (1.0f + std::exp(-val));
            expected[i] = val * sigmoid * gate[i];
        }

        std::vector<float> out(hidden_dim, 0.0f);
        cpu.dispatch_fused_add_swiglu(x.data(), nullptr, gate.data(),
                                       out.data(), hidden_dim);

        bool correct = arrays_equal(out.data(), expected.data(), hidden_dim);
        print_result("fused_add_swiglu (no bias)", correct);
    }
}

// ============================================================================
// Main
// ============================================================================

int main() {
    std::cout << "=== MLX Engine — Phase 10: Graph Optimization & Memory Management ===" << std::endl;

    demo_graph_optimizer();
    demo_add_swiglu_fusion();
    demo_memory_planner();
    demo_tensor_residency();
    demo_cpu_fused_dispatch();

    std::cout << "\n=== All demos completed ===" << std::endl;
    return 0;
}
