#include <iostream>
#include <memory>
#include <iomanip>
#include <chrono>
#include <thread>
#include <cstdlib>
#include "mlx_engine/core/types.h"
#include "mlx_engine/core/memory.h"
#include "mlx_engine/core/tensor.h"
#include "mlx_engine/core/program.h"
#include "mlx_engine/core/ops.h"
#include "mlx_engine/core/gradient_tape.h"
#include "mlx_engine/core/quantization.h"
#include "mlx_engine/core/batching.h"
#include "mlx_engine/core/observability.h"
#include "mlx_engine/backend/backend.h"
#include "mlx_engine/backend/cpu_backend.h"
#include "mlx_engine/backend/gpu_backend.h"
#include "mlx_engine/backend/metal_backend.h"
#include "mlx_engine/backend/cuda_backend.h"
#include "mlx_engine/backend/kernel_tuner.h"
#include "mlx_engine/backend/cpu_allocator.h"
#include "mlx_engine/ir/ir.h"
#include "mlx_engine/ir/ir_executor.h"
#include "mlx_engine/ir/gguf_parser.h"

using namespace mlx_engine;

std::string dtype_str(DType dt) {
    switch (dt) {
        case DType::FLOAT32: return "FLOAT32";
        case DType::FLOAT16: return "FLOAT16";
        case DType::BFLOAT16: return "BF16";
        case DType::INT8: return "INT8";
        case DType::INT4: return "INT4";
        default: return "UNKNOWN";
    }
}

void print_tensor(const char* label, const Tensor& t) {
    auto* data = static_cast<const float*>(t.data_ptr());
    auto dims = t.shape().dims;

    std::cout << label << ": Shape [";
    for (size_t i = 0; i < dims.size(); ++i) {
        std::cout << dims[i];
        if (i < dims.size() - 1) std::cout << ", ";
    }
    std::cout << "]" << std::endl;

    int64_t cols = dims.size() >= 2 ? dims[dims.size() - 1] : 12;
    int64_t max_rows = std::min<int64_t>(12 / cols, dims.size() >= 2 ? dims[dims.size() - 2] : 12);
    for (int64_t r = 0; r < max_rows; ++r) {
        std::cout << "  ";
        for (int64_t c = 0; c < cols; ++c) {
            std::cout << std::setw(8) << std::fixed << std::setprecision(2)
                      << data[r * cols + c] << " ";
        }
        std::cout << std::endl;
    }
    if (t.num_elements() > max_rows * cols) {
        std::cout << "  ... (" << t.num_elements() << " total elements)" << std::endl;
    }
    std::cout << std::endl;
}

int main() {
    std::cout << "=== MLX Engine — Phase 5: GGUF, Quantization, Batching, Observability ===" << std::endl;

    auto cpu = std::make_shared<CpuMemoryAllocator>();
    auto cpu_backend = std::make_shared<CpuBackend>();
    auto metrics = std::make_shared<Metrics>();
    auto tracer = std::make_shared<TraceCollector>();

    // ──────────────────────────────────────────────────────────────
    // Demo 1: Quantization (BF16, INT8, INT4)
    // ──────────────────────────────────────────────────────────────
    std::cout << "\n--- Demo 1: Quantization Pipeline ---" << std::endl;

    // Create a float32 tensor
    auto x_f32 = make_filled_tensor(1.5f, Shape{4, 4}, DType::FLOAT32, cpu, cpu_backend);
    print_tensor("FP32 input", x_f32);

    // Quantize to BF16
    auto x_bf16 = quantize_tensor(x_f32, QuantType::BF16, cpu);
    std::cout << "Quantized to BF16: " << dtype_to_string(x_bf16.tensor.dtype()) << std::endl;
    auto x_bf16_deq = dequantize_tensor(x_bf16, QuantType::BF16, cpu);
    print_tensor("BF16 dequantized", x_bf16_deq);

    // Quantize to INT8
    auto x_int8 = quantize_tensor(x_f32, QuantType::INT8, cpu);
    std::cout << "Quantized to INT8: " << dtype_to_string(x_int8.tensor.dtype()) << std::endl;
    auto x_int8_deq = dequantize_tensor(x_int8, QuantType::INT8, cpu);
    print_tensor("INT8 dequantized", x_int8_deq);

    // Quantize to INT4
    auto x_int4 = quantize_tensor(x_f32, QuantType::INT4, cpu);
    std::cout << "Quantized to INT4: " << dtype_to_string(x_int4.tensor.dtype()) << std::endl;
    auto x_int4_deq = dequantize_tensor(x_int4, QuantType::INT4, cpu);
    print_tensor("INT4 dequantized", x_int4_deq);

    // ──────────────────────────────────────────────────────────────
    // Demo 2: Continuous Batching Scheduler
    // ──────────────────────────────────────────────────────────────
    std::cout << "\n--- Demo 2: Continuous Batching ---" << std::endl;

    auto scheduler = std::make_unique<ContinuousBatchScheduler>(4);

    // Submit multiple requests
    for (int i = 0; i < 6; ++i) {
        InferenceRequest req;
        req.id = "req_" + std::to_string(i);
        req.priority = (i % 3 == 0) ? RequestPriority::HIGH : RequestPriority::NORMAL;
        req.submitted_at = std::chrono::steady_clock::now();

        // Each request computes a small matmul
        req.compute_fn = [i, cpu, cpu_backend]() -> Tensor {
            Program prog;
            auto a = make_filled_tensor(static_cast<float>(i + 1), Shape{2, 2}, DType::FLOAT32, cpu, cpu_backend);
            auto b = make_filled_tensor(1.0f, Shape{2, 2}, DType::FLOAT32, cpu, cpu_backend);
            auto c = matmul(a, b, prog, cpu, cpu_backend);
            prog.sync();
            return c;
        };

        scheduler->submit(std::move(req));
        std::cout << "  Submitted: " << req.id << " (priority: "
                  << (req.priority == RequestPriority::HIGH ? "HIGH" : "NORMAL") << ")" << std::endl;
    }

    // Execute the batch
    scheduler->process();

    // Collect results
    auto results = scheduler->collect(100);
    std::cout << "\n  Collected " << results.size() << " results" << std::endl;
    std::cout << "  Queue size: " << scheduler->queue_size() << std::endl;
    std::cout << "  Avg wait time: " << std::fixed << std::setprecision(2)
              << scheduler->avg_wait_time_ms() << "ms" << std::endl;

    // ──────────────────────────────────────────────────────────────
    // Demo 3: Observability (Metrics + Tracing)
    // ──────────────────────────────────────────────────────────────
    std::cout << "\n--- Demo 3: Observability ---" << std::endl;

    // Record metrics
    for (int i = 0; i < 10; ++i) {
        metrics->increment("requests_total");
        metrics->observe("latency_seconds", 0.01 + static_cast<double>(i) * 0.001);
        metrics->gauge("active_requests", i % 5);
    }

    // Export Prometheus format
    std::cout << "  Prometheus metrics:\n";
    std::cout << metrics->export_prometheus();

    // Record traces
    tracer->start_span("inference_request", {{"model", "llama-7b"}, {"batch_size", "4"}});
    tracer->add_attribute("device", "cpu:0");
    tracer->add_attribute("backend", "cpu:simd");

    // Simulate work
    Program prog;
    auto a = make_filled_tensor(1.0f, Shape{32, 32}, DType::FLOAT32, cpu, cpu_backend);
    auto b = make_filled_tensor(1.0f, Shape{32, 32}, DType::FLOAT32, cpu, cpu_backend);
    auto c = matmul(a, b, prog, cpu, cpu_backend);
    prog.sync();

    tracer->end_span();
    tracer->add_attribute("status", "OK");

    auto spans = tracer->get_spans();
    std::cout << "  Trace spans: " << spans.size() << std::endl;
    for (auto& span : spans) {
        std::cout << "    - " << span.name() << " (" << span.duration_ms() << "ms)" << std::endl;
    }

    // ──────────────────────────────────────────────────────────────
    // Demo 4: GGUF Parser (metadata + tensor listing)
    // ──────────────────────────────────────────────────────────────
    std::cout << "\n--- Demo 4: GGUF Parser ---" << std::endl;

    // Note: This requires a real .gguf file to work.
    // We'll demonstrate the API with a synthetic example.
    std::cout << "  GGUF parser API ready." << std::endl;
    std::cout << "  Usage: auto graph = GgufParser::parse(\"model.gguf\");" << std::endl;
    std::cout << "  Metadata: auto meta = GgufParser::get_metadata(\"model.gguf\");" << std::endl;
    std::cout << "  Tensors: auto names = GgufParser::list_tensors(\"model.gguf\");" << std::endl;

    // ──────────────────────────────────────────────────────────────
    // Demo 5: Autograd (Gradient Tape)
    // ──────────────────────────────────────────────────────────────
    std::cout << "\n--- Demo 5: Autograd System ---" << std::endl;
    
    {
        auto autograd_alloc = std::make_shared<CpuMemoryAllocator>();
        auto autograd_backend = std::make_shared<CpuBackend>();
        GradientTape tape(autograd_alloc);
        
        // Create a simple function: f(x) = sum(x * x)
        // Gradient should be df/dx = 2*x
        auto x = make_filled_tensor(3.0f, Shape{2, 2}, DType::FLOAT32, autograd_alloc, autograd_backend);
        
        std::cout << "Input x:" << std::endl;
        print_tensor("", x);
        
        // Forward pass with autograd recording
        Program prog(tape);
        auto x_squared = mul_tape(x, x, prog, autograd_alloc, autograd_backend, tape);
        auto f = sum_tape(x_squared, prog, autograd_alloc, autograd_backend, tape);
        
        // Execute forward pass
        prog.sync();
        
        float f_val = *static_cast<float*>(f.data_ptr());
        std::cout << "f(x) = sum(x*x) = " << f_val << " (expected: 36.0)" << std::endl;
        
        // Backward pass - compute gradients
        tape.backward(f);
        
        // Get gradient of x
        auto grad_x = tape.gradient(x);
        
        std::cout << "\nGradient df/dx:" << std::endl;
        print_tensor("", grad_x);
        std::cout << "Expected: 2*x = [[6, 6], [6, 6]]" << std::endl;
        
        // Verify gradient
        auto* grad_data = static_cast<float*>(grad_x.data_ptr());
        bool gradient_correct = true;
        for (int64_t i = 0; i < 4; ++i) {
            if (std::abs(grad_data[i] - 6.0f) > 1e-5) {
                gradient_correct = false;
                break;
            }
        }
        
        if (gradient_correct) {
            std::cout << "✅ Gradient computation correct!" << std::endl;
        } else {
            std::cout << "❌ Gradient computation incorrect!" << std::endl;
        }
    }
    
    // Test with ReLU
    {
        std::cout << "\n--- Testing ReLU Gradient ---" << std::endl;
        
        auto autograd_alloc = std::make_shared<CpuMemoryAllocator>();
        auto autograd_backend = std::make_shared<CpuBackend>();
        GradientTape tape(autograd_alloc);
        
        // ReLU: f(x) = sum(relu(x))
        // Gradient: df/dx = 1 if x > 0, else 0
        auto x = make_filled_tensor(0.0f, Shape{1, 4}, DType::FLOAT32, autograd_alloc, autograd_backend);
        auto* x_data = static_cast<float*>(x.data_ptr());
        x_data[0] = -2.0f;  // Negative
        x_data[1] = -1.0f;  // Negative
        x_data[2] = 1.0f;   // Positive
        x_data[3] = 2.0f;   // Positive
        
        std::cout << "Input x: ";
        for (int i = 0; i < 4; ++i) std::cout << x_data[i] << " ";
        std::cout << std::endl;
        
        Program prog(tape);
        auto relu_out = relu_tape(x, prog, autograd_alloc, autograd_backend, tape);
        auto f = sum_tape(relu_out, prog, autograd_alloc, autograd_backend, tape);
        
        prog.sync();
        
        float f_val = *static_cast<float*>(f.data_ptr());
        std::cout << "f(x) = sum(relu(x)) = " << f_val << " (expected: 3.0)" << std::endl;
        
        tape.backward(f);
        auto grad_x = tape.gradient(x);
        
        std::cout << "Gradient df/dx: ";
        auto* grad_data = static_cast<float*>(grad_x.data_ptr());
        for (int i = 0; i < 4; ++i) std::cout << grad_data[i] << " ";
        std::cout << std::endl;
        std::cout << "Expected: [0, 0, 1, 1] (gradient flows only where x > 0)" << std::endl;
        
        bool correct = (grad_data[0] == 0.0f && grad_data[1] == 0.0f && 
                       grad_data[2] == 1.0f && grad_data[3] == 1.0f);
        if (correct) {
            std::cout << "✅ ReLU gradient correct!" << std::endl;
        } else {
            std::cout << "❌ ReLU gradient incorrect!" << std::endl;
        }
    }

    std::cout << "\n✅ Phase 6 complete — Autograd system with gradient tape." << std::endl;

    // ──────────────────────────────────────────────────────────────
    // Demo 6: GPU Backend Execution
    // ──────────────────────────────────────────────────────────────
    std::cout << "\n--- Demo 6: GPU Backend Execution ---" << std::endl;

    // Test Metal backend
    if (MetalBackend::is_available()) {
        std::cout << "\n  Metal Backend Available" << std::endl;
        auto metal_backend = std::make_shared<MetalBackend>();
        std::cout << "  Backend ID: " << metal_backend->backend_id() << std::endl;

        // Test basic operations on Metal
        auto metal_alloc = std::make_shared<CpuMemoryAllocator>();
        auto x_metal = make_filled_tensor(2.0f, Shape{4}, DType::FLOAT32, metal_alloc, metal_backend);
        auto y_metal = make_filled_tensor(3.0f, Shape{4}, DType::FLOAT32, metal_alloc, metal_backend);
        auto z_metal = add(x_metal, y_metal, prog, metal_alloc, metal_backend);

        auto* z_data = static_cast<float*>(z_metal.data_ptr());
        std::cout << "  Add result: ";
        for (int i = 0; i < 4; ++i) std::cout << z_data[i] << " ";
        std::cout << std::endl;

        bool metal_correct = true;
        for (int i = 0; i < 4; ++i) {
            if (std::abs(z_data[i] - 5.0f) > 1e-5) {
                metal_correct = false;
                break;
            }
        }
        std::cout << "  " << (metal_correct ? "✅ Metal backend working correctly" : "❌ Metal backend error") << std::endl;
    } else {
        std::cout << "\n  Metal Backend: Not available on this system" << std::endl;
    }

    // Test CUDA backend
    if (CudaBackend::is_available()) {
        std::cout << "\n  CUDA Backend Available" << std::endl;
        auto cuda_backend = std::make_shared<CudaBackend>();
        std::cout << "  Backend ID: " << cuda_backend->backend_id() << std::endl;

        // Test basic operations on CUDA
        auto cuda_alloc = std::make_shared<CpuMemoryAllocator>();
        auto x_cuda = make_filled_tensor(2.0f, Shape{4}, DType::FLOAT32, cuda_alloc, cuda_backend);
        auto y_cuda = make_filled_tensor(3.0f, Shape{4}, DType::FLOAT32, cuda_alloc, cuda_backend);
        auto z_cuda = add(x_cuda, y_cuda, prog, cuda_alloc, cuda_backend);

        auto* z_data = static_cast<float*>(z_cuda.data_ptr());
        std::cout << "  Add result: ";
        for (int i = 0; i < 4; ++i) std::cout << z_data[i] << " ";
        std::cout << std::endl;

        bool cuda_correct = true;
        for (int i = 0; i < 4; ++i) {
            if (std::abs(z_data[i] - 5.0f) > 1e-5) {
                cuda_correct = false;
                break;
            }
        }
        std::cout << "  " << (cuda_correct ? "✅ CUDA backend working correctly" : "❌ CUDA backend error") << std::endl;
    } else {
        std::cout << "\n  CUDA Backend: Not available on this system" << std::endl;
    }

    std::cout << "\n✅ Phase 7 complete — GPU backend implementation." << std::endl;
    return 0;
}
