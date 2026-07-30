#include <iostream>
#include <iomanip>
#include <vector>
#include <chrono>
#include <cmath>
#include "mlx_engine/core/types.h"
#include "mlx_engine/core/memory.h"
#include "mlx_engine/core/tensor.h"
#include "mlx_engine/core/program.h"
#include "mlx_engine/core/ops.h"
#include "mlx_engine/backend/cpu_backend.h"
#include "mlx_engine/backend/cpu_allocator.h"
#include "mlx_engine/backend/metal_backend.h"
#include "mlx_engine/backend/cuda_backend.h"

using namespace mlx_engine;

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

bool verify_results(const std::vector<float>& cpu_result, const std::vector<float>& gpu_result,
                    const std::string& test_name, float tolerance = 1e-5) {
    if (cpu_result.size() != gpu_result.size()) {
        std::cerr << "  [FAIL] " << test_name << ": Size mismatch" << std::endl;
        return false;
    }

    for (size_t i = 0; i < cpu_result.size(); ++i) {
        if (std::abs(cpu_result[i] - gpu_result[i]) > tolerance) {
            std::cerr << "  [FAIL] " << test_name << ": Element " << i
                      << " differs: CPU=" << cpu_result[i] << " GPU=" << gpu_result[i] << std::endl;
            return false;
        }
    }

    std::cout << "  [PASS] " << test_name << std::endl;
    return true;
}

void test_backend(const std::string& backend_name, bool is_available,
                  std::shared_ptr<IBackend> backend, std::shared_ptr<IMemoryAllocator> allocator) {
    std::cout << "\n=== Testing " << backend_name << " ===" << std::endl;

    Program prog;

    if (!is_available) {
        std::cout << "  " << backend_name << " is not available on this system." << std::endl;
        std::cout << "  Skipping tests." << std::endl;
        return;
    }

    std::cout << "  Backend ID: " << backend->backend_id() << std::endl;

    // Test 1: Add operation
    {
        std::cout << "\n  Test 1: Add Operation" << std::endl;
        auto a = make_filled_tensor(2.0f, Shape{4}, DType::FLOAT32, allocator, backend);
        auto b = make_filled_tensor(3.0f, Shape{4}, DType::FLOAT32, allocator, backend);
        auto c = add(a, b, prog, allocator, backend);
        prog.sync();

        auto* c_data = static_cast<float*>(c.data_ptr());
        std::cout << "    Result: ";
        for (int i = 0; i < 4; ++i) std::cout << c_data[i] << " ";
        std::cout << std::endl;

        bool correct = true;
        for (int i = 0; i < 4; ++i) {
            if (std::abs(c_data[i] - 5.0f) > 1e-5) {
                correct = false;
                break;
            }
        }
        std::cout << "    " << (correct ? "[PASS]" : "[FAIL]") << " Add operation" << std::endl;
    }

    // Test 2: Matmul operation
    {
        std::cout << "\n  Test 2: Matrix Multiplication" << std::endl;
        auto a = make_filled_tensor(1.0f, Shape{2, 2}, DType::FLOAT32, allocator, backend);
        auto b = make_filled_tensor(2.0f, Shape{2, 2}, DType::FLOAT32, allocator, backend);
        auto c = matmul(a, b, prog, allocator, backend);
        prog.sync();

        auto* c_data = static_cast<float*>(c.data_ptr());
        std::cout << "    Result:" << std::endl;
        print_tensor("      ", c);

        // Expected: [[1,1],[1,1]] * [[2,2],[2,2]] = [[4,4],[4,4]]
        bool correct = true;
        for (int i = 0; i < 4; ++i) {
            if (std::abs(c_data[i] - 4.0f) > 1e-5) {
                correct = false;
                break;
            }
        }
        std::cout << "    " << (correct ? "[PASS]" : "[FAIL]") << " Matmul operation" << std::endl;
    }

    // Test 3: ReLU operation
    {
        std::cout << "\n  Test 3: ReLU Operation" << std::endl;
        auto x = make_filled_tensor(0.0f, Shape{4}, DType::FLOAT32, allocator, backend);
        auto* x_data = static_cast<float*>(x.data_ptr());
        x_data[0] = -2.0f;
        x_data[1] = -1.0f;
        x_data[2] = 1.0f;
        x_data[3] = 2.0f;

        auto y = relu(x, prog, allocator, backend);
        prog.sync();
        auto* y_data = static_cast<float*>(y.data_ptr());

        std::cout << "    Input:  ";
        for (int i = 0; i < 4; ++i) std::cout << x_data[i] << " ";
        std::cout << std::endl;
        std::cout << "    Output: ";
        for (int i = 0; i < 4; ++i) std::cout << y_data[i] << " ";
        std::cout << std::endl;

        bool correct = (y_data[0] == 0.0f && y_data[1] == 0.0f &&
                       y_data[2] == 1.0f && y_data[3] == 2.0f);
        std::cout << "    " << (correct ? "[PASS]" : "[FAIL]") << " ReLU operation" << std::endl;
    }

    // Test 4: Sum operation
    {
        std::cout << "\n  Test 4: Sum Operation" << std::endl;
        auto x = make_filled_tensor(0.0f, Shape{4}, DType::FLOAT32, allocator, backend);
        auto* x_data = static_cast<float*>(x.data_ptr());
        x_data[0] = 1.0f;
        x_data[1] = 2.0f;
        x_data[2] = 3.0f;
        x_data[3] = 4.0f;

        auto sum_result = sum(x, prog, allocator, backend);
        prog.sync();
        float sum_val = *static_cast<float*>(sum_result.data_ptr());

        std::cout << "    Input: [1, 2, 3, 4]" << std::endl;
        std::cout << "    Sum: " << sum_val << " (expected: 10.0)" << std::endl;

        bool correct = std::abs(sum_val - 10.0f) < 1e-5;
        std::cout << "    " << (correct ? "[PASS]" : "[FAIL]") << " Sum operation" << std::endl;
    }

    // Test 5: Transpose operation
    {
        std::cout << "\n  Test 5: Transpose Operation" << std::endl;
        auto x = make_filled_tensor(0.0f, Shape{2, 3}, DType::FLOAT32, allocator, backend);
        auto* x_data = static_cast<float*>(x.data_ptr());
        for (int i = 0; i < 6; ++i) x_data[i] = static_cast<float>(i + 1);

        auto x_t = transpose(x, prog, allocator, backend);
        prog.sync();
        auto* x_t_data = static_cast<float*>(x_t.data_ptr());

        std::cout << "    Input (2x3):" << std::endl;
        print_tensor("      ", x);
        std::cout << "    Output (3x2):" << std::endl;
        print_tensor("      ", x_t);

        // Check first row of transposed: should be [1, 4]
        bool correct = (x_t_data[0] == 1.0f && x_t_data[1] == 4.0f);
        std::cout << "    " << (correct ? "[PASS]" : "[FAIL]") << " Transpose operation" << std::endl;
    }

    // Test 6: Negate operation
    {
        std::cout << "\n  Test 6: Negate Operation" << std::endl;
        auto x = make_filled_tensor(0.0f, Shape{4}, DType::FLOAT32, allocator, backend);
        auto* x_data = static_cast<float*>(x.data_ptr());
        x_data[0] = 1.0f;
        x_data[1] = -2.0f;
        x_data[2] = 3.0f;
        x_data[3] = -4.0f;

        auto y = negate(x, prog, allocator, backend);
        prog.sync();
        auto* y_data = static_cast<float*>(y.data_ptr());

        std::cout << "    Input:  ";
        for (int i = 0; i < 4; ++i) std::cout << x_data[i] << " ";
        std::cout << std::endl;
        std::cout << "    Output: ";
        for (int i = 0; i < 4; ++i) std::cout << y_data[i] << " ";
        std::cout << std::endl;

        bool correct = (y_data[0] == -1.0f && y_data[1] == 2.0f &&
                       y_data[2] == -3.0f && y_data[3] == 4.0f);
        std::cout << "    " << (correct ? "[PASS]" : "[FAIL]") << " Negate operation" << std::endl;
    }

    // Test 7: Performance benchmark
    {
        std::cout << "\n  Test 7: Performance Benchmark (1000x1000 Matmul)" << std::endl;
        const int N = 1000;

        auto a = make_filled_tensor(1.0f, Shape{N, N}, DType::FLOAT32, allocator, backend);
        auto b = make_filled_tensor(1.0f, Shape{N, N}, DType::FLOAT32, allocator, backend);
        auto c = matmul(a, b, prog, allocator, backend);

        // Warmup
        for (int i = 0; i < 3; ++i) {
            c = matmul(a, b, prog, allocator, backend);
        }

        // Benchmark
        auto start = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < 10; ++i) {
            c = matmul(a, b, prog, allocator, backend);
        }
        auto end = std::chrono::high_resolution_clock::now();

        auto duration_ms = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
        double avg_ms = duration_ms / 10.0;

        std::cout << "    Average time: " << avg_ms << " ms" << std::endl;
        std::cout << "    Throughput: " << (1000.0 / avg_ms) << " ops/ms" << std::endl;
    }
}

int main() {
    std::cout << "========================================" << std::endl;
    std::cout << "Phase 7: GPU Backend Implementation" << std::endl;
    std::cout << "========================================" << std::endl;

    auto allocator = std::make_shared<CpuMemoryAllocator>();

    // Test CPU backend (baseline)
    test_backend("CPU Backend", true,
                 std::make_shared<CpuBackend>(), allocator);

    // Test Metal backend
    test_backend("Metal Backend", MetalBackend::is_available(),
                 std::make_shared<MetalBackend>(), allocator);

    // Test CUDA backend
    test_backend("CUDA Backend", CudaBackend::is_available(),
                 std::make_shared<CudaBackend>(), allocator);

    std::cout << "\n========================================" << std::endl;
    std::cout << "Phase 7 Complete!" << std::endl;
    std::cout << "========================================" << std::endl;

    return 0;
}
