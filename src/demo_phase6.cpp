#include <iostream>
#include <cmath>
#include <vector>
#include "mlx_engine/core/types.h"
#include "mlx_engine/core/memory.h"
#include "mlx_engine/core/tensor.h"
#include "mlx_engine/core/program.h"
#include "mlx_engine/core/ops.h"
#include "mlx_engine/core/gradient_tape.h"
#include "mlx_engine/backend/cpu_backend.h"
#include "mlx_engine/backend/cpu_allocator.h"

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
            std::cout << std::setw(8) << std::fixed << std::setprecision(4)
                      << data[r * cols + c] << " ";
        }
        std::cout << std::endl;
    }
    if (t.num_elements() > max_rows * cols) {
        std::cout << "  ... (" << t.num_elements() << " total elements)" << std::endl;
    }
    std::cout << std::endl;
}

void test_autograd_basic() {
    std::cout << "=== Test 1: Basic Autograd (f = sum(x*x)) ===" << std::endl;
    
    auto allocator = std::make_shared<CpuMemoryAllocator>();
    auto backend = std::make_shared<CpuBackend>();
    GradientTape tape(allocator);
    
    // Create input tensor
    auto x = make_filled_tensor(2.0f, Shape{2, 2}, DType::FLOAT32, allocator, backend);
    std::cout << "Input x:" << std::endl;
    print_tensor("", x);
    
    // Forward pass: f = sum(x * x)
    Program prog(tape);
    auto x_sq = mul_tape(x, x, prog, allocator, backend, tape);
    auto f = sum_tape(x_sq, prog, allocator, backend, tape);
    
    // Execute forward
    prog.sync();
    
    float f_val = *static_cast<float*>(f.data_ptr());
    std::cout << "f = sum(x*x) = " << f_val << " (expected: 16.0)" << std::endl;
    
    // Backward pass
    tape.backward(f);
    
    // Get gradient of x
    auto grad_x = tape.gradient(x);
    std::cout << "df/dx:" << std::endl;
    print_tensor("", grad_x);
    std::cout << "Expected: 2*x = [[4, 4], [4, 4]]" << std::endl;
    
    // Verify
    auto* grad_data = static_cast<float*>(grad_x.data_ptr());
    bool correct = true;
    for (int64_t i = 0; i < 4; ++i) {
        if (std::abs(grad_data[i] - 4.0f) > 1e-5) {
            correct = false;
            break;
        }
    }
    std::cout << (correct ? "✓ PASS" : "✗ FAIL") << std::endl << std::endl;
}

void test_autograd_chain() {
    std::cout << "=== Test 2: Chain Rule (f = sum((x*x + 1) * 2)) ===" << std::endl;
    
    auto allocator = std::make_shared<CpuMemoryAllocator>();
    auto backend = std::make_shared<CpuBackend>();
    GradientTape tape(allocator);
    
    // Create input
    auto x = make_filled_tensor(3.0f, Shape{1, 1}, DType::FLOAT32, allocator, backend);
    std::cout << "Input x = " << *static_cast<float*>(x.data_ptr()) << std::endl;
    
    // Forward: f = sum((x*x + 1) * 2)
    Program prog(tape);
    auto x_sq = mul_tape(x, x, prog, allocator, backend, tape);
    auto plus_one = add_tape(x_sq, make_filled_tensor(1.0f, Shape{1, 1}, DType::FLOAT32, allocator, backend), prog, allocator, backend, tape);
    auto f = mul_tape(plus_one, make_filled_tensor(2.0f, Shape{1, 1}, DType::FLOAT32, allocator, backend), prog, allocator, backend, tape);
    
    prog.sync();
    
    float f_val = *static_cast<float*>(f.data_ptr());
    std::cout << "f = (x*x + 1) * 2 = " << f_val << " (expected: 20.0)" << std::endl;
    
    // Backward
    tape.backward(f);
    auto grad_x = tape.gradient(x);
    
    float grad_val = *static_cast<float*>(grad_x.data_ptr());
    std::cout << "df/dx = " << grad_val << " (expected: 4*x = 12.0)" << std::endl;
    
    bool correct = std::abs(grad_val - 12.0f) < 1e-5;
    std::cout << (correct ? "✓ PASS" : "✗ FAIL") << std::endl << std::endl;
}

void test_autograd_relu() {
    std::cout << "=== Test 3: ReLU Gradient ===" << std::endl;
    
    auto allocator = std::make_shared<CpuMemoryAllocator>();
    auto backend = std::make_shared<CpuBackend>();
    GradientTape tape(allocator);
    
    // Create input with mixed positive/negative values
    auto x = make_filled_tensor(0.0f, Shape{1, 4}, DType::FLOAT32, allocator, backend);
    auto* x_data = static_cast<float*>(x.data_ptr());
    x_data[0] = -2.0f;  // Negative
    x_data[1] = -1.0f;  // Negative
    x_data[2] = 1.0f;   // Positive
    x_data[3] = 2.0f;   // Positive
    
    std::cout << "Input x: ";
    for (int i = 0; i < 4; ++i) std::cout << x_data[i] << " ";
    std::cout << std::endl;
    
    // Forward: f = sum(relu(x))
    Program prog(tape);
    auto relu_out = relu_tape(x, prog, allocator, backend, tape);
    auto f = sum_tape(relu_out, prog, allocator, backend, tape);
    
    prog.sync();
    
    float f_val = *static_cast<float*>(f.data_ptr());
    std::cout << "f = sum(relu(x)) = " << f_val << " (expected: 3.0)" << std::endl;
    
    // Backward
    tape.backward(f);
    auto grad_x = tape.gradient(x);
    
    std::cout << "df/dx: ";
    auto* grad_data = static_cast<float*>(grad_x.data_ptr());
    for (int i = 0; i < 4; ++i) std::cout << grad_data[i] << " ";
    std::cout << std::endl;
    std::cout << "Expected: [0, 0, 1, 1] (gradient flows only where x > 0)" << std::endl;
    
    bool correct = (grad_data[0] == 0.0f && grad_data[1] == 0.0f && 
                    grad_data[2] == 1.0f && grad_data[3] == 1.0f);
    std::cout << (correct ? "✓ PASS" : "✗ FAIL") << std::endl << std::endl;
}

void test_autograd_transpose() {
    std::cout << "=== Test 4: Transpose Gradient ===" << std::endl;
    
    auto allocator = std::make_shared<CpuMemoryAllocator>();
    auto backend = std::make_shared<CpuBackend>();
    GradientTape tape(allocator);
    
    // Create 2x3 input
    auto x = make_filled_tensor(0.0f, Shape{2, 3}, DType::FLOAT32, allocator, backend);
    auto* x_data = static_cast<float*>(x.data_ptr());
    for (int i = 0; i < 6; ++i) x_data[i] = static_cast<float>(i + 1);
    
    std::cout << "Input x (2x3):" << std::endl;
    print_tensor("", x);
    
    // Forward: f = sum(x)
    Program prog(tape);
    auto x_t = transpose_tape(x, prog, allocator, backend, tape);
    auto f = sum_tape(x_t, prog, allocator, backend, tape);
    
    prog.sync();
    
    float f_val = *static_cast<float*>(f.data_ptr());
    std::cout << "f = sum(x^T) = " << f_val << " (expected: 21.0)" << std::endl;
    
    // Backward
    tape.backward(f);
    auto grad_x = tape.gradient(x);
    
    std::cout << "df/dx:" << std::endl;
    print_tensor("", grad_x);
    std::cout << "Expected: all ones (sum gradient broadcasts)" << std::endl;
    
    bool correct = true;
    auto* grad_data = static_cast<float*>(grad_x.data_ptr());
    for (int i = 0; i < 6; ++i) {
        if (std::abs(grad_data[i] - 1.0f) > 1e-5) {
            correct = false;
            break;
        }
    }
    std::cout << (correct ? "✓ PASS" : "✗ FAIL") << std::endl << std::endl;
}

int main() {
    std::cout << "========================================" << std::endl;
    std::cout << "Phase 6: Autograd System Demo" << std::endl;
    std::cout << "========================================" << std::endl << std::endl;
    
    test_autograd_basic();
    test_autograd_chain();
    test_autograd_relu();
    test_autograd_transpose();
    
    std::cout << "========================================" << std::endl;
    std::cout << "All Phase 6 tests complete!" << std::endl;
    std::cout << "========================================" << std::endl;
    
    return 0;
}
