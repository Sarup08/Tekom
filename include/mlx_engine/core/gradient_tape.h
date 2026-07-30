#pragma once
#include <memory>
#include <vector>
#include <map>
#include "mlx_engine/core/tensor.h"
#include "mlx_engine/core/memory.h"

namespace mlx_engine {

class GradientTape {
public:
    explicit GradientTape(std::shared_ptr<IMemoryAllocator> allocator);
    virtual ~GradientTape() = default;

    void record_add(const Tensor& a, const Tensor& b, const Tensor& out);
    void record_mul(const Tensor& a, const Tensor& b, const Tensor& out);
    void record_fill(float value, const Tensor& out);
    void record_matmul(const Tensor& a, const Tensor& b, const Tensor& out);
    void record_sum(const Tensor& input, const Tensor& out);
    void record_relu(const Tensor& input, const Tensor& out);
    void record_transpose(const Tensor& input, const Tensor& out);
    void record_negate(const Tensor& input, const Tensor& out);

    /**
     * @brief Snapshot inputs for all mul ops (must be called AFTER forward pass).
     *
     * Mul backward needs original input values. We defer snapshotting until
     * after the forward pass so inputs contain valid data.
     */
    void snapshot_mul_inputs();

    void backward(const Tensor& output);
    Tensor gradient(const Tensor& original);
    void clear();

private:
    std::shared_ptr<IMemoryAllocator> allocator_;
    std::map<const void*, BufferPtr> grad_store_;

    struct TapeEntry {
        enum class Kind : uint8_t { ADD, MUL, FILL, MATMUL, SUM, RELU, TRANSPOSE, NEGATE };
        Kind kind;
        const void* input0 = nullptr;
        const void* input1 = nullptr;
        const void* output0 = nullptr;
        Shape shape0, shape1;
        BufferPtr snap0, snap1;  // Populated by snapshot_mul_inputs()
        int64_t nelem = 0;
    };
    std::vector<TapeEntry> entries_;

    BufferPtr alloc_grad(Shape shape, DType dtype);
};

} // namespace mlx_engine
