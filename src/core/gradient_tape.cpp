#include "mlx_engine/core/gradient_tape.h"
#include <cstring>

namespace mlx_engine {

GradientTape::GradientTape(std::shared_ptr<IMemoryAllocator> allocator)
    : allocator_(std::move(allocator)) {}

BufferPtr GradientTape::alloc_grad(Shape shape, DType dtype) {
    size_t nbytes = shape.size() * dtype_byte_size(dtype);
    auto buf = std::make_shared<Buffer>(
        allocator_->allocate(nbytes), nbytes,
        allocator_->get_device_id(), allocator_);
    std::memset(buf->data, 0, nbytes);
    return buf;
}

// ── Record ────────────────────────────────────────────────────────

void GradientTape::record_add(const Tensor& a, const Tensor& b, const Tensor& out) {
    TapeEntry e{
        TapeEntry::Kind::ADD,
        static_cast<const void*>(a.data_ptr()),
        static_cast<const void*>(b.data_ptr()),
        static_cast<const void*>(out.data_ptr()),
        a.shape(), b.shape(),
        {}, {},
        a.num_elements()
    };
    entries_.push_back(std::move(e));
}

void GradientTape::record_mul(const Tensor& a, const Tensor& b, const Tensor& out) {
    TapeEntry e{
        TapeEntry::Kind::MUL,
        static_cast<const void*>(a.data_ptr()),
        static_cast<const void*>(b.data_ptr()),
        static_cast<const void*>(out.data_ptr()),
        a.shape(), b.shape(),
        {}, {},  // snap0/snap1 deferred to snapshot_mul_inputs()
        a.num_elements()
    };
    entries_.push_back(std::move(e));
}

void GradientTape::record_fill(float /*value*/, const Tensor& out) {
    TapeEntry e{
        TapeEntry::Kind::FILL,
        nullptr, nullptr,
        static_cast<const void*>(out.data_ptr()),
        {}, {},
        {}, {},
        out.num_elements()
    };
    entries_.push_back(std::move(e));
}

void GradientTape::record_matmul(const Tensor& a, const Tensor& b, const Tensor& out) {
    TapeEntry e{
        TapeEntry::Kind::MATMUL,
        static_cast<const void*>(a.data_ptr()),
        static_cast<const void*>(b.data_ptr()),
        static_cast<const void*>(out.data_ptr()),
        a.shape(), b.shape(),
        {}, {},
        out.num_elements()
    };
    entries_.push_back(std::move(e));
}

void GradientTape::record_sum(const Tensor& input, const Tensor& out) {
    TapeEntry e{
        TapeEntry::Kind::SUM,
        static_cast<const void*>(input.data_ptr()),
        nullptr,
        static_cast<const void*>(out.data_ptr()),
        input.shape(), {},
        {}, {},
        input.num_elements()
    };
    entries_.push_back(std::move(e));
}

void GradientTape::record_relu(const Tensor& input, const Tensor& out) {
    TapeEntry e{
        TapeEntry::Kind::RELU,
        static_cast<const void*>(input.data_ptr()),
        nullptr,
        static_cast<const void*>(out.data_ptr()),
        input.shape(), {},
        {}, {},
        input.num_elements()
    };
    entries_.push_back(std::move(e));
}

void GradientTape::record_transpose(const Tensor& input, const Tensor& out) {
    TapeEntry e{
        TapeEntry::Kind::TRANSPOSE,
        static_cast<const void*>(input.data_ptr()),
        nullptr,
        static_cast<const void*>(out.data_ptr()),
        input.shape(), {},
        {}, {},
        input.num_elements()
    };
    entries_.push_back(std::move(e));
}

void GradientTape::record_negate(const Tensor& input, const Tensor& out) {
    TapeEntry e{
        TapeEntry::Kind::NEGATE,
        static_cast<const void*>(input.data_ptr()),
        nullptr,
        static_cast<const void*>(out.data_ptr()),
        input.shape(), {},
        {}, {},
        input.num_elements()
    };
    entries_.push_back(std::move(e));
}

// ── Snapshot inputs AFTER forward pass ────────────────────────────

void GradientTape::snapshot_mul_inputs() {
    for (auto& e : entries_) {
        if (e.kind == TapeEntry::Kind::MUL && !e.snap0) {
            size_t n0 = e.shape0.size() * sizeof(float);
            size_t n1 = e.shape1.size() * sizeof(float);
            auto snap0 = std::make_shared<Buffer>(
                allocator_->allocate(n0), n0,
                allocator_->get_device_id(), allocator_);
            auto snap1 = std::make_shared<Buffer>(
                allocator_->allocate(n1), n1,
                allocator_->get_device_id(), allocator_);
            std::memcpy(snap0->data, e.input0, n0);
            std::memcpy(snap1->data, e.input1, n1);
            e.snap0 = std::move(snap0);
            e.snap1 = std::move(snap1);
        }
    }
}

// ── Backward ──────────────────────────────────────────────────────

void GradientTape::backward(const Tensor& output) {
    // Automatically snapshot mul inputs before backward pass
    snapshot_mul_inputs();

    auto* out_ptr = static_cast<const void*>(output.data_ptr());
    auto grad_buf = alloc_grad(output.shape(), output.dtype());
    auto* grad_data = static_cast<float*>(grad_buf->data);
    for (int64_t i = 0; i < output.num_elements(); ++i) grad_data[i] = 1.0f;
    grad_store_[out_ptr] = grad_buf;

    for (auto it = entries_.rbegin(); it != entries_.rend(); ++it) {
        auto g_it = grad_store_.find(it->output0);
        if (g_it == grad_store_.end()) continue;

        auto* dout = static_cast<float*>(g_it->second->data);

        switch (it->kind) {
            case TapeEntry::Kind::ADD: {
                auto* a_ptr = it->input0;
                auto* b_ptr = it->input1;
                auto& ga = grad_store_[a_ptr];
                if (!ga) ga = alloc_grad(it->shape0, DType::FLOAT32);
                auto* da = static_cast<float*>(ga->data);
                for (int64_t i = 0; i < it->nelem; ++i) da[i] += dout[i];

                auto& gb = grad_store_[b_ptr];
                if (!gb) gb = alloc_grad(it->shape1, DType::FLOAT32);
                auto* db = static_cast<float*>(gb->data);
                for (int64_t i = 0; i < it->nelem; ++i) db[i] += dout[i];
                break;
            }
            case TapeEntry::Kind::MUL: {
                auto* a_snap = static_cast<const float*>(it->snap0->data);
                auto* b_snap = static_cast<const float*>(it->snap1->data);

                auto* a_ptr = it->input0;
                auto* b_ptr = it->input1;

                auto& da = grad_store_[a_ptr];
                if (!da) da = alloc_grad(it->shape0, DType::FLOAT32);
                auto* da_data = static_cast<float*>(da->data);
                for (int64_t i = 0; i < it->nelem; ++i) da_data[i] += b_snap[i] * dout[i];

                auto& db = grad_store_[b_ptr];
                if (!db) db = alloc_grad(it->shape1, DType::FLOAT32);
                auto* db_data = static_cast<float*>(db->data);
                for (int64_t i = 0; i < it->nelem; ++i) db_data[i] += a_snap[i] * dout[i];
                break;
            }
            case TapeEntry::Kind::FILL: {
                break;
            }
            case TapeEntry::Kind::MATMUL: {
                auto* a_data = static_cast<const float*>(it->input0);
                auto* b_data = static_cast<const float*>(it->input1);

                auto a_shape = it->shape0.dims;
                auto b_shape = it->shape1.dims;
                int64_t M = a_shape[a_shape.size() - 2];
                int64_t K = a_shape[a_shape.size() - 1];
                int64_t N = b_shape[b_shape.size() - 1];

                auto* a_ptr = it->input0;
                auto& da = grad_store_[a_ptr];
                if (!da) da = alloc_grad(it->shape0, DType::FLOAT32);
                auto* da_data = static_cast<float*>(da->data);
                std::memset(da_data, 0, M * K * sizeof(float));
                for (int64_t i = 0; i < M; ++i)
                    for (int64_t k = 0; k < K; ++k)
                        for (int64_t j = 0; j < N; ++j)
                            da_data[i * K + k] += dout[i * N + j] * b_data[k * N + j];

                auto* b_ptr = it->input1;
                auto& db = grad_store_[b_ptr];
                if (!db) db = alloc_grad(it->shape1, DType::FLOAT32);
                auto* db_data = static_cast<float*>(db->data);
                std::memset(db_data, 0, K * N * sizeof(float));
                for (int64_t k = 0; k < K; ++k)
                    for (int64_t j = 0; j < N; ++j)
                        for (int64_t i = 0; i < M; ++i)
                            db_data[k * N + j] += a_data[i * K + k] * dout[i * N + j];
                break;
            }
            case TapeEntry::Kind::SUM: {
                // Sum gradient: broadcast scalar gradient to input shape
                auto* a_ptr = it->input0;
                auto& da = grad_store_[a_ptr];
                if (!da) da = alloc_grad(it->shape0, DType::FLOAT32);
                auto* da_data = static_cast<float*>(da->data);
                for (int64_t i = 0; i < it->nelem; ++i) da_data[i] = dout[0];
                break;
            }
            case TapeEntry::Kind::RELU: {
                // ReLU gradient: dout if input > 0, else 0
                auto* a_data = static_cast<const float*>(it->input0);
                auto* a_ptr = it->input0;
                auto& da = grad_store_[a_ptr];
                if (!da) da = alloc_grad(it->shape0, DType::FLOAT32);
                auto* da_data = static_cast<float*>(da->data);
                for (int64_t i = 0; i < it->nelem; ++i) {
                    da_data[i] = a_data[i] > 0.0f ? dout[i] : 0.0f;
                }
                break;
            }
            case TapeEntry::Kind::TRANSPOSE: {
                // Transpose gradient: transpose the gradient
                auto* a_ptr = it->input0;
                auto& da = grad_store_[a_ptr];
                if (!da) da = alloc_grad(it->shape0, DType::FLOAT32);
                auto* da_data = static_cast<float*>(da->data);
                auto shape = it->shape0.dims;
                int64_t M = shape[shape.size() - 2];
                int64_t N = shape[shape.size() - 1];
                for (int64_t i = 0; i < M; ++i)
                    for (int64_t j = 0; j < N; ++j)
                        da_data[i * N + j] = dout[j * M + i];
                break;
            }
            case TapeEntry::Kind::NEGATE: {
                // Negate gradient: -dout
                auto* a_ptr = it->input0;
                auto& da = grad_store_[a_ptr];
                if (!da) da = alloc_grad(it->shape0, DType::FLOAT32);
                auto* da_data = static_cast<float*>(da->data);
                for (int64_t i = 0; i < it->nelem; ++i) da_data[i] = -dout[i];
                break;
            }
        }
    }
}

Tensor GradientTape::gradient(const Tensor& original) {
    auto* ptr = static_cast<const void*>(original.data_ptr());
    auto it = grad_store_.find(ptr);
    if (it != grad_store_.end() && it->second) {
        return Tensor(original.shape(), original.dtype(), it->second);
    }
    auto buf = alloc_grad(original.shape(), original.dtype());
    return Tensor(original.shape(), original.dtype(), buf);
}

void GradientTape::clear() {
    entries_.clear();
    grad_store_.clear();
}

} // namespace mlx_engine
