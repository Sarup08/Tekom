#pragma once
#include <iostream>
#include "mlx_engine/core/memory.h"
#include "mlx_engine/core/types.h"

namespace mlx_engine {

/**
 * @brief The core Tensor object — an immutable handle to data.
 *
 * Design choices:
 * 1. IMMUTABLE: Once created, a Tensor's shape/dtype/buffer never change.
 *    Operations return NEW tensors. This enables lazy graph construction
 *    and thread safety without locks.
 *
 * 2. ZERO-COPY VIEWS: The `offset_` field lets us create slices/views
 *    pointing into the same buffer without copying data.
 *
 * 3. SHARED OWNERSHIP: Multiple tensors can share a Buffer via shared_ptr.
 *    Memory frees automatically when all references drop to zero.
 */
class Tensor {
private:
    Shape shape_;           // Dimensions [H, W, C]
    DType dtype_;           // Element type
    BufferPtr buffer_;      // Smart pointer to actual data
    size_t offset_ = 0;     // Byte offset for views/slices

public:
    /**
     * @brief Construct a Tensor from existing memory.
     */
    Tensor(Shape shape, DType dtype, BufferPtr buffer, size_t offset = 0)
        : shape_(std::move(shape)),
          dtype_(dtype),
          buffer_(std::move(buffer)),
          offset_(offset)
    {
        if (!buffer_) {
            throw std::runtime_error("Cannot create Tensor with null buffer");
        }
    }

    // Default constructor for use in std::map
    Tensor() : dtype_(DType::FLOAT32), offset_(0) {}

    // ── Getters ──────────────────────────────────────────────────
    const Shape& shape() const { return shape_; }
    DType dtype() const { return dtype_; }

    /**
     * @brief Raw pointer to data (for backend kernels).
     * Accounts for offset in views/slices.
     */
    void* data_ptr() {
        if (!buffer_) return nullptr;
        return static_cast<char*>(buffer_->data) + offset_;
    }

    const void* data_ptr() const {
        if (!buffer_) return nullptr;
        return static_cast<const char*>(buffer_->data) + offset_;
    }

    /**
     * @brief Device ID where this tensor resides.
     */
    std::string device_id() const {
        return buffer_ ? buffer_->device_id : "none";
    }

    /**
     * @brief Physical device type where this tensor's data resides.
     */
    DeviceType device_type() const {
        return buffer_ ? buffer_->device_type : DeviceType::UNKNOWN;
    }

    /**
     * @brief Current residency state of this tensor.
     */
    ResidencyState residency() const {
        return buffer_ ? buffer_->residency : ResidencyState::UNKNOWN;
    }

    /**
     * @brief Whether this tensor uses host-pinned (page-locked) memory.
     */
    bool is_pinned() const {
        return buffer_ ? buffer_->is_pinned : false;
    }

    /**
     * @brief Whether this tensor is a scratch buffer managed by MemoryPlanner.
     */
    bool is_scratch() const {
        return buffer_ ? buffer_->is_scratch : false;
    }

    /**
     * @brief Whether this tensor is a staging buffer for async transfers.
     */
    bool is_staging() const {
        return buffer_ ? buffer_->is_staging : false;
    }

    /**
     * @brief Total number of elements.
     */
    int64_t num_elements() const {
        return shape_.size();
    }

    /**
     * @brief Total memory footprint in bytes.
     */
    size_t nbytes() const {
        return num_elements() * dtype_byte_size(dtype_);
    }

    /**
     * @brief Debug: print tensor metadata.
     */
    void print_info() const {
        std::cout << "[Tensor] Shape: [";
        for (size_t i = 0; i < shape_.dims.size(); ++i) {
            std::cout << shape_.dims[i];
            if (i < shape_.dims.size() - 1) std::cout << ", ";
        }
        std::cout << "] | DType: " << dtype_to_string(dtype_)
                  << " | Device: " << device_id()
                  << " | Elements: " << num_elements()
                  << std::endl;
    }
};

} // namespace mlx_engine
