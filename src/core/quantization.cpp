#include "tekom/core/quantization.h"
#include <cmath>
#include <cstring>
#include <algorithm>
#include <numeric>

namespace tekom {

QuantizedTensor quantize_tensor(const Tensor& input, QuantScheme type,
                                std::shared_ptr<IMemoryAllocator> allocator) {
    auto* data = static_cast<const float*>(input.data_ptr());
    int64_t n = input.num_elements();
    QuantParams params;
    params.type = type;
    params.scale = 1.0f;
    params.zero_point = 0.0f;
    params.block_size = 32;

    switch (type) {
        case QuantScheme::BF16: {
            // BF16: truncate FP32 to BF16 (no rounding needed for most values)
            size_t nbytes = n * sizeof(uint16_t);
            auto buf = std::make_shared<Buffer>(
                allocator->allocate(nbytes), nbytes,
                allocator->get_device_id(), allocator);
            auto* out = static_cast<uint16_t*>(buf->data);
            for (int64_t i = 0; i < n; ++i) {
                uint32_t bits = 0;
                std::memcpy(&bits, &data[i], sizeof(float));
                // Truncate lower 16 bits
                out[i] = static_cast<uint16_t>(bits >> 16);
            }
            return {Tensor(input.shape(), DType::BFLOAT16, buf), params};
        }

        case QuantScheme::INT8: {
            // Per-tensor INT8 quantization
            float max_abs = 0;
            for (int64_t i = 0; i < n; ++i) {
                max_abs = std::max(max_abs, std::abs(data[i]));
            }
            float scale = max_abs / 127.0f;
            if (scale == 0.0f) scale = 1.0f;
            float zero_point = 0.0f;
            params.scale = scale;
            params.zero_point = zero_point;

            size_t nbytes = n * sizeof(int8_t);
            auto buf = std::make_shared<Buffer>(
                allocator->allocate(nbytes), nbytes,
                allocator->get_device_id(), allocator);
            auto* out = static_cast<int8_t*>(buf->data);
            for (int64_t i = 0; i < n; ++i) {
                out[i] = static_cast<int8_t>(std::round(data[i] / scale) + zero_point);
            }
            return {Tensor(input.shape(), DType::INT8, buf), params};
        }

        case QuantScheme::INT4: {
            // Block-wise INT4 quantization (block_size=32)
            int block_size = 32;
            int num_blocks = (n + block_size - 1) / block_size;
            float max_abs = 0;
            for (int64_t i = 0; i < n; ++i) {
                max_abs = std::max(max_abs, std::abs(data[i]));
            }
            float scale = max_abs / 7.0f;
            params.scale = scale;

            size_t nbytes = num_blocks * (block_size / 2 + 1); // 17 bytes per block: 1 scale + 16 data (2 elems/byte)
            auto buf = std::make_shared<Buffer>(
                allocator->allocate(nbytes), nbytes,
                allocator->get_device_id(), allocator);
            auto* out = static_cast<uint8_t*>(buf->data);
            // Zero the data region: a partial block's last byte may only get its low
            // nibble written, and the allocator does not zero memory.
            std::memset(out, 0, nbytes);

            for (int64_t b = 0; b < num_blocks; ++b) {
                float block_max = 0;
                int64_t start = b * block_size;
                int64_t end = std::min(start + block_size, n);
                for (int64_t i = start; i < end; ++i) {
                    block_max = std::max(block_max, std::abs(data[i]));
                }
                float block_scale = block_max / 7.0f;
                if (block_scale == 0.0f) block_scale = 1.0f;  // all-zero block: avoid div-by-zero
                // ponytail: 1-byte scale caps block_max at 7.0 (scale*255 must fit); fine for
                // normalized weights, silently wrong for larger ranges. Upgrade: f16 scale.
                out[b * 17] = static_cast<uint8_t>(block_scale * 255);

                for (int64_t i = start; i < end; ++i) {
                    int val = static_cast<int>(std::round(data[i] / block_scale));
                    val = std::clamp(val, -7, 7);
                    int idx = (i - start) / 2;
                    int offset = (i - start) % 2;
                    if (offset == 0) {
                        out[b * 17 + 1 + idx] = static_cast<uint8_t>(val & 0xF);
                    } else {
                        out[b * 17 + 1 + idx] |= static_cast<uint8_t>((val & 0xF) << 4);
                    }
                }
            }

            return {Tensor(input.shape(), DType::INT4, buf), params};
        }

        default:
            throw std::runtime_error("Unsupported quantization type");
    }
}

Tensor dequantize_tensor(const QuantizedTensor& input, QuantScheme type,
                         std::shared_ptr<IMemoryAllocator> allocator) {
    auto* data = static_cast<const uint8_t*>(input.tensor.data_ptr());
    int64_t n = input.tensor.num_elements();

    switch (type) {
        case QuantScheme::BF16: {
            size_t nbytes = n * sizeof(float);
            auto buf = std::make_shared<Buffer>(
                allocator->allocate(nbytes), nbytes,
                allocator->get_device_id(), allocator);
            auto* out = static_cast<float*>(buf->data);
            auto* in = reinterpret_cast<const uint16_t*>(data);
            for (int64_t i = 0; i < n; ++i) {
                uint32_t bits = static_cast<uint32_t>(in[i]) << 16;
                std::memcpy(&out[i], &bits, sizeof(float));
            }
            return Tensor(input.tensor.shape(), DType::FLOAT32, buf);
        }

        case QuantScheme::INT8: {
            // Use actual scale/zero_point from quantization
            float scale = input.params.scale;
            float zero_point = input.params.zero_point;

            size_t nbytes = n * sizeof(float);
            auto buf = std::make_shared<Buffer>(
                allocator->allocate(nbytes), nbytes,
                allocator->get_device_id(), allocator);
            auto* out = static_cast<float*>(buf->data);
            auto* in = reinterpret_cast<const int8_t*>(data);
            for (int64_t i = 0; i < n; ++i) {
                out[i] = (in[i] - zero_point) * scale;
            }
            return Tensor(input.tensor.shape(), DType::FLOAT32, buf);
        }

        case QuantScheme::INT4: {
            // Block-wise dequantization
            int block_size = 32;
            int num_blocks = (n + block_size - 1) / block_size;

            size_t nbytes = n * sizeof(float);
            auto buf = std::make_shared<Buffer>(
                allocator->allocate(nbytes), nbytes,
                allocator->get_device_id(), allocator);
            auto* out = static_cast<float*>(buf->data);

            for (int64_t b = 0; b < num_blocks; ++b) {
                float block_scale = data[b * 17] / 255.0f;
                int64_t start = b * block_size;
                int64_t end = std::min(start + block_size, n);
                for (int64_t i = start; i < end; ++i) {
                    int idx = (i - start) / 2;
                    int offset = (i - start) % 2;
                    int8_t val;
                    if (offset == 0) {
                        val = static_cast<int8_t>(data[b * 17 + 1 + idx] & 0x0F);
                        if (val & 0x08) val |= 0xF0; // Sign extend
                    } else {
                        val = static_cast<int8_t>((data[b * 17 + 1 + idx] >> 4) & 0x0F);
                        if (val & 0x08) val |= 0xF0; // Sign extend
                    }
                    out[i] = val * block_scale;
                }
            }
            return Tensor(input.tensor.shape(), DType::FLOAT32, buf);
        }

        default:
            throw std::runtime_error("Unsupported quantization type");
    }
}

QuantParams get_quant_params(const Tensor& tensor) {
    QuantParams params;
    switch (tensor.dtype()) {
        case DType::FLOAT32: params.type = QuantScheme::NONE; break;
        case DType::BFLOAT16: params.type = QuantScheme::BF16; break;
        case DType::INT8: params.type = QuantScheme::INT8; break;
        case DType::INT4: params.type = QuantScheme::INT4; break;
        default: params.type = QuantScheme::NONE; break;
    }
    params.scale = 1.0f;
    params.zero_point = 0.0f;
    params.block_size = 32;
    return params;
}

} // namespace tekom
