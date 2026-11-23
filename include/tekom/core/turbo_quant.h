#pragma once
#include <cstdint>

namespace tekom {

// TurboQuant codebook KV-cache codec (Q6). NOT a scalar quant: each head_dim
// row (one kv_head's K or V vector, length d — must be a power of two) is
// stored as a per-row f16 scale plus b-bit codebook indices over the
// Hadamard-rotated, norm-normalized row.
//
//   encode:  s  = ||x||_2          (stored as f16)
//            u  = x / s            (unit vector; all-zero row stores s=0)
//            y  = FWHT_d(u)        (unnormalized Walsh-Hadamard; y_i ~ N(0,1))
//            i_k = argmin_c |y_k - C_c|   (C = fixed N(0,1) Lloyd-Max codebook)
//   decode:  yhat_k = C[i_k];   uhat = FWHT_d(yhat)/d;   xhat = s * uhat
//
// The rotation is a deterministic, seed-free Walsh-Hadamard and the codebook is
// the Lloyd-Max optimum for a standard normal — both are fixed mathematical
// constants, so there is no per-dataset calibration. The KV cache view is the
// only caller; the scalar-quant helpers in quant_block.{h,cpp} throw for TURBO.
//
// Row layout: [uint16 scale][ (b*d + 7)/8 packed indices ]  =  2 + ceil(b*d/8) bytes.

int turbo_bits();            // codebook width b (currently 3)
int turbo_num_centroids();   // 2^b codebook entries (currently 8)

// Bytes needed to store one encoded row of length d (d must be a power of two).
int turbo_row_bytes(int d);

// The 2^b sorted Lloyd-Max centroids of N(0,1) (computed once, no calibration).
const float* turbo_codebook();

// Encode d floats (d a power of two) into a row of turbo_row_bytes(d) bytes.
void turbo_encode(const float* x, int d, uint8_t* row);

// Decode a row produced by turbo_encode back into d floats.
void turbo_decode(const uint8_t* row, int d, float* x);

}  // namespace tekom
