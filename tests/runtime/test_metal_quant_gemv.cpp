// Coverage:
//   Metal raw-A GEMV kernels (Q8_0, Q4_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K,
//   Q4_1, Q5_0, Q5_1, Q8_1) + the dispatch_gemv type switch (FP32 -> matmul,
//   FP8_E5M2 -> dedicated kernel, FP8_E4M3 -> dequant+matmul fallback,
//   undecodable type -> throw, caps.gemv advertised) compared against the
//   CPU dequant_element reference with a float tolerance.
//
// Why this exists: the golden test locks byte-exact dequant, and
// test_quant_gemv_kernel locks CPU GEMV bit-identity, but neither catches a
// scale-hoisting or layout bug in the METAL kernels. This test feeds
// deterministic raw bytes of each real GGUF layout through
// MetalBackend::dispatch_gemv and checks the result against a reference that
// calls dequant_element per element (the single source of truth), with a
// float tolerance instead of bit-exactness.
//
// Run: ctest --output-on-failure -R runtime_metal_quant_gemv
#include "tekom/test/test_common.h"

#ifdef HAVE_METAL
#include "tekom/backend/metal/metal_backend.h"
#endif
#include "tekom/core/quant_block.h"
#include "tekom/core/types.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

using namespace tekom;
using namespace tekom::test;

// ── Deterministic data (same splitmix-style pattern as test_quant_gemv_kernel) ──
static uint64_t rng_state = 0x9E3779B97F4A7C15ull;
static uint32_t rng() {
    rng_state ^= rng_state >> 12;
    rng_state ^= rng_state << 25;
    rng_state ^= rng_state >> 27;
    return static_cast<uint32_t>(rng_state);
}

// float -> f16 (truncate the 13 dropped mantissa bits; test scales are
// normal-range, and the reference decodes the same bits, so truncation is
// harmless — it just makes the scale a slightly coarser value).
static uint16_t float_to_f16(float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, 4);
    uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000);
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFF) - 127 + 15;
    if (exp <= 0) return sign;               // test scales never underflow
    if (exp >= 31) return sign | 0x7C00;     // inf; test scales never overflow
    return sign | static_cast<uint16_t>((exp << 10) | ((bits >> 13) & 0x3FF));
}

static void put_f16(std::vector<uint8_t>& buf, size_t off, float v) {
    uint16_t h = float_to_f16(v);
    buf[off] = static_cast<uint8_t>(h & 0xFF);
    buf[off + 1] = static_cast<uint8_t>(h >> 8);
}

// Deterministic x vector: bounded values so GEMV sums stay O(1..10).
static std::vector<float> make_x(int n_cols) {
    std::vector<float> x(static_cast<size_t>(n_cols));
    for (int i = 0; i < n_cols; ++i) {
        x[static_cast<size_t>(i)] = (static_cast<float>(i * 37 % 23) - 11.0f) * 0.05f;
    }
    return x;
}

// Q8_0: {f16 d; i8 qs[32]} 34 B / 32 elems.
static std::vector<uint8_t> make_q8_0(int n_rows, int n_cols) {
    const int blocks = (n_cols + 31) / 32;
    std::vector<uint8_t> buf(static_cast<size_t>(n_rows) * blocks * 34);
    for (int r = 0; r < n_rows; ++r) {
        for (int b = 0; b < blocks; ++b) {
            uint8_t* blk = buf.data() + (static_cast<size_t>(r) * blocks + b) * 34;
            put_f16(buf, (static_cast<size_t>(r) * blocks + b) * 34,
                    0.1f + 0.25f * static_cast<float>((r + b) % 4) *
                        (((r * b) % 2) ? -1.0f : 1.0f));
            for (int i = 0; i < 32; ++i) {
                blk[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(rng() % 25 - 12));
            }
        }
    }
    return buf;
}

// Q4_0: {f16 d; u8 qs[16]} 18 B / 32 elems; byte i holds elem i (low) and
// elem i+16 (high).
static std::vector<uint8_t> make_q4_0(int n_rows, int n_cols) {
    const int blocks = (n_cols + 31) / 32;
    std::vector<uint8_t> buf(static_cast<size_t>(n_rows) * blocks * 18);
    for (int r = 0; r < n_rows; ++r) {
        for (int b = 0; b < blocks; ++b) {
            size_t base = (static_cast<size_t>(r) * blocks + b) * 18;
            put_f16(buf, base, 0.2f + 0.1f * static_cast<float>((r * 3 + b) % 5));
            for (int i = 0; i < 16; ++i) {
                uint8_t byte = static_cast<uint8_t>(rng() % 16) |
                               (static_cast<uint8_t>(rng() % 16) << 4);
                buf[base + 2 + i] = byte;
            }
        }
    }
    return buf;
}

// Q4_1: {f16 d; f16 m; u8 qs[16]} 20 B / 32 elems (fallback path: can_dequant
// but no dedicated Metal kernel).
static std::vector<uint8_t> make_q4_1(int n_rows, int n_cols) {
    const int blocks = (n_cols + 31) / 32;
    std::vector<uint8_t> buf(static_cast<size_t>(n_rows) * blocks * 20);
    for (int r = 0; r < n_rows; ++r) {
        for (int b = 0; b < blocks; ++b) {
            size_t base = (static_cast<size_t>(r) * blocks + b) * 20;
            put_f16(buf, base, 0.1f + 0.1f * static_cast<float>((r + b) % 3));
            put_f16(buf, base + 2, -0.3f + 0.1f * static_cast<float>((r * b) % 4));
            for (int i = 0; i < 16; ++i) {
                buf[base + 4 + i] = static_cast<uint8_t>(rng() % 16) |
                                    (static_cast<uint8_t>(rng() % 16) << 4);
            }
        }
    }
    return buf;
}

// Q2_K: {u8 scales[16]; u8 qs[64]; f16 d, dmin} 84 B / 256 elems. Each scale
// byte carries a 4-bit scale (low) + 4-bit min (high); qs holds 2-bit values.
static std::vector<uint8_t> make_q2_k(int n_rows, int n_cols) {
    const int blocks = (n_cols + 255) / 256;
    std::vector<uint8_t> buf(static_cast<size_t>(n_rows) * blocks * 84);
    for (int r = 0; r < n_rows; ++r) {
        for (int b = 0; b < blocks; ++b) {
            size_t base = (static_cast<size_t>(r) * blocks + b) * 84;
            for (int i = 0; i < 16; ++i) buf[base + i] = static_cast<uint8_t>(rng());
            for (int i = 0; i < 64; ++i) buf[base + 16 + i] = static_cast<uint8_t>(rng());
            put_f16(buf, base + 80, 0.1f + 0.1f * static_cast<float>((r + b) % 3));
            put_f16(buf, base + 82, -0.2f + 0.1f * static_cast<float>((r * b) % 4));
        }
    }
    return buf;
}

// Q3_K: {u8 hmask[32]; u8 qs[64]; u8 scales[12]; f16 d} 110 B / 256 elems. The
// 12 scale bytes unpack to 16 six-bit scales; qs (2-bit) + hmask (1-bit) form
// the 3-bit value.
static std::vector<uint8_t> make_q3_k(int n_rows, int n_cols) {
    const int blocks = (n_cols + 255) / 256;
    std::vector<uint8_t> buf(static_cast<size_t>(n_rows) * blocks * 110);
    for (int r = 0; r < n_rows; ++r) {
        for (int b = 0; b < blocks; ++b) {
            size_t base = (static_cast<size_t>(r) * blocks + b) * 110;
            for (int i = 0; i < 32; ++i) buf[base + i] = static_cast<uint8_t>(rng());
            for (int i = 0; i < 64; ++i) buf[base + 32 + i] = static_cast<uint8_t>(rng());
            for (int i = 0; i < 12; ++i) buf[base + 96 + i] = static_cast<uint8_t>(rng());
            put_f16(buf, base + 108, 0.1f + 0.1f * static_cast<float>((r + b) % 3));
        }
    }
    return buf;
}

// Q4_K: {f16 d, dmin; u8 scales[12]; u8 qs[128]} 144 B / 256 elems.
// scales hold 8 six-bit (scale,min) pairs; values stay O(1..10) so the
// f16 scales + random data keep GEMV sums bounded.
static std::vector<uint8_t> make_q4_k(int n_rows, int n_cols) {
    const int blocks = (n_cols + 255) / 256;
    std::vector<uint8_t> buf(static_cast<size_t>(n_rows) * blocks * 144);
    for (int r = 0; r < n_rows; ++r) {
        for (int b = 0; b < blocks; ++b) {
            size_t base = (static_cast<size_t>(r) * blocks + b) * 144;
            put_f16(buf, base, 0.1f + 0.1f * static_cast<float>((r + b) % 3));
            put_f16(buf, base + 2, -0.2f + 0.1f * static_cast<float>((r * b) % 4));
            for (int i = 0; i < 12; ++i) buf[base + 4 + i] = static_cast<uint8_t>(rng() % 64);
            for (int i = 0; i < 128; ++i) {
                buf[base + 16 + i] = static_cast<uint8_t>(rng() % 16) |
                                     (static_cast<uint8_t>(rng() % 16) << 4);
            }
        }
    }
    return buf;
}

// Q5_K: {f16 d, dmin; u8 scales[12]; u8 qh[32]; u8 qs[128]} 176 B / 256 elems.
static std::vector<uint8_t> make_q5_k(int n_rows, int n_cols) {
    const int blocks = (n_cols + 255) / 256;
    std::vector<uint8_t> buf(static_cast<size_t>(n_rows) * blocks * 176);
    for (int r = 0; r < n_rows; ++r) {
        for (int b = 0; b < blocks; ++b) {
            size_t base = (static_cast<size_t>(r) * blocks + b) * 176;
            put_f16(buf, base, 0.1f + 0.1f * static_cast<float>((r + b) % 3));
            put_f16(buf, base + 2, -0.2f + 0.1f * static_cast<float>((r * b) % 4));
            for (int i = 0; i < 12; ++i) buf[base + 4 + i] = static_cast<uint8_t>(rng() % 64);
            for (int i = 0; i < 32; ++i) buf[base + 16 + i] = static_cast<uint8_t>(rng());
            for (int i = 0; i < 128; ++i) {
                buf[base + 48 + i] = static_cast<uint8_t>(rng() % 16) |
                                     (static_cast<uint8_t>(rng() % 16) << 4);
            }
        }
    }
    return buf;
}

// Q6_K: {u8 ql[128]; u8 qh[64]; i8 scales[16]; f16 d} 210 B / 256 elems.
static std::vector<uint8_t> make_q6_k(int n_rows, int n_cols) {
    const int blocks = (n_cols + 255) / 256;
    std::vector<uint8_t> buf(static_cast<size_t>(n_rows) * blocks * 210);
    for (int r = 0; r < n_rows; ++r) {
        for (int b = 0; b < blocks; ++b) {
            size_t base = (static_cast<size_t>(r) * blocks + b) * 210;
            for (int i = 0; i < 128; ++i) buf[base + i] = static_cast<uint8_t>(rng());
            for (int i = 0; i < 64; ++i) buf[base + 128 + i] = static_cast<uint8_t>(rng() & 3);
            for (int i = 0; i < 16; ++i) buf[base + 192 + i] = static_cast<uint8_t>(static_cast<int8_t>(rng() % 65 - 32));
            put_f16(buf, base + 208, 0.1f + 0.1f * static_cast<float>((r + b) % 3));
        }
    }
    return buf;
}

// Q8_K: {f32 d; i8 qs[256]; i16 bsums[16]} 292 B / 256 elems. d is a normal
// f32 so as_float stays on the fast path (no inf/nan/inf-adjacent values).
static std::vector<uint8_t> make_q8_k(int n_rows, int n_cols) {
    const int blocks = (n_cols + 255) / 256;
    std::vector<uint8_t> buf(static_cast<size_t>(n_rows) * blocks * 292);
    for (int r = 0; r < n_rows; ++r) {
        for (int b = 0; b < blocks; ++b) {
            size_t base = (static_cast<size_t>(r) * blocks + b) * 292;
            float d = 0.1f + 0.1f * static_cast<float>((r + b) % 3);
            uint32_t dbits;
            std::memcpy(&dbits, &d, 4);
            for (int i = 0; i < 4; ++i) buf[base + i] = static_cast<uint8_t>(dbits >> (8 * i));
            for (int i = 0; i < 256; ++i) buf[base + 4 + i] = static_cast<uint8_t>(static_cast<int8_t>(rng() % 65 - 32));
            for (int i = 0; i < 16; ++i) {  // bsums: not used by GEMV, keep finite
                int16_t s = static_cast<int16_t>(rng() % 201 - 100);
                buf[base + 260 + 2 * i] = static_cast<uint8_t>(s & 0xFF);
                buf[base + 261 + 2 * i] = static_cast<uint8_t>(s >> 8);
            }
        }
    }
    return buf;
}

// Q4_1 is already built above (make_q4_1). Phase 4 adds Q5_0/Q5_1/Q8_1.

// Q5_0: {f16 d; u32 qh; u8 qs[16]} 22 B / 32 elems (5-bit, qh high bits).
static std::vector<uint8_t> make_q5_0(int n_rows, int n_cols) {
    const int blocks = (n_cols + 31) / 32;
    std::vector<uint8_t> buf(static_cast<size_t>(n_rows) * blocks * 22);
    for (int r = 0; r < n_rows; ++r) {
        for (int b = 0; b < blocks; ++b) {
            size_t base = (static_cast<size_t>(r) * blocks + b) * 22;
            put_f16(buf, base, 0.1f + 0.1f * static_cast<float>((r + b) % 3));
            for (int i = 0; i < 4; ++i) buf[base + 2 + i] = static_cast<uint8_t>(rng());  // qh
            for (int i = 0; i < 16; ++i) {
                buf[base + 6 + i] = static_cast<uint8_t>(rng() % 16) |
                                    (static_cast<uint8_t>(rng() % 16) << 4);
            }
        }
    }
    return buf;
}

// Q5_1: {f16 d; f16 m; u32 qh; u8 qs[16]} 24 B / 32 elems (5-bit + min).
static std::vector<uint8_t> make_q5_1(int n_rows, int n_cols) {
    const int blocks = (n_cols + 31) / 32;
    std::vector<uint8_t> buf(static_cast<size_t>(n_rows) * blocks * 24);
    for (int r = 0; r < n_rows; ++r) {
        for (int b = 0; b < blocks; ++b) {
            size_t base = (static_cast<size_t>(r) * blocks + b) * 24;
            put_f16(buf, base, 0.1f + 0.1f * static_cast<float>((r + b) % 3));
            put_f16(buf, base + 2, -0.3f + 0.1f * static_cast<float>((r * b) % 4));
            for (int i = 0; i < 4; ++i) buf[base + 4 + i] = static_cast<uint8_t>(rng());  // qh
            for (int i = 0; i < 16; ++i) {
                buf[base + 8 + i] = static_cast<uint8_t>(rng() % 16) |
                                    (static_cast<uint8_t>(rng() % 16) << 4);
            }
        }
    }
    return buf;
}

// Q8_1: {f16 d; f16 s; i8 qs[32]} 36 B / 32 elems (s = precomputed sum, unused).
static std::vector<uint8_t> make_q8_1(int n_rows, int n_cols) {
    const int blocks = (n_cols + 31) / 32;
    std::vector<uint8_t> buf(static_cast<size_t>(n_rows) * blocks * 36);
    for (int r = 0; r < n_rows; ++r) {
        for (int b = 0; b < blocks; ++b) {
            size_t base = (static_cast<size_t>(r) * blocks + b) * 36;
            put_f16(buf, base, 0.1f + 0.1f * static_cast<float>((r + b) % 3));
            put_f16(buf, base + 2, 0.0f);  // s: unused by GEMV
            for (int i = 0; i < 32; ++i) buf[base + 4 + i] = static_cast<uint8_t>(static_cast<int8_t>(rng() % 65 - 32));
        }
    }
    return buf;
}

// ── Phase 5: IQ builders ──
// For every IQ type the grid/sign/scale bytes are safe to fill with arbitrary
// random bytes: each table index is constructed from masked bits whose range can
// never exceed the power-of-two grid size (verified against dequant_element), so
// no OOB read is possible. Only the f16 delta field is constrained to a finite
// value (random f16 bits would occasionally be inf/nan); the rest is random so
// the dequant path (grid lookup, sign bit, per-subblock scale) is fully exercised.
static std::vector<uint8_t> make_iq2xxs(int n_rows, int n_cols) {
    const int blocks = (n_cols + 255) / 256;
    std::vector<uint8_t> buf(static_cast<size_t>(n_rows) * blocks * 66);
    for (int r = 0; r < n_rows; ++r)
        for (int b = 0; b < blocks; ++b) {
            size_t base = (static_cast<size_t>(r) * blocks + b) * 66;
            put_f16(buf, base, 0.2f + 0.1f * static_cast<float>((r + b) % 4));
            for (size_t i = 2; i < 66; ++i) buf[base + i] = static_cast<uint8_t>(rng() % 256);
        }
    return buf;
}

static std::vector<uint8_t> make_iq2xs(int n_rows, int n_cols) {
    const int blocks = (n_cols + 255) / 256;
    std::vector<uint8_t> buf(static_cast<size_t>(n_rows) * blocks * 74);
    for (int r = 0; r < n_rows; ++r)
        for (int b = 0; b < blocks; ++b) {
            size_t base = (static_cast<size_t>(r) * blocks + b) * 74;
            put_f16(buf, base, 0.2f + 0.1f * static_cast<float>((r + b) % 4));
            for (size_t i = 2; i < 74; ++i) buf[base + i] = static_cast<uint8_t>(rng() % 256);
        }
    return buf;
}

static std::vector<uint8_t> make_iq2s(int n_rows, int n_cols) {
    const int blocks = (n_cols + 255) / 256;
    std::vector<uint8_t> buf(static_cast<size_t>(n_rows) * blocks * 82);
    for (int r = 0; r < n_rows; ++r)
        for (int b = 0; b < blocks; ++b) {
            size_t base = (static_cast<size_t>(r) * blocks + b) * 82;
            put_f16(buf, base, 0.2f + 0.1f * static_cast<float>((r + b) % 4));
            for (size_t i = 2; i < 82; ++i) buf[base + i] = static_cast<uint8_t>(rng() % 256);
        }
    return buf;
}

static std::vector<uint8_t> make_iq3xxs(int n_rows, int n_cols) {
    const int blocks = (n_cols + 255) / 256;
    std::vector<uint8_t> buf(static_cast<size_t>(n_rows) * blocks * 98);
    for (int r = 0; r < n_rows; ++r)
        for (int b = 0; b < blocks; ++b) {
            size_t base = (static_cast<size_t>(r) * blocks + b) * 98;
            put_f16(buf, base, 0.2f + 0.1f * static_cast<float>((r + b) % 4));
            for (size_t i = 2; i < 98; ++i) buf[base + i] = static_cast<uint8_t>(rng() % 256);
        }
    return buf;
}

static std::vector<uint8_t> make_iq3s(int n_rows, int n_cols) {
    const int blocks = (n_cols + 255) / 256;
    std::vector<uint8_t> buf(static_cast<size_t>(n_rows) * blocks * 110);
    for (int r = 0; r < n_rows; ++r)
        for (int b = 0; b < blocks; ++b) {
            size_t base = (static_cast<size_t>(r) * blocks + b) * 110;
            put_f16(buf, base, 0.2f + 0.1f * static_cast<float>((r + b) % 4));
            for (size_t i = 2; i < 110; ++i) buf[base + i] = static_cast<uint8_t>(rng() % 256);
        }
    return buf;
}

static std::vector<uint8_t> make_iq1s(int n_rows, int n_cols) {
    const int blocks = (n_cols + 255) / 256;
    std::vector<uint8_t> buf(static_cast<size_t>(n_rows) * blocks * 50);
    for (int r = 0; r < n_rows; ++r)
        for (int b = 0; b < blocks; ++b) {
            size_t base = (static_cast<size_t>(r) * blocks + b) * 50;
            put_f16(buf, base, 0.2f + 0.1f * static_cast<float>((r + b) % 4));
            for (size_t i = 2; i < 50; ++i) buf[base + i] = static_cast<uint8_t>(rng() % 256);
        }
    return buf;
}

// IQ1_M has no leading f16 — its block delta is assembled from the top bits of
// the four u16 scales. Those scale bytes are fixed so the assembled f16 is the
// finite 0.5 (0x3800); qs/qh stay random (grid index + delta stay in bounds).
static std::vector<uint8_t> make_iq1m(int n_rows, int n_cols) {
    const int blocks = (n_cols + 255) / 256;
    std::vector<uint8_t> buf(static_cast<size_t>(n_rows) * blocks * 56);
    for (int r = 0; r < n_rows; ++r)
        for (int b = 0; b < blocks; ++b) {
            size_t base = (static_cast<size_t>(r) * blocks + b) * 56;
            for (size_t i = 0; i < 32; ++i) buf[base + i] = static_cast<uint8_t>(rng() % 256);   // qs
            for (size_t i = 32; i < 48; ++i) buf[base + i] = static_cast<uint8_t>(rng() % 256); // qh
            // scales u16: 0x0001, 0x0000, 0x8000, 0x3000 -> assembled f16 0x3800 = 0.5
            buf[base + 48] = 0x01; buf[base + 49] = 0x00;
            buf[base + 50] = 0x00; buf[base + 51] = 0x00;
            buf[base + 52] = 0x00; buf[base + 53] = 0x80;
            buf[base + 54] = 0x00; buf[base + 55] = 0x30;
        }
    return buf;
}

static std::vector<uint8_t> make_iq4nl(int n_rows, int n_cols) {
    const int blocks = (n_cols + 31) / 32;
    std::vector<uint8_t> buf(static_cast<size_t>(n_rows) * blocks * 18);
    for (int r = 0; r < n_rows; ++r)
        for (int b = 0; b < blocks; ++b) {
            size_t base = (static_cast<size_t>(r) * blocks + b) * 18;
            put_f16(buf, base, 0.2f + 0.1f * static_cast<float>((r + b) % 4));
            for (size_t i = 2; i < 18; ++i) buf[base + i] = static_cast<uint8_t>(rng() % 256);
        }
    return buf;
}

static std::vector<uint8_t> make_iq4xs(int n_rows, int n_cols) {
    const int blocks = (n_cols + 255) / 256;
    std::vector<uint8_t> buf(static_cast<size_t>(n_rows) * blocks * 136);
    for (int r = 0; r < n_rows; ++r)
        for (int b = 0; b < blocks; ++b) {
            size_t base = (static_cast<size_t>(r) * blocks + b) * 136;
            put_f16(buf, base, 0.2f + 0.1f * static_cast<float>((r + b) % 4));
            for (size_t i = 2; i < 136; ++i) buf[base + i] = static_cast<uint8_t>(rng() % 256);
        }
    return buf;
}

// FP8 E4M3: 1 B / elem, qk=1. Dequant-capable but no dedicated Metal kernel, so
// it rides the CPU-dequant + GPU-matmul fallback (the path every not-yet-ported
// type uses). E4M3FN: exp<=14 keeps values finite (max 448); no inf in E4M3.
static std::vector<uint8_t> make_fp8_e4m3(int n_rows, int n_cols) {
    std::vector<uint8_t> buf(static_cast<size_t>(n_rows) * n_cols);
    for (size_t i = 0; i < buf.size(); ++i) {
        uint8_t v = static_cast<uint8_t>(rng() % 56);        // exp <= 13, well finite
        if (rng() & 1) v = static_cast<uint8_t>(v | 0x80);   // random sign
        buf[i] = v;
    }
    return buf;
}

// FP8 E5M2: 1 B / elem. Bytes exclude exp==31 (inf/nan) so sums stay finite;
// includes zeros, subnormals (exp==0) and negatives.
static std::vector<uint8_t> make_fp8(int n_rows, int n_cols) {
    std::vector<uint8_t> buf(static_cast<size_t>(n_rows) * n_cols);
    for (size_t i = 0; i < buf.size(); ++i) {
        uint8_t v = static_cast<uint8_t>(rng() % 60);        // exp <= 14, no inf/nan
        if (rng() & 1) v = static_cast<uint8_t>(v | 0x80);   // random sign
        buf[i] = v;
    }
    return buf;
}

// CPU reference: per-element dequant_element over the raw blocks (the single
// source of truth), same block order the kernels use.
static std::vector<float> cpu_ref(QuantType q, const std::vector<uint8_t>& A,
                                  const std::vector<float>& x,
                                  int n_rows, int n_cols) {
    const QuantLayout L = quant_layout(q);
    std::vector<float> y(static_cast<size_t>(n_rows), 0.0f);
    for (int r = 0; r < n_rows; ++r) {
        const int blocks = (n_cols + L.qk - 1) / L.qk;
        const uint8_t* row = A.data() + static_cast<size_t>(r) * blocks * L.block_bytes;
        float sum = 0.0f;
        for (int b = 0; b < blocks; ++b) {
            const uint8_t* blk = row + b * L.block_bytes;
            for (int i = 0; i < L.qk && b * L.qk + i < n_cols; ++i) {
                sum += dequant_element(q, blk, i) *
                       x[static_cast<size_t>(b) * L.qk + i];
            }
        }
        y[static_cast<size_t>(r)] = sum;
    }
    return y;
}

// Worst relative error with a floor on the denominator so near-zero sums do
// not explode (bounded test data keeps sums O(1..10)).
static double max_rel_err(const std::vector<float>& got,
                          const std::vector<float>& ref) {
    double worst = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double denom = std::fmax(1.0, static_cast<double>(std::abs(ref[i])));
        worst = std::max(worst, static_cast<double>(std::abs(got[i] - ref[i])) / denom);
    }
    return worst;
}

#ifdef HAVE_METAL

// Q8_0: the user's model type. n_cols=100 is deliberately not a multiple of 32
// to exercise the partial last block.
TEST(metal_gemv_q8_0_raw) {
    if (!MetalBackend::is_available()) {
        std::cout << "  SKIP: Metal not available on this machine" << std::endl;
        return;
    }
    const int n_rows = 4, n_cols = 100;
    std::vector<uint8_t> A = make_q8_0(n_rows, n_cols);
    std::vector<float> x = make_x(n_cols);

    MetalBackend backend;
    std::vector<float> y(static_cast<size_t>(n_rows), 0.0f);
    backend.dispatch_gemv(QuantType::Q8_0, A.data(), x.data(), y.data(), n_rows, n_cols);

    std::vector<float> ref = cpu_ref(QuantType::Q8_0, A, x, n_rows, n_cols);
    double err = max_rel_err(y, ref);
    std::cout << "  Q8_0 raw-A: max rel err = " << err << std::endl;
    REQUIRE(err < 1e-2);
}

// Q4_0: same shape; nibble split layout.
TEST(metal_gemv_q4_0_raw) {
    if (!MetalBackend::is_available()) {
        std::cout << "  SKIP: Metal not available on this machine" << std::endl;
        return;
    }
    const int n_rows = 4, n_cols = 100;
    std::vector<uint8_t> A = make_q4_0(n_rows, n_cols);
    std::vector<float> x = make_x(n_cols);

    MetalBackend backend;
    std::vector<float> y(static_cast<size_t>(n_rows), 0.0f);
    backend.dispatch_gemv(QuantType::Q4_0, A.data(), x.data(), y.data(), n_rows, n_cols);

    std::vector<float> ref = cpu_ref(QuantType::Q4_0, A, x, n_rows, n_cols);
    double err = max_rel_err(y, ref);
    std::cout << "  Q4_0 raw-A: max rel err = " << err << std::endl;
    REQUIRE(err < 1e-2);
}

// Q2_K / Q3_K / Q4_K / Q5_K / Q6_K / Q8_K: the K super-block family
// (256-elem blocks). n_cols=300 exercises both a full super-block and a
// partial one.
TEST(metal_gemv_k_family) {
    if (!MetalBackend::is_available()) {
        std::cout << "  SKIP: Metal not available on this machine" << std::endl;
        return;
    }
    struct Spec {
        QuantType q;
        const char* name;
        std::vector<uint8_t> (*make)(int, int);
    };
    const Spec specs[] = {
        {QuantType::Q2_K, "Q2_K", make_q2_k},
        {QuantType::Q3_K, "Q3_K", make_q3_k},
        {QuantType::Q4_K, "Q4_K", make_q4_k},
        {QuantType::Q5_K, "Q5_K", make_q5_k},
        {QuantType::Q6_K, "Q6_K", make_q6_k},
        {QuantType::Q8_K, "Q8_K", make_q8_k},
    };
    const int n_rows = 4, n_cols = 300;

    MetalBackend backend;
    for (const Spec& s : specs) {
        std::vector<uint8_t> A = s.make(n_rows, n_cols);
        std::vector<float> x = make_x(n_cols);

        std::vector<float> y(static_cast<size_t>(n_rows), 0.0f);
        backend.dispatch_gemv(s.q, A.data(), x.data(), y.data(), n_rows, n_cols);

        std::vector<float> ref = cpu_ref(s.q, A, x, n_rows, n_cols);
        double err = max_rel_err(y, ref);
        std::cout << "  " << s.name << " raw-A: max rel err = " << err << std::endl;
        REQUIRE(err < 1e-2);
    }
}

// Q4_1 / Q5_0 / Q5_1 / Q8_1: the 32-elem simple-block family. n_cols=100
// exercises both a full block and a partial one (not a multiple of 32).
TEST(metal_gemv_simple_family) {
    if (!MetalBackend::is_available()) {
        std::cout << "  SKIP: Metal not available on this machine" << std::endl;
        return;
    }
    struct Spec {
        QuantType q;
        const char* name;
        std::vector<uint8_t> (*make)(int, int);
    };
    const Spec specs[] = {
        {QuantType::Q4_1, "Q4_1", make_q4_1},
        {QuantType::Q5_0, "Q5_0", make_q5_0},
        {QuantType::Q5_1, "Q5_1", make_q5_1},
        {QuantType::Q8_1, "Q8_1", make_q8_1},
    };
    const int n_rows = 4, n_cols = 100;

    MetalBackend backend;
    for (const Spec& s : specs) {
        std::vector<uint8_t> A = s.make(n_rows, n_cols);
        std::vector<float> x = make_x(n_cols);

        std::vector<float> y(static_cast<size_t>(n_rows), 0.0f);
        backend.dispatch_gemv(s.q, A.data(), x.data(), y.data(), n_rows, n_cols);

        std::vector<float> ref = cpu_ref(s.q, A, x, n_rows, n_cols);
        double err = max_rel_err(y, ref);
        std::cout << "  " << s.name << " raw-A: max rel err = " << err << std::endl;
        REQUIRE(err < 1e-2);
    }
}

// Phase 5: all 9 IQ types on raw bytes. n_cols=300 exercises a full 256-elem
// block plus a partial one (and 9 full + 1 partial for the 32-elem IQ4_NL). Each
// runs its dedicated raw-A Metal kernel and is checked against the
// dequant_element reference; a correct kernel matches to within the f16 tolerance.
TEST(metal_gemv_iq_family) {
    if (!MetalBackend::is_available()) {
        std::cout << "  SKIP: Metal not available on this machine" << std::endl;
        return;
    }
    struct Spec {
        QuantType q;
        const char* name;
        std::vector<uint8_t> (*make)(int, int);
    };
    const Spec specs[] = {
        {QuantType::IQ2_XXS, "IQ2_XXS", make_iq2xxs},
        {QuantType::IQ2_XS,  "IQ2_XS",  make_iq2xs},
        {QuantType::IQ2_S,   "IQ2_S",   make_iq2s},
        {QuantType::IQ3_XXS, "IQ3_XXS", make_iq3xxs},
        {QuantType::IQ3_S,   "IQ3_S",   make_iq3s},
        {QuantType::IQ1_S,   "IQ1_S",   make_iq1s},
        {QuantType::IQ1_M,   "IQ1_M",   make_iq1m},
        {QuantType::IQ4_NL,  "IQ4_NL",  make_iq4nl},
        {QuantType::IQ4_XS,  "IQ4_XS",  make_iq4xs},
    };
    const int n_rows = 4, n_cols = 300;

    MetalBackend backend;
    for (const Spec& s : specs) {
        std::vector<uint8_t> A = s.make(n_rows, n_cols);
        std::vector<float> x = make_x(n_cols);
        std::vector<float> y(static_cast<size_t>(n_rows), 0.0f);
        backend.dispatch_gemv(s.q, A.data(), x.data(), y.data(), n_rows, n_cols);

        std::vector<float> ref = cpu_ref(s.q, A, x, n_rows, n_cols);
        double err = max_rel_err(y, ref);
        std::cout << "  " << s.name << " raw-A: max rel err = " << err << std::endl;
        REQUIRE(err < 1e-2);
    }
}

// FP8 E5M2: drop-in dedicated kernel (raw-A, no per-block scale).
TEST(metal_gemv_fp8) {
    if (!MetalBackend::is_available()) {
        std::cout << "  SKIP: Metal not available on this machine" << std::endl;
        return;
    }
    const int n_rows = 4, n_cols = 64;
    std::vector<uint8_t> A = make_fp8(n_rows, n_cols);
    std::vector<float> x = make_x(n_cols);

    MetalBackend backend;
    std::vector<float> y(static_cast<size_t>(n_rows), 0.0f);
    backend.dispatch_gemv(QuantType::FP8_E5M2, A.data(), x.data(), y.data(), n_rows, n_cols);

    std::vector<float> ref = cpu_ref(QuantType::FP8_E5M2, A, x, n_rows, n_cols);
    double err = max_rel_err(y, ref);
    std::cout << "  FP8 E5M2: max rel err = " << err << std::endl;
    REQUIRE(err < 1e-2);
}

// FP8 E4M3: can_dequant but no dedicated Metal kernel -> CPU dequant + GPU
// matmul fallback. This is the path every not-yet-ported type rides on (Q4_1
// moved off it in Phase 4 — it now has a native kernel, tested above).
TEST(metal_gemv_fallback_dequant_matmul) {
    if (!MetalBackend::is_available()) {
        std::cout << "  SKIP: Metal not available on this machine" << std::endl;
        return;
    }
    const int n_rows = 4, n_cols = 64;
    std::vector<uint8_t> A = make_fp8_e4m3(n_rows, n_cols);
    std::vector<float> x = make_x(n_cols);

    MetalBackend backend;
    std::vector<float> y(static_cast<size_t>(n_rows), 0.0f);
    backend.dispatch_gemv(QuantType::FP8_E4M3, A.data(), x.data(), y.data(), n_rows, n_cols);

    std::vector<float> ref = cpu_ref(QuantType::FP8_E4M3, A, x, n_rows, n_cols);
    double err = max_rel_err(y, ref);
    std::cout << "  FP8_E4M3 fallback: max rel err = " << err << std::endl;
    REQUIRE(err < 1e-3);  // FP32 matmul of decoded values: tighter than the int kernels
}

// FP32: routes to the GPU matmul (N=1), matching the CPU switch.
TEST(metal_gemv_fp32_matmul) {
    if (!MetalBackend::is_available()) {
        std::cout << "  SKIP: Metal not available on this machine" << std::endl;
        return;
    }
    const int n_rows = 4, n_cols = 64;
    std::vector<float> w(static_cast<size_t>(n_rows) * n_cols);
    for (size_t i = 0; i < w.size(); ++i) {
        w[i] = (static_cast<float>(rng() % 21) - 10.0f) * 0.05f;
    }
    std::vector<uint8_t> A(w.size() * sizeof(float));
    std::memcpy(A.data(), w.data(), A.size());
    std::vector<float> x = make_x(n_cols);

    MetalBackend backend;
    std::vector<float> y(static_cast<size_t>(n_rows), 0.0f);
    backend.dispatch_gemv(QuantType::FP32, A.data(), x.data(), y.data(), n_rows, n_cols);

    for (int r = 0; r < n_rows; ++r) {
        float ref = 0.0f;
        for (int c = 0; c < n_cols; ++c) {
            ref += w[static_cast<size_t>(r) * n_cols + c] * x[static_cast<size_t>(c)];
        }
        double err = std::abs(y[static_cast<size_t>(r)] - ref) /
                     std::fmax(1.0, static_cast<double>(std::abs(ref)));
        std::cout << "  FP32 row " << r << " rel err = " << err << std::endl;
        REQUIRE(err < 1e-3);
    }
}

// Type byte 4 is a gap in QuantType (real reference type tekom never decodes):
// the switch must throw, not silently produce garbage.
TEST(metal_gemv_undecodable_throws) {
    if (!MetalBackend::is_available()) {
        std::cout << "  SKIP: Metal not available on this machine" << std::endl;
        return;
    }
    MetalBackend backend;
    std::vector<uint8_t> A(32 * 34);
    std::vector<float> x(32, 1.0f);
    std::vector<float> y(32, 0.0f);
    bool threw = false;
    try {
        backend.dispatch_gemv(static_cast<QuantType>(4), A.data(), x.data(),
                              y.data(), 32, 32);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    REQUIRE(threw);
}

// capabilities() must advertise gemv so the WeightDispatcher routes
// single-token GEMV here.
TEST(metal_caps_gemv_advertised) {
    if (!MetalBackend::is_available()) {
        std::cout << "  SKIP: Metal not available on this machine" << std::endl;
        return;
    }
    MetalBackend backend;
    KernelCapability caps = backend.capabilities();
    REQUIRE(caps.gemv);
    REQUIRE(caps.matmul);
}

#else  // !HAVE_METAL

TEST(metal_quant_gemv) {
    std::cout << "  SKIP: built without Metal (HAVE_METAL undefined)" << std::endl;
}

#endif  // HAVE_METAL

TEST_MAIN()
