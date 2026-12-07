#include "quarot_g32.h"
#include <arm_neon.h>
#include <cstring>
#include <stdexcept>
#include <type_traits>

// The exported row unit and token scale are applied in this order.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize ("no-fast-math")
#endif

namespace quarot_g32 {

Matrix::Matrix(int n, int k) : rows(n), depth(k),
    codes(size_t(n) * (k / 2)), factors(size_t(n) * (k / 32)), units(n) {}

void pack_panel(Matrix& dest, int panel, int source_row, bool interleaved,
                const uint8_t* weights, const uint8_t* metadata) {
    const int k = dest.depth;
    const int groups = k / 32;
    auto* w = dest.codes.data() + size_t(panel) * 8 * (k / 2);
    auto* t = dest.factors.data() + size_t(panel) * 8 * groups;
    for (int col = 0; col < 8; ++col) {
        int row = source_row + col;
        if (interleaved) row = row / 256 * 256 + row % 32 * 8 + row % 256 / 32;
        const auto* data = weights + size_t(row) * (k / 2);
        const auto* meta = metadata + size_t(row) * (groups + 4);
        uint32_t unit_bits;
        std::memcpy(&unit_bits, meta + groups, sizeof(unit_bits));
        const uint32_t abs_bits = unit_bits & 0x7fffffffu;
        if (abs_bits == 0u || abs_bits >= 0x7f800000u)
            throw std::invalid_argument("G32 row unit must be finite and nonzero");
        std::memcpy(&dest.units[panel * 8 + col], &unit_bits, sizeof(unit_bits));
        for (int g = 0; g < groups; ++g) {
            const int8_t factor = static_cast<int8_t>(meta[g]);
            if (factor < -15 || factor > 16)
                throw std::invalid_argument("G32 group factor must be in [-15, 16]");
            t[g * 8 + col] = factor;
        }
        for (int g = 0; g < groups; ++g) {
            const auto* group = data + g * 16;
            for (int j = 0; j < 8; ++j) {
                const int offset = g * 128 + (j / 2) * 32 + col * 4 + (j % 2) * 2;
                const uint8_t lo = group[j], hi = group[j + 8];
                w[offset] = (lo & 15) | (hi << 4);
                w[offset + 1] = (lo >> 4) | (hi & 0xf0);
            }
        }
    }
}

namespace {
template<int Step>
inline void butterfly(float32x4_t (&v)[8]) {
    for (int base = 0; base < 8; base += 2 * Step)
        for (int j = base; j < base + Step; ++j) {
            auto left = v[j], right = v[j + Step];
            v[j] = vaddq_f32(left, right);
            v[j + Step] = vsubq_f32(left, right);
        }
}
}  // namespace

void hadamard32(const float* input, float* output) {
    float32x4_t v[8];
    for (int j = 0; j < 8; ++j) v[j] = vld1q_f32(input + j * 4);
    // Fixed strides keep all eight vectors in registers.
    butterfly<4>(v);
    butterfly<2>(v);
    butterfly<1>(v);
    for (int j = 0; j < 8; ++j) {
        auto lo = vget_low_f32(v[j]), hi = vget_high_f32(v[j]);
        auto sum = vadd_f32(lo, hi), diff = vsub_f32(lo, hi);
        auto a = vuzp1_f32(sum, diff), b = vuzp2_f32(sum, diff);
        auto pair = vzip_f32(vadd_f32(a, b), vsub_f32(a, b));
        vst1q_f32(output + 4 * j, vcombine_f32(pair.val[0], pair.val[1]));
    }
}

void hadamard128_outer(float* row, int width) {
    for (int base = 0; base < width; base += 128) {
        float* b0 = row + base;
        float* b1 = row + base + 32;
        float* b2 = row + base + 64;
        float* b3 = row + base + 96;
        for (int j = 0; j < 32; j += 4) {
            auto v0 = vld1q_f32(b0 + j);
            auto v1 = vld1q_f32(b1 + j);
            auto v2 = vld1q_f32(b2 + j);
            auto v3 = vld1q_f32(b3 + j);
            auto u0 = vaddq_f32(v0, v1);
            auto u1 = vsubq_f32(v0, v1);
            auto u2 = vaddq_f32(v2, v3);
            auto u3 = vsubq_f32(v2, v3);
            vst1q_f32(b0 + j, vaddq_f32(u0, u2));
            vst1q_f32(b1 + j, vaddq_f32(u1, u3));
            vst1q_f32(b2 + j, vsubq_f32(u0, u2));
            vst1q_f32(b3 + j, vsubq_f32(u1, u3));
        }
    }
}

float quantize_row(const float* rotated, int width, int8_t* codes) {
    auto peak = vdupq_n_f32(0);
    for (int j = 0; j < width; j += 4)
        peak = vmaxq_f32(peak, vabsq_f32(vld1q_f32(rotated + j)));
    float maximum = vmaxvq_f32(peak);
    float scale = maximum > 0 ? maximum / 127.f : 1.f;
    float inverse = 1.f / scale;
    for (int j = 0; j < width; j += 8) {
        auto a = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(rotated + j), inverse));
        auto b = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(rotated + j + 4), inverse));
        vst1_s8(codes + j, vmovn_s16(vcombine_s16(vmovn_s32(a), vmovn_s32(b))));
    }
    return scale;
}

namespace {
template<int Rows, int Lane>
inline void dot_step(const uint8_t* packed, const int8x16_t (&a)[Rows],
                     const int8x16_t (&b)[Rows], int32x4_t (&lo)[Rows], int32x4_t (&hi)[Rows]) {
    // Both lanes represent 16*q, including -128 for code -8.
    auto bytes = vreinterpretq_s8_u8(vld1q_u8(packed));
    auto w0 = vshlq_n_s8(bytes, 4);
    auto w1 = vandq_s8(bytes, vdupq_n_s8(-16));
    for (int r = 0; r < Rows; ++r) {
        lo[r] = vdotq_laneq_s32(lo[r], w0, a[r], Lane);
        hi[r] = vdotq_laneq_s32(hi[r], w1, b[r], Lane);
    }
}

template<int Rows>
void panels(const Matrix& w, int column, int columns, const int8_t* const* codes,
            const float* scales, float* out, int stride) {
    const int depth = w.depth;
    const int groups = depth / 32;
    const int pf_dist = (depth <= 640) ? 512 : 1536;
    if constexpr (Rows == 1) {
        const int8_t* x0 = codes[0];
        const float sc0 = scales[0];
        const int8x16_t mask_hi = vdupq_n_s8(-16);
        for (int col = column; col < column + columns; col += 8) {
            const uint8_t* packed = w.codes.data() + size_t(col) * (depth / 2);
            const int8_t* factors = w.factors.data() + size_t(col) * groups;
            int32x4_t acc0 = vdupq_n_s32(0);
            int32x4_t acc1 = vdupq_n_s32(0);
            for (int g = 0; g < groups; g += 2) {
                auto f16 = vld1q_s8(factors + g * 8);
                __builtin_prefetch(packed + pf_dist);
                __builtin_prefetch(packed + pf_dist + 64);
                __builtin_prefetch(packed + pf_dist + 128);
                __builtin_prefetch(packed + pf_dist + 192);
                __builtin_prefetch(factors + g * 8 + 128);
                auto t_lo = vmovl_s8(vget_low_s8(f16));
                auto t_hi = vmovl_high_s8(f16);
                for (int half = 0; half < 2; ++half) {
                    const int8_t* row = x0 + (g + half) * 32;
                    int8x16_t a = vld1q_s8(row);
                    int8x16_t b = vld1q_s8(row + 16);
                    int32x4_t lo0 = vdupq_n_s32(0), hi0 = vdupq_n_s32(0);
                    int32x4_t lo1 = vdupq_n_s32(0), hi1 = vdupq_n_s32(0);
                    auto step = [&](int off, auto lane_tag) {
                        constexpr int L = decltype(lane_tag)::value;
                        int8x16_t b0 = vreinterpretq_s8_u8(vld1q_u8(packed + off));
                        int8x16_t b1 = vreinterpretq_s8_u8(vld1q_u8(packed + off + 16));
                        lo0 = vdotq_laneq_s32(lo0, vshlq_n_s8(b0, 4), a, L);
                        hi0 = vdotq_laneq_s32(hi0, vandq_s8(b0, mask_hi), b, L);
                        lo1 = vdotq_laneq_s32(lo1, vshlq_n_s8(b1, 4), a, L);
                        hi1 = vdotq_laneq_s32(hi1, vandq_s8(b1, mask_hi), b, L);
                    };
                    step(0, std::integral_constant<int, 0>{});
                    step(32, std::integral_constant<int, 1>{});
                    step(64, std::integral_constant<int, 2>{});
                    step(96, std::integral_constant<int, 3>{});
                    auto t16 = half ? t_hi : t_lo;
                    acc0 = vmlal_s16(acc0, vshrn_n_s32(vaddq_s32(lo0, hi0), 4),
                                     vget_low_s16(t16));
                    acc1 = vmlal_s16(acc1, vshrn_n_s32(vaddq_s32(lo1, hi1), 4),
                                     vget_high_s16(t16));
                    packed += 128;
                }
            }
            auto u0 = vld1q_f32(w.units.data() + col);
            auto u1 = vld1q_f32(w.units.data() + col + 4);
            vst1q_f32(out + col - column, vmulq_n_f32(vmulq_f32(vcvtq_f32_s32(acc0), u0), sc0));
            vst1q_f32(out + col - column + 4, vmulq_n_f32(vmulq_f32(vcvtq_f32_s32(acc1), u1), sc0));
        }
        return;
    }
    for (int col = column; col < column + columns; col += 8) {
        const uint8_t* packed = w.codes.data() + size_t(col) * (depth / 2);
        const int8_t* factors = w.factors.data() + size_t(col) * groups;
        int32x4_t accum[2][Rows]{};
        for (int g = 0; g < groups; g += 2) {
            auto f16 = vld1q_s8(factors + g * 8);
            __builtin_prefetch(packed + pf_dist);
            __builtin_prefetch(packed + pf_dist + 64);
            __builtin_prefetch(packed + pf_dist + 128);
            __builtin_prefetch(packed + pf_dist + 192);
            __builtin_prefetch(factors + g * 8 + 128);
            auto t_lo = vmovl_s8(vget_low_s8(f16));
            auto t_hi = vmovl_high_s8(f16);
            for (int half = 0; half < 2; ++half) {
                int8x16_t a[Rows], b[Rows];
                for (int r = 0; r < Rows; ++r) {
                    const auto* row = codes[r] + (g + half) * 32;
                    a[r] = vld1q_s8(row);
                    b[r] = vld1q_s8(row + 16);
                }
                auto t16 = half ? t_hi : t_lo;
                for (int n = 0; n < 2; ++n) {
                    int32x4_t lo[Rows]{}, hi[Rows]{};
                    const auto* src = packed + 16 * n;
                    dot_step<Rows, 0>(src, a, b, lo, hi);
                    dot_step<Rows, 1>(src + 32, a, b, lo, hi);
                    dot_step<Rows, 2>(src + 64, a, b, lo, hi);
                    dot_step<Rows, 3>(src + 96, a, b, lo, hi);
                    auto factor = n ? vget_high_s16(t16) : vget_low_s16(t16);
                    for (int r = 0; r < Rows; ++r) {
                        // 32 * 8 * 127 = 32512 fits INT16 before the widening MLA.
                        auto dot = vshrn_n_s32(vaddq_s32(lo[r], hi[r]), 4);
                        accum[n][r] = vmlal_s16(accum[n][r], dot, factor);
                    }
                }
                packed += 128;
            }
        }
        for (int n = 0; n < 2; ++n) {
            auto unit = vld1q_f32(w.units.data() + col + n * 4);
            for (int r = 0; r < Rows; ++r) {
                auto value = vmulq_f32(vcvtq_f32_s32(accum[n][r]), unit);
                vst1q_f32(out + size_t(r) * stride + col - column + 4 * n, vmulq_n_f32(value, scales[r]));
            }
        }
    }
}
}  // namespace

void pack_rows(int depth, int count, const int8_t* const* rows, int8_t* packed) {
    if (count != 8 && count != 16) throw std::logic_error("invalid packed G32 activation tile");
    // Per K32, pack sets of four tokens. One vector in the GEMM supplies the
    // same four K elements of four different tokens to four SDOT lanes.
    for (int k = 0; k < depth; k += 32) {
        for (int r = 0; r < count; r += 4) {
            for (int half = 0; half < 2; ++half) {
                uint32x4x4_t words;
                for (int lane = 0; lane < 4; ++lane)
                    words.val[lane] = vreinterpretq_u32_s8(vld1q_s8(rows[r + lane] + k + 16 * half));
                vst4q_u32(reinterpret_cast<uint32_t*>(packed + k * count + r * 32 + half * 64), words);
            }
        }
    }
}

namespace {
template<int Lane>
inline void add_word(int32x4_t& sum, int8x16_t low, int8x16_t high, int8x16_t a, int8x16_t b) {
    sum = vdotq_laneq_s32(sum, low, a, Lane);
    sum = vdotq_laneq_s32(sum, high, b, Lane);
}

template<int Rows>
inline void dot_packed(int32x4_t (&sum)[Rows], const uint8_t* weights, int8x16_t factor,
                      const int8_t* activation) {
    const auto raw = vreinterpretq_s8_u8(vld1q_u8(weights));
    // q4 in [-8,7] * t in [-15,+16] is exact in signed INT8 ([-128,+120], zero overflow).
    const auto low = vmulq_s8(vshrq_n_s8(vshlq_n_s8(raw, 4), 4), factor);
    const auto high = vmulq_s8(vshrq_n_s8(raw, 4), factor);
    for (int r = 0; r < Rows; r += 4) {
        const auto a = vld1q_s8(activation + r * 32);
        const auto b = vld1q_s8(activation + r * 32 + 64);
        add_word<0>(sum[r], low, high, a, b);
        add_word<1>(sum[r + 1], low, high, a, b);
        add_word<2>(sum[r + 2], low, high, a, b);
        add_word<3>(sum[r + 3], low, high, a, b);
    }
}

// Eight tokens use both four-column banks. Sixteen tokens sweep one bank
// at a time. In both cases the sixteen INT32 accumulators fit in registers.
template<int Rows, int Banks>
void packed_panels(const Matrix& w, int column, int columns, const int8_t* packed,
                   const float* scales, float* out, int stride) {
    const uint8x16_t lanes = {0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3};
    const int groups = w.depth / 32;
    for (int col = column; col < column + columns; col += 8) {
        const int8_t* factors = w.factors.data() + size_t(col) * groups;
        for (int bank = 0; bank < 2; bank += Banks) {
            const uint8_t* codes = w.codes.data() + size_t(col) * (w.depth / 2) + bank * 16;
            int32x4_t sums[Banks][Rows]{};
            uint8x16_t indices[2][Banks];
            for (int n = 0; n < Banks; ++n) {
                indices[0][n] = vaddq_u8(lanes, vdupq_n_u8((bank + n) * 4));
                indices[1][n] = vaddq_u8(lanes, vdupq_n_u8(8 + (bank + n) * 4));
            }
            for (int pair = 0; pair < w.depth / 64; ++pair) {
                auto f16 = vld1q_s8(factors + 16 * pair);
                for (int half = 0; half < 2; ++half) {
                    int8x16_t factor[Banks];
                    for (int n = 0; n < Banks; ++n)
                        factor[n] = vqtbl1q_s8(f16, indices[half][n]);
                    const auto* x = packed + (pair * 2 + half) * Rows * 32;
                    // Fully unrolling K4 spills accumulators on Kunpeng.
                    #pragma GCC unroll 1
                    for (int step = 0; step < 4; ++step) {
                        for (int n = 0; n < Banks; ++n)
                            dot_packed(sums[n], codes + step * 32 + n * 16, factor[n], x + step * 16);
                    }
                    codes += 128;
                }
            }
            for (int n = 0; n < Banks; ++n) {
                const int c = col + (bank + n) * 4;
                auto unit = vld1q_f32(w.units.data() + c);
                for (int r = 0; r < Rows; ++r) {
                    auto value = vmulq_f32(vcvtq_f32_s32(sums[n][r]), unit);
                    vst1q_f32(out + size_t(r) * stride + c - column, vmulq_n_f32(value, scales[r]));
                }
            }
        }
    }
}
} // namespace

void project_packed(const Matrix& w, int column, int columns, int rows, const int8_t* packed,
                    const float* scales, float* out, int stride) {
    if (rows == 8) return packed_panels<8, 2>(w, column, columns, packed, scales, out, stride);
    if (rows == 16) return packed_panels<16, 1>(w, column, columns, packed, scales, out, stride);
    throw std::logic_error("invalid packed G32 microkernel tile");
}

void project(const Matrix& weights, int column, int columns, int rows,
             const int8_t* const* codes, const float* scales, float* out, int stride) {
    switch (rows) {
        case 1: return panels<1>(weights, column, columns, codes, scales, out, stride);
        case 2: return panels<2>(weights, column, columns, codes, scales, out, stride);
        case 3: return panels<3>(weights, column, columns, codes, scales, out, stride);
        case 4: return panels<4>(weights, column, columns, codes, scales, out, stride);
    }
    throw std::logic_error("invalid G32 microkernel tile");
}

}  // namespace quarot_g32
