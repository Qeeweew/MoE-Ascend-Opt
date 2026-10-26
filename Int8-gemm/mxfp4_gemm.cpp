#include "mxfp4_gemm.h"

#include <arm_neon.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "mxfp4_gemm_neon.h"

namespace mxfp4 {
namespace {

int storage_rows(int rows) { return rows == 3 ? 4 : rows; }

void check_k(int k) {
    if (k <= 0 || k % group_size)
        throw std::invalid_argument("MXFP4 K must be positive and divisible by 32");
}

uint16_t half_e8m0_bf16(uint8_t e) {
    if (e == 255) throw std::invalid_argument("MXFP4 NaN scale (E8M0 code 255)");
    // Codes 0 and 1 produce BF16 subnormals; shifting an IEEE exponent alone
    // would incorrectly turn code 1 into zero and code 0 into an invalid value.
    return e < 2 ? uint16_t(0x20u << e) : uint16_t((unsigned(e) - 1) << 7);
}

// NR=8 baseline mirrors the Q4_0 kernel's four K8 steps and per-block FP32
// accumulation. Compact MR=1/2 packing removes inactive activation lanes.
template<int R>
__attribute__((noinline))
void tile(int groups, const int8_t* a, const float* as,
          const uint8_t* b, const uint16_t* bs, float* c, int ldc) {
    constexpr int S = R == 3 ? 4 : R;
    const auto lut = vld1q_s8(fp4_lut);
    const auto mask = vdupq_n_u8(15);
    float32x4_t out[R][2];
    for (int r = 0; r < R; ++r)
        for (int j = 0; j < 2; ++j) out[r][j] = vdupq_n_f32(0);
    for (int g = 0; g < groups; ++g) {
        int32x4_t lo[R][2];
        for (int r = 0; r < R; ++r)
            for (int j = 0; j < 2; ++j) {
                lo[r][j] = vdupq_n_s32(0);
            }
        // Prevent GCC's full unroll from keeping all decoded weight vectors
        // live at once and spilling accumulators on Kunpeng's 32 registers.
        #pragma GCC unroll 1
        for (int step = 0; step < 4; ++step) {
            const auto packed0 = vld1q_u8(b + step * 32);
            const auto packed1 = vld1q_u8(b + step * 32 + 16);
            const auto l0 = vqtbl1q_s8(lut, vandq_u8(packed0, mask));
            const auto h0 = vqtbl1q_s8(lut, vshrq_n_u8(packed0, 4));
            const auto l1 = vqtbl1q_s8(lut, vandq_u8(packed1, mask));
            const auto h1 = vqtbl1q_s8(lut, vshrq_n_u8(packed1, 4));
            const int8_t* ap = a + step * S * 8;
            if constexpr (S == 1) {
                const auto av = vld1_s8(ap);
                lo[0][0] = vdotq_lane_s32(lo[0][0], l0, av, 0);
                lo[0][1] = vdotq_lane_s32(lo[0][1], l1, av, 0);
                lo[0][0] = vdotq_lane_s32(lo[0][0], h0, av, 1);
                lo[0][1] = vdotq_lane_s32(lo[0][1], h1, av, 1);
            } else {
                const auto a0 = vld1q_s8(ap);
                const auto a1 = S == 2 ? a0 : vld1q_s8(ap + 16);
#define DOT(RR) \
                lo[RR][0] = vdotq_laneq_s32(lo[RR][0], l0, a0, RR); \
                lo[RR][1] = vdotq_laneq_s32(lo[RR][1], l1, a0, RR); \
                lo[RR][0] = vdotq_laneq_s32(lo[RR][0], h0, a1, S == 2 ? RR + 2 : RR); \
                lo[RR][1] = vdotq_laneq_s32(lo[RR][1], h1, a1, S == 2 ? RR + 2 : RR)
                DOT(0);
                if constexpr (R > 1) { DOT(1); }
                if constexpr (R > 2) { DOT(2); }
                if constexpr (R > 3) { DOT(3); }
#undef DOT
            }
        }
        const auto scale = vld1q_u16(bs);
        const auto w0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(scale), 16));
        const auto w1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(scale), 16));
        for (int r = 0; r < R; ++r) {
            // Apply the activation scale first: small weight scales must not
            // underflow the integer partial sum before a large A scale restores it.
            const auto s0 = vmulq_n_f32(vcvtq_f32_s32(lo[r][0]), as[r]);
            const auto s1 = vmulq_n_f32(vcvtq_f32_s32(lo[r][1]), as[r]);
            out[r][0] = vfmaq_f32(out[r][0], s0, w0);
            out[r][1] = vfmaq_f32(out[r][1], s1, w1);
        }
        a += S * 32;
        as += S;
        b += 128;
        bs += 8;
    }
    for (int r = 0; r < R; ++r) {
        vst1q_f32(c + size_t(r) * ldc, out[r][0]);
        vst1q_f32(c + size_t(r) * ldc + 4, out[r][1]);
    }
}

template<bool Optimized>
void compute(const PackedActivations& a, const PackedWeights& b, float* c, int ldc) {
    const int groups = a.k / 32;
    for (int m = 0; m < a.m;) {
        const int rows = Optimized && a.m - m >= 8 ? 8 : std::min(4, a.m - m);
        const auto* ap = a.values.data() + size_t(m) * a.k;
        const auto* as = a.scales.data() + size_t(m) * groups;
        for (int n = 0; n < b.n; n += 8) {
            const auto* bp = b.values.data() + size_t(n / 8) * groups * 128;
            const auto* bs = b.scales.data() + size_t(n / 8) * groups * 8;
            float tail[8 * 8];
            float* dest = n + 8 <= b.n ? c + size_t(m) * ldc + n : tail;
            const int stride = n + 8 <= b.n ? ldc : 8;
            if constexpr (Optimized) {
                switch (rows) {
                    case 1: tile_rx8_sdot<1>(groups, ap, as, bp, bs, dest, stride); break;
                    case 2: tile_rx8_sdot<2>(groups, ap, as, bp, bs, dest, stride); break;
                    case 3: tile_rx8_sdot<3>(groups, ap, as, bp, bs, dest, stride); break;
                    case 4: tile_rx8_sdot<4>(groups, ap, as, bp, bs, dest, stride); break;
                    case 8:
                        tile_8x4_sdot(groups, ap, as, bp, bs, dest, stride);
                        tile_8x4_sdot(groups, ap, as, bp + 16, bs + 4, dest + 4, stride);
                        break;
                }
            } else switch (rows) {
                case 1: tile<1>(groups, ap, as, bp, bs, dest, stride); break;
                case 2: tile<2>(groups, ap, as, bp, bs, dest, stride); break;
                case 3: tile<3>(groups, ap, as, bp, bs, dest, stride); break;
                case 4: tile<4>(groups, ap, as, bp, bs, dest, stride); break;
            }
            if (dest == tail)
                for (int r = 0; r < rows; ++r)
                    std::copy_n(tail + r * 8, b.n - n, c + size_t(m + r) * ldc + n);
        }
        m += rows;
    }
}
}  // namespace

PackedWeights pack_weights(int n, int k, const uint8_t* values, const uint8_t* scales) {
    check_k(k);
    if (n < 0 || (n && (!values || !scales)))
        throw std::invalid_argument("invalid MXFP4 weight input");
    PackedWeights out;
    out.n = n;
    out.k = k;
    const int groups = k / 32;
    const size_t panels = (size_t(n) + 7) / 8;
    out.values.resize(panels * groups * 128);
    out.scales.resize(panels * groups * 8);
    for (size_t p = 0; p < panels; ++p)
        for (int g = 0; g < groups; ++g)
            for (int j = 0; j < 8; ++j) {
                const size_t row = p * 8 + j;
                const size_t off = p * groups + g;
                out.scales[off * 8 + j] = row < size_t(n)
                    ? half_e8m0_bf16(scales[row * groups + g]) : 0;
                for (int step = 0; step < 4; ++step)
                    for (int i = 0; i < 4; ++i) {
                        auto code = [&](int kk) {
                            return row < size_t(n)
                                ? (values[row * (k / 2) + kk / 2] >> (4 * (kk % 2))) & 15 : 0;
                        };
                        out.values[off * 128 + step * 32 + j * 4 + i] =
                            uint8_t(code(g * 32 + step * 8 + i) |
                                    (code(g * 32 + step * 8 + i + 4) << 4));
                    }
            }
    return out;
}

PackedActivations quantize_activations(int m, int k, const float* a, int lda) {
    check_k(k);
    if (m < 0 || lda < k || (m && !a))
        throw std::invalid_argument("invalid MXFP4 activation input");
    PackedActivations out;
    out.m = m;
    out.k = k;
    const int groups = k / 32;
    const size_t padded_m = size_t(m) + (m % 4 == 3);
    out.values.resize(padded_m * k);
    out.scales.resize(padded_m * groups);
    for (int tile_m = 0; tile_m < m; tile_m += 4) {
        const int rows = std::min(4, m - tile_m), s = storage_rows(rows);
        for (int g = 0; g < groups; ++g)
            for (int r = 0; r < rows; ++r) {
                float32x4_t v[8];
                auto maximum = vdupq_n_f32(0);
                for (int i = 0; i < 8; ++i) {
                    v[i] = vld1q_f32(a + size_t(tile_m + r) * lda + g * 32 + i * 4);
                    maximum = vmaxq_f32(maximum, vabsq_f32(v[i]));
                }
                const float d = vmaxvq_f32(maximum) / 127.f;
                const float inv = d == 0 ? 0 : 1.f / d;
                out.scales[size_t(tile_m) * groups + g * s + r] = d;
                for (int i = 0; i < 8; ++i) {
                    const auto q = vcvtnq_s32_f32(vmulq_n_f32(v[i], inv));
                    const auto q16 = vqmovn_s32(q);
                    const auto q8 = vqmovn_s16(vcombine_s16(q16, q16));
                    const int32_t word = vget_lane_s32(vreinterpret_s32_s8(q8), 0);
                    auto* dst = out.values.data() + size_t(tile_m) * k + g * s * 32 + i * s * 4 + r * 4;
                    std::memcpy(dst, &word, sizeof(word));
                }
            }
    }
    return out;
}

void gemm(const PackedActivations& a, const PackedWeights& b, float* c, int ldc, Kernel kernel) {
    check_k(a.k);
    if (a.k != b.k || a.m < 0 || b.n < 0 || ldc < b.n || (a.m && b.n && !c))
        throw std::invalid_argument("invalid MXFP4 GEMM dimensions/output");
    const size_t am = size_t(a.m) + (a.m % 4 == 3), panels = (size_t(b.n) + 7) / 8;
    if (a.values.size() != am * a.k || a.scales.size() != am * (a.k / 32) ||
        b.values.size() != panels * (b.k / 32) * 128 || b.scales.size() != panels * (b.k / 32) * 8)
        throw std::invalid_argument("invalid MXFP4 packed buffer sizes");
    if (!a.m || !b.n) return;
    if (kernel == Kernel::Baseline) compute<false>(a, b, c, ldc);
    else compute<true>(a, b, c, ldc);
}
}  // namespace mxfp4
