#include "mxfp4_gemm.h"

#include <arm_neon.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

#include "mxfp4_gemm_neon.h"

namespace mxfp4 {
namespace {

int storage_rows(int rows) { return rows == 3 ? 4 : rows; }

void check_k(int k) {
    if (k <= 0 || k % group_size)
        throw std::invalid_argument("MXFP4 K must be positive and divisible by 32");
}

inline float32x4_t half_e8m0_fp32(uint32x4_t e) {
    const auto one = vdupq_n_u32(1);
    const auto normal = vshlq_n_u32(vsubq_u32(e, one), 23);
    // E=0/1 encode 2^-128 / 2^-127 after the LUT's factor-of-two
    // compensation. Construct their FP32 subnormal bits without arithmetic.
    const auto subnormal = vshlq_n_u32(vaddq_u32(e, one), 21);
    return vreinterpretq_f32_u32(vbslq_u32(vcleq_u32(e, one), subnormal, normal));
}

// NR=8 baseline mirrors the Q4_0 kernel's four K8 steps and per-block FP32
// accumulation. Compact MR=1/2 packing removes inactive activation lanes.
template<int R>
__attribute__((noinline))
void tile(int groups, const int8_t* a, const float* as,
          const uint8_t* b, const uint8_t* bs, float* c, int ldc) {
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
        const auto encoded = vld1_u8(bs);
        const auto e = vsub_u8(vorr_u8(vshl_n_u8(encoded, 1), vshr_n_u8(encoded, 7)), vdup_n_u8(22));
        const auto scale = vmovl_u8(e);
        const auto w0 = half_e8m0_fp32(vmovl_u16(vget_low_u16(scale)));
        const auto w1 = half_e8m0_fp32(vmovl_u16(vget_high_u16(scale)));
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
void compute(int am, int bn, int k, const int8_t* aq, const float* ad,
             const PackedWeights& b, int n_begin, float* c, int ldc) {
    const int groups = k / 32;
    for (int m = 0; m < am;) {
        const int rows = std::min(Optimized ? 8 : 4, am - m);
        const auto* ap = aq + size_t(m) * k;
        const auto* as = ad + size_t(m) * groups;
        for (int n = 0; n < bn; n += 8) {
            const auto* bp = b.values.data() + size_t((n_begin + n) / 8) * groups * 128;
            const auto* bs = b.scales.data() + size_t((n_begin + n) / 8) * groups * 8;
            float tail[8 * 8];
            float* dest = n + 8 <= bn ? c + size_t(m) * ldc + n : tail;
            const int stride = n + 8 <= bn ? ldc : 8;
            if constexpr (Optimized) {
                switch (rows) {
                    case 1: if (b.biased_dot_safe) tile_rx8_bias_sdot<1>(groups, ap, as, bp, bs, dest, stride); else tile_rx8_sdot<1>(groups, ap, as, bp, bs, dest, stride); break;
                    case 2: if (b.biased_dot_safe) tile_rx8_bias_sdot<2>(groups, ap, as, bp, bs, dest, stride); else tile_rx8_sdot<2>(groups, ap, as, bp, bs, dest, stride); break;
                    case 3: if (b.biased_dot_safe) tile_rx8_bias_sdot<3>(groups, ap, as, bp, bs, dest, stride); else tile_rx8_sdot<3>(groups, ap, as, bp, bs, dest, stride); break;
                    case 4: if (b.biased_dot_safe) tile_rx8_bias_sdot<4>(groups, ap, as, bp, bs, dest, stride); else tile_rx8_sdot<4>(groups, ap, as, bp, bs, dest, stride); break;
#define MX_DISPATCH_ROWS(R) \
                    case R: \
                        if (b.biased_dot_safe) { \
                            tile_rx4_sdot<R, true>(groups, ap, as, bp, bs, dest, stride); \
                            tile_rx4_sdot<R, true>(groups, ap, as, bp + 16, bs + 4, dest + 4, stride); \
                        } else { \
                            tile_rx4_sdot<R, false>(groups, ap, as, bp, bs, dest, stride); \
                            tile_rx4_sdot<R, false>(groups, ap, as, bp + 16, bs + 4, dest + 4, stride); \
                        } \
                        break
                    MX_DISPATCH_ROWS(5);
                    MX_DISPATCH_ROWS(6);
                    MX_DISPATCH_ROWS(7);
                    MX_DISPATCH_ROWS(8);
#undef MX_DISPATCH_ROWS
                }
            } else switch (rows) {
                case 1: tile<1>(groups, ap, as, bp, bs, dest, stride); break;
                case 2: tile<2>(groups, ap, as, bp, bs, dest, stride); break;
                case 3: tile<3>(groups, ap, as, bp, bs, dest, stride); break;
                case 4: tile<4>(groups, ap, as, bp, bs, dest, stride); break;
            }
            if (dest == tail)
                for (int r = 0; r < rows; ++r)
                    std::copy_n(tail + r * 8, bn - n, c + size_t(m + r) * ldc + n);
        }
        m += rows;
    }
}
}  // namespace

PackedWeights pack_weights(int n, int k, const uint8_t* values, const uint8_t* scales) {
    return pack_weights_strided(n, k, values, scales, k / 2, k / 32);
}

PackedWeights allocate_packed_weights(int n, int k) {
    check_k(k);
    if (n < 0) throw std::invalid_argument("negative MXFP4 weight rows");
    PackedWeights out;
    out.n = n;
    out.k = k;
    const int groups = k / 32;
    const size_t panels = (size_t(n) + 7) / 8;
    out.values.resize(panels * groups * 128);
    out.scales.resize(panels * groups * 8);
    return out;
}

bool pack_weight_panels(PackedWeights& out, const uint8_t* values, const uint8_t* scales,
                        int value_stride, int scale_stride, size_t panel_begin, size_t panel_end) {
    const int n = out.n, k = out.k;
    check_k(k);
    const int groups = k / 32;
    const size_t panels = (size_t(n) + 7) / 8;
    if (n < 0 || value_stride < k / 2 || scale_stride < groups || (n && (!values || !scales)) ||
        panel_begin > panel_end || panel_end > panels ||
        out.values.size() != panels * groups * 128 || out.scales.size() != panels * groups * 8)
        throw std::invalid_argument("invalid MXFP4 weight panels/input");
    bool biased_dot_safe = true;
    for (size_t p = panel_begin; p < panel_end; ++p)
        for (int g = 0; g < groups; ++g)
            for (int j = 0; j < 8; ++j) {
                const size_t row = p * 8 + j;
                const size_t off = p * groups + g;
                const uint8_t e = row < size_t(n) ? scales[row * scale_stride + g] : 127;
                if (e == 255) throw std::invalid_argument("MXFP4 NaN scale (E8M0 code 255)");
                biased_dot_safe &= e >= 2 && e <= 232;
                const uint8_t exponent = uint8_t(e + 22);
                out.scales[off * 8 + j] = uint8_t((exponent >> 1) | (exponent << 7));
                for (int step = 0; step < 4; ++step)
                    for (int i = 0; i < 4; ++i) {
                        auto code = [&](int kk) {
                            return row < size_t(n)
                                ? (values[row * value_stride + kk / 2] >> (4 * (kk % 2))) & 15 : 0;
                        };
                        out.values[off * 128 + step * 32 + j * 4 + i] =
                            uint8_t(code(g * 32 + step * 8 + i) |
                                    (code(g * 32 + step * 8 + i + 4) << 4));
                    }
            }
    return biased_dot_safe;
}

PackedWeights pack_weights_strided(int n, int k, const uint8_t* values, const uint8_t* scales,
                                   int value_stride, int scale_stride) {
    auto out = allocate_packed_weights(n, k);
    out.biased_dot_safe = pack_weight_panels(out, values, scales, value_stride, scale_stride,
                                           0, (size_t(n) + 7) / 8);
    return out;
}

void repack_npu_panels(const PackedWeights& source, uint8_t* values, uint8_t* scales,
                       size_t panel_begin, size_t panel_end) {
    const size_t panels = (size_t(source.n) + 7) / 8;
    const int groups = source.k / 32;
    if (source.n < 0 || source.k <= 0 || source.k % 32 || panel_begin > panel_end || panel_end > panels ||
        source.values.size() != panels * groups * 128 || source.scales.size() != panels * groups * 8 ||
        (panel_begin != panel_end && (!values || !scales)))
        throw std::invalid_argument("invalid MXFP4 NPU repack range/buffers");
    if (panel_begin == panel_end) return;
    // Shuffle into worker-local ordinary memory, then stream whole compressed
    // panels into the registered ring. Fine-grained stores into pinned memory
    // reduce measured H2D bandwidth even when the device decoder is faster.
    // H=5120 uses 21.25 KiB per worker; no expanded or second model weights.
    thread_local std::vector<uint8_t> compressed_panel;
    if (compressed_panel.size() < size_t(groups) * 136)
        compressed_panel.resize(size_t(groups) * 136);
    auto* staged_values = compressed_panel.data();
    auto* staged_scales = compressed_panel.data() + size_t(groups) * 128;
    const auto low_mask = vdupq_n_u8(15);
    const auto high_mask = vdupq_n_u8(240);
    // Signed ranks use the NPU GEMM's half-bit correction for magnitudes 5..7.
    // Reserve rank -8 for negative zero so BF16 export stays bit-exact.
    static constexpr uint8_t rank_codes[16] =
        {0, 1, 2, 3, 4, 5, 6, 7, 8, 15, 14, 13, 12, 11, 10, 9};
    const auto rank = vld1q_u8(rank_codes);
    for (size_t p = panel_begin; p < panel_end; ++p) {
        for (int g = 0; g < groups; ++g) {
            const auto* src = source.values.data() + (p * groups + g) * 128;
            const int first = g / 32 * 32, width = std::min(32, groups-first);
            auto* tile = staged_values + first*128;
            // Four packed K8 words -> one contiguous 16-byte K32 group per
            // output row. All intermediates remain compressed in registers.
            for (int half = 0; half < 8; half += 4) {
                uint32x4_t step[4];
                for (int s = 0; s < 4; ++s) {
                    const auto codes = vld1q_u8(src + s * 32 + half * 4);
                    const auto raw = vorrq_u8(vqtbl1q_u8(rank, vandq_u8(codes, low_mask)),
                                             vshlq_n_u8(vqtbl1q_u8(rank, vshrq_n_u8(codes, 4)), 4));
                    const auto even = vuzp1q_u8(raw, raw), odd = vuzp2q_u8(raw, raw);
                    const auto lo = vorrq_u8(vandq_u8(even, low_mask), vshlq_n_u8(odd, 4));
                    const auto hi = vorrq_u8(vshrq_n_u8(even, 4), vandq_u8(odd, high_mask));
                    step[s] = vreinterpretq_u32_u16(vzip1q_u16(vreinterpretq_u16_u8(lo), vreinterpretq_u16_u8(hi)));
                }
                const auto a = vreinterpretq_u64_u32(vzip1q_u32(step[0], step[1]));
                const auto b = vreinterpretq_u64_u32(vzip1q_u32(step[2], step[3]));
                const auto c = vreinterpretq_u64_u32(vzip2q_u32(step[0], step[1]));
                const auto d = vreinterpretq_u64_u32(vzip2q_u32(step[2], step[3]));
                vst1q_u8(tile + ((half+0)*width+g-first)*16, vreinterpretq_u8_u64(vzip1q_u64(a,b)));
                vst1q_u8(tile + ((half+1)*width+g-first)*16, vreinterpretq_u8_u64(vzip2q_u64(a,b)));
                vst1q_u8(tile + ((half+2)*width+g-first)*16, vreinterpretq_u8_u64(vzip1q_u64(c,d)));
                vst1q_u8(tile + ((half+3)*width+g-first)*16, vreinterpretq_u8_u64(vzip2q_u64(c,d)));
            }
            const auto encoded = vld1_u8(source.scales.data() + (p * groups + g) * 8);
            const auto exponent = vsub_u8(vorr_u8(vshl_n_u8(encoded,1),vshr_n_u8(encoded,7)),vdup_n_u8(23));
            uint8_t lane[8];
            vst1_u8(lane,exponent);
            for (int r = 0; r < 8; ++r) staged_scales[first*8+r*width+g-first] = lane[r];
        }
        std::memcpy(values + p * groups * 128, staged_values, size_t(groups) * 128);
        std::memcpy(scales + p * groups * 8, staged_scales, size_t(groups) * 8);
    }
}

void repack_npu_grouped_tiles(const PackedWeights& source, uint8_t* packed_dst,
                              uint8_t* scales_dst, size_t total_k, size_t k_offset,
                              size_t tile_begin, size_t tile_end) {
    if (source.n < 0 || source.n % 16 != 0 || source.k <= 0 || source.k % 32 != 0 ||
        total_k < size_t(source.k) || total_k % 32 != 0 || k_offset % 32 != 0 ||
        k_offset + size_t(source.k) > total_k)
        throw std::invalid_argument("invalid MXFP4 grouped NPU repack geometry");
    const size_t tiles = size_t(source.n) / 16;
    const size_t groups = size_t(source.k) / 32;
    const size_t total_groups = total_k / 32;
    if (tile_begin > tile_end || tile_end > tiles ||
        source.values.size() != tiles * 2 * groups * 128 ||
        source.scales.size() != tiles * 2 * groups * 8 ||
        (tile_begin != tile_end && (!packed_dst || !scales_dst)))
        throw std::invalid_argument("invalid MXFP4 grouped NPU repack range/buffers");
    if (tile_begin == tile_end) return;

    // Exact match to sglang MXFP4WeightPacker (mxfp4_weight.py / mxfp4_weight.asc):
    //   rank[8] (-0) maps to 0; compact s2 encodes FP16 high byte of S/2 (normal
    //   E>=114: 4*(E-113); subnormal 104<=E<114: 4*(E-113)+168).
    static constexpr uint8_t grouped_rank[16] =
        {0, 1, 2, 3, 4, 5, 6, 7, 0, 15, 14, 13, 12, 11, 10, 9};
    static constexpr uint8_t tr4x4_idx[16] =
        {0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15};
    const auto rank_lut = vld1q_u8(grouped_rank);
    const auto tr4x4 = vld1q_u8(tr4x4_idx);
    const auto low_mask = vdupq_n_u8(15);
    const auto c22 = vdupq_n_u8(22);
    const auto c104 = vdupq_n_u8(104);
    const auto c113 = vdupq_n_u8(113);
    const auto c114 = vdupq_n_u8(114);
    const auto c143 = vdupq_n_u8(143);
    const auto c168 = vdupq_n_u8(168);

    thread_local std::vector<uint8_t> tile_packed;
    thread_local std::vector<uint8_t> tile_scales;
    const size_t tile_packed_bytes = size_t(source.k) * 8;
    const size_t tile_scale_bytes = groups * 16;
    if (tile_packed.size() < tile_packed_bytes) tile_packed.resize(tile_packed_bytes);
    if (tile_scales.size() < tile_scale_bytes) tile_scales.resize(tile_scale_bytes);

    auto* out_p = tile_packed.data();
    auto* out_s = tile_scales.data();

    auto pack_half = [&](const uint8_t* st, uint8x16_t& lo_out, uint8x16_t& hi_out) {
        const uint8x16_t r0 = vld1q_u8(st);
        const uint8x16_t r1 = vld1q_u8(st + 16);
        const uint8x16_t l0t = vqtbl1q_u8(vqtbl1q_u8(rank_lut, vandq_u8(r0, low_mask)), tr4x4);
        const uint8x16_t l1t = vqtbl1q_u8(vqtbl1q_u8(rank_lut, vandq_u8(r1, low_mask)), tr4x4);
        const uint8x16_t h0t = vqtbl1q_u8(vqtbl1q_u8(rank_lut, vshrq_n_u8(r0, 4)), tr4x4);
        const uint8x16_t h1t = vqtbl1q_u8(vqtbl1q_u8(rank_lut, vshrq_n_u8(r1, 4)), tr4x4);
        const uint8x16_t lp = vorrq_u8(vuzp1q_u8(l0t, l1t), vshlq_n_u8(vuzp2q_u8(l0t, l1t), 4));
        const uint8x16_t hp = vorrq_u8(vuzp1q_u8(h0t, h1t), vshlq_n_u8(vuzp2q_u8(h0t, h1t), 4));
        lo_out = vreinterpretq_u8_u16(
            vzip1q_u16(vreinterpretq_u16_u8(lp), vreinterpretq_u16_u8(vextq_u8(lp, lp, 8))));
        hi_out = vreinterpretq_u8_u16(
            vzip1q_u16(vreinterpretq_u16_u8(hp), vreinterpretq_u16_u8(vextq_u8(hp, hp, 8))));
    };

    for (size_t nt = tile_begin; nt < tile_end; ++nt) {
        const size_t p0 = nt * 2;
        const size_t p1 = p0 + 1;
        const uint8_t* s0_base = source.scales.data() + p0 * groups * 8;
        const uint8_t* s1_base = source.scales.data() + p1 * groups * 8;
        const uint8_t* v0_base = source.values.data() + p0 * groups * 128;
        const uint8_t* v1_base = source.values.data() + p1 * groups * 128;
        uint8x16_t any_bad = vdupq_n_u8(0);
        for (size_t g = 0; g < groups; ++g) {
            const uint8x16_t enc = vcombine_u8(vld1_u8(s0_base + g * 8), vld1_u8(s1_base + g * 8));
            const uint8x16_t e = vsubq_u8(vorrq_u8(vshlq_n_u8(enc, 1), vshrq_n_u8(enc, 7)), c22);
            any_bad = vorrq_u8(any_bad, vorrq_u8(vcltq_u8(e, c104), vcgtq_u8(e, c143)));
            const uint8x16_t s2 = vaddq_u8(
                vshlq_n_u8(vsubq_u8(e, c113), 2), vandq_u8(vcltq_u8(e, c114), c168));
            vst1q_u8(out_s + g * 16, s2);

            for (int step = 0; step < 4; ++step) {
                uint8x16_t lo_a, hi_a, lo_b, hi_b;
                pack_half(v0_base + g * 128 + step * 32, lo_a, hi_a);
                pack_half(v1_base + g * 128 + step * 32, lo_b, hi_b);
                const uint32x4_t la = vreinterpretq_u32_u8(lo_a), lb = vreinterpretq_u32_u8(lo_b);
                const uint32x4_t ha = vreinterpretq_u32_u8(hi_a), hb = vreinterpretq_u32_u8(hi_b);
                uint8_t* dst_lo = out_p + (g * 32 + step * 8) * 8;
                uint8_t* dst_hi = dst_lo + 32;
                vst1q_u32(reinterpret_cast<uint32_t*>(dst_lo), vzip1q_u32(la, lb));
                vst1q_u32(reinterpret_cast<uint32_t*>(dst_lo + 16), vzip2q_u32(la, lb));
                vst1q_u32(reinterpret_cast<uint32_t*>(dst_hi), vzip1q_u32(ha, hb));
                vst1q_u32(reinterpret_cast<uint32_t*>(dst_hi + 16), vzip2q_u32(ha, hb));
            }
        }
        if (vmaxvq_u8(any_bad) != 0) {
            for (size_t g = 0; g < groups; ++g) {
                for (int half = 0; half < 2; ++half) {
                    const uint8_t* src_s = (half == 0 ? s0_base : s1_base) + g * 8;
                    for (int j = 0; j < 8; ++j) {
                        const uint8_t enc = src_s[j];
                        const uint8_t e = uint8_t(((enc << 1) | (enc >> 7)) - 22);
                        if (e < 104 || e > 143) {
                            throw std::invalid_argument(
                                "MXFP4 grouped NPU scale exponent out of [104, 143]: " + std::to_string(e));
                        }
                    }
                }
            }
        }
        std::memcpy(packed_dst + nt * total_k * 8 + k_offset * 8, out_p, tile_packed_bytes);
        std::memcpy(scales_dst + nt * total_groups * 16 + (k_offset / 32) * 16, out_s, tile_scale_bytes);
    }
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
    gemm_view(a.m, b.n, a.k, a.values.data(), a.scales.data(), b, 0, c, ldc, kernel);
}

void gemm_view(int m, int n, int k, const int8_t* aq, const float* ad,
               const PackedWeights& b, int n_begin, float* c, int ldc, Kernel kernel) {
    if (m < 0 || n < 0 || k != b.k || n_begin < 0 || n_begin % 8 ||
        n > b.n - n_begin || ldc < n) throw std::invalid_argument("invalid MXFP4 GEMM view");
    if (!m || !n) return;
    if (kernel == Kernel::Baseline) compute<false>(m, n, k, aq, ad, b, n_begin, c, ldc);
    else compute<true>(m, n, k, aq, ad, b, n_begin, c, ldc);
}

void resize_activations(PackedActivations& a, int m, int k) {
    check_k(k);
    if (m < 0) throw std::invalid_argument("negative activation rows");
    a.m = m; a.k = k;
    const size_t padded = size_t(m) + (m % 4 == 3);
    a.values.resize(padded * k);
    a.scales.resize(padded * (k / 32));
}

void quantize_block32(const float* x, int8_t* q, float* scale) {
    float32x4_t v[8];
    auto maximum = vdupq_n_f32(0);
    for (int j = 0; j < 8; ++j) {
        v[j] = vld1q_f32(x + j * 4);
        maximum = vmaxq_f32(maximum, vabsq_f32(v[j]));
    }
    *scale = vmaxvq_f32(maximum) / 127.f;
    const float inv = *scale == 0 ? 0 : 1.f / *scale;
    for (int j = 0; j < 8; j += 2) {
        const auto q0 = vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v[j], inv)));
        const auto q1 = vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v[j + 1], inv)));
        vst1_s8(q + j * 4, vqmovn_s16(vcombine_s16(q0, q1)));
    }
}

void store_activation_block(PackedActivations& a, int row, int g, const int8_t* q, float d) {
    const int tile = row / 4 * 4, rows = std::min(4, a.m - tile), s = storage_rows(rows);
    a.scales[size_t(tile) * (a.k / 32) + g * s + row % 4] = d;
    for (int j = 0; j < 8; ++j)
        std::memcpy(a.values.data() + size_t(tile) * a.k + g * s * 32 + j * s * 4 + row % 4 * 4,
                    q + j * 4, 4);
}

void pack_quantized_rows(PackedActivations& a, int m, int k, const int8_t* q, const float* d, const int* rows) {
    resize_activations(a, m, k);
    const int groups = k / 32;
    auto* dst_q = a.values.data();
    auto* dst_d = a.scales.data();
    for (int tile = 0; tile < m; tile += 4) {
        const int cnt = std::min(4, m - tile);
        if (cnt == 1) {
            const size_t src_row = size_t(rows[tile]);
            std::memcpy(dst_q + size_t(tile) * k, q + src_row * k, size_t(k));
            std::memcpy(dst_d + size_t(tile) * groups, d + src_row * groups, size_t(groups) * sizeof(float));
        } else if (cnt == 2) {
            const int8_t* r0 = q + size_t(rows[tile]) * k;
            const int8_t* r1 = q + size_t(rows[tile + 1]) * k;
            const float* d0 = d + size_t(rows[tile]) * groups;
            const float* d1 = d + size_t(rows[tile + 1]) * groups;
            int8_t* out_q = dst_q + size_t(tile) * k;
            float* out_d = dst_d + size_t(tile) * groups;
            for (int g = 0; g < groups; ++g) {
                out_d[g * 2] = d0[g];
                out_d[g * 2 + 1] = d1[g];
                uint32x4x2_t w0, w1;
                w0.val[0] = vreinterpretq_u32_s8(vld1q_s8(r0 + g * 32));
                w0.val[1] = vreinterpretq_u32_s8(vld1q_s8(r1 + g * 32));
                w1.val[0] = vreinterpretq_u32_s8(vld1q_s8(r0 + g * 32 + 16));
                w1.val[1] = vreinterpretq_u32_s8(vld1q_s8(r1 + g * 32 + 16));
                vst2q_u32(reinterpret_cast<uint32_t*>(out_q + g * 64), w0);
                vst2q_u32(reinterpret_cast<uint32_t*>(out_q + g * 64 + 32), w1);
            }
        } else {
            const int8_t* r0 = q + size_t(rows[tile]) * k;
            const int8_t* r1 = q + size_t(rows[tile + 1]) * k;
            const int8_t* r2 = q + size_t(rows[tile + 2]) * k;
            const int8_t* r3 = cnt == 4 ? q + size_t(rows[tile + 3]) * k : nullptr;
            const float* d0 = d + size_t(rows[tile]) * groups;
            const float* d1 = d + size_t(rows[tile + 1]) * groups;
            const float* d2 = d + size_t(rows[tile + 2]) * groups;
            const float* d3 = cnt == 4 ? d + size_t(rows[tile + 3]) * groups : nullptr;
            int8_t* out_q = dst_q + size_t(tile) * k;
            float* out_d = dst_d + size_t(tile) * groups;
            const uint32x4_t zero = vdupq_n_u32(0);
            for (int g = 0; g < groups; ++g) {
                out_d[g * 4] = d0[g];
                out_d[g * 4 + 1] = d1[g];
                out_d[g * 4 + 2] = d2[g];
                out_d[g * 4 + 3] = d3 ? d3[g] : 0.f;
                uint32x4x4_t w0, w1;
                w0.val[0] = vreinterpretq_u32_s8(vld1q_s8(r0 + g * 32));
                w0.val[1] = vreinterpretq_u32_s8(vld1q_s8(r1 + g * 32));
                w0.val[2] = vreinterpretq_u32_s8(vld1q_s8(r2 + g * 32));
                w0.val[3] = r3 ? vreinterpretq_u32_s8(vld1q_s8(r3 + g * 32)) : zero;
                w1.val[0] = vreinterpretq_u32_s8(vld1q_s8(r0 + g * 32 + 16));
                w1.val[1] = vreinterpretq_u32_s8(vld1q_s8(r1 + g * 32 + 16));
                w1.val[2] = vreinterpretq_u32_s8(vld1q_s8(r2 + g * 32 + 16));
                w1.val[3] = r3 ? vreinterpretq_u32_s8(vld1q_s8(r3 + g * 32 + 16)) : zero;
                vst4q_u32(reinterpret_cast<uint32_t*>(out_q + g * 128), w0);
                vst4q_u32(reinterpret_cast<uint32_t*>(out_q + g * 128 + 64), w1);
            }
        }
    }
}
}  // namespace mxfp4
