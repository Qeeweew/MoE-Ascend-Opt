#pragma once
#include "moe_types.h"
#include <arm_neon.h>

namespace cpu_moe {
inline float32x4_t bf16_round(float32x4_t x) {
    auto bits = vreinterpretq_u32_f32(x);
    auto odd = vandq_u32(vshrq_n_u32(bits, 16), vdupq_n_u32(1));
    bits = vaddq_u32(bits, vaddq_u32(vdupq_n_u32(0x7fff), odd));
    return vreinterpretq_f32_u32(vandq_u32(bits, vdupq_n_u32(0xffff0000u)));
}

// Range-reduced NEON exponential, same polynomial as the existing CPU SiLU.
// Sigmoid is evaluated on abs(gate) so the exponential argument is <=0.
inline float32x4_t exp_negative(float32x4_t x) {
    x = vmaxq_f32(x, vdupq_n_f32(-80.f));
    const auto r = vdupq_n_f32(0x1.8p23f);
    const auto z = vfmaq_n_f32(r, x, 0x1.715476p+0f);
    const auto n = vsubq_f32(z, r);
    auto b = vfmsq_n_f32(x, n, 0x1.62e4p-1f);
    b = vfmsq_n_f32(b, n, 0x1.7f7d1cp-20f);
    const auto e = vshlq_n_u32(vreinterpretq_u32_f32(z), 23);
    const auto k = vreinterpretq_f32_u32(vaddq_u32(e, vdupq_n_u32(0x3f800000)));
    const auto u = vmulq_f32(b, b);
    const auto p0 = vfmaq_n_f32(vdupq_n_f32(0x1.fffdb6p-2f), b, 0x1.555e66p-3f);
    const auto p1 = vfmaq_n_f32(vdupq_n_f32(0x1.573e2ep-5f), b, 0x1.0e4020p-7f);
    const auto j = vfmaq_f32(vmulq_n_f32(b, 0x1.ffffecp-1f), vfmaq_f32(p0, p1, u), u);
    return vfmaq_f32(k, j, k);
}

inline float32x4_t clipped_swiglu(float32x4_t a, float32x4_t b, float limit) {
    const auto one = vdupq_n_f32(1);
    if (limit > 0.f && finite_float(limit)) {
        a = vminq_f32(a, vdupq_n_f32(limit));
        b = vmaxq_f32(vminq_f32(b, vdupq_n_f32(limit)), vdupq_n_f32(-limit));
    }
    const auto e = exp_negative(vnegq_f32(vabsq_f32(a)));
    const auto sigmoid = vdivq_f32(vbslq_f32(vcltq_f32(a, vdupq_n_f32(0)), e, one), vaddq_f32(one, e));
    return vmulq_f32(vmulq_f32(a, sigmoid), b);
}
}  // namespace cpu_moe
