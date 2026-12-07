#pragma once

#include <cstddef>
#include <cstdint>

// Private Kunpeng SDOT schedules. Explicit register assignment keeps FP32
// accumulators resident across K groups and prevents GCC from hoisting the
// entire group's decoded weights. All weights are decoded just before use.
namespace mxfp4 {
namespace {

alignas(16) constexpr int8_t fp4_lut[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
alignas(16) constexpr uint8_t scale_shuffle[32] = {
    255, 255, 0, 0, 255, 255, 1, 1, 255, 255, 2, 2, 255, 255, 3, 3,
    255, 255, 4, 4, 255, 255, 5, 5, 255, 255, 6, 6, 255, 255, 7, 7};

#define MX_ZERO_OUT \
    "movi v0.4s, #0\n" "movi v1.4s, #0\n" "movi v2.4s, #0\n" "movi v3.4s, #0\n" \
    "movi v4.4s, #0\n" "movi v5.4s, #0\n" "movi v6.4s, #0\n" "movi v7.4s, #0\n"
#define MX_ZERO_DOT \
    "movi v8.4s, #0\n" "movi v9.4s, #0\n" "movi v10.4s, #0\n" "movi v11.4s, #0\n" \
    "movi v12.4s, #0\n" "movi v13.4s, #0\n" "movi v14.4s, #0\n" "movi v15.4s, #0\n"
#define MX_CLOBBERS \
    "cc", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", \
    "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", \
    "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31"
// Invert ROR8(E+22,1), modulo 256, for the general finite-exponent path.
#define MX_RAW_E8M0 \
    "shl v18.8b, v26.8b, #1\n" "ushr v26.8b, v26.8b, #7\n" \
    "orr v26.8b, v26.8b, v18.8b\n" "sub v26.8b, v26.8b, v31.8b\n"
// Input lanes hold raw E8M0 << 23. E>=2 becomes (E-1)<<23; E=0/1
// becomes the exact FP32 subnormal (E+1)<<21. All conversion stays in registers.
#define MX_HALF_SCALE(REG) \
    "cmhs v18.4s, v29.4s, v" #REG ".4s\n" \
    "ushr v19.4s, v" #REG ".4s, #2\n" \
    "sub v" #REG ".4s, v" #REG ".4s, v29.4s\n" \
    "add v19.4s, v19.4s, v30.4s\n" \
    "bit v" #REG ".16b, v19.16b, v18.16b\n"
#define MX_DECODE8 \
    "and v20.16b, v18.16b, v17.16b\n" "ushr v22.16b, v18.16b, #4\n" \
    "and v21.16b, v19.16b, v17.16b\n" "ushr v23.16b, v19.16b, #4\n" \
    "tbl v20.16b, {v16.16b}, v20.16b\n" "tbl v22.16b, {v16.16b}, v22.16b\n" \
    "tbl v21.16b, {v16.16b}, v21.16b\n" "tbl v23.16b, {v16.16b}, v23.16b\n"
#define MX_DOT4(ROW, LO, HI, LANE) \
    "sdot v" #LO ".4s, v20.16b, v24.4b[" #LANE "]\n" \
    "sdot v" #HI ".4s, v21.16b, v24.4b[" #LANE "]\n"
#define MX_DOT4_H(ROW, LO, HI, LANE) \
    "sdot v" #LO ".4s, v22.16b, v25.4b[" #LANE "]\n" \
    "sdot v" #HI ".4s, v23.16b, v25.4b[" #LANE "]\n"
#define MX_SCALE4(OUT0, OUT1, DOT0, DOT1, LANE) \
    "scvtf v" #DOT0 ".4s, v" #DOT0 ".4s\n" \
    "scvtf v" #DOT1 ".4s, v" #DOT1 ".4s\n" \
    "fmul v" #DOT0 ".4s, v" #DOT0 ".4s, v28.s[" #LANE "]\n" \
    "fmul v" #DOT1 ".4s, v" #DOT1 ".4s, v28.s[" #LANE "]\n" \
    "fmla v" #OUT0 ".4s, v" #DOT0 ".4s, v26.4s\n" \
    "fmla v" #OUT1 ".4s, v" #DOT1 ".4s, v27.4s\n"

template<int R>
__attribute__((noinline))
void tile_rx8_sdot(int groups, const int8_t* a, const float* as,
                   const uint8_t* b, const uint8_t* bs, float* c, int ldc) {
    static_assert(R >= 1 && R <= 4, "invalid MXFP4 microkernel row count");
    const intptr_t stride = intptr_t(ldc) * sizeof(float);
    const intptr_t pf = (groups <= 32) ? 512 : 1536;
    const intptr_t pf2 = pf + 64;
    asm volatile(
        "ldr q16, [%[lut]]\n" "movi v17.16b, #15\n"
        "movi v29.4s, #0x80, lsl #16\n" "movi v30.4s, #0x20, lsl #16\n"
        "movi v31.8b, #22\n"
        MX_ZERO_OUT
        "1:\n"
        "prfm pldl1keep, [%[b], %[pf]]\n" "prfm pldl1keep, [%[b], %[pf2]]\n"
        "prfm pldl1keep, [%[bs], #128]\n"
        "movi v8.4s, #0\n" "movi v9.4s, #0\n"
        "movi v10.4s, #0\n" "movi v11.4s, #0\n"
        ".if %c[rows] > 2\n" "movi v12.4s, #0\n" "movi v13.4s, #0\n" ".endif\n"
        ".if %c[rows] > 3\n" "movi v14.4s, #0\n" "movi v15.4s, #0\n" ".endif\n"
        ".rept 4\n"
        "ldp q18, q19, [%[b]], #32\n"
        ".if %c[rows] == 1\n" "ldr d24, [%[a]], #8\n"
        ".elseif %c[rows] == 2\n" "ldr q24, [%[a]], #16\n"
        ".else\n" "ldp q24, q25, [%[a]], #32\n" ".endif\n"
        MX_DECODE8
        MX_DOT4(0, 8, 9, 0)
        ".if %c[rows] > 1\n" MX_DOT4(1, 10, 11, 1) ".endif\n"
        ".if %c[rows] > 2\n" MX_DOT4(2, 12, 13, 2) ".endif\n"
        ".if %c[rows] > 3\n" MX_DOT4(3, 14, 15, 3) ".endif\n"
        ".if %c[rows] == 1\n"
        "sdot v10.4s, v22.16b, v24.4b[1]\n" "sdot v11.4s, v23.16b, v24.4b[1]\n"
        ".elseif %c[rows] == 2\n"
        "sdot v8.4s, v22.16b, v24.4b[2]\n" "sdot v9.4s, v23.16b, v24.4b[2]\n"
        "sdot v10.4s, v22.16b, v24.4b[3]\n" "sdot v11.4s, v23.16b, v24.4b[3]\n"
        ".else\n"
        MX_DOT4_H(0, 8, 9, 0) MX_DOT4_H(1, 10, 11, 1) MX_DOT4_H(2, 12, 13, 2)
        ".if %c[rows] > 3\n" MX_DOT4_H(3, 14, 15, 3) ".endif\n"
        ".endif\n"
        ".endr\n"
        ".if %c[rows] == 1\n"
        "add v8.4s, v8.4s, v10.4s\n" "add v9.4s, v9.4s, v11.4s\n"
        "ldr s28, [%[as]], #4\n"
        ".elseif %c[rows] == 2\n" "ldr d28, [%[as]], #8\n"
        ".else\n" "ldr q28, [%[as]], #16\n" ".endif\n"
        "ldr d26, [%[bs]], #8\n" MX_RAW_E8M0
        "ushll v26.8h, v26.8b, #7\n"
        "shll2 v27.4s, v26.8h, #16\n" "shll v26.4s, v26.4h, #16\n"
        MX_HALF_SCALE(26) MX_HALF_SCALE(27)
        MX_SCALE4(0, 1, 8, 9, 0)
        ".if %c[rows] > 1\n" MX_SCALE4(2, 3, 10, 11, 1) ".endif\n"
        ".if %c[rows] > 2\n" MX_SCALE4(4, 5, 12, 13, 2) ".endif\n"
        ".if %c[rows] > 3\n" MX_SCALE4(6, 7, 14, 15, 3) ".endif\n"
        "subs %w[g], %w[g], #1\n" "b.ne 1b\n"
        "stp q0, q1, [%[c]]\n"
        ".if %c[rows] > 1\n" "add %[c], %[c], %[stride]\n" "stp q2, q3, [%[c]]\n" ".endif\n"
        ".if %c[rows] > 2\n" "add %[c], %[c], %[stride]\n" "stp q4, q5, [%[c]]\n" ".endif\n"
        ".if %c[rows] > 3\n" "add %[c], %[c], %[stride]\n" "stp q6, q7, [%[c]]\n" ".endif\n"
        : [a] "+&r"(a), [as] "+&r"(as), [b] "+&r"(b), [bs] "+&r"(bs), [g] "+&r"(groups), [c] "+&r"(c)
        : [lut] "r"(fp4_lut), [stride] "r"(stride), [pf] "r"(pf), [pf2] "r"(pf2), [rows] "i"(R) : MX_CLOBBERS);
}

#define MX_BIAS_SCALE4(OUT0, OUT1, DOT0, DOT1, LANE) \
    "fsub v" #DOT0 ".4s, v" #DOT0 ".4s, v26.4s\n" \
    "fsub v" #DOT1 ".4s, v" #DOT1 ".4s, v27.4s\n" \
    "fmla v" #OUT0 ".4s, v" #DOT0 ".4s, v24.s[" #LANE "]\n" \
    "fmla v" #OUT1 ".4s, v" #DOT1 ".4s, v24.s[" #LANE "]\n"

template<int R>
__attribute__((noinline))
void tile_rx8_bias_sdot(int groups, const int8_t* a, const float* as,
                   const uint8_t* b, const uint8_t* bs, float* c, int ldc) {
    static_assert(R >= 1 && R <= 4, "invalid MXFP4 microkernel row count");
    const intptr_t stride = intptr_t(ldc) * sizeof(float);
    const intptr_t pf = (groups <= 32) ? 512 : 1536;
    const intptr_t pf2 = pf + 64;
    asm volatile(
        "ldr q16, [%[lut]]\n" "movi v17.16b, #15\n"
        // Encoded bytes contain the exponent of T=1.5*2^(E-105), rotated
        // so TBL and BIF can place it directly into FP32 without widening.
        "ldp q29, q28, [%[scale_indices]]\n"
        "movi v30.4s, #0x80, lsl #16\n" "orr v30.4s, #0x7f, lsl #24\n"
        "movi v31.4s, #0x40, lsl #16\n"
        MX_ZERO_OUT
        "1:\n"
        "prfm pldl1keep, [%[b], %[pf]]\n" "prfm pldl1keep, [%[b], %[pf2]]\n"
        "prfm pldl1keep, [%[bs], #64]\n"
        "ldr d26, [%[bs]], #8\n"
        "tbl v27.16b, {v26.16b}, v28.16b\n" "tbl v26.16b, {v26.16b}, v29.16b\n"
        "bif v26.16b, v31.16b, v30.16b\n" "bif v27.16b, v31.16b, v30.16b\n"
        "mov v8.16b, v26.16b\n" "mov v9.16b, v27.16b\n"
        ".if %c[rows] == 1\n" "movi v10.4s, #0\n" "movi v11.4s, #0\n"
        ".else\n" "mov v10.16b, v26.16b\n" "mov v11.16b, v27.16b\n" ".endif\n"
        ".if %c[rows] > 2\n" "mov v12.16b, v26.16b\n" "mov v13.16b, v27.16b\n" ".endif\n"
        ".if %c[rows] > 3\n" "mov v14.16b, v26.16b\n" "mov v15.16b, v27.16b\n" ".endif\n"
        ".rept 4\n"
        "ldp q18, q19, [%[b]], #32\n"
        ".if %c[rows] == 1\n" "ldr d24, [%[a]], #8\n"
        ".elseif %c[rows] == 2\n" "ldr q24, [%[a]], #16\n"
        ".else\n" "ldp q24, q25, [%[a]], #32\n" ".endif\n"
        MX_DECODE8
        MX_DOT4(0, 8, 9, 0)
        ".if %c[rows] > 1\n" MX_DOT4(1, 10, 11, 1) ".endif\n"
        ".if %c[rows] > 2\n" MX_DOT4(2, 12, 13, 2) ".endif\n"
        ".if %c[rows] > 3\n" MX_DOT4(3, 14, 15, 3) ".endif\n"
        ".if %c[rows] == 1\n"
        "sdot v10.4s, v22.16b, v24.4b[1]\n" "sdot v11.4s, v23.16b, v24.4b[1]\n"
        ".elseif %c[rows] == 2\n"
        "sdot v8.4s, v22.16b, v24.4b[2]\n" "sdot v9.4s, v23.16b, v24.4b[2]\n"
        "sdot v10.4s, v22.16b, v24.4b[3]\n" "sdot v11.4s, v23.16b, v24.4b[3]\n"
        ".else\n"
        MX_DOT4_H(0, 8, 9, 0) MX_DOT4_H(1, 10, 11, 1) MX_DOT4_H(2, 12, 13, 2)
        ".if %c[rows] > 3\n" MX_DOT4_H(3, 14, 15, 3) ".endif\n"
        ".endif\n"
        ".endr\n"
        ".if %c[rows] == 1\n"
        "add v8.4s, v8.4s, v10.4s\n" "add v9.4s, v9.4s, v11.4s\n"
        "ldr s24, [%[as]], #4\n"
        ".elseif %c[rows] == 2\n" "ldr d24, [%[as]], #8\n"
        ".else\n" "ldr q24, [%[as]], #16\n" ".endif\n"
        MX_BIAS_SCALE4(0, 1, 8, 9, 0)
        ".if %c[rows] > 1\n" MX_BIAS_SCALE4(2, 3, 10, 11, 1) ".endif\n"
        ".if %c[rows] > 2\n" MX_BIAS_SCALE4(4, 5, 12, 13, 2) ".endif\n"
        ".if %c[rows] > 3\n" MX_BIAS_SCALE4(6, 7, 14, 15, 3) ".endif\n"
        "subs %w[g], %w[g], #1\n" "b.ne 1b\n"
        "stp q0, q1, [%[c]]\n"
        ".if %c[rows] > 1\n" "add %[c], %[c], %[stride]\n" "stp q2, q3, [%[c]]\n" ".endif\n"
        ".if %c[rows] > 2\n" "add %[c], %[c], %[stride]\n" "stp q4, q5, [%[c]]\n" ".endif\n"
        ".if %c[rows] > 3\n" "add %[c], %[c], %[stride]\n" "stp q6, q7, [%[c]]\n" ".endif\n"
        : [a] "+&r"(a), [as] "+&r"(as), [b] "+&r"(b), [bs] "+&r"(bs), [g] "+&r"(groups), [c] "+&r"(c)
        : [lut] "r"(fp4_lut), [scale_indices] "r"(scale_shuffle), [stride] "r"(stride), [pf] "r"(pf), [pf2] "r"(pf2), [rows] "i"(R) : MX_CLOBBERS);
}

#undef MX_BIAS_SCALE4

#define MX_DOT8(DOT, AREG, LANE, BREG) \
    "sdot v" #DOT ".4s, v" #BREG ".16b, v" #AREG ".4b[" #LANE "]\n"
#define MX_SCALE8(OUT, DOT, AREG, LANE) \
    "scvtf v" #DOT ".4s, v" #DOT ".4s\n" \
    "fmul v" #DOT ".4s, v" #DOT ".4s, v" #AREG ".s[" #LANE "]\n" \
    "fmla v" #OUT ".4s, v" #DOT ".4s, v26.4s\n"

// MR=5..8 shares each decoded weight across the first four rows and an
// exact 1/2/3/4-row tail. The activation format stays four-row tiled: the
// second tile occupies 1, 2 or 4 lanes (three rows have one padding lane).
// All row/bias conditions are assembler constants, with no runtime branches.
template<int R, bool Biased>
__attribute__((noinline))
void tile_rx4_sdot(int groups, const int8_t* a, const float* as,
                  const uint8_t* b, const uint8_t* bs, float* c, int ldc) {
    static_assert(R >= 5 && R <= 8, "invalid MXFP4 microkernel row count");
    const auto* a4 = a + size_t(groups) * 128;
    const auto* as4 = as + size_t(groups) * 4;
    const intptr_t stride = intptr_t(ldc) * sizeof(float);
    asm volatile(
        "ldr q16, [%[lut]]\n" "movi v17.16b, #15\n"
        ".if %c[bias]\n"
        "ldr q29, [%[scale_indices]]\n"
        "movi v30.4s, #0x80, lsl #16\n" "orr v30.4s, #0x7f, lsl #24\n"
        "movi v31.4s, #0x40, lsl #16\n"
        ".else\n"
        "movi v29.4s, #0x80, lsl #16\n" "movi v30.4s, #0x20, lsl #16\n"
        "movi v31.8b, #22\n"
        ".endif\n"
        MX_ZERO_OUT
        "1:\n"
        // NR4 reads half of each 32-byte step, but still touches both cache
        // lines in the 128-byte group. Prefetch both, far enough ahead to
        // overlap DRAM latency with decoding and SDOT.
        "prfm pldl1keep, [%[b], #2048]\n" "prfm pldl1keep, [%[b], #2112]\n"
        "prfm pldl1keep, [%[bs], #64]\n"
        ".if %c[bias]\n"
        "ldr s26, [%[bs]], #8\n"
        "tbl v26.16b, {v26.16b}, v29.16b\n" "bif v26.16b, v31.16b, v30.16b\n"
        "mov v8.16b, v26.16b\n" "mov v9.16b, v26.16b\n"
        "mov v10.16b, v26.16b\n" "mov v11.16b, v26.16b\n"
        "mov v12.16b, v26.16b\n"
        ".if %c[rows] > 5\n" "mov v13.16b, v26.16b\n" ".endif\n"
        ".if %c[rows] > 6\n" "mov v14.16b, v26.16b\n" ".endif\n"
        ".if %c[rows] > 7\n" "mov v15.16b, v26.16b\n" ".endif\n"
        ".else\n"
        "movi v8.4s, #0\n" "movi v9.4s, #0\n"
        "movi v10.4s, #0\n" "movi v11.4s, #0\n" "movi v12.4s, #0\n"
        ".if %c[rows] > 5\n" "movi v13.4s, #0\n" ".endif\n"
        ".if %c[rows] > 6\n" "movi v14.4s, #0\n" ".endif\n"
        ".if %c[rows] > 7\n" "movi v15.4s, #0\n" ".endif\n"
        ".endif\n"
        ".rept 4\n"
        "ldr q18, [%[b]], #32\n"
        "ldp q24, q25, [%[a]], #32\n"
        ".if %c[rows] == 5\n" "ldr d20, [%[a4]], #8\n"
        ".elseif %c[rows] == 6\n" "ldr q20, [%[a4]], #16\n"
        ".else\n" "ldp q20, q21, [%[a4]], #32\n" ".endif\n"
        "and v22.16b, v18.16b, v17.16b\n" "ushr v23.16b, v18.16b, #4\n"
        "tbl v22.16b, {v16.16b}, v22.16b\n" "tbl v23.16b, {v16.16b}, v23.16b\n"
        MX_DOT8(8, 24, 0, 22) MX_DOT8(9, 24, 1, 22) MX_DOT8(10, 24, 2, 22) MX_DOT8(11, 24, 3, 22)
        MX_DOT8(12, 20, 0, 22)
        ".if %c[rows] > 5\n" MX_DOT8(13, 20, 1, 22) ".endif\n"
        ".if %c[rows] > 6\n" MX_DOT8(14, 20, 2, 22) ".endif\n"
        ".if %c[rows] > 7\n" MX_DOT8(15, 20, 3, 22) ".endif\n"
        MX_DOT8(8, 25, 0, 23) MX_DOT8(9, 25, 1, 23) MX_DOT8(10, 25, 2, 23) MX_DOT8(11, 25, 3, 23)
        ".if %c[rows] == 5\n" MX_DOT8(12, 20, 1, 23)
        ".elseif %c[rows] == 6\n" MX_DOT8(12, 20, 2, 23) MX_DOT8(13, 20, 3, 23)
        ".else\n"
        MX_DOT8(12, 21, 0, 23) MX_DOT8(13, 21, 1, 23) MX_DOT8(14, 21, 2, 23)
        ".if %c[rows] > 7\n" MX_DOT8(15, 21, 3, 23) ".endif\n"
        ".endif\n"
        ".endr\n"
        ".if !%c[bias]\n"
        "ldr s26, [%[bs]], #8\n" MX_RAW_E8M0
        "ushll v26.8h, v26.8b, #7\n"
        "shll v26.4s, v26.4h, #16\n"
        MX_HALF_SCALE(26)
        ".endif\n"
        "ldr q27, [%[as]], #16\n"
        ".if %c[rows] == 5\n" "ldr s28, [%[as4]], #4\n"
        ".elseif %c[rows] == 6\n" "ldr d28, [%[as4]], #8\n"
        ".else\n" "ldr q28, [%[as4]], #16\n" ".endif\n"
#define MX_SCALE_ROWS(OUT, DOT, AREG, LANE) \
        ".if %c[bias]\n" \
        "fsub v" #DOT ".4s, v" #DOT ".4s, v26.4s\n" \
        "fmla v" #OUT ".4s, v" #DOT ".4s, v" #AREG ".s[" #LANE "]\n" \
        ".else\n" MX_SCALE8(OUT, DOT, AREG, LANE) ".endif\n"
        MX_SCALE_ROWS(0, 8, 27, 0) MX_SCALE_ROWS(1, 9, 27, 1)
        MX_SCALE_ROWS(2, 10, 27, 2) MX_SCALE_ROWS(3, 11, 27, 3)
        MX_SCALE_ROWS(4, 12, 28, 0)
        ".if %c[rows] > 5\n" MX_SCALE_ROWS(5, 13, 28, 1) ".endif\n"
        ".if %c[rows] > 6\n" MX_SCALE_ROWS(6, 14, 28, 2) ".endif\n"
        ".if %c[rows] > 7\n" MX_SCALE_ROWS(7, 15, 28, 3) ".endif\n"
#undef MX_SCALE_ROWS
        "subs %w[g], %w[g], #1\n" "b.ne 1b\n"
#define MX_STORE_ROW(REG) "str q" #REG ", [%[c]]\n" "add %[c], %[c], %[stride]\n"
        MX_STORE_ROW(0) MX_STORE_ROW(1) MX_STORE_ROW(2) MX_STORE_ROW(3)
        ".if %c[rows] > 5\n" MX_STORE_ROW(4) ".else\n" "str q4, [%[c]]\n" ".endif\n"
        ".if %c[rows] > 6\n" MX_STORE_ROW(5) ".elseif %c[rows] == 6\n" "str q5, [%[c]]\n" ".endif\n"
        ".if %c[rows] > 7\n" MX_STORE_ROW(6) ".elseif %c[rows] == 7\n" "str q6, [%[c]]\n" ".endif\n"
        ".if %c[rows] == 8\n" "str q7, [%[c]]\n" ".endif\n"
#undef MX_STORE_ROW
        : [a] "+&r"(a), [a4] "+&r"(a4), [as] "+&r"(as), [as4] "+&r"(as4), [b] "+&r"(b),
          [bs] "+&r"(bs), [g] "+&r"(groups), [c] "+&r"(c)
        : [lut] "r"(fp4_lut), [scale_indices] "r"(scale_shuffle), [stride] "r"(stride), [rows] "i"(R), [bias] "i"(Biased ? 1 : 0)
        : MX_CLOBBERS);
}

#undef MX_ZERO_OUT
#undef MX_ZERO_DOT
#undef MX_CLOBBERS
#undef MX_DECODE8
#undef MX_DOT4
#undef MX_DOT4_H
#undef MX_SCALE4
#undef MX_DOT8
#undef MX_SCALE8
#undef MX_HALF_SCALE
#undef MX_RAW_E8M0
}  // namespace
}  // namespace mxfp4
