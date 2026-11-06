#pragma once
#include <cstdint>

namespace dsv41::gmm {
// Weight and scale encodings form one format, not independent template axes.
enum class WeightEncoding { Int4Fp16, Mxfp4Byte, Mxfp4Fp16 };
#ifndef DSV41_MXFP4_FP16_SCALES
#define DSV41_MXFP4_FP16_SCALES 0
#endif
inline constexpr bool Mxfp4Fp16Scales = DSV41_MXFP4_FP16_SCALES != 0;

struct Config {
    int k, n, pk, sk, panels;
};
struct Arguments {
    void *stream;
    int cores, experts;
    void *a, *p, *s, *r, *c, *w;
    Config config;
    WeightEncoding encoding;
};
enum Field { K, N, BM, BN, PACK_N, PANEL_K, STEP_K, CK, MICRO_K, Fields };
struct Geometry {
    int64_t values[Fields]{};
    constexpr int64_t &operator[](Field i) {
        return values[i];
    }
    constexpr int64_t operator[](Field i) const {
        return values[i];
    }
};
constexpr int gcd(int a, int b) {
    while (b) {
        int r = a % b;
        a = b;
        b = r;
    }
    return a;
}

// Fixed on-chip capacities depend only on BM/BN, never on format or problem K.
// Units are bytes except the K extents. Reserve MXFP4 correction capacity for
// both formats; INT4 can alias that unused region with fixed buffer addresses.
struct Storage {
    int step_k, cube_k, micro_k, codes, scales, decoded;
    constexpr Storage(int bm, int bn) : step_k(0), cube_k(0), micro_k(0), codes(0), scales(0), decoded(0) {
        const int width = bn % 128 ? 64 : 128;
        const int parts = bn / width;
        const bool split_n = parts % 2 == 0;
        step_k = width == 64 ? 512 : 320;
        if (bm == 16 && !split_n) step_k = width == 64 ? 1024 : 512;
        if (4 * step_k * (bm + bn) > 524288) step_k = 320;
        const int max_dim = bm > bn ? bm : bn;
        cube_k = 16;
        while (cube_k < 256 && 8 * cube_k * max_dim <= 65536) cube_k *= 2;
        const int rows = split_n ? step_k : step_k / 2;
        const int local_parts = split_n ? parts / 2 : parts;
        codes = local_parts * rows * width / 2;
        scales = local_parts * ((rows + 31) / 32) * width * 2;
        // Always two fixed output buffers. BM16 prioritizes a larger decode
        // microtile; larger M prioritizes fewer output DMAs. No runtime modes.
        const int base = 2 * codes + 3 * scales + 512;
        decoded = local_parts * rows * width * 2;
        if (decoded > 65536) decoded = bm == 16 ? 49152 : 65536;
        micro_k = (196608 - base - 2 * decoded) / (2 * width);
        if (micro_k > 255 * 128 / width) micro_k = 255 * 128 / width;
        micro_k = micro_k / 32 * 32;
    }
};

// Host scalar sizing; the physical addresses remain the fixed Storage map.
inline Geometry geometry(int k, int n, int bm) {
    Geometry best{};
    if (k <= 0 || n <= 0 || k % 32 || n % 64 ||
        (bm != 16 && bm != 128 && bm != 256)) return best;
    const int width = n % 128 == 0 ? 128 : 64;
    const int pk = k <= 320 ? k : gcd(k, width == 64 ? 512 : 256);
    int bn = width == 128 && n % 256 == 0 ? 256 : width;
    if (bm >= 128) {
        bn = width;
        for (int v = width; v <= 256; v += width)
            if (n % v == 0 && bm * v <= 32768) bn = v;
    }
    const int parts = bn / width;
    const bool split_n = parts % 2 == 0;
    const Storage storage(bm, bn);
    for (int sk = 32; sk <= storage.step_k; sk += 32) {
        if (k % sk || !(pk % sk == 0 || (bm == 16 && !split_n && sk == 2 * pk))) continue;
        best = {{k, n, bm, bn, width, pk, sk, storage.cube_k, storage.micro_k}};
    }
    return best;
}
} // namespace dsv41::gmm
