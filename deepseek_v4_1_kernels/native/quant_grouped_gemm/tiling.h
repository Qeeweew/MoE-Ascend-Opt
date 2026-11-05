#pragma once
#include <cstdint>

namespace dsv41::gmm {
// Branch-free reciprocal division on the usual 32-bit task range. The 64-bit
// fallback preserves the unrestricted row/task-count contract.
struct FastDiv32 {
    uint32_t divisor, magic, shift;
#if defined(__NPU_DEVICE__)
    __aicore__
#endif
        inline uint64_t
        divide(uint64_t value) const {
        if (divisor == 1)
            return value;
        if (value > UINT32_MAX)
            return value / divisor;
        uint32_t x = uint32_t(value);
        uint32_t q = uint32_t((uint64_t(x) * magic) >> 32);
        return (((x - q) >> 1) + q) >> shift;
    }
};
inline FastDiv32 make_divisor(uint32_t divisor) {
    uint32_t log = 0;
    for (auto v = divisor; v > 1; v >>= 1)
        ++log;
    if (divisor == 1)
        return {1, 0, 0};
    if ((divisor & (divisor - 1)) == 0)
        return {divisor, 0, log - 1};
    uint64_t numerator = uint64_t(1) << (32 + log);
    uint32_t proposed = numerator / divisor;
    uint32_t remainder = numerator % divisor;
    proposed += proposed;
    if (uint64_t(remainder) * 2 >= divisor)
        ++proposed;
    return {divisor, proposed + 1, log};
}

// Weight and scale encodings form one format, not independent template axes.
enum class WeightEncoding { Int4Fp16, Mxfp4Byte, Mxfp4Fp16 };
#ifndef DSV41_MXFP4_FP16_SCALES
#define DSV41_MXFP4_FP16_SCALES 0
#endif
inline constexpr bool Mxfp4Fp16Scales = DSV41_MXFP4_FP16_SCALES != 0;

struct Arguments {
    void *stream;
    int cores;
    void *a, *p, *s, *r, *c, *w;
    int k, n, pk, sk, experts;
    bool metadata;
    WeightEncoding encoding;
    FastDiv32 ndiv;
};
enum Field { K, N, BM, BN, PACK_N, PANEL_K, STEP_K, CK, MICRO_K, MX_MICRO_K, Fields };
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

// Compile-time tile resources. Matrix dimensions and storage panels stay runtime data.
constexpr Geometry tile_geometry(int bm, int bn, int width, int sk, bool long_k) {
    Geometry g{};
    if (bm * bn > 32768 || 4 * sk * (bm + bn) > 524288)
        return g;
    int ck = 0;
    for (int v = 16; v <= 256 && 4 * v * bm <= 65536 && 4 * v * bn <= 65536; v += 16)
        if (sk % v == 0)
            ck = v;
    int parts = bn / width;
    bool split_n = parts % 2 == 0;
    int rows = split_n ? sk : sk / 2;
    int local_parts = split_n ? parts / 2 : parts;
    int decode_rows = rows % 32 == 0 ? rows * local_parts : rows;
    int base = local_parts * (rows * width + 4 * ((rows + 31) / 32) * width) + 1536;
    int micro[2] = {}, buffered[2] = {};
    for (int v = 16; v <= decode_rows; v += 16) {
        if (decode_rows % v || (v != 16 && v % 32) || v * width / 128 > 255)
            continue;
        for (int mx = 0; mx < 2; ++mx) {
            int bytes = base + (mx ? 6 : 2) * v * width + 2 * local_parts * rows * width;
            if (bytes <= 196608)
                micro[mx] = v;
            if (bytes + 2 * local_parts * rows * width <= 196608)
                buffered[mx] = v;
        }
    }
    if (!ck || !micro[0] || !micro[1])
        return g;
    return {{0, 0, bm, bn, width, 0, sk, ck, buffered[0] && long_k ? buffered[0] : micro[0],
             buffered[1] && long_k ? buffered[1] : micro[1]}};
}

constexpr int DirectPanelK = 320;
constexpr int storage_panel_limit(int width) { return width == 64 ? 512 : 256; }

// Runtime host tiling, also evaluated at compile time to prune unused variants.
constexpr Geometry geometry(int k, int n, int bm) {
    Geometry best{};
    if (k <= 0 || n <= 0 || k % 32 || n % 64 ||
        (bm != 16 && bm != 128 && bm != 256))
        return best;
    int width = n % 128 == 0 ? 128 : 64;
    int pk = k <= DirectPanelK ? k : gcd(k, storage_panel_limit(width));
    int bn = width == 128 && n % 256 == 0 ? 256 : width;
    if (bm >= 128) {
        bn = width;
        for (int v = width; v <= 256; v += width)
            if (n % v == 0 && bm * v <= 32768)
                bn = v;
    }
    bool split_n = (bn / width) % 2 == 0;
    for (int sk = 32; sk <= 1024; sk += 32) {
        if (k % sk || !(pk % sk == 0 || (bm == 16 && !split_n && sk == 2 * pk)))
            continue;
        auto candidate = tile_geometry(bm, bn, width, sk, k > sk);
        if (!candidate[STEP_K])
            continue;
        candidate[K] = k;
        candidate[N] = n;
        candidate[PANEL_K] = pk;
        best = candidate;
    }
    return best;
}

constexpr bool reachable_variant(int bm, int bn, int width, int sk, bool long_k) {
    // N affects tiling only through Width/BN; every selected pair has N=BN
    // as a witness. Short reductions similarly have the unique witness K=SK.
    const auto selected = [=](int k) {
        const auto g = geometry(k, bn, bm);
        return g[BN] == bn && g[PACK_N] == width && g[STEP_K] == sk && (k > sk) == long_k;
    };
    if (!long_k)
        return selected(sk);
    for (int k = sk + 32; k <= DirectPanelK; k += 32)
        if (selected(k))
            return true;
    // Larger K uses a power-of-two PK=gcd(K,limit). SK divides PK, or is
    // 2*PK; the doubled step can divide K only when PK=limit. Any reachable
    // divisor SK has witness K=2*limit+SK, whose PK forbids larger steps.
    // The same witness covers doubled SK. This proves reachability for
    // arbitrary K, without imposing a matrix-size bound or a shape list.
    const int period = 2 * storage_panel_limit(width);
    return (sk & (sk - 1)) == 0 && sk <= period && selected(period + sk);
}
} // namespace dsv41::gmm
