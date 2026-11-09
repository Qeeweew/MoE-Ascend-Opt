#pragma once
#include <cstdint>
#include <common/arch2201.h>

namespace quant_gmm {
// Weight and scale encodings form one format, not independent template axes.
// The entry declares MIX_AIC_1_2; this actor ratio is independent of device grid.
inline constexpr int kVectorLanesPerCube = 2;
enum class WeightEncoding { Int4Fp16, Mxfp4Byte, Mxfp4Fp16 };
#ifndef QUANT_GMM_MXFP4_FP16_SCALES
#define QUANT_GMM_MXFP4_FP16_SCALES 0
#endif
inline constexpr bool Mxfp4Fp16Scales = QUANT_GMM_MXFP4_FP16_SCALES != 0;

struct Config {
    int k, n, packed_k, step_k, panels;
};
struct Arguments {
    void *stream;
    int cores, experts;
    int tile_rows, tile_columns;
    void *activation, *packed, *scales, *routing, *output, *workspace;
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
    // Measured storage policies carried from the qualified native pipeline:
    // larger compressed panels for narrow stripes/decode, 64-KiB decoded
    // output per slot (48 KiB for BM16), and at most 256 K per Cube import.
    static constexpr int kHalfBytes = sizeof(uint16_t);
    static constexpr int kCodesPerByte = 2;
    static constexpr int kCodesPerInt32 = sizeof(int32_t) * kCodesPerByte;
    static constexpr int kFractalRows = 16;
    static constexpr int kDecodeTileRows = kFractalRows;
    static constexpr int kPrefillTileRows = 128;
    static constexpr int kWidePrefillTileRows = 2 * kPrefillTileRows;
    static constexpr int kScaleGroup = 32, kSlots = 2;
    static constexpr int kNarrowStripe = 64, kWideStripe = 128;
    static constexpr int kMaxTileColumns = kVectorLanesPerCube * kWideStripe;
    static constexpr int kNarrowPanelK = 512, kWidePanelK = 320;
    static constexpr int kDecodeNarrowPanelK = 1024, kDecodeWidePanelK = 512;
    static constexpr int kMaxDotK = 256;
    static constexpr int kDecodedSlotBytes = 64 * arch2201::kKiB;
    static constexpr int kDecodeDecodedSlotBytes = 48 * arch2201::kKiB;
    static constexpr int kVectorBytes = 256, kMaxRepeat = 255;
    // Preserve the original decoder address map: two FP16-sized input
    // slots and one FP16 unpacked-scale span, including INT4's unused span.
    static constexpr int kScaleSpans = kSlots + 1;
    static constexpr uint64_t kUbArenaBytes = arch2201::kUbBytes + arch2201::kSdkReservedBytes;
    int step_k, cube_k, micro_k, codes, scales, decoded;
    constexpr Storage(int bm, int bn)
        : step_k(0), cube_k(0), micro_k(0), codes(0), scales(0), decoded(0) {
        const int width = bn % kWideStripe ? kNarrowStripe : kWideStripe;
        const int parts = bn / width;
        const bool split_n = parts % kVectorLanesPerCube == 0;
        step_k = width == kNarrowStripe ? kNarrowPanelK : kWidePanelK;
        if (bm == kDecodeTileRows && !split_n)
            step_k = width == kNarrowStripe ? kDecodeNarrowPanelK : kDecodeWidePanelK;
        if (kSlots * kHalfBytes * step_k * (bm + bn) > arch2201::kL1Bytes)
            step_k = kWidePanelK;
        const int max_dim = bm > bn ? bm : bn;
        cube_k = kFractalRows;
        while (cube_k < kMaxDotK &&
               kSlots * kHalfBytes * (cube_k * 2) * max_dim <= arch2201::kL0ABytes)
            cube_k *= 2;
        const int rows = split_n ? step_k : step_k / kVectorLanesPerCube;
        const int local_parts = split_n ? parts / kVectorLanesPerCube : parts;
        codes = local_parts * rows * width / kCodesPerByte;
        scales = local_parts * ((rows + kScaleGroup - 1) / kScaleGroup) * width * kHalfBytes;
        // Always two fixed output buffers. BM16 prioritizes a larger decode
        // microtile; larger M prioritizes fewer output DMAs. No runtime modes.
        const int base = kSlots * codes + kScaleSpans * scales + kSlots * kVectorBytes;
        decoded = local_parts * rows * width * kHalfBytes;
        if (decoded > kDecodedSlotBytes)
            decoded = bm == kDecodeTileRows ? kDecodeDecodedSlotBytes : kDecodedSlotBytes;
        micro_k = (kUbArenaBytes - base - kSlots * decoded) / (kHalfBytes * width);
        if (micro_k > kMaxRepeat * (kVectorBytes / kHalfBytes) / width)
            micro_k = kMaxRepeat * (kVectorBytes / kHalfBytes) / width;
        micro_k = micro_k / kScaleGroup * kScaleGroup;
    }
};

// Host scalar sizing; the physical addresses remain the fixed Storage map.
inline Geometry geometry(int k, int n, int bm) {
    Geometry best{};
    if (k <= 0 || k > UINT16_MAX || n <= 0 || k % Storage::kScaleGroup ||
        n % Storage::kNarrowStripe ||
        (bm != Storage::kDecodeTileRows && bm != Storage::kPrefillTileRows &&
         bm != Storage::kWidePrefillTileRows))
        return best;
    const int width = n % Storage::kWideStripe == 0 ? Storage::kWideStripe : Storage::kNarrowStripe;
    const int pk =
        k <= Storage::kWidePanelK
            ? k
            : gcd(k, width == Storage::kNarrowStripe ? Storage::kNarrowPanelK : Storage::kMaxDotK);
    int bn = width == Storage::kWideStripe && n % Storage::kMaxTileColumns == 0
                 ? Storage::kMaxTileColumns
                 : width;
    if (bm >= Storage::kPrefillTileRows) {
        bn = width;
        for (int v = width; v <= Storage::kMaxTileColumns; v += width)
            if (n % v == 0 && bm * v <= arch2201::kL0CBytes / sizeof(float))
                bn = v;
    }
    const int parts = bn / width;
    const bool split_n = parts % kVectorLanesPerCube == 0;
    const Storage storage(bm, bn);
    for (int sk = Storage::kScaleGroup; sk <= storage.step_k; sk += Storage::kScaleGroup) {
        // Decode imports one packed panel or a divisor of it. The only
        // larger step is BM16 split-K: its two AIVs each import one complete
        // packed panel. load_weights relies on exactly this two-panel case.
        if (k % sk || !(pk % sk == 0 || (bm == Storage::kDecodeTileRows && !split_n &&
                                         sk == kVectorLanesPerCube * pk)))
            continue;
        best = {{k, n, bm, bn, width, pk, sk, storage.cube_k, storage.micro_k}};
    }
    return best;
}
} // namespace quant_gmm
