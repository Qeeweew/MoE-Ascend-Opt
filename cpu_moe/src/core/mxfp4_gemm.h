#pragma once

#include "packed_storage.h"

// Standalone CPU GEMM. No dependency on Torch, NPU or the MoE scheduler.
// C[M,N] = quantize_q8_0(A[M,K]) * MXFP4_B[N,K]^T, FP32 output.
namespace mxfp4 {

constexpr int group_size = 32;
constexpr int panel_columns = 8;

namespace detail { using cpu_moe::PackedWeightVector; }

struct PackedWeights {
    int n = 0, k = 0;
    bool biased_dot_safe = true;
    // [ceil(N/8), K/32, 4 K8 steps, 8 columns, 4 bytes].
    // Byte j packs codes k=j (low nibble) and k=j+4 (high nibble).
    detail::PackedWeightVector<uint8_t> values;
    // [ceil(N/8), K/32, 8]. One-byte lossless encoding ROR8(E8M0+22, 1).
    // The biased SDOT kernel shuffles its bits directly into FP32 lanes;
    // other kernels invert the byte encoding in registers. No expanded scales.
    detail::PackedWeightVector<uint8_t> scales;
};

struct PackedActivations {
    int m = 0, k = 0;
    // Tiles of four rows, final tile uses 1, 2 or 4 storage rows (3 pads to 4).
    // Within a tile: [K/32, 8 K4 steps, storage rows, 4 bytes].
    std::vector<int8_t> values;
    // [tile, K/32, storage rows], FP32 amax/127, nearest-even INT8.
    std::vector<float> scales;
};

enum class Kernel { Baseline, Optimized };

// Checkpoint input: contiguous bytes [N,K/2], consecutive K values in low/high
// nibbles; raw E8M0 bytes [N,K/32]. K must be a positive multiple of 32.
// Supports finite E8M0 codes 0..254 exactly; rejects NaN code 255.
PackedWeights pack_weights(int n, int k, const uint8_t* values,
                           const uint8_t* e8m0_scales);
PackedWeights pack_weights_strided(int n, int k, const uint8_t* values,
                                   const uint8_t* scales, int value_stride, int scale_stride);

// Split allocation from packing so callers can reuse their NUMA worker pool.
// Allocation leaves both weight buffers uninitialized. Every panel must be
// packed before publication/compute; pack_weight_panels overwrites its full range.
// Disjoint [panel_begin,panel_end) ranges may be packed concurrently into out.
// Each call returns its local scale-safety flag; the caller combines the flags
// after joining workers and sets out.biased_dot_safe. No INT8 weight storage.
PackedWeights allocate_packed_weights(int n, int k);
bool pack_weight_panels(PackedWeights& out, const uint8_t* values,
                        const uint8_t* scales, int value_stride, int scale_stride,
                        size_t panel_begin, size_t panel_end);

// Same byte count, staging-only NPU layout: compact 8x1024 tiles (partial K
// tiles are unpadded), adjacent signed-rank nibbles and uint8 E8M0-1 scales.
// Ranks +/-1..7 encode signed E2M1 magnitudes; -8 preserves negative zero.
// Writes disjoint groups of eight rows;
// never expands weights or changes the resident CPU SDOT representation.
void repack_npu_panels(const PackedWeights& source, uint8_t* values, uint8_t* scales,
                       size_t panel_begin, size_t panel_end);

// Repack N16 tiles [tile_begin, tile_end) into sglang 1C2V grouped_gemm_mxfp4
// NZ C0=16 packed codes ([N/16, total_k, 8 bytes]) and compact sign-tagged FP16
// high-byte scales ([N/16, total_k/32, 16 bytes]). Supports K-sharded writes via
// total_k and k_offset (both multiples of 32); source.n must be divisible by 16.
void repack_npu_grouped_tiles(const PackedWeights& source, uint8_t* packed_dst,
                              uint8_t* scales_dst, size_t total_k, size_t k_offset,
                              size_t tile_begin, size_t tile_end);

// Finite FP32 activations, lda >= K, no batch size limit. Zero blocks use scale 0.
PackedActivations quantize_activations(int m, int k, const float* a, int lda);
void quantize_block32(const float* input, int8_t* values, float* scale);
void resize_activations(PackedActivations& a, int m, int k);
void pack_quantized_rows(PackedActivations& dest, int m, int k,
                         const int8_t* values, const float* scales, const int* rows);
void store_activation_block(PackedActivations& dest, int row, int group,
                            const int8_t* values, float scale);

// Raw activation submatrix starts on a four-row tile boundary; n_begin is
// divisible by 8. Used by MoE output-column tasks without copying weights.
void gemm_view(int m, int n, int k, const int8_t* values, const float* scales,
               const PackedWeights& b, int n_begin, float* c, int ldc,
               Kernel kernel = Kernel::Optimized);

// Allocation-free, single-threaded compute. Caller can partition independent
// panels/experts across its existing NUMA pool. Output uses ldc >= N.
// Both kernels implement the same per-32 FP32 scaling, with no scale remapping.
void gemm(const PackedActivations& a, const PackedWeights& b, float* c, int ldc,
          Kernel kernel = Kernel::Optimized);

}  // namespace mxfp4
