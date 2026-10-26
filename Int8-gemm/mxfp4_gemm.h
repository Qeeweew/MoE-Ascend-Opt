#pragma once

#include <cstdint>
#include <vector>

// Standalone CPU GEMM. No dependency on Torch, NPU or the MoE scheduler.
// C[M,N] = quantize_q8_0(A[M,K]) * MXFP4_B[N,K]^T, FP32 output.
namespace mxfp4 {

constexpr int group_size = 32;
constexpr int panel_columns = 8;

struct PackedWeights {
    int n = 0, k = 0;
    bool biased_dot_safe = true;
    // [ceil(N/8), K/32, 4 K8 steps, 8 columns, 4 bytes].
    // Byte j packs codes k=j (low nibble) and k=j+4 (high nibble).
    std::vector<uint8_t> values;
    // [ceil(N/8), K/32, 8]. Exact BF16 representation of 2^(E8M0-128),
    // absorbing the doubled E2M1 lookup table's factor of 1/2 at pack time.
    // This converts scales only; weights remain four bits per element.
    std::vector<uint16_t> scales;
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
