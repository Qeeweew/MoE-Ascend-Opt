#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <cstdlib>
#include <limits>
#include <sys/mman.h>
#include <unistd.h>
#include <type_traits>
#include <utility>
#include <vector>

// Standalone CPU GEMM. No dependency on Torch, NPU or the MoE scheduler.
// C[M,N] = quantize_q8_0(A[M,K]) * MXFP4_B[N,K]^T, FP32 output.
namespace mxfp4 {

constexpr int group_size = 32;
constexpr int panel_columns = 8;

namespace detail {
// Weight repacking overwrites every element, including padded rows. Skipping
// scalar value-initialization lets the owning NUMA workers first-touch pages
// while packing, instead of having one launcher zero all output buffers first.
// This allocator is deliberately restricted to the two packed weight vectors;
// activation vectors retain ordinary zero-initializing std::allocator behavior.
template<class T>
struct PackedWeightAllocator : std::allocator<T> {
    static_assert(std::is_trivial<T>::value, "packed weight storage must be trivial");
    template<class U> struct rebind { using other = PackedWeightAllocator<U>; };
    PackedWeightAllocator() noexcept = default;
    template<class U> PackedWeightAllocator(const PackedWeightAllocator<U>&) noexcept {}
    T* allocate(std::size_t count) {
        if (count == 0) return nullptr;
        const auto page = static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
        if (count > (std::numeric_limits<std::size_t>::max() - page + 1) / sizeof(T))
            throw std::bad_alloc();
        const auto bytes = (count * sizeof(T) + page - 1) / page * page;
        void* buffer = nullptr;
        if (::posix_memalign(&buffer, page, bytes) != 0) throw std::bad_alloc();
        // Streaming input frees small buffers between experts. malloc can
        // recycle their already-faulted pages into an output on another NUMA
        // node. A page-exclusive allocation lets us discard that residency
        // without touching allocator metadata or a neighbouring live vector.
        // Repack workers then perform the actual first writes on their node.
        if (::madvise(buffer, bytes, MADV_DONTNEED) != 0) {
            ::free(buffer);
            throw std::bad_alloc();
        }
        return static_cast<T*>(buffer);
    }
    void deallocate(T* buffer, std::size_t) noexcept { ::free(buffer); }
    template<class U> void construct(U* p) { ::new (static_cast<void*>(p)) U; }
    template<class U, class... Args> void construct(U* p, Args&&... args) {
        ::new (static_cast<void*>(p)) U(std::forward<Args>(args)...);
    }
};
template<class T> using PackedWeightVector = std::vector<T, PackedWeightAllocator<T>>;
}  // namespace detail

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
