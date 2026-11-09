#pragma once
#include <kernel_operator.h>
#include <c_api/asc_simd.h>
#include <quant_grouped_gemm/layout.h>
#include <quant_grouped_gemm/schedule.h>

namespace quant_gmm {
using namespace AscendC;

// One AIV owns either half the N stripes (SplitN) or half the K rows.
// MTE2 fills compressed input slots; V consumes each input and emits decoded
// blocks; MTE3 drains output slots into the two GM panel slots. Input and output
// reuse have independent credits. Cross-core credit returns only after AIC's
// GM->L1 copy. The final ring credits are consumed before kernel exit.
template <class P> class DecodePipeline {
    using Shape = PanelShape<P>;
    __gm__ uint8_t *packed_, *scales_, *workspace_;

    // The decoder owns these typed addresses in the fixed private UB arena.
    template <class T> __aicore__ inline __ubuf__ T *ub_address(int bytes) {
        return reinterpret_cast<__ubuf__ T *>(uint64_t(bytes));
    }

    __aicore__ inline void initialize() {
        if constexpr (!P::Int4)
            asc_duplicate(ub_address<int16_t>(P::ThresholdOffset), kRankCorrectionBits,
                          kHalfVectorElements);
        if constexpr (P::CompactScales)
            asc_duplicate(ub_address<uint16_t>(P::HighMaskOffset), kScaleHighByteMask,
                          kDmaBytes / sizeof(uint16_t));
        if constexpr (!P::Int4)
            pipe_barrier(PIPE_V);
    }
    __aicore__ inline void correct_mxfp4(__ubuf__ half *decoded, __ubuf__ half *scales, bool first,
                                         int rows) {
        if constexpr (!P::Int4) {
            auto absolute = ub_address<int16_t>(P::AbsoluteOffset);
            pipe_barrier(PIPE_V);
            // Compact scales encode FP16 high bytes. Negative normals tag
            // subnormals S/2*2^10; correct them once, then overlap the weight
            // correction with scale correction until the next vector barrier.
            if constexpr (P::CompactScales)
                if (first)
                    asc_leakyrelu(scales, scales, half(kTaggedScaleCorrection),
                                  uint32_t(Shape::scale_bytes / sizeof(half)));
            const uint8_t repeats = rows * P::Width / kHalfVectorElements;
            asc_set_mask_norm();
            asc_set_vector_mask(~uint64_t(0), ~uint64_t(0));
            asc_abs(reinterpret_cast<__ubuf__ half *>(absolute), decoded, repeats, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            asc_sub_relu(absolute, absolute, ub_address<int16_t>(P::ThresholdOffset), repeats, 1, 1,
                         1, 8, 8, 0);
            pipe_barrier(PIPE_V);
            auto bits = reinterpret_cast<__ubuf__ int16_t *>(decoded);
            asc_add(bits, bits, absolute, repeats, 1, 1, 1, 8, 8, 8);
        }
    }
    __aicore__ inline void multiply_scale(__ubuf__ half *decoded, __ubuf__ half *scales, int rows,
                                          int phase) {
        pipe_barrier(PIPE_V);
        asc_set_mask_norm();
        if constexpr (P::Width < kHalfVectorElements)
            asc_set_vector_mask(uint64_t(0), ~uint64_t(0));
        else
            asc_set_vector_mask(~uint64_t(0), ~uint64_t(0));
        constexpr uint8_t kRowBlocks = P::Width * sizeof(half) / kDmaBytes;
        if (phase) {
            const int first = min(rows, kScaleGroup - phase);
            asc_mul(decoded, decoded, scales, uint8_t(first), 1, 1, 1, kRowBlocks, kRowBlocks, 0);
            decoded += first * P::Width;
            scales += P::Width;
            rows -= first;
        }
        // Full microtiles have a capacity-bounded number of scale groups;
        // expose those independent broadcasts to instruction scheduling.
#pragma unroll
        for (int row = 0; row < rows; row += kScaleGroup) {
            const int count = min(rows - row, kScaleGroup);
            asc_mul(decoded + row * P::Width, decoded + row * P::Width,
                    scales + row / kScaleGroup * P::Width, uint8_t(count), 1, 1, 1, kRowBlocks,
                    kRowBlocks, 0);
        }
    }
    __aicore__ inline __ubuf__ half *unpack_scales(int slot) {
        auto scale = ub_address<uint8_t>(P::ScaleOffset + slot * P::ScaleSlotBytes);
        auto output = P::CompactScales ? ub_address<half>(P::ScaleOutputOffset)
                                       : reinterpret_cast<__ubuf__ half *>(scale);
        if constexpr (P::CompactScales) {
            auto raw = reinterpret_cast<__ubuf__ uint16_t *>(scale);
            auto result = reinterpret_cast<__ubuf__ uint16_t *>(output);
            const uint8_t repeats = Shape::scale_bytes / sizeof(half) / (2 * kDmaBytes);
            // Byte storage interleaves two 16-column FP16-high-byte groups.
            asc_set_mask_norm();
            asc_set_vector_mask(0, (uint64_t(1) << kDmaBytes) - 1);
            asc_shiftleft(result, raw, uint16_t(kByteBits), repeats, 2, 1, 4, 2);
            asc_and(result + kFractalRows, raw, ub_address<uint16_t>(P::HighMaskOffset), repeats, 2,
                    1, 0, 4, 2, 0);
        }
        return output;
    }
    __aicore__ inline void decode_micro(__ubuf__ half *decoded, __ubuf__ uint8_t *raw,
                                        __ubuf__ half *scales, __ubuf__ half *local_scales,
                                        int rows, int phase, bool first, bool release_raw,
                                        int slot) {
        // Match the original count-mask lifetime. The SDK count overload also
        // resets both mask words afterward, although the following stages own
        // their masks. Issue the original conversion without Tensor views.
        asc_set_mask_count();
        asc_set_vector_mask(uint64_t(0), uint64_t(rows * P::Width));
        asc_int42half(decoded, reinterpret_cast<__ubuf__ int4b_t *>(raw), 1, 1, 1,
                      uint8_t(kVectorBytes / kDmaBytes),
                      uint8_t(kHalfVectorElements / kPackedPerByte / kDmaBytes));
        asc_set_mask_norm();
        if (release_raw)
            set_flag(PIPE_V, PIPE_MTE2, ::event_t(slot));
        correct_mxfp4(decoded, scales, first, rows);
        multiply_scale(decoded, local_scales, rows, phase);
    }
    __aicore__ inline void decode_block(__ubuf__ half *decoded, __ubuf__ uint8_t *raw,
                                        __ubuf__ half *scales, __ubuf__ half *local_scales,
                                        int rows, int phase, bool first, bool release_raw,
                                        int slot) {
        int offset = 0;
        for (; offset + P::MicroK <= rows; offset += P::MicroK)
            decode_micro(decoded + offset * P::Width, raw + offset * P::Width / kPackedPerByte,
                         scales, local_scales + (offset + phase) / kScaleGroup * P::Width,
                         P::MicroK, phase, first && offset == 0,
                         release_raw && offset + P::MicroK == rows, slot);
        if (offset < rows)
            decode_micro(decoded + offset * P::Width, raw + offset * P::Width / kPackedPerByte,
                         scales, local_scales + (offset + phase) / kScaleGroup * P::Width,
                         rows - offset, phase, first && offset == 0, release_raw, slot);
    }
    __aicore__ inline void load_weights(const Tile &tile, int panel, int lane) {
        const int slot = (panel & (kSlots - 1));
        if (panel >= kSlots)
            wait_flag(PIPE_V, PIPE_MTE2, ::event_t(slot));
        const int column = tile.col + (P::SplitN ? lane * P::LocalParts * P::Width : 0);
        const int k = (panel % Shape::panels) * Shape::step_k;
        int packed_panel = k / Shape::packed_k;
        int k_offset = k % Shape::packed_k + (P::SplitN ? 0 : lane * Shape::rows);
        if (!P::SplitN && Shape::step_k > Shape::packed_k) {
            k_offset = 0;
            packed_panel += lane;
        }
        const int64_t base = int64_t(packed_panel) * Shape::n + column;
        const int64_t packed_offset =
            tile.expert * (int64_t(Shape::k) * Shape::n / kPackedPerByte) +
            base * (Shape::packed_k / kPackedPerByte) + k_offset * P::Width / kPackedPerByte;
        const int64_t scale_offset =
            (tile.expert * (int64_t(Shape::k) * Shape::n / kScaleGroup) +
             base * (Shape::packed_k / kScaleGroup) + k_offset / kScaleGroup * P::Width) *
            P::ScaleElementBytes;
        const int stride_bytes = Shape::packed_k * P::Width / kScaleGroup * P::ScaleElementBytes;
        if (panel >= kSlots)
            wait_flag(PIPE_V, PIPE_MTE2, ::event_t(slot + kScaleEventBase));
        auto scale = ub_address<uint8_t>(P::ScaleOffset + slot * P::ScaleSlotBytes);
        if (P::LocalParts == 1 || stride_bytes == Shape::stored_scale_part_bytes)
            asc_copy_gm2ub(scale, scales_ + (scale_offset), Shape::stored_scale_bytes);
        else
            asc_copy_gm2ub(scale, scales_ + (scale_offset), uint16_t(P::LocalParts),
                           uint16_t(Shape::stored_scale_part_bytes / kDmaBytes),
                           uint16_t((stride_bytes - Shape::stored_scale_part_bytes) / kDmaBytes),
                           0);
        set_flag(PIPE_MTE2, PIPE_V, ::event_t(slot + kScaleEventBase));
        auto raw = ub_address<uint8_t>(slot * P::CodeCapacity);
        if (P::LocalParts == 1 ||
            Shape::packed_k * P::Width / kPackedPerByte == Shape::code_part_bytes)
            asc_copy_gm2ub(raw, packed_ + (packed_offset), Shape::code_bytes);
        else
            asc_copy_gm2ub(
                raw, packed_ + (packed_offset), uint16_t(P::LocalParts),
                uint16_t(Shape::code_part_bytes / kDmaBytes),
                uint16_t((Shape::packed_k * P::Width / kPackedPerByte - Shape::code_part_bytes) /
                         kDmaBytes),
                0);
        set_flag(PIPE_MTE2, PIPE_V, ::event_t(slot));
    }
    __aicore__ inline void store_block(int block, int blocks_per_panel, int count, int core,
                                       int lane) {
        const int panel = block / blocks_per_panel, inner = block % blocks_per_panel;
        const int slot = (panel & (kSlots - 1)), output_slot = (block & (kSlots - 1));
        const int offset = P::WholePanel ? 0 : inner * P::OutputRows;
        const int rows = P::WholePanel ? Shape::rows : min(Shape::rows - offset, P::OutputRows);
        if (inner == 0 && panel >= kSlots) {
            if (slot == 0)
                CrossCoreWaitFlag<kGroupFlagMode, PIPE_MTE3>(kPanel0Free);
            else
                CrossCoreWaitFlag<kGroupFlagMode, PIPE_MTE3>(kPanel1Free);
        }
        wait_flag(PIPE_V, PIPE_MTE3, ::event_t(output_slot));
        const int64_t destination =
            int64_t(core) * kSlots * Shape::workspace_panel_bytes +
            slot * Shape::workspace_panel_bytes +
            ((P::SplitN ? lane * P::LocalParts * Shape::step_k : lane * Shape::rows) + offset) *
                P::Width * sizeof(half);
        auto source = ub_address<uint8_t>(P::DecodedOffset + output_slot * P::DecodeCapacity);
        if constexpr (P::LocalParts == 1)
            asc_copy_ub2gm(workspace_ + (destination), source, rows * P::Width * sizeof(half));
        else
            asc_copy_ub2gm(workspace_ + (destination), source, uint16_t(P::LocalParts),
                           uint16_t(rows * P::Width * sizeof(half) / kDmaBytes), 0,
                           uint16_t((Shape::step_k - rows) * P::Width * sizeof(half) / kDmaBytes));
        if (inner + 1 == blocks_per_panel) {
            if (slot == 0)
                CrossCoreSetFlag<kGroupFlagMode, PIPE_MTE3>(kPanel0Ready);
            else
                CrossCoreSetFlag<kGroupFlagMode, PIPE_MTE3>(kPanel1Ready);
        }
        if (count < 0 || block + kSlots < count * blocks_per_panel)
            set_flag(PIPE_MTE3, PIPE_V, ::event_t(output_slot));
    }
    __aicore__ inline void compute_block(int block, int blocks_per_panel, int known, int lane) {
        const int panel = block / blocks_per_panel, inner = block % blocks_per_panel;
        const int slot = (panel & (kSlots - 1)), output_slot = (block & (kSlots - 1));
        const int offset = P::WholePanel ? 0 : inner * P::OutputRows;
        const int rows = P::WholePanel ? Shape::rows : min(Shape::rows - offset, P::OutputRows);
        const bool last = inner + 1 == blocks_per_panel;
        if (block >= kSlots)
            wait_flag(PIPE_MTE3, PIPE_V, ::event_t(output_slot));
        auto scales = P::CompactScales
                          ? ub_address<half>(P::ScaleOutputOffset)
                          : ub_address<half>(P::ScaleOffset + slot * P::ScaleSlotBytes);
        if (!inner) {
            wait_flag(PIPE_MTE2, PIPE_V, ::event_t(slot + kScaleEventBase));
            scales = unpack_scales(slot);
            wait_flag(PIPE_MTE2, PIPE_V, ::event_t(slot));
        }
        const int phase = P::SplitN ? 0 : lane * Shape::rows % kScaleGroup;
        auto decoded = ub_address<half>(P::DecodedOffset + output_slot * P::DecodeCapacity);
        auto raw = ub_address<uint8_t>(slot * P::CodeCapacity);
        const bool release = known < 0 || panel + kSlots < known;
        // Aligned N parts have contiguous group32 scales. Only BN192 has
        // several local parts, so other capacities prune this branch entirely.
        if (P::LocalParts > 1 && Shape::rows % kScaleGroup == 0)
            decode_block(decoded, raw, scales, scales, P::LocalParts * rows, 0, true, release,
                         slot);
        else
            for (int part = 0; part < P::LocalParts; ++part)
                decode_block(decoded + part * rows * P::Width,
                             raw + part * Shape::code_part_bytes +
                                 offset * P::Width / kPackedPerByte,
                             scales,
                             scales + part * (Shape::scale_part_bytes / kHalfBytes) +
                                 (offset + phase) / kScaleGroup * P::Width,
                             rows, phase, inner == 0 && part == 0,
                             last && part + 1 == P::LocalParts && release, slot);
        if (last && release)
            set_flag(PIPE_V, PIPE_MTE2, ::event_t(slot + kScaleEventBase));
        set_flag(PIPE_V, PIPE_MTE3, ::event_t(output_slot));
    }

  public:
    __aicore__ inline void run(GM_ADDR packed, GM_ADDR scales, GM_ADDR routing, GM_ADDR workspace,
                               int experts, int cores) {
        packed_ = packed;
        scales_ = scales;
        workspace_ = workspace;
        const int core = GetBlockIdx() / kVectorLanesPerCube, lane = GetSubBlockIdx();
        Schedule<P::Rows, P::Columns> schedule(routing, experts, Shape::panels, Shape::n);
        Tile tile{};
        if (schedule.next(core, tile)) {
            initialize();
            const int blocks =
                P::WholePanel ? 1 : (Shape::rows + P::OutputRows - 1) / P::OutputRows;
            const int known = schedule.known_steps(core, cores);
            int count = known;
            // Issuing load_panel(s), Store(s-2), Decode(s-1) overlaps independent
            // stages. A compact route table reveals its length incrementally.
            for (int step = 0; count < 0 || step < count * blocks + kSlots; ++step) {
                const int panel = step / blocks;
                if (step % blocks == 0 && (count < 0 || panel < count)) {
                    if (panel % Shape::panels == 0 &&
                        !schedule.next(core + panel / Shape::panels * cores, tile))
                        count = panel;
                    else
                        load_weights(tile, panel, lane);
                }
                if (step >= kSlots)
                    store_block(step - kSlots, blocks, count, core, lane);
                if (step >= 1 && (count < 0 || step - 1 < count * blocks))
                    compute_block(step - 1, blocks, known, lane);
            }
            for (int slot = 0; slot < kSlots; ++slot) {
                if (known < 0 && count > slot) {
                    wait_flag(PIPE_V, PIPE_MTE2, ::event_t(slot));
                    wait_flag(PIPE_V, PIPE_MTE2, ::event_t(slot + kScaleEventBase));
                    {
                        if (slot == 0)
                            CrossCoreWaitFlag<kGroupFlagMode, PIPE_MTE3>(kPanel0Free);
                        else
                            CrossCoreWaitFlag<kGroupFlagMode, PIPE_MTE3>(kPanel1Free);
                    }
                }
            }
            // Unknown schedules append raw/scale-credit consumers on MTE2
            // after the last output was produced. Retire those waits too;
            // the original MTE3 exit pair alone did not cover that consumer.
            if (known < 0 && count > 0) {
                set_flag(PIPE_MTE2, PIPE_S, ::event_t(kRetirementEvent));
                wait_flag(PIPE_MTE2, PIPE_S, ::event_t(kRetirementEvent));
            }
            set_flag(PIPE_MTE3, PIPE_S, ::event_t(kRetirementEvent));
            wait_flag(PIPE_MTE3, PIPE_S, ::event_t(kRetirementEvent));
        }
    }
};
} // namespace quant_gmm
