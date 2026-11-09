#pragma once
#include <c_api/asc_simd.h>
#include <w8a8/geometry.h>
#include <w8a8/group_export.h>
#include <common/arch2201.h>
namespace w8a8 {
// Four products reuse one 2*BM by G A panel and two BN by G B panels.
// Two L1 slots overlap import/compute, two A/B/C operand slots serve run_cube,
// and a four-panel GM ring decouples FIX from both paired AIV consumers.
class MacroPipeline {
    int64_t rows_;

    // CANN9.1 dav_c220 GetSaturationModeBit<FLOAT>: CTRL bit48=1 is IEEE mode.
    static constexpr uint64_t kFloatIeeeControl = uint64_t(1) << 48;
    static constexpr uint32_t kOperandEventBase = 3;
    // Scalar -> MTE1, once after FMATRIX/repeat configuration.
    static constexpr uint32_t kMatrixStatePublication = 0;
    // Independent scale/partial rings, on both MTE2 -> V ready and
    // V -> MTE2 reuse pairs. Match HEAD's last-reader retirement points.
    static constexpr uint32_t kActivationScaleEventBase = 0;
    static constexpr uint32_t kWeightScaleEventBase = kPanelSlots;
    static constexpr uint32_t kPartialImportReadyBase = 2 * kPanelSlots;
    static constexpr uint32_t kVectorImportEvents = 3 * kPanelSlots;
    static_assert(kVectorImportEvents <= 8);
    // run_vector -> MTE3: a BF16 product half is ready for DMA.
    static constexpr uint32_t kOutputReady = 1;
    // MTE3 -> run_vector: retire each product half before scratch reuse.
    static constexpr uint32_t kOutputPieceRetired = 1;
    __cbuf__ int8_t *l1_;
    __ca__ int8_t *activation_l0a_;
    __cb__ int8_t *weight_l0b_;
    __cc__ int32_t *accumulator_l0c_;
    __gm__ int8_t *input_, *weight_;
    __gm__ half *activation_scale_, *weight_scale_, *bridge_;
    __gm__ bfloat16_t *output_;
    uint32_t core_, subcore_;
    static constexpr uint32_t kGroups = kLogicalK / kGroupElements;
    static constexpr uint32_t kColumnTiles = kOutputColumns / (2 * kMacroTileColumns);
    static constexpr uint32_t kVectorRows = kMacroTileRows / 2;
    static constexpr uint32_t kActivationPanelBytes = 2 * kMacroTileRows * kGroupElements;
    static constexpr uint32_t kWeightPanelBytes = kMacroTileColumns * kGroupElements;
    static constexpr uint32_t kActivationOperandBytes = kMacroTileRows * kGroupElements;
    static constexpr uint32_t kAccumulatorBytes =
        kMacroTileRows * kMacroTileColumns * sizeof(int32_t);
    static constexpr uint32_t kPanelElements = 4 * kMacroTileRows * kMacroTileColumns;
    int64_t count_;
    using Layout = MacroVectorLayout;
    template <class T> __aicore__ inline __ubuf__ T *ub_pointer(uint32_t bytes) {
        return reinterpret_cast<__ubuf__ T *>(uint64_t(bytes));
    }
    __aicore__ inline __cbuf__ int8_t *activation_l1(uint32_t slot) {
        return l1_ + (slot * kActivationPanelBytes);
    }
    __aicore__ inline __cbuf__ int8_t *weight_l1(uint32_t slot) {
        return l1_ + (2 * kActivationPanelBytes + slot * kWeightPanelBytes);
    }
    struct Tile {
        int64_t row;
        uint32_t column, batch;
    };
    __aicore__ inline Tile coordinates(int64_t tile) const {
        uint32_t batch = 0;
        if (kWeightBatches != 1) {
            batch = tile % kWeightBatches;
            tile /= kWeightBatches;
        }
        return {tile / kColumnTiles * (2 * kMacroTileRows),
                uint32_t(tile % kColumnTiles) * (2 * kMacroTileColumns), batch};
    }
    __aicore__ inline void load_panel(int64_t generation, const Tile &tile, uint32_t group) {
        const int64_t row = tile.row;
        const uint32_t column = tile.column, batch = tile.batch;
        const uint32_t slot = generation % kPanelSlots;
        wait_flag(PIPE_MTE1, PIPE_MTE2, ::event_t(slot));
        asc_copy_gm2l1_nd2nz(
            activation_l1(slot),
            input_ + ((int64_t(batch) * rows_ + row) * kLogicalK + group * kGroupElements), 1,
            uint16_t(2 * kMacroTileRows), uint16_t(kGroupElements), 0, uint16_t(kLogicalK),
            uint16_t(2 * kMacroTileRows), 1, 0);
#pragma unroll
        for (uint32_t column_part = 0; column_part < 2; ++column_part) {
            auto destination = weight_l1(slot) + (column_part * 2 * kWeightPanelBytes);
            if (kNz) {
                const int64_t offset =
                    int64_t(group) * kGroupElements * kWeightBatches * kOutputColumns +
                    (int64_t(batch) * kOutputColumns + column + column_part * kMacroTileColumns) *
                        32;
                const uint64_t stride =
                    uint64_t(kWeightBatches) * kOutputColumns - kMacroTileColumns;
                if (stride <= UINT16_MAX)
                    asc_copy_gm2l1(reinterpret_cast<__cbuf__ void *>(destination),
                                   reinterpret_cast<__gm__ void *>((weight_ + (offset))),
                                   uint16_t(kGroupElements / 32), uint16_t(kMacroTileColumns),
                                   uint16_t(stride), 0);
                else
                    for (uint32_t block = 0; block < kGroupElements / 32; ++block)
                        asc_copy_gm2l1(reinterpret_cast<__cbuf__ void *>(
                                           (destination + (block * kMacroTileColumns * 32))),
                                       reinterpret_cast<__gm__ void *>(
                                           (weight_ + (offset + int64_t(block) * kWeightBatches *
                                                                    kOutputColumns * 32))),
                                       uint32_t((kMacroTileColumns * 32) * 1));
            } else
                asc_copy_gm2l1_nd2nz(destination,
                                     weight_ + ((int64_t(batch) * kOutputColumns + column +
                                                 column_part * kMacroTileColumns) *
                                                    kLogicalK +
                                                group * kGroupElements),
                                     1, uint16_t(kMacroTileColumns), uint16_t(kGroupElements), 0,
                                     uint16_t(kLogicalK), uint16_t(kMacroTileColumns), 1, 0);
        }
        set_flag(PIPE_MTE2, PIPE_MTE1, ::event_t(slot));
    }
    // Four exports share two independent C0 slots. UnitFlag3 owns C0/FIX
    // handoff; the GM ring credit is consumed before its first overwrite.
    __aicore__ inline void store_product(int64_t generation, uint32_t product) {
        const uint32_t ring = generation % kMacroBridgeSlots;
        asc_copy_l0c2gm(
            bridge_ + (int64_t(core_) * kMacroBridgeSlots + ring) * kPanelElements +
                product * kMacroTileRows * kMacroTileColumns,
            accumulator_l0c_ + product % 2 * kAccumulatorBytes / sizeof(int32_t),
            uint16_t(kMacroTileColumns), uint16_t(kMacroTileRows), kMacroTileColumns,
            uint16_t(kMacroTileRows), kGroupExportUnitFlag, uint64_t(::QuantMode_t::DEQF16),
            0, false, true);
    }
    __aicore__ inline void compute_panel(int64_t generation) {
        const uint32_t slot = generation % kPanelSlots, ring = generation % kMacroBridgeSlots;
        // HEAD: A0[0] survives the two products of row0; A0[1] is already
        // retired by the B1 reuse wait before its next import.
        wait_flag(PIPE_M, PIPE_MTE1, ::event_t(kOperandEventBase));
        wait_flag(PIPE_MTE2, PIPE_MTE1, ::event_t(slot));
#pragma unroll
        for (uint32_t row_part = 0; row_part < 2; ++row_part) {
            auto a = activation_l0a_ + row_part * kActivationOperandBytes;
            asc_copy_l12l0a(a, activation_l1(slot) + row_part * kMacroTileRows * 32,
                            kGroupElements, kMacroTileRows, 0, 0, 1, 1, 1, 1, 1, 1,
                            false, false, false, false, kGroupElements);
            if (row_part == 1)
                set_flag(PIPE_MTE1, PIPE_MTE2, ::event_t(slot));
#pragma unroll
            for (uint32_t column_part = 0; column_part < 2; ++column_part) {
                auto b = weight_l0b_ + column_part * kWeightPanelBytes;
                auto c = accumulator_l0c_ + column_part * kAccumulatorBytes / sizeof(int32_t);
                if (row_part == 0) {
                    wait_flag(PIPE_M, PIPE_MTE1,
                              ::event_t(kOperandEventBase + 2 + column_part));
                    asc_copy_l12l0b(b, weight_l1(slot) + column_part * 2 * kWeightPanelBytes,
                                    0, uint8_t(kMacroTileColumns * kGroupElements / 512), 1, 0);
                }
                // The final product reuses both operands just consumed by M;
                // no intervening MTE1 instruction needs another ready event.
                if (row_part == 0 || column_part == 0) {
                    const uint32_t event = row_part * 2 + column_part;
                    set_flag(PIPE_MTE1, PIPE_M, ::event_t(event));
                    wait_flag(PIPE_MTE1, PIPE_M, ::event_t(event));
                }
                asc_mmad(c, a, b, uint16_t(kMacroTileRows), uint16_t(kGroupElements),
                         uint16_t(kMacroTileColumns), 3, false, false, true);
                if (row_part == 0 && column_part == 1)
                    set_flag(PIPE_M, PIPE_MTE1, ::event_t(kOperandEventBase));
                if (row_part == 1)
                    set_flag(PIPE_M, PIPE_MTE1,
                             ::event_t(kOperandEventBase + 2 + column_part));
                // Permit the first MMAD to run while the previous GM reader
                // returns its ring credit, matching HEAD's compute/FIX order.
                if (row_part == 0 && column_part == 0 && generation >= kMacroBridgeSlots)
                    asc_sync_block_wait(PIPE_FIX, ring);
                store_product(generation, row_part * 2 + column_part);
            }
        }
        asc_sync_block_arrive(PIPE_FIX, ring + kMacroBridgeSlots);
    }
    __aicore__ inline void run_cube() {
        configure_group_export(kGroupElements);
        // run clears padding/boundary; repeat/Fmatrix are private state.
        set_l3d_rpt(uint64_t(1) << 16);
        // Raw (2*BM)|(1<<16) is H=1,W=2*BM in the C++ API.
        set_fmatrix(uint64_t(2 * kMacroTileRows) | (uint64_t(1) << 16));
        set_flag(PIPE_S, PIPE_MTE1, ::event_t(kMatrixStatePublication));
        wait_flag(PIPE_S, PIPE_MTE1, ::event_t(kMatrixStatePublication));
        for (uint32_t slot = 0; slot < kPanelSlots; ++slot)
            set_flag(PIPE_MTE1, PIPE_MTE2, ::event_t(slot));
#pragma unroll
        for (uint32_t slot = 0; slot < 4; ++slot) {
            if (slot != 1)
                set_flag(PIPE_M, PIPE_MTE1, ::event_t(kOperandEventBase + slot));
        }
        int64_t tile_index = core_;
        Tile tile = coordinates(tile_index);
        uint32_t group = 0;
        for (int64_t step = 0; step <= count_; ++step) {
            if (step < count_) {
                load_panel(step, tile, group);
                // Only a new output tile changes row/column/batch. Carry the
                // K-group cursor instead of dividing the generation per group.
                if (++group == kGroups) {
                    group = 0;
                    tile_index += kWorkers;
                    if (step + 1 < count_)
                        tile = coordinates(tile_index);
                }
            }
            if (step)
                compute_panel(step - 1);
        }
        for (uint32_t slot = 0; slot < kPanelSlots; ++slot)
            wait_flag(PIPE_MTE1, PIPE_MTE2, ::event_t(slot));
#pragma unroll
        for (uint32_t slot = 0; slot < 4; ++slot) {
            if (slot != 1)
                wait_flag(PIPE_M, PIPE_MTE1, ::event_t(kOperandEventBase + slot));
        }
        // Final retirement covers MTE2/MTE1/run_cube/FIX consumers together.
        pipe_barrier(PIPE_ALL);
    }
    __aicore__ inline void run_vector() {
        const Layout layout(kMacroTileRows, kMacroTileColumns);
        const uint32_t half_columns = kMacroTileColumns / 2;
        auto part = ub_pointer<half>(0), activation = ub_pointer<half>(layout.activation),
             weight = ub_pointer<half>(layout.weight);
        auto coefficient = ub_pointer<half>(layout.coefficient),
             broadcast = ub_pointer<half>(layout.broadcast);
        auto total = ub_pointer<float>(layout.total);
        auto output = ub_pointer<bfloat16_t>(layout.output);
        bool output_pending = false;
#pragma unroll
        for (uint32_t slot = 0; slot < kVectorImportEvents; ++slot)
            set_flag(PIPE_V, PIPE_MTE2, ::event_t(slot));
        int64_t tile_index = core_;
        Tile tile = coordinates(tile_index);
        uint32_t group = 0;
        for (int64_t generation = 0; generation < count_; ++generation) {
            const int64_t row = tile.row;
            const uint32_t column = tile.column, batch = tile.batch;
            const uint32_t slot = generation % kPanelSlots, ring = generation % kMacroBridgeSlots;
            if (!group) {
                // Retire the preceding tile's last Cast reader of total.
                // Its BF16 output DMA has a separate scratch lifetime.
                if (generation)
                    pipe_barrier(PIPE_V);
                asc_duplicate(total, float(0), 4 * kVectorRows * kMacroTileColumns);
            }
            wait_flag(PIPE_V, PIPE_MTE2, ::event_t(slot + kActivationScaleEventBase));
            asc_copy_gm2ub_align((activation + (slot * 2 * kMacroTileRows)),
                           (activation_scale_ + ((int64_t(batch) * kGroups + group) * rows_ + row)),
                           uint32_t((2 * kMacroTileRows) * sizeof(half)));
            set_flag(PIPE_MTE2, PIPE_V, ::event_t(slot + kActivationScaleEventBase));
            wait_flag(PIPE_V, PIPE_MTE2, ::event_t(slot + kWeightScaleEventBase));
#pragma unroll
            for (uint32_t column_part = 0; column_part < 2; ++column_part) {
                const int64_t offset = int64_t(group) * kWeightBatches * kOutputColumns +
                                       int64_t(batch) * kOutputColumns + column +
                                       column_part * kMacroTileColumns;
                asc_copy_gm2ub(
                    (weight + (slot * 2 * kMacroTileColumns + column_part * kMacroTileColumns)),
                    (weight_scale_ + (offset + half_columns)),
                    uint32_t((half_columns) * sizeof(half)));
                asc_copy_gm2ub((weight + (slot * 2 * kMacroTileColumns +
                                          column_part * kMacroTileColumns + half_columns)),
                               (weight_scale_ + (offset)), uint32_t((half_columns) * sizeof(half)));
            }
            set_flag(PIPE_MTE2, PIPE_V, ::event_t(slot + kWeightScaleEventBase));
            asc_sync_block_wait(PIPE_MTE2, ring + kMacroBridgeSlots);
#pragma unroll
            for (uint32_t micro = 0; micro < 4; ++micro) {
                const uint32_t product = 3 - micro, part_slot = product % 2;
                wait_flag(PIPE_V, PIPE_MTE2, ::event_t(part_slot + kPartialImportReadyBase));
                asc_copy_gm2ub(
                    (part + (part_slot * kVectorRows * kMacroTileColumns)),
                    (bridge_ + ((int64_t(core_) * kMacroBridgeSlots + ring) * kPanelElements +
                                product * kMacroTileRows * kMacroTileColumns +
                                subcore_ * kVectorRows * kMacroTileColumns)),
                    uint32_t((kVectorRows * kMacroTileColumns) * sizeof(half)));
                set_flag(PIPE_MTE2, PIPE_V, ::event_t(part_slot + kPartialImportReadyBase));
                if (micro == 3 && generation + kMacroBridgeSlots < count_)
                    asc_sync_block_arrive(PIPE_MTE2, ring);
                if (micro == 0)
                    wait_flag(PIPE_MTE2, PIPE_V, ::event_t(slot + kActivationScaleEventBase));
                asc_brcb(
                    reinterpret_cast<__ubuf__ uint16_t *>(broadcast),
                    reinterpret_cast<__ubuf__ uint16_t *>(
                        (activation + (slot * 2 * kMacroTileRows +
                                       product / 2 * kMacroTileRows + subcore_ * kVectorRows))),
                    1, 8, kVectorRows / 8);
                if (micro == 3)
                    set_flag(PIPE_V, PIPE_MTE2, ::event_t(slot + kActivationScaleEventBase));
                pipe_barrier(PIPE_V);
                if (micro == 0)
                    wait_flag(PIPE_MTE2, PIPE_V, ::event_t(slot + kWeightScaleEventBase));
                {
                    asc_set_vector_mask((uint64_t(kMacroTileColumns)) >= 128 ? UINT64_MAX : 0,
                                        UINT64_MAX);
                    asc_mul(coefficient,
                            (weight +
                             (slot * 2 * kMacroTileColumns + product % 2 * kMacroTileColumns)),
                            broadcast, uint8_t(kVectorRows), 1, 1, 0,
                            uint8_t(kMacroTileColumns / 16), 0, 1);
                };
                if (micro == 3)
                    set_flag(PIPE_V, PIPE_MTE2, ::event_t(slot + kWeightScaleEventBase));
                wait_flag(PIPE_MTE2, PIPE_V, ::event_t(part_slot + kPartialImportReadyBase));
                pipe_barrier(PIPE_V);
                asc_set_vector_mask(0, (half_columns) >= 64
                                           ? UINT64_MAX
                                           : (uint64_t(1) << ((half_columns) & 63)) - 1);
#pragma unroll
                for (uint32_t half_index = 0; half_index < 2; ++half_index)
                    asc_fma((total + ((product * 2 + half_index) * kVectorRows * half_columns)),
                            (part + (part_slot * kVectorRows * kMacroTileColumns +
                                     half_index * half_columns)),
                            (coefficient + ((1 - half_index) * half_columns)),
                            uint8_t(kVectorRows), 1, 1, 1, 8, 8, 8);
                set_flag(PIPE_V, PIPE_MTE2, ::event_t(part_slot + kPartialImportReadyBase));
                if (group + 1 == kGroups) {
                    pipe_barrier(PIPE_V);
                    for (uint32_t half_index = 0; half_index < 2; ++half_index) {
                        if (output_pending)
                            wait_flag(PIPE_MTE3, PIPE_V, ::event_t(kOutputPieceRetired));
                        {
                            asc_set_vector_mask(0, UINT64_MAX);
                            asc_float2bfloat16_rn(
                                output,
                                (total + ((product * 2 + half_index) * kVectorRows * half_columns)),
                                uint8_t(kVectorRows * half_columns / 64), 1, 1, 4, 8);
                        };
                        set_flag(PIPE_V, PIPE_MTE3, ::event_t(kOutputReady));
                        wait_flag(PIPE_V, PIPE_MTE3, ::event_t(kOutputReady));
                        const int64_t offset =
                            ((row + product / 2 * kMacroTileRows + subcore_ * kVectorRows) *
                                 kWeightBatches +
                             batch) *
                                kOutputColumns +
                            column + product % 2 * kMacroTileColumns + half_index * half_columns;
                        const uint64_t stride_bytes =
                            (uint64_t(kWeightBatches) * kOutputColumns - half_columns) *
                            sizeof(bfloat16_t);
                        if (stride_bytes / 32 <= UINT16_MAX)
                            asc_copy_ub2gm((output_ + (offset)), output, uint16_t(kVectorRows),
                                           uint16_t(half_columns / 16), 0,
                                           uint16_t(stride_bytes / 32));
                        else if (stride_bytes <= UINT32_MAX)
                            asc_copy_ub2gm_align((output_ + (offset)), output,
                                                 uint16_t(kVectorRows),
                                                 half_columns * uint32_t(sizeof(bfloat16_t)), 0, 0,
                                                 0, uint32_t(stride_bytes));
                        set_flag(PIPE_MTE3, PIPE_V, ::event_t(kOutputPieceRetired));
                        output_pending = true;
                    }
                }
            }
            if (++group == kGroups) {
                group = 0;
                tile_index += kWorkers;
                if (generation + 1 < count_)
                    tile = coordinates(tile_index);
            }
        }
#pragma unroll
        for (uint32_t slot = 0; slot < kVectorImportEvents; ++slot)
            wait_flag(PIPE_V, PIPE_MTE2, ::event_t(slot));
        if (output_pending)
            wait_flag(PIPE_MTE3, PIPE_V, ::event_t(kOutputPieceRetired));
        pipe_barrier(PIPE_ALL);
    }

  public:
    __aicore__ explicit MacroPipeline(Sources sources) : rows_(sources.rows) {
        // The C API exposes the paired AIC identity directly on both actors.
        core_ = asc_get_block_idx();
        subcore_ = asc_get_sub_block_id();
        const int64_t tiles = rows_ / (2 * kMacroTileRows) *
                              (kOutputColumns / (2 * kMacroTileColumns)) * kWeightBatches;
        count_ = tiles > core_ ? (tiles - core_ + kWorkers - 1) / kWorkers * kGroups : 0;
        input_ = (__gm__ int8_t *)sources.x;
        weight_ = (__gm__ int8_t *)sources.weight;
        activation_scale_ = (__gm__ half *)sources.as;
        weight_scale_ = (__gm__ half *)sources.ws;
        bridge_ = (__gm__ half *)sources.workspace;
        output_ = (__gm__ bfloat16_t *)sources.out;
    }
    __aicore__ inline void run() {
        if (!count_)
            return;
        asc_init();
        asc_set_ctrl(asc_get_ctrl() | kFloatIeeeControl);
        if ASC_IS_AIC {
            set_atomic_none();
            asc_set_l13d_padding(uint64_t(0));
            asc_set_l13d_size(uint64_t(0));
            l1_ = reinterpret_cast<__cbuf__ int8_t *>(uint64_t(0));
            activation_l0a_ = reinterpret_cast<__ca__ int8_t *>(uint64_t(0));
            weight_l0b_ = reinterpret_cast<__cb__ int8_t *>(uint64_t(0));
            accumulator_l0c_ = reinterpret_cast<__cc__ int32_t *>(uint64_t(0));
            run_cube();
        }
        if ASC_IS_AIV {
            run_vector();
        }
    }
};
} // namespace w8a8
