#pragma once
#include <kernel_operator.h>
#include <c_api/asc_simd.h>
#include <w8a8/geometry.h>
#include <w8a8/group_export.h>
#include <common/arch2201.h>
namespace w8a8 {
using namespace AscendC;
// GM bridge: run_cube/FIX produces two packed panels; both paired AIVs consume
// disjoint rows/columns, then return credit after MTE2 has read the panel.
// L1[2] owns independent A/B credits. L0A[2], L0B[1 or 2] retire after MMAD;
// the hardware unitFlag3 protocol protects the two L0C accumulators from FIX.
template <bool SplitTail> class BlockedPipeline {
    int64_t rows_;
    uint32_t vector_rows_;
#if defined(W8A8_GROUP_STAGE)
    static constexpr uint32_t kArithmeticStage = W8A8_GROUP_STAGE;
#else
    static constexpr uint32_t kArithmeticStage = kGroupStageCapacity;
#endif
    static constexpr bool kSplitGroup = W8A8_SPLIT_GROUP != 0;
    static constexpr uint32_t kActivationSlots = W8A8_SINGLE_A ? 1 : kPanelSlots;
    // The entry dispatches full tiles versus row subtiles at runtime inside
    // one binary. Full waves keep constant instruction extents in hot loops.
    static constexpr bool kRowSubtiles = SplitTail;

    __cbuf__ int8_t *l1_;
    __ca__ int8_t *activation_l0a_;
    __cb__ int8_t *weight_l0b_;
    __cc__ int32_t *accumulator_l0c_;
    __gm__ int8_t *input_, *weight_;
    __gm__ half *activation_scale_, *weight_scale_, *bridge_;
    __gm__ bfloat16_t *output_;
    static constexpr uint32_t kOperandEventBase = 3;
    // CANN 9.1 matmul/stage/compute/mmad_compute.h requires PIPE_M below ten
    // accumulator_l0c fractals. Basic Mmad does not insert that barrier itself.
    static constexpr uint32_t kShortMmadFractals = 10;
    // Scalar -> MTE1, once after FMATRIX/repeat configuration.
    static constexpr uint32_t kMatrixStatePublication = 0;
    // MTE1 -> MTE2: the sole A panel in the single-A dataflow.
    static constexpr uint32_t kSingleActivationCredit = 0;
    // Independent MTE2/MTE1/run_cube/FIX -> Scalar pairs, only at run_cube exit.
    static constexpr uint32_t kCubeRetirement = 0;
    // Independent run_vector/MTE2/MTE3 -> Scalar pairs, only at AIV exit.
    static constexpr uint32_t kVectorRetirement = 0;
    // MTE3 -> run_vector: output scratch reuse across complete output tiles.
    static constexpr uint32_t kOutputBufferCredit = 0;
    // run_vector -> MTE3: a completed BF16 cast is ready for output DMA.
    static constexpr uint32_t kOutputReady = 0;
    // MTE3 -> run_vector: retire the first half before reusing its scratch.
    static constexpr uint32_t kOutputHalfRetired = 1;
    uint32_t core_, subcore_;
    static constexpr uint32_t kGroups = kLogicalK / kGroupElements;
    static constexpr uint32_t kColumnTiles = kOutputColumns / kTileColumns;
    static constexpr uint32_t kTileElements = kTileRows * kTileColumns;
    static constexpr uint32_t kPanels = (kGroups + kPanelGroups - 1) / kPanelGroups;
    static constexpr uint32_t kWeightOperandSlots =
        kOperandSlots * kTileColumns * (kSplitGroup ? kGroupElements / 2 : kGroupElements) <=
                arch2201::kL0BBytes
            ? kOperandSlots
            : 1;
    uint32_t batch_, local_worker_, batch_workers_;
    static constexpr int64_t kScaleColumns = int64_t(kWeightBatches) * kOutputColumns;
    static constexpr uint64_t kBridgeStrideElements = bridge_elements(kGeometry);
    static constexpr uint32_t kActivationPanelBytes = kTileRows * kPanelGroups * kGroupElements;
    static constexpr uint32_t kWeightPanelBytes = kTileColumns * kPanelGroups * kGroupElements;
    static constexpr uint32_t kActivationOperandBytes = OperandStorage::kActivationSlotBytes;
    static constexpr uint32_t kWeightOperandBytes = OperandStorage::kWeightSlotBytes;
    static constexpr uint32_t kAccumulatorBytes = OperandStorage::kAccumulatorSlotBytes;
    uint32_t resident_activation_bytes_ = 0, weight_l1_base_ = 0;
    int64_t tasks_, jobs_;
    struct Tile {
        int64_t row;
        uint32_t batch, column, rows;
        uint32_t compute_rows;
    };
    uint32_t compute_rows_ = kTileRows;
    __aicore__ inline uint32_t compute_rows() const {
        return kRowSubtiles ? compute_rows_ : kTileRows;
    }
    // BRCB broadcasts eight rows per repeat. For a single incomplete row
    // tile, keep the physical DMA/storage pitch but compute only the runtime
    // row extent rounded to this instruction granularity.
    static constexpr uint32_t kBroadcastRowsPerRepeat = 8;
    __aicore__ inline uint32_t column_arithmetic_rows() const {
        return vector_rows_;
    }
    // The first tile is decoded once. Subsequent cyclic jobs advance with
    // batch/column carries, without 64-bit divisions in either actor's loop.
    int64_t row_cursor_ = 0, row_step_ = 0, job_cursor_ = 0;
    int64_t schedule_cursor_ = 0, full_wave_tasks_ = 0;
    uint32_t tail_pieces_ = 1, tail_shift_ = 0;
    uint32_t batch_cursor_ = 0, column_cursor_ = 0, batch_step_ = 0, column_step_ = 0;
    __aicore__ inline Tile next_tile() {
        Tile tile{row_cursor_, batch_cursor_, column_cursor_ * kTileColumns,
                  uint32_t(min(int64_t(kTileRows), rows_ - row_cursor_)), kTileRows};
        if (kRowSubtiles && tail_pieces_ != 1 && schedule_cursor_ >= full_wave_tasks_) {
            const int64_t tail = schedule_cursor_ - full_wave_tasks_;
            const int64_t original = full_wave_tasks_ + (tail >> tail_shift_);
            const uint32_t piece = uint32_t(tail) & (tail_pieces_ - 1);
            const int64_t local = original / kWeightBatches;
            tile.compute_rows = kTileRows >> tail_shift_;
            tile.row = (local / kColumnTiles) * kTileRows + piece * tile.compute_rows;
            tile.batch = original % kWeightBatches;
            tile.column = (local % kColumnTiles) * kTileColumns;
            tile.rows = tile.compute_rows;
        }
        schedule_cursor_ += kWorkers;
        if (++job_cursor_ < jobs_) {
            batch_cursor_ += batch_step_;
            const uint32_t batch_carry = batch_cursor_ >= kWeightBatches;
            if (batch_carry)
                batch_cursor_ -= kWeightBatches;
            column_cursor_ += column_step_ + batch_carry;
            row_cursor_ += row_step_;
            if (column_cursor_ >= kColumnTiles) {
                column_cursor_ -= kColumnTiles;
                row_cursor_ += kTileRows;
            }
        }
        return tile;
    }
    template <class T> __aicore__ inline __ubuf__ T *ub_pointer(uint32_t bytes) {
        return reinterpret_cast<__ubuf__ T *>(uint64_t(bytes));
    }
    __aicore__ inline __cbuf__ int8_t *activation_l1(uint32_t slot) {
        return l1_ +
               ((kActivationSlots == 1 ? kSingleActivationCredit : slot) * kActivationPanelBytes);
    }
    __aicore__ inline __cbuf__ int8_t *weight_l1(uint32_t slot) {
        return l1_ + (weight_l1_base_ + slot * kWeightPanelBytes);
    }
    enum class OperandImport { Both, Activation, Weight };
    // These three finite import stages encode operand ownership, never shape.
    // The double-A entry retains one fused A/B producer stage.
    template <OperandImport Mode>
    __aicore__ inline void load_panel(const Tile &tile, uint32_t group, uint32_t groups,
                                      int64_t generation) {
        const uint32_t slot = generation % kPanelSlots;
        if constexpr (Mode != OperandImport::Weight) {
            if (!resident_activation_bytes_) {
                if (!kSplitGroup || generation >= kPanelSlots)
                    wait_flag(PIPE_MTE1, PIPE_MTE2,
                              ::event_t(kActivationSlots == 1 ? kSingleActivationCredit : slot));
                if (tile.rows != compute_rows() && rows_ > kTileRows) {
                    {
                        asc_fill_value_config fill{};
                        fill.repeat = 1;
                        fill.blk_num = uint16_t(kActivationPanelBytes / 32);
                        fill.dst_gap = 0;
                        asc_fill_l1(reinterpret_cast<__cbuf__ uint32_t *>(activation_l1(slot)),
                                    uint32_t(0), fill);
                    };
                    pipe_barrier(PIPE_MTE2);
                }
                asc_copy_gm2l1_nd2nz(activation_l1(slot),
                                     input_ +
                                         ((int64_t(tile.batch) * rows_ + tile.row) * kLogicalK +
                                          group * kGroupElements),
                                     1, uint16_t(tile.rows), uint16_t(groups * kGroupElements), 0,
                                     uint16_t(kLogicalK), uint16_t(kTileRows), 1, 0);
            }
        }
        if constexpr (Mode != OperandImport::Activation) {
            if (!kSplitGroup || generation >= kPanelSlots)
                wait_flag(PIPE_MTE1, PIPE_MTE2, ::event_t(slot + kPanelSlots));
            if (kNz) {
                const int64_t offset =
                    int64_t(group) * kGroupElements * kWeightBatches * kOutputColumns +
                    (int64_t(tile.batch) * kOutputColumns + tile.column) * 32;
                const uint64_t stride = uint64_t(kWeightBatches) * kOutputColumns - kTileColumns;
                if (stride <= UINT16_MAX) {
                    asc_copy_gm2l1(reinterpret_cast<__cbuf__ void *>(weight_l1(slot)),
                                   reinterpret_cast<__gm__ void *>((weight_ + (offset))),
                                   uint16_t(groups * kGroupElements / 32), uint16_t(kTileColumns),
                                   uint16_t(stride), 0);
                } else {
                    for (uint32_t block = 0; block < groups * kGroupElements / 32; ++block)
                        asc_copy_gm2l1(reinterpret_cast<__cbuf__ void *>(
                                           (weight_l1(slot) + (block * kTileColumns * 32))),
                                       reinterpret_cast<__gm__ void *>(
                                           (weight_ + (offset + int64_t(block) * kWeightBatches *
                                                                    kOutputColumns * 32))),
                                       uint32_t((kTileColumns * 32) * 1));
                }
            } else {
                asc_copy_gm2l1_nd2nz(
                    weight_l1(slot),
                    weight_ + ((int64_t(tile.batch) * kOutputColumns + tile.column) * kLogicalK +
                               group * kGroupElements),
                    1, uint16_t(kTileColumns), uint16_t(groups * kGroupElements), 0,
                    uint16_t(kLogicalK), uint16_t(kTileColumns), 1, 0);
            }
        }
        if constexpr (Mode != OperandImport::Weight)
            set_flag(PIPE_MTE2, PIPE_MTE1, ::event_t(slot));
    }
    // A worker with one output tile has no following tile whose B import
    // can overlap this dot. Use the same bounded ub_pointer/ring with one complete
    // G256 operand in weight_l0b; two activation_l0a/accumulator_l0c slots still overlap import and
    // FIX. M_MTE1 A credits3/4 protect the alternating A slots; B credit5 protects the entire B
    // arena. Credits exist only for future consumers.
    __aicore__ inline void compute_compact_group(uint32_t groups, int64_t generation,
                                                 int64_t group_generation) {
        constexpr uint32_t kCompactWeightCredit = kOperandEventBase + kOperandSlots;
        const uint32_t slot = generation % kPanelSlots;
        wait_flag(PIPE_MTE2, PIPE_MTE1, ::event_t(slot));
        const uint32_t first_activation_group = resident_activation_bytes_ ? group_generation : 0;
        const auto activation_panel = resident_activation_bytes_ ? l1_ : activation_l1(slot);
#pragma unroll
        for (uint32_t group = 0; group < kSplitGroupCapacity; ++group) {
            if (group >= groups)
                break;
            const int64_t dot = group_generation + group;
            const uint32_t operand = uint64_t(dot) & (kOperandSlots - 1);
            auto a = activation_l0a_ + (operand * kActivationOperandBytes);
            auto b = weight_l0b_ + (0);
            auto c = accumulator_l0c_ + (operand * kAccumulatorBytes / sizeof(int32_t));
            if (dot >= kOperandSlots)
                wait_flag(PIPE_M, PIPE_MTE1, ::event_t(kOperandEventBase + operand));
            asc_copy_l12l0a(a,
                            (activation_panel +
                             ((first_activation_group + group) * kGroupElements * kTileRows)),
                            0, uint8_t(kGroupElements / 32), 1, 0);
            if (dot)
                wait_flag(PIPE_M, PIPE_MTE1, ::event_t(kCompactWeightCredit));
            asc_copy_l12l0b(b, (weight_l1(slot) + (group * kGroupElements * kTileColumns)), 0,
                            uint8_t(kTileColumns * kGroupElements / 512), 1, 0);
            if (group + 1 == groups && generation + kPanelSlots < tasks_) {
                if (!resident_activation_bytes_)
                    set_flag(PIPE_MTE1, PIPE_MTE2, ::event_t(slot));
                set_flag(PIPE_MTE1, PIPE_MTE2, ::event_t(slot + kPanelSlots));
            }
            set_flag(PIPE_MTE1, PIPE_M, ::event_t(operand));
            wait_flag(PIPE_MTE1, PIPE_M, ::event_t(operand));
            asc_mmad(c, a, b, uint16_t(kTileRows), uint16_t(kGroupElements), uint16_t(kTileColumns),
                     3, false, false, true);
            if (dot + kOperandSlots < jobs_ * kGroups)
                set_flag(PIPE_M, PIPE_MTE1, ::event_t(kOperandEventBase + operand));
            if (dot + 1 < jobs_ * kGroups)
                set_flag(PIPE_M, PIPE_MTE1, ::event_t(kCompactWeightCredit));
            if (!group && generation >= kPanelSlots)
                CrossCoreWaitFlag<2, PIPE_FIX>(slot);
            asc_copy_l0c2gm((bridge_ + (core_ * kBridgeStrideElements +
                                        (slot * kPanelGroups + group) * kTileElements)),
                            c, uint16_t(kTileColumns), uint16_t(kTileRows), kTileColumns,
                            uint16_t(kTileRows), kGroupExportUnitFlag,
                            uint64_t(::QuantMode_t::DEQF16), 0, false, true);
        }
        CrossCoreSetFlag<2, PIPE_FIX>(slot + kPanelSlots);
    }
    // G256/short-row batched decode keeps two K128 operand pairs in L0B.
    // Both exact INT32 halves accumulate before the single FP16 bridge round.
    __aicore__ inline void compute_split_group(uint32_t groups, int64_t generation,
                                               int64_t group_generation) {
        if (jobs_ == 1) {
            compute_compact_group(groups, generation, group_generation);
            return;
        }
        const uint32_t slot = generation % kPanelSlots;
        const uint32_t dot_columns = kGroupElements / 2;
        wait_flag(PIPE_MTE2, PIPE_MTE1, ::event_t(slot));
#pragma unroll
        for (uint32_t group = 0; group < kSplitGroupCapacity; ++group) {
            if (group >= groups)
                break;
            const uint32_t accumulator_slot = (group_generation + group) % kOperandSlots;
            auto c = accumulator_l0c_ + (accumulator_slot * kAccumulatorBytes / sizeof(int32_t));
#pragma unroll
            for (uint32_t half_index = 0; half_index < 2; ++half_index) {
                const uint32_t offset = group * kGroupElements + half_index * dot_columns;
                auto a = activation_l0a_ + (half_index * kActivationOperandBytes);
                auto b = weight_l0b_ + (half_index * kWeightOperandBytes);
                if (group_generation + group)
                    wait_flag(PIPE_M, PIPE_MTE1, ::event_t(kOperandEventBase + half_index));
                asc_copy_l12l0a(a, (activation_l1(slot) + (offset * kTileRows)), 0,
                                uint8_t(dot_columns / 32), 1, 0);
                asc_copy_l12l0b(b, (weight_l1(slot) + (offset * kTileColumns)), 0,
                                uint8_t(kTileColumns * dot_columns / 512), 1, 0);
                if (group + 1 == groups && half_index == 1 && generation + kPanelSlots < tasks_) {
                    set_flag(PIPE_MTE1, PIPE_MTE2,
                             ::event_t(kActivationSlots == 1 ? kSingleActivationCredit : slot));
                    set_flag(PIPE_MTE1, PIPE_MTE2, ::event_t(slot + kPanelSlots));
                }
                set_flag(PIPE_MTE1, PIPE_M, ::event_t(half_index));
                wait_flag(PIPE_MTE1, PIPE_M, ::event_t(half_index));
                asc_mmad(c, a, b, uint16_t(kTileRows), uint16_t(dot_columns),
                         uint16_t(kTileColumns), uint8_t(half_index == 1 ? 3 : 2), false, false,
                         half_index == 0);
                if (group_generation + group + 1 < jobs_ * kGroups)
                    set_flag(PIPE_M, PIPE_MTE1, ::event_t(kOperandEventBase + half_index));
            }
            if (!group && generation >= kPanelSlots)
                CrossCoreWaitFlag<2, PIPE_FIX>(slot);
            asc_copy_l0c2gm((bridge_ + (core_ * kBridgeStrideElements +
                                        (slot * kPanelGroups + group) * kTileElements)),
                            c, uint16_t(kTileColumns), uint16_t(kTileRows), kTileColumns,
                            uint16_t(kTileRows), kGroupExportUnitFlag,
                            uint64_t(::QuantMode_t::DEQF16), 0, false, true);
        }
        CrossCoreSetFlag<2, PIPE_FIX>(slot + kPanelSlots);
    }
    __aicore__ inline void compute_panel(uint32_t groups, int64_t generation,
                                         int64_t group_generation) {
        if constexpr (kSplitGroup) {
            compute_split_group(groups, generation, group_generation);
            return;
        }
        const uint32_t slot = generation % kPanelSlots;
        wait_flag(PIPE_MTE2, PIPE_MTE1, ::event_t(slot));
        const uint32_t first_operand_slot = uint64_t(group_generation) & (kOperandSlots - 1);
        for (uint32_t first_group = 0; first_group < groups; first_group += kArithmeticStage) {
#pragma unroll
            for (uint32_t lane = 0; lane < kArithmeticStage; ++lane) {
                const uint32_t group = first_group + lane;
                if (group >= groups)
                    break;
                const uint32_t aslot = (first_operand_slot + group) & (kOperandSlots - 1);
                // L0B owns either one or two slots. Masking avoids a runtime
                // 64-bit remainder in every group without restricting dimensions.
                const uint32_t bslot = (first_operand_slot + group) & (kWeightOperandSlots - 1);
                auto a = activation_l0a_ + (aslot * kActivationOperandBytes);
                auto b = weight_l0b_ + (bslot * kWeightOperandBytes);
                auto c = accumulator_l0c_ + (aslot * kAccumulatorBytes / sizeof(int32_t));
                wait_flag(PIPE_M, PIPE_MTE1, ::event_t((kOperandEventBase + aslot)));
                if (kTileRows == 16) {
                    asc_copy_l12l0a(a, (activation_l1(slot) + (group * kGroupElements * kTileRows)),
                                    0, uint8_t(kGroupElements / 32), 1, 0);
                } else {
                    asc_copy_l12l0a(a, activation_l1(slot) + group * kGroupElements * kTileRows,
                                    kGroupElements, compute_rows(), 0, 0, 1, 1, 1, 1, 1, 1, false,
                                    false, false, false, kGroupElements);
                }
                if (group + 1 == groups)
                    set_flag(PIPE_MTE1, PIPE_MTE2,
                             ::event_t(kActivationSlots == 1 ? kSingleActivationCredit : slot));
                wait_flag(PIPE_M, PIPE_MTE1,
                          ::event_t((kOperandEventBase + kOperandSlots + bslot)));
                asc_copy_l12l0b(b, (weight_l1(slot) + (group * kGroupElements * kTileColumns)), 0,
                                uint8_t(kTileColumns * kGroupElements / 512), 1, 0);
                if (group + 1 == groups)
                    set_flag(PIPE_MTE1, PIPE_MTE2, ::event_t(slot + kPanelSlots));
                set_flag(PIPE_MTE1, PIPE_M, ::event_t(aslot));
                wait_flag(PIPE_MTE1, PIPE_M, ::event_t(aslot));
                asc_mmad(c, a, b, uint16_t(compute_rows()), uint16_t(kGroupElements),
                         uint16_t(kTileColumns), 3, false, false, true);
                if (kTileRows / BLOCK_CUBE * (kTileColumns / BLOCK_CUBE) < kShortMmadFractals)
                    pipe_barrier(PIPE_M);
                set_flag(PIPE_M, PIPE_MTE1, ::event_t((kOperandEventBase + aslot)));
                set_flag(PIPE_M, PIPE_MTE1, ::event_t((kOperandEventBase + kOperandSlots + bslot)));
                if (!group && generation >= kPanelSlots)
                    CrossCoreWaitFlag<2, PIPE_FIX>(slot);
                asc_copy_l0c2gm((bridge_ + (core_ * kBridgeStrideElements +
                                            (slot * kPanelGroups + group) * kTileElements)),
                                c, uint16_t(kTileColumns), uint16_t(compute_rows()), kTileColumns,
                                uint16_t(compute_rows()), kGroupExportUnitFlag,
                                uint64_t(::QuantMode_t::DEQF16), 0, false, true);
            }
        }
        CrossCoreSetFlag<2, PIPE_FIX>(slot + kPanelSlots);
    }
    __aicore__ inline void run_cube() {
        configure_group_export(kGroupElements);
        if (kTileRows != 16) {
            // InitSocState resets padding/boundary. Only LoadData3D needs
            // repeat/Fmatrix state; the short-row 2D entry never reads it.
            set_l3d_rpt(uint64_t(1) << 16);
            set_fmatrix(uint64_t(kTileRows) | (uint64_t(1) << 16));
            set_flag(PIPE_S, PIPE_MTE1, ::event_t(kMatrixStatePublication));
            wait_flag(PIPE_S, PIPE_MTE1, ::event_t(kMatrixStatePublication));
        }
        if (rows_ < kTileRows) {
            // Every decode job has the same invalid rows. Initialize each A
            // slot once; valid-row imports never overwrite this padding.
            {
                asc_fill_value_config fill{};
                fill.repeat = 1;
                fill.blk_num = uint16_t((resident_activation_bytes_
                                             ? resident_activation_bytes_
                                             : kActivationSlots * kActivationPanelBytes) /
                                        32);
                fill.dst_gap = 0;
                asc_fill_l1(reinterpret_cast<__cbuf__ uint32_t *>(l1_), uint32_t(0), fill);
            };
            pipe_barrier(PIPE_MTE2);
        }
        if constexpr (!kSplitGroup) {
            for (uint32_t slot = 0; slot < kActivationSlots; ++slot)
                set_flag(PIPE_MTE1, PIPE_MTE2, ::event_t(slot));
            for (uint32_t slot = 0; slot < kPanelSlots; ++slot)
                set_flag(PIPE_MTE1, PIPE_MTE2, ::event_t(slot + kPanelSlots));
            for (uint32_t slot = 0;
                 slot < (kSplitGroup ? kOperandSlots : kOperandSlots + kWeightOperandSlots);
                 ++slot) {
                // Operand reuse uses this pipeline's named M_MTE1 slot credits.
                set_flag(PIPE_M, PIPE_MTE1, ::event_t((kOperandEventBase + slot)));
            }
        }
        int64_t generation = 0, group_generation = 0;
        for (int64_t job = 0; job < jobs_; ++job) {
            const auto tile = next_tile();
            compute_rows_ = tile.compute_rows;
            if (resident_activation_bytes_) {
                if (tile.rows != kTileRows && rows_ >= kTileRows) {
                    {
                        asc_fill_value_config fill{};
                        fill.repeat = 1;
                        fill.blk_num = uint16_t(resident_activation_bytes_ / 32);
                        fill.dst_gap = 0;
                        asc_fill_l1(reinterpret_cast<__cbuf__ uint32_t *>(l1_), uint32_t(0), fill);
                    };
                    pipe_barrier(PIPE_MTE2);
                }
                // This import precedes all B imports on MTE2. The first
                // panel-ready publication therefore retires A and B together.
                asc_copy_gm2l1_nd2nz(
                    l1_, input_ + ((int64_t(tile.batch) * rows_ + tile.row) * kLogicalK), 1,
                    uint16_t(tile.rows), uint16_t(kLogicalK), 0, uint16_t(kLogicalK),
                    uint16_t(kTileRows), 1, 0);
            }
            if constexpr (kActivationSlots == kPanelSlots) {
                // Double A/B: import the next panel before computing its
                // predecessor; both independent L1 slots retain their credits.
                for (uint32_t step = 0; step <= kPanels; ++step) {
                    if (step < kPanels) {
                        const uint32_t first = step * kPanelGroups;
                        const uint32_t groups = min(kPanelGroups, kGroups - first);
                        load_panel<OperandImport::Both>(tile, first, groups, generation + step);
                    }
                    if (step) {
                        const uint32_t groups =
                            min(kPanelGroups, kGroups - (step - 1) * kPanelGroups);
                        compute_panel(groups, generation + step - 1, group_generation);
                        group_generation += groups;
                    }
                }
            } else {
                // One A/two B: B can prefetch while the preceding A is live.
                // Its last L0 import returns the sole A credit before reload.
                for (uint32_t step = 0; step <= kPanels; ++step) {
                    if (step < kPanels) {
                        const uint32_t first = step * kPanelGroups;
                        load_panel<OperandImport::Weight>(
                            tile, first, min(kPanelGroups, kGroups - first), generation + step);
                    }
                    if (step) {
                        const uint32_t groups =
                            min(kPanelGroups, kGroups - (step - 1) * kPanelGroups);
                        compute_panel(groups, generation + step - 1, group_generation);
                        group_generation += groups;
                    }
                    if (step < kPanels) {
                        const uint32_t first = step * kPanelGroups;
                        load_panel<OperandImport::Activation>(
                            tile, first, min(kPanelGroups, kGroups - first), generation + step);
                    }
                }
            }
            generation += kPanels;
        }
        if constexpr (!kSplitGroup) {
            for (uint32_t slot = 0; slot < kActivationSlots; ++slot)
                wait_flag(PIPE_MTE1, PIPE_MTE2, ::event_t(slot));
            for (uint32_t slot = 0; slot < kPanelSlots; ++slot)
                wait_flag(PIPE_MTE1, PIPE_MTE2, ::event_t(slot + kPanelSlots));
            for (uint32_t slot = 0;
                 slot < (kSplitGroup ? kOperandSlots : kOperandSlots + kWeightOperandSlots);
                 ++slot) {
                wait_flag(PIPE_M, PIPE_MTE1, ::event_t((kOperandEventBase + slot)));
            }
        }
        set_flag(PIPE_MTE2, PIPE_S, ::event_t(kCubeRetirement));
        wait_flag(PIPE_MTE2, PIPE_S, ::event_t(kCubeRetirement));
        set_flag(PIPE_MTE1, PIPE_S, ::event_t(kCubeRetirement));
        wait_flag(PIPE_MTE1, PIPE_S, ::event_t(kCubeRetirement));
        set_flag(PIPE_M, PIPE_S, ::event_t(kCubeRetirement));
        wait_flag(PIPE_M, PIPE_S, ::event_t(kCubeRetirement));
        set_flag(PIPE_FIX, PIPE_S, ::event_t(kCubeRetirement));
        wait_flag(PIPE_FIX, PIPE_S, ::event_t(kCubeRetirement));
    }
    using VectorLayout = BlockedVectorLayout;
    template <bool SplitRows>
    __aicore__ inline void load_vector(const Tile &tile, const VectorLayout &layout,
                                       uint32_t first_group, uint32_t groups, int64_t generation) {
        const uint32_t slot = generation % kPanelSlots;
        const uint32_t rows = layout.rows, columns = layout.columns;
        const uint32_t active_rows = SplitRows ? compute_rows() / 2 : kTileRows;
        const uint32_t active_columns = SplitRows ? kTileColumns : kTileColumns / 2;
        const uint32_t half_columns = active_columns / 2;
        const int64_t row = tile.row + (SplitRows ? subcore_ * active_rows : 0);
        const uint32_t column = tile.column + (SplitRows ? 0 : subcore_ * active_columns);
        const uint32_t valid_rows = SplitRows ? active_rows : tile.rows;
        auto parts = ub_pointer<half>(slot * layout.part_bytes);
        auto activation =
            ub_pointer<half>(layout.activation_offset + slot * layout.activation_bytes);
        auto weight = ub_pointer<half>(layout.weight_offset + slot * layout.weight_bytes);
        if (!kSplitGroup || generation >= kPanelSlots)
            wait_flag(PIPE_V, PIPE_MTE2, ::event_t(slot));
        CrossCoreWaitFlag<2, PIPE_MTE2>(slot + kPanelSlots);
        const uint64_t offset = core_ * kBridgeStrideElements + slot * kPanelGroups * kTileElements;
        if (SplitRows) {
            if constexpr (kRowSubtiles) {
                asc_copy_gm2ub(parts, (bridge_ + (offset + subcore_ * active_rows * kTileColumns)),
                               uint16_t(groups), uint16_t(active_rows * active_columns / 16),
                               uint16_t((kTileElements - active_rows * active_columns) / 16),
                               uint16_t((rows * columns - active_rows * active_columns) / 16));
            } else {
                asc_copy_gm2ub(parts, (bridge_ + (offset + subcore_ * active_rows * kTileColumns)),
                               uint16_t(groups), uint16_t(active_rows * active_columns / 16),
                               uint16_t(active_rows * active_columns / 16), 0);
            }
        } else {
            asc_copy_gm2ub(parts, (bridge_ + (offset + subcore_ * active_columns)),
                           uint16_t(groups * active_rows), uint16_t(active_columns / 16),
                           uint16_t(active_columns / 16), 0);
        }
        if (generation + kPanelSlots < tasks_)
            CrossCoreSetFlag<2, PIPE_MTE2>(slot);
        const int64_t scale_columns = kScaleColumns;
        if (rows_ <= kTileRows && !SplitRows && active_rows - rows_ < 16 &&
            (scale_columns - active_columns) / 16 <= UINT16_MAX) {
            // Decode: packed scales form one DMA when the padded row fits one
            // 32-byte block. Larger custom tiles use the per-group path.
            asc_copy_gm2ub_align(
                activation,
                (activation_scale_ + ((int64_t(tile.batch) * (kGroups) + first_group) * rows_)),
                uint16_t(groups), uint32_t(rows_ * sizeof(half)), 0, uint8_t(active_rows - rows_),
                0, 0);
            asc_copy_gm2ub(weight,
                           (weight_scale_ + (int64_t(first_group) * scale_columns +
                                             tile.batch * kOutputColumns + column)),
                           uint16_t(groups), uint16_t(active_columns / 16),
                           uint16_t((scale_columns - active_columns) / 16), 0);
        } else if (SplitRows && (rows_ - active_rows) / 16 <= UINT16_MAX &&
                   (scale_columns - half_columns) / 16 <= UINT16_MAX) {
            asc_copy_gm2ub(activation,
                           (activation_scale_ +
                            ((int64_t(tile.batch) * (kGroups) + first_group) * rows_ + row)),
                           uint16_t(groups), uint16_t(active_rows / 16),
                           uint16_t((rows_ - active_rows) / 16),
                           uint16_t(kRowSubtiles ? (rows - active_rows) / 16 : 0));
            const int64_t weight_offset =
                int64_t(first_group) * scale_columns + tile.batch * kOutputColumns + column;
            asc_copy_gm2ub(weight, (weight_scale_ + (weight_offset + half_columns)),
                           uint16_t(groups), uint16_t(half_columns / 16),
                           uint16_t((scale_columns - half_columns) / 16),
                           uint16_t((columns - half_columns) / 16));
            asc_copy_gm2ub((weight + (columns / 2)), (weight_scale_ + (weight_offset)),
                           uint16_t(groups), uint16_t(half_columns / 16),
                           uint16_t((scale_columns - half_columns) / 16),
                           uint16_t((columns - half_columns) / 16));
        } else {
            for (uint32_t group = 0; group < groups; ++group) {
                asc_copy_gm2ub_align(
                    (activation + (group * rows)),
                    (activation_scale_ +
                     ((int64_t(tile.batch) * (kGroups) + first_group + group) * rows_ + row)),
                    1, valid_rows * uint32_t(sizeof(half)), 0, uint8_t((16 - valid_rows % 16) % 16),
                    0, 0);
                const int64_t offset = int64_t(first_group + group) * scale_columns +
                                       tile.batch * kOutputColumns + column;
                if (SplitRows) {
                    asc_copy_gm2ub((weight + (group * columns)),
                                   (weight_scale_ + (offset + half_columns)),
                                   uint32_t((half_columns) * sizeof(half)));
                    asc_copy_gm2ub((weight + (group * columns + columns / 2)),
                                   (weight_scale_ + (offset)),
                                   uint32_t((half_columns) * sizeof(half)));
                } else
                    asc_copy_gm2ub((weight + (group * columns)), (weight_scale_ + (offset)),
                                   uint32_t((active_columns) * sizeof(half)));
            }
        }
        set_flag(PIPE_MTE2, PIPE_V, ::event_t(slot));
    }
    template <bool SplitRows>
    __aicore__ inline void accumulate(const VectorLayout &layout, uint32_t groups,
                                      int64_t generation) {
        const uint32_t slot = generation % kPanelSlots;
        const uint32_t rows = layout.rows, columns = layout.columns;
        const uint32_t active_rows = SplitRows ? compute_rows() / 2 : column_arithmetic_rows();
        const uint32_t active_columns = SplitRows ? kTileColumns : kTileColumns / 2;
        auto activation =
            ub_pointer<half>(layout.activation_offset + slot * layout.activation_bytes);
        auto weight = ub_pointer<half>(layout.weight_offset + slot * layout.weight_bytes);
        auto coefficient = ub_pointer<half>(layout.coefficient_offset);
        auto broadcast = ub_pointer<half>(layout.broadcast_offset);
        auto total = ub_pointer<float>(layout.accumulator_offset);
        auto parts = ub_pointer<half>(slot * layout.part_bytes);
        wait_flag(PIPE_MTE2, PIPE_V, ::event_t(slot));
        constexpr uint32_t stage_capacity = kSplitGroup ? kSplitGroupCapacity : kArithmeticStage;
        for (uint32_t first_group = 0; first_group < groups; first_group += stage_capacity) {
#pragma unroll
            for (uint32_t lane = 0; lane < stage_capacity; ++lane) {
                const uint32_t group = first_group + lane;
                if (group >= groups)
                    break;
                asc_brcb(reinterpret_cast<__ubuf__ uint16_t *>(broadcast),
                         reinterpret_cast<__ubuf__ uint16_t *>((activation + (group * rows))), 1, 8,
                         active_rows / 8);
                pipe_barrier(PIPE_V);
                // Each paired AIV has 64 or 128 columns; one vector repeat
                // spans the complete coefficient row for every legal host tile.
                {
                    asc_set_vector_mask((uint64_t(active_columns)) >= 128 ? UINT64_MAX : 0,
                                        UINT64_MAX);
                    asc_mul(coefficient, (weight + (group * columns)), broadcast,
                            uint8_t(active_rows), 1, 1, 0, uint8_t(columns / 16), 0, 1);
                };
                pipe_barrier(PIPE_V);
                if (SplitRows) {
                    // Swapped scale halves separate the FMA source banks. Both
                    // half-row FMAs share one normal-mode mask publication.
                    asc_set_vector_mask(0,
                                        (64) >= 64 ? UINT64_MAX : (uint64_t(1) << ((64) & 63)) - 1);
#pragma unroll
                    for (uint32_t half_index = 0; half_index < 2; ++half_index)
                        asc_fma((total + (half_index * rows * 64)),
                                (parts + (group * rows * columns + half_index * 64)),
                                (coefficient + ((1 - half_index) * 64)), uint8_t(active_rows), 1, 1,
                                1, 8, 8, 8);
                } else {
                    {
                        asc_set_vector_mask(0, UINT64_MAX);
                        asc_fma(total, (parts + (group * rows * columns)), coefficient,
                                uint8_t(active_rows * active_columns / 64), 1, 1, 1, 8, 4, 4);
                    };
                }
            }
        }
        if (!kSplitGroup || generation + kPanelSlots < tasks_)
            set_flag(PIPE_V, PIPE_MTE2, ::event_t(slot));
    }
    template <bool SplitRows>
    __aicore__ inline void store_vector(const Tile &tile, const VectorLayout &layout, int64_t job) {
        auto total = ub_pointer<float>(layout.accumulator_offset);
        auto output = ub_pointer<bfloat16_t>(layout.output_offset);
        const uint32_t active_rows = SplitRows ? compute_rows() / 2 : column_arithmetic_rows();
        const uint32_t width = kTileColumns / 2;
        const uint32_t storage_width = SplitRows ? layout.columns / 2 : layout.columns;
        const uint32_t valid_rows = SplitRows ? active_rows : tile.rows;
        const int64_t row = tile.row + (SplitRows ? subcore_ * active_rows : 0);
        const uint32_t column = tile.column + (SplitRows ? 0 : subcore_ * width);
        if (!kSplitGroup || job)
            wait_flag(PIPE_MTE3, PIPE_V, ::event_t(kOutputBufferCredit));
        for (uint32_t half_index = 0; half_index < (SplitRows ? 2 : 1); ++half_index) {
            pipe_barrier(PIPE_V);
            // Complete 64-lane FP32 repeats avoid the generic count/tail
            // dispatcher. BF16/FP32 repeat strides are four/eight DMA blocks.
            {
                asc_set_vector_mask(0, UINT64_MAX);
                asc_float2bfloat16_rn(output, (total + (half_index * layout.rows * storage_width)),
                                      uint8_t(active_rows * width / 64), 1, 1, 4, 8);
            };
            set_flag(PIPE_V, PIPE_MTE3, ::event_t(kOutputReady));
            wait_flag(PIPE_V, PIPE_MTE3, ::event_t(kOutputReady));
            const int64_t offset =
                (row * kWeightBatches + tile.batch) * kOutputColumns + column + half_index * width;
            const uint64_t stride_bytes =
                (uint64_t(kWeightBatches) * kOutputColumns - width) * sizeof(bfloat16_t);
            if (stride_bytes / 32 <= UINT16_MAX)
                asc_copy_ub2gm((output_ + (offset)), output, uint16_t(valid_rows),
                               uint16_t(width / 16), 0, uint16_t(stride_bytes / 32));
            else if (stride_bytes <= UINT32_MAX)
                asc_copy_ub2gm_align((output_ + (offset)), output, uint16_t(valid_rows),
                                     width * uint32_t(sizeof(bfloat16_t)), 0, 0, 0,
                                     uint32_t(stride_bytes));
            if (half_index + 1 < (SplitRows ? 2 : 1)) {
                set_flag(PIPE_MTE3, PIPE_V, ::event_t(kOutputHalfRetired));
                wait_flag(PIPE_MTE3, PIPE_V, ::event_t(kOutputHalfRetired));
            }
        }
        if (!kSplitGroup || job + 1 < jobs_)
            set_flag(PIPE_MTE3, PIPE_V, ::event_t(kOutputBufferCredit));
    }
    template <bool SplitRows> __aicore__ inline void run_vector() {
        constexpr VectorLayout layout(kGeometry, SplitRows, kSplitGroup);
        if constexpr (!kSplitGroup) {
            set_flag(PIPE_MTE3, PIPE_V, ::event_t(kOutputBufferCredit));
            for (uint32_t slot = 0; slot < kPanelSlots; ++slot)
                set_flag(PIPE_V, PIPE_MTE2, ::event_t(slot));
        }
        int64_t generation = 0;
        const uint32_t active_columns = SplitRows ? kTileColumns : kTileColumns / 2;
        for (int64_t job = 0; job < jobs_; ++job) {
            const auto tile = next_tile();
            compute_rows_ = tile.compute_rows;
            const uint32_t active_rows = SplitRows ? compute_rows() / 2 : column_arithmetic_rows();
            if constexpr (SplitRows && kRowSubtiles) {
                for (uint32_t half_index = 0; half_index < 2; ++half_index) {
                    asc_set_vector_mask(0, UINT64_MAX);
                    asc_duplicate((ub_pointer<float>(layout.accumulator_offset) +
                                   (half_index * layout.rows * 64)),
                                  float(0), uint8_t(active_rows), 1, 8);
                };
            } else {
                {
                    asc_set_vector_mask(0, UINT64_MAX);
                    asc_duplicate(ub_pointer<float>(layout.accumulator_offset), float(0),
                                  uint8_t(active_rows * active_columns / 64), 1, 8);
                };
            }
            pipe_barrier(PIPE_V);
            for (uint32_t step = 0; step <= kPanels; ++step) {
                if (step)
                    accumulate<SplitRows>(layout,
                                          min(kPanelGroups, kGroups - (step - 1) * kPanelGroups),
                                          generation + step - 1);
                if (step < kPanels)
                    load_vector<SplitRows>(tile, layout, step * kPanelGroups,
                                           min(kPanelGroups, kGroups - step * kPanelGroups),
                                           generation + step);
            }
            store_vector<SplitRows>(tile, layout, job);
            generation += kPanels;
        }
        if constexpr (!kSplitGroup) {
            for (uint32_t slot = 0; slot < kPanelSlots; ++slot)
                wait_flag(PIPE_V, PIPE_MTE2, ::event_t(slot));
            wait_flag(PIPE_MTE3, PIPE_V, ::event_t(kOutputBufferCredit));
        }
        set_flag(PIPE_V, PIPE_S, ::event_t(kVectorRetirement));
        wait_flag(PIPE_V, PIPE_S, ::event_t(kVectorRetirement));
        set_flag(PIPE_MTE2, PIPE_S, ::event_t(kVectorRetirement));
        wait_flag(PIPE_MTE2, PIPE_S, ::event_t(kVectorRetirement));
        set_flag(PIPE_MTE3, PIPE_S, ::event_t(kVectorRetirement));
        wait_flag(PIPE_MTE3, PIPE_S, ::event_t(kVectorRetirement));
    }

  public:
    __aicore__ explicit BlockedPipeline(Sources sources) : rows_(sources.rows) {
        // C++ GetBlockIdx flattens paired AIVs; bridge ownership is by AIC.
        core_ = GetBlockIdx() / GetTaskRation();
        subcore_ = GetSubBlockIdx();
        // Runtime pipeline invariants stay outside the per-panel hot loop.
        vector_rows_ = uint32_t(min(int64_t(kTileRows),
            (rows_ + kBroadcastRowsPerRepeat - 1) / kBroadcastRowsPerRepeat * kBroadcastRowsPerRepeat));
        const int64_t row_tiles = (rows_ + kTileRows - 1) / kTileRows;
        int64_t tiles = row_tiles * kColumnTiles * kWeightBatches;
        if constexpr (kRowSubtiles) {
            const TailWaveSchedule schedule(rows_, kTileRows, kColumnTiles, kWeightBatches,
                                             kWorkers, kActivationSlots);
            tiles = schedule.tasks;
            full_wave_tasks_ = schedule.full_wave_tasks;
            tail_pieces_ = schedule.pieces;
            tail_shift_ = schedule.shift;
            schedule_cursor_ = core_;
        }
        jobs_ = tiles > core_ ? (tiles - core_ + kWorkers - 1) / kWorkers : 0;
        uint32_t local = core_, local_step = kWorkers;
        if (kWeightBatches != 1) {
            batch_cursor_ = core_ % kWeightBatches;
            local = core_ / kWeightBatches;
            batch_step_ = kWorkers % kWeightBatches;
            local_step = kWorkers / kWeightBatches;
        }
        if constexpr (kSplitGroup) {
            if (kWeightBatches <= kWorkers) {
                batch_ = core_ % kWeightBatches;
                local_worker_ = core_ / kWeightBatches;
                batch_workers_ = (kWorkers - batch_ + kWeightBatches - 1) / kWeightBatches;
                const int64_t batch_tiles = row_tiles * kColumnTiles;
                jobs_ = batch_tiles > local_worker_
                            ? (batch_tiles - local_worker_ + batch_workers_ - 1) / batch_workers_
                            : 0;
                batch_cursor_ = batch_;
                local = local_worker_;
                batch_step_ = 0;
                local_step = batch_workers_;
            }
        }
        column_cursor_ = local % kColumnTiles;
        row_cursor_ = int64_t(local / kColumnTiles) * kTileRows;
        if (jobs_ > 1) {
            column_step_ = local_step % kColumnTiles;
            row_step_ = int64_t(local_step / kColumnTiles) * kTileRows;
        }
        tasks_ = jobs_ * kPanels;
        if constexpr (kSplitGroup)
            resident_activation_bytes_ = jobs_ == 1 ? resident_activation_bytes(kGeometry) : 0;
        weight_l1_base_ = resident_activation_bytes_ ? resident_activation_bytes_
                                                     : kActivationSlots * kActivationPanelBytes;
        // Legal operand panels fit one slot; two slots are possible exactly
        // when their combined byte extent fits L0B. Avoid runtime division.
        input_ = (__gm__ int8_t *)sources.x;
        weight_ = (__gm__ int8_t *)sources.weight;
        activation_scale_ = (__gm__ half *)sources.as;
        weight_scale_ = (__gm__ half *)sources.ws;
        bridge_ = (__gm__ half *)sources.workspace;
        output_ = (__gm__ bfloat16_t *)sources.out;
    }
    __aicore__ inline void run() {
        if (!jobs_)
            return;
        InitSocState();
        // Float IEEE mode is part of the old entry contract; do not inherit it.
        SetSaturationFlag<SaturationMode::FLOAT>(false);
        if ASCEND_IS_AIC {
            l1_ = reinterpret_cast<__cbuf__ int8_t *>(uint64_t(0));
            activation_l0a_ = reinterpret_cast<__ca__ int8_t *>(uint64_t(0));
            weight_l0b_ = reinterpret_cast<__cb__ int8_t *>(uint64_t(0));
            accumulator_l0c_ = reinterpret_cast<__cc__ int32_t *>(uint64_t(0));
            run_cube();
        }
        if ASCEND_IS_AIV {
            if constexpr (kSplitGroup)
                run_vector<false>();
            else if (kTileRows == kRowSplitTileRows)
                run_vector<true>();
            else
                run_vector<false>();
        }
    }
};
} // namespace w8a8
