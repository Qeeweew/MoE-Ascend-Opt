#pragma once
#include <kernel_operator.h>
#include <c_api/asc_simd.h>
#include <w8a8/geometry.h>
#include <w8a8/group_export.h>
#include <w8a8/arena.h>
#include <common/arch2201.h>

namespace w8a8::rolling {
using namespace AscendC;

// A single actual bound weight tuple, never a Cartesian shape catalogue.
// The finite dataflow is 16x256/P2 with one logical row tile. The actual selected
// grid comes from prepare; kTileRows remains live and the general entry handles other work.
struct Geometry {
    static constexpr uint32_t kLogicalK = W8A8_K;
    static constexpr uint32_t kOutputColumns = W8A8_N;
    static constexpr uint32_t kWeightBatches = W8A8_WEIGHT_BATCHES;
    static constexpr bool kNz = W8A8_NZ;
    static constexpr uint32_t kWorkers = W8A8_WORKERS;
    // Finite physical plan; quant groups of 256 and paired group panels preserve
    // the archived INT32 -> half FIX rounding before FP32 vector accumulation.
    static constexpr uint32_t kGroupElements = 256, kTileRows = 16, kTileColumns = 256,
                              kPanelGroups = 2;
    static constexpr int32_t kSlots = 2;
    static constexpr uint32_t kVectorActors = 2;
    // arch2201 DataCopy/LoadData descriptors use 32-byte blocks.
    static constexpr uint32_t kDmaBlockBytes = 32;
    static constexpr uint32_t kHalfPerBlock = kDmaBlockBytes / sizeof(half);
    // arch2201 basic vector instructions process 256 bytes per repeat.
    static constexpr uint32_t kVectorFloatLanes = 256 / sizeof(float);
    static constexpr uint32_t kGroups = kLogicalK / kGroupElements,
                              kPanels = kGroups / kPanelGroups;
    static constexpr uint32_t kColumnTiles = kOutputColumns / kTileColumns;
    static constexpr uint32_t kActivationPanelBytes = kTileRows * kPanelGroups * kGroupElements;
    static constexpr uint32_t kWeightPanelBytes = kTileColumns * kPanelGroups * kGroupElements;
    static constexpr uint32_t kActivationOperandBytes = kTileRows * kGroupElements;
    static constexpr uint32_t kWeightOperandBytes = kTileColumns * kGroupElements;
    static constexpr uint32_t kAccumulatorBytes = kTileRows * kTileColumns * sizeof(int32_t);
    static constexpr uint32_t kBridgeElements = kSlots * kPanelGroups * kTileRows * kTileColumns;
    static constexpr uint32_t kVectorColumns = kTileColumns / kVectorActors;
    static constexpr uint32_t kPartialBytes =
        kPanelGroups * kTileRows * kVectorColumns * sizeof(half);
    static constexpr uint32_t kActivationScaleOffsetBytes = kSlots * kPartialBytes;
    static constexpr uint32_t kActivationScaleBytes = kPanelGroups * kTileRows * sizeof(half);
    static constexpr uint32_t kWeightScaleOffsetBytes =
        kActivationScaleOffsetBytes + kSlots * kActivationScaleBytes;
    static constexpr uint32_t kWeightScaleBytes = kPanelGroups * kVectorColumns * sizeof(half);
    static constexpr uint32_t kCoefficientOffsetBytes =
        kWeightScaleOffsetBytes + kSlots * kWeightScaleBytes;
    static constexpr uint32_t kCoefficientBytes = (kTileRows + 1) * kVectorColumns * sizeof(half);
    static constexpr uint32_t kAccumulatorOffsetBytes = kCoefficientOffsetBytes + kCoefficientBytes;
    static constexpr uint32_t kOutputOffsetBytes =
        kAccumulatorOffsetBytes + kTileRows * kVectorColumns * sizeof(float);
    static constexpr uint32_t kBroadcastOffsetBytes =
        kOutputOffsetBytes + kTileRows * kVectorColumns * sizeof(half);
    static constexpr uint32_t kUbBytes =
        kBroadcastOffsetBytes + kTileRows * kHalfPerBlock * sizeof(half);
    static_assert(kLogicalK > 0 && kLogicalK <= UINT16_MAX &&
                  kLogicalK % (kPanelGroups * kGroupElements) == 0);
    static_assert(kOutputColumns > 0 && kOutputColumns % kTileColumns == 0 && kWeightBatches > 0);
    static_assert(kSlots * (kActivationPanelBytes + kWeightPanelBytes) <= kDirectArenaL1Bytes);
    static_assert(kSlots * kActivationOperandBytes <= arch2201::kL0ABytes);
    static_assert(kWeightOperandBytes == arch2201::kL0BBytes);
    static_assert(kSlots * kAccumulatorBytes <= arch2201::kL0CBytes);
    static_assert(kUbBytes <= arch2201::kUbBytes);
};

// No TPipe exists in this pipeline: these direct local arenas and event IDs
// have one owner. InitSocState resets register defaults without seeding events.
// activation_l1/weight_l1: kSlots panels, first two imports need no credit; MTE1 returns each
// operand slot after its last L0 import. activation_l0a/accumulator_l0c: kSlots group slots, Mmad's
// unitFlag=3/FIX protocol protects accumulator_l0c reuse; weight_l0b is single-buffered and uses
// its own kTileRows -> MTE1 credit. The GM bridge has kSlots packed panels per paired AIC; FIX
// publishes ready flags, AIV MTE2 returns credit after its final read. ub_pointer part/scale panels
// are double-buffered; V returns MTE2 reuse credits. Output ub_pointer has one MTE3 -> V credit,
// seeded once and consumed at exit. Final same-pair event 7 waits only retire the actor's
// outstanding pipes.
class Pipeline {
    int64_t rows_;
    // Event namespaces belong to the pipe pair, so equal numeric IDs in
    // different pairs do not alias. Slot IDs 0/1 are reserved by this class.
    static constexpr uint32_t kWeightPanelCreditBase = Geometry::kSlots; // MTE1 -> MTE2
    static constexpr uint32_t kWeightL0Credit = Geometry::kSlots;        // kTileRows -> MTE1
    static constexpr uint32_t kBridgeReadyBase = Geometry::kSlots;       // FIX -> AIV MTE2
    static constexpr uint32_t kOutputCredit = 0;                         // MTE3 <-> V
    static constexpr uint32_t kRetirementEvent = 7;                      // producer -> S
    static constexpr uint8_t kPairFlagMode = 2;
    static constexpr uint8_t kGroupFixUnitFlag = 3;
    int32_t core_, subcore_, batch_, worker_, workers_, jobs_, count_;
    int32_t panel_base_ = 0, column_ = 0;
    __gm__ int8_t *input_, *weight_;
    __gm__ half *activation_scale_, *weight_scale_, *bridge_;
    __gm__ bfloat16_t *output_;

    __aicore__ inline __cbuf__ int8_t *activation_l1(uint32_t slot) {
        return reinterpret_cast<__cbuf__ int8_t *>(
            uint64_t(slot * Geometry::kActivationPanelBytes));
    }
    __aicore__ inline __cbuf__ int8_t *weight_l1(uint32_t slot) {
        return reinterpret_cast<__cbuf__ int8_t *>(
            uint64_t(Geometry::kSlots * Geometry::kActivationPanelBytes +
                     slot * Geometry::kWeightPanelBytes));
    }
    __aicore__ inline __ca__ int8_t *activation_l0a(uint32_t slot) {
        return reinterpret_cast<__ca__ int8_t *>(
            uint64_t(slot * Geometry::kActivationOperandBytes));
    }
    __aicore__ inline __cb__ int8_t *weight_l0b() {
        return reinterpret_cast<__cb__ int8_t *>(uint64_t(0));
    }
    __aicore__ inline __cc__ int32_t *accumulator_l0c(uint32_t slot) {
        return reinterpret_cast<__cc__ int32_t *>(uint64_t(slot * Geometry::kAccumulatorBytes));
    }
    template <class T> __aicore__ inline __ubuf__ T *ub_pointer(uint32_t offset) {
        return reinterpret_cast<__ubuf__ T *>(uint64_t(offset));
    }
    __aicore__ inline int32_t panel_group(int32_t generation) const {
        return (generation - panel_base_) * Geometry::kPanelGroups;
    }
    __aicore__ inline void begin_job(int32_t job) {
        column_ = (worker_ + job * workers_) % Geometry::kColumnTiles * Geometry::kTileColumns;
    }

    // MTE2 fills two independent A/B panels; MTE1 returns each operand's
    // credit immediately after its last L0 import, ahead of run_cube/FIX.
    __aicore__ inline void import_panel(int32_t generation) {
        const uint32_t slot = generation & (Geometry::kSlots - 1);
        const int32_t group = panel_group(generation);
        if (generation >= Geometry::kSlots)
            wait_flag(PIPE_MTE1, PIPE_MTE2, ::event_t(slot));
        if (rows_ != Geometry::kTileRows) {
            {
                asc_fill_value_config fill{};
                fill.repeat = 1;
                fill.blk_num = Geometry::kActivationPanelBytes / Geometry::kDmaBlockBytes;
                fill.dst_gap = 0;
                asc_fill_l1(reinterpret_cast<__cbuf__ uint32_t *>(activation_l1(slot)), uint32_t(0),
                            fill);
            };
            pipe_barrier(PIPE_MTE2);
        }
        asc_copy_gm2l1_nd2nz(activation_l1(slot),
                             (input_ + (int64_t(batch_) * rows_ * Geometry::kLogicalK +
                                        group * Geometry::kGroupElements)),
                             1, uint16_t(rows_), Geometry::kPanelGroups * Geometry::kGroupElements,
                             0, Geometry::kLogicalK, Geometry::kTileRows, 1, 0);
        if (generation >= Geometry::kSlots)
            wait_flag(PIPE_MTE1, PIPE_MTE2, ::event_t(slot + kWeightPanelCreditBase));
        if constexpr (Geometry::kNz) {
            constexpr uint64_t stride =
                uint64_t(Geometry::kWeightBatches) * Geometry::kOutputColumns -
                Geometry::kTileColumns;
            const int64_t offset = int64_t(group) * Geometry::kGroupElements *
                                       Geometry::kWeightBatches * Geometry::kOutputColumns +
                                   (int64_t(batch_) * Geometry::kOutputColumns + column_) * 32;
            if constexpr (stride <= UINT16_MAX)
                asc_copy_gm2l1(reinterpret_cast<__cbuf__ void *>(weight_l1(slot)),
                               reinterpret_cast<__gm__ void *>((weight_ + (offset))),
                               Geometry::kPanelGroups * Geometry::kGroupElements /
                                   Geometry::kDmaBlockBytes,
                               Geometry::kTileColumns, uint16_t(stride), 0);
            else
                for (uint32_t block = 0; block < Geometry::kPanelGroups * Geometry::kGroupElements /
                                                     Geometry::kDmaBlockBytes;
                     ++block)
                    asc_copy_gm2l1(
                        reinterpret_cast<__cbuf__ void *>(
                            (weight_l1(slot) + (block * Geometry::kTileColumns * 32))),
                        reinterpret_cast<__gm__ void *>(
                            (weight_ + (offset + int64_t(block) * Geometry::kWeightBatches *
                                                     Geometry::kOutputColumns * 32))),
                        uint32_t((Geometry::kTileColumns * 32) * 1));
        } else {
            asc_copy_gm2l1_nd2nz(
                weight_l1(slot),
                (weight_ +
                 ((int64_t(batch_) * Geometry::kOutputColumns + column_) * Geometry::kLogicalK +
                  group * Geometry::kGroupElements)),
                1, Geometry::kTileColumns, Geometry::kPanelGroups * Geometry::kGroupElements, 0,
                Geometry::kLogicalK, Geometry::kTileColumns, 1, 0);
        }
        set_flag(PIPE_MTE2, PIPE_MTE1, ::event_t(slot));
    }
    __aicore__ inline void compute_panel(int32_t generation) {
        const uint32_t slot = generation & (Geometry::kSlots - 1);
        wait_flag(PIPE_MTE2, PIPE_MTE1, ::event_t(slot));
#pragma unroll
        for (uint32_t group = 0; group < Geometry::kPanelGroups; ++group) {
            const int32_t dot = generation * Geometry::kPanelGroups + group;
            const uint32_t operand = group & (Geometry::kSlots - 1);
            // The preceding group used the other A0 slot and waited for
            // single B0 reuse. That MTE1 wait also retires this A0's last MMAD.
            asc_copy_l12l0a(
                activation_l0a(operand),
                (activation_l1(slot) + (group * Geometry::kGroupElements * Geometry::kTileRows)), 0,
                Geometry::kGroupElements / Geometry::kDmaBlockBytes, 1, 0);
            if (group + 1 == Geometry::kPanelGroups && generation + Geometry::kSlots < count_)
                set_flag(PIPE_MTE1, PIPE_MTE2, ::event_t(slot));
            if (dot >= 1)
                wait_flag(PIPE_M, PIPE_MTE1, ::event_t(kWeightL0Credit));
            asc_copy_l12l0b(
                weight_l0b(),
                (weight_l1(slot) + (group * Geometry::kGroupElements * Geometry::kTileColumns)), 0,
                Geometry::kTileColumns * Geometry::kGroupElements /
                    (Geometry::kTileRows * Geometry::kDmaBlockBytes),
                1, 0);
            if (group + 1 == Geometry::kPanelGroups && generation + Geometry::kSlots < count_)
                set_flag(PIPE_MTE1, PIPE_MTE2, ::event_t(slot + kWeightPanelCreditBase));
            set_flag(PIPE_MTE1, PIPE_M, ::event_t(operand));
            wait_flag(PIPE_MTE1, PIPE_M, ::event_t(operand));
            asc_mmad(accumulator_l0c(operand), activation_l0a(operand), weight_l0b(),
                     Geometry::kTileRows, Geometry::kGroupElements, Geometry::kTileColumns,
                     kGroupFixUnitFlag, false, false, true);
            if (dot + 1 < count_ * Geometry::kPanelGroups)
                set_flag(PIPE_M, PIPE_MTE1, ::event_t(kWeightL0Credit));
            if (group == 0 && generation >= Geometry::kSlots)
                CrossCoreWaitFlag<kPairFlagMode, PIPE_FIX>(slot);
            // The C++ Fixpipe wrapper drains PIPE_FIX per call in CANN9.1.
            // This reviewed raw export preserves independent unitFlag3 slots.
            asc_copy_l0c2gm((bridge_ + (int64_t(core_) * Geometry::kBridgeElements +
                                        (slot * Geometry::kPanelGroups + group) *
                                            Geometry::kTileRows * Geometry::kTileColumns)),
                            accumulator_l0c(operand), uint16_t(Geometry::kTileColumns),
                            uint16_t(Geometry::kTileRows), Geometry::kTileColumns,
                            uint16_t(Geometry::kTileRows), kGroupExportUnitFlag,
                            uint64_t(::QuantMode_t::DEQF16), 0, false, true);
        }
        CrossCoreSetFlag<kPairFlagMode, PIPE_FIX>(slot + kBridgeReadyBase);
    }
    __aicore__ inline void run_cube() {
        configure_group_export(Geometry::kGroupElements);
        for (int32_t job = 0; job < jobs_; ++job) {
            begin_job(job);
            for (int32_t step = 0; step <= Geometry::kPanels; ++step) {
                if (step < Geometry::kPanels)
                    import_panel(panel_base_ + step);
                if (step)
                    compute_panel(panel_base_ + step - 1);
            }
            panel_base_ += Geometry::kPanels;
        }
        set_flag(PIPE_MTE2, PIPE_S, ::event_t(kRetirementEvent));
        wait_flag(PIPE_MTE2, PIPE_S, ::event_t(kRetirementEvent));
        set_flag(PIPE_MTE1, PIPE_S, ::event_t(kRetirementEvent));
        wait_flag(PIPE_MTE1, PIPE_S, ::event_t(kRetirementEvent));
        set_flag(PIPE_M, PIPE_S, ::event_t(kRetirementEvent));
        wait_flag(PIPE_M, PIPE_S, ::event_t(kRetirementEvent));
        set_flag(PIPE_FIX, PIPE_S, ::event_t(kRetirementEvent));
        wait_flag(PIPE_FIX, PIPE_S, ::event_t(kRetirementEvent));
    }

    __aicore__ inline void load_vector(int32_t generation) {
        const uint32_t slot = generation & (Geometry::kSlots - 1);
        const int32_t group = panel_group(generation);
        auto parts = ub_pointer<half>(slot * Geometry::kPartialBytes);
        auto activation = ub_pointer<half>(Geometry::kActivationScaleOffsetBytes +
                                           slot * Geometry::kActivationScaleBytes);
        auto weight = ub_pointer<half>(Geometry::kWeightScaleOffsetBytes +
                                       slot * Geometry::kWeightScaleBytes);
        if (generation >= Geometry::kSlots)
            wait_flag(PIPE_V, PIPE_MTE2, ::event_t(slot));
        CrossCoreWaitFlag<kPairFlagMode, PIPE_MTE2>(slot + kBridgeReadyBase);
        asc_copy_gm2ub(parts,
                       (bridge_ + (int64_t(core_) * Geometry::kBridgeElements +
                                   slot * Geometry::kPanelGroups * Geometry::kTileRows *
                                       Geometry::kTileColumns +
                                   subcore_ * Geometry::kVectorColumns)),
                       Geometry::kPanelGroups * Geometry::kTileRows,
                       Geometry::kVectorColumns / Geometry::kHalfPerBlock,
                       Geometry::kVectorColumns / Geometry::kHalfPerBlock, 0);
        if (generation + Geometry::kSlots < count_)
            CrossCoreSetFlag<kPairFlagMode, PIPE_MTE2>(slot);
        constexpr uint64_t scale_columns =
            uint64_t(Geometry::kWeightBatches) * Geometry::kOutputColumns;
        asc_copy_gm2ub_align(
            activation,
            (activation_scale_ + ((int64_t(batch_) * Geometry::kGroups + group) * rows_)),
            Geometry::kPanelGroups, uint32_t(rows_ * sizeof(half)), 0,
            uint8_t(Geometry::kTileRows - rows_), 0, 0);
        const int64_t offset = int64_t(group) * scale_columns +
                               int64_t(batch_) * Geometry::kOutputColumns + column_ +
                               subcore_ * Geometry::kVectorColumns;
        if constexpr ((scale_columns - Geometry::kVectorColumns) / Geometry::kHalfPerBlock <=
                      UINT16_MAX)
            asc_copy_gm2ub(
                weight, (weight_scale_ + (offset)), Geometry::kPanelGroups,
                Geometry::kVectorColumns / Geometry::kHalfPerBlock,
                uint16_t((scale_columns - Geometry::kVectorColumns) / Geometry::kHalfPerBlock), 0);
        else
            for (uint32_t lane = 0; lane < Geometry::kPanelGroups; ++lane)
                asc_copy_gm2ub((weight + (lane * Geometry::kVectorColumns)),
                               (weight_scale_ + (offset + lane * scale_columns)),
                               uint32_t((Geometry::kVectorColumns) * sizeof(half)));
        set_flag(PIPE_MTE2, PIPE_V, ::event_t(slot));
    }
    __aicore__ inline void accumulate(int32_t generation) {
        const uint32_t slot = generation & (Geometry::kSlots - 1);
        wait_flag(PIPE_MTE2, PIPE_V, ::event_t(slot));
        if (panel_group(generation) == 0) {
            asc_duplicate(ub_pointer<float>(Geometry::kAccumulatorOffsetBytes), float(0),
                          Geometry::kTileRows * Geometry::kVectorColumns);
            pipe_barrier(PIPE_V);
        }
#pragma unroll
        for (uint32_t group = 0; group < Geometry::kPanelGroups; ++group) {
            asc_brcb(reinterpret_cast<__ubuf__ uint16_t *>(
                         ub_pointer<half>(Geometry::kBroadcastOffsetBytes)),
                     reinterpret_cast<__ubuf__ uint16_t *>(
                         (ub_pointer<half>(Geometry::kActivationScaleOffsetBytes +
                                           slot * Geometry::kActivationScaleBytes) +
                          (group * Geometry::kTileRows))),
                     1, 8, Geometry::kTileRows / 8);
            pipe_barrier(PIPE_V);
            {
                asc_set_vector_mask((uint64_t(Geometry::kVectorColumns)) >= 128 ? UINT64_MAX : 0,
                                    UINT64_MAX);
                asc_mul(ub_pointer<half>(Geometry::kCoefficientOffsetBytes),
                        (ub_pointer<half>(Geometry::kWeightScaleOffsetBytes +
                                          slot * Geometry::kWeightScaleBytes) +
                         (group * Geometry::kVectorColumns)),
                        ub_pointer<half>(Geometry::kBroadcastOffsetBytes),
                        uint8_t(Geometry::kTileRows), 1, 1, 0,
                        Geometry::kVectorColumns / Geometry::kHalfPerBlock, 0, 1);
            };
            pipe_barrier(PIPE_V);
            {
                asc_set_vector_mask(
                    0, (uint64_t(Geometry::kVectorFloatLanes)) >= 64
                           ? UINT64_MAX
                           : (uint64_t(1) << ((uint64_t(Geometry::kVectorFloatLanes)) & 63)) - 1);
                asc_fma(ub_pointer<float>(Geometry::kAccumulatorOffsetBytes),
                        (ub_pointer<half>(slot * Geometry::kPartialBytes) +
                         (group * Geometry::kTileRows * Geometry::kVectorColumns)),
                        ub_pointer<half>(Geometry::kCoefficientOffsetBytes),
                        uint8_t(Geometry::kTileRows * Geometry::kVectorColumns /
                                Geometry::kVectorFloatLanes),
                        1, 1, 1, 8, 4, 4);
            };
        }
        if (generation + Geometry::kSlots < count_)
            set_flag(PIPE_V, PIPE_MTE2, ::event_t(slot));
    }
    __aicore__ inline void store_vector() {
        wait_flag(PIPE_MTE3, PIPE_V, ::event_t(kOutputCredit));
        pipe_barrier(PIPE_V);
        asc_float2bfloat16_rn(ub_pointer<bfloat16_t>(Geometry::kOutputOffsetBytes),
                              ub_pointer<float>(Geometry::kAccumulatorOffsetBytes),
                              Geometry::kTileRows * Geometry::kVectorColumns);
        set_flag(PIPE_V, PIPE_MTE3, ::event_t(kOutputCredit));
        wait_flag(PIPE_V, PIPE_MTE3, ::event_t(kOutputCredit));
        constexpr uint64_t stride = uint64_t(Geometry::kWeightBatches) * Geometry::kOutputColumns -
                                    Geometry::kVectorColumns;
        const int64_t offset = int64_t(batch_) * Geometry::kOutputColumns + column_ +
                               subcore_ * Geometry::kVectorColumns;
        if constexpr (stride / Geometry::kHalfPerBlock <= UINT16_MAX)
            asc_copy_ub2gm((output_ + (offset)),
                           ub_pointer<bfloat16_t>(Geometry::kOutputOffsetBytes), uint16_t(rows_),
                           Geometry::kVectorColumns / Geometry::kHalfPerBlock, 0,
                           uint16_t(stride / Geometry::kHalfPerBlock));
        else
            asc_copy_ub2gm_align(
                (output_ + (offset)), ub_pointer<bfloat16_t>(Geometry::kOutputOffsetBytes),
                uint16_t(rows_), Geometry::kVectorColumns * uint32_t(sizeof(bfloat16_t)), 0, 0, 0,
                uint32_t(stride * sizeof(bfloat16_t)));
        set_flag(PIPE_MTE3, PIPE_V, ::event_t(kOutputCredit));
    }
    __aicore__ inline void run_vector() {
        set_flag(PIPE_MTE3, PIPE_V, ::event_t(kOutputCredit));
        for (int32_t job = 0; job < jobs_; ++job) {
            begin_job(job);
            for (int32_t step = 0; step <= Geometry::kPanels; ++step) {
                if (step)
                    accumulate(panel_base_ + step - 1);
                if (step < Geometry::kPanels)
                    load_vector(panel_base_ + step);
            }
            store_vector();
            panel_base_ += Geometry::kPanels;
        }
        wait_flag(PIPE_MTE3, PIPE_V, ::event_t(kOutputCredit));
        set_flag(PIPE_V, PIPE_S, ::event_t(kRetirementEvent));
        wait_flag(PIPE_V, PIPE_S, ::event_t(kRetirementEvent));
        set_flag(PIPE_MTE2, PIPE_S, ::event_t(kRetirementEvent));
        wait_flag(PIPE_MTE2, PIPE_S, ::event_t(kRetirementEvent));
        set_flag(PIPE_MTE3, PIPE_S, ::event_t(kRetirementEvent));
        wait_flag(PIPE_MTE3, PIPE_S, ::event_t(kRetirementEvent));
    }

  public:
    __aicore__ inline Pipeline(GM_ADDR input, GM_ADDR weight, GM_ADDR as, GM_ADDR ws,
                               GM_ADDR output, GM_ADDR bridge, int64_t rows) : rows_(rows) {
        // This entry declares exactly two paired AIVs. The C++ API flattens
        // their indices; division by that declared ratio recovers the AIC ID.
        if ASCEND_IS_AIV
            core_ = uint32_t(GetBlockIdx()) / Geometry::kVectorActors;
        else
            core_ = GetBlockIdx();
        subcore_ = GetSubBlockIdx();
        batch_ = core_ % Geometry::kWeightBatches;
        worker_ = core_ / Geometry::kWeightBatches;
        workers_ =
            (Geometry::kWorkers - batch_ + Geometry::kWeightBatches - 1) / Geometry::kWeightBatches;
        jobs_ = Geometry::kColumnTiles > worker_
                    ? (Geometry::kColumnTiles - worker_ + workers_ - 1) / workers_
                    : 0;
        count_ = jobs_ * Geometry::kPanels;
        input_ = (__gm__ int8_t *)input;
        weight_ = (__gm__ int8_t *)weight;
        activation_scale_ = (__gm__ half *)as;
        weight_scale_ = (__gm__ half *)ws;
        output_ = (__gm__ bfloat16_t *)output;
        bridge_ = (__gm__ half *)bridge;
    }
    __aicore__ inline void run() {
        if (!jobs_)
            return;
        InitSocState();
        SetSaturationFlag<SaturationMode::FLOAT>(false);
        if ASCEND_IS_AIC
            run_cube();
        if ASCEND_IS_AIV
            run_vector();
    }
};
} // namespace w8a8::rolling
