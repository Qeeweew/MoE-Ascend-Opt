#pragma once
#include <kernel_operator.h>
#include <quant_grouped_gemm/tiling.h>

namespace quant_gmm {
inline constexpr int kHalfBytes = sizeof(half);
inline constexpr int kSlots = 2;
static_assert((kSlots & (kSlots - 1)) == 0, "ring indexing requires a power-of-two slot count");
inline constexpr int kPackedPerByte = 2;
inline constexpr int kScaleGroup = 32;
inline constexpr int kFractalRows = 16;
inline constexpr int kDmaBytes = 32;
inline constexpr int kVectorBytes = 256;
// This component has no TPipe, KFC client, ROC GroupBarrier, printf or SIMT
// service. Its arch2201 basic Cast/Abs/SubRelu/Add/Mul and direct cross-core
// flags use no implicit UB scratch. It therefore owns the physical UB arena,
// rather than the generic allocator budget that reserves service mailboxes.
// SDK impl/basic_api/utils/kernel_utils_constants.h: TOTAL_UB_SIZE;
// dav_c220/kfc/kfc_comm_client.h and core_mng/roc/* are the tail users.
// Keep this private: operators using any such service retain the SDK budget.
inline constexpr int kManualUbBytes = Storage::kUbArenaBytes;
static_assert(kManualUbBytes == AscendC::TOTAL_UB_SIZE);
inline constexpr int kHalfVectorElements = kVectorBytes / sizeof(half);
inline constexpr int kMaxVectorRepeats = 255;
// Rank decoder: IEEE FP16 bits of +4. Ranks 5/6/7 become 6/8/12 by
// adding max(abs(rank).bits - bits(4), 0) to the signed rank's bits.
inline constexpr int16_t kRankCorrectionBits = 0x4400;
inline constexpr float kTaggedScaleCorrection = -0x1p-10f;
inline constexpr uint16_t kScaleHighByteMask = 0xff00;
inline constexpr uint32_t kByteBits = 8;
inline constexpr int kShortMmadFractals = 10; // arch22 SDK MmadCompute contract
inline constexpr int kAccumulatorContinue = 2;
inline constexpr int kAccumulatorPublish = 3;
// The two private M_MTE1 reuse tokens use IDs3/4 and are produced only
// after a completed MMAD. No framework reserves or seeds IDs0..2 here.
inline constexpr int kOperandReuseEvent = 3;
inline constexpr int kFootprintRetiredEvent = 5;
inline constexpr int kMatrixStateEvent = 6;
inline constexpr int kFixStateEvent = 0;
inline constexpr int kScaleEventBase = kSlots;
inline constexpr int kRightOperandEventBase = kSlots;
// Independent producer -> Scalar pairs used only at this actor's exit.
inline constexpr int kRetirementEvent = 7;
// Mode2 addresses flags inside the AIC+2AIV group. Ready requires both
// producers; free is the consumer credit for the same GM panel slot.
inline constexpr int kGroupFlagMode = 2;
enum PanelFlag : uint16_t { kPanel0Ready = 0, kPanel1Ready = 1, kPanel0Free = 2, kPanel1Free = 3 };

template <int TileRows, int TileColumns, WeightEncoding Encoding> struct Layout {
    static constexpr int Rows = TileRows, Columns = TileColumns;
    static constexpr bool Int4 = Encoding == WeightEncoding::Int4Fp16;
    static constexpr bool CompactScales = Encoding == WeightEncoding::Mxfp4Byte;
    static constexpr int Width =
        Columns % Storage::kWideStripe ? Storage::kNarrowStripe : Storage::kWideStripe;
    static constexpr int Parts = Columns / Width;
    static constexpr bool SplitN = Parts % kVectorLanesPerCube == 0;
    static constexpr int LocalParts = SplitN ? Parts / kVectorLanesPerCube : Parts;
    static constexpr Storage Memory{Rows, Columns};
    static constexpr int CodeCapacity = Memory.codes, ScaleCapacity = Memory.scales;
    static constexpr int DotK = Memory.cube_k, MicroK = Memory.micro_k;
    static constexpr int MicroBytes = MicroK * Width * sizeof(half);
    static constexpr int DecodeCapacity = Memory.decoded;
    static constexpr int OutputRows = DecodeCapacity / (Width * sizeof(half));
    static constexpr bool WholePanel =
        DecodeCapacity >= LocalParts *
                              (SplitN ? Memory.step_k : Memory.step_k / kVectorLanesPerCube) *
                              Width * sizeof(half);
    static constexpr int ScaleOffset = kSlots * CodeCapacity;
    static constexpr int ScaleSlotBytes = ScaleCapacity;
    static constexpr int ScaleOutputOffset = ScaleOffset + kSlots * ScaleSlotBytes;
    static constexpr int HighMaskOffset = ScaleOffset + Storage::kScaleSpans * ScaleCapacity;
    static constexpr int AbsoluteOffset = HighMaskOffset + kVectorBytes;
    static constexpr int ThresholdOffset = AbsoluteOffset + MicroBytes;
    // Retain the qualified INT4 output placement: reuse correction scratch,
    // moving cast output by 4 KiB avoids the measured UB bank conflict.
    static constexpr int kInt4CastPlacementBytes = 4 * arch2201::kKiB;
    static constexpr int DecodedOffset =
        ThresholdOffset + kVectorBytes - (Int4 ? kInt4CastPlacementBytes : 0);
    static constexpr int UbBytes = ThresholdOffset + kVectorBytes + kSlots * DecodeCapacity;
    static constexpr int A1Bytes = Rows * Memory.step_k * sizeof(half);
    static constexpr int B1Bytes = Columns * Memory.step_k * sizeof(half);
    static constexpr int A0Bytes = Rows * DotK * sizeof(half);
    static constexpr int B0Bytes = Columns * DotK * sizeof(half);
    static constexpr int ScaleElementBytes = CompactScales ? sizeof(uint8_t) : sizeof(half);
    static_assert(MicroK >= kScaleGroup && UbBytes <= kManualUbBytes, "private manual UB capacity");
    static_assert(DecodedOffset >= ScaleOffset + kSlots * ScaleSlotBytes, "scale/output overlap");
    static_assert(kSlots * (A1Bytes + B1Bytes) <= arch2201::kL1Bytes, "L1 capacity");
    static_assert(kSlots * A0Bytes <= arch2201::kL0ABytes, "L0A capacity");
    static_assert(kSlots * B0Bytes <= arch2201::kL0BBytes, "L0B capacity");
    static_assert(Rows * Columns * sizeof(float) <= arch2201::kL0CBytes, "L0C capacity");
};

// Bind-stable geometry is compiled directly, without a runtime parameter copy.
template <class Plan> struct PanelShape {
    static constexpr int k = QUANT_GMM_K, n = QUANT_GMM_N;
    static constexpr int packed_k = QUANT_GMM_PACKED_K, step_k = QUANT_GMM_STEP_K;
    static constexpr int panels = k / step_k;
    static constexpr int rows = Plan::SplitN ? step_k : step_k / kVectorLanesPerCube;
    static constexpr int chunks = (step_k + Plan::DotK - 1) / Plan::DotK;
    static constexpr int code_part_bytes = rows * Plan::Width / kPackedPerByte;
    static constexpr int scale_part_bytes =
        ((rows + kScaleGroup - 1) / kScaleGroup) * Plan::Width * sizeof(half);
    static constexpr int code_bytes = Plan::LocalParts * code_part_bytes;
    static constexpr int scale_bytes = Plan::LocalParts * scale_part_bytes;
    static constexpr int stored_scale_bytes = scale_bytes / sizeof(half) * Plan::ScaleElementBytes;
    static constexpr int stored_scale_part_bytes =
        scale_part_bytes / sizeof(half) * Plan::ScaleElementBytes;
    static constexpr int workspace_panel_bytes = step_k * Plan::Columns * sizeof(half);
    __aicore__ inline static int matrix_rows(int valid) {
        if constexpr (Plan::Rows == kFractalRows)
            return kFractalRows;
        return (valid + kFractalRows - 1) / kFractalRows * kFractalRows;
    }
};
} // namespace quant_gmm
