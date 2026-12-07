#pragma once
#include <common/arch2201.h>
#include <cstdint>

#if defined(__NPU_ARCH__)
#include <kernel_operator.h>
#endif

namespace g32_cache {

inline constexpr int32_t kMaxExperts = 512;
inline constexpr int32_t kMaxCapacity = 65536;
inline constexpr int32_t kMaxTopK = 16;
inline constexpr int32_t kMaxSlots = 8192; // M * K <= 8192

// Exact SGLang common/grouped_metadata.h ABI.
inline constexpr int32_t kMetaWords = 4;
inline constexpr int32_t kMetaVersion = 1;
enum MetaHeaderWord : int32_t { kActiveCount = 0, kTotalRows = 1, kStatus = 2, kVersion = 3 };
enum MetaEntryWord : int32_t { kSlotId = 0, kBeginRow = 1, kRowCount = 2, kReserved = 3 };

// ---------------- Kernel 1: g32_cache_route_split (1 AIV core, full UB-resident) ----------------
inline constexpr uint32_t kSplitTopkOff = 0;                                         // 32768 B
inline constexpr uint32_t kSplitMissOff = kSplitTopkOff + kMaxSlots * 4;             // 32768 B
inline constexpr uint32_t kSplitOrderOff = kSplitMissOff + kMaxSlots * 4;            // 32768 B
inline constexpr uint32_t kSplitRouteIdxOff = kSplitOrderOff + kMaxSlots * 4;        // 32768 B
inline constexpr uint32_t kSplitHitSlotOff = kSplitRouteIdxOff + kMaxSlots * 4;      // 16384 B
inline constexpr uint32_t kSplitSlotTableOff = kSplitHitSlotOff + kMaxSlots * 2;     //  2048 B
inline constexpr uint32_t kSplitSlotCntOff = kSplitSlotTableOff + kMaxExperts * 4;   //  2048 B
inline constexpr uint32_t kSplitSlotCurOff = kSplitSlotCntOff + kMaxExperts * 4;    //  2048 B
inline constexpr uint32_t kSplitMetaOff = kSplitSlotCurOff + kMaxExperts * 4;       // 153600
inline constexpr uint32_t kSplitMetaCapInts = ((kMetaWords * (kMaxExperts + 1) + 63) / 64) * 64;
inline constexpr uint32_t kSplitHistOff = kSplitMetaOff + kSplitMetaCapInts * 4;     // 162048
inline constexpr uint32_t kSplitHistCapBytes = (((kMaxExperts + 2) * 8 + 255) / 256) * 256;
inline constexpr uint32_t kSplitValidTokOff = kSplitHistOff + kSplitHistCapBytes;    // 166400
inline constexpr uint32_t kSplitUbEnd = kSplitValidTokOff + 64;                      // 166464

static_assert(kSplitUbEnd <= arch2201::kUbBytes);
static_assert(kSplitTopkOff % 256 == 0 && kSplitMissOff % 256 == 0 &&
              kSplitOrderOff % 256 == 0 && kSplitRouteIdxOff % 256 == 0 &&
              kSplitSlotCntOff % 256 == 0 && kSplitMetaOff % 256 == 0 &&
              kSplitHistOff % 256 == 0 && kSplitValidTokOff % 32 == 0);

// ---------------- Kernel 2: g32_cache_gather_qint8 ----------------
inline constexpr uint32_t kGatherTileBytes = 16384; // 16 KiB per ping-pong slot
inline constexpr uint32_t kGatherScaleChunk = 4096; // 4096 floats = 16 KiB
inline constexpr uint32_t kGatherBuf0Off = 0;
inline constexpr uint32_t kGatherBuf1Off = kGatherTileBytes;
inline constexpr uint32_t kGatherScalesOff = 2 * kGatherTileBytes;
inline constexpr uint32_t kGatherUbEnd = kGatherScalesOff + kGatherScaleChunk * 4;

static_assert(kGatherUbEnd <= arch2201::kUbBytes);
static_assert(kGatherTileBytes % 32 == 0 && kGatherScalesOff % 32 == 0);

// ---------------- Kernel 3: g32_cache_weighted_combine (3-Bank zero-conflict) ----------------
enum CombineInDtype : int32_t {
    kCombineInFp32 = 0,
    kCombineInBf16 = 1,
    kCombineInFp16 = 2,
};

inline constexpr uint32_t kCombineMaxBatchToks = 1024;
inline constexpr uint32_t kCombineVecTile = 2048; // elements, multiple of 64

// Bank 0 [0, 65536): scan tables first, then sum + raw[0/1]
inline constexpr uint32_t kCombOrderOff = 0;
inline constexpr uint32_t kCombRouteIdxOff = kMaxSlots * 4;         // 32768
inline constexpr uint32_t kCombSumOff = 0;                          //  8192 B (2048 * 4)
inline constexpr uint32_t kCombRaw0Off = kCombineVecTile * 4;       //  8192 B (2048 * 4 max)
inline constexpr uint32_t kCombRaw1Off = kCombineVecTile * 8;       //  8192 B (2048 * 4 max)

// Bank 1 [65536, 131072): per-core linked list + FP32 unpacked vector buffer
inline constexpr uint32_t kCombHeadOff = arch2201::kUbBankBytes;                    // 65536 (2048 B)
inline constexpr uint32_t kCombTailOff = kCombHeadOff + kCombineMaxBatchToks * 2;   // 67584 (2048 B)
inline constexpr uint32_t kCombNextOff = kCombTailOff + kCombineMaxBatchToks * 2;   // 69632 (16384 B)
inline constexpr uint32_t kCombRowOff  = kCombNextOff + kMaxSlots * 2;              // 86016 (16384 B)
inline constexpr uint32_t kCombFpOff   = kCombRowOff + kMaxSlots * 2;               // 102400 (8192 B)

// Bank 2 [131072, 196352): hit weights + output ping-pong buffers
inline constexpr uint32_t kCombWeightOff = 2 * arch2201::kUbBankBytes;              // 131072 (32768 B)
inline constexpr uint32_t kCombOut0Off   = kCombWeightOff + kMaxSlots * 4;          // 163840 (8192 B)
inline constexpr uint32_t kCombOut1Off   = kCombOut0Off + kCombineVecTile * 4;      // 172032 (8192 B)
inline constexpr uint32_t kCombUbEnd     = kCombOut1Off + kCombineVecTile * 4;      // 180224

static_assert(kCombRouteIdxOff + kMaxSlots * 4 <= arch2201::kUbBankBytes);
static_assert(kCombRaw1Off + kCombineVecTile * 4 <= arch2201::kUbBankBytes);
static_assert(kCombFpOff + kCombineVecTile * 4 <= 2 * arch2201::kUbBankBytes);
static_assert(kCombUbEnd <= arch2201::kUbBytes);
static_assert(kCombSumOff % 512 == 0 && kCombRaw0Off % 512 == 0 && kCombRaw1Off % 512 == 0 &&
              kCombFpOff % 512 == 0 && kCombOut0Off % 512 == 0 && kCombOut1Off % 512 == 0);

#if defined(__NPU_ARCH__)
template <class T, class Offset>
__aicore__ inline __ubuf__ T *ub_ptr(Offset byte_offset) {
    return reinterpret_cast<__ubuf__ T *>(uint64_t(byte_offset));
}

template <pipe_t From, pipe_t To, uint32_t Event>
__aicore__ inline void pipe_fence() {
    set_flag(From, To, ::event_t(Event));
    wait_flag(From, To, ::event_t(Event));
}
#endif

} // namespace g32_cache
