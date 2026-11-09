#pragma once
#include <common/arch2201.h>

namespace w8a8 {
// CANN 9.1 platform_config/Ascend910B3.ini: l1_size=524288.
// This component owns the entire physical arena: no TPipe/TBuf allocator,
// KFC client/server, GroupBarrier or API with implicit local scratch is used.
// InitSocState only initializes registers; DataCopy/LoadData/Mmad and the
// private FIX export operate solely on the explicitly passed local tensors.
// SDK allocator/service budgets in common/arch2201.h remain unchanged.
inline constexpr uint64_t kDirectArenaL1Bytes = arch2201::kL1Bytes + arch2201::kSdkReservedBytes;
// Every ordinary/split tile shares these bounded operand arenas. Actual
// Copy/MMAD extents stay runtime. A large B operand uses only slot0 and can
// occupy the entire B arena; smaller operands use two independent half slots.
struct OperandStorage {
    static constexpr uint32_t kActivationSlotBytes = arch2201::kL0ABytes / 2;
    static constexpr uint32_t kWeightSlotBytes = arch2201::kL0BBytes / 2;
    static constexpr uint32_t kAccumulatorSlotBytes = arch2201::kL0CBytes / 2;
};
static_assert(2 * OperandStorage::kActivationSlotBytes == arch2201::kL0ABytes);
static_assert(2 * OperandStorage::kWeightSlotBytes == arch2201::kL0BBytes);
static_assert(2 * OperandStorage::kAccumulatorSlotBytes == arch2201::kL0CBytes);

// The short-row split-dot dataflow has fixed UB slot strides. Runtime valid
// rows, copy lengths, masks, repeats and matrix dimensions are independent.
struct SplitVectorStorage {
    static constexpr uint32_t kRows = 16, kColumns = 128, kGroups = 2;
};
} // namespace w8a8

#if defined(__NPU_ARCH__)
static_assert(__NPU_ARCH__ == 2201);
// Anchor this exception to the inspected CANN reservation contract. Its KFC
// server mailbox begins at TOTAL_L1_SIZE; no such server exists in this entry.
static_assert(w8a8::kDirectArenaL1Bytes ==
              ASC_L1_SIZE + arch2201::kSdkReservedBytes);
static_assert(ASC_L1_SIZE == arch2201::kL1Bytes);
#endif
