#pragma once
#include <w8a8/launch.h>
namespace w8a8 {
inline constexpr uint32_t kLogicalK = W8A8_K, kOutputColumns = W8A8_N;
inline constexpr uint32_t kWeightBatches = W8A8_WEIGHT_BATCHES, kGroupElements = W8A8_G;
inline constexpr uint32_t kTileRows = W8A8_BM, kTileColumns = W8A8_BN;
inline constexpr uint32_t kPanelGroups = W8A8_PACK, kWorkers = W8A8_WORKERS;
inline constexpr bool kNz = W8A8_NZ, kMacro = W8A8_MACRO;
// Pure layout/planning input, never a runtime packet or mutable local copy.
inline constexpr Arguments kGeometry{0,
                                     0,
                                     0,
                                     0,
                                     0,
                                     0,
                                     0,
                                     kLogicalK,
                                     kOutputColumns,
                                     kWeightBatches,
                                     kWorkers,
                                     kGroupElements,
                                     kTileRows,
                                     kTileColumns,
                                     kPanelGroups,
                                     kNz,
                                     kMacro};
} // namespace w8a8
