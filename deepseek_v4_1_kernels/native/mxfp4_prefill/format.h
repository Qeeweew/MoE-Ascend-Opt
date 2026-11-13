#pragma once
#include <cstdint>
namespace mxfp4_prefill {
// Existing signed-rank decoder tile and conversion UB capacities.
inline constexpr uint32_t kDecodeRows = 8;
inline constexpr uint32_t kDecodeColumns = 1024;
inline constexpr uint32_t kRowCapacityElements = 8192;
inline constexpr uint32_t kActivationCapacityElements = 4096;
} // namespace mxfp4_prefill
