// Standalone layout of vllm-ascend 2581a69 QLIV2TilingData, in field order.
#pragma once
#include <cstdint>
namespace optiling::detail {
struct QLIV2TilingData {
    uint32_t bSize, n2Size, gSize, s1Size, s2Size, sparseCount, usedCoreNum;
    uint32_t blockSize, maxBlockNumPerBatch, sparseMode, cmpRatio, returnValue;
    int32_t maxSeqlenQ;
    uint32_t keyStride0, keyDequantScaleStride0, quantMode;
    uint32_t candidateMode, candidateTopkBlocks, candidateBlockSize;
};
static_assert(sizeof(QLIV2TilingData) == 19 * sizeof(uint32_t));
} // namespace optiling::detail
