#pragma once
#include <climits>
#include <cstdint>
#include <common/arch2201.h>
#include <common/grouped_metadata.h>
namespace router_layout {
// Bounded row scheduling window, independent of model batch/expert dimensions.
inline constexpr uint32_t kMaxTileRows = 8;
inline constexpr uint32_t kPreferredTileElements = 2048;
inline constexpr uint32_t kExpertAlignment = 64; // one FP32 vector repeat
// Fragment writers own complete arch2201 64-byte cache lines of INT32 ranks.
inline constexpr uint32_t kFragmentAlignment = 64 / sizeof(int32_t);
inline constexpr uint32_t kMetadataFields = grouped_metadata::kWords;
inline constexpr uint32_t kIndexTileElements = 256;
inline constexpr uint32_t kCompactTileElements = 1024;
inline constexpr uint32_t kDataBlockBytes = 32; // CANN arch2201 ONE_BLK_SIZE
// Conservative storage admission: two input queues, eight FP32 arithmetic
// spans, and one equivalent span for partials/masks. Top-k output and rank
// staging use four equivalent spans. This is separate from ArenaLayout offsets.
inline constexpr uint32_t kInputQueueSpans = 2;
inline constexpr uint32_t kArithmeticSpans = 8;
inline constexpr uint32_t kExpertAuxiliarySpans = 1;
inline constexpr uint32_t kExpertAdmissionSpans =
    kInputQueueSpans + kArithmeticSpans + kExpertAuxiliarySpans;
inline constexpr uint32_t kTopKAdmissionSpans = 4;
inline constexpr uint32_t kHistogramInt32Spans = 6; // h/sum/pad/own/tmp/base
// Per-row reduction/result padding and aligned queue allocation slack.
inline constexpr uint32_t kAdmissionSlackBytes = kMaxTileRows * kExpertAlignment * sizeof(int64_t);
inline constexpr uint32_t kValueIndexStride = kDataBlockBytes / sizeof(float);
inline constexpr float kMinimumNormalF32 = 0x1p-126f;
inline constexpr float kWeightDenominatorEpsilon = 1e-20f;

// Offsets relative to the one arithmetic arena. Input queue slots precede it.
// The layout uses actual runtime extents, preserving the existing UB budget.
struct ArenaLayout {
    uint32_t bytes = 0;
    uint32_t score = 0, bias = 0, alternate = 0, exponential = 0, one_plus_exp = 0, logarithm = 0;
    uint32_t denominator = 0, ranking = 0, partial = 0, mask = 0, winner = 0, reduction = 0,
             output = 0;
    uint32_t histogram = 0, local_rank = 0, mask_bytes = 0, output_stride = 0;
#if defined(__CCE_AICORE__)
    __aicore__
#endif
        constexpr uint32_t take(uint32_t size) {
        const uint32_t result = bytes;
        bytes += (size + kDataBlockBytes - 1) / kDataBlockBytes * kDataBlockBytes;
        return result;
    }
#if defined(__CCE_AICORE__)
    __aicore__
#endif
        constexpr ArenaLayout(uint32_t rows, uint32_t experts, uint32_t topk, bool plan) {
        const uint32_t elements = rows * experts;
        // Host admits only complete expert repeats. Express the storage
        // sizes in those units so the compiler can see their DMA alignment
        // through every arena offset, without specializing expert counts.
        const uint32_t expert_repeats = elements / kExpertAlignment;
        const uint32_t tensor_bytes = expert_repeats * (kExpertAlignment * sizeof(float));
        score = take(tensor_bytes);
        bias = take(tensor_bytes);
        alternate = take(tensor_bytes);
        exponential = take(tensor_bytes);
        one_plus_exp = take(tensor_bytes);
        logarithm = take(tensor_bytes);
        denominator = take(tensor_bytes);
        ranking = take(tensor_bytes);
        partial = take(expert_repeats * (kExpertAlignment / kValueIndexStride * sizeof(float)));
        constexpr uint32_t kMaskBlockElements = kDataBlockBytes * CHAR_BIT;
        mask_bytes = (elements + kMaskBlockElements - 1) / kMaskBlockElements * kDataBlockBytes;
        mask = take(mask_bytes);
        winner = take(rows * kValueIndexStride * sizeof(float));
        reduction = take(rows * kValueIndexStride * sizeof(float));
        constexpr uint32_t kOutputAlignment = kExpertAlignment / 2;
        output_stride = (rows * topk + kOutputAlignment - 1) / kOutputAlignment * kOutputAlignment;
        output = take(output_stride * 2 * sizeof(float));
        histogram = plan ? take(experts * sizeof(int32_t)) : 0;
        local_rank = plan ? take(output_stride * sizeof(int32_t)) : 0;
    }
};
#if defined(__CCE_AICORE__)
__aicore__
#endif
    constexpr uint64_t histogram_bytes(uint32_t experts) {
    // Streamed histogram + five reduction vectors, offsets and compact table.
    return uint64_t(experts) * (kHistogramInt32Spans * sizeof(int32_t) + sizeof(int64_t) +
                                kMetadataFields * sizeof(int64_t)) +
           kAdmissionSlackBytes;
}
#if defined(__CCE_AICORE__)
__aicore__
#endif
    constexpr uint32_t tile_rows(uint32_t experts, uint32_t topk, bool local = false) {
    uint32_t rows = kMaxTileRows;
    while (rows > 1 &&
           ((!local && uint64_t(rows) * experts > kPreferredTileElements) ||
            uint64_t(rows) * (kExpertAdmissionSpans * experts + kTopKAdmissionSpans * topk) *
                        sizeof(float) +
                    histogram_bytes(experts) >
                arch2201::kUbBytes))
        rows /= 2;
    return rows;
}
#if defined(__CCE_AICORE__)
__aicore__
#endif
    constexpr uint32_t task_blocks(int64_t rows, uint32_t experts, uint32_t topk, uint32_t workers) {
    const int64_t tile = tile_rows(experts, topk);
    const int64_t groups = (rows + tile - 1) / tile;
    if (groups == 0)
        return 1; // The histogram/metadata writer must publish an empty plan.
    const int64_t groups_per_worker = (groups + workers - 1) / workers;
    return uint32_t((groups + groups_per_worker - 1) / groups_per_worker);
}
} // namespace router_layout
