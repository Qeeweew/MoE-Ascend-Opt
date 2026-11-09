#pragma once
#include <cstdint>
namespace router {
struct Sources {
    uint8_t *logits, *bias, *ids, *weights, *live, *alternate, *images, *dp_counts;
    uint8_t *histogram, *ranks, *fragments, *counts, *offsets, *order, *metadata;
};
struct Plan {
    int64_t rows, dp_stride;
    uint32_t experts, topk, workers;
    bool dp_int64;
};
} // namespace router
extern "C" void dsv41_router_launch(void *stream, const router::Sources &sources,
                                    const router::Plan &plan, float factor, bool grouped);
