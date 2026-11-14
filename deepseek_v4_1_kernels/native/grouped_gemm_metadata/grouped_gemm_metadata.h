#pragma once
#include <cstdint>

// Flat int32 ABI: header [active, total_rows, status, version=1], followed
// by E records [expert, begin, rows, reserved]. Only active records are valid.
// Independent of BM/BN/K/N: the two expert projections share the same table.
struct GroupedMetadataArguments {
    const int32_t *ends;
    int32_t *metadata;
    int64_t experts;
    int64_t capacity;
};
static_assert(sizeof(GroupedMetadataArguments) == 32 && alignof(GroupedMetadataArguments) == 8);
extern "C" void dsv41_grouped_gemm_metadata_launch(void *stream, const int32_t *ends,
                                                   int32_t *metadata, int64_t experts,
                                                   int64_t capacity);
