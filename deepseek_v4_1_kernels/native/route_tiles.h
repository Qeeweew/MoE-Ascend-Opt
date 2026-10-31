#pragma once
#include <cstdint>

// Fixed descriptor storage; grouped GEMM submits one plan. This bounds plan
// descriptors, never token, route or expert counts. Keep the native ABI size.
constexpr uint32_t DSV41_MAX_TILE_PLANS = 2 * (256 / 16);
struct Dsv41TilePlans {
    int64_t count;
    int64_t experts;
    bool compact;
    int64_t split_m;
    int64_t bm[DSV41_MAX_TILE_PLANS];
    int64_t bn[DSV41_MAX_TILE_PLANS];
    int64_t lower[DSV41_MAX_TILE_PLANS];
    int64_t upper[DSV41_MAX_TILE_PLANS];
    int64_t mode[DSV41_MAX_TILE_PLANS];
    int64_t offset[DSV41_MAX_TILE_PLANS];
};
