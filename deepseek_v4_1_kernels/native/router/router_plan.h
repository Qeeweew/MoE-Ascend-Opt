// Linear expert bucketing. Kernel boundaries publish cross-core data; no host waits.
#pragma once
#include <kernel_operator.h>
#include <c_api/asc_simd.h>
#include <router/layout.h>
using namespace AscendC;
using namespace router_layout;
namespace route_metadata_layout = grouped_metadata;

// The table is the grouped GEMM's shape-independent int64 ABI. count prefixes
// already exist in routing: emit the compact records while producing offsets.
__aicore__ inline uint32_t write_route_metadata(__ubuf__ int32_t *counts, __ubuf__ int64_t *offsets,
                                                __ubuf__ int64_t *metadata, uint32_t experts) {
    int64_t prefix = 0;
    uint32_t active = 0;
    for (uint32_t e = 0; e < experts; ++e) {
        int32_t rows = counts[e];
        offsets[e] = prefix;
        if (rows) {
            uint32_t at = kMetadataFields * (++active);
            metadata[at + route_metadata_layout::kExpert] = e;
            metadata[at + route_metadata_layout::kBegin] = prefix;
            metadata[at + route_metadata_layout::kRowCount] = rows;
            metadata[at + route_metadata_layout::kReserved] = 0;
        }
        prefix += rows;
    }
    offsets[experts] = prefix;
    metadata[route_metadata_layout::kActiveCount] = active;
    metadata[route_metadata_layout::kTotalRows] = prefix;
    metadata[route_metadata_layout::kStatus] = 0;
    metadata[route_metadata_layout::kVersionWord] = route_metadata_layout::kVersion;
    return active;
}

__aicore__ inline void route_local(uint32_t arena_offset, __ubuf__ int32_t *counts, GM_ADDR ids,
                                   GM_ADDR ranks, GM_ADDR counts_out, GM_ADDR offsets_out,
                                   GM_ADDR order_out, GM_ADDR metadata_out, int64_t rows,
                                   uint32_t experts, uint32_t topk, uint32_t tile_rows) {
    // All token rows belong to this one AIV. There is no cross-core rendezvous.
    const uint32_t offset_bytes = (experts + kDataBlockBytes / sizeof(int64_t)) * sizeof(int64_t);
    const uint32_t metadata_bytes = (experts + 1) * sizeof(route_metadata_layout::Entry);
    const uint32_t index_bytes = (tile_rows * topk * sizeof(int32_t) + kDataBlockBytes - 1) /
                                 kDataBlockBytes * kDataBlockBytes;
    const uint32_t order_bytes = (tile_rows * topk * sizeof(int64_t) + kDataBlockBytes - 1) /
                                 kDataBlockBytes * kDataBlockBytes;
    const uint32_t metadata_offset = arena_offset + offset_bytes;
    const uint32_t ids_offset = metadata_offset + metadata_bytes;
    const uint32_t ranks_offset = ids_offset + index_bytes;
    const uint32_t order_offset = ranks_offset + index_bytes;
    auto off = reinterpret_cast<__ubuf__ int64_t *>(uint64_t(arena_offset));
    auto meta = reinterpret_cast<__ubuf__ int64_t *>(uint64_t(metadata_offset));
    auto id = reinterpret_cast<__ubuf__ int32_t *>(uint64_t(ids_offset));
    auto rank = reinterpret_cast<__ubuf__ int32_t *>(uint64_t(ranks_offset));
    auto order = reinterpret_cast<__ubuf__ int64_t *>(uint64_t(order_offset));
    // Also orders the zero histogram when rows == 0 (no top-k reduction ran).
    constexpr TEventID counts_ready = 0; // one immediately consumed token per pipe pair
    set_flag(PIPE_V, PIPE_S, ::event_t(counts_ready));
    wait_flag(PIPE_V, PIPE_S, ::event_t(counts_ready));
    auto active = write_route_metadata(counts, off, meta, experts);
    __gm__ int32_t *gi, *gr, *gc;
    __gm__ int64_t *go, *gy, *gm;
    gi = (__gm__ int32_t *)ids;
    gr = (__gm__ int32_t *)ranks;
    gc = (__gm__ int32_t *)counts_out;
    go = (__gm__ int64_t *)offsets_out;
    gy = (__gm__ int64_t *)order_out;
    gm = (__gm__ int64_t *)metadata_out;
    if (rows) {
        // IDs/local ranks were DMA-written earlier in this same kernel.
        constexpr TEventID published = 0; // one immediately consumed token per pipe pair
        set_flag(PIPE_MTE3, PIPE_MTE2, ::event_t(published));
        wait_flag(PIPE_MTE3, PIPE_MTE2, ::event_t(published));
        asc_copy_gm2ub_align(
            reinterpret_cast<__ubuf__ uint8_t *>(id), reinterpret_cast<__gm__ uint8_t *>(gi), 1,
            static_cast<uint32_t>(rows * topk * uint32_t(sizeof(int32_t))), 0, 0, 0, 0);
        asc_copy_gm2ub_align(
            reinterpret_cast<__ubuf__ uint8_t *>(rank), reinterpret_cast<__gm__ uint8_t *>(gr), 1,
            static_cast<uint32_t>(rows * topk * uint32_t(sizeof(int32_t))), 0, 0, 0, 0);
        constexpr TEventID load = 0; // one immediately consumed token per pipe pair
        set_flag(PIPE_MTE2, PIPE_S, ::event_t(load));
        wait_flag(PIPE_MTE2, PIPE_S, ::event_t(load));
        for (uint32_t i = 0; i < rows * topk; ++i) {
            int32_t e = id[i];
            if (e >= 0)
                order[off[e] + rank[i]] = i;
        }
    }
    constexpr TEventID ready = 0; // one immediately consumed token per pipe pair
    set_flag(PIPE_S, PIPE_MTE3, ::event_t(ready));
    wait_flag(PIPE_S, PIPE_MTE3, ::event_t(ready));
    asc_copy_ub2gm(gc, counts, uint32_t((experts) * sizeof(int32_t)));
    asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t *>(go),
                         reinterpret_cast<__ubuf__ uint8_t *>(off), 1,
                         (experts + 1) * uint32_t(sizeof(int64_t)), 0, 0, 0, 0);
    asc_copy_ub2gm(gm, meta, uint32_t(((active + 1) * kMetadataFields) * sizeof(int64_t)));
    uint32_t valid = off[experts];
    if (valid)
        asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t *>(gy),
                             reinterpret_cast<__ubuf__ uint8_t *>(order), 1,
                             valid * uint32_t(sizeof(int64_t)), 0, 0, 0, 0);
    constexpr TEventID kMetadataDrained = 0;
    set_flag(PIPE_MTE3, PIPE_S, ::event_t(kMetadataDrained));
    wait_flag(PIPE_MTE3, PIPE_S, ::event_t(kMetadataDrained));
}

struct RouteHistogram {
    static constexpr uint32_t experts = ROUTER_EXPERTS;
    static constexpr uint32_t cores = ROUTER_WORKERS;
    static constexpr bool cached_all =
        uint64_t(cores) * experts * sizeof(int32_t) + histogram_bytes(experts) <
        arch2201::kUbBytes;
    static constexpr uint32_t vector_bytes = experts * sizeof(int32_t);
    static constexpr uint32_t input_bytes = (cached_all ? cores : 1) * vector_bytes;
    static constexpr uint32_t bytes =
        input_bytes +
        5 * vector_bytes; // end of the histogram arena; the caller places staging after it
    __ubuf__ int32_t *h, *sum, *pad, *own, *tmp, *base;
    __gm__ int32_t *source;
    uint32_t active_cores;
    __aicore__ inline int32_t count(uint32_t core, uint32_t expert) {
        return cached_all ? h[core * experts + expert] : source[core * experts + expert];
    }
    // COUNTER mask is established once by initialize. Each core contributes one
    // aligned row; all arithmetic dependencies stay private to this stage.
    __aicore__ inline void accumulate_core(__ubuf__ int32_t *values, uint32_t c, int32_t owner) {
        constexpr uint32_t kRepeatBlocks = ONE_REPEAT_BYTE_SIZE / ONE_BLK_SIZE;
        constexpr uint8_t repeats = 1; // COUNTER mode owns the runtime extent
        asc_add(sum, sum, values, uint8_t(1), 1, 1, 1, 8, 8, 8);
        asc_add_scalar(tmp, values, int32_t(kFragmentAlignment - 1), uint8_t(1), 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        asc_shiftright(reinterpret_cast<__ubuf__ uint32_t *>(tmp),
                       reinterpret_cast<__ubuf__ uint32_t *>(tmp),
                       uint32_t(__builtin_ctz(kFragmentAlignment)), uint8_t(1), 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        asc_shiftleft(reinterpret_cast<__ubuf__ uint32_t *>(tmp),
                      reinterpret_cast<__ubuf__ uint32_t *>(tmp),
                      uint32_t(__builtin_ctz(kFragmentAlignment)), uint8_t(1), 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        asc_add(pad, pad, tmp, uint8_t(1), 1, 1, 1, 8, 8, 8);
        if (static_cast<int32_t>(c) < owner)
            asc_add(own, own, tmp, uint8_t(1), 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
    __aicore__ inline void initialize(GM_ADDR address, int32_t owner, int64_t rows) {
        // Producer retains the constexpr partition width but launches only
        // nonempty partitions. Unlaunched histogram slots may contain old data.
        active_cores = task_blocks(rows, experts, ROUTER_TOP_K, cores);
        h = reinterpret_cast<__ubuf__ int32_t *>(uint64_t(0));
        sum = reinterpret_cast<__ubuf__ int32_t *>(uint64_t(input_bytes));
        pad = reinterpret_cast<__ubuf__ int32_t *>(uint64_t(input_bytes + vector_bytes));
        own = reinterpret_cast<__ubuf__ int32_t *>(uint64_t(input_bytes + 2 * vector_bytes));
        tmp = reinterpret_cast<__ubuf__ int32_t *>(uint64_t(input_bytes + 3 * vector_bytes));
        base = reinterpret_cast<__ubuf__ int32_t *>(uint64_t(input_bytes + 4 * vector_bytes));
        source = (__gm__ int32_t *)address;
        if (cached_all)
            asc_copy_gm2ub(h, source, uint32_t((active_cores * experts) * sizeof(int32_t)));
        constexpr TEventID load = 0; // one immediately consumed token per pipe pair
        set_flag(PIPE_MTE2, PIPE_V, ::event_t(load));
        wait_flag(PIPE_MTE2, PIPE_V, ::event_t(load));
        asc_duplicate(sum, 0, experts);
        asc_duplicate(pad, 0, experts);
        asc_duplicate(own, 0, experts);
        pipe_barrier(PIPE_V);
        constexpr TEventID histogram_reuse = 0; // one immediately consumed token per pipe pair
        // All histogram arithmetic has one runtime extent. Retain COUNTER
        // mode across the core reduction, using the hardware count with a
        // fixed repeat field instead of repacking runtime repeats per op.
        constexpr uint32_t kRepeatElements = ONE_REPEAT_BYTE_SIZE / sizeof(int32_t);
        asc_set_mask_count();
        asc_set_vector_mask(0, experts);
        // Choose resident versus streamed ingress once. Neither the per-core
        // arithmetic nor its UB address needs a repeated cache-policy branch.
        if (cached_all) {
            uint32_t at = 0;
            for (uint32_t c = 0; c < active_cores; ++c, at += experts)
                accumulate_core(h + at, c, owner);
        } else {
            for (uint32_t c = 0; c < active_cores; ++c) {
                set_flag(PIPE_V, PIPE_MTE2, ::event_t(histogram_reuse));
                wait_flag(PIPE_V, PIPE_MTE2, ::event_t(histogram_reuse));
                asc_copy_gm2ub(h, (source + (c * experts)), uint32_t((experts) * sizeof(int32_t)));
                set_flag(PIPE_MTE2, PIPE_V, ::event_t(load));
                wait_flag(PIPE_MTE2, PIPE_V, ::event_t(load));
                accumulate_core(h, c, owner);
            }
        }
        asc_set_mask_norm();
        asc_set_vector_mask(0, ~uint64_t(0));
        constexpr TEventID vs = 0; // one immediately consumed token per pipe pair
        set_flag(PIPE_V, PIPE_S, ::event_t(vs));
        wait_flag(PIPE_V, PIPE_S, ::event_t(vs));
        int32_t prefix = 0;
        for (uint32_t e = 0; e < experts; ++e) {
            base[e] = prefix + own[e];
            prefix += pad[e];
        }
    }
};

#if defined(ROUTER_FRAGMENTS)
__global__ __aicore__ void route_fragments(GM_ADDR ids, GM_ADDR ranks, GM_ADDR hist,
                                           GM_ADDR fragments, GM_ADDR counts, GM_ADDR offsets,
                                           GM_ADDR metadata, int64_t rows) {
    constexpr uint32_t experts = ROUTER_EXPERTS, topk = ROUTER_TOP_K;
    constexpr uint32_t tile_rows = router_layout::tile_rows(experts, topk);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    InitSocState();
    RouteHistogram h;
    h.initialize(hist, GetBlockIdx(), rows);
    constexpr uint32_t kIndexBytes = kIndexTileElements * sizeof(int32_t);
    auto id = reinterpret_cast<__ubuf__ int32_t *>(uint64_t(h.bytes));
    auto rank = reinterpret_cast<__ubuf__ int32_t *>(uint64_t(h.bytes + kIndexBytes));
    __gm__ int32_t *gi, *gr, *gc;
    __gm__ int64_t *gf, *go;
    gi = (__gm__ int32_t *)ids;
    gr = (__gm__ int32_t *)ranks;
    gc = (__gm__ int32_t *)counts;
    gf = (__gm__ int64_t *)fragments;
    go = (__gm__ int64_t *)offsets;
    if (GetBlockIdx() == 0) {
        if (metadata != nullptr) {
            const uint32_t offset_bytes =
                (experts + kDataBlockBytes / sizeof(int64_t)) * sizeof(int64_t);
            const uint32_t metadata_bytes = (experts + 1) * sizeof(route_metadata_layout::Entry);
            const uint32_t offset_address = h.bytes + 2 * kIndexBytes;
            auto off = reinterpret_cast<__ubuf__ int64_t *>(uint64_t(offset_address));
            auto meta =
                reinterpret_cast<__ubuf__ int64_t *>(uint64_t(offset_address + offset_bytes));
            auto active = write_route_metadata(h.sum, off, meta, experts);
            constexpr TEventID ready = 0; // one immediately consumed token per pipe pair
            set_flag(PIPE_S, PIPE_MTE3, ::event_t(ready));
            wait_flag(PIPE_S, PIPE_MTE3, ::event_t(ready));
            __gm__ int64_t *gm;
            gm = (__gm__ int64_t *)metadata;
            asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t *>(go),
                                 reinterpret_cast<__ubuf__ uint8_t *>(off), 1,
                                 (experts + 1) * uint32_t(sizeof(int64_t)), 0, 0, 0, 0);
            asc_copy_ub2gm(gm, meta, uint32_t(((active + 1) * kMetadataFields) * sizeof(int64_t)));
        } else {
            int64_t prefix = 0;
            for (uint32_t e = 0; e < experts; ++e) {
                go[e] = prefix;
                prefix += h.sum[e];
            }
            go[experts] = prefix;
        }
        constexpr TEventID sv = 0; // one immediately consumed token per pipe pair
        set_flag(PIPE_S, PIPE_V, ::event_t(sv));
        wait_flag(PIPE_S, PIPE_V, ::event_t(sv));
        constexpr TEventID store = 0; // one immediately consumed token per pipe pair
        set_flag(PIPE_V, PIPE_MTE3, ::event_t(store));
        wait_flag(PIPE_V, PIPE_MTE3, ::event_t(store));
        asc_copy_ub2gm(gc, h.sum, uint32_t((experts) * sizeof(int32_t)));
    }
    int64_t groups = (rows + tile_rows - 1) / tile_rows,
            per_core = (groups + ROUTER_WORKERS - 1) / ROUTER_WORKERS;
    int64_t first = GetBlockIdx() * per_core * tile_rows * topk;
    int64_t end = (GetBlockIdx() + 1) * per_core * tile_rows * topk;
    if (end > rows * topk)
        end = rows * topk;
    constexpr TEventID ready = 0; // one immediately consumed token per pipe pair
    constexpr TEventID reuse = 0; // one immediately consumed token per pipe pair
    for (int64_t at = first; at < end; at += kIndexTileElements) {
        uint32_t n = end - at < kIndexTileElements ? end - at : kIndexTileElements;
        asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t *>(id),
                             reinterpret_cast<__gm__ uint8_t *>((gi + (at))), 1,
                             n * uint32_t(sizeof(int32_t)), 0, 0, 0, 0);
        asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t *>(rank),
                             reinterpret_cast<__gm__ uint8_t *>((gr + (at))), 1,
                             n * uint32_t(sizeof(int32_t)), 0, 0, 0, 0);
        set_flag(PIPE_MTE2, PIPE_S, ::event_t(ready));
        wait_flag(PIPE_MTE2, PIPE_S, ::event_t(ready));
        for (uint32_t j = 0; j < n; ++j) {
            int32_t e = id[j];
            if (e >= 0)
                gf[h.base[e] + rank[j]] = at + j;
        }
        set_flag(PIPE_S, PIPE_MTE2, ::event_t(reuse));
        wait_flag(PIPE_S, PIPE_MTE2, ::event_t(reuse));
    }
    // Scalar GM writes must be published before the following DMA reader.
    asc_dcci_entire_out();
    constexpr TEventID kInputDrained = 0, kMetadataDrained = 0;
    set_flag(PIPE_MTE2, PIPE_S, ::event_t(kInputDrained));
    wait_flag(PIPE_MTE2, PIPE_S, ::event_t(kInputDrained));
    set_flag(PIPE_MTE3, PIPE_S, ::event_t(kMetadataDrained));
    wait_flag(PIPE_MTE3, PIPE_S, ::event_t(kMetadataDrained));
}

#elif defined(ROUTER_COMPACT)
__global__ __aicore__ void route_compact(GM_ADDR hist, GM_ADDR fragments, GM_ADDR offsets,
                                         GM_ADDR order, int64_t rows) {
    constexpr uint32_t experts = ROUTER_EXPERTS, topk = ROUTER_TOP_K;
    constexpr uint32_t tile_rows = router_layout::tile_rows(experts, topk);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    InitSocState();
    RouteHistogram h;
    h.initialize(hist, -1, rows);
    auto data = reinterpret_cast<__ubuf__ int64_t *>(uint64_t(h.bytes));
    __gm__ int64_t *gf, *go, *gy;
    gf = (__gm__ int64_t *)fragments;
    go = (__gm__ int64_t *)offsets;
    gy = (__gm__ int64_t *)order;
    constexpr TEventID ready = 0; // one immediately consumed token per pipe pair
    constexpr TEventID reuse = 0; // one immediately consumed token per pipe pair
    // One writer per expert. DataCopyPad writes exactly n*8 bytes even when
    // neighboring experts share a 32-byte block in the compact output.
    for (uint32_t e = GetBlockIdx(); e < experts; e += ROUTER_WORKERS) {
        int64_t src = h.base[e], dst = go[e];
        for (uint32_t c = 0; c < h.active_cores; ++c) {
            int32_t count = h.count(c, e);
            for (int32_t at = 0; at < count; at += kCompactTileElements) {
                uint32_t n = count - at < kCompactTileElements ? count - at : kCompactTileElements;
                asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t *>(data),
                                     reinterpret_cast<__gm__ uint8_t *>((gf + (src + at))), 1,
                                     n * uint32_t(sizeof(int64_t)), 0, 0, 0, 0);
                set_flag(PIPE_MTE2, PIPE_MTE3, ::event_t(ready));
                wait_flag(PIPE_MTE2, PIPE_MTE3, ::event_t(ready));
                asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t *>((gy + (dst + at))),
                                     reinterpret_cast<__ubuf__ uint8_t *>(data), 1,
                                     n * uint32_t(sizeof(int64_t)), 0, 0, 0, 0);
                set_flag(PIPE_MTE3, PIPE_MTE2, ::event_t(reuse));
                wait_flag(PIPE_MTE3, PIPE_MTE2, ::event_t(reuse));
            }
            src += (count + kFragmentAlignment - 1) / kFragmentAlignment * kFragmentAlignment;
            dst += count;
        }
    }
    constexpr TEventID kInputDrained = 0;
    set_flag(PIPE_MTE2, PIPE_S, ::event_t(kInputDrained));
    wait_flag(PIPE_MTE2, PIPE_S, ::event_t(kInputDrained));
}

#endif
