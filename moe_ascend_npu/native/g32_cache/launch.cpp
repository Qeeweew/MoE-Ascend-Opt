#include "launch.h"
#include "layout.h"
#include "actual_entry.h"
#include <algorithm>
#include <memory>
#include <string>
#include <vector>

namespace g32_cache {
namespace {

native_jit::Kernel &route_split_entry() {
    static thread_local native_jit::ActualEntries<1> entries;
    return entries.get({0}, [&] {
        return std::make_unique<native_jit::Kernel>(
            "g32_cache_route_split", "g32_cache/g32_cache.asc",
            std::vector<std::string>{"-DG32_CACHE_ROUTE_SPLIT=1"}, 1);
    });
}

native_jit::Kernel &gather_qint8_entry(uint32_t workers) {
    static thread_local native_jit::ActualEntries<1> entries;
    return entries.get({workers}, [&] {
        return std::make_unique<native_jit::Kernel>(
            "g32_cache_gather_qint8", "g32_cache/g32_cache.asc",
            std::vector<std::string>{"-DG32_CACHE_GATHER_QINT8=1"}, workers);
    });
}

native_jit::Kernel &weighted_combine_entry(uint32_t workers, int in_dtype, bool out_bf16) {
    static thread_local native_jit::ActualEntries<3> entries;
    return entries.get({workers, uint64_t(in_dtype), uint64_t(out_bf16)}, [&] {
        const char *in_tag = (in_dtype == kCombineInFp16)
                                 ? "fp16_"
                                 : ((in_dtype == kCombineInBf16) ? "bf16_" : "fp32_");
        std::string tag = std::string("g32_cache_weighted_combine_") + in_tag +
                          (out_bf16 ? "bf16" : "fp32");
        return std::make_unique<native_jit::Kernel>(
            tag.c_str(), "g32_cache/g32_cache.asc",
            std::vector<std::string>{
                "-DG32_CACHE_WEIGHTED_COMBINE=1",
                std::string("-DG32_COMBINE_IN_DTYPE=") + std::to_string(in_dtype),
                std::string("-DG32_COMBINE_OUT_BF16=") + (out_bf16 ? "1" : "0")},
            workers);
    });
}

} // namespace

void precompile(uint32_t workers, bool include_fp32_out, bool include_bf16_out,
                bool include_fp16_in) {
    native_jit::PrepareOnlyScope scope;
    route_split_entry().prepare();
    gather_qint8_entry(workers).prepare();
    if (include_bf16_out) {
        weighted_combine_entry(workers, kCombineInBf16, true).prepare();
        if (include_fp16_in)
            weighted_combine_entry(workers, kCombineInFp16, true).prepare();
    }
    if (include_fp32_out) {
        weighted_combine_entry(workers, kCombineInBf16, false).prepare();
        if (include_fp16_in)
            weighted_combine_entry(workers, kCombineInFp16, false).prepare();
    }
}

void launch_route_split(void *stream, uint8_t *topk_ids, uint8_t *slot_table,
                        uint8_t *valid_tokens, uint8_t *hit_meta, uint8_t *hit_order,
                        uint8_t *hit_route_idx, uint8_t *miss_ids, uint8_t *histogram,
                        int64_t m, int64_t k, int64_t e, int64_t capacity, bool track) {
    route_split_entry().launch_persistent(
        stream, 1, topk_ids, slot_table, valid_tokens, hit_meta, hit_order, hit_route_idx,
        miss_ids, histogram, m, k, e, capacity, int64_t(track ? 1 : 0));
}

void launch_gather_qint8(void *stream, uint32_t workers, uint8_t *qx, uint8_t *scales,
                         uint8_t *hit_order, uint8_t *hit_meta, uint8_t *out_qx,
                         uint8_t *out_scales, int64_t m, int64_t h, int64_t out_cap) {
    if (out_cap <= 0 || m <= 0)
        return;
    const uint64_t blocks = std::min<uint64_t>(workers, uint64_t(out_cap));
    gather_qint8_entry(workers).launch_persistent(
        stream, blocks, qx, scales, hit_order, hit_meta, out_qx, out_scales, m, h, out_cap);
}

void launch_weighted_combine(void *stream, uint32_t workers, int in_dtype, bool out_bf16,
                             uint8_t *hit_y, uint8_t *topk_weights, uint8_t *hit_order,
                             uint8_t *hit_route_idx, uint8_t *hit_meta, uint8_t *out_hit,
                             int64_t m, int64_t h, int64_t out_cap, int64_t weights_numel) {
    if (m <= 0)
        return;
    uint64_t blocks = workers;
    if (m < int64_t(workers)) {
        const int64_t blocks64 = h / 64;
        const int64_t tiles_per_tok = std::min<int64_t>(blocks64, std::max<int64_t>(1, int64_t(workers) / m));
        blocks = uint64_t(m * tiles_per_tok);
    }
    weighted_combine_entry(workers, in_dtype, out_bf16).launch_persistent(
        stream, blocks, hit_y, topk_weights, hit_order, hit_route_idx, hit_meta, out_hit,
        m, h, out_cap, weights_numel);
}

} // namespace g32_cache
