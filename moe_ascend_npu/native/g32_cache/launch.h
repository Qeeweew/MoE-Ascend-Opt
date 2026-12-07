#pragma once
#include <cstdint>

namespace g32_cache {

void precompile(uint32_t workers, bool include_fp32_out, bool include_bf16_out,
                bool include_fp16_in = true);

void launch_route_split(void *stream, uint8_t *topk_ids, uint8_t *slot_table,
                        uint8_t *valid_tokens, uint8_t *hit_meta, uint8_t *hit_order,
                        uint8_t *hit_route_idx, uint8_t *miss_ids, uint8_t *histogram,
                        int64_t m, int64_t k, int64_t e, int64_t capacity, bool track);

void launch_gather_qint8(void *stream, uint32_t workers, uint8_t *qx, uint8_t *scales,
                         uint8_t *hit_order, uint8_t *hit_meta, uint8_t *out_qx,
                         uint8_t *out_scales, int64_t m, int64_t h, int64_t out_cap);

void launch_weighted_combine(void *stream, uint32_t workers, int in_dtype, bool out_bf16,
                             uint8_t *hit_y, uint8_t *topk_weights, uint8_t *hit_order,
                             uint8_t *hit_route_idx, uint8_t *hit_meta, uint8_t *out_hit,
                             int64_t m, int64_t h, int64_t out_cap, int64_t weights_numel);

} // namespace g32_cache
