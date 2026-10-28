#pragma once
#include <cstdint>
#include "qli_tiling.h"

extern "C" void dsv41_ced_metadata_launch(void *stream, uint8_t *cu, uint8_t *row_map,
                                          uint8_t *requests, uint8_t *tail_cu, uint8_t *live,
                                          uint32_t batch, uint32_t window, int64_t capacity);
extern "C" void dsv41_ced_copy_launch(void *stream, uint32_t blocks, uint8_t *source,
                                      uint8_t *row_map, uint8_t *output, int64_t map_rows,
                                      int64_t source_rows, int64_t output_rows, int64_t row_bytes,
                                      uint32_t row_group, uint32_t scatter, uint32_t fill_byte);
extern "C" void dsv41_compressor_prepare_launch(void *stream, uint32_t blocks, uint8_t *kv,
                                                uint8_t *scores, uint8_t *gamma, uint8_t *cu,
                                                uint8_t *requests, uint8_t *pending,
                                                uint8_t *lengths, uint8_t *pooled, uint8_t *latent,
                                                uint8_t *positions, uint8_t *rope_positions,
                                                uint8_t *starts, int64_t tokens, int64_t batches,
                                                int64_t slots, int64_t ratio);
extern "C" void dsv41_compressor_commit_launch(void *stream, uint32_t blocks, uint8_t *kv,
                                               uint8_t *scores, uint8_t *cu, uint8_t *requests,
                                               uint8_t *starts, uint8_t *accepted, uint8_t *pending,
                                               uint8_t *lengths, uint8_t *positions,
                                               uint8_t *rope_positions, uint8_t *status,
                                               int64_t batches, int64_t slots, int64_t ratio);
extern "C" void dsv41_dspark_schedule_prepare_launch(void *stream, uint32_t blocks,
                                                     uint8_t *confidence, uint8_t *survival,
                                                     int64_t rows, int64_t gamma, int64_t columns,
                                                     int64_t stride, float eps);
extern "C" void dsv41_dspark_schedule_finish_launch(void *stream, uint32_t blocks,
                                                    uint8_t *survival, uint8_t *output,
                                                    int64_t rows, int64_t columns, int64_t stride,
                                                    int64_t budget, int64_t minimum,
                                                    int64_t maximum);
extern "C" void dsv41_engram_launch(void *stream, uint32_t blocks, uint8_t *codes, uint8_t *scales,
                                    uint8_t *ids, uint8_t *out, uint8_t *tables, uint8_t *groups,
                                    int64_t rows, int64_t vocab);
extern "C" void dsv41_engram_hash_launch(void *stream, uint32_t blocks, uint8_t *ids, uint8_t *pos,
                                         uint8_t *cu, uint8_t *slots, uint8_t *history,
                                         uint8_t *active, uint8_t *map, uint8_t *mult,
                                         uint8_t *primes, uint8_t *offsets, uint8_t *out,
                                         int64_t rows, int64_t batch, int64_t history_rows,
                                         int64_t vocab, int64_t pad, int64_t image,
                                         int64_t mm_shift);
extern "C" void dsv41_engram_commit_launch(void *stream, uint32_t blocks, uint8_t *ids, uint8_t *cu,
                                           uint8_t *slots, uint8_t *accepted, uint8_t *history,
                                           int64_t rows, int64_t batch, int64_t history_rows);
extern "C" void dsv41_engram_gate_launch(void *stream, uint32_t blocks, uint8_t *hidden,
                                         uint8_t *kv, uint8_t *qw, uint8_t *kw, uint8_t *active,
                                         uint8_t *output, int64_t tokens, int64_t D,
                                         int64_t branches, float inv_sqrt_hidden);
extern "C" void dsv41_fp8_weight_launch(void *stream, uint32_t blocks, uint8_t *codes,
                                        uint8_t *scales, uint8_t *out, uint8_t *lut,
                                        uint8_t *groups, int64_t rows, int64_t cols);
extern "C" void dsv41_mhc_reduce_stats_launch(void *stream, uint32_t blocks, uint8_t *projection,
                                              uint8_t *squares, uint8_t *scale, uint8_t *base,
                                              uint8_t *pre, uint8_t *post, uint8_t *comb,
                                              int64_t rows, int64_t padded_rows, int64_t splits,
                                              int64_t width, float rms_eps);
extern "C" void dsv41_mxfp4_decode_launch(void *stream, uint32_t blocks, uint8_t *packed,
                                          uint8_t *gateup, uint8_t *down, uint8_t *metadata,
                                          int64_t segments);
extern "C" void dsv41_mxfp4_gather_launch(void *stream, uint32_t blocks, uint8_t *x, uint8_t *order,
                                          uint8_t *out, int64_t first, int64_t rows, int64_t hidden,
                                          int64_t topk);
extern "C" void dsv41_mxfp4_activate_launch(void *stream, uint32_t blocks, uint8_t *gu,
                                            uint8_t *out, int64_t rows, int64_t inter, float limit);
extern "C" void dsv41_mxfp4_scatter_launch(void *stream, uint32_t blocks, uint8_t *x,
                                           uint8_t *order, uint8_t *weights, uint8_t *out,
                                           int64_t first, int64_t rows, int64_t hidden,
                                           int64_t topk);
extern "C" void dsv41_position_quant_launch(void *stream, uint32_t blocks, uint8_t *x, uint8_t *cos,
                                            uint8_t *sin, uint8_t *y, uint8_t *scales,
                                            uint8_t *tables, int64_t rows, uint32_t heads,
                                            uint32_t dim, uint32_t mode, bool inverse);
extern "C" void dsv41_cache_scatter_launch(void *stream, uint32_t blocks, uint8_t *values,
                                           uint8_t *scales, uint8_t *slots, uint8_t *cache,
                                           uint8_t *cache_scales, int64_t rows, int64_t capacity,
                                           uint32_t dim, uint32_t dtype);
extern "C" void dsv41_rope_cache_gather_launch(void *stream, uint32_t blocks, uint8_t *cos_cache,
                                               uint8_t *sin_cache, uint8_t *positions,
                                               uint8_t *input_slots, uint8_t *cos_out,
                                               uint8_t *sin_out, uint8_t *valid_out,
                                               uint8_t *slots_out, int64_t rows,
                                               int64_t cache_rows);
extern "C" void dsv41_qli_launch(void *stream, uint32_t blocks,
                                 const optiling::detail::QLIV2TilingData *config, uint8_t *q,
                                 uint8_t *k, uint8_t *w, uint8_t *qs, uint8_t *ks, uint8_t *cu,
                                 uint8_t *lengths, uint8_t *residual, uint8_t *pages,
                                 uint8_t *metadata, uint8_t *candidates, uint8_t *indices,
                                 uint8_t *candidate_out, uint8_t *workspace);
extern "C" void dsv41_router_launch(void *s, uint32_t b, uint8_t *x, uint8_t *bias, uint8_t *ids,
                                    uint8_t *w, uint8_t *live, int64_t m, uint32_t e, float factor);
extern "C" void dsv41_router_vl_launch(void *s, uint32_t b, uint8_t *x, uint8_t *bias, uint8_t *ids,
                                       uint8_t *w, uint8_t *live, int64_t m, uint32_t e,
                                       float factor, uint8_t *alt, uint8_t *images);
extern "C" void dsv41_router_plan_launch(void *s, uint32_t b, uint8_t *x, uint8_t *bias,
                                         uint8_t *ids, uint8_t *w, uint8_t *live, int64_t m,
                                         uint32_t e, float factor, uint8_t *alt, uint8_t *images,
                                         uint8_t *hist, uint8_t *ranks, uint8_t *fragments,
                                         uint8_t *counts, uint8_t *offsets, uint8_t *order);

extern "C" int dsv41_qli_metadata(int batch, int cores, const int32_t *cu, const int32_t *lengths,
                                  const int32_t *residual, int ratio, uint32_t *output);
