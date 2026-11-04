#pragma once
#include <cstdint>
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
