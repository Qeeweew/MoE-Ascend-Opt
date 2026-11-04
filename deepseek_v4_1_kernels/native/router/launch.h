#pragma once
#include <cstdint>
extern "C" void dsv41_router_launch(void *s, uint32_t b, uint8_t *x, uint8_t *bias, uint8_t *ids,
                                    uint8_t *w, uint8_t *live, int64_t m, uint32_t e, float factor);
extern "C" void dsv41_router_vl_launch(void *s, uint32_t b, uint8_t *x, uint8_t *bias, uint8_t *ids,
                                       uint8_t *w, uint8_t *live, int64_t m, uint32_t e,
                                       float factor, uint8_t *alt, uint8_t *images);
extern "C" void dsv41_router_plan_launch(void *s, uint32_t b, uint8_t *x, uint8_t *bias,
                                         uint8_t *ids, uint8_t *w, uint8_t *live, int64_t m,
                                         uint32_t e, float factor, uint8_t *alt, uint8_t *images,
                                         uint8_t *hist, uint8_t *ranks, uint8_t *fragments,
                                         uint8_t *counts, uint8_t *offsets, uint8_t *order,
                                         uint8_t *metadata);
