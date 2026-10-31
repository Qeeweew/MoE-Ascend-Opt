#pragma once

#include <cstdint>

namespace dsv41::mxfp4 {

struct Arguments {
    uint64_t x;
    uint64_t packed;
    uint64_t scales;
    uint64_t routing;
    uint64_t out;
    uint64_t workspace;
    int64_t capacity;
    uint32_t k;
    uint32_t n;
    uint32_t experts;
    uint32_t metadata;
    uint32_t blockM;  // 0 selects BM from device-resident metadata.
    uint32_t autoN;   // Internal mode; explicit BN overrides never set this.
};

void Launch(void *stream, uint32_t blocks, uint32_t blockN, Arguments args);
void LaunchActivation(void *stream, uint32_t blocks, uint8_t *gateUp, uint8_t *routing,
                      uint8_t *out, int64_t capacity, uint32_t intermediate, bool metadata);

}  // namespace dsv41::mxfp4
