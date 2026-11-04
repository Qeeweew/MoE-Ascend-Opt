// Ascend C AICPU fast launch. No host readback, AIV work or global OPP install.
#include "aicpu_api.h"
#include "grouped_gemm_metadata.h"

extern "C" __global__ __aicpu__ uint32_t dsv41_grouped_gemm_metadata_kernel(void *raw) {
    const auto &args = *static_cast<Dsv41GroupedGemmMetadataArgs *>(raw);
    auto *out = args.metadata;
    int64_t begin = 0, active = 0, status = 0;
    for (int64_t expert = 0; expert < args.experts; ++expert) {
        const int64_t end = args.ends[expert];
        if (end < begin || end > args.capacity) {
            status = 1;
            break;
        }
        if (end > begin) {
            auto *record = out + 4 * (++active);
            record[0] = expert;
            record[1] = begin;
            record[2] = end - begin;
            record[3] = 0;
        }
        begin = end;
    }
    // Invalid device values have an observable status and cannot cause a
    // downstream consumer to index arbitrary weights or activation rows.
    if (status) {
        active = 0;
        begin = 0;
    }
    out[0] = active;
    out[1] = begin;
    out[2] = status;
    out[3] = 1;
    AscendC::DataStoreBarrier();
    return 0;
}
