// Ascend C AICPU fast launch. No host readback, AIV work or global OPP install.
#include "aicpu_api.h"
#include <grouped_gemm_metadata/grouped_gemm_metadata.h>
#include <common/grouped_metadata.h>
namespace metadata = grouped_metadata;

extern "C" __global__ __aicpu__ uint32_t grouped_gemm_metadata_kernel(void *raw) {
    const auto &args = *static_cast<GroupedMetadataArguments *>(raw);
    auto *out = args.metadata;
    int64_t begin = 0, active = 0, status = 0;
    for (int64_t expert = 0; expert < args.experts; ++expert) {
        const int64_t end = args.ends[expert];
        if (end < begin || end > args.capacity) {
            status = 1;
            break;
        }
        if (end > begin) {
            auto *record = out + metadata::kWords * (++active);
            record[metadata::kExpert] = expert;
            record[metadata::kBegin] = begin;
            record[metadata::kRowCount] = end - begin;
            record[metadata::kReserved] = 0;
        }
        begin = end;
    }
    // Invalid device values have an observable status and cannot cause a
    // downstream consumer to index arbitrary weights or activation rows.
    if (status) {
        active = 0;
        begin = 0;
    }
    out[metadata::kActiveCount] = active;
    out[metadata::kTotalRows] = begin;
    out[metadata::kStatus] = status;
    out[metadata::kVersionWord] = metadata::kVersion;
    AscendC::DataStoreBarrier();
    return 0;
}
