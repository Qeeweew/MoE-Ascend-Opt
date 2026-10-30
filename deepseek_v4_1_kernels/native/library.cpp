#include "common.h"

TORCH_LIBRARY(dsv41, m) {
    m.def("abi() -> int", []() -> int64_t { return 4; });
    dsv41::register_native(m);
    dsv41::register_host_memory(m);
#ifdef DSV41_MXFP4_WEIGHT
    dsv41::register_mxfp4_weight(m);
#endif
#ifdef DSV41_MXFP4_ROUTES
    dsv41::register_routes(m);
#endif
#ifdef DSV41_MXFP4_METADATA
    dsv41::register_mxfp4_metadata(m);
#endif
#ifdef DSV41_MXFP4_PREFILL
    dsv41::register_prefill(m);
#endif
}
