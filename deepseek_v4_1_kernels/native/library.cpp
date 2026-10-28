#include "common.h"

TORCH_LIBRARY(dsv41, m) {
    m.def("abi() -> int", []() -> int64_t { return 2; });
    dsv41::register_native(m);
    dsv41::register_ascendflow(m);
    dsv41::register_host_memory(m);
#ifdef DSV41_MXFP4_PREFILL
    dsv41::register_prefill(m);
#endif
}
