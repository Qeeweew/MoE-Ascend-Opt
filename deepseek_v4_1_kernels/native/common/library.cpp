#include "torch.h"
#include "jit.h"

TORCH_LIBRARY(dsv41, m) {
    m.def("abi() -> int", []() -> int64_t { return 17; });
    m.def("configure_jit(str source_root, str signature, str cache_root) -> ()",
          &native_jit::configure);
}
