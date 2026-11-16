#include "torch.h"
#include "jit.h"

TORCH_LIBRARY(moe_offload, m) {
    m.def("abi() -> int", []() -> int64_t { return 1; });
    m.def("configure_jit(str source_root, str signature, str cache_root) -> ()",
          &native_jit::configure);
}
