#include "torch.h"

TORCH_LIBRARY(dsv41, m) {
    m.def("abi() -> int", []() -> int64_t { return 12; });
}
