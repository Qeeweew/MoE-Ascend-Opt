#include "mxfp4_moe_torch.h"
#include <torch/library.h>

#ifdef WITH_NPU
void register_mxfp4_moe_npu(torch::Library& m);
#endif

TORCH_LIBRARY_FRAGMENT(nanovllm, m) {
    m.class_<MXFP4MoEHandle>("MXFP4MoE")
        .def(torch::init<int64_t, int64_t, int64_t, int64_t, int64_t, std::vector<int64_t>, int64_t, double, bool>())
        .def("load_expert", &MXFP4MoEHandle::load_expert)
        .def("forward", &MXFP4MoEHandle::forward)
        .def("packed_bytes", &MXFP4MoEHandle::packed_bytes);
#ifdef WITH_NPU
    // TorchBind argument types must be registered before dependent contexts.
    register_mxfp4_moe_npu(m);
#endif
}
