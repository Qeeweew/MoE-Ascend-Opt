#include "mxfp4_moe_torch.h"
#include <torch/library.h>

#ifdef WITH_NPU
void register_mxfp4_moe_npu(torch::Library& m);
#endif

TORCH_LIBRARY_FRAGMENT(nanovllm, m) {
    m.class_<MXFP4MoEHandle>("MXFP4MoE")
        .def(torch::init<int64_t, int64_t, int64_t, int64_t, std::vector<int64_t>, int64_t, double, bool>())
        .def("weight_format", [](const c10::intrusive_ptr<MXFP4MoEHandle>&) { return std::string("mxfp4"); })
        .def("load_expert", &MXFP4MoEHandle::load_expert)
        .def("forward", &MXFP4MoEHandle::forward)
        .def("packed_layout", &MXFP4MoEHandle::packed_layout)
        .def("packed_npu_abi", &MXFP4MoEHandle::packed_npu_abi)
        .def("copy_expert_packed", &MXFP4MoEHandle::copy_expert_packed)
        .def("copy_expert_packed_npu", &MXFP4MoEHandle::copy_expert_packed_npu)
        .def("grouped_packed_layout", &MXFP4MoEHandle::grouped_packed_layout)
        .def("copy_expert_packed_grouped_npu", &MXFP4MoEHandle::copy_expert_packed_grouped_npu)
        .def("packed_bytes", &MXFP4MoEHandle::packed_bytes);
#ifdef WITH_NPU
    // TorchBind argument types must be registered before dependent contexts.
    register_mxfp4_moe_npu(m);
#endif
}
