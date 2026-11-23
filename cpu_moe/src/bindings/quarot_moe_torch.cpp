#include "quarot_moe_torch.h"
#include <torch/library.h>

TORCH_LIBRARY_FRAGMENT(nanovllm, m) {
    m.class_<QuaRotMoEHandle>("QuaRotG32MoE")
        .def(torch::init<int64_t, int64_t, int64_t, int64_t, std::vector<int64_t>, int64_t, double>())
        .def("weight_format", [](const c10::intrusive_ptr<QuaRotMoEHandle>&) { return std::string("quarot_g32"); })
        .def("load_expert", &QuaRotMoEHandle::load_expert)
        .def("forward", &QuaRotMoEHandle::forward)
        .def("packed_npu_abi", [](const c10::intrusive_ptr<QuaRotMoEHandle>&) { return int64_t(1); })
        .def("packed_layout", &QuaRotMoEHandle::packed_layout)
        .def("copy_expert_packed_npu", &QuaRotMoEHandle::copy_expert_packed_npu)
        .def("packed_bytes", &QuaRotMoEHandle::packed_bytes);
}
