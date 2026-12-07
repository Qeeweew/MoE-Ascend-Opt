#include "quarot_moe_torch.h"
#include <torch/library.h>

TORCH_LIBRARY_FRAGMENT(nanovllm, m) {
    m.class_<QuaRotMoEHandle>("QuaRotG32MoE")
        .def(torch::init<int64_t, int64_t, int64_t, int64_t, std::vector<int64_t>, int64_t, double,
                         std::optional<bool>, bool, int64_t>(),
             "",
             {torch::arg("experts"), torch::arg("hidden"), torch::arg("intermediate"),
              torch::arg("tp_size"), torch::arg("nodes"), torch::arg("threads"),
              torch::arg("swiglu_limit"),
              torch::arg("gate_up_interleaved") = torch::arg::none(),
              torch::arg("mid_sign_folded") = true,
              torch::arg("mid_hadamard") = 32})
        .def("weight_format", [](const c10::intrusive_ptr<QuaRotMoEHandle>&) { return std::string("quarot_g32"); })
        .def("gate_up_interleaved", &QuaRotMoEHandle::gate_up_interleaved)
        .def("mid_sign_folded", &QuaRotMoEHandle::mid_sign_folded)
        .def("mid_hadamard", &QuaRotMoEHandle::mid_hadamard)
        .def("load_expert", &QuaRotMoEHandle::load_expert)
        .def("forward", &QuaRotMoEHandle::forward)
        .def("packed_npu_abi", [](const c10::intrusive_ptr<QuaRotMoEHandle>&) { return int64_t(1); })
        .def("packed_layout", &QuaRotMoEHandle::packed_layout)
        .def("copy_expert_packed_npu", &QuaRotMoEHandle::copy_expert_packed_npu)
        .def("packed_bytes", &QuaRotMoEHandle::packed_bytes);
}
