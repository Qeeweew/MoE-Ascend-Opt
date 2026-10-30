#include "common.h"
#ifdef DSV41_MXFP4_WEIGHT
extern "C" void dsv41_mxfp4_pack(void *, uint32_t, void *, void *, void *, void *, void *, int64_t, int64_t, int64_t, int64_t);
namespace dsv41 {
namespace {
void pack(int64_t blocks, const at::Tensor &codes, const at::Tensor &scales,
          const at::Tensor &tables, const at::Tensor &packed, const at::Tensor &s2, int64_t pk, int64_t bn) {
    c10_npu::NPUGuard guard(codes.device());
    auto stream = c10_npu::getCurrentNPUStream(codes.get_device());
    for (const auto &t : {codes, scales, tables, packed, s2}) record(t, stream);
    dsv41_mxfp4_pack(stream.stream(), blocks, codes.data_ptr(), scales.data_ptr(), tables.data_ptr(), packed.data_ptr(), s2.data_ptr(), codes.size(1) * 2, codes.size(0), pk, bn);
}
}
void register_mxfp4_weight(torch::Library &m) {
    m.def("mxfp4_pack(int blocks, Tensor codes, Tensor scales, Tensor tables, Tensor(a!) packed, Tensor(b!) s2, int pk, int bn) -> ()", &pack);
}
}
#endif
