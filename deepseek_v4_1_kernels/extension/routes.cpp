#include "common.h"
#ifdef DSV41_MXFP4_ROUTES
extern "C" void dsv41_route_gather(void *, uint32_t, void *, void *, void *, void *, void *,
                                    int64_t, int64_t, int64_t);
extern "C" void dsv41_route_combine(void *, uint32_t, void *, void *, void *, void *, void *,
                                     int64_t, int64_t, int64_t);
namespace dsv41 {
namespace {
void gather(int64_t blocks, const at::Tensor &x, const at::Tensor &order,
            const at::Tensor &metadata, const at::Tensor &sorted, const at::Tensor &inverse,
            int64_t topk) {
    c10_npu::NPUGuard guard(x.device());
    auto stream = c10_npu::getCurrentNPUStream(x.get_device());
    for (const auto &t : {x, order, metadata, sorted, inverse}) record(t, stream);
    dsv41_route_gather(stream.stream(), blocks, x.data_ptr(), order.data_ptr(), metadata.data_ptr(),
                       sorted.data_ptr(), inverse.data_ptr(), x.size(0), x.size(1), topk);
}
void combine(int64_t blocks, const at::Tensor &values, const at::Tensor &inverse,
             const at::Tensor &ids, const at::Tensor &weights, const at::Tensor &output) {
    c10_npu::NPUGuard guard(values.device());
    auto stream = c10_npu::getCurrentNPUStream(values.get_device());
    for (const auto &t : {values, inverse, ids, weights, output}) record(t, stream);
    dsv41_route_combine(stream.stream(), blocks, values.data_ptr(), inverse.data_ptr(), ids.data_ptr(),
                        weights.data_ptr(), output.data_ptr(), output.size(0), output.size(1), ids.size(1));
}
}
void register_routes(torch::Library &m) {
    m.def("route_gather(int blocks, Tensor x, Tensor order, Tensor metadata, Tensor(a!) sorted, "
          "Tensor(b!) inverse, int topk) -> ()", &gather);
    m.def("route_combine(int blocks, Tensor values, Tensor inverse, Tensor ids, Tensor weights, "
          "Tensor(a!) output) -> ()", &combine);
}
}
#endif
