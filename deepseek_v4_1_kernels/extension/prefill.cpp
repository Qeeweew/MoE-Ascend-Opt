#include "common.h"
#include "launch.h"
#ifdef DSV41_MXFP4_PREFILL
namespace dsv41 {
namespace {
// Submit one complete expert while the GIL is released by the dispatcher.
// Ascend C kernels are directly linked; GEMMs dispatch through Torch-NPU.
void prefill_expert(const at::Tensor &x, const at::Tensor &order, const at::Tensor &routing,
                    at::Tensor &output, const at::Tensor &gu, const at::Tensor &down,
                    at::Tensor &gathered, at::Tensor &gateup, at::Tensor &activated, at::Tensor &y,
                    int64_t first, int64_t count, double limit, int64_t cores) {
    TORCH_CHECK(cores > 0 && cores <= UINT32_MAX, "invalid vector core count");
    TORCH_CHECK(x.dim() == 2 && routing.dim() == 2 && gathered.dim() == 2 && down.dim() == 2,
                "invalid prefill tensor ranks");
    const int64_t h = x.size(1), inter = down.size(1), topk = routing.size(1),
                  tile = gathered.size(0);
    TORCH_CHECK(tile > 0 && count >= 0 && first >= 0 && first <= order.numel() &&
                    count <= order.numel() - first && routing.size(0) == x.size(0) && topk > 0 &&
                    order.numel() == routing.numel(),
                "invalid prefill route interval");
    auto check = [&](const at::Tensor &t, at::ScalarType type, at::IntArrayRef shape) {
        TORCH_CHECK(t.device() == x.device() && t.device().type() == c10::DeviceType::PrivateUse1 &&
                        t.scalar_type() == type && t.is_contiguous() && t.sizes() == shape,
                    "invalid prefill workspace tensor");
    };
    check(x, at::kBFloat16, {x.size(0), h});
    check(order, at::kLong, {routing.numel()});
    check(routing, at::kFloat, {x.size(0), topk});
    check(output, at::kFloat, {x.size(0), h});
    check(gu, at::kBFloat16, {2 * inter, h});
    check(down, at::kBFloat16, {h, inter});
    check(gathered, at::kBFloat16, {tile, h});
    check(gateup, at::kBFloat16, {tile, 2 * inter});
    check(activated, at::kBFloat16, {tile, inter});
    check(y, at::kBFloat16, {tile, h});
    c10_npu::NPUGuard guard(x.device());
    auto stream = c10_npu::getCurrentNPUStream(x.get_device());
    for (const auto &tensor : {x, order, routing, output, gu, down, gathered, gateup, activated, y})
        record(tensor, stream);
    auto gu_t = gu.t(), down_t = down.t();
    for (int64_t offset = 0; offset < count; offset += tile) {
        const int64_t rows = std::min(tile, count - offset);
        // stream() must flush Torch's host task queue after each mm_out.
        dsv41_mxfp4_gather_launch(
            stream.stream(), uint32_t(cores), static_cast<uint8_t *>(x.data_ptr()),
            static_cast<uint8_t *>(order.data_ptr()), static_cast<uint8_t *>(gathered.data_ptr()),
            first + offset, rows, h, topk);
        auto gx = gathered.narrow(0, 0, rows), go = gateup.narrow(0, 0, rows);
        at::mm_out(go, gx, gu_t);
        dsv41_mxfp4_activate_launch(
            stream.stream(), uint32_t(cores), static_cast<uint8_t *>(gateup.data_ptr()),
            static_cast<uint8_t *>(activated.data_ptr()), rows, inter, float(limit));
        auto ax = activated.narrow(0, 0, rows), yo = y.narrow(0, 0, rows);
        at::mm_out(yo, ax, down_t);
        dsv41_mxfp4_scatter_launch(
            stream.stream(), uint32_t(cores), static_cast<uint8_t *>(y.data_ptr()),
            static_cast<uint8_t *>(order.data_ptr()), static_cast<uint8_t *>(routing.data_ptr()),
            static_cast<uint8_t *>(output.data_ptr()), first + offset, rows, h, topk);
    }
}
} // namespace
void register_prefill(torch::Library &m) {
    m.def("mxfp4_packed_abi() -> int", []() -> int64_t { return 4; });
    m.def("mxfp4_prefill_expert(Tensor x, Tensor order, Tensor routing, Tensor(a!) output, Tensor "
          "gu, Tensor down, Tensor(b!) gathered, Tensor(c!) gateup, Tensor(d!) activated, "
          "Tensor(e!) y, int first, int count, float limit, int cores) -> ()",
          &prefill_expert);
}
} // namespace dsv41
#endif
