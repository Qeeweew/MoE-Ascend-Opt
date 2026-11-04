#include "torch.h"
#include "launch.h"

namespace dsv41 {
namespace {
void mxfp4_decode(const at::Tensor &packed, const at::Tensor &gateup, const at::Tensor &down,
                  const at::Tensor &metadata) {
    const auto device = packed.device();
    check(packed, at::kByte, device);
    check(gateup, at::kBFloat16, device);
    check(down, at::kBFloat16, device);
    check(metadata, at::kLong, device);
    TORCH_CHECK_VALUE(packed.dim() == 1 &&
                          packed.numel() == (gateup.numel() + down.numel()) * 17 / 32 &&
                          metadata.dim() == 2 && metadata.size(1) == 7 && metadata.size(0) > 0 &&
                          gateup.dim() == 2 && down.dim() == 2 &&
                          gateup.size(0) == 2 * down.size(1) && gateup.size(1) == down.size(0),
                      "invalid packed expert projection layout");
    disjoint({gateup, down}, {packed, metadata});

    const int64_t blocks = core_count(packed.get_device());
    const int64_t segments = metadata.size(0);

    c10_npu::NPUGuard guard(packed.device());
    auto stream = c10_npu::getCurrentNPUStream(packed.get_device());
    track(packed, stream);
    track(gateup, stream);
    track(down, stream);
    track(metadata, stream);
    dsv41_mxfp4_decode_launch(stream.stream(), u32(blocks), ptr(packed), ptr(gateup), ptr(down),
                              ptr(metadata), segments);
}
void mxfp4_gather(const at::Tensor &x, const at::Tensor &order, const at::Tensor &out,
                  int64_t first) {
    const auto device = x.device();
    check(x, at::kBFloat16, device);
    check(order, at::kLong, device);
    check(out, at::kBFloat16, device);
    TORCH_CHECK_VALUE(x.dim() == 2 && out.dim() == 2 && out.size(1) == x.size(1) &&
                          order.dim() == 1 && (!x.size(0) || order.numel() % x.size(0) == 0) &&
                          first >= 0 && first + out.size(0) <= order.numel(),
                      "invalid gather shape or route interval");
    disjoint({out}, {x, order});
    if (!out.size(0))
        return;

    const int64_t blocks = core_count(x.get_device());
    const int64_t rows = out.size(0);
    const int64_t hidden = x.size(1);
    const int64_t topk = x.size(0) ? order.numel() / x.size(0) : 1;

    c10_npu::NPUGuard guard(x.device());
    auto stream = c10_npu::getCurrentNPUStream(x.get_device());
    track(x, stream);
    track(order, stream);
    track(out, stream);
    dsv41_mxfp4_gather_launch(stream.stream(), u32(blocks), ptr(x), ptr(order), ptr(out), first,
                              rows, hidden, topk);
}
void mxfp4_activate(const at::Tensor &gu, const at::Tensor &out, double limit) {
    const auto device = gu.device();
    check(gu, at::kBFloat16, device);
    check(out, at::kBFloat16, device);
    TORCH_CHECK_VALUE(gu.dim() == 2 && out.dim() == 2 && gu.size(0) == out.size(0) &&
                          gu.size(1) == 2 * out.size(1) && std::isfinite(limit),
                      "invalid activation shape/clamp");
    disjoint({out}, {gu});
    if (!gu.size(0))
        return;

    const int64_t blocks = core_count(gu.get_device());
    const int64_t rows = gu.size(0);
    const int64_t inter = out.size(1);

    c10_npu::NPUGuard guard(gu.device());
    auto stream = c10_npu::getCurrentNPUStream(gu.get_device());
    track(gu, stream);
    track(out, stream);
    dsv41_mxfp4_activate_launch(stream.stream(), u32(blocks), ptr(gu), ptr(out), rows, inter,
                                f32(limit));
}
void mxfp4_scatter(const at::Tensor &x, const at::Tensor &order, const at::Tensor &weights,
                   const at::Tensor &out, int64_t first) {
    const auto device = x.device();
    check(x, at::kBFloat16, device);
    check(order, at::kLong, device);
    check(weights, at::kFloat, device);
    check(out, at::kFloat, device);
    TORCH_CHECK_VALUE(
        x.dim() == 2 && out.dim() == 2 && weights.dim() == 2 && out.size(1) == x.size(1) &&
            weights.size(0) == out.size(0) && weights.size(1) > 0 && order.dim() == 1 &&
            order.numel() == weights.numel() && first >= 0 && first + x.size(0) <= order.numel(),
        "invalid scatter shape or route interval");
    disjoint({out}, {x, order, weights});
    if (!x.size(0))
        return;

    const int64_t blocks = core_count(x.get_device());
    const int64_t rows = x.size(0);
    const int64_t hidden = x.size(1);
    const int64_t topk = weights.size(1);

    c10_npu::NPUGuard guard(x.device());
    auto stream = c10_npu::getCurrentNPUStream(x.get_device());
    track(x, stream);
    track(order, stream);
    track(weights, stream);
    track(out, stream);
    dsv41_mxfp4_scatter_launch(stream.stream(), u32(blocks), ptr(x), ptr(order), ptr(weights),
                               ptr(out), first, rows, hidden, topk);
}
} // namespace
TORCH_LIBRARY_FRAGMENT(dsv41, m) {
    m.def("mxfp4_decode(Tensor packed, Tensor(a!) gateup, Tensor(a!) down, Tensor metadata) -> ()",
          &mxfp4_decode);
    m.def("mxfp4_gather(Tensor x, Tensor order, Tensor(a!) out, int first) -> ()", &mxfp4_gather);
    m.def("mxfp4_activate(Tensor gu, Tensor(a!) out, float limit) -> ()", &mxfp4_activate);
    m.def("mxfp4_scatter(Tensor x, Tensor order, Tensor weights, Tensor(a!) out, int first) -> ()",
          &mxfp4_scatter);
}
} // namespace dsv41

#include "torch.h"
#include "launch.h"
namespace dsv41 {
namespace {
// Submit one complete expert while the GIL is released by the dispatcher.
// Ascend C kernels are directly linked; GEMMs dispatch through Torch-NPU.
void prefill_expert(const at::Tensor &x, const at::Tensor &order, const at::Tensor &routing,
                    at::Tensor &output, const at::Tensor &gu, const at::Tensor &down,
                    at::Tensor &gathered, at::Tensor &gateup, at::Tensor &activated, at::Tensor &y,
                    int64_t first, int64_t count, double limit) {
    const int64_t cores = core_count(x.get_device());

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
TORCH_LIBRARY_FRAGMENT(dsv41, m) {
    m.def("mxfp4_packed_abi() -> int", []() -> int64_t { return 4; });
    m.def("mxfp4_prefill_expert(Tensor x, Tensor order, Tensor routing, Tensor(a!) output, Tensor "
          "gu, Tensor down, Tensor(b!) gathered, Tensor(c!) gateup, Tensor(d!) activated, "
          "Tensor(e!) y, int first, int count, float limit) -> ()",
          &prefill_expert);
}
} // namespace dsv41
