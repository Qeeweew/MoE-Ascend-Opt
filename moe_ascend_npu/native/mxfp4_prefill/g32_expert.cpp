#include "torch.h"
#include "launch.h"
#include <ATen/core/dispatch/Dispatcher.h>
#include <cmath>

namespace native_host {
namespace {
void g32_expert(const at::Tensor &x, const at::Tensor &route_scales, const at::Tensor &order,
                const at::Tensor &routing, const at::Tensor &output, at::TensorList panels,
                const at::Tensor &meta, const at::Tensor &perm, const at::Tensor &gathered,
                const at::Tensor &gu, const at::Tensor &mid, const at::Tensor &qmid,
                const at::Tensor &smid, const at::Tensor &y, const at::Tensor &scratch,
                int64_t first, int64_t count, double limit, int64_t mid_hadamard) {
    const auto device = x.device();
    TORCH_CHECK(x.dim() == 2 && routing.dim() == 2 && mid.dim() == 2 && panels.size() == 6,
                "invalid G32 expert geometry");
    const int64_t h = x.size(1), i = mid.size(1), m = x.size(0), topk = routing.size(1);
    const auto tile = mid.size(0);
    TORCH_CHECK(tile > 0 && h > 0 && h % 64 == 0 && i > 0 && i % 64 == 0 && topk > 0 &&
                    !std::isnan(limit) &&
                    (mid_hadamard == 32 || mid_hadamard == 128) &&
                    (mid_hadamard != 128 || i % 128 == 0) &&
                    first >= 0 && count >= 0 && route_scales.dim() == 1 &&
                    route_scales.numel() <= routing.numel() && first <= route_scales.numel() &&
                    count <= route_scales.numel() - first,
                "invalid G32 route interval, mid_hadamard or tile");
    const double swiglu_limit = (std::isfinite(limit) && limit > 0.0) ? limit : 3.4e38;
    const bool interleaved = (i % 256 == 0);
    check(x, at::kChar, device);
    check(route_scales, at::kFloat, device);
    check(order, at::kInt, device, {routing.numel()});
    check(routing, at::kFloat, device, {m, topk});
    check(output, at::kFloat, device, {m, h});
    check(gathered, at::kChar, device, {tile, h});
    check(meta, at::kInt, device, {tile + 1, 8});
    check(perm, at::kInt, device, {2, i});
    check(gu, at::kBFloat16, device, {tile, 2 * i});
    check(mid, at::kBFloat16, device);
    check(qmid, at::kChar, device, {tile, i});
    check(smid, at::kFloat, device, {tile});
    check(y, at::kBFloat16, device, {tile, h});
    disjoint({output, gathered, gu, mid, qmid, smid, y, scratch},
             {x, route_scales, order, routing, meta, perm,
              panels[0], panels[1], panels[2], panels[3], panels[4], panels[5]});

    c10_npu::NPUGuard guard(device);
    auto stream = c10_npu::getCurrentNPUStream(x.get_device());
    for (const auto &t : {x, route_scales, order, routing, output, gathered, y})
        record(t, stream);
    const auto workers = u32(core_count(x.get_device()));
    auto &dispatcher = c10::Dispatcher::singleton();
    static const auto gemm = dispatcher.findSchemaOrThrow("dsv41::int4_g32_a8", "");
    static const auto swiglu = dispatcher.findSchemaOrThrow("dsv41::swiglu", "");
    static const auto h32 = dispatcher.findSchemaOrThrow("dsv41::h32_quant", "");
    const size_t h32_argc = h32.schema().arguments().size();
    TORCH_CHECK(h32_argc == 6 || mid_hadamard == 32,
                "dsv41::h32_quant does not support hadamard_size=128; rebuild libdsv41_kernels.so");
    for (int64_t offset = first; offset < first + count; offset += tile) {
        const int64_t rows = std::min(tile, first + count - offset);
        const auto plan = meta.select(0, rows);
        // The gather only copies bytes. Its width is measured in 16-bit elements.
        dsv41_mxfp4_gather_launch(stream.stream(), workers, ptr(x), ptr(order), ptr(gathered),
                                  offset, rows, h / 2, topk);
        auto prefix = [rows](const at::Tensor &t) { return t.narrow(0, 0, rows); };
        c10::Stack args{prefix(gathered), panels[0], panels[1], panels[2],
                        route_scales.narrow(0, offset, rows), plan, prefix(gu), scratch, false};
        gemm.callBoxed(args);
        args = {gu, gu, plan.narrow(0, 1, 1), mid, swiglu_limit, true};
        swiglu.callBoxed(args);
        if (h32_argc == 6) {
            args = {prefix(mid), prefix(qmid), prefix(smid), interleaved, c10::IValue(), mid_hadamard};
        } else if (h32_argc == 5) {
            args = {prefix(mid), prefix(qmid), prefix(smid), interleaved, c10::IValue()};
        } else {
            args = {prefix(mid), perm, prefix(qmid), prefix(smid), interleaved, c10::IValue(), int64_t(0)};
        }
        h32.callBoxed(args);
        args = {prefix(qmid), panels[3], panels[4], panels[5], prefix(smid), plan,
                prefix(y), scratch, false};
        gemm.callBoxed(args);
        dsv41_mxfp4_scatter_launch(stream.stream(), workers, ptr(y), ptr(order), ptr(routing),
                                   ptr(output), offset, rows, h, topk);
    }
}
} // namespace
TORCH_LIBRARY_FRAGMENT(moe_offload, m) {
    m.def("g32_prefill_expert(Tensor x, Tensor route_scales, Tensor order, Tensor routing, "
          "Tensor(a!) output, Tensor[] panels, Tensor meta, Tensor perm, Tensor(b!) gathered, "
          "Tensor(c!) gu, Tensor(d!) mid, Tensor(e!) qmid, Tensor(f!) smid, Tensor(g!) y, "
          "Tensor(h!) scratch, int first, int count, float limit, int mid_hadamard=32) -> ()",
          &g32_expert);
}
} // namespace native_host
