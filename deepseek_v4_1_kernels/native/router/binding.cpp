#include "torch.h"
#include "launch.h"

namespace dsv41 {
namespace {
std::vector<at::Tensor> workspace(const at::Tensor &x) {
    check(x, at::kFloat, x.device());
    TORCH_CHECK_VALUE(x.dim() == 2 && (x.size(1) == 128 || x.size(1) == 384),
                      "logits must be [M,384] or [M,128]");
    const int64_t m = x.size(0), e = x.size(1), k = e == 384 ? 6 : 3,
                  cores = core_count(x.get_device());
    TORCH_CHECK_VALUE(m * k + 15 * cores * e <= INT32_MAX,
                      "routing workspace exceeds INT32 offset range");
    return {at::empty({cores, e}, x.options().dtype(at::kInt)),
            at::empty({m, k}, x.options().dtype(at::kInt)),
            at::empty({m * k + 15 * cores * e}, x.options().dtype(at::kLong))};
}
std::vector<at::Tensor>
route(const at::Tensor &x, const std::optional<at::Tensor> &bias, double factor,
      const std::optional<at::Tensor> &valid_rows, const std::optional<at::Tensor> &dp_counts,
      int64_t dp_stride, const std::optional<at::Tensor> &alt,
      const std::optional<at::Tensor> &images, bool plan, bool grouped,
      std::vector<at::Tensor> scratch, const std::optional<at::Tensor> &ids_out,
      const std::optional<at::Tensor> &weights_out, const std::optional<at::Tensor> &counts_out,
      const std::optional<at::Tensor> &offsets_out, const std::optional<at::Tensor> &order_out,
      const std::optional<at::Tensor> &metadata_out) {
    const auto device = x.device();
    check(x, at::kFloat, device);
    TORCH_CHECK_VALUE(x.dim() == 2 && (x.size(1) == 128 || x.size(1) == 384),
                      "logits must be [M,384] or [M,128]");
    const int64_t m = x.size(0), e = x.size(1), k = e == 384 ? 6 : 3,
                  cores = core_count(x.get_device());
    TORCH_CHECK_VALUE(std::isfinite(factor), "factor must be finite");
    if (bias)
        check(*bias, at::kFloat, device, {e});
    if (valid_rows)
        check(*valid_rows, at::kInt, device, {1});
    TORCH_CHECK_VALUE(bool(alt) == bool(images),
                      "alternate_bias and image_mask must be provided together");
    if (alt) {
        check(*alt, at::kFloat, device, {e});
        check(*images, at::kInt, device, {m});
    }
    TORCH_CHECK_VALUE(plan || (!grouped && !metadata_out),
                      "grouped metadata requires routing plan");
    c10_npu::NPUGuard guard(device);
    auto live = valid_rows;
    if (dp_counts) {
        TORCH_CHECK_VALUE(
            !valid_rows && dp_stride > 0 && dp_counts->dim() == 1 &&
                (dp_counts->scalar_type() == at::kInt || dp_counts->scalar_type() == at::kLong) &&
                dp_counts->numel() * dp_stride == m && m <= INT32_MAX,
            "invalid DP counts/stride geometry");
        check(*dp_counts, dp_counts->scalar_type(), device);
        live = at::cat(
            {at::full({1}, -dp_stride, x.options().dtype(at::kInt)), dp_counts->to(at::kInt)});
    } else
        TORCH_CHECK_VALUE(dp_stride == 0, "DP stride requires DP counts");
    auto allocate = [&](const std::optional<at::Tensor> &value, at::ScalarType type,
                        at::IntArrayRef shape) {
        auto t = value ? *value : at::empty(shape, x.options().dtype(type));
        check(t, type, device, shape);
        return t;
    };
    auto ids = allocate(ids_out, at::kInt, {m, k}), w = allocate(weights_out, at::kFloat, {m, k});
    disjoint({ids, w}, {x, bias, live, alt, images, dp_counts});
    auto stream = c10_npu::getCurrentNPUStream(x.get_device());
    for (const auto &t : {x, ids, w})
        record(t, stream);
    for (const auto &t : {bias, live, alt, images, dp_counts})
        track(t, stream);
    if (plan) {
        if (scratch.empty())
            scratch = workspace(x);
        TORCH_CHECK_VALUE(scratch.size() == 3 && m * k + 15 * cores * e <= INT32_MAX,
                          "invalid router workspace");
        check(scratch[0], at::kInt, device, {cores, e});
        check(scratch[1], at::kInt, device, {m, k});
        check(scratch[2], at::kLong, device, {m * k + 15 * cores * e});
        auto counts = allocate(counts_out, at::kInt, {e});
        auto offsets = allocate(offsets_out, at::kLong, {e + 1});
        auto order = allocate(order_out, at::kLong, {m * k});
        auto metadata = metadata_out;
        if (!metadata && grouped)
            metadata = at::empty({4 * (e + 1)}, x.options().dtype(at::kLong));
        if (metadata)
            check(*metadata, at::kLong, device, {4 * (e + 1)});
        disjoint({ids, w, counts, offsets, order, metadata, scratch[0], scratch[1], scratch[2]},
                 {x, bias, live, alt, images, dp_counts});
        for (const auto &t : {counts, offsets, order, scratch[0], scratch[1], scratch[2]})
            record(t, stream);
        track(metadata, stream);
        dsv41_router_plan_launch(stream.stream(), u32(cores), ptr(x), ptr(bias), ptr(ids), ptr(w),
                                 ptr(live), m, u32(e), f32(factor), ptr(alt), ptr(images),
                                 ptr(scratch[0]), ptr(scratch[1]), ptr(scratch[2]), ptr(counts),
                                 ptr(offsets), ptr(order), ptr(metadata));
        std::vector<at::Tensor> result{ids, w, counts, offsets, order};
        if (metadata)
            result.push_back(*metadata);
        return result;
    }
    if (m) {
        if (alt)
            dsv41_router_vl_launch(stream.stream(), u32(cores), ptr(x), ptr(bias), ptr(ids), ptr(w),
                                   ptr(live), m, u32(e), f32(factor), ptr(alt), ptr(images));
        else
            dsv41_router_launch(stream.stream(), u32(cores), ptr(x), ptr(bias), ptr(ids), ptr(w),
                                ptr(live), m, u32(e), f32(factor));
    }
    return {ids, w};
}
} // namespace
TORCH_LIBRARY_FRAGMENT(dsv41, m) {
    m.def("router_workspace(Tensor logits) -> Tensor[]", &workspace);
    m.def(
        "router(Tensor logits, Tensor? bias, float factor, Tensor? valid_rows, Tensor? dp_counts, "
        "int dp_stride, Tensor? alternate_bias, Tensor? image_mask, bool plan, bool grouped, "
        "Tensor(a!)[] workspace, Tensor(b!)? ids_out, Tensor(c!)? weights_out, Tensor(d!)? "
        "counts_out, "
        "Tensor(e!)? offsets_out, Tensor(f!)? order_out, Tensor(g!)? metadata_out) -> Tensor[]",
        &route);
}
} // namespace dsv41
