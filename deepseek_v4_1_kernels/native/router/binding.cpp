#include "torch.h"
#include "launch.h"
#include "layout.h"
#include "jit.h"

namespace native_host {
namespace {
using namespace router_layout;
int64_t resolve_topk(int64_t experts, int64_t requested) {
    // Preserve serving defaults; arbitrary aligned expert counts pass topk.
    const auto topk = requested ? requested : (experts == 384 ? 6 : experts == 128 ? 3 : 0);
    TORCH_CHECK_VALUE(topk > 0 && topk <= experts, "specify topk in 1..experts");
    TORCH_CHECK_VALUE(histogram_bytes(experts) + uint64_t(kExpertAdmissionSpans * experts +
                                                          kTopKAdmissionSpans * topk) *
                                                     sizeof(float) <=
                          arch2201::kUbBytes,
                      "router expert/topk extent exceeds single-row UB resource budget");
    return topk;
}

std::vector<at::Tensor> workspace(const at::Tensor &x, int64_t requested_topk) {
    check(x, at::kFloat, x.device());
    TORCH_CHECK_VALUE(x.dim() == 2 && x.size(1) > 0 && x.size(1) % kExpertAlignment == 0,
                      "logits require [rows,experts] with one-repeat expert alignment");
    const int64_t m = x.size(0), e = x.size(1), k = resolve_topk(e, requested_topk),
                  cores = core_count(x.get_device());
    TORCH_CHECK_VALUE(m * k + (kFragmentAlignment - 1) * cores * e <= INT32_MAX,
                      "routing workspace exceeds INT32 offset range");
    return {
        at::empty({cores, e}, x.options().dtype(at::kInt)),
        at::empty({m, k}, x.options().dtype(at::kInt)),
        at::empty({m * k + (kFragmentAlignment - 1) * cores * e}, x.options().dtype(at::kLong))};
}
std::vector<at::Tensor>
route(const at::Tensor &x, const std::optional<at::Tensor> &bias, double factor,
      const std::optional<at::Tensor> &valid_rows, const std::optional<at::Tensor> &dp_counts,
      int64_t dp_stride, const std::optional<at::Tensor> &alt,
      const std::optional<at::Tensor> &images, bool plan, bool grouped,
      std::vector<at::Tensor> scratch, const std::optional<at::Tensor> &ids_out,
      const std::optional<at::Tensor> &weights_out, const std::optional<at::Tensor> &counts_out,
      const std::optional<at::Tensor> &offsets_out, const std::optional<at::Tensor> &order_out,
      const std::optional<at::Tensor> &metadata_out, int64_t requested_topk) {
    const auto device = x.device();
    check(x, at::kFloat, device);
    TORCH_CHECK_VALUE(x.dim() == 2 && x.size(1) > 0 && x.size(1) % kExpertAlignment == 0,
                      "logits require [rows,experts] with one-repeat expert alignment");
    const int64_t m = x.size(0), e = x.size(1), k = resolve_topk(e, requested_topk),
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
    router::Sources sources{ptr(x),    ptr(bias), ptr(ids),    ptr(w),
                            ptr(live), ptr(alt),  ptr(images), ptr(dp_counts)};
    const router::Plan geometry{m,          dp_stride,
                                u32(e),     u32(k),
                                u32(cores), dp_counts && dp_counts->scalar_type() == at::kLong};
    if (plan) {
        if (scratch.empty())
            scratch = workspace(x, k);
        TORCH_CHECK_VALUE(scratch.size() == 3 &&
                              m * k + (kFragmentAlignment - 1) * cores * e <= INT32_MAX,
                          "invalid router workspace");
        check(scratch[0], at::kInt, device, {cores, e});
        check(scratch[1], at::kInt, device, {m, k});
        check(scratch[2], at::kLong, device, {m * k + (kFragmentAlignment - 1) * cores * e});
        auto counts = allocate(counts_out, at::kInt, {e});
        auto offsets = allocate(offsets_out, at::kLong, {e + 1});
        auto order = allocate(order_out, at::kLong, {m * k});
        auto metadata = metadata_out;
        if (!metadata && grouped)
            metadata = at::empty({kMetadataFields * (e + 1)}, x.options().dtype(at::kLong));
        if (metadata)
            check(*metadata, at::kLong, device, {kMetadataFields * (e + 1)});
        disjoint({ids, w, counts, offsets, order, metadata, scratch[0], scratch[1], scratch[2]},
                 {x, bias, live, alt, images, dp_counts});
        for (const auto &t : {counts, offsets, order, scratch[0], scratch[1], scratch[2]})
            record(t, stream);
        track(metadata, stream);
        sources.histogram = ptr(scratch[0]);
        sources.ranks = ptr(scratch[1]);
        sources.fragments = ptr(scratch[2]);
        sources.counts = ptr(counts);
        sources.offsets = ptr(offsets);
        sources.order = ptr(order);
        sources.metadata = ptr(metadata);
        dsv41_router_launch(stream.stream(), sources, geometry, f32(factor), true);
        std::vector<at::Tensor> result{ids, w, counts, offsets, order};
        if (metadata)
            result.push_back(*metadata);
        return result;
    }
    if (m)
        dsv41_router_launch(stream.stream(), sources, geometry, f32(factor), false);
    return {ids, w};
}
std::vector<at::Tensor> prepare_route(
    const at::Tensor &x, const std::optional<at::Tensor> &bias, double factor,
    const std::optional<at::Tensor> &valid_rows, const std::optional<at::Tensor> &dp_counts,
    int64_t dp_stride, const std::optional<at::Tensor> &alt,
    const std::optional<at::Tensor> &images, bool plan, bool grouped,
    std::vector<at::Tensor> scratch, const std::optional<at::Tensor> &ids_out,
    const std::optional<at::Tensor> &weights_out, const std::optional<at::Tensor> &counts_out,
    const std::optional<at::Tensor> &offsets_out, const std::optional<at::Tensor> &order_out,
    const std::optional<at::Tensor> &metadata_out, int64_t requested_topk) {
    TORCH_CHECK(ids_out && weights_out &&
                    (!plan || (counts_out && offsets_out && order_out && !scratch.empty())) &&
                    (!grouped || metadata_out),
                "prepare requires preallocated router outputs/workspace");
    native_jit::PrepareOnlyScope prepare;
    return route(x, bias, factor, valid_rows, dp_counts, dp_stride, alt, images, plan, grouped,
                 std::move(scratch), ids_out, weights_out, counts_out, offsets_out, order_out,
                 metadata_out, requested_topk);
}
} // namespace
TORCH_LIBRARY_FRAGMENT(dsv41, m) {
    m.def("router_workspace(Tensor logits, int topk=0) -> Tensor[]", &workspace);
    m.def(
        "prepare_router(Tensor logits, Tensor? bias, float factor, Tensor? valid_rows, Tensor? "
        "dp_counts, "
        "int dp_stride, Tensor? alternate_bias, Tensor? image_mask, bool plan, bool grouped, "
        "Tensor(a!)[] workspace, Tensor(b!)? ids_out, Tensor(c!)? weights_out, Tensor(d!)? "
        "counts_out, "
        "Tensor(e!)? offsets_out, Tensor(f!)? order_out, Tensor(g!)? metadata_out, int topk=0) -> "
        "Tensor[]",
        &prepare_route);
    m.def(
        "router(Tensor logits, Tensor? bias, float factor, Tensor? valid_rows, Tensor? dp_counts, "
        "int dp_stride, Tensor? alternate_bias, Tensor? image_mask, bool plan, bool grouped, "
        "Tensor(a!)[] workspace, Tensor(b!)? ids_out, Tensor(c!)? weights_out, Tensor(d!)? "
        "counts_out, "
        "Tensor(e!)? offsets_out, Tensor(f!)? order_out, Tensor(g!)? metadata_out, int topk=0) -> "
        "Tensor[]",
        &route);
}
} // namespace native_host
