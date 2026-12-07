#include "launch.h"
#include "layout.h"
#include "torch.h"

namespace native_host {
namespace {

void g32_cache_route_split(const at::Tensor &topk_ids, const at::Tensor &slot_table,
                           const std::optional<at::Tensor> &valid_tokens_buf,
                           const at::Tensor &hit_meta, const at::Tensor &hit_order,
                           const at::Tensor &hit_route_idx, const at::Tensor &miss_ids,
                           const std::optional<at::Tensor> &histogram, int64_t capacity,
                           bool track) {
    const auto device = topk_ids.device();
    check(topk_ids, at::kInt, device);
    check(slot_table, at::kInt, device);
    TORCH_CHECK_VALUE(topk_ids.dim() == 2 && slot_table.dim() == 1,
                      "topk_ids must be [M,K] and slot_table must be [E]");
    const int64_t m = topk_ids.size(0);
    const int64_t k = topk_ids.size(1);
    const int64_t e = slot_table.size(0);
    const int64_t total_slots = m * k;
    TORCH_CHECK_VALUE(m >= 0 && k > 0 && k <= g32_cache::kMaxTopK &&
                          total_slots <= g32_cache::kMaxSlots &&
                          e > 0 && e <= g32_cache::kMaxExperts &&
                          capacity >= 0 && capacity <= g32_cache::kMaxCapacity,
                      "g32_cache_route_split bounds exceeded: M=", m, " K=", k,
                      " E=", e, " capacity=", capacity);
    if (valid_tokens_buf)
        check(*valid_tokens_buf, at::kInt, device, {1});
    check(hit_meta, at::kInt, device);
    TORCH_CHECK_VALUE(
        hit_meta.dim() == 1 && hit_meta.numel() >= g32_cache::kMetaWords * (std::min(e, capacity) + 1),
        "hit_meta must be 1D int32 with at least 4*(min(E, capacity)+1) elements");
    check(hit_order, at::kInt, device, {total_slots});
    check(hit_route_idx, at::kInt, device, {total_slots});
    check(miss_ids, at::kInt, device, {m, k});
    if (track) {
        TORCH_CHECK_VALUE(histogram.has_value(),
                          "histogram [E+2] int64 tensor is required when track=True");
        check(*histogram, at::kLong, device, {e + 2});
    } else if (histogram) {
        check(*histogram, at::kLong, device, {e + 2});
    }
    disjoint({hit_meta, hit_order, hit_route_idx, miss_ids, track ? histogram : std::nullopt},
             {topk_ids, slot_table, valid_tokens_buf});

    c10_npu::NPUGuard guard(device);
    auto stream = c10_npu::getCurrentNPUStream(device.index());
    for (const auto &t : {topk_ids, slot_table, hit_meta, hit_order, hit_route_idx, miss_ids})
        record(t, stream);
    native_host::track(valid_tokens_buf, stream);
    if (track)
        native_host::track(histogram, stream);

    g32_cache::launch_route_split(
        stream.stream(), ptr(topk_ids), ptr(slot_table), ptr(valid_tokens_buf),
        ptr(hit_meta), ptr(hit_order), ptr(hit_route_idx), ptr(miss_ids),
        track ? ptr(histogram) : nullptr, m, k, e, capacity, track);
}

void g32_cache_gather_qint8(const at::Tensor &qx, const at::Tensor &scales,
                            const at::Tensor &hit_order, const at::Tensor &hit_meta,
                            const at::Tensor &out_qx, const at::Tensor &out_scales) {
    const auto device = qx.device();
    check(qx, at::kChar, device);
    TORCH_CHECK_VALUE(qx.dim() == 2, "qx must be [M, H] int8");
    const int64_t m = qx.size(0), h = qx.size(1);
    TORCH_CHECK_VALUE(m >= 0 && h > 0 && h % 32 == 0, "qx hidden dimension must be positive multiple of 32");
    check(scales, at::kFloat, device, {m});
    check(hit_order, at::kInt, device);
    TORCH_CHECK_VALUE(hit_order.dim() == 1, "hit_order must be 1D int32");
    check(hit_meta, at::kInt, device);
    TORCH_CHECK_VALUE(hit_meta.dim() == 1 && hit_meta.numel() >= g32_cache::kMetaWords,
                      "hit_meta must be 1D int32 with at least 4 elements");
    check(out_qx, at::kChar, device);
    TORCH_CHECK_VALUE(out_qx.dim() == 2 && out_qx.size(1) == h &&
                          out_qx.size(0) <= hit_order.numel(),
                      "out_qx must be [out_cap, H] with out_cap <= hit_order.numel()");
    const int64_t out_cap = out_qx.size(0);
    check(out_scales, at::kFloat, device, {out_cap});
    disjoint({out_qx, out_scales}, {qx, scales, hit_order, hit_meta});

    c10_npu::NPUGuard guard(device);
    auto stream = c10_npu::getCurrentNPUStream(device.index());
    for (const auto &t : {qx, scales, hit_order, hit_meta, out_qx, out_scales})
        record(t, stream);
    const uint32_t workers = u32(core_count(device.index()));
    g32_cache::launch_gather_qint8(
        stream.stream(), workers, ptr(qx), ptr(scales), ptr(hit_order), ptr(hit_meta),
        ptr(out_qx), ptr(out_scales), m, h, out_cap);
}

void g32_cache_weighted_combine(const at::Tensor &hit_y, const at::Tensor &topk_weights,
                                const at::Tensor &hit_order, const at::Tensor &hit_route_idx,
                                const at::Tensor &hit_meta, const at::Tensor &out_hit) {
    const auto device = hit_y.device();
    int in_dtype = -1;
    if (hit_y.scalar_type() == at::kFloat) {
        in_dtype = g32_cache::kCombineInFp32;
    } else if (hit_y.scalar_type() == at::kBFloat16) {
        in_dtype = g32_cache::kCombineInBf16;
    } else if (hit_y.scalar_type() == at::kHalf) {
        in_dtype = g32_cache::kCombineInFp16;
    }
    TORCH_CHECK_VALUE(in_dtype >= 0, "hit_y must be bfloat16, float16, or float32");
    TORCH_CHECK_VALUE(out_hit.scalar_type() == at::kBFloat16 || out_hit.scalar_type() == at::kFloat,
                      "out_hit must be bfloat16 or float32");
    const bool out_bf16 = out_hit.scalar_type() == at::kBFloat16;
    check(hit_y, hit_y.scalar_type(), device);
    check(out_hit, out_hit.scalar_type(), device);
    TORCH_CHECK_VALUE(hit_y.dim() == 2 && out_hit.dim() == 2 && hit_y.size(1) == out_hit.size(1),
                      "hit_y and out_hit must be 2D matrices with matching H");
    const int64_t out_cap = hit_y.size(0);
    const int64_t m = out_hit.size(0);
    const int64_t h = out_hit.size(1);
    TORCH_CHECK_VALUE(m >= 0 && h > 0 && h % 64 == 0 && out_cap >= 0 && out_cap <= g32_cache::kMaxSlots,
                      "invalid g32_cache_weighted_combine geometry");
    check(topk_weights, at::kFloat, device);
    TORCH_CHECK_VALUE((topk_weights.dim() == 2 && topk_weights.size(0) == m) ||
                          topk_weights.dim() == 1,
                      "topk_weights must be [M, K] or 1D float32");
    check(hit_order, at::kInt, device);
    check(hit_route_idx, at::kInt, device);
    TORCH_CHECK_VALUE(hit_order.dim() == 1 && hit_route_idx.dim() == 1 &&
                          hit_order.numel() == hit_route_idx.numel() &&
                          out_cap <= hit_order.numel(),
                      "hit_order and hit_route_idx must be matching 1D int32 tensors >= out_cap");
    check(hit_meta, at::kInt, device);
    TORCH_CHECK_VALUE(hit_meta.dim() == 1 && hit_meta.numel() >= g32_cache::kMetaWords,
                      "hit_meta must be 1D int32 with at least 4 elements");
    disjoint({out_hit}, {hit_y, topk_weights, hit_order, hit_route_idx, hit_meta});

    c10_npu::NPUGuard guard(device);
    auto stream = c10_npu::getCurrentNPUStream(device.index());
    for (const auto &t : {hit_y, topk_weights, hit_order, hit_route_idx, hit_meta, out_hit})
        record(t, stream);
    const uint32_t workers = u32(core_count(device.index()));
    g32_cache::launch_weighted_combine(
        stream.stream(), workers, in_dtype, out_bf16, ptr(hit_y), ptr(topk_weights),
        ptr(hit_order), ptr(hit_route_idx), ptr(hit_meta), ptr(out_hit),
        m, h, out_cap, topk_weights.numel());
}

void precompile_g32_cache(int64_t device, bool include_fp32_out, bool include_bf16_out,
                          bool include_fp16_in) {
    const int dev = device < 0 ? int(c10_npu::current_device()) : int(device);
    c10_npu::NPUGuard guard(at::Device(c10::DeviceType::PrivateUse1, dev));
    const uint32_t workers = u32(core_count(dev));
    g32_cache::precompile(workers, include_fp32_out, include_bf16_out, include_fp16_in);
}

} // namespace

TORCH_LIBRARY_FRAGMENT(moe_offload, m) {
    m.def("g32_cache_route_split(Tensor topk_ids, Tensor slot_table, Tensor? valid_tokens_buf, "
          "Tensor(a!) hit_meta, Tensor(b!) hit_order, Tensor(c!) hit_route_idx, "
          "Tensor(d!) miss_ids, Tensor(e!)? histogram, int capacity, bool track) -> ()",
          &g32_cache_route_split);
    m.def("g32_cache_gather_qint8(Tensor qx, Tensor scales, Tensor hit_order, Tensor hit_meta, "
          "Tensor(a!) out_qx, Tensor(b!) out_scales) -> ()",
          &g32_cache_gather_qint8);
    m.def("g32_cache_weighted_combine(Tensor hit_y, Tensor topk_weights, Tensor hit_order, "
          "Tensor hit_route_idx, Tensor hit_meta, Tensor(a!) out_hit) -> ()",
          &g32_cache_weighted_combine);
    m.def("precompile_g32_cache(int device=-1, bool include_fp32_out=True, "
          "bool include_bf16_out=True, bool include_fp16_in=True) -> ()",
          &precompile_g32_cache);
}

} // namespace native_host
