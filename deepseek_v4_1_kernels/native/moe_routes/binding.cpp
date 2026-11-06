#include "torch.h"
#include "route_tiles.h"
extern "C" void dsv41_route_gather(void *, uint32_t, void *, void *, void *, void *, void *,
                                   int64_t, int64_t, int64_t);
extern "C" void dsv41_route_combine(void *, uint32_t, void *, void *, void *, void *, void *,
                                    int64_t, int64_t, int64_t);
extern "C" void dsv41_route_partition(void *, uint32_t, void *, void *, void *, void *, void *,
                                      void *, void *, void *, int64_t, int64_t, int64_t);
extern "C" void dsv41_route_tile_plans(void *, uint32_t, void *, void *, int64_t, Dsv41TilePlans);
namespace dsv41 {
namespace {
void gather(const at::Tensor &x, const at::Tensor &order, const at::Tensor &metadata,
            const at::Tensor &sorted, const at::Tensor &inverse, int64_t topk) {
    const auto device = x.device();
    check(x, at::kBFloat16, device);
    TORCH_CHECK_VALUE(x.dim() == 2 && topk > 0, "invalid route gather shape");
    check(order, at::kLong, device, {x.size(0) * topk});
    check(metadata, at::kLong, device);
    TORCH_CHECK_VALUE(metadata.dim() == 1 && metadata.numel() >= 8 && metadata.numel() % 4 == 0,
                      "invalid grouped metadata");
    check(sorted, at::kHalf, device);
    // metadata[1] is the device-side valid prefix, bounded by this capacity.
    // The caller obtains exact eager EP counts or supplies a safe Graph bound.
    TORCH_CHECK_VALUE(sorted.dim() == 2 && sorted.size(1) == x.size(1) &&
                      sorted.size(0) <= x.size(0) * topk, "invalid compact gather capacity");
    check(inverse, at::kLong, device, {x.size(0) * topk});
    disjoint({sorted, inverse}, {x, order, metadata});
    if (!x.size(0))
        return;

    const int64_t blocks = core_count(x.get_device());

    c10_npu::NPUGuard guard(x.device());
    auto stream = c10_npu::getCurrentNPUStream(x.get_device());
    for (const auto &t : {x, order, metadata, sorted, inverse})
        record(t, stream);
    dsv41_route_gather(stream.stream(), blocks, x.data_ptr(), order.data_ptr(), metadata.data_ptr(),
                       sorted.data_ptr(), inverse.data_ptr(), x.size(0), x.size(1), topk);
}
void combine(const at::Tensor &values, const at::Tensor &inverse, const at::Tensor &ids,
             const at::Tensor &weights, const at::Tensor &output) {
    const auto device = values.device();
    check(values, at::kHalf, device);
    check(ids, at::kInt, device);
    TORCH_CHECK_VALUE(ids.dim() == 2 && values.dim() == 2 && values.size(0) <= ids.numel(),
                      "invalid route combine shape");
    check(inverse, at::kLong, device, {ids.numel()});
    check(weights, at::kFloat, device, ids.sizes());
    check(output, at::kBFloat16, device, {ids.size(0), values.size(1)});
    disjoint({output}, {values, inverse, ids, weights});
    if (!ids.size(0))
        return;

    const int64_t blocks = core_count(values.get_device());

    c10_npu::NPUGuard guard(values.device());
    auto stream = c10_npu::getCurrentNPUStream(values.get_device());
    for (const auto &t : {values, inverse, ids, weights, output})
        record(t, stream);
    dsv41_route_combine(stream.stream(), blocks, values.data_ptr(), inverse.data_ptr(),
                        ids.data_ptr(), weights.data_ptr(), output.data_ptr(), output.size(0),
                        output.size(1), ids.size(1));
}
void partition(const at::Tensor &ids, const at::Tensor &offsets, const at::Tensor &order,
               const at::Tensor &local_ids, const at::Tensor &counts,
               const at::Tensor &local_offsets, const at::Tensor &local_order,
               const at::Tensor &metadata, int64_t first) {
    const auto device = ids.device();
    check(ids, at::kInt, device);
    check(counts, at::kInt, device);
    check(offsets, at::kLong, device);
    TORCH_CHECK_VALUE(ids.dim() == 2 && counts.dim() == 1 && offsets.dim() == 1 &&
                          counts.numel() > 0 && first >= 0 &&
                          first + counts.numel() < offsets.numel(),
                      "invalid EP expert range");
    check(order, at::kLong, device, {ids.numel()});
    check(local_ids, at::kInt, device, ids.sizes());
    check(local_offsets, at::kLong, device, {counts.numel() + 1});
    check(local_order, at::kLong, device, order.sizes());
    check(metadata, at::kLong, device, {4 * (counts.numel() + 1)});
    disjoint({local_ids, counts, local_offsets, local_order, metadata}, {ids, offsets, order});

    const int64_t blocks = core_count(ids.get_device());

    c10_npu::NPUGuard guard(ids.device());
    auto stream = c10_npu::getCurrentNPUStream(ids.get_device());
    for (const auto &t :
         {ids, offsets, order, local_ids, counts, local_offsets, local_order, metadata})
        record(t, stream);
    dsv41_route_partition(stream.stream(), blocks, ids.data_ptr(), offsets.data_ptr(),
                          order.data_ptr(), local_ids.data_ptr(), counts.data_ptr(),
                          local_offsets.data_ptr(), local_order.data_ptr(), metadata.data_ptr(),
                          ids.numel(), first, counts.numel());
}
class RouteTilePlans : public torch::CustomClassHolder {
    at::Tensor metadata_, storage_;
    std::vector<at::Tensor> views_;
    int64_t n_, cores_;
    Dsv41TilePlans plans_{};

  public:
    RouteTilePlans(at::Tensor metadata, int64_t capacity, int64_t n, std::vector<int64_t> config,
                   bool compact, int64_t split_m)
        : metadata_(std::move(metadata)), n_(n), cores_(core_count(metadata_.get_device())) {
        check(metadata_, at::kLong, metadata_.device());
        TORCH_CHECK_VALUE(metadata_.dim() == 1 && capacity >= 0 &&
                              (split_m == 0 || split_m == 128) &&
                              (compact ? (metadata_.numel() >= 8 && metadata_.numel() % 4 == 0)
                                       : metadata_.numel() > 0),
                          "valid grouped routing, capacity and threshold required");
        TORCH_CHECK_VALUE(!config.empty() && config.size() % 5 == 0 &&
                              config.size() / 5 <= DSV41_MAX_TILE_PLANS,
                          "invalid tile plan configuration");
        plans_.count = config.size() / 5;
        plans_.compact = compact;
        plans_.split_m = split_m;
        plans_.experts = compact ? metadata_.numel() / 4 - 1 : metadata_.numel();
        int64_t size = 0;
        std::vector<int64_t> sizes;
        for (int64_t p = 0; p < plans_.count; ++p) {
            const auto bm = config[5 * p], bn = config[5 * p + 1], lower = config[5 * p + 2],
                       upper = config[5 * p + 3], mode = config[5 * p + 4];
            TORCH_CHECK_VALUE((bm == 16 || bm == 32 || bm == 64 || bm == 128 || bm == 256) &&
                                  (bn == 64 || bn == 128 || bn == 256) && n > 0 && n % bn == 0 &&
                                  lower >= 1 && upper >= lower && mode >= 0 && mode <= 5 &&
                                  (mode < 3 || split_m) &&
                                  (__int128(capacity) * (bm + 1) + bm) * (n / bn) < INT64_MAX,
                              "invalid task plan geometry");
            plans_.bm[p] = bm;
            plans_.bn[p] = bn;
            plans_.lower[p] = lower;
            plans_.upper[p] = upper;
            plans_.mode[p] = mode;
            plans_.offset[p] = size;
            const auto count = 4 + 4 * ((capacity + bm - 1) / bm + plans_.experts) * (n / bn);
            TORCH_CHECK_VALUE(count >= 0 && size <= INT64_MAX - count,
                              "task plan storage overflow");
            sizes.push_back(count);
            size += count;
        }
        c10_npu::NPUGuard guard(metadata_.device());
        storage_ = at::empty({size}, metadata_.options());
        for (int64_t p = 0; p < plans_.count; ++p)
            views_.push_back(storage_.narrow(0, plans_.offset[p], sizes[p]));
    }
    std::vector<at::Tensor> views() const { return views_; }
    void prepare() {
        c10_npu::NPUGuard guard(metadata_.device());
        auto stream = c10_npu::getCurrentNPUStream(metadata_.get_device());
        record(metadata_, stream);
        record(storage_, stream);
        dsv41_route_tile_plans(stream.stream(), cores_, metadata_.data_ptr(), storage_.data_ptr(),
                               n_, plans_);
    }
};
} // namespace
TORCH_LIBRARY_FRAGMENT(dsv41, m) {
    m.class_<RouteTilePlans>("RouteTilePlans")
        .def(torch::init<at::Tensor, int64_t, int64_t, std::vector<int64_t>, bool, int64_t>())
        .def("views", &RouteTilePlans::views)
        .def("prepare", &RouteTilePlans::prepare);
    m.def("route_partition(Tensor ids, Tensor offsets, Tensor order, Tensor(a!) local_ids, "
          "Tensor(b!) counts, Tensor(c!) local_offsets, Tensor(d!) local_order, Tensor(e!) "
          "metadata, int first) -> ()",
          &partition);
    m.def("route_gather(Tensor x, Tensor order, Tensor metadata, Tensor(a!) sorted, Tensor(b!) "
          "inverse, int topk) -> ()",
          &gather);
    m.def("route_combine(Tensor values, Tensor inverse, Tensor ids, Tensor weights, Tensor(a!) "
          "output) -> ()",
          &combine);
}
} // namespace dsv41
