#include "common.h"
#include "../native/route_tiles.h"
#ifdef DSV41_MXFP4_ROUTES
extern "C" void dsv41_route_gather(void *, uint32_t, void *, void *, void *, void *, void *,
                                    int64_t, int64_t, int64_t);
extern "C" void dsv41_route_combine(void *, uint32_t, void *, void *, void *, void *, void *,
                                     int64_t, int64_t, int64_t);
extern "C" void dsv41_route_partition(void *, uint32_t, void *, void *, void *, void *,
    void *, void *, void *, void *, int64_t, int64_t, int64_t);
extern "C" void dsv41_route_tile_plans(void *, uint32_t, void *, void *, int64_t, Dsv41TilePlans);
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
void partition(int64_t blocks, const at::Tensor &ids, const at::Tensor &offsets,
               const at::Tensor &order, const at::Tensor &local_ids,
               const at::Tensor &counts, const at::Tensor &local_offsets,
               const at::Tensor &local_order, const at::Tensor &metadata, int64_t first) {
    c10_npu::NPUGuard guard(ids.device());
    auto stream = c10_npu::getCurrentNPUStream(ids.get_device());
    for (const auto &t : {ids, offsets, order, local_ids, counts, local_offsets, local_order, metadata})
        record(t, stream);
    dsv41_route_partition(stream.stream(), blocks, ids.data_ptr(), offsets.data_ptr(),
        order.data_ptr(), local_ids.data_ptr(), counts.data_ptr(), local_offsets.data_ptr(),
        local_order.data_ptr(), metadata.data_ptr(), ids.numel(), first, counts.numel());
}
void tile_plans(int64_t blocks, const at::Tensor &metadata, const at::Tensor &tasks,
                int64_t n, at::IntArrayRef config, bool compact, int64_t split_m) {
    TORCH_CHECK(!config.empty() && config.size() % 6 == 0 && config.size() / 6 <= DSV41_MAX_TILE_PLANS,
                "invalid tile plan configuration");
    Dsv41TilePlans plans{};
    plans.count = config.size() / 6;
    plans.compact = compact;
    plans.split_m = split_m;
    plans.experts = compact ? metadata.numel() / 4 - 1 : metadata.numel();
    for (int64_t p = 0; p < plans.count; ++p) {
        plans.bm[p] = config[6*p]; plans.bn[p] = config[6*p+1];
        plans.lower[p] = config[6*p+2]; plans.upper[p] = config[6*p+3];
        plans.mode[p] = config[6*p+4]; plans.offset[p] = config[6*p+5];
    }
    c10_npu::NPUGuard guard(metadata.device());
    auto stream = c10_npu::getCurrentNPUStream(metadata.get_device());
    for (const auto &t : {metadata, tasks}) record(t, stream);
    dsv41_route_tile_plans(stream.stream(), blocks, metadata.data_ptr(), tasks.data_ptr(), n, plans);
}
}
void register_routes(torch::Library &m) {
    m.def("route_tile_plans(int blocks, Tensor metadata, Tensor(a!) tasks, int n, int[] config, bool compact, int split_m) -> ()", &tile_plans);
    m.def("route_partition(int blocks, Tensor ids, Tensor offsets, Tensor order, "
          "Tensor(a!) local_ids, Tensor(b!) counts, Tensor(c!) local_offsets, "
          "Tensor(d!) local_order, Tensor(e!) metadata, int first) -> ()", &partition);
    m.def("route_gather(int blocks, Tensor x, Tensor order, Tensor metadata, Tensor(a!) sorted, "
          "Tensor(b!) inverse, int topk) -> ()", &gather);
    m.def("route_combine(int blocks, Tensor values, Tensor inverse, Tensor ids, Tensor weights, "
          "Tensor(a!) output) -> ()", &combine);
}
}
#endif
