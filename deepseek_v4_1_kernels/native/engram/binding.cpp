#include "torch.h"
#include "launch.h"

namespace dsv41 {
namespace {
void engram(const at::Tensor &codes, const at::Tensor &scales, const at::Tensor &ids,
            const at::Tensor &out, const at::Tensor &tables, const at::Tensor &groups) {
    check(ids, at::kLong, ids.device());
    TORCH_CHECK_VALUE(codes.dim() == 2 && codes.size(1) == 256 &&
                          codes.scalar_type() == at::kByte && codes.is_contiguous() &&
                          scales.sizes() == at::IntArrayRef({codes.size(0), 8}) &&
                          scales.scalar_type() == at::kByte && scales.is_contiguous(),
                      "expected codes[vocab,256], scales[vocab,8]");
    for (const auto &t : {codes, scales})
        TORCH_CHECK_VALUE(t.device().is_cpu() || t.device() == ids.device(),
                          "Engram storage belongs to another NPU");
    auto shape = ids.sizes().vec();
    shape.push_back(256);
    check(out, at::kBFloat16, ids.device(), shape);
    check(tables, at::kFloat, ids.device(), {512});
    check(groups, at::kInt, ids.device(), {256});
    disjoint({out}, {ids, codes, scales, tables, groups});
    if (!ids.numel())
        return;

    const int64_t rows = ids.numel();
    const int64_t vocab = codes.size(0);
    const int64_t blocks = std::min(core_count(ids.get_device()), rows);

    c10_npu::NPUGuard guard(ids.device());
    auto stream = c10_npu::getCurrentNPUStream(ids.get_device());
    track(ids, stream);
    track(out, stream);
    track(tables, stream);
    track(groups, stream);
    if (!codes.device().is_cpu())
        track(codes, stream);
    if (!scales.device().is_cpu())
        track(scales, stream);
    dsv41_engram_launch(stream.stream(), u32(blocks), mapped(codes), mapped(scales), ptr(ids),
                        ptr(out), ptr(tables), ptr(groups), rows, vocab);
}
} // namespace
TORCH_LIBRARY_FRAGMENT(dsv41, m) {
    m.def("engram(Tensor codes, Tensor scales, Tensor ids, Tensor(a!) out, Tensor tables, Tensor "
          "groups) -> ()",
          &engram);
}
} // namespace dsv41
