#include "torch.h"
#include "launch.h"

namespace dsv41 {
namespace {
void fp8_weight(const at::Tensor &codes, const at::Tensor &scales, const at::Tensor &out,
                const at::Tensor &lut, const at::Tensor &groups) {
    check(codes, at::kByte, codes.device());
    TORCH_CHECK_VALUE(codes.dim() == 2, "FP8 weight requires a matrix");
    check(scales, at::kByte, codes.device(),
          {(codes.size(0) + 31) / 32, (codes.size(1) + 31) / 32});
    check(out, at::kBFloat16, codes.device(), codes.sizes());
    check(lut, at::kFloat, codes.device(), {512});
    check(groups, at::kInt, codes.device(), {128});
    disjoint({out}, {codes, scales, lut, groups});
    if (!out.numel())
        return;

    const int64_t rows = codes.size(0);
    const int64_t cols = codes.size(1);
    const int64_t blocks =
        std::min(core_count(codes.get_device()), ((rows + 31) / 32) * ((cols + 127) / 128));

    c10_npu::NPUGuard guard(codes.device());
    auto stream = c10_npu::getCurrentNPUStream(codes.get_device());
    track(codes, stream);
    track(scales, stream);
    track(out, stream);
    track(lut, stream);
    track(groups, stream);
    dsv41_fp8_weight_launch(stream.stream(), u32(blocks), ptr(codes), ptr(scales), ptr(out),
                            ptr(lut), ptr(groups), rows, cols);
}
} // namespace
TORCH_LIBRARY_FRAGMENT(dsv41, m) {
    m.def(
        "fp8_weight(Tensor codes, Tensor scales, Tensor(a!) out, Tensor lut, Tensor groups) -> ()",
        &fp8_weight);
}
} // namespace dsv41
