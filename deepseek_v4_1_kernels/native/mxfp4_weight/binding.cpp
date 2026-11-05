#include "torch.h"
extern "C" void dsv41_mxfp4_pack(void *, uint32_t, void *, void *, void *, void *, void *, int64_t,
                                 int64_t, int64_t, int64_t, bool);
namespace dsv41 {
namespace {
void pack(const at::Tensor &codes, const at::Tensor &scales, const at::Tensor &tables,
          const at::Tensor &packed, const at::Tensor &s2, int64_t pk, int64_t bn) {
    const auto device = codes.device();
    check(codes, at::kByte, device);
    TORCH_CHECK_VALUE(codes.dim() == 2 && pk >= 32 && pk <= 512 && pk % 32 == 0 &&
                          codes.size(1) * 2 % pk == 0 && (bn == 64 || bn == 128) &&
                          codes.size(0) % bn == 0,
                      "packing requires group32 panels and complete N blocks");
    check(scales, at::kByte, device, {codes.size(0), codes.size(1) / 16});
    check(packed, at::kInt, device, {codes.numel() / 4});
    TORCH_CHECK_VALUE(s2.scalar_type() == at::kHalf || s2.scalar_type() == at::kByte,
                      "packed scale output must be FP16 or preprocessed uint8");
    check(s2, s2.scalar_type(), device, {codes.numel() / 16});
    check(tables, at::kByte, device);
    TORCH_CHECK_VALUE(tables.dim() == 1 &&
                          tables.numel() == 1024 + pk / 2 * 8 * 4 + pk * 16 * 4 + pk / 32 * 32 * 4,
                      "invalid packing lookup tables");
    disjoint({packed, s2}, {codes, scales, tables});

    const int64_t blocks = core_count(codes.get_device());

    c10_npu::NPUGuard guard(codes.device());
    auto stream = c10_npu::getCurrentNPUStream(codes.get_device());
    for (const auto &t : {codes, scales, tables, packed, s2})
        record(t, stream);
    dsv41_mxfp4_pack(stream.stream(), blocks, codes.data_ptr(), scales.data_ptr(),
                     tables.data_ptr(), packed.data_ptr(), s2.data_ptr(), codes.size(1) * 2,
                     codes.size(0), pk, bn, s2.scalar_type() == at::kByte);
}
} // namespace
TORCH_LIBRARY_FRAGMENT(dsv41, m) {
    m.def("mxfp4_pack(Tensor codes, Tensor scales, Tensor tables, Tensor(a!) packed, Tensor(b!) "
          "s2, int pk, int bn) -> ()",
          &pack);
}
} // namespace dsv41
