#include "torch.h"
#include "launch.h"

namespace dsv41 {
namespace {
int64_t qli_cores(int64_t device, int64_t requested) {
    const auto available = std::min(core_count(device, true), int64_t(36));
    const auto cores = requested ? requested : available;
    TORCH_CHECK_VALUE(cores > 0 && cores <= available, "invalid QLI core count");
    return cores;
}
at::Tensor workspace(int64_t device, int64_t requested) {
    c10_npu::NPUGuard guard(at::Device(c10::DeviceType::PrivateUse1, device));
    return at::empty(
        {qli_cores(device, requested) *
         (2 * 4 * 2048 * 4 + 16 * 128 * 2 * 2 + 4 * 2 * 2 * 2048 * 4)},
        at::TensorOptions().device(c10::DeviceType::PrivateUse1, device).dtype(at::kByte));
}
void qli(const at::Tensor &q, const at::Tensor &k, const at::Tensor &w, const at::Tensor &qs,
         const at::Tensor &ks, const at::Tensor &cu, const at::Tensor &lengths,
         const at::Tensor &residual, const at::Tensor &pages,
         const std::optional<at::Tensor> &candidates, const at::Tensor &indices,
         const std::optional<at::Tensor> &candidate_out, const at::Tensor &scratch, int64_t ratio,
         int64_t mode, int64_t max_q, int64_t max_k, int64_t max_page, int64_t requested) {
    const auto device = q.device();
    check(q, at::kChar, device);
    TORCH_CHECK_VALUE(q.dim() == 3 && q.size(1) == 32 && q.size(2) == 128,
                      "Q requires INT8 [rows,32,128]");
    const auto rows = q.size(0), batch = lengths.numel();
    check(w, at::kHalf, device, {rows, 32});
    check(qs, at::kHalf, device, {rows, 32});
    check(indices, at::kInt, device, {rows, 512});
    check(cu, at::kInt, device, {batch + 1});
    check(lengths, at::kInt, device, {batch});
    check(residual, at::kInt, device, {batch});
    check(pages, at::kInt, device);
    TORCH_CHECK_VALUE(pages.dim() == 2 && pages.size(0) == batch && pages.size(1) > 0,
                      "invalid QLI page table");
    TORCH_CHECK_VALUE(k.device() == device && k.scalar_type() == at::kChar && k.dim() == 3 &&
                          k.size(2) == 128 && k.size(1) >= 16 && k.size(1) % 16 == 0 &&
                          k.stride(2) == 1 && k.stride(1) == 128 &&
                          k.stride(0) >= k.size(1) * 128 && k.size(0) > max_page,
                      "invalid paged K layout or physical page bound");
    TORCH_CHECK_VALUE(ks.device() == device && ks.scalar_type() == at::kHalf && ks.dim() == 2 &&
                          ks.size(0) == k.size(0) && ks.size(1) == k.size(1) && ks.stride(1) == 1 &&
                          ks.stride(0) >= k.size(1),
                      "invalid K scale layout");
    if (max_q == -1)
        max_q = rows;
    if (max_k == -1)
        max_k = pages.size(1) * k.size(1);
    TORCH_CHECK_VALUE((ratio == 1 || ratio == 2) && mode >= 1 && mode <= 3 && max_q >= 0 &&
                          max_k >= 0,
                      "invalid QLI compression/candidate configuration");
    TORCH_CHECK_VALUE((mode == 2) == bool(candidates) && (mode == 1) == bool(candidate_out),
                      "invalid candidate mode");
    if (candidates)
        check(*candidates, at::kInt, device, {rows, 2048});
    if (candidate_out)
        check(*candidate_out, at::kInt, device, {rows, 2048});
    check(scratch, at::kByte, device);
    c10_npu::NPUGuard guard(device);
    const auto cores = qli_cores(q.get_device(), requested);
    TORCH_CHECK_VALUE(scratch.numel() >=
                          cores * (2 * 4 * 2048 * 4 + 16 * 128 * 2 * 2 + 4 * 2 * 2 * 2048 * 4),
                      "QLI workspace too small");
    disjoint({indices, candidate_out},
             {q, k, w, qs, ks, cu, lengths, residual, pages, candidates, scratch});
    optiling::detail::QLIV2TilingData tiling{u32(batch),
                                             1,
                                             32,
                                             u32(max_q),
                                             u32(max_k),
                                             512,
                                             u32(cores),
                                             u32(k.size(1)),
                                             u32(pages.size(1)),
                                             3,
                                             u32(ratio),
                                             0,
                                             int32_t(max_q),
                                             u32(k.stride(0)),
                                             u32(ks.stride(0)),
                                             0,
                                             u32(mode),
                                             2048,
                                             8};
    if (!rows)
        return;
    auto stream = c10_npu::getCurrentNPUStream(q.get_device());
    for (const auto &t : {q, k, w, qs, ks, cu, lengths, residual, pages, indices, scratch})
        record(t, stream);
    track(candidates, stream);
    track(candidate_out, stream);
    dsv41_qli_launch(stream.stream(), u32(cores), &tiling, ptr(q), ptr(k), ptr(w), ptr(qs), ptr(ks),
                     ptr(cu), ptr(lengths), ptr(residual), ptr(pages), ptr(candidates),
                     ptr(indices), ptr(candidate_out), ptr(scratch));
}
} // namespace
TORCH_LIBRARY_FRAGMENT(dsv41, m) {
    m.def("qli_workspace(int device, int cores) -> Tensor", &workspace);
    m.def("qli(Tensor q, Tensor k, Tensor w, Tensor qs, Tensor ks, Tensor cu, Tensor lengths, "
          "Tensor residual, Tensor pages, Tensor? candidates, Tensor(a!) indices, Tensor(b!)? "
          "candidate_out, "
          "Tensor(c!) workspace, int ratio, int mode, int max_q, int max_k, int max_page, int "
          "cores) -> ()",
          &qli);
}
} // namespace dsv41
