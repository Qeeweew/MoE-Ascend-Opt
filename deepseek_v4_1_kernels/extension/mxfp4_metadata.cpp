#include "common.h"
#include "mxfp4_metadata.h"

namespace dsv41 {
namespace {
void mxfp4_metadata(const at::Tensor &ends, const at::Tensor &metadata, int64_t capacity) {
    TORCH_CHECK(ends.device().type() == c10::DeviceType::PrivateUse1 &&
                    ends.scalar_type() == at::kLong && ends.dim() == 1 &&
                    ends.is_contiguous() && ends.numel() > 0,
                "GroupList requires contiguous NPU int64 [E], E > 0");
    TORCH_CHECK(metadata.device() == ends.device() && metadata.scalar_type() == at::kLong &&
                    metadata.dim() == 1 && metadata.is_contiguous() &&
                    metadata.numel() == 4 * (ends.numel() + 1) && capacity >= 0,
                "metadata requires disjoint NPU int64 [4*(E+1)], capacity >= 0");
    const auto eb = reinterpret_cast<uintptr_t>(ends.data_ptr());
    const auto mb = reinterpret_cast<uintptr_t>(metadata.data_ptr());
    TORCH_CHECK(eb + ends.nbytes() <= mb || mb + metadata.nbytes() <= eb,
                "metadata must not overlap GroupList");
    c10_npu::NPUGuard guard(ends.device());
    auto stream = c10_npu::getCurrentNPUStream(ends.get_device());
    record(ends, stream);
    record(metadata, stream);
    dsv41_mxfp4_metadata_launch(stream.stream(true), ends.data_ptr<int64_t>(),
                               metadata.data_ptr<int64_t>(), ends.numel(), capacity);
}
} // namespace
void register_mxfp4_metadata(torch::Library &m) {
    m.def("mxfp4_metadata(Tensor ends, Tensor(a!) metadata, int capacity) -> ()",
          &mxfp4_metadata);
}
} // namespace dsv41
