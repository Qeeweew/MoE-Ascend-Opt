#include "torch.h"
#include <climits>
#include <grouped_gemm_metadata/grouped_gemm_metadata.h>
#include <common/grouped_metadata.h>

namespace native_host {
namespace {
void grouped_gemm_metadata(const at::Tensor &ends, const at::Tensor &metadata, int64_t capacity) {
    TORCH_CHECK(ends.device().type() == c10::DeviceType::PrivateUse1 &&
                    ends.scalar_type() == at::kInt && ends.dim() == 1 && ends.is_contiguous() &&
                    ends.numel() > 0,
                "GroupList requires contiguous NPU int32 [E], E > 0");
    TORCH_CHECK(metadata.device() == ends.device() && metadata.scalar_type() == at::kInt &&
                    metadata.dim() == 1 && metadata.is_contiguous() &&
                    metadata.numel() == grouped_metadata::kWords * (ends.numel() + 1) &&
                    capacity >= 0 && capacity <= INT32_MAX && ends.numel() <= INT32_MAX,
                "metadata requires disjoint NPU int32 [4*(E+1)], 0 <= capacity <= INT32_MAX");
    const auto eb = reinterpret_cast<uintptr_t>(ends.data_ptr());
    const auto mb = reinterpret_cast<uintptr_t>(metadata.data_ptr());
    TORCH_CHECK(eb + ends.nbytes() <= mb || mb + metadata.nbytes() <= eb,
                "metadata must not overlap GroupList");
    c10_npu::NPUGuard guard(ends.device());
    auto stream = c10_npu::getCurrentNPUStream(ends.get_device());
    record(ends, stream);
    record(metadata, stream);
    dsv41_grouped_gemm_metadata_launch(stream.stream(true), ends.data_ptr<int32_t>(),
                                       metadata.data_ptr<int32_t>(), ends.numel(), capacity);
}
} // namespace
TORCH_LIBRARY_FRAGMENT(dsv41, m) {
    m.def("grouped_gemm_metadata(Tensor ends, Tensor(a!) metadata, int capacity) -> ()",
          &grouped_gemm_metadata);
}
} // namespace native_host
