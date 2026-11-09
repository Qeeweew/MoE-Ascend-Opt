"""AICPU metadata stage; producer and consumer transfers are excluded."""

from ..workload import Stage, Task, Variant, Workload


def create(case):
    import numpy as np
    import torch
    from deepseek_v4_1_kernels.runtime.native import load_library
    from deepseek_v4_1_kernels.tests.references.grouped_metadata import reference

    counts = case["counts"]
    if not counts or any(count < 0 for count in counts):
        raise ValueError("nonnegative expert counts required")
    ends_cpu = np.cumsum(counts, dtype=np.int64)
    capacity = case.get("capacity", int(ends_cpu[-1]))
    ends = torch.from_numpy(ends_cpu).npu()
    out = torch.empty(4 * (len(counts) + 1), dtype=torch.int64, device="npu")
    expected = reference(ends_cpu, capacity)
    valid_words = 4 * (int(expected[0]) + 1)
    operators = load_library()

    def validate():
        np.testing.assert_array_equal(out.cpu().numpy()[:valid_words], expected[:valid_words])

    stage = Stage("metadata", lambda: operators.grouped_gemm_metadata(ends, out, capacity),
                  (Task("*grouped_gemm_metadata_kernel*", "AI_CPU"),))
    return Workload((Variant("native", (stage,), validate, (ends, out)),))
