"""Resident native GMM, with the production compressed-scale layout."""

from __future__ import annotations

from ..workload import Stage, Task, Variant, Workload

# FP16 MMAD row fractal on arch2201, independent of the allocated BM capacity.
_MMAD_ROWS = 16


def create(case):
    import numpy as np
    import torch
    from deepseek_v4_1_kernels.ops.quant_grouped_gemm import NativeGroupedGemm
    from deepseek_v4_1_kernels.tests.support.quant_weights import matched_weights

    k, n = case["k"], case["n"]
    counts = case["counts"]
    if not counts or any(type(count) is not int or count < 0 for count in counts):
        raise ValueError("counts must be nonnegative integers")
    rows = sum(counts)
    if rows == 0:
        raise ValueError("a kernel-time workload requires nonzero device work")
    encoding = case["format"]
    operator = NativeGroupedGemm(
        k, n, experts=len(counts), weight_format=encoding, block_m=case.get("bm", 0)
    )
    codes_cpu, scales_cpu, weights = matched_weights(
        n, k, operator.params["PANEL_K"], operator.params["PACK_N"]
    )
    if encoding == "mxfp4":
        # Production scale bytes: FP16 high byte, tagged subnormals, N-interleaved.
        tagged = np.where(scales_cpu < 2**-14,
                          -scales_cpu.astype(np.float64) * 1024, scales_cpu).astype(np.float16)
        scales_cpu = ((tagged.view(np.uint16) >> 8).astype(np.uint8)
                      .reshape(-1, 2, 16).transpose(0, 2, 1).reshape(scales_cpu.shape).copy())
    codes = torch.from_numpy(codes_cpu).npu().expand(len(counts), -1).contiguous()
    scales = torch.from_numpy(scales_cpu).npu().expand(len(counts), -1).contiguous()
    entries = [sum(count > 0 for count in counts), rows, 0, 1]
    offset = 0
    reference_rows = set()
    for expert, count in enumerate(counts):
        if count:
            entries.extend([expert, offset, count, 0])
            reference_rows.update((offset, offset + count // 2, offset + count - 1))
        offset += count
    entries.extend([-1] * (4 * (len(counts) + 1) - len(entries)))
    routing = torch.tensor(entries, dtype=torch.int64).npu()
    source = (torch.randn(rows, k) * 0.125).half()
    x = source.npu()
    out = torch.empty(rows, n, dtype=torch.float16, device="npu")
    invoke = operator.bind(x, codes, scales, routing, out=out,
                           max_expert_rows=max(counts),
                           mean_expert_rows=rows / sum(count > 0 for count in counts))
    geometry = operator.geometry_for_counts(counts)
    selected = sorted(reference_rows)
    expected = (source.numpy()[selected].astype(np.float64)
                @ weights[encoding].astype(np.float64).T).astype(np.float16)

    def validate():
        actual = out.cpu().numpy()
        if not np.isfinite(actual).all():
            raise AssertionError("GMM output contains nonfinite values")
        np.testing.assert_allclose(actual[selected], expected, rtol=0.002, atol=0.002)

    stage = Stage("gemm", invoke, (Task("*quant_grouped_gemm*", "MIX_AIC"),))
    return Workload(
        (Variant("native", (stage,), validate,
                 (x, codes, scales, routing, out, invoke.workspace)),),
        ledger=dict(
            useful_flops=2 * rows * k * n,
            issued_cube_fp16_flops=2 * k * n * sum(
                (count + _MMAD_ROWS - 1) // _MMAD_ROWS * _MMAD_ROWS for count in counts),
            decoded_scale_multiply_elements=k * n * sum(
                (count + geometry["BM"] - 1) // geometry["BM"] for count in counts),
            geometry=geometry, encoding=encoding, independent_reference_rows=selected,
            validation="full output finite; selected rows use independent FP64 dots",
        ),
    )
