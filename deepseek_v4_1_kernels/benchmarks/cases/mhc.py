"""mHC combine/post with independent FP64 equations."""

from __future__ import annotations

from ..workload import Stage, Task, Variant, Workload


def create(case):
    import torch
    from deepseek_v4_1_kernels.ops.mhc import MHC
    from deepseek_v4_1_kernels.tests.references.mhc import combine_reference, post_reference

    rows, branches, width = case["rows"], case["branches"], case["width"]
    residual_cpu = torch.randn(rows, branches, width).bfloat16()
    residual = residual_cpu.npu()
    operator = MHC()
    stage_name = case.get("stage", "combine")
    if stage_name == "combine":
        pre_cpu, weight_cpu = torch.rand(rows, branches), torch.randn(width)
        pre, weight = pre_cpu.npu(), weight_cpu.npu()
        out = torch.empty(rows, width, dtype=torch.bfloat16, device="npu")
        invoke = lambda: operator.combine(residual, pre, weight, out=out)
        expected = combine_reference(residual_cpu, pre_cpu, weight_cpu)
        buffers, task = (residual, pre, weight, out), "*mhc_combine*"
    elif stage_name == "collapse":
        pre_cpu = torch.rand(rows, branches)
        pre = pre_cpu.npu()
        out = torch.empty(rows, width, dtype=torch.bfloat16, device="npu")
        invoke = lambda: operator.collapse(residual, pre, out=out)
        expected = torch.einsum("mb,mbh->mh", pre_cpu.double(), residual_cpu.double()).bfloat16()
        buffers, task = (residual, pre, out), "*mhc_collapse*"
    elif stage_name == "mean":
        packed = torch.full((rows, 3 * width), 17, dtype=torch.bfloat16, device="npu")
        out = packed[:, width:2 * width]
        invoke = lambda: operator.mean_packed(residual, packed, 1)
        expected = residual_cpu.double().mean(1).bfloat16()
        buffers, task = (residual, packed), "*mhc_mean*"
    elif stage_name in ("post", "post_combine"):
        x_cpu, post_cpu, comb_cpu = torch.randn(rows, width).bfloat16(), torch.rand(rows, branches), torch.rand(rows, branches, branches)
        x, post, comb = x_cpu.npu(), post_cpu.npu(), comb_cpu.npu()
        out = torch.empty_like(residual)
        expected = post_reference(x_cpu, residual_cpu, post_cpu, comb_cpu)
        if stage_name == "post":
            invoke = lambda: operator.post(x, residual, post, comb, out=out)
            buffers, task = (x, residual, post, comb, out), "*mhc_post*"
        else:
            updated = out
            pre_cpu, weight_cpu = torch.rand(rows, branches), torch.randn(width)
            pre, weight = pre_cpu.npu(), weight_cpu.npu()
            out = torch.empty(rows, width, dtype=torch.bfloat16, device="npu")
            invoke = lambda: operator.post_combine(x, residual, pre, post, comb, weight,
                                                   updated=updated, out=out)
            updated_expected = expected
            expected = combine_reference(updated_expected, pre_cpu, weight_cpu)
            buffers, task = (x, residual, pre, post, comb, weight, updated, out), "*mhc_post*"
    else:
        raise ValueError("unsupported mHC state stage")

    def validate():
        torch.testing.assert_close(out.cpu().float(), expected.float(), rtol=0.015, atol=0.01)
        if stage_name == "mean":
            assert bool((packed[:, :width].cpu() == 17).all())
            assert bool((packed[:, 2*width:].cpu() == 17).all())
        elif stage_name == "post_combine":
            torch.testing.assert_close(updated.cpu().float(), updated_expected.float(),
                                       rtol=0.015, atol=0.01)

    if hasattr(operator.combine_kernel, "artifact_path"):
        entry = getattr(operator, {"combine": "combine_kernel", "collapse": "collapse_kernel",
                    "mean": "mean_kernel", "post": "post_kernel",
                    "post_combine": "post_combine_kernel"}[stage_name])
        task = "*" + entry.name + "*"
    return Workload((Variant("native", (Stage(stage_name, invoke, (Task(task),)),), validate, buffers),))


def projection_stats(case):
    """Projection and statistics are independently measured, with FP64 equations."""
    import torch
    from deepseek_v4_1_kernels.ops.mhc import MHC
    from deepseek_v4_1_kernels.tests.references.mhc import stats_reference, check_coeff

    rows, branches, width = case["rows"], case["branches"], case["width"]
    stage_name = case["stage"]
    residual_cpu = torch.randn(rows, branches, width).bfloat16()
    fn_cpu = torch.randn(branches * (branches + 2), branches * width) * 0.007
    scale_cpu, base_cpu = torch.randn(3), torch.randn(branches * (branches + 2))
    residual, fn, scale, base = (v.npu() for v in (residual_cpu, fn_cpu, scale_cpu, base_cpu))
    operator = MHC()
    projection, triplet, squares = operator.workspace(residual)
    af = hasattr(operator.project_kernel, "artifact_path")
    tile_rows = operator.project_geometry(rows)[0] if af else operator.geometry(residual)[0]
    vector = rows <= 8  # One32B FP32 block, matching the current project dispatch contract.
    rings = (None, None) if af or vector else operator._ring(residual)

    def project():
        if af:
            operator._project(residual, fn, projection, squares)
        else:
            operator.native.mhc_project(residual, fn, projection, squares, *rings, tile_rows, vector)

    project()  # Supplies the standalone stats fixture, outside every task boundary.
    buffers = (residual, fn, scale, base, projection, squares, *triplet,
               *(v for v in rings if v is not None))
    if stage_name == "project":
        flat = residual_cpu.double().flatten(1)
        expected_projection = flat @ fn_cpu.double().T
        expected_squares = flat.square().sum(-1)
        invoke = project
        tasks = (Task("*mhc_project_small*"),) if vector else (Task("*mhc_project*", "MIX_AIC"),)
        if af:
            entry = operator.vector_project_kernel if vector else operator.project_kernel
            tasks = (Task("*" + entry.name + "*", "AI_VECTOR_CORE" if vector else "MIX_AIC"),)

        def validate():
            actual = projection.cpu().double().sum(0)[:rows, :expected_projection.shape[1]]
            torch.testing.assert_close(actual, expected_projection, rtol=5e-5, atol=5e-5)
            torch.testing.assert_close(squares.cpu().double().sum(0)[:rows], expected_squares,
                                       rtol=3e-6, atol=1e-5)

    elif stage_name == "stats":
        invoke = lambda: operator.native.mhc_stats(projection, squares, scale, base, *triplet,
                                                   width, operator.rms_eps)
        expected = stats_reference(residual_cpu, fn_cpu, scale_cpu, base_cpu)
        tasks = (Task("*mhc_stats*"),)
        if af:
            entry = operator.batched_stats_kernel if rows >= 128 else operator.stats_kernel
            invoke = entry.bind(Projection=projection, SquareSum=squares, Scale=scale, Base=base,
                                Pre=triplet.pre, Post=triplet.post, Comb=triplet.comb)
            tasks = (Task("*" + entry.name + "*"),)

        def validate():
            check_coeff(triplet, expected)

    elif stage_name == "stats_post":
        from deepseek_v4_1_kernels.tests.references.mhc import post_reference
        x_cpu = torch.randn(rows, width).bfloat16()
        x = x_cpu.npu()
        out = torch.empty_like(residual)
        expected = stats_reference(residual_cpu, fn_cpu, scale_cpu, base_cpu)
        updated_expected = post_reference(x_cpu, residual_cpu, expected.post, expected.comb)
        invoke = lambda: operator.native.mhc_stats_post(projection, squares, scale, base,
            *triplet, operator.rms_eps, x, residual, out)
        tasks = (Task("*mhc_stats*"),)
        if af:
            entry = operator.stats_post_kernel
            invoke = entry.bind(Projection=projection, SquareSum=squares, Scale=scale, Base=base,
                                X=x, Residual=residual, Pre=triplet.pre, Post=triplet.post,
                                Comb=triplet.comb, Out=out)
            tasks = (Task("*" + entry.name + "*"),)
        buffers = (*buffers, x, out)

        def validate():
            check_coeff(triplet, expected)
            torch.testing.assert_close(out.cpu().float(), updated_expected.float(),
                                       rtol=0.015, atol=0.01)
    else:
        raise ValueError("unsupported mHC projection/statistics stage")
    invoke()
    return Workload((Variant("native", (Stage(stage_name, invoke, tasks),), validate, buffers),),
                    ledger=dict(reference="FP64 projection/square sum and independent Sinkhorn equations"))
