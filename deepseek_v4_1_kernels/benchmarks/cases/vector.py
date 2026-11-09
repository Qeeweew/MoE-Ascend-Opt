"""Independent resident fixtures for the small vector operators."""

from __future__ import annotations

from ..workload import Stage, Task, Variant, Workload


def ced(case):
    import torch
    from deepseek_v4_1_kernels.ops.ced import CED

    rows, width, window = case["rows"], case["width"], case["window"]
    if min(rows, width, window) < 1:
        raise ValueError("positive CED geometry required")
    stage = case["stage"]
    operator = CED()
    count = min(rows, window)
    cu = torch.tensor([0, rows], dtype=torch.int32).npu()
    metadata = operator.metadata(cu, window=window, capacity=count)
    source_cpu = torch.randn(rows, width).bfloat16()
    source = source_cpu.npu()
    tail = source_cpu[-count:].npu()
    if stage == "metadata":
        invoke = lambda: operator.metadata(cu, window=window, capacity=count, out=metadata)
        tasks = (Task("*ced_metadata_kernel*"),)

        def validate():
            expected = (torch.arange(rows - count, rows, dtype=torch.int32),
                        torch.tensor([0, count], dtype=torch.int32),
                        torch.zeros(count, dtype=torch.int32),
                        torch.tensor([count], dtype=torch.int32))
            for actual, reference in zip(metadata, expected):
                torch.testing.assert_close(actual.cpu(), reference, rtol=0, atol=0)
    elif stage == "gather":
        invoke = lambda: operator.gather(source, metadata.row_map, out=tail)
        tasks = (Task("*ced_copy_kernel*"),)

        def validate():
            torch.testing.assert_close(tail.cpu(), source_cpu[-count:], rtol=0, atol=0)
    elif stage == "scatter":
        # A real initialized update, distinct from the destination's old tail.
        tail_cpu = -source_cpu[-count:]
        tail.copy_(tail_cpu)
        expected = source_cpu.clone()
        expected[-count:] = tail_cpu
        invoke = lambda: operator.scatter(tail, metadata.row_map, source)
        tasks = (Task("*ced_copy_kernel*"),)

        def validate():
            torch.testing.assert_close(source.cpu(), expected, rtol=0, atol=0)
    else:
        raise ValueError("CED stage must be metadata, gather or scatter")
    return Workload((Variant("native", (Stage(stage, invoke, tasks),), validate,
                             (cu, *metadata, source, tail)),),
                    ledger=dict(logical_copy_payload_bytes=2 * count * width * source.element_size()
                                if stage != "metadata" else None))


def fp8_weight(case):
    import torch
    from deepseek_v4_1_kernels.ops.fp8_weight import FP8Weight
    from deepseek_v4_1_kernels.tests.references.fp8_weight import reference

    rows, width = case["rows"], case["width"]
    codes_cpu = torch.randint(0, 120, (rows, width), dtype=torch.uint8)
    scales_cpu = torch.full(((rows + 31) // 32, (width + 31) // 32), 127, dtype=torch.uint8)
    codes, scales = codes_cpu.npu(), scales_cpu.npu()
    out = torch.empty(rows, width, dtype=torch.bfloat16, device="npu")
    operator = FP8Weight()
    expected = reference(codes_cpu, scales_cpu)

    def validate():
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)

    stage = Stage("decode", lambda: operator.convert(codes, scales, out=out),
                  (Task("*fp8_weight_kernel*"),))
    return Workload((Variant("native", (stage,), validate,
                             (codes, scales, out, operator.lut, operator.groups)),),
                    ledger=dict(logical_tensor_bytes=3 * rows * width + scales.numel()))


def dspark_schedule(case):
    from types import SimpleNamespace
    import torch
    from deepseek_v4_1_kernels.ops.dspark_schedule import DSparkSchedule
    from deepseek_v4_1_kernels.tests.references.dspark import ranking_oracle

    rows, gamma, budget = case["rows"], case["gamma"], case["budget"]
    confidence_cpu = torch.rand(rows, gamma)
    # FP32 sequential multiplication, without Torch Cumprod's alternative order.
    survival_cpu = torch.empty_like(confidence_cpu)
    running = torch.ones(rows)
    for column in range(gamma):
        running = running * confidence_cpu[:, column]
        survival_cpu[:, column] = running
    minimum, maximum = case.get("minimum", 1), case.get("maximum", gamma + 1)
    eps = case.get("survival_eps", 1e-6)
    cfg = SimpleNamespace(min_verify_len=minimum, survival_eps=eps,
                          resolved_max_verify_len=lambda: maximum)
    expected = ranking_oracle(survival_cpu, budget, cfg)
    confidence = confidence_cpu.npu()
    operator = DSparkSchedule()
    survival = torch.empty(operator.workspace_shape(rows, gamma, maximum), device="npu")
    out = torch.empty(rows, dtype=torch.int32, device="npu")

    def invoke():
        operator(confidence, budget, min_verify_len=minimum, max_verify_len=maximum,
                 survival_eps=eps, survival=survival, out=out)

    def validate():
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)

    tasks = (Task("*dspark_prepare_kernel*"), Task("*dspark_finish_kernel*"))
    return Workload((Variant("native", (Stage("schedule", invoke, tasks),), validate,
                             (confidence, survival, out)),))


def elementwise(case):
    import torch
    from deepseek_v4_1_kernels.ops.elementwise import RMSNorm, ClippedSwiGLU, PackedClippedSwiGLU

    rows, width, operation = case["rows"], case["width"], case["stage"]
    dtype = {"bf16": torch.bfloat16, "f16": torch.float16}[case.get("dtype", "bf16")]
    x_cpu = torch.randn(rows, width).to(dtype)
    x = x_cpu.npu()
    out = torch.empty_like(x)
    if operation == "rms_norm":
        if dtype != torch.bfloat16:
            raise ValueError("native RMSNorm requires BF16")
        weight_cpu = torch.randn(width).bfloat16()
        weight = weight_cpu.npu()
        epsilon = case.get("epsilon", 1e-20)
        operator = RMSNorm(dimension=width, epsilon=epsilon)
        invoke = operator.bind(x, weight, out=out)
        expected = (x_cpu.float() * torch.rsqrt(x_cpu.float().square().mean(-1, keepdim=True)
                                               + epsilon) * weight_cpu.float()).to(dtype)
        buffers, kernel = (x, weight, out), "*rms_norm_kernel*"
    elif operation in ("swiglu", "packed_swiglu"):
        up_cpu = torch.randn(rows, width).to(dtype)
        limit = case.get("limit", 10.0)
        if operation == "packed_swiglu":
            packed = torch.cat((x_cpu, up_cpu), dim=1).npu()
            operator = PackedClippedSwiGLU(dimension=width, limit=limit, dtype=case.get("dtype", "bf16"))
            invoke = operator.bind(packed, out=out)
            buffers = (packed, out)
        else:
            up = up_cpu.npu()
            operator = ClippedSwiGLU(dimension=width, limit=limit, dtype=case.get("dtype", "bf16"))
            invoke = operator.bind(x, up, out=out)
            buffers = (x, up, out)
        gate = x_cpu.float().clamp_max(limit)
        expected = (gate * torch.sigmoid(gate) * up_cpu.float().clamp(-limit, limit)).to(dtype)
        kernel = "*swiglu_kernel*"
    else:
        raise ValueError("elementwise stage must be rms_norm, swiglu or packed_swiglu")

    def validate():
        torch.testing.assert_close(out.cpu(), expected, rtol=0.01, atol=0.01)

    if hasattr(getattr(operator, "kernel", None), "artifact_path"):
        entry = getattr(operator, "large", None) or operator.kernel
        kernel = "*" + entry.name + "*"
    return Workload((Variant("native", (Stage(operation, invoke, (Task(kernel),)),), validate, buffers),))
