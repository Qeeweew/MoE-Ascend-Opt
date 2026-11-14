"""Paired FP16/BF16 W8A16 calls with equal activation values and shared weights."""

from ..workload import Stage, Task, Variant, Workload
from .w8a16 import _paired_suite


def create(case):
    import torch
    import torch_npu  # noqa: F401
    from deepseek_v4_1_kernels.ops.w8a16 import W8A16, repack_weight
    from deepseek_v4_1_kernels.tests.references.w8a16 import reference

    m, k, n = case["rows"], case["k"], case["n"]
    batches = case.get("batches", 1)
    if m < 1:
        raise ValueError("positive rows required")
    shape = (m, batches, k) if batches > 1 else (m, k)
    selected = list(range(m)) if m <= 64 else sorted({0, m // 2, m - 1})
    # Values lie on both dtype grids. FP16 rounding also handles the rare
    # random value below FP16's normal range before the equality check.
    common = tuple((torch.randn(shape) * 0.125).bfloat16().half() for _ in range(2))
    for source in common:
        if not torch.equal(source.float(), source.bfloat16().float()):
            raise AssertionError("paired activation values differ across dtypes")
    weight = torch.randint(-128, 128, (batches * n, k), dtype=torch.int8)
    scales = (torch.rand(k // 256, batches * n) * 0.001 + 0.0001).half()
    packed, factors = repack_weight(weight.npu(), scales.npu())
    activation = torch.empty(shape, device="npu", dtype=torch.bfloat16)

    def prepare_variant(name, dtype, workspace=None):
        sources = tuple(source.to(dtype).npu() for source in common)
        expected = tuple(reference(source.to(dtype)[selected], weight, scales) for source in common)
        call = W8A16().bind(activation.view(dtype), packed, factors, workspace=workspace)
        active = [0]

        def restore():
            active[0] = (active[0] + 1) % len(sources)
            call.input.copy_(sources[active[0]])

        def validate():
            actual = call.output.cpu()
            if not bool(torch.isfinite(actual).all()):
                raise AssertionError(f"nonfinite {name} output")
            torch.testing.assert_close(actual[selected].float(), expected[active[0]].float(),
                                       rtol=0.008, atol=0.002)

        buffers = (call.input, packed, factors, call.output, call.workspace, *sources)
        variant = Variant(name, (Stage("linear", call, (Task("*w8a16_kernel*", "MIX_AIC"),)),),
                          validate, buffers, restore)
        return variant, call

    bf16, bf16_call = prepare_variant("bf16", torch.bfloat16)
    fp16, fp16_call = prepare_variant("fp16", torch.float16, bf16_call.workspace.view(torch.float16))
    if bf16_call.plan != fp16_call.plan:
        raise AssertionError("dtype comparison must use the same tile plan")
    if bf16_call.input.data_ptr() != fp16_call.input.data_ptr():
        raise AssertionError("dtype comparison must share the activation allocation")
    if bf16_call.workspace.data_ptr() != fp16_call.workspace.data_ptr():
        raise AssertionError("dtype comparison must share the workspace allocation")
    return Workload((bf16, fp16), ledger=dict(
        useful_flops=2 * m * batches * k * n,
        issued_flops=2 * ((m + 15) // 16 * 16) * batches * k * n,
        compressed_weight_bytes=batches * k * n,
        raw_scale_bytes=batches * k // 256 * n * 2,
        bf16_plan=list(bf16_call.plan), fp16_plan=list(fp16_call.plan),
        workspace_bytes=bf16_call.workspace.numel() * bf16_call.workspace.element_size(),
        equal_activation_values=True, shared_activation_weight_scale_workspace=True,
        separate_outputs=True, independent_reference_rows=selected,
        reference="same INT8/FP16 scale; FP16 product then each dtype boundary; independent FP64 dot",
        cache_policy="resident pair; shared input/weight/scale/workspace addresses; alternating AB/BA"))


def suite(case):
    return _paired_suite([(entry["name"], create(entry["case"])) for entry in case["cases"]])
