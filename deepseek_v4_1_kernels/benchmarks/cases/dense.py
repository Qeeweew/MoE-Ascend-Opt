"""Prepared projection and W8A8 stages with independent CPU references."""

from __future__ import annotations

from ..workload import Stage, Task, Variant, Workload


def projection(case):
    import torch
    from deepseek_v4_1_kernels.ops.projection import DenseProjection, WoAProjection

    rows, k, n = case["rows"], case["k"], case["n"]
    groups = case.get("groups", 1)
    grouped = case.get("grouped", False)
    dtype = torch.float32 if case.get("output_dtype", "bf16") == "f32" else torch.bfloat16
    if grouped and dtype != torch.bfloat16:
        raise ValueError("grouped projection requires BF16 output")
    selected = case.get("reference_rows", list(range(rows)))
    if not selected or any(type(row) is not int or not 0 <= row < rows for row in selected):
        raise ValueError("reference_rows must name valid output rows")
    x_cpu = (torch.randn((rows, groups, k) if grouped else (rows, k)) * 0.125).bfloat16()
    weight_cpu = (torch.randn((groups, n, k) if grouped else (1, k, n)) * 0.125).bfloat16()
    if grouped:
        operator = WoAProjection(k=k, groups=groups, rank=n)
        expected = torch.einsum("mgk,gnk->mgn", x_cpu[selected].double(), weight_cpu.double()).to(dtype)
    else:
        if groups != 1:
            raise ValueError("dense projection has one weight matrix")
        operator = DenseProjection(k=k, columns=n, out_dtype=case.get("output_dtype", "bf16"))
        expected = (x_cpu[selected].double() @ weight_cpu[0].double()).to(dtype)
    x, weight = x_cpu.npu(), weight_cpu.npu()
    out = torch.empty((rows, groups, n) if grouped else (rows, n), dtype=dtype, device="npu")
    invoke = operator.bind(x, weight, out=out)

    def validate():
        actual = out.cpu()
        if not bool(torch.isfinite(actual).all()):
            raise AssertionError("projection output contains nonfinite values")
        torch.testing.assert_close(actual[selected].float(), expected.float(), rtol=0.015, atol=0.003)

    kernel = getattr(operator, "kernel", None)
    task = "*" + kernel.name + "*" if hasattr(kernel, "artifact_path") else "*projection_kernel*"
    stage = Stage("projection", invoke, (Task(task, "AI_CORE"),))
    return Workload((Variant("native", (stage,), validate, (x, weight, out)),),
                    ledger=dict(useful_flops=2 * rows * groups * k * n,
                                independent_reference_rows=selected, reference="CPU FP64 dot rounded to output dtype"))


def w8a8(case):
    import torch
    import torch_npu
    from deepseek_v4_1_kernels.ops import w8a8 as implementation
    from deepseek_v4_1_kernels.tests.references.w8a8 import grouped_reference, quantize_group

    rows, k, n = case["rows"], case["k"], case["n"]
    batches, group = case.get("batches", 1), case.get("group_size", 256)
    layout = case.get("layout", "linear")
    x_cpu = (torch.randn(rows, batches, k) * 0.125).bfloat16()
    weight_cpu = torch.randint(-8, 8, (batches * n, k), dtype=torch.int8)
    scales_cpu = (torch.rand(k // group, batches * n) * 0.01 + 0.01).half()
    batched = batches > 1
    x = (x_cpu if batched else x_cpu[:, 0]).contiguous().npu()
    weight, scales = weight_cpu.npu(), scales_cpu.npu()
    if layout == "NZ":
        # CANN exposes this startup option as a setter. Prepare an actual
        # NZ allocation before binding; no policy changes occur in hot calls.
        torch.npu.config.allow_internal_format = True
        weight = torch_npu.npu_format_cast(weight, 29)
        if torch_npu.get_npu_format(weight) != 29:
            raise RuntimeError("NZ benchmark fixture did not produce physical NZ weights")
    elif layout != "linear":
        raise ValueError("W8A8 weight layout must be linear or NZ")
    operator = implementation.W8A8Group(group_size=group, weight_layout=layout)
    invoke = operator.bind(x, weight, scales)
    q_cpu, scale_cpu = quantize_group(x_cpu.reshape(rows * batches, k), group)
    q_cpu = q_cpu.view(rows, batches, k).permute(1, 0, 2).contiguous()
    scale_cpu = scale_cpu.view(k // group, rows, batches).permute(2, 0, 1).contiguous()
    selected = case.get("reference_rows", list(range(rows)))
    if not selected or any(type(row) is not int or not 0 <= row < rows for row in selected):
        raise ValueError("reference_rows must name valid output rows")
    expected = torch.stack([
        grouped_reference(q_cpu[b, selected], weight_cpu[b*n:(b+1)*n], scale_cpu[b][:, selected],
                          scales_cpu[:, b*n:(b+1)*n], fix_partial=True,
                          fp16_coefficient=True, group_size=group)
        for b in range(batches)
    ], dim=1)
    references = [(q_cpu, scale_cpu, expected)]
    input_bank = [x.clone()]
    active = [0]
    if case.get("changed_input", False):
        changed_cpu = (torch.randn(rows, batches, k) * 0.125).bfloat16()
        changed_q, changed_scale = quantize_group(changed_cpu.reshape(rows * batches, k), group)
        changed_q = changed_q.view(rows, batches, k).permute(1, 0, 2).contiguous()
        changed_scale = changed_scale.view(k // group, rows, batches).permute(2, 0, 1).contiguous()
        changed_expected = torch.stack([
            grouped_reference(changed_q[b, selected], weight_cpu[b*n:(b+1)*n],
                              changed_scale[b][:, selected], scales_cpu[:, b*n:(b+1)*n],
                              fix_partial=True, fp16_coefficient=True, group_size=group)
            for b in range(batches)
        ], dim=1)
        references.append((changed_q, changed_scale, changed_expected))
        input_bank.append((changed_cpu if batched else changed_cpu[:, 0]).contiguous().npu())

    def restore():
        active[0] = (active[0] + 1) % len(input_bank)
        x.copy_(input_bank[active[0]])

    def validate():
        q_cpu, scale_cpu, expected = references[active[0]]
        torch.testing.assert_close(invoke.quantized_input.cpu(), q_cpu if batched else q_cpu[0], rtol=0, atol=0)
        torch.testing.assert_close(invoke.input_scales.cpu(), scale_cpu if batched else scale_cpu[0], rtol=0, atol=0)
        actual = invoke.output.cpu()
        if not bool(torch.isfinite(actual).all()):
            raise AssertionError("W8A8 output contains nonfinite values")
        torch.testing.assert_close(actual[selected].float(), (expected if batched else expected[:, 0]).float(), rtol=0.015, atol=0.005)

    af = hasattr(operator.quantize, "artifact_path")
    stages = (Stage("quantize", invoke.quantize, (Task("*quantize_bf16*" if af else "*w8a8_quantize_kernel*"),)),
              Stage("gemm", invoke.gemm, (Task("*w8a8_batched*" if af and batched else
                    "*w8a8_group*" if af else "*w8a8*kernel*", "MIX_AIC"),)))
    buffers = (x, weight, scales, invoke.quantized_input, invoke.input_scales,
               invoke.output, *input_bank, *getattr(implementation, "_WORKSPACES", {}).values())
    return Workload((Variant("native", stages, validate, buffers,
                             restore if len(input_bank) > 1 else None),),
                    ledger=dict(useful_integer_dot_ops=2 * rows * batches * k * n,
                                scale_group=group, independent_reference_rows=selected,
                                reference="full quantization; selected INT64 group dots, FP16 boundaries, FP64 sum"))
