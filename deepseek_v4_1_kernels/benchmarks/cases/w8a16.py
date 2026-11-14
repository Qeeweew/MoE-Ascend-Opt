"""Paired W8A8+quantize / W8A16 using identical source activation and weights."""

from ..workload import Stage, Task, Variant, Workload


def create(case):
    import torch
    import torch_npu
    from deepseek_v4_1_kernels.ops.w8a16 import W8A16, repack_weight
    from deepseek_v4_1_kernels.ops.w8a8 import W8A8Group
    from deepseek_v4_1_kernels.tests.references.w8a16 import reference
    from deepseek_v4_1_kernels.tests.references.w8a8 import quantize_group, grouped_reference

    m, k, n = case["rows"], case["k"], case["n"]
    batches = case.get("batches", 1)
    dtype = {"bf16": torch.bfloat16, "f16": torch.float16}[case.get("dtype", "bf16")]
    selected = case.get("reference_rows", list(range(m)) if m <= 64 else sorted({0, m // 2, m - 1}))
    if m < 1 or not selected or any(type(r) is not int or not 0 <= r < m for r in selected):
        raise ValueError("positive rows and valid reference_rows required")
    x_cpu = (torch.randn(m, batches, k) * 0.125).to(dtype)
    weight_cpu = torch.randint(-128, 128, (batches * n, k), dtype=torch.int8)
    scale_cpu = (torch.rand(k // 256, batches * n) * 0.001 + 0.0001).half()
    logical_x = x_cpu if batches > 1 else x_cpu[:, 0].contiguous()
    x = logical_x.npu()
    raw_weight, raw_scale = weight_cpu.npu(), scale_cpu.npu()
    packed, factors = repack_weight(raw_weight, raw_scale)
    expected = reference(logical_x[selected], weight_cpu, scale_cpu)
    # Every shape uses the operator's default resource/occupancy policy.
    invoke = W8A16().bind(x, packed, factors)
    inputs = [x.clone()]
    references = [expected]
    active = [0]
    if case.get("changed_input", True):
        changed = (torch.randn(logical_x.shape) * 0.125).to(dtype)
        inputs.append(changed.npu())
        references.append(reference(changed[selected], weight_cpu, scale_cpu))

    restores = {}

    def restore_for(name):
        # Each variant advances independently. The collector calls both the
        # same number of times: adjacent AB/BA samples consume identical data.
        restores[name] = 0

        def restore():
            restores[name] += 1
            active[0] = restores[name] % len(inputs)
            x.copy_(inputs[active[0]])

        return restore

    def validate_w8a16():
        actual = invoke.output.cpu()
        if not bool(torch.isfinite(actual).all()):
            raise AssertionError("nonfinite W8A16 output")
        torch.testing.assert_close(actual[selected].float(), references[active[0]].float(),
                                   rtol=0.008, atol=0.002)

    buffers = (x, packed, factors, invoke.output, invoke.workspace, *inputs)
    tasks = (Task("*w8a16_kernel*", "MIX_AIC"),)
    variants = []
    implementation = case.get("implementation", "pair")
    baseline_layout = None
    if implementation in ("pair", "w8a8"):
        if dtype != torch.bfloat16:
            raise ValueError("production W8A8 baseline requires BF16 input")
        torch.npu.config.allow_internal_format = True
        # Startup repack for every shape, including independent weight batches.
        # The standalone comparison is independent of the model's ND view.
        baseline_layout = "NZ"
        baseline_weight = torch_npu.npu_format_cast(raw_weight, 29)
        folded = (scale_cpu * 128).half().npu()
        baseline = W8A8Group(group_size=256, weight_layout=baseline_layout).bind(x, baseline_weight, folded)
        quant_references = []
        for source in inputs:
            xc = source.cpu().reshape(m, batches, k)
            q, s = quantize_group(xc.reshape(m * batches, k), 256)
            q = q.reshape(m, batches, k).permute(1, 0, 2).contiguous()
            s = s.reshape(k // 256, m, batches).permute(2, 0, 1).contiguous()
            result = torch.stack([grouped_reference(q[b, selected], weight_cpu[b*n:(b+1)*n],
                s[b][:, selected], (scale_cpu * 128).half()[:, b*n:(b+1)*n], fix_partial=True,
                fp16_coefficient=True, group_size=256) for b in range(batches)], dim=1)
            quant_references.append((q if batches > 1 else q[0], s if batches > 1 else s[0],
                                     result if batches > 1 else result[:, 0]))

        def validate_w8a8():
            q, s, result = quant_references[active[0]]
            torch.testing.assert_close(baseline.quantized_input.cpu(), q, rtol=0, atol=0)
            torch.testing.assert_close(baseline.input_scales.cpu(), s, rtol=0, atol=0)
            actual = baseline.output.cpu()
            if not bool(torch.isfinite(actual).all()):
                raise AssertionError("nonfinite W8A8 output")
            torch.testing.assert_close(actual[selected].float(), result.float(), rtol=0.015, atol=0.005)

        variants.append(Variant("w8a8", (Stage("linear", baseline, (
            Task("*w8a8_quantize_kernel*"), Task("*w8a8*kernel*", "MIX_AIC"))),),
            validate_w8a8, (*buffers, baseline_weight, folded, baseline.output,
                             baseline.quantized_input, baseline.input_scales), restore_for("w8a8")))
    if implementation in ("pair", "w8a16"):
        variants.append(Variant("w8a16", (Stage("linear", invoke, tasks),),
                                validate_w8a16, buffers, restore_for("w8a16")))
    if not variants:
        raise ValueError("implementation must be pair, w8a8 or w8a16")
    return Workload(tuple(variants), ledger=dict(
        useful_flops=2 * m * batches * k * n,
        w8a16_issued_flops=2 * ((m + 15) // 16 * 16) * batches * k * n,
        compressed_weight_bytes=batches * k * n,
        raw_scale_bytes=batches * k // 256 * n * 2,
        w8a16_bridge_bytes_per_weight_read=4,
        independent_reference_rows=selected,
        reference="original NK INT8, raw FP16 scale/product, BF16 boundary, FP64 dot; W8A8 INT64 group oracle",
        w8a16_plan=list(invoke.plan),
        w8a16_workspace_bytes=invoke.workspace.numel() * invoke.workspace.element_size(),
        w8a8_weight_layout=baseline_layout,
        cache_policy="resident pair; alternating AB/BA; identical uncompressed source values"))


def suite(case):
    """Compose this component's explicit paired cases, without a new collector."""
    workloads = [(entry["name"], create(entry["case"])) for entry in case["cases"]]
    return _paired_suite(workloads)


def _paired_suite(workloads):
    names = tuple(v.name for v in workloads[0][1].variants)
    if any(tuple(v.name for v in work.variants) != names for _, work in workloads):
        raise ValueError("paired suite members must expose identical variant names")
    variants = []
    for index, name in enumerate(names):
        members = [(label, work.variants[index]) for label, work in workloads]

        def restore(members=members):
            for _, variant in members:
                if variant.restore: variant.restore()

        def validate(members=members):
            for label, variant in members:
                try: variant.validate()
                except Exception as error:
                    error.add_note(f"W8A16 comparison member: {label}/{variant.name}")
                    raise

        stages = tuple(Stage(f"{label}/{stage.name}", stage.invoke, stage.tasks)
                       for label, variant in members for stage in variant.stages)
        variants.append(Variant(name, stages, validate,
                                tuple(buffer for _, variant in members for buffer in variant.buffers), restore))
    return Workload(tuple(variants), ledger={label: work.ledger for label, work in workloads})
