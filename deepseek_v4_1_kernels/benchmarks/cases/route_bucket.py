"""Explicit ABI19/21 adapter for matched global and EP planning captures."""

from ..workload import Stage, Task, Variant, Workload


def create(case):
    from deepseek_v4_1_kernels.runtime.native import load_library

    abi = load_library().abi()
    if abi not in (19, 21):
        raise ValueError("routing comparison requires frozen ABI19 or unified ABI21")
    if "cases" not in case:
        return _case(case, abi)
    members = [(entry["name"], _case(entry["case"], abi)) for entry in case["cases"]]
    selected = [(name, work.variants[0]) for name, work in members]

    def validate():
        for name, variant in selected:
            try:
                variant.validate()
            except Exception as error:
                error.add_note(f"routing panel member {name}")
                raise

    stages = tuple(
        Stage(f"{name}/{stage.name}", stage.invoke, stage.tasks)
        for name, variant in selected
        for stage in variant.stages
    )
    buffers = tuple(buffer for _, variant in selected for buffer in variant.buffers)
    return Workload(
        (Variant("native", stages, validate, buffers),),
        ledger={name: work.ledger for name, work in members},
    )


def _case(case, abi):
    import torch
    from deepseek_v4_1_kernels.ops.router import Router
    from deepseek_v4_1_kernels.tests.references.route_bucket import compare, reference
    from deepseek_v4_1_kernels.tests.references.router import (
        reference as topk_reference,
    )

    rows, experts = case["rows"], case["experts"]
    first, local_experts = case["first"], case["local_experts"]
    host, bias_cpu = torch.randn(rows, experts), torch.randn(experts) * 0.2
    pattern = case.get("pattern", "uniform")
    if pattern == "owned":
        bias_cpu.fill_(-100)
        bias_cpu[first : first + local_experts] = 100
    elif pattern not in ("uniform", "holes", "empty"):
        raise ValueError("unsupported route pattern")
    logits, bias = host.npu(), bias_cpu.npu()
    kwargs = {}
    counts = None
    if "dp_stride" in case:
        stride = case["dp_stride"]
        counts = torch.full((rows // stride,), stride, dtype=torch.int32)
        if pattern == "holes":
            counts[::2] = 0
            counts[-1] = max(0, stride - 1)
        elif pattern == "empty":
            counts.zero_()
        kwargs = dict(dp_stride=stride, dp_counts=counts.npu())
    elif pattern == "empty":
        kwargs = dict(valid_rows=torch.zeros(1, dtype=torch.int32, device="npu"))
    router = Router()
    if abi == 19:
        # Historical implementation is loaded only with --implementation-root;
        # production code has no legacy branch or old device entry.
        workspace = router.workspace(logits)
        global_plan = router.grouped(logits, bias, workspace=workspace, **kwargs)
        topk = router.bind(
            logits,
            bias,
            plan=True,
            grouped=True,
            workspace=workspace,
            ids_out=global_plan.ids,
            weights_out=global_plan.weights,
            counts_out=global_plan.counts,
            offsets_out=global_plan.offsets,
            order_out=global_plan.order,
            metadata_out=global_plan.metadata,
            **kwargs,
        )
        tasks = (Task("*router_kernel*"),) + (
            () if rows <= 8 else (Task("*route_fragments*"), Task("*route_compact*"))
        )
        partition = None
        if first or local_experts != experts:
            from deepseek_v4_1_kernels.ops.moe_routes import MoERoutes

            routes = MoERoutes()
            out = routes.partition(global_plan, first, local_experts)
            partition = routes.bind_partition(
                global_plan, first, local_experts, out=out
            )
            tasks += (Task("*route_partition*"),)
        else:
            out = global_plan

        def invoke():
            topk()
            if partition is not None:
                partition()

        buffers = (logits, bias, *workspace, *global_plan, *out)
    else:
        workspace = router.workspace(logits, experts=local_experts)
        out = router.route(
            logits,
            bias,
            workspace=workspace,
            first=first,
            experts=local_experts,
            **kwargs,
        )
        invoke = router.bind(
            logits,
            bias,
            plan=True,
            workspace=workspace,
            first=first,
            experts=local_experts,
            ids_out=out.ids,
            weights_out=out.weights,
            counts_out=out.counts,
            offsets_out=out.offsets,
            order_out=out.order,
            metadata_out=out.metadata,
            **kwargs,
        )
        tasks = (
            Task("*router_kernel*"),
            Task("*route_bucket*", kind="MIX_AIV"),
        )
        buffers = (logits, bias, *workspace, *out)
    expected_ids, expected_weights = topk_reference(host, bias_cpu)
    if counts is not None:
        live = torch.arange(rows) % stride < counts.repeat_interleave(stride)
        expected_ids[~live] = -1
        expected_weights[~live] = 0
    elif pattern == "empty":
        expected_ids.fill_(-1)
        expected_weights.zero_()
    expected = reference(expected_ids, first, local_experts)
    if abi == 19:
        # Historical payloads were INT64; conversion stays in the CPU oracle.
        expected = tuple(value.to(actual.dtype) for value, actual in zip(
            expected, (out.ids, out.counts, out.offsets, out.order, out.metadata)
        ))

    def validate():
        compare(out, expected)
        torch.testing.assert_close(
            out.weights.cpu(), expected_weights, rtol=3e-6, atol=2e-7
        )

    buffers += tuple(
        value for value in kwargs.values() if isinstance(value, torch.Tensor)
    )
    return Workload(
        (Variant("native", (Stage("planning", invoke, tasks),), validate, buffers),),
        ledger=dict(
            rows=rows,
            experts=experts,
            local_experts=local_experts,
            local_routes=len(expected[3]),
            pattern=pattern,
            weights="global TopK normalization; no local renormalization",
        ),
    )
