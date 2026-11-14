"""Routing fixtures retain every route contribution and validate on CPU."""

from __future__ import annotations

from ..workload import Stage, Task, Variant, Workload


def router(case):
    import torch
    from deepseek_v4_1_kernels.ops.router import Router
    from deepseek_v4_1_kernels.tests.references.router import compare, reference

    rows, experts = case["rows"], case["experts"]
    logits_cpu, bias_cpu = torch.randn(rows, experts), torch.randn(experts)
    logits, bias = logits_cpu.npu(), bias_cpu.npu()
    factor = case.get("factor", 1.5)
    operator = Router()
    grouped = case.get("grouped", False)
    if grouped:
        from deepseek_v4_1_kernels.tests.references.grouped_metadata import (
            reference as metadata_reference,
        )

        workspace = operator.workspace(logits)
        result = operator.route(logits, bias, factor=factor, workspace=workspace)
        ids, weights = result.ids, result.weights
        invoke = operator.bind(
            logits,
            bias,
            factor=factor,
            plan=True,
            workspace=workspace,
            ids_out=ids,
            weights_out=weights,
            counts_out=result.counts,
            offsets_out=result.offsets,
            order_out=result.order,
            metadata_out=result.metadata,
        )
        tasks = (
            Task("*router_kernel*"),
            Task(
                "*route_bucket*", "MIX_AIV"
            ),
        )
        buffers = (logits, bias, *result, *workspace)
    else:
        ids, weights = operator(logits, bias, factor=factor)
        invoke = operator.bind(
            logits, bias, factor=factor, ids_out=ids, weights_out=weights
        )
        tasks, buffers = (Task("*router_kernel*"),), (logits, bias, ids, weights)
    expected = reference(logits_cpu, bias_cpu, factor)

    def validate():
        compare(ids, weights, expected)
        if grouped:
            expected_ids = expected[0].flatten().long()
            counts = torch.bincount(expected_ids, minlength=experts).int()
            offsets = torch.cat(
                (torch.zeros(1, dtype=torch.int32), counts.cumsum(0, dtype=torch.int32))
            )
            torch.testing.assert_close(result.counts.cpu(), counts, rtol=0, atol=0)
            torch.testing.assert_close(result.offsets.cpu(), offsets, rtol=0, atol=0)
            torch.testing.assert_close(
                result.order.cpu(), expected_ids.argsort(stable=True).int(), rtol=0, atol=0
            )
            metadata = torch.from_numpy(
                metadata_reference(offsets[1:].numpy(), ids.numel())
            )
            active_words = (int((counts != 0).sum()) + 1) * 4
            torch.testing.assert_close(
                result.metadata.cpu()[:active_words],
                metadata[:active_words],
                rtol=0,
                atol=0,
            )

    return Workload(
        (
            Variant(
                "native",
                (Stage("grouped" if grouped else "topk", invoke, tasks),),
                validate,
                buffers,
            ),
        )
    )


def moe_routes(case):
    import torch
    from deepseek_v4_1_kernels.ops.moe_routes import MoERoutes
    from deepseek_v4_1_kernels.ops.router import Router

    rows, width = case["rows"], case["width"]
    routing = Router().route(torch.randn(rows, case.get("experts", 384), device="npu"))
    operator = MoERoutes()
    source_cpu = torch.randn(rows, width).bfloat16()
    source = source_cpu.npu()
    values, inverse = operator.gather(source, routing)
    # Routing preparation is outside the measured gather/combine stage.
    order_cpu, ids_cpu, weights_cpu = (
        routing.order.cpu(),
        routing.ids.cpu(),
        routing.weights.cpu(),
    )
    route_count = int((ids_cpu >= 0).sum())
    expected_values = source_cpu[order_cpu[:route_count] // ids_cpu.shape[1]].half()
    stage_name = case.get("stage", "gather")
    if stage_name == "gather":
        invoke = operator.bind_gather(source, routing, out=values, inverse=inverse)

        def validate():
            torch.testing.assert_close(
                values[:route_count].cpu(), expected_values, rtol=0, atol=0
            )
            expected_inverse = torch.empty_like(order_cpu)
            expected_inverse[order_cpu[:route_count]] = torch.arange(route_count, dtype=torch.int32)
            torch.testing.assert_close(
                inverse.cpu()[ids_cpu.flatten() >= 0],
                expected_inverse[ids_cpu.flatten() >= 0],
                rtol=0,
                atol=0,
            )

        outputs, task = (values, inverse), "*route_gather*"
    elif stage_name == "combine":
        out = torch.empty_like(source)
        invoke = operator.bind_combine(values, inverse, routing, out=out)
        expected = torch.zeros(rows, width)
        for slot in range(ids_cpu.shape[1]):
            expected += source_cpu.float() * weights_cpu[:, slot, None]
        expected = expected.bfloat16()

        def validate():
            torch.testing.assert_close(out.cpu(), expected, rtol=0.01, atol=0.01)

        outputs, task = (values, inverse, out), "*route_combine*"
    else:
        raise ValueError("MoE route stage must be gather or combine")
    return Workload(
        (
            Variant(
                "native",
                (Stage(stage_name, invoke, (Task(task),)),),
                validate,
                (source, *routing, *outputs),
            ),
        ),
        ledger=dict(
            route_slots=route_count,
            duplicate_slots="computed and accumulated separately",
        ),
    )


def bucket(case):
    """EP local IDs/counts/order, while preserving all global route weights."""
    import torch
    from deepseek_v4_1_kernels.ops.router import Router
    from deepseek_v4_1_kernels.tests.references.grouped_metadata import reference

    rows, experts = case["rows"], case["experts"]
    first, local_experts = case["first"], case["local_experts"]
    logits = torch.randn(rows, experts, device="npu")
    pattern = case.get("pattern", "uniform")
    if pattern == "owned":
        logits.fill_(-20)
        logits[:, first : first + 6] = 20
    elif pattern not in ("uniform", "empty"):
        raise ValueError("partition pattern must be uniform, owned or empty")
    live = torch.tensor(
        [0 if pattern == "empty" else rows], dtype=torch.int32, device="npu"
    )
    operator = Router()
    routing = operator.route(logits, valid_rows=live)
    out = operator.bucket(routing.ids, routing.weights, first, local_experts)
    invoke = operator.bind_bucket(
        routing.ids, routing.weights, first, local_experts, out=out
    )
    ids, offsets = routing.ids.cpu(), routing.offsets.cpu()
    owned = (ids >= first) & (ids < first + local_experts)
    expected_ids = torch.where(owned, ids - first, -1)
    expected_offsets = offsets[first : first + local_experts + 1] - offsets[first]
    expected_counts = expected_offsets.diff().int()
    expected_order = routing.order.cpu()[
        offsets[first] : offsets[first + local_experts]
    ]
    expected_metadata = torch.from_numpy(
        reference(expected_offsets[1:].numpy(), ids.numel())
    )
    active_words = (int((expected_counts > 0).sum()) + 1) * 4

    def validate():
        for actual, expected in (
            (out.ids, expected_ids),
            (out.counts, expected_counts),
            (out.offsets, expected_offsets),
        ):
            torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
        torch.testing.assert_close(
            out.order.cpu()[: len(expected_order)], expected_order, rtol=0, atol=0
        )
        torch.testing.assert_close(
            out.metadata.cpu()[:active_words],
            expected_metadata[:active_words],
            rtol=0,
            atol=0,
        )
        assert out.weights.data_ptr() == routing.weights.data_ptr()

    # Minimum logical payload; scalar cache accesses and physical HBM bytes
    # are different quantities and require separately observed PMU data.
    logical_bytes = (
        ids.numel() * 2 * ids.element_size()
        + len(expected_order) * 2 * routing.order.element_size()
        + (local_experts + 1) * 2 * offsets.element_size()
        + expected_counts.numel() * expected_counts.element_size()
        + active_words * out.metadata.element_size()
    )
    return Workload(
        (
            Variant(
                "native",
                (
                    Stage(
                        "bucket",
                        invoke,
                        (
                            Task(
                                "*route_bucket*",
                                "MIX_AIV",
                            ),
                        ),
                    ),
                ),
                validate,
                (*routing, *out),
            ),
        ),
        ledger=dict(
            tokens=rows,
            topk=ids.shape[1],
            local_experts=local_experts,
            local_route_rows=len(expected_order),
            active_experts=active_words // 4 - 1,
            logical_payload_bytes=logical_bytes,
        ),
    )
