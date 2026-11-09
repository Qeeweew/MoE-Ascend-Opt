"""Resident Engram, position and page-state fixtures; no timing or profiler code."""

from __future__ import annotations

from ..workload import Stage, Task, Variant, Workload


def engram(case):
    import torch
    from deepseek_v4_1_kernels.ops.engram import EngramTable, HostBuffer
    from deepseek_v4_1_kernels.tests.references.engram import reference, check

    rows, width, vocab = case["rows"], case["width"], case["vocab"]
    codes_cpu = torch.randint(0, 256, (vocab, width), dtype=torch.uint8)
    scales_cpu = torch.randint(120, 132, (vocab, width // 32), dtype=torch.uint8)
    residency = case.get("residency", "host")
    if residency == "host":
        codes, scales = HostBuffer(codes_cpu.shape), HostBuffer(scales_cpu.shape)
        codes.tensor.copy_(codes_cpu)
        scales.tensor.copy_(scales_cpu)
        from deepseek_v4_1_kernels.runtime.native import load_library
        page_nodes = [load_library().page_nodes(value.tensor, 32) for value in (codes, scales)]
        if case.get("numa_node") is not None and any(
                node != case["numa_node"] for nodes in page_nodes for node in nodes):
            raise AssertionError(f"registered host pages differ from the requested NUMA node: {page_nodes}")
    elif residency == "hbm":
        codes, scales = codes_cpu.npu(), scales_cpu.npu()
        page_nodes = None
    else:
        raise ValueError("Engram residency must be host or hbm")
    index_sets = case.get("index_sets", 1)
    if type(index_sets) is not int or index_sets < 1:
        raise ValueError("positive index_sets required")
    ids_cpu = torch.randint(-1, vocab + 1, (index_sets, rows), dtype=torch.int64)
    ids_bank = ids_cpu.npu()
    ids = ids_bank[0].clone()
    out = torch.empty(rows, width, dtype=torch.bfloat16, device="npu")
    operator = EngramTable(codes, scales)
    invoke = (operator.bind(ids, out=out) if hasattr(operator, "bind") else
              lambda: operator.gather(ids, out=out))
    current = -1

    def restore():
        nonlocal current
        current = (current + 1) % index_sets
        ids.copy_(ids_bank[current])

    def validate():
        # Reference work is outside sample boundaries. Rotating only the ID
        # contents keeps the captured pointer stable while visiting new rows.
        check(out.cpu(), reference(codes_cpu, scales_cpu, ids_cpu[max(current, 0)]))

    buffers = (operator._tensor(codes), operator._tensor(scales), ids, ids_bank, out, operator.lut)
    return Workload((Variant("native", (Stage("gather_decode", invoke, (Task("*engram_kernel*"),)),),
                             validate, buffers, restore if index_sets > 1 else None),),
                    ledger=dict(residency=residency, index_sets=index_sets,
                             sampled_host_page_nodes=page_nodes,
                             table_bytes=vocab*width + vocab*(width//32),
                             index_policy="one set per invocation, wrap only after index_sets",
                             logical_payload_bytes=rows * width * (3 + 1 / 32),
                             host_read_validation="device output checked against CPU decode"))


def engram_gate(case):
    import torch
    from deepseek_v4_1_kernels.ops.engram_ops import EngramOps
    from deepseek_v4_1_kernels.tests.references.engram_hash import oracle_gate

    rows, branches, width = case["rows"], case["branches"], case["width"]
    hidden_cpu = torch.randn(rows, branches, width).bfloat16()
    kv_cpu = torch.randn(rows, (branches + 1) * width).bfloat16()
    qw_cpu, kw_cpu = torch.randn(branches, width).bfloat16(), torch.randn(branches, width).bfloat16()
    active_cpu = torch.ones(rows, dtype=torch.int32)
    cpu = (hidden_cpu, kv_cpu, qw_cpu, kw_cpu, active_cpu)
    inputs = tuple(value.npu() for value in cpu)
    operator = EngramOps()
    out = torch.empty_like(inputs[0])
    invoke = (operator.bind_gate(*inputs, out=out) if hasattr(operator, "bind_gate") else
              lambda: operator.gate(*inputs, out=out))
    expected = oracle_gate(*cpu)

    def validate():
        torch.testing.assert_close(out.cpu(), expected, rtol=0.015, atol=0.01)

    return Workload((Variant("native", (Stage("gate", invoke, (Task("*engram_gate_kernel*"),)),),
                             validate, (*inputs, out)),))


def position_quant(case):
    import torch
    from deepseek_v4_1_kernels.ops.position_quant import PositionQuant
    from deepseek_v4_1_kernels.tests.references.position_quant import rope_reference, q_reference, k_reference, checked_k

    rows, heads, width = case["rows"], case["heads"], case["width"]
    stage_name = case.get("stage", "rope")
    source_cpu = torch.randn(rows, heads, width).bfloat16()
    source = source_cpu.npu()
    operator = PositionQuant()
    if stage_name == "rope":
        cosine_cpu, sine_cpu = torch.randn(rows, 32), torch.randn(rows, 32)
        cosine, sine = cosine_cpu.npu(), sine_cpu.npu()
        out = torch.empty_like(source)
        expected = rope_reference(source_cpu, cosine_cpu, sine_cpu)
        invoke = lambda: operator.rope(source, cosine, sine, out=out)
        buffers, tasks = (source, cosine, sine, out, operator.tables), (Task("*rope_tail_kernel*"),)

        def validate():
            torch.testing.assert_close(out.cpu(), expected, rtol=0.01, atol=0.01)

    elif stage_name in ("query", "key"):
        out = torch.empty_like(source, dtype=torch.int8)
        scale = torch.empty(rows, heads, dtype=torch.float16 if stage_name == "query" else torch.float32, device="npu")
        function = operator.quantize_query if stage_name == "query" else operator.quantize_key
        invoke = lambda: function(source, out=out, scale_out=scale)
        expected = q_reference(source_cpu) if stage_name == "query" else k_reference(source_cpu)
        buffers, tasks = (source, out, scale, operator.tables), (Task("*position_quant_kernel*"),)

        def validate():
            if stage_name == "key":
                checked_k(out, expected[0], source_cpu)
                torch.testing.assert_close(scale.cpu(), expected[1], rtol=1e-6, atol=0)
            else:
                torch.testing.assert_close(out.cpu(), expected[0], rtol=0, atol=0)
                torch.testing.assert_close(scale.cpu(), expected[1], rtol=0, atol=0)

    else:
        raise ValueError("position stage must be rope, query or key")
    invoke()  # Complete checked geometry preparation before capture.
    return Workload((Variant("native", (Stage(stage_name, invoke, tasks),), validate, buffers),))


def page_metadata(case):
    from functools import partial
    from deepseek_v4_1_kernels.ops.page_metadata import DraftPageMetadata
    from deepseek_v4_1_kernels.tests.support.page_metadata import fixture, input_values
    from deepseek_v4_1_kernels.tests.references.page_metadata import oracle

    batch, block, context = case["batch"], case["block"], case["context"]
    tokens, page_ids, _, requests, prefix, slots, outputs, guards = fixture(batch, block, context)
    cpu = input_values(batch, block, context, page_ids, 0)
    mapping = cpu[3].npu()
    for target, value in zip((requests, prefix, slots), cpu):
        target.copy_(value)
    initial = {name: value.cpu() for name, value in outputs.items()}
    expected = oracle(initial, page_ids, *cpu, block, context)
    operator = DraftPageMetadata()
    invoke = partial(operator, tokens, mapping, requests, prefix, slots, **outputs, block=block)

    def validate():
        import torch
        for name, value in outputs.items():
            torch.testing.assert_close(value.cpu(), expected[name], rtol=0, atol=0)
        for guard in guards:
            assert bool((guard[:32].cpu() == -787878).all())
            assert bool((guard[-32:].cpu() == -787878).all())

    buffers = (tokens, mapping, requests, prefix, slots, *outputs.values(), *guards)
    return Workload((Variant("native", (Stage("metadata", invoke,
                      (Task("*draft_page_metadata_kernel*"),)),), validate, buffers),))


def engram_history(case):
    """Hash and accepted commit; state restoration stays outside task boundaries."""
    import numpy as np
    import torch
    from deepseek_v4_1_kernels.ops.engram_ops import EngramOps, HashParameters
    from deepseek_v4_1_kernels.tests.references.engram_hash import oracle_hash, oracle_commit

    counts = case["counts"]
    rows, batch = sum(counts), len(counts)
    history_tokens, heads, layers = case["history_tokens"], case["heads"], case["layers"]
    vocab = case.get("vocab", 257)
    cpu = dict(token_map=np.arange(vocab) % 113,
               multipliers=np.arange(1, layers * (history_tokens + 1) + 1, dtype=np.int64)
                             .reshape(layers, history_tokens + 1) * 13,
               primes=np.arange(97, 97 + layers * history_tokens * heads, dtype=np.int64)
                        .reshape(layers, history_tokens, heads),
               pad_id=2, image_id=vocab - 1)
    flat_primes = cpu["primes"].reshape(layers, -1)
    cpu["offsets"] = np.cumsum(np.c_[np.zeros(layers, dtype=np.int64), flat_primes[:, :-1]], axis=1)
    parameters = HashParameters(**cpu)
    ids_cpu = torch.randint(0, vocab, (rows,), dtype=torch.int32)
    positions_cpu = torch.cat([torch.arange(history_tokens, history_tokens + count) for count in counts])
    cu_cpu = torch.tensor([0, *np.cumsum(counts)], dtype=torch.int32)
    slots_cpu = torch.arange(batch, dtype=torch.int32)
    history_cpu = torch.randint(0, vocab, (batch + 1, history_tokens), dtype=torch.int32)
    active_cpu = (torch.arange(rows) % 3 != 1).int()
    ids, positions, cu, slots, history, active = (
        value.npu() for value in (ids_cpu, positions_cpu, cu_cpu, slots_cpu, history_cpu, active_cpu)
    )
    operator = EngramOps()
    stage_name = case["stage"]
    if stage_name == "hash":
        out = torch.empty(layers, rows, history_tokens * heads, dtype=torch.int64, device="npu")
        launch = operator.library.engram_hash
        invoke = lambda: launch(ids, positions, cu, slots, history, active, parameters.token_map,
            parameters.multipliers, parameters.primes, parameters.offsets, out,
            parameters.pad_id, parameters.image_id, parameters.mm_shift)
        expected = oracle_hash(ids_cpu, positions_cpu, cu_cpu, slots_cpu, history_cpu, active_cpu, cpu)
        buffers = (ids, positions, cu, slots, history, active, out, parameters.token_map,
                   parameters.multipliers, parameters.primes, parameters.offsets)
        restore, task = None, "*engram_hash_kernel*"
    elif stage_name == "commit":
        accepted_cpu = torch.tensor([max(0, count - 1) for count in counts], dtype=torch.int32)
        accepted = accepted_cpu.npu()
        initial = history_cpu.npu()
        out = history
        expected = oracle_commit(ids_cpu, cu_cpu, slots_cpu, accepted_cpu, history_cpu)
        launch = operator.library.engram_commit
        invoke = lambda: launch(ids, cu, slots, accepted, history)
        restore = lambda: history.copy_(initial)
        buffers, task = (ids, cu, slots, accepted, history, initial), "*engram_commit_kernel*"
    else:
        raise ValueError("Engram history stage must be hash or commit")

    def validate():
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)

    return Workload((Variant("native", (Stage(stage_name, invoke, (Task(task),)),),
                             validate, buffers, restore),),
                    ledger=dict(reference="independent INT64 hash / accepted history oracle"))


def position_cache(case):
    """Cache gather/scatter includes invalid slots and untouched cache rows."""
    import torch
    from deepseek_v4_1_kernels.ops.position_quant import PositionQuant

    rows, width, stage_name = case["rows"], case["width"], case["stage"]
    bound = rows + 7
    operator = PositionQuant()
    slots_cpu = torch.arange(rows, dtype=torch.int64) + 2
    slots_cpu[::3] = -1
    slots = slots_cpu.npu()
    live = slots_cpu >= 0
    if stage_name == "gather":
        cosine_cpu, sine_cpu = torch.randn(bound, 32), torch.randn(bound, 32)
        positions_cpu = torch.arange(rows, dtype=torch.int64)
        positions_cpu[::3] = -1
        positions_cpu[-1] = bound
        cosine, sine, positions = (v.npu() for v in (cosine_cpu, sine_cpu, positions_cpu))
        out = operator.gather_cos_sin(cosine, sine, positions, slots=slots)
        invoke = lambda: operator.gather_cos_sin(cosine, sine, positions, slots=slots, out=out)
        valid = (positions_cpu >= 0) & (positions_cpu < bound)
        expected_cos, expected_sin = torch.ones(rows, 32), torch.zeros(rows, 32)
        expected_cos[valid], expected_sin[valid] = cosine_cpu[positions_cpu[valid]], sine_cpu[positions_cpu[valid]]
        expected_slots = torch.where(valid & live, slots_cpu, -1)

        def validate():
            for actual, expected in zip(out, (expected_cos, expected_sin, valid.int(), expected_slots)):
                torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)

        buffers, tasks, restore = (cosine, sine, positions, slots, *out), (Task("*rope_cache_gather_kernel*"),), None
    elif stage_name in ("scatter_bf16", "scatter_index"):
        dtype = torch.bfloat16 if stage_name == "scatter_bf16" else torch.int8
        values_cpu = torch.randn(rows, 1, width).bfloat16() if dtype == torch.bfloat16 else torch.randint(-127, 128, (rows, 1, width), dtype=dtype)
        initial_cpu = torch.full((bound, 1, width), 19, dtype=dtype)
        values, cache, initial = values_cpu.npu(), initial_cpu.npu(), initial_cpu.npu()
        expected = initial_cpu.clone()
        expected[slots_cpu[live]] = values_cpu[live]
        buffers = (values, slots, cache, initial)
        if stage_name == "scatter_bf16":
            invoke = lambda: operator.scatter_bf16(values, slots, cache)
            restore = lambda: cache.copy_(initial)

            def validate():
                torch.testing.assert_close(cache.cpu(), expected, rtol=0, atol=0)
        else:
            scale_cpu, initial_scale_cpu = torch.rand(rows, 1), torch.full((bound, 1), 7.0, dtype=torch.float16)
            scale, scale_cache, initial_scale = scale_cpu.npu(), initial_scale_cpu.npu(), initial_scale_cpu.npu()
            expected_scale = initial_scale_cpu.clone()
            expected_scale[slots_cpu[live]] = scale_cpu[live].half()
            invoke = lambda: operator.scatter_index(values, scale, slots, cache, scale_cache)

            def restore():
                cache.copy_(initial)
                scale_cache.copy_(initial_scale)

            def validate():
                torch.testing.assert_close(cache.cpu(), expected, rtol=0, atol=0)
                torch.testing.assert_close(scale_cache.cpu(), expected_scale, rtol=0, atol=0)

            buffers += (scale, scale_cache, initial_scale)
        tasks = (Task("*scatter_kernel*"),)
    else:
        raise ValueError("unknown position cache stage")
    invoke()
    return Workload((Variant("native", (Stage(stage_name, invoke, tasks),), validate, buffers, restore),))
