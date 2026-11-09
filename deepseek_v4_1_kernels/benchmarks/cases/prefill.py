"""MXFP4 staging decode, independent of the installed CPU extension."""

from ..workload import Stage, Task, Variant, Workload


def create(case):
    import torch
    from deepseek_v4_1_kernels.ops.mxfp4_prefill import MXFP4PrefillOps
    from deepseek_v4_1_kernels.tests.references.mxfp4_prefill import dequantize

    hidden, intermediate = case["hidden"], case["intermediate"]
    rank = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 15, 14, 13, 12, 11, 10, 9], dtype=torch.uint8)
    layout, chunks, expected, offset = [], [], [], 0
    for destination, n, k in ((0, 2*intermediate, hidden), (1, hidden, intermediate)):
        codes = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8)
        scales = torch.randint(120, 128, (n, k // 32), dtype=torch.uint8)
        ranks = rank[(codes & 15).long()] | (rank[(codes >> 4).long()] << 4)
        values, exponents = [], []
        for row in range(0, n, 8):
            for column in range(0, k, 1024):
                width = min(1024, k-column)
                values.append(ranks[row:row+8, column//2:(column+width)//2].flatten())
                exponents.append(((scales[row:row+8, column//32:(column+width)//32].short()-1)&255).byte().flatten())
        values, exponents = torch.cat(values), torch.cat(exponents)
        layout.append([n, k, offset, offset+values.numel(), destination, 0, k])
        chunks.extend((values, exponents))
        offset += values.numel()+exponents.numel()
        expected.append(dequantize(codes, scales))
    operator = MXFP4PrefillOps(layout, hidden, intermediate)
    packed = torch.cat(chunks).npu()
    gate_up = torch.empty(2*intermediate, hidden, dtype=torch.bfloat16, device="npu")
    down = torch.empty(hidden, intermediate, dtype=torch.bfloat16, device="npu")

    def validate():
        for actual, reference in zip((gate_up, down), expected):
            torch.testing.assert_close(actual.cpu().view(torch.int16), reference.view(torch.int16), rtol=0, atol=0)

    invoke = lambda: operator.decode(packed, gate_up, down)
    return Workload((Variant("native", (Stage("decode", invoke, (Task("*decode_expert*"),)),),
                             validate, (packed, gate_up, down)),),
                    ledger=dict(reference="independent E2M1/E8M0 BF16 decode", packed_abi=4))


def routes(case):
    """Bounded routes, with independent BF16/FP32 references and state restore."""
    import torch
    from deepseek_v4_1_kernels.runtime.native import load_library

    library = load_library()
    tokens, topk, hidden, intermediate = (case[name] for name in ("tokens", "topk", "hidden", "intermediate"))
    rows = tokens * topk
    stage_name = case["stage"]
    source_cpu = torch.randn(tokens, hidden).bfloat16()
    source = source_cpu.npu()
    order_cpu = torch.arange(rows, dtype=torch.int64)
    order = order_cpu.npu()
    restore = None
    if stage_name == "gather":
        out = torch.empty(rows, hidden, dtype=torch.bfloat16, device="npu")
        invoke = lambda: library.mxfp4_gather(source, order, out, 0)
        expected = source_cpu.repeat_interleave(topk, dim=0)
        buffers, task = (source, order, out), "*gather_routes*"
    elif stage_name == "activate":
        gu_cpu = (torch.randn(rows, 2 * intermediate) * 4).bfloat16()
        gu = gu_cpu.npu()
        out = torch.empty(rows, intermediate, dtype=torch.bfloat16, device="npu")
        limit = case.get("limit", 10.0)
        invoke = lambda: library.mxfp4_activate(gu, out, limit)
        gate, up = gu_cpu.float().chunk(2, dim=1)
        if limit > 0:
            gate, up = gate.clamp_max(limit), up.clamp(-limit, limit)
        expected = (torch.nn.functional.silu(gate) * up).bfloat16()
        buffers, task = (gu, out), "*activate_expert*"
    elif stage_name == "scatter":
        values_cpu = torch.randn(rows, hidden).bfloat16()
        weights_cpu = torch.rand(tokens, topk)
        initial_cpu = torch.randn(tokens, hidden)
        values, weights, initial = values_cpu.npu(), weights_cpu.npu(), initial_cpu.npu()
        out = initial.clone()
        invoke = lambda: library.mxfp4_scatter(values, order, weights, out, 0)
        restore = lambda: out.copy_(initial)
        expected = initial_cpu.clone()
        for slot in range(topk):
            expected += values_cpu[slot::topk].float() * weights_cpu[:, slot, None]
        buffers, task = (values, order, weights, initial, out), "*scatter_routes*"
    else:
        raise ValueError("prefill route stage must be gather, activate or scatter")

    def validate():
        torch.testing.assert_close(out.cpu(), expected, rtol=0.01 if stage_name == "activate" else 2e-6,
                                   atol=0.01 if stage_name == "activate" else 2e-6)

    return Workload((Variant("native", (Stage(stage_name, invoke, (Task(task),)),),
                             validate, buffers, restore),),
                    ledger=dict(route_rows=rows, reference="CPU equations, all duplicate slots included"))
