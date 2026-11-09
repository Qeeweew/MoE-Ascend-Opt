"""Prepared SWA/C1/C2/draft fixtures; CPU reference work stays outside capture."""

from __future__ import annotations

import math

from ..workload import Stage, Task, Variant, Workload


def create(case):
    import torch
    from deepseek_v4_1_kernels.ops.attention import DraftAttention, SparseAttention, WindowAttention
    from deepseek_v4_1_kernels.tests.references.attention import attention_data, attention_oracle

    heads, tokens, mode = case["heads"], case["tokens"], case["mode"]
    if tokens < 1 or mode not in ("swa", "c1", "c2", "draft"):
        raise ValueError("positive tokens and a native attention mode required")
    width, page_rows = 512, 128  # Current attention dtype/layout contract.
    selected = sorted({0, tokens // 2, tokens - 1})
    if mode == "draft":
        from deepseek_v4_1_kernels.tests.references.draft import oracle_attention, oracle_window

        visible = tokens + page_rows - 1
        capacity = max(2 * page_rows, 1 << (visible - 1).bit_length())
        columns = math.ceil(visible / page_rows)
        physical_pages = case.get("physical_pages", 4)
        cpu = [torch.randn(tokens, heads, width).bfloat16(),
               (torch.randn(physical_pages, page_rows, 1, width) * 0.3).bfloat16(),
               torch.randint(physical_pages, (1, columns), dtype=torch.int32),
               torch.tensor([0, tokens], dtype=torch.int32),
               torch.tensor([visible], dtype=torch.int32), torch.randn(heads)]
        operator = DraftAttention(heads=heads, capacity=capacity)
        q, kv, table, cu, lengths, sinks = cpu
        window, actual = oracle_window(kv, table, cu, lengths, capacity)
        expected = oracle_attention(q, window, cu, actual, sinks, token_indices=selected)
    else:
        physical = case.get("physical_blocks", (4, 4))
        cpu = attention_data(mode, 1, tokens, case["length"], "full", [tokens],
                             heads=heads, physical_blocks=None if physical is None else tuple(physical))
        operator = (WindowAttention(heads=heads) if mode == "swa" else
                    SparseAttention(heads=heads, ratio=int(mode[1]), window_reuse=True))
        expected = attention_oracle(mode, cpu, token_indices=selected)
    inputs = [value.npu() for value in cpu]
    out = torch.empty_like(inputs[0])
    invoke = operator.bind(*inputs, out=out)

    def validate():
        actual = out.cpu()
        if not bool(torch.isfinite(actual).all()):
            raise AssertionError("attention output contains nonfinite values")
        torch.testing.assert_close(actual[selected], expected, rtol=0.02, atol=0.005)

    af = hasattr(operator.kernel, "artifact_path")
    task = "*" + operator.kernel.name + "*" if af else "*attention_kernel*"
    return Workload(
        (Variant("native", (Stage("attention", invoke, (Task(task, "MIX_AIC"),)),),
                 validate, (*inputs, out, *getattr(operator.kernel, "_workspaces", {}).values())),),
        ledger=dict(independent_reference_tokens=selected,
                    precision="BF16 query/KV/probabilities, FP32 accumulation",
                    residency="unique full page table" if mode != "draft" and physical is None
                    else "aliased logical pages in an explicitly bounded physical pool"),
    )
