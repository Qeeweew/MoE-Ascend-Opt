"""Same-device empirical compute / GM-front references, not hardware roofs."""
from ..workload import Stage, Task, Variant, Workload


def create(case):
    import torch

    kind = case["kind"]
    if kind == "add":
        # 24 MiB hot working set, with fixed output and no measured allocations.
        a = torch.full((4 * 1024**2,), .5, dtype=torch.float16, device="npu")
        b = torch.full_like(a, 1)
        out = torch.empty_like(a)
        invoke = lambda: torch.add(a, b, out=out)
        expected = 1.5
        tasks = (Task("*Add*", "AI_VECTOR_CORE"),)
        ledger = dict(useful_flops=a.numel(), logical_bytes=3 * a.numel() * 2,
                      cache_policy="24 MiB resident add; GM counters include L2 hits")
    elif kind in ("bf16", "fp16"):
        n = 4096
        dtype = torch.bfloat16 if kind == "bf16" else torch.float16
        a = torch.full((n, n), .015625, dtype=dtype, device="npu")
        b = torch.full_like(a, .015625)
        out = torch.empty_like(a)
        invoke = lambda: torch.mm(a, b, out=out)
        expected = 1.
        tasks = (Task("*MatMul*", "AI_CORE"),)
        ledger = dict(useful_flops=2 * n**3, precision=kind,
                      cache_policy="resident 4096 cubed matmul; empirical reference only")
    else:
        raise ValueError("reference kind must be add, bf16 or fp16")

    def validate():
        if not bool((out == expected).all().item()):
            raise AssertionError(f"incorrect {kind} reference")

    return Workload((Variant("native", (Stage(kind, invoke, tasks),), validate, (a, b, out)),), ledger=ledger)
