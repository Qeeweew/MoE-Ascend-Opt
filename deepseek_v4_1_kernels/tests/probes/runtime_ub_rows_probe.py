"""Device probe: dynamic GM→UB prefixes, holes, and reused UB across stages."""

from __future__ import annotations

from ascendflow import language as N

# ruff: noqa: F821


@N.prim_func(disjoint_external=True)
def runtime_ub_rows_probe(
    source: N.Tensor((3, 128, 160), DTYPE),
    initial: N.Tensor((128, 160), DTYPE),
    counts: N.Tensor((8,), N.i32),
    output: N.Tensor((3, 128, 160), DTYPE, access="write", write_disjoint=True),
    DTYPE: N.constexpr = "bf16",
):
    with N.Kernel(1, kind="vector"):
        raw = N.alloc_ub((128, 160), DTYPE)
        N.copy(initial, raw)
        for task in N.Pipelined(3):
            with N.Stage(0):
                count = N.load_index(counts[task : task + 1])
                N.copy(source[task, :, :128], raw[:, :128], valid_rows=count)
            with N.Stage(1):
                N.copy(raw, output[task, :, :])
