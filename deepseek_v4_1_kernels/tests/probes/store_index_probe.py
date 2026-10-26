"""Device qualification fixture for signed integer scalar UB stores."""

from __future__ import annotations

from ascendflow import language as N

# ruff: noqa: F821


@N.prim_func(disjoint_external=True)
def store_index_probe(
    source: N.Tensor((8,), DTYPE),
    output: N.Tensor((8,), DTYPE, access="write", write_disjoint=True),
    DTYPE: N.constexpr = "i32",
):
    with N.Kernel(1, kind="vector"):
        local = N.alloc_ub((8,), DTYPE)
        for lane in N.serial(8):
            value = N.load_index(source[lane : lane + 1])
            N.store_index(value, out=local[lane : lane + 1])
        N.copy(local, output)
