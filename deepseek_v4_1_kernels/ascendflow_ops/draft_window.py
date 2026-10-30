"""Page-fragment BF16 DSpark gather with typed integer visible metadata."""

from __future__ import annotations

from ascendflow import jit
from ascendflow import language as N

# ruff: noqa: F821


@jit(disjoint_external=True)
def draft_window(
    kv: N.Tensor((PAGES, 128, 1, 512), N.bf16),
    table: N.Tensor((B, COLUMNS), N.i32),
    cu: N.Tensor((B + 1,), N.i32),
    lengths: N.Tensor((B,), N.i32),
    window: N.Tensor((B, S, 512), N.bf16, access="write"),
    visible: N.Tensor((B, 8), N.i32, access="write", write_disjoint=True),
    PAGES: N.i64,
    COLUMNS: N.i64,
    B: N.constexpr = 1,
    S: N.constexpr = 256,
    GROUPS: N.constexpr = 40,
):
    with N.Kernel(N.min(B, GROUPS), kind="vector") as worker:
        assert B > 0, "nonempty request geometry"
        assert S >= 128 and S % 128 == 0, "complete128-row window tiles"
        raw = N.alloc_ub((128, 512), N.bf16)
        count = N.alloc_ub((8,), N.i32)
        for task in N.serial(N.ceildiv(B - worker, N.min(B, GROUPS))):
            b = worker + task * N.min(B, GROUPS)
            N.fill(raw, 0.0)
            for tile in N.serial(S // 128):
                N.copy(raw, window[b, tile * 128 : (tile + 1) * 128, :])
            begin = N.load_index(cu[b : b + 1])
            end = N.load_index(cu[b + 1 : b + 2])
            n = end - begin
            length = N.load_index(lengths[b : b + 1])
            first = N.max(0, length - n - 128)
            real = length - first
            valid = n >= 0 and length >= n and length <= COLUMNS * 128 and real <= S
            cursor = 0
            # One GM→UB and one UB→GM DMA per physical page fragment.
            # A window of at most S rows intersects at most S//128+1 pages.
            for fragment_id in N.serial(S // 128 + 1):
                if valid and n > 0 and cursor < real:
                    position = first + cursor
                    column = position // 128
                    page = N.load_index(table[b, column : column + 1])
                    if page < 0 or page >= PAGES:
                        valid = False
                    else:
                        fragment = N.min(128 - position % 128, real - cursor)
                        offset = position % 128
                        loaded = N.copy(
                            kv[page, offset : offset + 128, 0, :],
                            raw,
                            valid_rows=fragment,
                        )
                        N.copy(
                            loaded,
                            window[b, cursor : cursor + 128, :],
                            valid_rows=fragment,
                        )
                        cursor = cursor + fragment
            for lane in N.unroll(8):
                N.store_index(0, out=count[lane : lane + 1])
            published = 0
            if valid:
                if n > 0:
                    published = real
            else:
                published = 0 - N.max(1, real)
            N.store_index(published, out=count[:1])
            N.copy(count, visible[b, :])
