"""Default launch geometry must fit real 910B memories and retain overlap."""

import pytest

from deepseek_v4_1_kernels.builders.w8a8 import w8a8_policy


@pytest.mark.parametrize("m", [1, 6, 17, 33, 64, 65, 128, 8192, 16385])
@pytest.mark.parametrize("n", [128, 256, 1280, 8192, 32768])
@pytest.mark.parametrize("k", [128, 1280, 5120, 8192])
@pytest.mark.parametrize("group_size", [128, 256])
def test_default_policy_retains_two_buffers_and_fits_real_memories(m, n, k, group_size):
    if k % group_size:
        with pytest.raises(ValueError):
            w8a8_policy(m=m, n=n, k=k, group_size=group_size)
        return
    p = w8a8_policy(m=m, n=n, k=k, group_size=group_size)
    bm, bn, pack = (p[x] for x in ("BM", "BN", "PACK"))
    assert p["M"] == m and p["K"] == k and p["N"] == n
    row_split = m % 128 == 0
    assert bm == 128 if row_split else bm % 16 == 0 and 16 <= bm <= 64
    assert bn == (128 if row_split else 256 if n % 256 == 0 else 128)
    assert p["PART_SLOTS"] == p["C0_SLOTS"] == 2
    # Sum the distinct physical allocations independently of the selector.
    l1 = 2 * (bm + bn) * (pack * group_size)
    l0a, l0b = 2 * bm * group_size, p["B0_SLOTS"] * group_size * bn
    l0c = p["C0_SLOTS"] * bm * bn * 4
    if p["IMPLEMENTATION"] == "tiled":
        l1 = 2 * 512 * group_size
        ub = (
            2 * 64 * 128 * 2
            + 2 * 256 * 2
            + 2 * 2 * 128 * 2
            + 2 * 128 * 2
            + 65 * 128 * 2
            + 64 * 16 * 2
            + 4 * 2 * 64 * 64 * 4
            + 64 * 64 * 2
        )
    elif row_split:
        rows = bm // 2
        ub = (
            2 * pack * rows * bn * 2
            + 2 * pack * (rows + bn) * 2
            + (rows + 1) * bn * 2
            + 2 * bn * 2
            + rows * 16 * 2
            + rows * bn * 4
            + rows * 64 * 2
        )
    else:
        columns = bn // 2
        ub = (
            p["PART_SLOTS"] * pack * bm * columns * 2
            + 2 * pack * bm * 2  # A scales
            + 2 * pack * columns * 2  # W scales
            + bm * columns * 2  # half coefficients
            + columns * 2  # WS64
            + bm * columns * 4  # FP32 total
            + bm * columns * 2  # BF16 final cast
            + bm * 16 * 2  # BRCB scratch
        )
    assert l1 <= 524288
    assert l0a <= 65536 and l0b <= 65536
    assert l0c <= 131072
    assert ub <= 196608


@pytest.mark.parametrize(
    "options", [dict(m=0), dict(k=129), dict(n=129), dict(group_size=512)]
)
def test_invalid_shape_policy_is_rejected_before_build(options):
    with pytest.raises(ValueError):
        w8a8_policy(**(dict(m=6, n=8192, k=8192) | options))


@pytest.mark.parametrize("multiplier", [0, -1, 129, float("inf"), float("nan")])
def test_invalid_activation_scale_multiplier_is_rejected(multiplier):
    with pytest.raises(ValueError, match="activation_scale_multiplier"):
        w8a8_policy(
            m=6,
            n=8192,
            k=8192,
            group_size=256,
            activation_scale_multiplier=multiplier,
        )


@pytest.mark.parametrize(
    "m, implementation, slots",
    [
        (1, "blocked", 2),
        (4, "blocked", 2),
        (16, "blocked", 2),
        (64, "blocked", 2),
        (256, "blocked", 2),
        (1024, "tiled", 4),
        (4096, "tiled", 4),
        (16385, "blocked", 2),
    ],
)
def test_final_dispatch_including_unbounded_m(m, implementation, slots):
    p = w8a8_policy(m=m, n=8192, k=8192, group_size=256)
    assert p["IMPLEMENTATION"] == implementation
    assert p["BRIDGE_SLOTS"] == slots


@pytest.mark.parametrize("options", [dict(m=2049), dict(n=128)])
def test_tails_use_supported_fallback_geometry(options):
    p = w8a8_policy(**(dict(m=8192, n=8192, k=8192, group_size=256) | options))
    assert p["IMPLEMENTATION"] != "tiled"


@pytest.mark.parametrize("k", [256, 768, 1280, 2304])
def test_short_k_panel_keeps_large_row_geometry(k):
    p = w8a8_policy(m=128, n=5120, k=k, group_size=256)
    assert (p["BM"], p["BN"], p["PACK"]) == (128, 128, 1)
    assert p["IMPLEMENTATION"] == "blocked"


@pytest.mark.parametrize("k", [1280, 2304])
def test_macro_geometry_accepts_incomplete_four_group_panels(k):
    p = w8a8_policy(m=4096, n=8192, k=k, group_size=256)
    assert p["IMPLEMENTATION"] == "tiled"


def test_macro_geometry_uses_full_wave_without_large_square_threshold():
    p = w8a8_policy(m=256, n=5120, k=2304, group_size=256)
    assert p["IMPLEMENTATION"] == "tiled"


def test_narrow_projection_keeps_block_geometry_when_macro_wave_is_sparse():
    p = w8a8_policy(m=1024, n=1792, k=5120, group_size=256)
    assert p["IMPLEMENTATION"] == "blocked"
