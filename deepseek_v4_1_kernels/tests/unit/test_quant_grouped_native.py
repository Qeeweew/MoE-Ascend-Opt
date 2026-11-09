"""Native geometry budgets and per-kernel profiler sequence accounting."""

import math

import pytest
from deepseek_v4_1_kernels.benchmarks.traffic import panel_weight_traffic
from deepseek_v4_1_kernels.ops.quant_grouped_gemm import (
    geometry,
    select_geometry,
)


@pytest.mark.parametrize(
    "k,n", [(5120, 4608), (2304, 5120), (5120, 576), (288, 5120), (320, 256), (512, 256)]
)
def test_native_geometries_fit_real_arch22_budgets(k, n):
    previous_pack = None
    for bm in (16, 128, 256):
        p = geometry(k, n, block_m=bm)
        pk, sk, bn, ck = [p[key] for key in ("PANEL_K", "STEP_K", "BN", "CK")]
        assert previous_pack in (None, pk)
        previous_pack = pk
        assert 4 * sk * (bm + bn) <= 512 * 1024
        assert 4 * ck * max(bm, bn) <= 64 * 1024
        assert 4 * bm * bn <= 128 * 1024
        width = p["PACK_N"]
        parts = bn // width
        rows = sk // 2 if parts % 2 else sk
        parts = parts if parts % 2 else parts // 2
        mk = p["MICRO_K"]
        code_bytes = parts * rows * width // 2
        scale_bytes = parts * math.ceil(rows / 32) * width * 2
        # Minimum live output is one microtile or the whole short panel.
        # The full fixed address map is also checked by device static_assert.
        decoded = min(parts * rows * width * 2, 2 * mk * width)
        assert 2 * code_bytes + 2 * scale_bytes + 2 * decoded + 2 * mk * width + 512 <= 192 * 1024 - 256
        assert mk >= 32 and mk % 32 == 0


def test_joined_compute_panel_preserves_storage_and_fits_l1():
    small = geometry(5120, 576)
    assert (small["BM"], small["BN"], small["PANEL_K"], small["STEP_K"]) == (
        16,
        64,
        512,
        1024,
    )
    for k, n, bm in (
        (0, 64, 16), (48, 64, 16), (32, 96, 16), (32, 64, 17),
        (32, 64, 32), (32, 64, 64),
    ):
        with pytest.raises(ValueError):
            geometry(k, n, block_m=bm)


def test_odd_group32_k_split_counts_shared_scale_reads():
    traffic = panel_weight_traffic([1, 0], 288, 128, 256, dict(STEP_K=288, BN=128))
    assert traffic["unique_scale_bytes"] == 9 * 128 * 2
    assert traffic["issued_scale_bytes"] == 2 * 5 * 128 * 2
    assert traffic["unique_weight_bytes"] == 20736
    assert traffic["issued_weight_bytes"] == 20992


@pytest.mark.parametrize(
    "k,n",
    [
        (k, n)
        for k in (96, 288, 768, 2048, 5120)
        for n in (192, 320, 704, 960, 1536, 4096)
    ],
)
def test_generic_policy_preserves_storage_and_resource_limits(k, n):
    for bm in (16, 128, 256):
        p = geometry(k, n, block_m=bm)
        assert n % p["BN"] == 0
        assert p["BN"] % p["PACK_N"] == 0
        assert 4 * p["BM"] * p["BN"] <= 128 * 1024
        assert 4 * p["STEP_K"] * (p["BM"] + p["BN"]) <= 512 * 1024


def test_row_bounds_select_fixed_gemv_or_compact_m_without_route_scan():
    for mean, bound, expected in [
        (0, 0, 16),
        (1, 6, 16),
        (16, 16, 16),
        (1, 128, 128),
        (31, 31, 128),
        (32, 64, 128),
        (127, 256, 128),
    ]:
        result = select_geometry(
            5120, 4608, rows=4096, mean=mean, bound=bound, cores=20
        )
        assert result["BM"] == expected
    for mean, expected in [(1, 16), (32, 128), (64, 128)]:
        assert (
            select_geometry(5120, 576, rows=4096, mean=mean, bound=256, cores=20)["BM"]
            == expected
        )
    for mean, bound in [(float("nan"), 16), (-1, 16), (1, 4097)]:
        with pytest.raises(ValueError):
            select_geometry(5120, 4608, rows=4096, mean=mean, bound=bound, cores=20)


def test_compact_allocation_keeps_tiling_budget_separate(monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from unittest.mock import Mock

    import torch
    from deepseek_v4_1_kernels.ops import quant_grouped_gemm as gmm
    from deepseek_v4_1_kernels.runtime import native

    op = object.__new__(gmm.NativeGroupedGemm)
    op.k, op.n, op.experts, op.cores = 32, 64, 2, 20
    op.device, op.weight_format, op.adaptive = torch.device("cpu"), "int4", True
    params = geometry(32, 64)
    dispatcher, prepare = Mock(), Mock()
    monkeypatch.setattr(native, "load_library", lambda: SimpleNamespace(
        quant_gmm=dispatcher, prepare_quant_gmm=prepare,
    ))
    monkeypatch.setattr(torch.npu, "device", lambda device: nullcontext())
    select = Mock(return_value=params)
    monkeypatch.setattr(gmm, "select_geometry", select)
    checked = {}

    def check(value, dtype, shape, device, name):
        assert value.dtype == dtype and value.device == device and value.is_contiguous()
        assert shape is None or tuple(value.shape) == tuple(shape)
        checked[name] = shape

    monkeypatch.setattr(native, "check_tensor", check)
    monkeypatch.setattr(
        torch.npu, "current_stream", lambda device: SimpleNamespace(npu_stream=7)
    )
    x, out = torch.empty(3, 32).half(), torch.empty(3, 64).half()
    packed, scales = torch.empty(2, 256, dtype=torch.int32), torch.empty(2, 64).half()
    routes = torch.zeros(12, dtype=torch.int64)
    workspace = torch.empty(op.cores * 2 * params["BN"] * params["STEP_K"]).half()
    invoke = op.bind(
        x,
        packed,
        scales,
        routes,
        out=out,
        max_expert_rows=3,
        mean_expert_rows=16,
        tiling_rows=32,
        workspace=workspace,
    )
    select.assert_called_once_with(32, 64, rows=32, mean=16, bound=3, cores=20)
    assert checked["input"] == (3, 32) and checked["output"] == (3, 64)
    prepare.assert_called_once()
    dispatcher.assert_not_called()
    invoke()
    dispatcher.assert_called_once()
    assert prepare.call_count == 1
    with pytest.raises(ValueError, match="row bounds"):
        op.bind(x, packed, scales, routes, out=out, tiling_rows=2, workspace=workspace)


def test_removing_unused_bms_preserves_automatic_selection():
    for k, n in ((5120, 576), (288, 5120), (5120, 4608), (2304, 5120), (224, 320)):
        gs = {bm: geometry(k, n, block_m=bm) for bm in (16, 128, 256)}
        for rows in (4096, 393216):
            for mean in (0, 1, 16, 17, 31, 32, 63, 64, 127, 128, 129, 255, 256, 512):
                for bound in (16, 31, 32, 128, rows):
                    clipped = min(mean, bound)
                    # Frozen five-BM policy: 32/64 always redirected to 128.
                    bm = max(v for v in (16, 32, 64, 128, 256) if v <= max(16, clipped))
                    if bm < 128:
                        wide = gs[128]["BM"] * gs[128]["BN"] == 32768
                        expected = 128 if bound > 16 and (wide or bm >= 32) else bm
                    else:
                        active = max(1, min(rows, math.ceil(rows / max(1, clipped))))

                        def work(bm):
                            g = gs[bm]
                            tiles = active * math.ceil(clipped / bm) * (n / g["BN"])
                            cube = bm * g["BN"] * k / 4096
                            operands = k * (bm + g["BN"]) / 64
                            orientation = bm if active <= 20 or 2 * k > n else g["BN"]
                            return math.ceil(tiles / 20) * max(cube, operands), -orientation

                        expected = min((128, 256), key=work)
                    assert select_geometry(
                        k, n, rows=rows, mean=mean, bound=bound, cores=20
                    )["BM"] == expected


@pytest.mark.parametrize("k", [512, 2048])
def test_low_expert_occupancy_reuses_panels_without_changing_storage(k):
    short = select_geometry(k, 8192, rows=256, mean=256, bound=256, cores=20)
    steady = select_geometry(k, 8192, rows=393216, mean=512, bound=512, cores=20)
    assert short["BM"] == 256 and steady["BM"] == 128
    assert (short["PACK_N"], short["PANEL_K"]) == (
        steady["PACK_N"],
        steady["PANEL_K"],
    )
