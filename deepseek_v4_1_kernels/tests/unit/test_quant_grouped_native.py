"""Native geometry budgets and per-kernel profiler sequence accounting."""

import argparse
import json
import math

import pytest

from deepseek_v4_1_kernels.benchmarks.quant_grouped_gemm import (
    compare_records,
    panel_weight_traffic,
    summarize,
)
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
        assert 2 * code_bytes + 3 * scale_bytes + 2 * decoded + 2 * mk * width + 512 <= 192 * 1024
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
    from types import SimpleNamespace
    from unittest.mock import Mock

    import torch

    from deepseek_v4_1_kernels.ops import quant_grouped_gemm as gmm
    from deepseek_v4_1_kernels.runtime import native

    op = object.__new__(gmm.NativeGroupedGemm)
    op.k, op.n, op.experts, op.cores = 32, 64, 2, 20
    op.device, op.weight_format, op.adaptive = torch.device("cpu"), "int4", True
    params = geometry(32, 64)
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
    op.bind(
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


@pytest.mark.parametrize("encoding", ["legacy", "e8m0", "fp16_high", "fp16", "demangled", "runtime", "encoding_template"])
def test_profiler_local_indices_cannot_mix_weight_formats(tmp_path, encoding):
    # Each kernel numbers its own samples from zero. Deliberately interleave
    # formats in the application and give their device durations distinct values.
    workload, profile = tmp_path / "workload", tmp_path / "profile"
    workload.mkdir()
    records = []
    mx_name = "quant_grouped_gemmILi128ELi256ELi128ELi256ELb1ELb0ELi1EE"
    int_name = "quant_grouped_gemmILi128ELi128ELi128ELi128ELb0ELb1ELi0EE"
    if encoding == "runtime":
        mx_name = int_name = "quant_grouped_gemm_bm128_bn128"
    elif encoding == "encoding_template":
        mx_name = "quant_grouped_gemm_bm128_bn128ILN5dsv413gmm14WeightEncodingE1EE"
        int_name = "quant_grouped_gemm_bm128_bn128ILN5dsv413gmm14WeightEncodingE0EE"
    elif encoding == "demangled":
        mx_name = "quant_grouped_gemm<128, 256, 128, 256, false, dsv41::gmm::WeightEncoding::Mxfp4E8M0, 1>"
        int_name = "quant_grouped_gemm<128, 256, 128, 256, true, dsv41::gmm::WeightEncoding::Int4Fp16, 1>"
    elif encoding != "legacy":
        value = {"e8m0": 1, "fp16_high": 2, "fp16": 3}[encoding]
        mx_name = f"quant_grouped_gemmILi128ELi256ELi128ELi256ELb0ELN5dsv413gmm14WeightEncodingE{value}ELi1EE"
        int_name = "quant_grouped_gemmILi128ELi128ELi128ELi128ELb1ELN5dsv413gmm14WeightEncodingE0ELi0EE"
    counters = {}
    sequence = [
        (
            "native",
            "mxfp4",
            10,
            mx_name,
        ),
        ("ascendflow", "int4", 40, "int4_grouped_gemm"),
        (
            "native",
            "int4",
            20,
            int_name,
        ),
        ("ascendflow", "mxfp4", 30, "mxfp4_grouped_gemm"),
    ]
    expected = [10, 40, 20, 30]
    if encoding in ("runtime", "encoding_template"):
        sequence += [
            ("native", "mxfp4", 70, mx_name),
            ("native", "mxfp4", 50, mx_name.replace("_bm128", "_bm16")),
            ("native", "int4", 60, int_name.replace("_bm128", "_bm16")),
        ]
        expected += [70, 50, 60]
    for backend, fmt, us, name in sequence:
        index = counters.get(name, 0)
        counters[name] = index + 1
        path = profile / name / str(index) / "OpBasicInfo.csv"
        path.parent.mkdir(parents=True)
        import csv

        with path.open("w") as file:
            writer = csv.writer(file)
            writer.writerow(["Op Name", "Task Duration(us)"])
            writer.writerow([name, us])
        records.append(
            dict(
                backend=backend,
                format=fmt,
                k=64,
                n=128,
                rows=6,
                active=6,
                bm=16 if "_bm16_" in name else 128, bn=128,
                unique_weight_bytes=27648,
                issued_weight_bytes=27648,
                useful_flops=98304,
            )
        )
    (workload / "workload.json").write_text(
        json.dumps(dict(status="passed", records=records, peak_fp16_TFLOPS=294.912))
    )
    summarize(argparse.Namespace(output=workload, profile=profile))
    result = json.loads((workload / "profile.json").read_text())
    assert [r["task_us"] for r in result["records"]] == expected


@pytest.mark.parametrize("samples", [7, 8])
def test_comparison_cannot_report_launch_order_penalty_as_a_kernel_regression(samples):
    records = []
    for sample in range(samples):
        for backend in ("native", "ascendflow"):
            # Identical kernels, but whichever runs first pays the same cold-start cost.
            first = (backend == "native") == (sample % 2 == 0)
            us = 100 + 20 * first
            records.append(
                dict(
                    k=32,
                    n=64,
                    rows=48,
                    active=48,
                    format="int4",
                    backend=backend,
                    sample=sample,
                    task_us=us,
                    unique_weight_GB_s=1000 / us,
                    issued_weight_GB_s=1000 / us,
                    useful_MFU=10 / us,
                )
            )
    if samples % 2:
        with pytest.raises(ValueError, match="both launch orders"):
            compare_records(records)
    else:
        assert compare_records(records)[0]["speedup"] == 1.0
