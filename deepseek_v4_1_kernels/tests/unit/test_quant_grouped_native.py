"""Native geometry budgets and per-kernel profiler sequence accounting."""

import argparse
import json
import math

import pytest
from deepseek_v4_1_kernels.benchmarks.quant_grouped_gemm import (
    panel_weight_traffic,
    summarize,
)
from deepseek_v4_1_kernels.builders import quant_grouped_gemm as builder
from deepseek_v4_1_kernels.builders.quant_grouped_gemm import configuration, geometry
from deepseek_v4_1_kernels.ops.quant_grouped_gemm import (
    NativeGroupedGemm,
    select_geometry,
)


@pytest.mark.parametrize(
    "k,n", [(5120, 4608), (2304, 5120), (5120, 576), (288, 5120), (512, 256)]
)
def test_native_geometries_fit_real_arch22_budgets(k, n):
    previous_pack = None
    for bm in (16, 32, 64, 128, 256):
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
        for key, correction_vectors in (("MICRO_K", 1), ("MICRO_K_MXFP4", 3)):
            mk = p[key]
            base = parts * (rows * width + 4 * math.ceil(rows / 32) * width) + 1536
            assert (
                base + 2 * correction_vectors * mk * width + 2 * parts * rows * width
                <= 192 * 1024
            )
            decode_rows = rows * parts if rows % 32 == 0 else rows
            assert decode_rows % mk == 0 and (mk == 16 or mk % 32 == 0)


def test_joined_compute_panel_preserves_storage_and_fits_l1():
    p = geometry(5120, 4608, block_n=128, step_k=512)
    assert (p["PANEL_K"], p["STEP_K"], p["BN"]) == (256, 512, 128)
    assert 4 * 512 * (16 + 128) <= 512 * 1024
    for sk in (0, -32, 48, 1024):
        with pytest.raises(ValueError):
            geometry(5120, 4608, block_n=128, step_k=sk)
    small, alternate = configuration(5120, 576)
    assert alternate is None
    assert (small["BM"], small["BN"], small["PANEL_K"], small["STEP_K"]) == (
        16,
        64,
        512,
        1024,
    )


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
    for bm in (16, 32, 64, 128, 256):
        p, alternate = configuration(k, n, block_m=bm)
        assert alternate is None
        assert n % p["BN"] == 0
        assert p["BN"] % p["PACK_N"] == 0
        assert 4 * p["BM"] * p["BN"] <= 128 * 1024
        assert 4 * p["STEP_K"] * (p["BM"] + p["BN"]) <= 512 * 1024


def test_row_bounds_select_fixed_gemv_or_compact_m_without_route_scan():
    geometries = {bm: geometry(5120, 4608, block_m=bm) for bm in (16, 32, 64, 128, 256)}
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
            geometries, rows=4096, mean=mean, bound=bound, cores=20
        )
        assert result["BM"] == expected
    narrow = {bm: geometry(5120, 576, block_m=bm) for bm in (16, 32, 64, 128, 256)}
    for mean, expected in [(1, 16), (32, 128), (64, 128)]:
        assert (
            select_geometry(narrow, rows=4096, mean=mean, bound=256, cores=20)["BM"]
            == expected
        )
    for mean, bound in [(float("nan"), 16), (-1, 16), (1, 4097)]:
        with pytest.raises(ValueError):
            select_geometry(geometries, rows=4096, mean=mean, bound=bound, cores=20)


def test_prepared_family_requires_explicit_build(tmp_path, monkeypatch):
    monkeypatch.setenv("DSV41_QUANT_GMM_DIR", str(tmp_path))
    monkeypatch.setattr(
        builder, "build", lambda *a, **kw: pytest.fail("implicit build")
    )
    with pytest.raises(RuntimeError, match="Prebuild"):
        NativeGroupedGemm.prepared(5120, 4608, experts=48)


@pytest.mark.parametrize("k", [512, 2048])
def test_low_expert_occupancy_reuses_panels_without_changing_storage(k):
    geometries = {bm: geometry(k, 8192, block_m=bm) for bm in (16, 32, 64, 128, 256)}
    short = select_geometry(geometries, rows=256, mean=256, bound=256, cores=20)
    steady = select_geometry(
        geometries, rows=393216, mean=512, bound=512, cores=20
    )
    assert short["BM"] == 256 and steady["BM"] == 128
    assert (short["PACK_N"], short["PANEL_K"]) == (
        steady["PACK_N"],
        steady["PANEL_K"],
    )


def test_launch_aliases_only_output_and_reuses_stream_workspace(monkeypatch):
    from types import SimpleNamespace

    import torch
    from deepseek_v4_1_kernels.ops.quant_grouped_gemm import NativeQuantGroupedGemm

    op = NativeQuantGroupedGemm.__new__(NativeQuantGroupedGemm)
    op.params = dict(K=64, N=64, BM=128, BN=64, STEP_K=32)
    op.cores, op.device, op.metadata, op.weight_format = (
        1,
        torch.device("cpu"),
        True,
        "int4",
    )
    op.workspaces, op.output_alias_offset, op.manifest = {}, 1 << 40, "fixture"
    launches = []
    op.launch = lambda *args: launches.append(args)
    monkeypatch.setattr(
        torch.npu, "current_stream", lambda *args: SimpleNamespace(npu_stream=7)
    )
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: False)
    x = torch.empty(6, 64, dtype=torch.float16, device="cpu")
    p = torch.empty(2, 512, dtype=torch.int32, device="cpu")
    s = torch.empty(2, 128, dtype=torch.float16, device="cpu")
    routes = torch.empty(12, dtype=torch.int64, device="cpu")
    out = torch.empty(6, 64, dtype=torch.float16, device="cpu")
    invoke = op.bind(x, p, s, routes, out=out)
    again = op.bind(x, p, s, routes, out=out)
    assert again.workspace is invoke.workspace
    invoke()
    assert launches[0][2:6] == tuple(t.data_ptr() for t in (x, p, s, routes))
    assert launches[0][6] == out.data_ptr() + op.output_alias_offset
    assert launches[0][7] == invoke.workspace.data_ptr()
    monkeypatch.setattr(
        torch.npu, "current_stream", lambda *args: SimpleNamespace(npu_stream=8)
    )
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="warm native workspace"):
        op.bind(x, p, s, routes, out=out)


def test_family_identity_and_each_binary_are_checked_before_startup(tmp_path):
    import hashlib
    from pathlib import Path

    path, identity = builder.family_path(tmp_path, k=512, n=256)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(identity))
    for bm, member in identity["members"].items():
        params, source, artifact = builder._artifact(
            tmp_path, k=512, n=256, block_m=int(bm)
        )
        artifact.mkdir(parents=True)
        library = artifact / "test.so"
        library.write_bytes(b"binary fixture")
        Path(member).write_text(
            json.dumps(
                dict(
                    source,
                    params=params,
                    abi=1,
                    library=str(library),
                    sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
                )
            )
        )
    assert builder.verify_family(tmp_path, k=512, n=256) == path
    library.write_bytes(b"changed binary")
    with pytest.raises(ValueError, match="immutable native library"):
        builder.verify_family(tmp_path, k=512, n=256)


def test_profiler_local_indices_cannot_mix_weight_formats(tmp_path):
    # Each kernel numbers its own samples from zero. Deliberately interleave
    # formats in the application and give their device durations distinct values.
    workload, profile = tmp_path / "workload", tmp_path / "profile"
    workload.mkdir()
    records = []
    for backend, fmt, us, name in [
        ("native", "mxfp4", 10, "quant_grouped_gemmILb0E"),
        ("ascendflow", "int4", 40, "int4_grouped_gemm"),
        ("native", "int4", 20, "quant_grouped_gemmILb1E"),
        ("ascendflow", "mxfp4", 30, "mxfp4_grouped_gemm"),
    ]:
        path = profile / name / "0" / "OpBasicInfo.csv"
        path.parent.mkdir(parents=True)
        path.write_text(f"Op Name,Task Duration(us)\n{name},{us}\n")
        records.append(
            dict(
                backend=backend,
                format=fmt,
                k=64,
                n=128,
                rows=6,
                active=6,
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
    assert [r["task_us"] for r in result["records"]] == [10, 40, 20, 30]
