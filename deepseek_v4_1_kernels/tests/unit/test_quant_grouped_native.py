"""Native geometry budgets and per-kernel profiler sequence accounting."""

import argparse
import json
import math
import subprocess
from pathlib import Path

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


def test_runtime_task_division_covers_32_bit_boundary_and_64_bit_fallback(tmp_path):
    header = Path(__file__).resolve().parents[2] / "native/quant_grouped_gemm/tiling.h"
    source = tmp_path / "division.cpp"
    source.write_text(
        f'#include "{header}"\n'
        + r"""
int main() {
    uint64_t state = 17;
    for (uint32_t d : {1u, 2u, 3u, 5u, 7u, 11u, 20u, 31u, 32u, 33u, 64u,
                       257u, 65535u, 1048573u, 2147483647u, 4294967295u}) {
        auto fast = dsv41::gmm::make_divisor(d);
        for (uint64_t n : {0ull, 1ull, 4294967294ull, 4294967295ull, 4294967296ull,
                           4294967297ull, 9223372036854775807ull})
            if (fast.divide(n) != n / d) return 1;
        for (int i = 0; i < 10000; ++i) {
            state = state * 6364136223846793005ull + 1;
            uint64_t n = i & 1 ? uint32_t(state) : state;
            if (fast.divide(n) != n / d) return 2;
        }
    }
}
"""
    )
    # std::initializer_list is only used by this independent test driver.
    source.write_text("#include <initializer_list>\n" + source.read_text())
    binary = tmp_path / "division"
    subprocess.run(
        ["g++", "-std=c++17", "-O2", str(source), "-o", str(binary)], check=True
    )
    subprocess.run([str(binary)], check=True)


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
    small = geometry(5120, 576)
    assert (small["BM"], small["BN"], small["PANEL_K"], small["STEP_K"]) == (
        16,
        64,
        512,
        1024,
    )
    for k, n, bm in ((0, 64, 16), (48, 64, 16), (32, 96, 16), (32, 64, 17)):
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
    for bm in (16, 32, 64, 128, 256):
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


@pytest.mark.parametrize("k", [512, 2048])
def test_low_expert_occupancy_reuses_panels_without_changing_storage(k):
    short = select_geometry(k, 8192, rows=256, mean=256, bound=256, cores=20)
    steady = select_geometry(k, 8192, rows=393216, mean=512, bound=512, cores=20)
    assert short["BM"] == 256 and steady["BM"] == 128
    assert (short["PACK_N"], short["PANEL_K"]) == (
        steady["PACK_N"],
        steady["PANEL_K"],
    )


def test_profiler_local_indices_cannot_mix_weight_formats(tmp_path):
    # Each kernel numbers its own samples from zero. Deliberately interleave
    # formats in the application and give their device durations distinct values.
    workload, profile = tmp_path / "workload", tmp_path / "profile"
    workload.mkdir()
    records = []
    for backend, fmt, us, name in [
        (
            "native",
            "mxfp4",
            10,
            "quant_grouped_gemmILi128ELi256ELi128ELi256ELb1ELb0ELi1EE",
        ),
        ("ascendflow", "int4", 40, "int4_grouped_gemm"),
        (
            "native",
            "int4",
            20,
            "quant_grouped_gemmILi128ELi128ELi128ELi128ELb0ELb1ELi0EE",
        ),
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
