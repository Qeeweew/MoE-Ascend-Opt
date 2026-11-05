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


def test_pruned_variants_cover_unchanged_tiling_and_have_reachable_witnesses(tmp_path):
    header = Path(__file__).resolve().parents[2] / "native/quant_grouped_gemm/tiling.h"
    source = tmp_path / "reachability.cpp"
    source.write_text(
        f'#include "{header}"\n'
        + r"""
#include <climits>
#include <set>
#include <tuple>
#include <vector>
using namespace dsv41::gmm;

// Frozen pre-pruning host policy, independent of the reachability proof.
Geometry previous(int k, int n, int bm) {
    Geometry best{};
    int width = n % 128 == 0 ? 128 : 64;
    int pk = k <= 320 ? k : gcd(k, width == 64 ? 512 : 256);
    int bn = width == 128 && n % 256 == 0 ? 256 : width;
    if (bm >= 128) {
        bn = width;
        for (int v = width; v <= 256; v += width)
            if (n % v == 0 && bm * v <= 32768) bn = v;
    }
    bool split_n = (bn / width) % 2 == 0;
    for (int sk = 32; sk <= 1024; sk += 32) {
        if (k % sk || !(pk % sk == 0 || (bm == 16 && !split_n && sk == 2 * pk)))
            continue;
        auto g = tile_geometry(bm, bn, width, sk, k > sk);
        if (!g[STEP_K]) continue;
        g[K] = k; g[N] = n; g[PANEL_K] = pk;
        best = g;
    }
    return best;
}

static_assert(reachable_variant(16, 64, 64, 1024, true));
static_assert(!reachable_variant(16, 64, 64, 96, true));
static_assert(!reachable_variant(256, 256, 128, 32, false));
int main() {
    using Key = std::tuple<int,int,int,int,bool>;
    std::set<Key> compiled, observed;
    for (int bm : {16,128,256})
        for (int bn : {64,128,192,256}) for (int width : {64,128})
            for (int sk = 32; sk <= 1024; sk += 32) for (bool long_k : {false,true})
                if (reachable_variant(bm,bn,width,sk,long_k))
                    compiled.emplace(bm,bn,width,sk,long_k);
    std::vector<int> ks, ns;
    // Exhaustive small dimensions cross all panel/step choices and N residues.
    for (int k = 32; k <= 8192; k += 32) ks.push_back(k);
    for (int n = 64; n <= 768; n += 64) ns.push_back(n);
    // Include the full INT32 boundary and random dimensions far beyond the
    // finite witness range; pruning must never become a matrix-size limit.
    for (int i = 0; i < 32; ++i) ks.push_back(INT_MAX / 32 * 32 - i * 32);
    for (int i = 0; i < 12; ++i) ns.push_back(INT_MAX / 64 * 64 - i * 64);
    uint64_t state = 29;
    for (int i = 0; i < 256; ++i) {
        state = state * 6364136223846793005ull + 1;
        ks.push_back(int(state % (INT_MAX / 32) + 1) * 32);
    }
    for (int bm : {16,128,256}) for (int k : ks) for (int n : ns) {
        auto g = geometry(k,n,bm), old = previous(k,n,bm);
        for (int i = 0; i < Fields; ++i)
            if (g.values[i] != old.values[i]) return 1;
        Key key{bm,int(g[BN]),int(g[PACK_N]),int(g[STEP_K]),k > g[STEP_K]};
        if (!g[STEP_K] || !compiled.count(key)) return 2;
        observed.insert(key);
    }
    return compiled == observed ? 0 : 3;
}
"""
    )
    binary = tmp_path / "reachability"
    subprocess.run(
        ["g++", "-std=c++17", "-O2", str(source), "-o", str(binary)], check=True
    )
    subprocess.run([str(binary)], check=True)


@pytest.mark.parametrize(
    "k,n", [(5120, 4608), (2304, 5120), (5120, 576), (288, 5120), (512, 256)]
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


@pytest.mark.parametrize("encoding", ["legacy", "e8m0", "fp16_high", "fp16", "demangled"])
def test_profiler_local_indices_cannot_mix_weight_formats(tmp_path, encoding):
    # Each kernel numbers its own samples from zero. Deliberately interleave
    # formats in the application and give their device durations distinct values.
    workload, profile = tmp_path / "workload", tmp_path / "profile"
    workload.mkdir()
    records = []
    mx_name = "quant_grouped_gemmILi128ELi256ELi128ELi256ELb1ELb0ELi1EE"
    int_name = "quant_grouped_gemmILi128ELi128ELi128ELi128ELb0ELb1ELi0EE"
    if encoding == "demangled":
        mx_name = "quant_grouped_gemm<128, 256, 128, 256, false, dsv41::gmm::WeightEncoding::Mxfp4E8M0, 1>"
        int_name = "quant_grouped_gemm<128, 256, 128, 256, true, dsv41::gmm::WeightEncoding::Int4Fp16, 1>"
    elif encoding != "legacy":
        value = {"e8m0": 1, "fp16_high": 2, "fp16": 3}[encoding]
        mx_name = f"quant_grouped_gemmILi128ELi256ELi128ELi256ELb0ELN5dsv413gmm14WeightEncodingE{value}ELi1EE"
        int_name = "quant_grouped_gemmILi128ELi128ELi128ELi128ELb1ELN5dsv413gmm14WeightEncodingE0ELi0EE"
    for backend, fmt, us, name in [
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
    ]:
        path = profile / name / "0" / "OpBasicInfo.csv"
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
