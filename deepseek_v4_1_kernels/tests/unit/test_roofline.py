"""PMU hierarchy, actor aggregation, units and unavailable-counter handling."""

import csv

import pytest
from deepseek_v4_1_kernels.benchmarks.roofline import analyze


def write(path, fields, rows):
    with path.open("w") as stream:
        output = csv.writer(stream)
        output.writerow(fields)
        output.writerows(rows)


@pytest.fixture
def profile(tmp_path):
    write(
        tmp_path / "OpBasicInfo.csv",
        ["Op Name", "Task Duration(us)"],
        [["fixture", 10]],
    )
    write(
        tmp_path / "Memory.csv",
        [
            "block_id",
            "sub_block_id",
            "read_main_memory_datas(KB)",
            "write_main_memory_datas(KB)",
        ],
        [[0, "cube", 1, 2], [0, "vector0", 3, 4]],
    )
    write(
        tmp_path / "ArithmeticUtilization.csv",
        ["block_id", "sub_block_id", "aiv_vec_fops"],
        [[0, "vector0", 2**64 - 1]],
    )
    return tmp_path


def test_front_l2_is_never_relabelled_hbm(profile):
    report = analyze(
        profile,
        useful_flops=1000,
        cube_flops=4000,
        precision="fixture",
        peak_tflops=5,
        front_l2_reference_gbs=1024,
    )
    measured = report["measured"]
    assert measured["front_l2_read_bytes"] == 4096
    assert measured["front_l2_write_bytes"] == 6144
    assert measured["front_l2_gbs"] == pytest.approx(1.024)
    assert measured["useful_flops_per_front_l2_byte"] == pytest.approx(1000 / 10240)
    assert measured["useful_tflops"] == pytest.approx(0.0001)
    assert report["roofs"]["modeled_reference_time_us"] == pytest.approx(0.01)
    assert report["measured_hbm_bytes"] is None
    assert "aiv_vec_fops" not in report["pmu"]["ArithmeticUtilization"]["aiv"]


def test_unknown_roofs_stay_unknown(profile):
    report = analyze(profile, useful_flops=1000)
    assert report["roofs"]["modeled_reference_time_us"] is None
    assert report["roofs"]["front_l2_transfer_reference_us"] is None


def test_corrupt_vector_precision_ratio_is_unavailable(profile):
    write(
        profile / "ArithmeticUtilization.csv",
        ["sub_block_id", "aiv_vec_fp32_ratio", "aiv_vec_fp16_ratio"],
        [["vector0", 579446272, 0.5]],
    )
    report = analyze(profile, useful_flops=1000)
    counters = report["pmu"]["ArithmeticUtilization"]["aiv"]
    assert "aiv_vec_fp32_ratio" not in counters
    assert counters["aiv_vec_fp16_ratio"]["mean"] == 0.5


@pytest.mark.parametrize("actor", ["cube", "vector_fp32"])
def test_missing_work_ledger_is_unknown_even_with_a_reference(profile, actor):
    reference = (
        "cube_reference_tflops" if actor == "cube" else "vector_reference_tflops"
    )
    work = "cube_flops" if actor == "cube" else "vector_flops"
    time = (
        "cube_compute_reference_us" if actor == "cube" else "vector_fp32_reference_us"
    )
    unknown = analyze(profile, useful_flops=1000, **{reference: 2})
    assert unknown["independent_ledger"][f"issued_{actor}_flops"] is None
    assert unknown["measured"][f"issued_{actor}_tflops"] is None
    assert unknown["roofs"][time] is None
    known_zero = analyze(profile, useful_flops=1000, **{reference: 2, work: 0})
    assert known_zero["measured"][f"issued_{actor}_tflops"] == 0
    assert known_zero["roofs"][time] == 0


def test_missing_traffic_is_not_reported_as_zero(profile):
    write(
        profile / "Memory.csv",
        ["sub_block_id", "read_main_memory_datas(KB)", "write_main_memory_datas(KB)"],
        [["vector0", "NA", "NA"]],
    )
    with pytest.raises(ValueError, match="unavailable"):
        analyze(profile, useful_flops=1000)


def test_vector_reference_is_independent_of_cube_precision(profile):
    report = analyze(
        profile,
        useful_flops=1000,
        cube_flops=2000,
        peak_tflops=10,
        vector_flops=3000,
        vector_reference_tflops=2,
        front_l2_reference_gbs=10000,
    )
    assert report["independent_ledger"]["issued_vector_fp32_flops"] == 3000
    assert report["roofs"]["cube_compute_lower_bound_us"] == pytest.approx(0.0002)
    assert report["roofs"]["vector_fp32_reference_us"] == pytest.approx(0.0015)
    assert report["roofs"]["modeled_reference_time_us"] == pytest.approx(0.0015)


@pytest.mark.parametrize(
    "field",
    [
        "peak_tflops",
        "front_l2_reference_gbs",
        "vector_reference_tflops",
        "cube_reference_tflops",
    ],
)
@pytest.mark.parametrize("value", [0, -1, float("inf"), float("nan")])
def test_invalid_reference_ceiling_is_rejected(profile, field, value):
    with pytest.raises(ValueError, match="positive finite"):
        analyze(profile, useful_flops=1000, **{field: value})


@pytest.mark.parametrize("field", ["useful_flops", "cube_flops", "vector_flops"])
@pytest.mark.parametrize("value", [-1, float("inf"), float("nan")])
def test_invalid_work_counts_are_rejected(profile, field, value):
    with pytest.raises(ValueError, match="work counts"):
        analyze(profile, **{"useful_flops": 1000, field: value})


def test_empirical_cube_reference_is_not_a_theoretical_bound(profile):
    report = analyze(
        profile, useful_flops=1000, cube_flops=2000, cube_reference_tflops=4
    )
    assert report["roofs"]["cube_compute_lower_bound_us"] is None
    assert report["roofs"]["cube_compute_reference_us"] == pytest.approx(0.0005)
    assert report["roofs"]["modeled_reference_time_us"] == pytest.approx(0.0005)
    with pytest.raises(ValueError, match="theoretical Cube peak"):
        analyze(profile, useful_flops=1000, peak_tflops=5, cube_reference_tflops=4)
