"""Task attribution must reject contamination, missing work and invalid data."""

import csv
import json

import pytest

from deepseek_v4_1_kernels.benchmarks.msprof import analyze
from deepseek_v4_1_kernels.benchmarks.workload import sample_order


@pytest.fixture
def capture(tmp_path):
    rows, launches = [], []
    task_id = 10
    for pair, name in sample_order(("baseline", "candidate"), 4):
        before = task_id
        for kernel, duration in (("load", 2 if name == "baseline" else 1), ("compute", 3)):
            # Real traces include non-contiguous IDs, other devices/streams and
            # setup kernels. None can be selected by a last-N heuristic here.
            task_id += 2
            for device, stream, us in ((7, 3, duration), (7, 4, 999), (6, 3, 999)):
                rows.append({"Device_id": device, "Stream ID": stream, "Task ID": task_id,
                             "Op Name": kernel, "Task Type": "AI_VECTOR_CORE",
                             "Task Start Time(us)": task_id * 1000, "Task Duration(us)": us})
        launches.append(dict(pair=pair, variant=name, stream_id=3, stages=[dict(
            name="pipeline", before_task_id=before, last_task_id=task_id,
            expected_tasks=[dict(name=name, kind="AI_VECTOR_CORE") for name in ("load", "compute")],
        )]))
    plan = dict(schema=2, validation="passed", profiler_device_id=7,
                physical=7, variants=["baseline", "candidate"], seed=6241, warmup=16, samples_per_variant=4,
                launches=launches, ledger={}, artifact={}, case={"op": "pipeline"})
    return tmp_path, rows, plan


def report(capture):
    directory, rows, plan = capture
    with (directory / "op_summary_test.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    path = directory / "plan.json"
    path.write_text(json.dumps(plan))
    return analyze(directory, path)


def test_device_stream_boundaries_and_explicit_pairs(capture):
    result = report(capture)
    assert result["median_us"] == {"baseline": 5, "candidate": 4}
    assert result["paired_delta_pct"] == -20
    assert all(stages[0]["kernel_us"] == [1, 3] for stages in result["stages"]["candidate"])


@pytest.mark.parametrize("mutation, message", [
    ("missing", "does not contain"),
    ("extra", "expected 2 tasks, found 3"),
    ("wrong_name", "unexpected device task"),
    ("wrong_type", "unexpected device task"),
    ("duplicate", "ambiguous task identity"),
    ("missing_sample", "missing, duplicate or out-of-order"),
    ("wrong_order", "missing, duplicate or out-of-order"),
    ("failed_validation", "validation did not pass"),
    ("reused", "reused by multiple samples"),
])
def test_invalid_capture_fails(capture, mutation, message):
    _, rows, plan = capture
    if mutation == "missing":
        rows[:] = [row for row in rows if row["Task ID"] != 14]
    elif mutation == "extra":
        rows.append({**rows[0], "Task ID": 11, "Op Name": "allocation"})
    elif mutation == "wrong_name":
        rows[0]["Op Name"] = "unrelated_kernel"
    elif mutation == "wrong_type":
        rows[0]["Task Type"] = "MEMCPY_ASYNC"
    elif mutation == "duplicate":
        rows.append(rows[0].copy())
    elif mutation == "missing_sample":
        plan["launches"].pop()
    elif mutation == "wrong_order":
        plan["launches"].reverse()
    elif mutation == "failed_validation":
        plan["validation"] = "failed"
    elif mutation == "reused":
        plan["launches"][1]["stages"] = plan["launches"][0]["stages"]
    with pytest.raises(ValueError, match=message):
        report(capture)


@pytest.mark.parametrize("invalid", ["nan", "inf", "-1", "0"])
def test_invalid_kernel_duration_is_not_a_measurement(capture, invalid):
    capture[1][0]["Task Duration(us)"] = invalid
    with pytest.raises(ValueError, match="invalid kernel duration"):
        report(capture)


def test_single_variant_has_no_regression_verdict(capture):
    _, _, plan = capture
    plan["variants"] = ["baseline"]
    plan["launches"] = [item for item in plan["launches"] if item["variant"] == "baseline"]
    result = report(capture)
    assert result["median_us"] == {"baseline": 5}
    assert "paired_delta_pct" not in result


def test_task_id_wrap_is_rejected(capture):
    capture[2]["launches"][0]["stages"][0]["before_task_id"] = 65535
    with pytest.raises(ValueError, match="device task boundary"):
        report(capture)
