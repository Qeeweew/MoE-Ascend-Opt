"""Performance qualification must expose a slower task even when totals improve."""

import json

import pytest

from deepseek_v4_1_kernels.benchmarks.compare import compare_pairs


def captures(tmp_path):
    paths = []
    for name, times in (("before", [10, 10]), ("after", [5, 11])):
        stage = dict(name="operation", kernel_us=times, device_task_sum_us=sum(times),
                     tasks=[{"Task Type": "AI_VECTOR_CORE"}] * 2)
        report = dict(case={"rows": 6}, physical=7, method="ordinary msprof Task Duration(us)",
                      ledger={}, seed=6241, warmup=16, artifact={"identity": name}, stages={"native": [[stage], [stage]]})
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(report))
        paths.append(path)
    return paths


def test_task_regression_is_visible_despite_faster_sum(tmp_path):
    result = compare_pairs([captures(tmp_path)])
    change = result["contexts"][0]["changes"]
    assert not change["operation/sum"]["needs_review"]
    assert change["operation/task1"]["needs_review"]
    assert result["needs_review"]
    assert change["operation/task1"]["delta_pct"] == [10, 10]


def test_incompatible_captures_are_not_paired(tmp_path):
    before, after = captures(tmp_path)
    report = json.loads(after.read_text())
    report["case"]["rows"] = 129
    after.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="case"):
        compare_pairs([(before, after)])


def test_incompatible_host_placement_is_not_paired(tmp_path):
    before, after = captures(tmp_path)
    report = json.loads(after.read_text())
    report["host_cpu_affinity"] = [48, 49, 50, 51]
    after.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="host_cpu_affinity"):
        compare_pairs([(before, after)])


@pytest.mark.parametrize("field,value", [("seed", 42), ("warmup", 32)])
def test_sampling_context_must_match(tmp_path, field, value):
    before, after = captures(tmp_path)
    report = json.loads(after.read_text())
    report[field] = value
    after.write_text(json.dumps(report))
    with pytest.raises(ValueError, match=field):
        compare_pairs([(before, after)])


def test_unknown_seed_is_not_a_matched_capture(tmp_path):
    paths = captures(tmp_path)
    for path in paths:
        report = json.loads(path.read_text())
        del report["seed"]
        path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="recorded seed"):
        compare_pairs([paths])
