"""CPU-only analysis of ordinary msprof device tasks and recorded boundaries."""

from __future__ import annotations

import argparse
import bisect
import csv
import fnmatch
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

from .workload import PLAN_SCHEMA, sample_order


def _duration(row):
    value = float(row["Task Duration(us)"])
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"invalid kernel duration: {row}")
    return value


def _load_tasks(profile, device):
    files = list(Path(profile).rglob("op_summary_*.csv"))
    if len(files) != 1:
        raise ValueError(f"one ordinary msprof op_summary CSV required: {files}")
    streams = defaultdict(dict)
    required = {"Device_id", "Stream ID", "Task ID", "Op Name", "Task Type",
                "Task Duration(us)"}
    with files[0].open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        if not required <= set(reader.fieldnames or ()):
            raise ValueError(f"missing msprof columns: {required - set(reader.fieldnames or ())}")
        for row in reader:
            if int(row["Device_id"]) != device:
                continue
            stream, task = int(row["Stream ID"]), int(row["Task ID"])
            if task in streams[stream]:
                raise ValueError(f"ambiguous task identity: device={device}, {stream=}, {task=}")
            streams[stream][task] = row
    if not streams:
        raise ValueError(f"no device tasks for recorded profiler device {device}")
    return files[0], streams


def analyze(profile: Path, plan_path: Path):
    plan = json.loads(Path(plan_path).read_text())
    if not isinstance(plan, dict) or plan.get("schema") != PLAN_SCHEMA:
        raise ValueError("task-boundary plan schema 2 required; legacy last-N plans are unsupported")
    if plan.get("validation") != "passed":
        raise ValueError("workload validation did not pass")
    names = tuple(plan["variants"])
    if len(names) not in (1, 2) or len(set(names)) != len(names):
        raise ValueError("one implementation or one distinct A/B pair required")
    launches = plan["launches"]
    expected_order = list(sample_order(names, plan["samples_per_variant"]))
    if [(item["pair"], item["variant"]) for item in launches] != expected_order:
        raise ValueError("missing, duplicate or out-of-order samples")
    source, streams = _load_tasks(profile, plan["profiler_device_id"])
    task_ids = {stream: sorted(rows) for stream, rows in streams.items()}
    values = {name: [] for name in names}
    stages = {name: [] for name in names}
    used = set()
    contracts = {}

    for launch in launches:
        stream = launch["stream_id"]
        if stream not in streams:
            raise ValueError(f"profile does not contain recorded stream {stream}")
        entries = launch["stages"]
        contract = [(entry["name"], entry["expected_tasks"]) for entry in entries]
        name = launch["variant"]
        if not entries or len({entry["name"] for entry in entries}) != len(entries):
            raise ValueError("empty or duplicate stage names")
        if name in contracts and contracts[name] != contract:
            raise ValueError(f"stage contract changed between samples: {name}")
        contracts[name] = contract
        stage_values = []
        for entry in entries:
            first, last = entry["before_task_id"], entry["last_task_id"]
            if first >= last or last not in streams[stream]:
                raise ValueError(f"profile does not contain recorded device task boundary {(stream, first, last)}")
            ids = task_ids[stream]
            selected = ids[bisect.bisect_right(ids, first):bisect.bisect_right(ids, last)]
            expected = entry["expected_tasks"]
            if not expected or len(selected) != len(expected):
                raise ValueError(f"{name}/{entry['name']}: expected {len(expected)} tasks, found {len(selected)}")
            rows = []
            for task, spec in zip(selected, expected):
                key = stream, task
                if key in used:
                    raise ValueError(f"device task reused by multiple samples: {key}")
                used.add(key)
                row = streams[stream][task]
                if (not spec["name"] or spec["name"] == "*"
                        or not fnmatch.fnmatchcase(row["Op Name"], spec["name"])
                        or row["Task Type"] != spec["kind"]):
                    raise ValueError(f"unexpected device task in {entry['name']}: {row['Op Name']} / {row['Task Type']}")
                _duration(row)
                rows.append(row)
            stage_values.append(dict(name=entry["name"],
                                     kernel_us=[_duration(row) for row in rows],
                                     device_task_sum_us=math.fsum(_duration(row) for row in rows),
                                     tasks=rows))
        values[name].append(math.fsum(stage["device_task_sum_us"] for stage in stage_values))
        stages[name].append(stage_values)

    result = dict(
        schema=PLAN_SCHEMA, method="ordinary msprof Task Duration(us)",
        scope="sum of declared device tasks; submission and inter-task gaps excluded",
        case=plan["case"], artifact=plan["artifact"], physical=plan["physical"],
        seed=plan["seed"], warmup=plan["warmup"],
        source=str(source), operator_python=plan.get("operator_python"),
        implementation_python=plan.get("implementation_python"),
        implementation=plan.get("implementation"),
        harness=plan.get("harness"),
        host_cpu_affinity=plan.get("host_cpu_affinity"), samples_us=values, stages=stages, ledger=plan["ledger"],
        median_us={name: statistics.median(samples) for name, samples in values.items()},
    )
    if len(names) == 2:
        baseline, candidate = (values[name] for name in names)
        deltas = [100 * (new - old) / old for old, new in zip(baseline, candidate)]
        result["paired_delta_pct"] = statistics.median(deltas)
        result["paired_delta_us"] = statistics.median(new - old for old, new in zip(baseline, candidate))
        result["pairs_delta_pct"] = deltas
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = analyze(args.profile, args.plan)
    with args.output.open("x") as output:
        output.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["median_us"]))


if __name__ == "__main__":
    main()
