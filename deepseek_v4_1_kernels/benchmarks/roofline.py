"""Task-level roofline accounting, retaining the observed memory hierarchy.

Memory.csv main_memory counters count traffic in front of L2, including hits.
They are never labeled HBM bytes. Supply a separately measured reference for
that same path to estimate a bandwidth roof; omitting it leaves the roof unknown.
Arithmetic work comes from an independent algorithm ledger, since arch22 PMU
Vector FLOP counters can contain the UINT64_MAX sentinel.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path


def _rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def _numbers(rows, name):
    result = []
    for row in rows:
        try:
            number = float(row[name])
        except (KeyError, TypeError, ValueError):
            continue
        if not math.isfinite(number):
            continue
        if name.endswith("_fops") and number >= 2**64 - 1024:
            continue
        if name.endswith("_ratio") and not 0 <= number <= 1:
            continue
        result.append(number)
    return result


def _statistics(rows):
    fields = {
        name
        for row in rows
        for name in row
        if name and name not in {"block_id", "sub_block_id"}
    }
    result = {}
    for field in sorted(fields):
        numbers = _numbers(rows, field)
        if numbers:
            result[field] = dict(
                mean=statistics.mean(numbers),
                min=min(numbers),
                max=max(numbers),
                count=len(numbers),
            )
            if "datas(KB)" in field or field.endswith("_fops"):
                result[field]["sum"] = math.fsum(numbers)
    return result


def analyze(
    profile,
    *,
    useful_flops,
    cube_flops=None,
    precision="unspecified",
    peak_tflops=None,
    front_l2_reference_gbs=None,
    vector_flops=None,
    vector_reference_tflops=None,
    cube_reference_tflops=None,
):
    task_row = profile if isinstance(profile, dict) else None
    profile = None if task_row is not None else Path(profile)
    if any(
        value is not None and (not math.isfinite(value) or value < 0)
        for value in (useful_flops, cube_flops, vector_flops)
    ):
        raise ValueError("nonnegative independent work counts required")
    if peak_tflops is not None and cube_reference_tflops is not None:
        raise ValueError(
            "choose a theoretical Cube peak or an empirical Cube reference"
        )
    for value in (
        peak_tflops,
        front_l2_reference_gbs,
        vector_reference_tflops,
        cube_reference_tflops,
    ):
        if value is not None and (not math.isfinite(value) or value <= 0):
            raise ValueError("reference ceilings must be positive finite numbers")
    if task_row is not None:
        required = {"Device_id", "Stream ID", "Task ID", "Op Name", "Task Type", "Task Duration(us)"}
        if not required <= task_row.keys():
            raise ValueError("ordinary task identity and duration required")
        basic = [task_row]
    else:
        # Read-only historical exports remain usable as explicit baseline evidence.
        basic = _rows(profile / "OpBasicInfo.csv")
    if len(basic) != 1:
        raise ValueError("exactly one device task is required per roofline ledger")
    duration = float(basic[0]["Task Duration(us)"])
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("positive measured task duration required")
    tables, identity = {}, {}
    if profile is not None:
        for path in sorted(profile.glob("*.csv")):
            identity[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            if path.name == "OpBasicInfo.csv":
                continue
            rows = _rows(path)
            tables[path.stem] = {}
            for actor, prefix in (("aic", "cube"), ("aiv", "vector")):
                selected = [r for r in rows if r.get("sub_block_id", "").startswith(prefix)]
                tables[path.stem][actor] = _statistics(selected)
    else:
        tables["Task"] = {"raw": dict(task_row)}
    memory_path = None if profile is None else profile / "Memory.csv"
    read = write = traffic = None
    if memory_path is not None and memory_path.is_file():
        memory = _rows(memory_path)
        reads = _numbers(memory, "read_main_memory_datas(KB)")
        writes = _numbers(memory, "write_main_memory_datas(KB)")
        if not reads or not writes:
            raise ValueError("front-of-L2 traffic counters are unavailable; cannot infer zero traffic")
        read, write = math.fsum(reads) * 1024, math.fsum(writes) * 1024
        traffic = read + write
    compute_us = (
        cube_flops / (peak_tflops * 1e6)
        if peak_tflops is not None and cube_flops is not None
        else None
    )
    cube_reference_us = (
        cube_flops / (cube_reference_tflops * 1e6)
        if cube_reference_tflops is not None and cube_flops is not None
        else None
    )
    vector_us = (
        vector_flops / (vector_reference_tflops * 1e6)
        if vector_reference_tflops is not None and vector_flops is not None
        else None
    )
    memory_us = (
        traffic / (front_l2_reference_gbs * 1000)
        if front_l2_reference_gbs is not None and traffic is not None
        else None
    )
    reference_times = [
        value
        for value in (compute_us, cube_reference_us, vector_us, memory_us)
        if value is not None
    ]
    return dict(
        profile=str(profile.resolve()) if profile is not None else None,
        task=basic[0],
        csv_sha256=identity,
        independent_ledger=dict(
            useful_flops=useful_flops,
            issued_cube_flops=cube_flops,
            cube_precision=precision,
            issued_vector_fp32_flops=vector_flops,
        ),
        measured=dict(
            task_us=duration,
            useful_tflops=useful_flops / duration / 1e6,
            issued_cube_tflops=cube_flops / duration / 1e6
            if cube_flops is not None
            else None,
            issued_vector_fp32_tflops=vector_flops / duration / 1e6
            if vector_flops is not None
            else None,
            front_l2_read_bytes=read,
            front_l2_write_bytes=write,
            front_l2_gbs=traffic / duration / 1000 if traffic is not None else None,
            useful_flops_per_front_l2_byte=useful_flops / traffic if traffic else None,
            issued_cube_flops_per_front_l2_byte=cube_flops / traffic
            if traffic and cube_flops is not None
            else None,
        ),
        roofs=dict(
            cube_peak_tflops=peak_tflops,
            cube_reference_tflops=cube_reference_tflops,
            front_l2_reference_gbs=front_l2_reference_gbs,
            vector_fp32_reference_tflops=vector_reference_tflops,
            cube_compute_lower_bound_us=compute_us,
            cube_compute_reference_us=cube_reference_us,
            vector_fp32_reference_us=vector_us,
            front_l2_transfer_reference_us=memory_us,
            modeled_reference_time_us=max(reference_times) if reference_times else None,
        ),
        measured_hbm_bytes=None,
        limitations=[
            "main_memory traffic includes L2 hits; no direct HBM roof is asserted",
            "reference ceilings must match precision, actor count, frequency and cache regime",
            "empirical references are reproducible baselines, not proven hardware upper bounds",
            "independent useful work differs from padding and issued Cube work",
            "raw Cube event fields are retained as counters, not assumed to equal global FLOPs",
            "SFU, conversion, synchronization and launch overhead are outside the model",
            "ordinary Vector FP32 work requires its own independent ledger and matching reference",
            "UINT64_MAX Vector FLOP sentinel is excluded; pipe times overlap and are not summed",
            "ratios outside [0,1] are unavailable counters, not precision contributions",
        ],
        pmu=tables,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--task-json", type=Path, help="one associated ordinary-msprof task row")
    source.add_argument(
        "--profile",
        type=Path,
        help="read-only historical directory containing one OpBasicInfo.csv",
    )
    parser.add_argument("--useful-flops", type=int, required=True)
    parser.add_argument("--cube-flops", type=int)
    parser.add_argument("--precision", default="unspecified")
    parser.add_argument("--peak-tflops", type=float)
    parser.add_argument("--cube-reference-tflops", type=float)
    parser.add_argument("--front-l2-reference-gbs", type=float)
    parser.add_argument(
        "--vector-flops",
        type=int,
        help="independent ordinary FP32 Vector work; omission means unknown, not zero",
    )
    parser.add_argument("--vector-reference-tflops", type=float)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(
        json.loads(args.task_json.read_text()) if args.task_json else args.profile,
        useful_flops=args.useful_flops,
        cube_flops=args.cube_flops,
        precision=args.precision,
        peak_tflops=args.peak_tflops,
        front_l2_reference_gbs=args.front_l2_reference_gbs,
        vector_flops=args.vector_flops,
        vector_reference_tflops=args.vector_reference_tflops,
        cube_reference_tflops=args.cube_reference_tflops,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
