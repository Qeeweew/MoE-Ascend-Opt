"""Preserve raw task-time CSVs and separate two explicit gather benchmark phases."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import statistics
from pathlib import Path

from deepseek_v4_1_kernels.paths import ROOT


def summarize(directory, label, output):
    paths = list(directory.rglob("op_summary*.csv"))
    assert len(paths) == 1
    raw = paths[0]
    rows = sorted(
        csv.DictReader(raw.open()), key=lambda r: float(r["Task Start Time(us)"])
    )
    # Graph custom-op names are reused by the profiler for the second backend.
    # The explicit native eager warmup marks the phase boundary. Each phase
    # replays5 warmup graphs then25 measured graphs, each with20 gather calls.
    cutoff = min(
        float(r["Task Start Time(us)"])
        for r in rows
        if r["Op Name"].startswith("_Z25dsv41_draft_window_kernel")
    )
    graph = json.loads((directory / "graph.json").read_text())
    saved = output / f"af_draft_window_{label}_910b3_op_summary.csv"
    saved.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(raw, saved)
    records = []
    for index, backend in enumerate(("ascendflow", "ascendc")):
        selected = [
            r
            for r in rows
            if r["Op Name"] == "draft_window"
            and r["Model ID"] != "4294967295"
            and (float(r["Task Start Time(us)"]) < cutoff) == (index == 0)
        ]
        assert len(selected) == 600, (label, backend, len(selected))
        durations = [float(r["Task Duration(us)"]) for r in selected[-500:]]
        quantiles = statistics.quantiles(durations, n=100, method="inclusive")
        records.append(
            {
                "backend": backend,
                "task_duration_median_us": statistics.median(durations),
                "p5_us": quantiles[4],
                "p95_us": quantiles[94],
                "measured_tasks": 500,
                "warmup_tasks_excluded": 100,
                "graph_interval_median_us": graph["cases"][index]["median_us"],
            }
        )
    identities = {}
    for path, sha in graph["libraries"].items():
        library = Path(path)
        assert hashlib.sha256(library.read_bytes()).hexdigest() == sha
        identities[path] = {"library_sha256": sha}
        asc = library.with_suffix(".asc")
        if asc.exists():
            identities[path]["asc_sha256"] = hashlib.sha256(
                asc.read_bytes()
            ).hexdigest()
    return {
        "label": label,
        "physical_device": 4,
        "status": "measured",
        "cases": records,
        "raw_csv": str(saved.relative_to(ROOT)),
        "raw_csv_sha256": hashlib.sha256(saved.read_bytes()).hexdigest(),
        "dsl_sha256": graph["dsl_sha256"],
        "artifacts": identities,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "runs/benchmarks/af_draft_window_performance_910b3.json",
    )
    args = parser.parse_args()
    specs = [
        ("af-draft-window-profile-b1-s256-shell", "b1_s256_baseline16"),
        ("af-draft-window-profile-final-b1-s256", "b1_s256"),
        ("af-draft-window-profile-final-b43-s256", "b43_s256"),
        ("af-draft-window-profile-final-b1-s512", "b1_s512"),
    ]
    records = [
        summarize(args.runs / name, label, ROOT / "runs/benchmarks")
        for name, label in specs
    ]
    report = {
        "status": "measured",
        "metric": "msprof device Task Duration(us)",
        "workload": "fixed-input/hot-KV gather; no CPU lookup, transfer or attention",
        "prefix_rows": 127,
        "draft_rows": {"b1_s256": 6, "b43_s256": 6, "b1_s512": 257},
        "precision": "exact BF16 movement and INT32 metadata",
        "records": records,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
