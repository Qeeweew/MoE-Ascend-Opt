"""Isolated GEMM workload for msprof op, and actor-aware CSV summaries.

This workload uses one resident weight and bound eager calls. Its counters
must be distinguished from the rotating-weight Graph performance benchmark.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
from pathlib import Path


def summarize(directory):
    """Keep raw counter names/units; summarize all AICs and both AIV lanes."""
    reports = []
    for basic in sorted(Path(directory).rglob("OpBasicInfo.csv")):
        tables = {}
        for file in sorted(basic.parent.glob("*.csv")):
            if file == basic:
                continue
            with file.open() as stream:
                reader = csv.DictReader(stream)
                if not reader.fieldnames or "sub_block_id" not in reader.fieldnames:
                    continue
                counters = {"aic": {}, "aiv": {}}
                for row in reader:
                    actor = row["sub_block_id"]
                    if actor.startswith("cube"):
                        family = "aic"
                    elif actor.startswith("vector"):
                        family = "aiv"
                    else:
                        raise ValueError(f"unknown msprof sub_block_id: {actor}")
                    for key, value in row.items():
                        if not key or key in {"block_id", "sub_block_id"}:
                            continue
                        try:
                            number = float(value)
                        except (TypeError, ValueError):
                            continue
                        if math.isfinite(number):
                            counters[family].setdefault(key, []).append(number)
            actors = {}
            for family, fields in counters.items():
                actors[family] = {}
                for key, numbers in fields.items():
                    result = dict(
                        mean=statistics.mean(numbers),
                        min=min(numbers),
                        max=max(numbers),
                        count=len(numbers),
                    )
                    # Only sum traffic volumes. Times, ratios and bandwidths
                    # from overlapping pipes cannot be added as elapsed time.
                    if "datas(KB)" in key:
                        result["sum"] = math.fsum(numbers)
                    actors[family][key] = result
            tables[file.name] = dict(
                path=str(file.resolve()),
                sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                actors=actors,
            )
        with basic.open() as stream:
            info = list(csv.DictReader(stream))
        reports.append(
            dict(directory=str(basic.parent.resolve()), basic=info, tables=tables)
        )
    if not reports:
        raise ValueError("no msprof op OpBasicInfo.csv found")
    return reports


def run(directory, *, physical, output, calls=8):
    if os.environ.get("ASCEND_RT_VISIBLE_DEVICES") != str(physical):
        raise ValueError("bind exactly one physical NPU before launching Python")
    if calls <= 0:
        raise ValueError("calls must be positive")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    from ascendflow.device import health_snapshot

    health = health_snapshot(physical, output)
    import torch
    import torch_npu
    from ascendflow import TorchRuntime, load_kernel

    torch.set_num_threads(4)
    torch.manual_seed(128)
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = True
    library = Path(directory).resolve() / "gemm/w8a8_group.so"
    with TorchRuntime(device=0) as runtime:
        mm = load_kernel(library, "w8a8_group", runtime=runtime)
        spec = {s["name"]: s for s in mm.metadata["tensors"]}
        m, k = spec["A"]["shape"]
        n = spec["W"]["shape"][0]
        group_size = k // spec["AS"]["shape"][0]
        q = torch.randint(-127, 128, (m, k), dtype=torch.int8).npu()
        w = torch.randint(-127, 128, (n, k), dtype=torch.int8).npu()
        if spec["W"]["layout"] == "NZ":
            w = torch_npu.npu_format_cast(w, 29)
        sa = torch.full(
            (k // group_size, m), 0.03125, dtype=torch.float16, device="npu:0"
        )
        sw = torch.full(
            (k // group_size, n), 0.0009765625, dtype=torch.float16, device="npu:0"
        )
        out = torch.empty((m, n), dtype=torch.bfloat16, device="npu:0")
        invoke = mm.bind(q, w, sa, sw, out)
        for _ in range(calls):
            invoke()
        torch.npu.synchronize()
        if not torch.isfinite(out).all().item():
            raise AssertionError("nonfinite GEMM output")
        report = dict(
            physical=physical,
            health=health,
            workload="bound eager GEMM only, one resident weight; no activation quantization or Graph",
            m=m,
            n=n,
            k=k,
            group_size=group_size,
            layout=spec["W"]["layout"],
            calls=calls,
            library=str(library),
            library_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
            metadata=mm.metadata,
        )
        identity = Path(directory) / "identity.json"
        if identity.exists():
            report["build_identity"] = json.loads(identity.read_text())
        report["activation_scale_multiplier"] = (
            report.get("build_identity", {})
            .get("parameters", {})
            .get("ACTIVATION_SCALE_MULTIPLIER", 1.0)
        )
        (output / "workload.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"profiled W8A8 M={m} N={n} K={k}, {calls} calls", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    workload = commands.add_parser("run")
    workload.add_argument("--directory", type=Path, required=True)
    workload.add_argument("--physical", type=int, required=True)
    workload.add_argument("--output", type=Path, required=True)
    workload.add_argument("--calls", type=int, default=8)
    summary = commands.add_parser("summarize")
    summary.add_argument("directory", type=Path)
    summary.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "run":
        run(
            args.directory, physical=args.physical, output=args.output, calls=args.calls
        )
    else:
        records = summarize(args.directory)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(records, indent=2) + "\n")
        print(f"summarized {len(records)} msprof op captures into {args.output}")


if __name__ == "__main__":
    main()
