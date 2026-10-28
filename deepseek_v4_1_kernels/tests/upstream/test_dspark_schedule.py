"""Qualify the unmodified SGLang DSpark Torch schedule path on one 910B.

Official functions/classes are compiled verbatim from their source AST to
avoid importing the unrelated full model/runtime. Dispatch is also unmodified.
The independent Python ranking does not call argsort, topk or scatter_add.
"""

from __future__ import annotations

# Check the explicitly selected card before importing Torch.
# ruff: noqa: E402
import argparse
import hashlib
import json
import os
import subprocess
import traceback
from pathlib import Path

from deepseek_v4_1_kernels.tests.references.dspark import (
    CONFIG,
    DISPATCH,
    SOURCE,
    check_output,
    load_official,
    test_data,
)

_HEALTH_BEFORE = (
    subprocess.check_output(["npu-smi", "info"], text=True)
    if __name__ == "__main__"
    else None
)

import torch
import torch_npu  # noqa: F401
from deepseek_v4_1_kernels.paths import ROOT


def numeric(scope, records):
    Schedule, Config = scope["ScheduleVerifyLensTopk"], scope["DSparkScheduleConfig"]
    for gamma in (1, 6, 17):
        for requests in (0, 1, 2, 6, 33, 257, 2049):
            for pattern in ("random", "ones", "zeros", "nextafter", "special"):
                cpu = test_data(requests, gamma, pattern)
                confidence = cpu.npu()
                assert not scope["inputs_on_cuda"](confidence=confidence)
                survival = scope["compute_sort_survival"](confidence).cpu()
                # Also qualify exact ranking independently of cumprod, whose
                # parallel reduction order can differ between device/CPU.
                for minimum, maximum, eps in (
                    (1, 0, 1e-6),
                    (0, 1, 0.0),
                    (0, gamma, 0.25),
                    (min(3, gamma + 1), gamma + 1, 1.0),
                    (1, 0, float("inf")),
                    (1, 0, float("nan")),
                ):
                    cfg = Config(
                        gamma=gamma,
                        min_verify_len=minimum,
                        max_verify_len=maximum,
                        survival_eps=eps,
                    )
                    cfg.validate()
                    for budget in sorted(
                        set(
                            (
                                -2,
                                0,
                                1,
                                requests,
                                requests + 1,
                                requests * gamma - 1,
                                requests * gamma + 3,
                            )
                        )
                    ):
                        out = Schedule.execute(
                            confidence=confidence, budget=budget, cfg=cfg
                        )
                        check_output(
                            out,
                            survival,
                            budget,
                            cfg,
                            f"torch/M{requests}/G{gamma}/{pattern}",
                            records,
                        )
                # CPU prefix multiplication plus independent ranking must also
                # agree for ordinary and exact directed input families.
                cfg = Config(gamma=gamma)
                budget = max(1, requests + 1)
                out = Schedule.execute(confidence=confidence, budget=budget, cfg=cfg)
                check_output(
                    out,
                    torch.cumprod(cpu.float(), 1),
                    budget,
                    cfg,
                    f"torch/full-cpu/M{requests}/G{gamma}/{pattern}",
                    records,
                )
            print(f"PASS numeric M{requests} G{gamma}", flush=True)


def graphs(scope, records):
    Schedule, Config = scope["ScheduleVerifyLensTopk"], scope["DSparkScheduleConfig"]
    for requests in (1, 6, 33, 257):
        for budget in (0, 1, requests + 1, requests * 6 + 1):
            cfg = Config(gamma=6)
            confidence = torch.rand(requests, 6, device="npu")
            published = torch.empty(requests, dtype=torch.int32, device="npu")
            stream = torch.npu.Stream()
            stream.wait_stream(torch.npu.current_stream())
            with torch.npu.stream(stream):
                for _ in range(2):
                    published.copy_(
                        Schedule.execute(confidence=confidence, budget=budget, cfg=cfg)
                    )
            stream.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                captured = Schedule.execute(
                    confidence=confidence, budget=budget, cfg=cfg
                )
                published.copy_(captured)
            pointers = [t.data_ptr() for t in (confidence, captured, published)]
            for generation, pattern in enumerate(
                ("ones", "special", "zeros", "random", "nextafter")
            ):
                fresh = test_data(requests, 6, pattern)
                confidence.copy_(fresh)
                torch.npu.synchronize()
                graph.replay()
                torch.npu.synchronize()
                survival = scope["compute_sort_survival"](confidence).cpu()
                check_output(
                    published,
                    survival,
                    budget,
                    cfg,
                    f"torch/graph/M{requests}/B{budget}/generation{generation}/{pattern}",
                    records,
                )
                assert pointers == [
                    t.data_ptr() for t in (confidence, captured, published)
                ]
            del graph
            print(f"PASS Graph M{requests} budget{budget}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical", type=int, default=2)
    parser.add_argument("--phase", choices=("all", "numeric", "graph"), default="all")
    parser.add_argument(
        "--report",
        type=Path,
        default=ROOT / "runs/dspark-schedule/torch_validation.json",
    )
    options = parser.parse_args()
    assert os.environ.get("ASCEND_RT_VISIBLE_DEVICES") == str(options.physical)
    health = _HEALTH_BEFORE or subprocess.check_output(["npu-smi", "info"], text=True)
    assert (
        health.count("OK") >= 8
        and f"No running processes found in NPU {options.physical}" in health
    ), health
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = False
    torch.set_num_threads(4)
    torch.manual_seed(61623)
    scope = load_official()
    records = []
    report = {
        "physical_device": options.physical,
        "phase": options.phase,
        "source_files": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (SOURCE, DISPATCH, CONFIG)
        },
        "test_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "scope": "verbatim official operator, no scheduler/model integration",
        "cases": records,
    }
    try:
        probe = torch.ones(1, device="npu").double()
        report["actual_double_dtype"] = str(probe.dtype)
        if options.phase in ("all", "numeric"):
            numeric(scope, records)
        if options.phase in ("all", "graph"):
            graphs(scope, records)
        report["status"] = "passed"
    except BaseException:
        report["status"] = "failed"
        report["traceback"] = traceback.format_exc()
        raise
    finally:
        options.report.parent.mkdir(parents=True, exist_ok=True)
        options.report.write_text(json.dumps(report, indent=2) + "\n")
    print(f"PASS {len(records)} records; {options.report}", flush=True)


if __name__ == "__main__":
    main()
