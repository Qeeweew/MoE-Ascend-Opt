"""Fixed-address grouped versus sequential plain MXFP4 GEMM device-task timing."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import threading
import time
from pathlib import Path
from statistics import median

import numpy as np
from deepseek_v4_1_kernels.builders.ascendflow import build_operator
from deepseek_v4_1_kernels.builders.mxfp4_grouped import build_grouped, pack_experts
from deepseek_v4_1_kernels.tests.references.mxfp4_grouped import checkpoint, fixture


class _ClockTrace:
    """Read the actual AIC frequency; never change the device's power policy."""

    def __init__(self, physical):
        import ctypes as ct

        self.library = ct.CDLL("/usr/local/dcmi/libdcmi.so")
        if self.library.dcmi_init() != 0:
            raise RuntimeError("DCMI read-only initialization failed")
        self.query = self.library.dcmi_get_device_frequency
        self.query.argtypes = [ct.c_int, ct.c_int, ct.c_int, ct.POINTER(ct.c_uint)]
        self.query.restype = ct.c_int
        self.physical, self.samples, self.stop = physical, [], threading.Event()

    def __enter__(self):
        import ctypes as ct

        def sample():
            while not self.stop.is_set():
                value = ct.c_uint()
                status = self.query(self.physical, 0, 7, ct.byref(value))
                self.samples.append(
                    {
                        "epoch_us": time.time_ns() / 1000,
                        "status": status,
                        "mhz": value.value if status == 0 else None,
                    }
                )
                self.stop.wait(0.005)

        self.thread = threading.Thread(target=sample, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()

    def during(self, tasks):
        intervals = [
            (float(t["task_start(us)"]), float(t["task_stop(us)"])) for t in tasks
        ]
        values, cursor = [], 0
        for sample in list(self.samples):
            point = sample["epoch_us"]
            while cursor < len(intervals) and intervals[cursor][1] < point:
                cursor += 1
            if cursor == len(intervals):
                break
            if sample["status"] == 0 and intervals[cursor][0] <= point:
                values.append(sample["mhz"])
        return (
            {"min": min(values), "median": median(values), "max": max(values)}
            if values
            else None
        )


def graph_trial(torch, workloads, trial, repeats, direct):
    """Device events surround the entire replay, including AICPU and scheduling."""
    submissions = []
    backends = ("generated", "direct", "plain") if direct else ("generated", "plain")
    for work in workloads:
        for repeat in range(repeats):
            for backend in backends if (trial + repeat) % 2 == 0 else backends[::-1]:
                start, stop = (torch.npu.Event(enable_timing=True) for _ in range(2))
                start.record()
                work[backend]()
                stop.record()
                submissions.append((work["rows"], backend, start, stop))
    torch.npu.synchronize()
    results = {}
    for rows, backend, start, stop in submissions:
        result = results.setdefault((rows, backend), {"samples_us": []})
        result["samples_us"].append(start.elapsed_time(stop) * 1000)
    for result in results.values():
        result.update(
            median_us=median(result["samples_us"]), timing="Graph device-event span"
        )
    return results


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(args):
    record = build_grouped(
        args.artifact / "grouped",
        experts=args.experts,
        k=args.k,
        n=args.n,
        policy=args.policy,
        metadata=args.metadata,
    )
    parameters = {
        k: v
        for k, v in record["parameters"].items()
        if k not in {"E", "SWIZZLE", "SEARCH_STEPS"}
    }
    parameters["GROUPS"] = 20
    build_operator("mxfp4_gemm", args.artifact / "plain", **parameters)


def run(args):
    from ascendflow.device import health_snapshot

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    health = health_snapshot(args.physical, output)
    if args.build:
        build(args)
    import torch
    import torch_npu
    from ascendflow import TorchRuntime
    from deepseek_v4_1_kernels.ops.mxfp4_grouped_gemm import MXFP4GroupedGemm
    from torch_npu.profiler import ProfilerActivity, profile, tensorboard_trace_handler

    torch.npu.set_device(0)
    from ascendflow.performance import hardware_snapshot

    hardware = hardware_snapshot(args.physical)
    with TorchRuntime() as runtime, _ClockTrace(args.physical) as clock:
        grouped_name = (
            "mxfp4_grouped_gemm_metadata" if args.metadata else "mxfp4_grouped_gemm"
        )
        op = MXFP4GroupedGemm(
            runtime,
            metadata=args.metadata,
            logical_k=args.k,
            logical_n=args.n,
            experts=args.experts,
            policy=args.policy,
        )
        direct = (
            MXFP4GroupedGemm(
                runtime,
                logical_k=args.k,
                logical_n=args.n,
                experts=args.experts,
                policy=args.policy,
            )
            if args.direct_artifact
            else None
        )
        plain = runtime.kernel(args.artifact / "plain/mxfp4_gemm.so", "mxfp4_gemm")
        identity = json.loads((args.artifact / "grouped/operator.json").read_text())
        e, n, k = op.experts, op.n, op.k
        active = e if args.active_experts is None else args.active_experts
        if not 1 <= active <= e:
            raise ValueError("active expert count must fit the compiled pool")
        ids = np.linspace(0, e - 1, active, dtype=int).tolist()
        checkpoint_ids = np.linspace(0, 383, active, dtype=int).tolist()
        codes, exponents = (
            fixture(active, n, k)
            if args.model is None
            else checkpoint(args.model, checkpoint_ids, projection=args.projection)
        )
        ph, sh = pack_experts(
            zip(codes, exponents),
            n=n,
            k=k,
            count=active,
            panel_k=identity["parameters"]["PANEL_K"],
        )
        p = torch.empty((e, ph.shape[1]), dtype=torch.int32, device="npu:0")
        s = torch.empty((e, sh.shape[1]), dtype=torch.float16, device="npu:0")
        for index, expert in enumerate(ids):
            p[expert].copy_(torch.from_numpy(ph[index]))
            s[expert].copy_(torch.from_numpy(sh[index]))
        torch.manual_seed(71)
        workloads = []
        for rows in args.rows:
            x = (
                torch.randn((active * rows, k), dtype=torch.float16, device="npu:0")
                * 0.125
            )
            out = torch.empty((active * rows, n), dtype=torch.float16, device="npu:0")
            counts = np.zeros(e, dtype=np.int64)
            counts[ids] = rows
            gl = torch.from_numpy(np.cumsum(counts)).npu()
            if args.metadata:
                from deepseek_v4_1_kernels.runtime.native import load_library

                load_library()
                table = gl.new_empty(4 * (e + 1))
                gemm = op.bind(x, p, s, table, out=out)

                def generated(gl=gl, table=table, gemm=gemm, capacity=x.shape[0]):
                    torch.ops.dsv41.mxfp4_metadata(gl, table, capacity)
                    gemm()
            else:
                generated = op.bind(x, p, s, gl, out=out)
            direct_call = direct.bind(x, p, s, gl, out=out) if direct else None
            calls = [
                plain.bind(
                    A=x[j * rows : (j + 1) * rows],
                    P=p[expert],
                    S2=s[expert],
                    C=out[j * rows : (j + 1) * rows],
                )
                for j, expert in enumerate(ids)
            ]

            def baseline(calls=calls):
                for call in calls:
                    call()

            # Matched semantics and output addresses before profiling.
            generated()
            expected = out.clone()
            baseline()
            torch.npu.synchronize()
            assert torch.equal(out, expected), "grouped output differs from plain GEMM"
            if direct_call:
                direct_call()
                assert torch.equal(out, expected), (
                    "metadata output differs from direct grouped GEMM"
                )
            workloads.append(
                {
                    "rows": rows,
                    "generated": generated,
                    "plain": baseline,
                    **({"direct": direct_call} if direct_call else {}),
                    "x": x,
                    "out": out,
                    "gl": gl,
                    "trials": [],
                }
            )
        for work in workloads:
            for _ in range(args.warmup):
                work["generated"]()
                work["plain"]()
                if direct:
                    work["direct"]()
        torch.npu.synchronize()
        if args.graph:
            capture_stream = torch.npu.Stream()
            for work in workloads:
                work["graphs"] = {}
                for backend in (
                    ("generated", "direct", "plain")
                    if direct
                    else ("generated", "plain")
                ):
                    call = work[backend]
                    with torch.npu.stream(capture_stream):
                        call()
                        capture_stream.synchronize()
                        graph = torch.npu.NPUGraph()
                        with torch.npu.graph(graph, stream=capture_stream):
                            call()
                    work["graphs"][backend] = (graph, call)
                    work[backend] = graph.replay
                for _ in range(args.warmup):
                    for backend in work["graphs"]:
                        work[backend]()
            torch.npu.synchronize()
        profiles = []
        for trial in range(args.trials):
            if args.graph:
                results = graph_trial(torch, workloads, trial, args.repeats, direct)
            else:
                submissions = []
                directory = output / f"profile-{trial}"
                with profile(
                    activities=[ProfilerActivity.CPU, ProfilerActivity.NPU],
                    on_trace_ready=tensorboard_trace_handler(str(directory)),
                ):
                    for work in workloads:
                        for repeat in range(args.repeats):
                            backends = (
                                ("generated", "direct", "plain")
                                if direct
                                else ("generated", "plain")
                            )
                            for backend in (
                                backends
                                if (trial + repeat) % 2 == 0
                                else backends[::-1]
                            ):
                                work[backend]()
                                submissions.append(
                                    (
                                        work,
                                        backend,
                                        (2 if args.metadata else 1)
                                        if backend == "generated"
                                        else (1 if backend == "direct" else active),
                                    )
                                )
                    torch.npu.synchronize()
                files = sorted(directory.rglob("task_time.csv"))
                assert len(files) == 1, files
                tasks = list(csv.DictReader(files[0].open()))
                tasks.sort(key=lambda row: float(row["task_start(us)"]))
                expected_tasks = sum(count for _, _, count in submissions)
                assert len(tasks) == expected_tasks, (len(tasks), expected_tasks)
                cursor, results = 0, {}
                for work, backend, count in submissions:
                    selected = tasks[cursor : cursor + count]
                    cursor += len(selected)
                    result = results.setdefault(
                        (work["rows"], backend),
                        {
                            "samples_us": [],
                            "span_samples_us": [],
                            "task_samples_us": {},
                            "tasks": [],
                        },
                    )
                    result["samples_us"].append(
                        sum(float(t["task_time(us)"]) for t in selected)
                    )
                    result["span_samples_us"].append(
                        float(selected[-1]["task_stop(us)"])
                        - float(selected[0]["task_start(us)"])
                    )
                    for task in selected:
                        result["task_samples_us"].setdefault(
                            task["kernel_name"], []
                        ).append(float(task["task_time(us)"]))
                    result["tasks"].extend(selected)
                for result in results.values():
                    selected = result.pop("tasks")
                    result.update(
                        median_us=median(result["samples_us"]),
                        kernel_names=sorted({t["kernel_name"] for t in selected}),
                        sampled_aic_mhz=clock.during(selected),
                        span_median_us=median(result["span_samples_us"]),
                        task_median_us={
                            name: median(values)
                            for name, values in result["task_samples_us"].items()
                        },
                    )
            for work in workloads:
                a, b = (
                    results[work["rows"], backend] for backend in ("generated", "plain")
                )
                work["trials"].append(
                    {
                        "trial": trial,
                        "generated": a,
                        "plain": b,
                        "ratio": a["median_us"] / b["median_us"],
                        **(
                            {
                                "direct": results[work["rows"], "direct"],
                                "ratio_to_direct": a["median_us"]
                                / results[work["rows"], "direct"]["median_us"],
                            }
                            if direct
                            else {}
                        ),
                    }
                )
            if not args.graph:
                profiles.append({"csv": str(files[0]), "sha256": sha(files[0])})
        cases = []
        payload = active * (p.shape[1] * 4 + s.shape[1] * 2)
        for work in workloads:
            time = median(t["generated"]["median_us"] for t in work["trials"])
            reference = median(t["plain"]["median_us"] for t in work["trials"])
            flops = 2 * active * work["rows"] * n * k
            tflops = flops / (time * 1e6)
            case = {
                "rows_per_expert": work["rows"],
                "total_rows": active * work["rows"],
                "pool_experts": e,
                "active_experts": active,
                "generated_us": time,
                "plain_us": reference,
                "ratio": time / reference,
                "tflops": tflops,
                "mfu": tflops / 294.912,
                "weight_payload_GB_s": payload / (time * 1e3),
                "trials": work["trials"],
                **(
                    {
                        "direct_us": median(
                            t["direct"]["median_us"] for t in work["trials"]
                        )
                    }
                    if direct
                    else {}
                ),
            }
            cases.append(case)
            print(
                json.dumps({k: v for k, v in case.items() if k != "trials"}), flush=True
            )
        libraries = [
            args.artifact / f"grouped/{grouped_name}.so",
            args.artifact / "plain/mxfp4_gemm.so",
        ]
        if direct:
            libraries.append(args.direct_artifact / "mxfp4_grouped_gemm.so")
        from deepseek_v4_1_kernels.paths import native_library_path

        libraries.append(native_library_path())
        record = {
            "health": health,
            "hardware": hardware,
            "clock_samples": list(clock.samples),
            "clock_note": "5 ms read-only DCMI samples over the benchmark; Graph events have no epoch timestamps for per-replay joins"
            if args.graph
            else "5 ms read-only DCMI samples joined to the device task span; samples are not a per-cycle clock trace",
            "checkpoint": str(args.model) if args.model else None,
            "checkpoint_expert_ids": checkpoint_ids if args.model else None,
            "projection": args.projection if args.model else None,
            "torch": torch.__version__,
            "torch_npu": torch_npu.__version__,
            "identity": identity,
            "libraries": {str(p.resolve()): sha(p) for p in libraries},
            "active_expert_ids": ids,
            "timing_scope": "Graph device-event span: all kernels, AICPU and device scheduling"
            if args.graph
            else (
                "sum of device task durations; generated includes AICPU metadata + GMM"
                if args.metadata
                else "device task duration; generated is one GMM, plain sums active expert GEMMs"
            ),
            "cache_policy": "same warm packed weights, A and C addresses; no flush",
            "submission_order": "adjacent backend submissions; reverse order each repeat and trial",
            "execution": "Graph replay" if args.graph else "eager",
            "excluded": "packing, H2D, routing, activation, communication, host enqueue",
            "payload_metric": "P+S2 bytes once per active expert; effective payload, not measured HBM traffic",
            "peak_fp16_tflops": 294.912,
            "profiles": profiles,
            "cases": cases,
        }
        (output / "result.json").write_text(json.dumps(record, indent=2) + "\n")
        if args.require_performance:
            assert args.trials >= 3, (
                "performance acceptance needs at least three trials"
            )
            assert all(t["ratio"] <= 1.0 for c in cases for t in c["trials"]), (
                "grouped GEMM is slower than sequential expert GEMMs"
            )
            assert all(
                c["mfu"] >= 0.90 for c in cases if c["rows_per_expert"] >= 2048
            ), "large-batch MFU below 90%"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical", type=int, required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--metadata", action="store_true")
    parser.add_argument(
        "--graph",
        action="store_true",
        help="time Graph replay including all metadata tasks",
    )
    parser.add_argument(
        "--direct-artifact",
        type=Path,
        help="also time the qualified direct GroupList GMM",
    )
    parser.add_argument("--experts", type=int, default=4)
    parser.add_argument("--active-experts", type=int)
    parser.add_argument("--k", type=int, default=5120)
    parser.add_argument("--n", type=int, default=4608)
    parser.add_argument("--policy", choices=("small", "large"), default="large")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--projection", choices=("gate_up", "down"), default="gate_up")
    parser.add_argument(
        "--rows", nargs="+", type=int, default=[1, 6, 32, 128, 512, 2048, 8192]
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--require-performance", action="store_true")
    args = parser.parse_args()
    if min(args.rows + [args.warmup, args.repeats, args.trials]) < 1:
        parser.error("rows, warmup, repeats and trials must be positive")
    run(args)


if __name__ == "__main__":
    main()
