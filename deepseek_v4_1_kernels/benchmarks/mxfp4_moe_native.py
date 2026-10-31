"""One eager invocation per A/B point for msprof op kernel replay.

The production-policy comparison and fixed-BM comparison are distinct records.
Both use identical FP16 inputs, E2M1 weights, local K/N and routed rows. Weight
addresses are independent per expert, and compressed bytes are counted once.
No Graph or application-level timing loop is used by this benchmark.
Exact --points and --match-af-geometry select one matched comparison per point
without expanding the route distribution or adding fixed/policy duplicates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from deepseek_v4_1_kernels.benchmarks.mxfp4_decode_sweep import (
    counts_for,
    points,
    write_results,
)
from deepseek_v4_1_kernels.benchmarks.op_replay import kernel_replay_boundaries


def exact_point(value):
    try:
        batch, active = map(int, value.split(":"))
    except ValueError as error:
        raise argparse.ArgumentTypeError("point must be BATCH:ACTIVE") from error
    if batch < 1 or not 6 <= active <= min(384, batch * 6):
        raise argparse.ArgumentTypeError(
            "point requires positive batch and 6 <= active <= min(384, batch*6)"
        )
    return batch, active


def provenance(library, compiler):
    root = Path(__file__).resolve().parents[1]
    paths = (
        "ascendflow_ops/mxfp4.py",
        "ascendflow_ops/elementwise.py",
        "ops/mxfp4_grouped_gemm.py",
        "ops/mxfp4_routes.py",
        "builders/mxfp4_grouped.py",
        "native/mxfp4_moe/format.py",
        "native/mxfp4_moe/interface.py",
        "tests/references/mxfp4_grouped.py",
        "benchmarks/mxfp4_moe_native.py",
        "benchmarks/mxfp4_decode_sweep.py",
        "benchmarks/op_replay.py",
    )
    sources = {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in paths
    }
    compiler_root = Path(compiler.__file__).resolve().parent
    compiler_sources = {
        str(path.relative_to(compiler_root)): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for path in sorted(compiler_root.rglob("*.py"))
    }
    library = library.resolve()
    if library.is_dir():
        library = Path(json.loads((library / "manifest.json").read_text())["library"])
    from deepseek_v4_1_kernels.paths import native_library_path

    route_library = native_library_path()
    return dict(
        source_sha256=sources,
        compiler_python_root=str(compiler_root),
        compiler_python_sha256=compiler_sources,
        native_library=str(library),
        native_library_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
        af_route_library=str(route_library),
        af_route_library_sha256=hashlib.sha256(route_library.read_bytes()).hexdigest(),
    )


def run(args):
    if (
        os.environ.get("ASCEND_RT_VISIBLE_DEVICES") != str(args.physical)
        or os.environ.get("ASCEND_DEVICE_ID") != "0"
    ):
        raise ValueError(
            "explicit physical mapping and logical ASCEND_DEVICE_ID=0 required"
        )
    import ascendflow
    import torch
    import torch_npu  # noqa: F401
    from ascendflow import TorchRuntime
    from deepseek_v4_1_kernels.builders.mxfp4_grouped import pack_experts as pack_af
    from deepseek_v4_1_kernels.native.mxfp4_moe.format import (
        pack_experts as pack_native,
    )
    from deepseek_v4_1_kernels.native.mxfp4_moe.interface import NativeMXFP4
    from deepseek_v4_1_kernels.ops.mxfp4_grouped_gemm import (
        MXFP4GroupedGemm,
        MXFP4SwiGLU,
        native_policy,
    )
    from deepseek_v4_1_kernels.tests.references.mxfp4_grouped import fixture, weight

    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.npu.set_device(0)
    torch.manual_seed(41)
    native = NativeMXFP4(args.library)
    h, j, e = 5120, 2304 // args.tp, 384 // args.ep
    report = dict(
        physical=args.physical,
        tp=args.tp,
        ep=args.ep,
        ep_rank=0,
        timing="msprof op kernel replay, BasicInfo, warm-up=0; one eager application invocation per point",
        included="two compressed-weight GEMMs and SwiGLU",
        excluded="router, gather, combine, task planning, HCCL, packing, compilation, eviction, profiler producer waits",
        profile_boundary="synchronize producer stream before every raw launch and profiler allocation snapshot",
        weights="synthetic independent expert addresses, equal E2M1 bytes and per32 FP16 scales in both implementations",
        routes="synthetic balanced across exactly the specified global active experts; EP rank0",
        hbm_GB_s=1600,
        fp16_TFLOPS=294.912,
        native_auto_vector=native.auto_vector,
        native_features=native.features,
        native_block_n_override=args.native_block_n,
        comparison="matched AF policy BM/BN"
        if args.match_af_geometry
        else "device native auto against AF policy"
        if args.native_auto
        else "policy and fixed BM",
        requested_points=args.points,
        **provenance(args.library, ascendflow),
        points=[],
    )
    eviction = torch.empty(512 * 1024 * 1024, dtype=torch.uint8, device="npu")
    with TorchRuntime() as runtime, kernel_replay_boundaries(runtime):
        af_ops, payloads, weights, reference_weights = {}, {}, {}, {}
        for projection, k, n, seed in (("up", h, 2 * j, 71), ("down", j, h, 89)):
            codes, scales = fixture(1, n, k, seed=seed)
            reference_weights[projection] = torch.from_numpy(
                weight(codes[0], scales[0], k)
            ).double()
            params = native_policy(k, n)
            for implementation in ("af", "native"):
                if implementation == "af":
                    pair = pack_af(
                        zip(codes, scales),
                        count=1,
                        k=k,
                        n=n,
                        panel_k=params["PANEL_K"],
                        block_n=min(params["BN"], 128),
                    )
                else:
                    pair = pack_native(zip(codes, scales), count=1, k=k, n=n)
                tensors = [
                    torch.from_numpy(a).npu().expand(e, -1).contiguous() for a in pair
                ]
                weights[implementation, projection] = tensors
                payloads[implementation, projection] = sum(
                    t.numel() * t.element_size() // e for t in tensors
                )
            for bm in (0, *args.fixed_bm):
                af_ops[projection, bm] = MXFP4GroupedGemm(
                    runtime,
                    logical_k=k,
                    logical_n=n,
                    experts=e,
                    metadata=True,
                    policy="large" if bm >= 128 else "small",
                    block_m=bm or None,
                )
        af_activation = MXFP4SwiGLU(runtime, logical_d=j, prefix=True)
        stream = torch.npu.Stream()
        selected_points = (
            args.points
            if args.points is not None
            else points(args.batches, args.active)
        )
        for number, (batch, active) in enumerate(selected_points):
            counts = counts_for(batch, active, ep=args.ep, rank=0)
            local_active, rows = int(np.count_nonzero(counts)), int(counts.sum())
            if not rows:
                continue
            capacity = batch * 6
            with torch.npu.stream(stream):
                x = (
                    torch.randn((capacity, h), device="npu", dtype=torch.float16)
                    * 0.125
                )
                gu = torch.empty((capacity, 2 * j), device="npu", dtype=torch.float16)
                activation = torch.empty(
                    (capacity, j), device="npu", dtype=torch.float16
                )
                out = torch.empty((capacity, h), device="npu", dtype=torch.float16)
                values, begin = [local_active, rows, 0, 1], 0
                for expert, count in enumerate(counts):
                    if count:
                        values.extend((expert, begin, int(count), 0))
                    begin += int(count)
                values.extend([-1] * (4 * (e + 1) - len(values)))
                metadata = torch.tensor(values, device="npu", dtype=torch.int64)
                sample = torch.tensor(
                    np.unique(np.linspace(0, rows - 1, min(rows, 3), dtype=int)),
                    device="npu",
                )
                expected_up = (
                    (x[sample].cpu().double() @ reference_weights["up"].T)
                    .half()
                    .float()
                )
                gate, up = expected_up.chunk(2, dim=1)
                gate, up = gate.clamp(max=10), up.clamp(-10, 10)
                expected_activation = (gate * torch.sigmoid(gate) * up).half()
                expected = (
                    (expected_activation.double() @ reference_weights["down"].T)
                    .half()
                    .float()
                )
                bound = {}
                for implementation in ("af", "native"):
                    for bm in (0, *args.fixed_bm):
                        calls, geometries = [], []
                        suffix = (
                            "matched"
                            if args.match_af_geometry
                            else "auto"
                            if args.native_auto
                            else "policy"
                            if bm == 0
                            else f"bm{bm}"
                        )
                        for projection_index, (projection, a, c) in enumerate(
                            (
                                ("up", x, gu),
                                ("down", activation, out),
                            )
                        ):
                            p, s = weights[implementation, projection]
                            if implementation == "af":
                                op = af_ops[projection, bm]
                                call = op.bind(
                                    a,
                                    p,
                                    s,
                                    metadata,
                                    out=c,
                                    max_expert_rows=batch,
                                    mean_expert_rows=capacity / 384,
                                )
                                actual_policy = native_policy(
                                    k=a.shape[1],
                                    n=c.shape[1],
                                    policy="large" if call.block_m >= 128 else "small",
                                    block_m=call.block_m,
                                    panel_k=op.params["PANEL_K"],
                                    block_n=op.block_n,
                                )
                                geometries.append(
                                    dict(
                                        k=a.shape[1],
                                        n=c.shape[1],
                                        bm=call.block_m,
                                        bn=actual_policy["BN"],
                                        packed_k=op.params["PANEL_K"],
                                        step_k=actual_policy["STEP_K"],
                                        output_cache=actual_policy["OUTPUT_CACHE"],
                                    )
                                )
                            else:
                                matched_geometry = (
                                    bound["af:matched"][3][projection_index]
                                    if args.match_af_geometry
                                    else None
                                )
                                native_bm = (
                                    matched_geometry["bm"] if matched_geometry else bm
                                )
                                native_bn = (
                                    matched_geometry["bn"]
                                    if matched_geometry
                                    else args.native_block_n
                                )
                                call = native.bind(
                                    a,
                                    p,
                                    s,
                                    metadata,
                                    out=c,
                                    block_m=native_bm,
                                    block_n=native_bn,
                                    profiler_boundary=True,
                                )
                                actual_bm = native_bm or (
                                    1
                                    if native.auto_vector and rows == local_active
                                    else max(
                                        b
                                        for b in (16, 32, 64, 128, 256)
                                        if b <= max(16, rows / local_active)
                                    )
                                )
                                if call.block_n == 256:
                                    actual_bm = min(actual_bm, 128)
                                actual_bn = (
                                    256
                                    if call.auto_block_n and actual_bm in (16, 32, 64)
                                    else call.block_n
                                )
                                step_k = (
                                    512
                                    if actual_bm == 1
                                    else (
                                        256 if "wide_panel" in native.features else 128
                                    )
                                    if actual_bn == 256
                                    else 288
                                    if a.shape[1] == 288
                                    else 512
                                    if actual_bn == 64 and actual_bm <= 128
                                    else 256
                                )
                                geometries.append(
                                    dict(
                                        k=a.shape[1],
                                        n=c.shape[1],
                                        bm=actual_bm,
                                        bn=actual_bn,
                                        packed_k=16,
                                        step_k=step_k,
                                        output_cache="default",
                                        automatic_bn=call.auto_block_n,
                                    )
                                )
                            calls.append(call)
                        act = (
                            af_activation.bind(gu, out=activation, rows=metadata[1:2])
                            if implementation == "af"
                            else native.bind_swiglu(
                                gu, metadata, out=activation, profiler_boundary=True
                            )
                        )
                        label = f"{implementation}:{suffix}"
                        bound[label] = (
                            implementation,
                            bm,
                            (calls[0], act, calls[1]),
                            geometries,
                        )
                        if implementation == "native":
                            for projection in ("up", "down"):
                                if (
                                    payloads["native", projection]
                                    != payloads["af", projection]
                                ):
                                    raise AssertionError(
                                        "matched comparison requires identical compressed parameter bytes"
                                    )
                            if (
                                args.match_af_geometry
                                or bm in (128, 256)
                                or (bm and args.native_block_n)
                            ):
                                af_geometry = bound[f"af:{suffix}"][3]
                                for ours, theirs in zip(geometries, af_geometry):
                                    if any(
                                        ours[key] != theirs[key]
                                        for key in ("k", "n", "bm", "bn")
                                    ):
                                        raise AssertionError(
                                            f"matched tiling differs: {ours}, {theirs}"
                                        )
                point = dict(
                    batch=batch,
                    global_active_experts=active,
                    local_active_experts=local_active,
                    local_routed_rows=rows,
                    max_rows_per_expert=int(counts.max()),
                    estimated_mean_expert_rows=capacity / 384,
                    actual_mean_expert_rows=rows / local_active,
                    results={},
                )
                names = list(bound)
                if number % 2:
                    names.reverse()
                for label in names:
                    implementation, bm, calls, geometry = bound[label]
                    eviction.zero_()
                    stream.synchronize()
                    for call in calls:
                        call()
                    stream.synchronize()
                    actual = out[sample].cpu().float()
                    relative = float(
                        (actual - expected).norm() / expected.norm().clamp_min(1e-20)
                    )
                    passed = bool(actual.isfinite().all()) and relative <= 0.003
                    if not passed:
                        torch.save(
                            dict(
                                actual=actual,
                                expected=expected,
                                x=x[sample].cpu(),
                                counts=counts,
                            ),
                            args.output / "failure.pt",
                        )
                        raise AssertionError(
                            f"independent reference failed: {label=}, {batch=}, {active=}, {relative=}"
                        )
                    point["results"][label] = dict(
                        kernels=[
                            k
                            for call in calls
                            for k in getattr(
                                call, "kernel_names", ("mxfp4_swiglu_prefix",)
                            )
                        ],
                        geometry=geometry,
                        matched_bm_bn=(
                            all(
                                all(
                                    ours[key] == theirs[key]
                                    for key in ("k", "n", "bm", "bn")
                                )
                                for ours, theirs in zip(
                                    geometry, bound["af:" + label.split(":")[1]][3]
                                )
                            )
                            if implementation == "native"
                            else None
                        ),
                        matched_step_k=(
                            all(
                                ours["step_k"] == theirs["step_k"]
                                for ours, theirs in zip(
                                    geometry, bound["af:" + label.split(":")[1]][3]
                                )
                            )
                            if implementation == "native"
                            else None
                        ),
                        unique_expert_bytes=local_active
                        * sum(payloads[implementation, p] for p in ("up", "down")),
                        useful_flops=6 * rows * h * j,
                        reference_relative_rms=relative,
                        reference_rows=sample.cpu().tolist(),
                        reference_passed=passed,
                    )
                report["points"].append(point)
                write_results(args.output / "result.json", report)
                print(json.dumps(point), flush=True)
                del (
                    bound,
                    expected,
                    expected_up,
                    expected_activation,
                    x,
                    gu,
                    activation,
                    out,
                    metadata,
                    sample,
                )
                stream.synchronize()
    report["status"] = "passed"
    write_results(args.output / "result.json", report)


def parse_profile(directory, output):
    from deepseek_v4_1_kernels.benchmarks.mxfp4_decode_sweep import (
        parse_profile as parse_af_profile,
    )

    path = output / "result.json"
    report = json.loads(path.read_text())
    names = {p.parent.parent.parent.name for p in directory.rglob("duration.bin")}
    for point in report["points"]:
        for result in point["results"].values():
            for index, name in enumerate(result["kernels"]):
                if name in names:
                    continue
                if "mxfp4_native_grouped" in name:
                    bn = int(name.split("<")[1].split(">")[0])
                    candidates = [
                        actual
                        for actual in names
                        if "mxfp4_native_grouped" in actual
                        and (f"ILj{bn}E" in actual or f"<{bn}>" in actual)
                    ]
                elif "mxfp4_native_swiglu" in name:
                    candidates = [
                        actual for actual in names if "mxfp4_native_swiglu" in actual
                    ]
                else:
                    candidates = []
                if len(candidates) != 1:
                    raise ValueError(
                        f"cannot resolve profiled kernel {name}: {candidates}, available={sorted(names)}"
                    )
                result["kernels"][index] = candidates[0]
    write_results(path, report)
    parse_af_profile(directory, output)
    report = json.loads(path.read_text())
    for point in report["points"]:
        point["speedups"] = {
            label: point["results"][f"af:{label}"]["us"] / result["us"]
            for key, result in point["results"].items()
            if key.startswith("native:")
            for label in [key.split(":")[1]]
        }
    write_results(path, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--physical", type=int)
    parser.add_argument("--tp", type=int, choices=(1, 2, 4, 8), default=8)
    parser.add_argument("--ep", type=int, choices=(1, 2, 4, 8), default=1)
    parser.add_argument(
        "--batches",
        type=int,
        nargs="+",
        default=[1, 2, 3, 4, 6, 8, 16, 32, 64, 512, 4096, 32768],
    )
    parser.add_argument("--active", type=int, nargs="+", default=[6, 384])
    parser.add_argument(
        "--points",
        type=exact_point,
        nargs="+",
        help="exact BATCH:ACTIVE list; bypasses --batches/--active expansion",
    )
    parser.add_argument(
        "--match-af-geometry",
        action="store_true",
        help="bind native BM/BN to each unchanged AF policy projection; one A/B pair per point",
    )
    parser.add_argument(
        "--native-auto",
        action="store_true",
        help="one true device-auto native/AF-policy pair per point; record geometry differences",
    )
    parser.add_argument(
        "--fixed-bm", type=int, nargs="*", choices=(16, 32, 64, 128, 256), default=[]
    )
    parser.add_argument("--native-block-n", type=int, choices=(64, 128, 256))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--parse-profile", type=Path)
    args = parser.parse_args()
    if args.parse_profile:
        parse_profile(args.parse_profile, args.output)
    else:
        if args.library is None or args.physical is None or args.tp * args.ep != 8:
            parser.error("--library, --physical and TP*EP=8 required")
        if args.points is not None and len(set(args.points)) != len(args.points):
            parser.error("--points must not contain duplicates")
        if args.match_af_geometry and (args.fixed_bm or args.native_block_n):
            parser.error("--match-af-geometry excludes --fixed-bm/--native-block-n")
        if args.native_auto and (
            args.match_af_geometry or args.fixed_bm or args.native_block_n
        ):
            parser.error("--native-auto excludes matched/fixed BM/BN overrides")
        if args.native_block_n and any(
            n % args.native_block_n for n in (4608 // args.tp, 5120)
        ):
            parser.error("--native-block-n must divide both local output widths")
        run(args)


if __name__ == "__main__":
    main()
