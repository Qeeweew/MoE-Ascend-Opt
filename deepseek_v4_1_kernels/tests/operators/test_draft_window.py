"""Independent AF paging gather, native comparison and integer store endpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from ascendflow.runtime.torch import TorchRuntime

from deepseek_v4_1_kernels.builders.ascendflow import build_operator
from deepseek_v4_1_kernels.ops.attention import DraftWindow
from deepseek_v4_1_kernels.paths import ROOT
from deepseek_v4_1_kernels.tests.references.draft import oracle_window
from deepseek_v4_1_kernels.tests.support.compiler import build_probe
from deepseek_v4_1_kernels.tests.support.draft_inputs import data
from deepseek_v4_1_kernels.tests.support.native_draft_window import NativeDraftWindow

GEOMETRIES = ((1, 256), (4, 256), (43, 256), (1, 512))


def artifact(root, batch, capacity):
    return root / f"b{batch}-s{capacity}" / "draft_window.so"


def build(root):
    for batch, capacity in GEOMETRIES:
        build_operator(
            "draft_window",
            artifact(root, batch, capacity).parent,
            B=batch,
            S=capacity,
            PAGES=batch * 8,
            COLUMNS=8,
        )
    for dtype in ("i32", "i64"):
        build_probe("store_index_probe", root / dtype, DTYPE=dtype)


def guards(plan):
    a = torch.full(
        (plan.window.numel() + 64,), 19.0, dtype=torch.bfloat16, device="npu"
    )
    b = torch.full((plan.visible.numel() + 16,), 12345, dtype=torch.int32, device="npu")
    plan.window = a[32:-32].view_as(plan.window)
    plan.visible = b[8:-8].view_as(plan.visible)
    return a, b


def check_guards(bases):
    for base, count, value in ((bases[0], 32, 19), (bases[1], 8, 12345)):
        assert (base[:count].cpu() == value).all() and (
            base[-count:].cpu() == value
        ).all()


def integer_endpoints(runtime, root, records):
    for dtype, bits in ((torch.int32, 32), (torch.int64, 64)):
        label = "i32" if bits == 32 else "i64"
        kernel = runtime.kernel(
            root / label / "store_index_probe.so", "store_index_probe"
        )
        values = torch.tensor(
            [
                -(1 << (bits - 1)),
                (1 << (bits - 1)) - 1,
                -(1 << 24) - 1,
                (1 << 24) + 1,
                -1,
                0,
                1,
                257,
            ],
            dtype=dtype,
        )
        source = values.npu()
        base = torch.full((24,), 91, dtype=dtype, device="npu")
        output = base[8:-8]
        stream = torch.npu.Stream()
        with torch.npu.stream(stream):
            kernel(source=source, output=output)
        stream.synchronize()
        assert torch.equal(output.cpu(), values)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            kernel(source=source, output=output)
        for replay in range(3):
            values = values.flip(0)
            source.copy_(values)
            torch.npu.synchronize()
            graph.replay()
            torch.npu.synchronize()
            assert torch.equal(output.cpu(), values)
            assert (base[:8].cpu() == 91).all() and (base[-8:].cpu() == 91).all()
            records.append(
                {"case": f"store_index/{label}/signed-endpoints-guarded/graph{replay}"}
            )


def test_geometry(runtime, root, native, batch, capacity, records):
    af = DraftWindow(
        runtime, batch, capacity=capacity, library=artifact(root, batch, capacity)
    )
    ref = NativeDraftWindow(batch, capacity=capacity, library=native)
    af_guards, ref_guards = guards(af), guards(ref)
    cpu = data(batch, capacity)
    inputs = [x.npu() for x in cpu]
    stream = torch.npu.Stream()

    def launch():
        af.gather(*inputs)
        ref.gather(*inputs)

    def check(label):
        w, v = oracle_window(*cpu, capacity)
        assert torch.equal(af.window.cpu(), w), label
        assert torch.equal(af.visible.cpu(), v), label
        assert torch.equal(af.window.cpu(), ref.window.cpu()), label
        assert torch.equal(af.visible.cpu(), ref.visible.cpu()), label
        check_guards(af_guards)
        check_guards(ref_guards)
        records.append({"case": f"draft_window/B{batch}S{capacity}/" + label})

    # Counts1..8 plus0/33/257, empty requests and unaligned page boundaries.
    counts_to_test = (
        (*range(9), 33, 64, 126, 127, 128) if batch == 1 and capacity == 256 else (6,)
    )
    for n in counts_to_test:
        if batch == 1 and capacity == 256:
            cpu[2][1] = n
            prefix = 129 if n == 126 else (127 if n % 2 else 255)
            cpu[3][0] = n + prefix
        for dst, src in zip(inputs, cpu):
            dst.copy_(src)
        with torch.npu.stream(stream):
            launch()
        stream.synchronize()
        check(f"eager/count{n}")
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        launch()
    for replay, prefix in enumerate((0, 1, 128, 255, 511)):
        kv, table, cu, lengths = cpu
        kv.normal_()
        table.copy_(torch.randperm(batch * 8).view(batch, 8))
        if batch == 1 and capacity == 256:
            cu[1] = (1, 6, 8, 33, 6)[replay]
        lengths.copy_(cu[1:] - cu[:-1] + prefix)
        for dst, src in zip(inputs, cpu):
            dst.copy_(src)
        torch.npu.synchronize()
        graph.replay()
        torch.npu.synchronize()
        check(f"graph{replay}/prefix{prefix}")


def invalid_and_empty(runtime, root, native, records):
    af = DraftWindow(runtime, 1, library=artifact(root, 1, 256))
    ref = NativeDraftWindow(1, library=native)
    bases = guards(af)
    kv, table, cu, lengths = [x.npu() for x in data(1, 256)]
    for name, count, length, bad_column, page in (
        ("negative-page", 6, 134, 0, -1),
        ("out-of-range-page", 6, 134, 0, 8),
        ("second-page-invalid", 6, 134, 1, -1),
        ("capacity", 129, 257, None, 0),
        ("length-below-query", 6, 5, None, 0),
        ("length-above-table", 6, 1025, None, 0),
        ("negative-query-count", -1, 6, None, 0),
    ):
        table.copy_(torch.arange(8, dtype=torch.int32).view(1, 8))
        if bad_column is not None:
            table[0, bad_column] = page
        cu.copy_(torch.tensor([0, count], dtype=torch.int32))
        lengths.fill_(length)
        af.gather(kv, table, cu, lengths)
        ref.gather(kv, table, cu, lengths)
        assert torch.equal(af.window.cpu(), ref.window.cpu()), name
        assert torch.equal(af.visible.cpu(), ref.visible.cpu()), name
        assert int(af.visible.cpu()[0, 0]) < 0
        check_guards(bases)
        records.append({"case": "draft_window/reject/" + name})
    empty = DraftWindow(runtime, 0)
    w, v = empty.gather(kv, table[:0], cu[:1], lengths[:0])
    assert w.numel() == v.numel() == 0
    records.append({"case": "draft_window/empty-no-launch"})
    try:
        af.gather(kv.float(), table, cu, lengths)
    except ValueError:
        pass
    else:
        raise AssertionError("incorrect KV dtype accepted")
    save = af.window
    af.window = kv.flatten()[: save.numel()].view_as(save)
    try:
        af.gather(kv, table, cu, lengths)
    except ValueError:
        pass
    else:
        raise AssertionError("overlapping KV/window accepted")
    finally:
        af.window = save
    records.append({"case": "draft_window/dtype-and-alias-guards"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical", type=int, default=4)
    parser.add_argument("--build", action="store_true")
    parser.add_argument(
        "--artifacts", type=Path, default=ROOT / "build/tests/draft-window"
    )
    parser.add_argument(
        "--native", type=Path, default=ROOT / "build/native/libdsv41_draft_window.so"
    )
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()
    if args.build:
        build(args.artifacts)
    assert os.environ.get("ASCEND_RT_VISIBLE_DEVICES") == str(args.physical)
    health = subprocess.check_output(["npu-smi", "info"], text=True)
    assert (
        health.count("OK") >= 8
        and f"No running processes found in NPU {args.physical}" in health
    )
    torch.npu.set_device(0)
    torch.set_num_threads(4)
    torch.manual_seed(73109)
    records = []
    with TorchRuntime() as runtime:
        integer_endpoints(runtime, args.artifacts, records)
        for batch, capacity in GEOMETRIES:
            test_geometry(
                runtime, args.artifacts, args.native, batch, capacity, records
            )
        invalid_and_empty(runtime, args.artifacts, args.native, records)
    libraries = [artifact(args.artifacts, *g) for g in GEOMETRIES] + [args.native]
    libraries += [
        args.artifacts / dtype / "store_index_probe.so" for dtype in ("i32", "i64")
    ]
    report = {
        "status": "passed",
        "physical": args.physical,
        "seed": 73109,
        "cases": records,
        "health": health,
        "libraries": {
            str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in libraries
        },
        "dsl_sha256": hashlib.sha256(
            (ROOT / "ascendflow_ops/draft_window.py").read_bytes()
        ).hexdigest(),
    }
    target = args.report or ROOT / "runs/tests/draft-window.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2) + "\n")
    print("PASS", len(records), target, flush=True)


if __name__ == "__main__":
    main()
