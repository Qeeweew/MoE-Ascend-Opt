"""Single-UB mHC nested loops: eager, empty/small/large M and updated-input Graph."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from deepseek_v4_1_kernels.paths import ROOT
from deepseek_v4_1_kernels.runtime.ascendflow import TorchRuntime
from deepseek_v4_1_kernels.tests.references.mhc import check_bf16, combine_reference
from deepseek_v4_1_kernels.tests.support.compiler import build_probe


def build(directory):
    return build_probe("mhc_nested_raw", directory, entry="mhc_combine_norm")


def case(kernel, rows, initial, records):
    q = torch.randn(rows, 4, 5120).bfloat16()
    pre = torch.rand(rows, 4)
    weight = torch.randn(5120)
    buffers = [value.npu() for value in (q, pre, weight)]
    storage = torch.full((rows + 2, 5120), -127.0, dtype=torch.bfloat16, device="npu")
    out = storage[1:-1]
    stream = torch.npu.Stream()

    def launch():
        kernel(
            Residual=buffers[0],
            PreviousPre=buffers[1],
            NormWeight=buffers[2],
            Out=out,
            Initial=initial,
        )

    def check(mode):
        expected = combine_reference(q, None if initial else pre, weight)
        # The source specifies separate FP32 multiply/add operations and a
        # BF16 handoff. A GEMM/einsum reference may fuse or regroup four terms;
        # near a BF16 midpoint that is a different valid reduction order.
        if initial:
            mixed32 = q[:, 0].float()
        else:
            terms = (pre[:, :, None] * q.float()).unbind(1)
            mixed32 = ((terms[0] + terms[1]) + terms[2]) + terms[3]
        mixed32 = mixed32.bfloat16().float()
        fp32 = (
            mixed32
            * torch.rsqrt(mixed32.square().mean(-1, keepdim=True) + 1e-20)
            * weight
        ).bfloat16()
        relative = check_bf16(out, expected, fp32=fp32)
        assert bool((storage[[0, -1]].cpu() == -127).all()), "output canary overwritten"
        records.append(
            {
                "rows": rows,
                "initial": initial,
                "mode": mode,
                "relative_error": relative,
                "max_abs": (out.cpu().float() - expected.float()).abs().max().item()
                if rows
                else 0.0,
            }
        )

    with torch.npu.stream(stream):
        launch()
        launch()
    stream.synchronize()
    check("eager")
    if rows not in (6, 41, 257, 512):
        return
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        launch()
    addresses = [value.data_ptr() for value in [*buffers, out]]
    for generation in range(3):
        q = torch.randn_like(q)
        pre = torch.rand_like(pre)
        weight = torch.randn_like(weight)
        for target, source in zip(buffers, (q, pre, weight)):
            target.copy_(source)
        torch.npu.synchronize()
        graph.replay()
        torch.npu.synchronize()
        assert addresses == [value.data_ptr() for value in [*buffers, out]]
        check(f"graph{generation}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical", type=int, default=6)
    parser.add_argument("--build", action="store_true")
    parser.add_argument(
        "--artifacts", type=Path, default=ROOT / "build/tests/compiler/nested-raw"
    )
    parser.add_argument(
        "--report", type=Path, default=ROOT / "runs/tests/compiler-nested-raw.json"
    )
    args = parser.parse_args()
    if args.build:
        build(args.artifacts)
    assert os.environ.get("ASCEND_RT_VISIBLE_DEVICES") == str(args.physical)
    torch.npu.set_device(0)
    torch.set_num_threads(4)
    torch.manual_seed(20261026)
    records = []
    library = (args.artifacts / "mhc_combine_norm.so").resolve()
    with TorchRuntime() as runtime:
        kernel = runtime.kernel(library, "mhc_combine_norm")
        for rows in (0, 1, 6, 39, 40, 41, 80, 81, 257, 512):
            for initial in (0, 1):
                case(kernel, rows, initial, records)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(
            {
                "status": "passed",
                "physical": args.physical,
                "cases": records,
                "library": str(library),
                "library_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
            },
            indent=2,
        )
        + "\n"
    )
    print(f"PASS {len(records)} nested-raw cases", flush=True)


if __name__ == "__main__":
    main()
