"""DSpark full-block visibility, paged window gather, padding and Graph updates."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from ascendflow.runtime.torch import TorchRuntime

from deepseek_v4_1_kernels.builders.ascendflow import build_operator
from deepseek_v4_1_kernels.ops.attention import DraftAttention, DraftWindow
from deepseek_v4_1_kernels.paths import ROOT
from deepseek_v4_1_kernels.tests.references.draft import oracle_attention, oracle_window
from deepseek_v4_1_kernels.tests.support.native_draft_window import NativeDraftWindow


def run_case(
    runtime,
    artifact,
    native,
    batch,
    total,
    counts,
    prefix,
    records,
    capture=False,
    *,
    gather_root=None,
    capacity=256,
):
    blocks = max(1, batch * 8)
    plan = (
        NativeDraftWindow(batch, capacity=capacity, library=native)
        if gather_root is None
        else DraftWindow(
            runtime,
            batch,
            capacity=capacity,
            library=gather_root / f"b{batch}-s{capacity}/draft_window.so",
        )
    )
    op = DraftAttention(runtime, artifact / "draft_swa.so")
    q = torch.randn(total, 64, 512).bfloat16()
    kv = (torch.randn(blocks, 128, 1, 512) * 0.2).bfloat16()
    table = torch.randperm(blocks).int().reshape(batch, 8)
    cu = torch.tensor(
        [0] + list(torch.tensor(counts).cumsum(0).tolist()), dtype=torch.int32
    )
    lengths = torch.tensor([p + n for p, n in zip(prefix, counts)], dtype=torch.int32)
    sinks = torch.randn(64)
    if counts[0] > 1:
        # Earliest query must attend the last *future* draft row. A causal
        # substitution cannot pass this deliberately separated numerical case.
        q[0].fill_(1)
        last = int(lengths[0]) - 1
        kv[int(table[0, last // 128]), last % 128, 0].fill_(2)
    device = [x.npu() for x in (q, kv, table, cu, lengths, sinks)]
    output = torch.empty_like(device[0])

    def chain():
        window, visible = plan.gather(*device[1:5])
        return op(device[0], window, device[3], visible, device[5], out=output)

    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        for _ in range(2):
            chain()
    stream.synchronize()
    expected_window, expected_visible = oracle_window(kv, table, cu, lengths, capacity)
    torch.testing.assert_close(plan.window.cpu(), expected_window, rtol=0, atol=0)
    torch.testing.assert_close(plan.visible.cpu(), expected_visible, rtol=0, atol=0)
    expected = oracle_attention(q, expected_window, cu, expected_visible, sinks)
    torch.testing.assert_close(
        output.cpu().float(), expected.float(), atol=0.005, rtol=0.02
    )
    if counts[0] > 1 and int(expected_visible[0, 0]) > 0:
        assert bool((output[0].cpu().float() > 1.9).all()), (
            "draft future block was causally masked"
        )
    records.append(
        {
            "kind": "eager",
            "counts": counts,
            "prefix": prefix,
            "max_abs": (output.cpu().float() - expected.float()).abs().max().item(),
        }
    )
    if not capture:
        return
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        chain()
    for generation in range(4):
        q = torch.randn_like(q)
        kv = torch.randn_like(kv) * 0.2
        if generation % 2:
            counts = list(reversed(counts))
        cu = torch.tensor(
            [0] + list(torch.tensor(counts).cumsum(0).tolist()), dtype=torch.int32
        )
        lengths = torch.tensor([n + generation * 63 for n in counts], dtype=torch.int32)
        table = torch.randperm(blocks).int().reshape(batch, 8)
        sinks = torch.randn(64) * (100 if generation == 2 else 1)
        for dst, src in zip(device, (q, kv, table, cu, lengths, sinks)):
            dst.copy_(src)
        torch.npu.synchronize()
        graph.replay()
        torch.npu.synchronize()
        w, v = oracle_window(kv, table, cu, lengths, capacity)
        torch.testing.assert_close(plan.window.cpu(), w, rtol=0, atol=0)
        torch.testing.assert_close(plan.visible.cpu(), v, rtol=0, atol=0)
        expected = oracle_attention(q, w, cu, v, sinks)
        torch.testing.assert_close(
            output.cpu().float(), expected.float(), atol=0.005, rtol=0.02
        )
        records.append(
            {
                "kind": "graph",
                "generation": generation,
                "max_abs": (output.cpu().float() - expected.float()).abs().max().item(),
            }
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical", type=int, default=6)
    parser.add_argument("--build", action="store_true")
    parser.add_argument(
        "--native", type=Path, default=ROOT / "build/native/libdsv41_draft_window.so"
    )
    parser.add_argument(
        "--artifacts", type=Path, default=ROOT / "build/tests/draft-attention"
    )
    parser.add_argument(
        "--gather-af-root", type=Path, help="explicit AF gather artifacts by bN-sS"
    )
    parser.add_argument("--large-draft-artifact", type=Path)
    parser.add_argument(
        "--report", type=Path, default=ROOT / "runs/draft-attention/validation.json"
    )
    args = parser.parse_args()
    assert os.environ.get("ASCEND_RT_VISIBLE_DEVICES") == str(args.physical)
    if args.build:
        for b, t, suffix in (
            (1, 6, ""),
            (4, 16, "-var"),
            (1, 33, "-t33"),
            (43, 257, "-t257"),
        ):
            build_operator(
                "draft_swa",
                args.artifacts.with_name(args.artifacts.name + suffix),
                B=b,
                T=t,
            )
    torch.npu.set_device(0)
    torch.set_num_threads(4)
    torch.manual_seed(12309)
    records = []
    with TorchRuntime() as runtime:
        for prefix in (0, 1, 127, 128, 255, 511):
            run_case(
                runtime,
                args.artifacts,
                args.native,
                1,
                6,
                [6],
                [prefix],
                records,
                prefix == 255,
                gather_root=args.gather_af_root,
            )
        run_case(
            runtime,
            args.artifacts.with_name(args.artifacts.name + "-var"),
            args.native,
            4,
            16,
            [0, 3, 6, 7],
            [0, 128, 255, 511],
            records,
            True,
            gather_root=args.gather_af_root,
        )
        run_case(
            runtime,
            args.artifacts.with_name(args.artifacts.name + "-t33"),
            args.native,
            1,
            33,
            [33],
            [127],
            records,
            gather_root=args.gather_af_root,
        )
        run_case(
            runtime,
            args.artifacts.with_name(args.artifacts.name + "-t257"),
            args.native,
            43,
            257,
            [6] * 42 + [5],
            [127] * 43,
            records,
            gather_root=args.gather_af_root,
        )
        if args.large_draft_artifact:
            run_case(
                runtime,
                args.large_draft_artifact,
                args.native,
                1,
                257,
                [257],
                [127],
                records,
                True,
                gather_root=args.gather_af_root,
                capacity=512,
            )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(
            {
                "status": "passed",
                "physical_device": args.physical,
                "gather_backend": "ascendc"
                if args.gather_af_root is None
                else "ascendflow",
                "cases": records,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"PASS {len(records)} draft gather/attention cases", flush=True)


if __name__ == "__main__":
    main()
