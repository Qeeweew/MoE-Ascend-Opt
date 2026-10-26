"""Independent FP32 CPU oracles, eager calls and updated-input NPU Graph replay.

ASCEND_RT_VISIBLE_DEVICES=4 ASCEND_DEVICE_ID=0 deepseek_v4_1_kernels/.venv/bin/python \
  -m deepseek_v4_1_kernels.tests.operators.test_attention_elementwise --physical 4 --build
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from ascendflow.runtime.torch import TorchRuntime

from deepseek_v4_1_kernels.builders.ascendflow import build_operator
from deepseek_v4_1_kernels.ops.attention import SparseAttention, WindowAttention
from deepseek_v4_1_kernels.ops.elementwise import ClippedSwiGLU, RMSNorm
from deepseek_v4_1_kernels.paths import ROOT
from deepseek_v4_1_kernels.tests.references.attention import (
    attention_data,
    attention_oracle,
)


def compare(actual, expected, label, *, atol=0.005, rtol=0.02):
    actual = actual.cpu().float()
    assert torch.isfinite(actual).all(), label
    torch.testing.assert_close(
        actual, expected.float(), atol=atol, rtol=rtol, msg=label
    )
    return {
        "case": label,
        "max_abs": (actual - expected.float()).abs().max().item()
        if actual.numel()
        else 0.0,
    }


def elementwise(runtime, directory, records):
    norm = RMSNorm(runtime, directory / "rms_norm/rms_norm.so")
    swiglu = ClippedSwiGLU(runtime, directory / "clipped_swiglu/clipped_swiglu.so")
    for mode, op, d in (("rms", norm, 5120), ("swiglu", swiglu, 2304)):
        for m in (0, 1, 2, 3, 4, 5, 6, 7, 8, 33, 257):
            x = torch.randn(m, d).bfloat16()
            if mode == "rms":
                if m:
                    x[0].zero_()
                if m > 1:
                    x[1].fill_(1e-30)
                if m > 2:
                    x[2].fill_(1e-10)
                extra = torch.randn(d).bfloat16()
                expected = (
                    x.float()
                    * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-20)
                    * extra.float()
                ).bfloat16()
            else:
                extra = (torch.randn(m, d) * 20).bfloat16()
                if m:
                    x[0, :7] = torch.tensor(
                        [-1e30, -1000, -100, -10, 0, 10, 1000]
                    ).bfloat16()
                gate = x.float().clamp(max=10)
                expected = (
                    torch.nn.functional.silu(gate) * extra.float().clamp(-10, 10)
                ).bfloat16()
            a, b = x.npu(), extra.npu()
            output = torch.empty_like(a)
            stream = torch.npu.Stream()
            with torch.npu.stream(stream):
                for _ in range(2):
                    op(a, b, out=output)
            stream.synchronize()
            records.append(
                compare(output, expected, f"{mode}/M{m}/eager", atol=0.0001, rtol=0.008)
            )
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                op(a, b, out=output)
            for replay in range(2):
                x = torch.randn(m, d).bfloat16()
                extra = torch.randn_like(extra)
                if mode == "rms":
                    expected = (
                        x.float()
                        * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-20)
                        * extra.float()
                    ).bfloat16()
                else:
                    gate = x.float().clamp(max=10)
                    expected = (
                        torch.nn.functional.silu(gate) * extra.float().clamp(-10, 10)
                    ).bfloat16()
                a.copy_(x)
                b.copy_(extra)
                torch.npu.synchronize()
                graph.replay()
                torch.npu.synchronize()
                records.append(
                    compare(
                        output,
                        expected,
                        f"{mode}/M{m}/graph{replay}",
                        atol=0.0001,
                        rtol=0.008,
                    )
                )


def attention(runtime, directory, records, variant=False, large_tokens=0):
    b, t, max_seq = (4, 16, 1024) if variant else (1, large_tokens or 6, 4096)
    qlens_cases = (
        [[t]]
        if not variant
        else [[0, 2, 0, 14], [1, 2, 6, 7], [3, 4, 5, 4], [8, 0, 8, 0], [6, 6, 4, 0]]
    )
    for mode in ("swa", "c1", "c2"):
        artifact = directory / (mode + ("-var" if variant else ""))
        entry = "swa_mla" if mode == "swa" else "sparse_mla"
        cls = WindowAttention if mode == "swa" else SparseAttention
        op = cls(runtime, artifact / (entry + ".so"))
        for qlens in qlens_cases:
            for case in (
                "empty",
                "short",
                "mixed",
                "narrow",
                "duplicate",
                "padding",
                "full",
                "sinks",
            ):
                cpu_args = attention_data(mode, b, t, max_seq, case, qlens)
                expected = attention_oracle(mode, cpu_args)
                device_args = [x.npu() for x in cpu_args]
                output = torch.empty_like(device_args[0])
                op(*device_args, out=output)
                records.append(
                    compare(output, expected, f"{mode}/{qlens}/{case}/eager")
                )
        # Stable allocation capture, then change Q, caches, indices, Cu and lengths.
        stream = torch.npu.Stream()
        with torch.npu.stream(stream):
            for _ in range(2):
                op(*device_args, out=output)
        stream.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            op(*device_args, out=output)
        for replay, case in enumerate(("short", "padding", "empty", "sinks")):
            cpu_args = attention_data(
                mode, b, t, max_seq, case, qlens_cases[replay % len(qlens_cases)]
            )
            for dest, source in zip(device_args, cpu_args):
                dest.copy_(source)
            torch.npu.synchronize()
            graph.replay()
            torch.npu.synchronize()
            records.append(
                compare(
                    output,
                    attention_oracle(mode, cpu_args),
                    f"{mode}/var{variant}/graph{replay}",
                )
            )
        # Empty wrapper invocation performs no launch and has no batch cap.
        empty = list(device_args)
        empty[0] = empty[0][:0]
        assert op(*empty).shape[0] == 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--physical", type=int, default=4)
    p.add_argument("--build", action="store_true")
    p.add_argument("--output", type=Path, default=ROOT / "build/af")
    p.add_argument("--report-dir", type=Path, default=ROOT / "runs/af-agent")
    p.add_argument("--only", choices=("all", "elementwise", "attention"), default="all")
    p.add_argument("--variant", action="store_true")
    p.add_argument("--large-tokens", type=int, default=0)
    args = p.parse_args()
    assert os.environ.get("ASCEND_RT_VISIBLE_DEVICES") == str(args.physical)
    if args.build:
        names = ["rms_norm", "clipped_swiglu"] if args.only == "elementwise" else []
        if args.only == "all":
            names += ["rms_norm", "clipped_swiglu"]
        if args.only in {"all", "attention"}:
            names += ["swa", "c1", "c2"]
        for name in names:
            params = {}
            suffix = ""
            if args.large_tokens and name in {"swa", "c1", "c2"}:
                params = {"B": 1, "T": args.large_tokens, "MAX_SEQ": 4096}
            if args.variant and name in {"swa", "c1", "c2"}:
                suffix = "-var"
                params = {"B": 4, "T": 16, "MAX_SEQ": 1024}
                params.update(
                    {"BLOCKS": 32}
                    if name == "swa"
                    else {"ORI_BLOCKS": 32, "CMP_BLOCKS": 32}
                )
            print("BUILD", name, params, flush=True)
            build_operator(name, args.output / (name + suffix), **params)
    health = subprocess.check_output(["npu-smi", "info"], text=True)
    assert health.count("OK") >= 8, health
    assert "No running processes found in NPU " + str(args.physical) in health, health
    torch.npu.set_device(0)
    torch.set_num_threads(4)
    torch.manual_seed(2394)
    records = []
    with TorchRuntime() as runtime:
        if args.only in {"all", "elementwise"}:
            elementwise(runtime, args.output, records)
        if args.only in {"all", "attention"}:
            attention(runtime, args.output, records, args.variant, args.large_tokens)
    out = args.report_dir
    out.mkdir(parents=True, exist_ok=True)
    report = out / (
        args.only
        + ("-var" if args.variant else "")
        + (f"-t{args.large_tokens}" if args.large_tokens else "")
        + ".json"
    )
    report.write_text(
        json.dumps(
            {
                "physical_device": args.physical,
                "status": "passed",
                "cases": records,
                "health": health,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"PASS {len(records)} comparisons; {report}", flush=True)


if __name__ == "__main__":
    main()
