"""Real checkpoint BF16 projection/norm dimensions and actual decoded weights."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from deepseek_v4_1_kernels.ops.elementwise import RMSNorm
from deepseek_v4_1_kernels.ops.projection import DenseProjection, repack_linear
from deepseek_v4_1_kernels.paths import ROOT
from deepseek_v4_1_kernels.runtime.ascendflow import TorchRuntime
from deepseek_v4_1_kernels.tests.references.fp8_weight import (
    reference as decode_reference,
)
from deepseek_v4_1_kernels.tests.references.projection import (
    bf16_dot_envelope,
    output_canary,
)

DENSE = {
    "q-a": ("layers.0.attn.wq_a.weight", 5120, 1280, 128),
    "q-b": ("layers.0.attn.wq_b.weight", 1280, 32768, 128),
    "index-q": ("layers.2.attn.indexer.wq_b.weight", 1280, 4096, 128),
    "wo-b": ("layers.0.attn.wo_b.weight", 8192, 5120, 128),
    "main-kv": ("layers.0.attn.wkv.weight", 5120, 512, 128),
    "index-weights": ("layers.2.attn.indexer.weights_proj.weight", 5120, 32, 32),
}
NORMS = {1280: "layers.0.attn.q_norm.weight", 512: "layers.0.attn.kv_norm.weight"}


class Checkpoint:
    def __init__(self, directory):
        self.directory = directory
        self.index = json.loads(
            (directory / "model.safetensors.index.json").read_text()
        )["weight_map"]
        self.headers, self.records = {}, {}

    def raw(self, key):
        shard = self.directory / self.index[key]
        if shard not in self.headers:
            with shard.open("rb") as file:
                size = struct.unpack("<Q", file.read(8))[0]
                payload = file.read(size)
                self.headers[shard] = (
                    json.loads(payload),
                    8 + size,
                    hashlib.sha256(payload).hexdigest(),
                )
        header, base, sha = self.headers[shard]
        spec = header[key]
        with shard.open("rb") as file:
            first, last = spec["data_offsets"]
            file.seek(base + first)
            payload = bytearray(file.read(last - first))
        assert len(payload) == last - first
        self.records[key] = {
            "shard": str(shard),
            "shape": spec["shape"],
            "dtype": spec["dtype"],
            "header_sha256": sha,
            "payload_sha256": hashlib.sha256(payload).hexdigest(),
        }
        dtype = torch.bfloat16 if spec["dtype"] == "BF16" else torch.uint8
        return torch.frombuffer(payload, dtype=dtype).reshape(spec["shape"])

    def bf16(self, key):
        value = self.raw(key)
        if value.dtype == torch.bfloat16:
            return value
        return decode_reference(value, self.raw(key.removesuffix(".weight") + ".scale"))


def build(base):
    tasks = [
        (
            "dense_projection",
            base / label,
            {"K": k, "COLUMNS": n, "BN": bn, "OUT_DTYPE": "bf16"},
        )
        for label, (_, k, n, bn) in DENSE.items()
    ]
    tasks += [("rms_norm", base / f"rms-{d}", {"D": d}) for d in NORMS]

    def one(task):
        name, path, params = task
        source = (
            "import json,sys; from deepseek_v4_1_kernels.builders.ascendflow import build_operator; "
            "build_operator(sys.argv[1],sys.argv[2],**json.loads(sys.argv[3]))"
        )
        subprocess.run(
            [sys.executable, "-c", source, name, str(path), json.dumps(params)],
            check=True,
        )

    with ThreadPoolExecutor(max_workers=2) as workers:
        list(workers.map(one, tasks))


def canary(allocation):
    assert (allocation[:32].cpu() == 7).all() and (allocation[-32:].cpu() == 7).all()


def dense(runtime, base, checkpoint, records):
    for label, (key, k, n, _) in DENSE.items():
        weight = checkpoint.bf16(key)
        assert tuple(weight.shape) == (n, k) and torch.isfinite(weight).all()
        op = DenseProjection(runtime, base / label / "dense_projection.so")
        packed = repack_linear(weight).npu()
        checkpoint_weight = weight
        for m in (1, 6, 33):
            weight = checkpoint_weight
            packed.copy_(repack_linear(weight))
            x = (torch.randn(m, k) * 0.3).bfloat16()
            source = x.npu()
            output, allocation = output_canary((m, n), torch.bfloat16)
            stream = torch.npu.Stream()
            stream.wait_stream(torch.npu.current_stream())
            with torch.npu.stream(stream):
                op(source, packed, out=output)
            stream.synchronize()

            def check(
                mode,
                x=x,
                weight=weight,
                label=label,
                m=m,
                output=output,
                allocation=allocation,
            ):
                details = bf16_dot_envelope(output, x, weight, label)
                canary(allocation)
                records.append({"case": f"{label}/M{m}/" + mode, **details})

            check("eager")
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                op(source, packed, out=output)
            for replay in range(2):
                x = (torch.randn(m, k) * 0.3).bfloat16()
                if replay == 1:
                    weight = weight.flip(-1).contiguous()
                    packed.copy_(repack_linear(weight))
                source.copy_(x)
                torch.npu.synchronize()
                graph.replay()
                torch.npu.synchronize()
                details = bf16_dot_envelope(output, x, weight, label)
                canary(allocation)
                records.append({"case": f"{label}/M{m}/graph{replay}", **details})
        print("PASS real checkpoint", label, (k, n), flush=True)


def norms(runtime, base, checkpoint, records):
    for d, key in NORMS.items():
        checkpoint_weight = checkpoint.bf16(key)
        assert tuple(checkpoint_weight.shape) == (d,)
        op = RMSNorm(runtime, base / f"rms-{d}" / "rms_norm.so")
        gamma = checkpoint_weight.npu()
        for m in (0, 1, 2, 3, 4, 5, 6, 7, 8, 33, 257):
            weight = checkpoint_weight
            gamma.copy_(weight)
            x = torch.randn(m, d).bfloat16()
            for row, value in ((0, 0.0), (1, 1e-30), (2, 1e-10), (3, 1e10)):
                if m > row:
                    x[row].fill_(value)
            source = x.npu()
            output, allocation = output_canary((m, d), torch.bfloat16)
            stream = torch.npu.Stream()
            stream.wait_stream(torch.npu.current_stream())
            with torch.npu.stream(stream):
                op(source, gamma, out=output)
            stream.synchronize()

            def check(
                mode, x=x, weight=weight, d=d, m=m, output=output, allocation=allocation
            ):
                h = x.double()
                reference = (
                    (
                        h
                        * torch.rsqrt(h.square().mean(-1, keepdim=True) + 1e-20)
                        * weight.double()
                    )
                    .bfloat16()
                    .float()
                )
                got = output.cpu().float()
                torch.testing.assert_close(got, reference, atol=0.0001, rtol=0.008)
                canary(allocation)
                records.append(
                    {
                        "case": f"rms/D{d}M{m}/" + mode,
                        "max_abs": (got - reference).abs().max().item()
                        if got.numel()
                        else 0.0,
                    }
                )

            check("eager")
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                op(source, gamma, out=output)
            for replay in range(2):
                x = torch.randn(m, d).bfloat16()
                weight = torch.randn(d).bfloat16()
                source.copy_(x)
                gamma.copy_(weight)
                torch.npu.synchronize()
                graph.replay()
                torch.npu.synchronize()
                check(f"graph{replay}", x=x, weight=weight)
        print("PASS norm", d, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical", type=int, default=4)
    parser.add_argument("--build", action="store_true")
    parser.add_argument(
        "--artifacts", type=Path, default=ROOT / "build/tests/checkpoint"
    )
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("/mnt/models/DeepSeek-V4.1-Flash-1017")
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=ROOT / "runs/checkpoint/real_projection_norm_910b3.json",
    )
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
    torch.manual_seed(34629)
    torch.npu.config.allow_internal_format = False
    checkpoint = Checkpoint(args.checkpoint)
    records = []
    with TorchRuntime() as runtime:
        dense(runtime, args.artifacts, checkpoint, records)
        norms(runtime, args.artifacts, checkpoint, records)
    libraries = [args.artifacts / label / "dense_projection.so" for label in DENSE]
    libraries += [args.artifacts / f"rms-{d}" / "rms_norm.so" for d in NORMS]
    report = {
        "status": "passed",
        "physical": args.physical,
        "seed": 34629,
        "cases": records,
        "checkpoint_tensors": checkpoint.records,
        "health": health,
        "oracle": "CPU decoded actual checkpoint BF16; FP64 dot and FP32 accumulation/BF16 envelope; FP64 RMS",
        "libraries": {
            str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in libraries
        },
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print("PASS", len(records), args.report, flush=True)


if __name__ == "__main__":
    main()
