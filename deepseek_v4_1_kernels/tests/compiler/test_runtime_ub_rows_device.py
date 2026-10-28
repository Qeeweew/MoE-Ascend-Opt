"""Independent byte-exact row-prefix/retained-tail oracle and Graph updates."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from deepseek_v4_1_kernels.paths import ROOT
from deepseek_v4_1_kernels.runtime.ascendflow import TorchRuntime
from deepseek_v4_1_kernels.tests.support.compiler import build_probe

DTYPES = {"bf16": torch.bfloat16, "f32": torch.float32, "i64": torch.int64}


def build(directory):
    for name in DTYPES:
        build_probe("runtime_ub_rows_probe", directory / name, DTYPE=name)


def data(dtype):
    if dtype == torch.int64:
        source = (
            torch.arange(3 * 128 * 160).reshape(3, 128, 160).long() * (2**40 + 17)
            - 2**62
        )
        initial = torch.arange(128 * 160).reshape(128, 160).long() * (2**41 + 9)
    else:
        source, initial = (
            torch.randn(3, 128, 160).to(dtype),
            torch.randn(128, 160).to(dtype),
        )
    return source, initial


def reference(source, initial, counts):
    current = initial.clone()
    outputs = []
    for row, count in enumerate(counts[:3].tolist()):
        current[:count, :128] = source[row, :count, :128]
        outputs.append(current.clone())
    return torch.stack(outputs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--physical", type=int, default=6)
    p.add_argument("--build", action="store_true")
    p.add_argument(
        "--artifacts", type=Path, default=ROOT / "build/runtime-ub-rows-device"
    )
    p.add_argument(
        "--report",
        type=Path,
        default=ROOT / "runs/integration/runtime_ub_rows_device.json",
    )
    a = p.parse_args()
    assert os.environ.get("ASCEND_RT_VISIBLE_DEVICES") == str(a.physical)
    if a.build:
        build(a.artifacts)
    health = subprocess.check_output(["npu-smi", "info"], text=True)
    assert (
        health.count("OK") >= 8
        and f"No running processes found in NPU {a.physical}" in health
    )
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = False
    torch.set_num_threads(4)
    torch.manual_seed(20261026)
    records, libraries = [], {}
    with TorchRuntime() as runtime:
        for name, dtype in DTYPES.items():
            library = a.artifacts / name / "runtime_ub_rows_probe.so"
            libraries[str(library.resolve())] = hashlib.sha256(
                library.read_bytes()
            ).hexdigest()
            op = runtime.kernel(library, "runtime_ub_rows_probe")
            source, initial = data(dtype)
            counts = torch.tensor([0, 1, 127, 0, 0, 0, 0, 0], dtype=torch.int32)
            device = [x.npu() for x in (source, initial, counts)]
            storage = torch.full((source.numel() + 64,), -77, dtype=dtype, device="npu")
            out = storage[32:-32].view_as(device[0])

            def call():
                op(source=device[0], initial=device[1], counts=device[2], output=out)

            def check(label):
                expected = reference(source, initial, counts)
                assert torch.equal(
                    out.cpu().view(torch.uint8), expected.view(torch.uint8)
                ), (name, label)
                assert bool(
                    (storage[:32].cpu() == -77).all()
                    and (storage[-32:].cpu() == -77).all()
                )
                records.append(
                    {
                        "dtype": name,
                        "case": label,
                        "counts": counts[:3].tolist(),
                        "exact_bytes": True,
                        "canaries": True,
                    }
                )

            stream = torch.npu.Stream()
            stream.wait_stream(torch.npu.current_stream())
            with torch.npu.stream(stream):
                for _ in range(2):
                    call()
            stream.synchronize()
            check("eager")
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                call()
            for index, values in enumerate(
                ((128, 3, 0), (7, 64, 128), (0, 0, 0), (127, 1, 7))
            ):
                source, initial = data(dtype)
                counts[:3] = torch.tensor(values, dtype=torch.int32)
                for dst, src in zip(device, (source, initial, counts)):
                    dst.copy_(src)
                torch.npu.synchronize()
                graph.replay()
                torch.npu.synchronize()
                check(f"graph{index}")
            del graph
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text(
        json.dumps(
            {
                "status": "passed",
                "physical": a.physical,
                "cases": records,
                "libraries": libraries,
                "health": health,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"PASS {len(records)} dynamic row DMA device checks; {a.report}")


if __name__ == "__main__":
    main()
