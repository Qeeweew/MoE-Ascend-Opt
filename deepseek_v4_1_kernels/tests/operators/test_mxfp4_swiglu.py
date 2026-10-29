"""FP16 SwiGLU storage, FP32 arithmetic, canaries and changing Graph inputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def run(args):
    from ascendflow.device import health_snapshot

    args.output.mkdir(parents=True, exist_ok=False)
    health = health_snapshot(args.physical, args.output)
    import torch
    import torch_npu  # noqa: F401
    from deepseek_v4_1_kernels.ops.mxfp4_grouped_gemm import MXFP4SwiGLU
    from deepseek_v4_1_kernels.runtime.ascendflow import TorchRuntime

    torch.npu.set_device(0)
    torch.set_num_threads(1)
    rng = np.random.default_rng(352)
    records = []

    def values(rows, d):
        x = (rng.standard_normal((rows, 2 * d)) * 15).astype(np.float16)
        if rows:
            edges = np.array(
                [-65504, -1000, -100, -30, -10, -1, -0.0, 0.0, 1, 10, 11, 65504],
                dtype=np.float16,
            )
            x.flat[: min(len(edges), x.size)] = edges[: min(len(edges), x.size)]
        return x

    def check(out, x, guards):
        gate, up = np.split(x.astype(np.float32), 2, axis=-1)
        gate = np.minimum(gate, 10)
        up = np.clip(up, -10, 10)
        # Independent stable FP32 expression; no AscendFlow helper involved.
        e = np.exp(-np.abs(gate))
        sigmoid = np.where(gate >= 0, 1 / (1 + e), e / (1 + e))
        expected = (gate * sigmoid * up).astype(np.float16)
        actual = out.cpu().numpy()
        np.testing.assert_allclose(actual, expected, rtol=0.001, atol=2e-6)
        assert all(bool((g == 123).all()) for g in guards)
        error = (
            float(
                np.max(np.abs(actual.astype(np.float32) - expected.astype(np.float32)))
            )
            if actual.size
            else 0.0
        )
        records.append({"rows": len(x), "d": out.shape[1], "max_abs_error": error})

    with TorchRuntime() as runtime:
        geometries = (
            [(288, 640, 512), (576, 1152, 768), (1152, 2304, 1280)]
            if args.padded
            else [(d, 2 * d, d) for d in args.dims]
        )
        for d, input_width, output_width in geometries:
            key = (
                str(d)
                if input_width == 2 * d and output_width == d
                else (f"{d}-in{input_width}-out{output_width}")
            )
            op = MXFP4SwiGLU(
                runtime, args.artifact / key / "mxfp4_swiglu.so", logical_d=d
            )
            assert all(t["dtype"] == "f16" for t in op.kernel.metadata["tensors"])
            for rows in (0, 1, 6, 33, 2048, *([32768] if d == 2304 else [])):
                source = values(rows, d)
                padded = np.full((rows, input_width), np.nan, dtype=np.float16)
                padded[:, : 2 * d] = source
                x = torch.from_numpy(padded).npu()
                storage = torch.full(
                    (rows * output_width + 64,),
                    123,
                    dtype=torch.float16,
                    device="npu:0",
                )
                out = storage[32:-32].view(rows, output_width)
                op(x, out=out)
                check(out[:, :d], source, (storage[:32], storage[-32:]))
                assert bool((out[:, d:] == 0).all())
            stream = torch.npu.Stream()
            with torch.npu.stream(stream):
                x = torch.empty((33, input_width), dtype=torch.float16, device="npu:0")
                out = torch.empty(
                    (33, output_width), dtype=torch.float16, device="npu:0"
                )
                x.zero_()
                call = op.bind(x, out=out)
                call()
                stream.synchronize()
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph, stream=stream):
                    call()
                addresses = [x.data_ptr(), out.data_ptr()]
                for _ in range(3):
                    source = values(33, d)
                    x.fill_(float("nan"))
                    x[:, : 2 * d].copy_(torch.from_numpy(source))
                    graph.replay()
                    stream.synchronize()
                    check(out[:, :d], source, ())
                    assert bool((out[:, d:] == 0).all())
                    assert [x.data_ptr(), out.data_ptr()] == addresses
    (args.output / "result.json").write_text(
        json.dumps({"health": health, "cases": records}, indent=2) + "\n"
    )
    print(f"PASS: {len(records)} FP16/FP32 SwiGLU cases", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical", type=int, required=True)
    parser.add_argument(
        "--artifact",
        type=Path,
        default=Path("deepseek_v4_1_kernels/build/af/mxfp4_swiglu"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--padded", action="store_true", help="test TP2/4/8 storage widths"
    )
    parser.add_argument(
        "--dims",
        type=int,
        nargs="+",
        default=(32, 64, 128, 256, 512, 288, 576, 1152, 2304),
    )
    run(parser.parse_args())
