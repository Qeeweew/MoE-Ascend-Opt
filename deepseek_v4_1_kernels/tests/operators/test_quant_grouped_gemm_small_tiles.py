"""Arch22 MMAD fence regression around the ten-fractal accumulator boundary."""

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
    from deepseek_v4_1_kernels.benchmarks.int4_gemm import matched_weights
    from deepseek_v4_1_kernels.ops.quant_grouped_gemm import NativeGroupedGemm, geometry

    torch.set_num_threads(4)
    torch.npu.set_device(0)
    rng = np.random.default_rng(103)
    experts, capacity = 3, 202
    distributions = (
        [6, 17, 33],
        [0, 0, 16],
        [16] * 3,
        [32, 0, 32],
        [65, 1, 17],
        [0] * 3,
        [0, 128, 0],
        [0, 0, 195],
    )
    records = []
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        for k, n in (
            (96, 64),
            (96, 128),
            (96, 192),
            (512, 256),
            (224, 320),
            (736, 704),
        ):
            tile = geometry(k, n)
            ph, sh, weights = matched_weights(n, k, tile["PANEL_K"], tile["PACK_N"])
            p = torch.from_numpy(ph).npu().expand(experts, -1).contiguous()
            x = torch.empty((capacity, k), dtype=torch.float16, device="npu:0")
            storage = x.new_full((capacity * n + 512,), 123)
            out = storage[256:-256].view(capacity, n)
            for fmt in ("mxfp4", "int4"):
                compact = fmt == "mxfp4"
                scale_values = []
                for factor in (1.0, 0.5):
                    values = sh * factor
                    if compact:
                        tagged = np.where(
                            values < 2**-14, -values.astype(np.float64) * 1024, values
                        ).astype(np.float16)
                        values = (tagged.view(np.uint16) >> 8).astype(np.uint8)
                        values = (
                            values.reshape(-1, 2, 16).transpose(0, 2, 1)
                            .reshape(sh.shape).copy()
                        )
                    scale_values.append(
                        torch.from_numpy(values).npu().expand(experts, -1).contiguous()
                    )
                scales = torch.empty_like(scale_values[0])
                for metadata in (False, True):
                    routing = torch.zeros(
                        4 + 4 * experts if metadata else experts,
                        dtype=torch.int64,
                        device="npu:0",
                    )
                    for bm in (16, 128, 256):
                        op = NativeGroupedGemm(
                            k,
                            n,
                            experts=experts,
                            weight_format=fmt,
                            metadata=metadata,
                            block_m=bm,
                        )
                        call = op.bind(x, p, scales, routing, out=out)
                        x.zero_()
                        routing.zero_()
                        call()
                        stream.synchronize()
                        graph = torch.npu.NPUGraph()
                        with torch.npu.graph(graph, stream=stream):
                            call()
                        checked = 0
                        for index, counts in enumerate(distributions):
                            ends = np.cumsum(counts)
                            host_route = ends
                            if metadata:
                                host_route = np.full(
                                    4 + 4 * experts, -1, dtype=np.int64
                                )
                                host_route[:4] = [
                                    sum(v > 0 for v in counts),
                                    ends[-1],
                                    0,
                                    1,
                                ]
                                begin, offset = 0, 4
                                for expert, count in enumerate(counts):
                                    if count:
                                        host_route[offset : offset + 4] = [
                                            expert,
                                            begin,
                                            count,
                                            0,
                                        ]
                                        offset += 4
                                    begin += count
                            routing.copy_(torch.from_numpy(host_route))
                            factor = 0.5 if index % 2 else 1.0
                            scales.copy_(scale_values[index % 2])
                            for invoke in (call, graph.replay):
                                source = (
                                    rng.standard_normal((capacity, k)) / 8
                                ).astype(np.float16)
                                x.copy_(torch.from_numpy(source))
                                out.fill_(123)
                                invoke()
                                stream.synchronize()
                                valid = int(ends[-1])
                                expected = np.full((capacity, n), 123, dtype=np.float16)
                                expected[:valid] = (
                                    source[:valid].astype(np.float64)
                                    @ (weights[fmt].astype(np.float64) * factor).T
                                ).astype(np.float16)
                                np.testing.assert_allclose(
                                    out.cpu(), expected, rtol=0.002, atol=0.002
                                )
                                np.testing.assert_array_equal(out[valid:].cpu(), 123)
                                assert bool((storage[:256] == 123).all())
                                assert bool((storage[-256:] == 123).all())
                                checked += 1
                        records.append(
                            dict(
                                k=k,
                                n=n,
                                format=fmt,
                                metadata=metadata,
                                bm=bm,
                                checks=checked,
                            )
                        )
                        del graph, call, op
    result = dict(
        status="passed",
        health=health,
        cases=records,
        checks=sum(r["checks"] for r in records),
    )
    (args.output / "device.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            dict(status="passed", variants=len(records), checks=result["checks"])
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
