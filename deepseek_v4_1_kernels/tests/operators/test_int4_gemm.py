"""INT4 group32: signed extrema, FP16 rounding, tails, guards and Graph updates."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from deepseek_v4_1_kernels.ops.int4 import pack_int4_group32
from deepseek_v4_1_kernels.tests.references.int4 import check, fixture, weight


def run(args):
    if (
        os.environ.get("ASCEND_RT_VISIBLE_DEVICES") != str(args.physical)
        or os.environ.get("ASCEND_DEVICE_ID") != "0"
    ):
        raise ValueError("map the physical NPU explicitly to logical zero")
    args.output.mkdir(parents=True, exist_ok=False)
    from ascendflow.device import health_snapshot

    health = health_snapshot(args.physical, args.output)
    import torch
    import torch_npu  # noqa: F401
    from ascendflow import TorchRuntime
    from deepseek_v4_1_kernels.ops.int4 import Int4Gemm

    torch.set_num_threads(4)
    torch.npu.set_device(0)
    rng, records = np.random.default_rng(231), []

    def prepare(n, k, pk, bn, seed):
        if args.weight_format == "int4":
            codes, scales = fixture(n, k, seed=seed)
            ph, sh = pack_int4_group32(codes, scales, panel_k=pk, block_n=bn)
            reference = weight(codes, scales)
        else:
            from deepseek_v4_1_kernels.builders.mxfp4_grouped import pack_experts
            from deepseek_v4_1_kernels.tests.references.mxfp4_grouped import (
                fixture as mx_fixture,
            )
            from deepseek_v4_1_kernels.tests.references.mxfp4_grouped import (
                weight as mx_weight,
            )

            codes, scales = mx_fixture(1, n, k, seed=seed)
            pp, ss = pack_experts(
                zip(codes, scales), k=k, n=n, count=1, panel_k=pk, block_n=bn
            )
            ph, sh = pp[0], ss[0]
            reference = mx_weight(codes[0], scales[0], k)
        return ph, sh, reference

    with TorchRuntime() as runtime:
        for shape in args.shapes:
            k, n = map(int, shape.split(":"))
            for bm in args.block_m:
                op = Int4Gemm(
                    runtime,
                    k=k,
                    n=n,
                    block_m=bm,
                    weight_format=args.weight_format,
                    decode_slots=args.decode_slots,
                    micro_k=args.micro_k,
                )
                pk, bn = op.params["PANEL_K"], min(op.params["BN"], 128)
                ph, sh, reference = prepare(n, k, pk, bn, 41)
                p, s = torch.from_numpy(ph).npu(), torch.from_numpy(sh).npu()
                for m in (0, 1, 6, 17, 129, 513):
                    source = (rng.standard_normal((m, k)) * 0.125).astype(np.float16)
                    x = torch.from_numpy(source).npu()
                    storage = torch.full(
                        (m * n + 512,), 123, dtype=torch.float16, device="npu:0"
                    )
                    out = storage[256:-256].view(m, n)
                    invoke = op.bind(x, p, s, out=out)
                    invoke()
                    torch.npu.synchronize()
                    result = check(out.cpu().numpy(), source, reference)
                    assert bool((storage[:256] == 123).all()) and bool(
                        (storage[-256:] == 123).all()
                    )
                    np.testing.assert_array_equal(x.cpu(), source)
                    np.testing.assert_array_equal(p.cpu(), ph)
                    np.testing.assert_array_equal(s.cpu(), sh)
                    records.append(dict(k=k, n=n, bm=bm, m=m, mode="eager", **result))
                    print(json.dumps(records[-1]), flush=True)

                stream = torch.npu.Stream()
                with torch.npu.stream(stream):
                    m = 131
                    x = torch.zeros((m, k), dtype=torch.float16, device="npu:0")
                    storage = torch.full(
                        (m * n + 512,), 123, dtype=torch.float16, device="npu:0"
                    )
                    out = storage[256:-256].view(m, n)
                    invoke = op.bind(x, p, s, out=out)
                    invoke()
                    stream.synchronize()
                    graph = torch.npu.NPUGraph()
                    with torch.npu.graph(graph, stream=stream):
                        invoke()
                    addresses = [t.data_ptr() for t in (x, p, s, out)]
                    for iteration in range(3):
                        ph, sh, reference = prepare(n, k, pk, bn, 51 + iteration)
                        source = (rng.standard_normal((m, k)) * 0.125).astype(
                            np.float16
                        )
                        p.copy_(torch.from_numpy(ph))
                        s.copy_(torch.from_numpy(sh))
                        x.copy_(torch.from_numpy(source))
                        out.fill_(123)
                        graph.replay()
                        stream.synchronize()
                        result = check(out.cpu().numpy(), source, reference)
                        assert [t.data_ptr() for t in (x, p, s, out)] == addresses
                        assert bool((storage[:256] == 123).all()) and bool(
                            (storage[-256:] == 123).all()
                        )
                        records.append(
                            dict(
                                k=k,
                                n=n,
                                bm=bm,
                                m=m,
                                mode="graph",
                                iteration=iteration,
                                **result,
                            )
                        )
                        print(json.dumps(records[-1]), flush=True)
                library = op.kernel.artifact_path
                records.append(
                    dict(
                        k=k,
                        n=n,
                        bm=bm,
                        params=op.params,
                        library=str(library),
                        sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
                    )
                )
    report = dict(
        status="passed",
        physical=args.physical,
        weight_format=args.weight_format,
        health=health,
        records=records,
    )
    (args.output / "result.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--shapes", nargs="+", default=["512:256", "5120:4608", "2304:5120"]
    )
    parser.add_argument("--block-m", nargs="+", type=int, default=[16, 128])
    parser.add_argument("--weight-format", choices=("int4", "mxfp4"), default="int4")
    parser.add_argument("--decode-slots", type=int)
    parser.add_argument("--micro-k", type=int)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
