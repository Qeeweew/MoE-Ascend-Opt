"""910B qualification: independent E2M1 reference, guards and changing Graph inputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from deepseek_v4_1_kernels.builders.mxfp4_grouped import build_grouped, pack_experts
from deepseek_v4_1_kernels.tests.references.mxfp4_grouped import (
    checkpoint,
    fixture,
    weight,
)


def check(actual, x, weights, ends):
    actual = actual.cpu().numpy()
    assert np.isfinite(actual).all()
    begin, maximum, checked = 0, 0.0, 0
    for w, end in zip(weights, ends):
        # Full outputs for small problems; explicitly sampled rows for real shapes.
        rows = np.arange(begin, end)
        if len(rows) * w.size > 100_000_000:
            rows = np.unique(np.linspace(begin, end - 1, 17, dtype=int))
        if len(rows):
            expected = (x[rows].astype(np.float64) @ w.astype(np.float64).T).astype(
                np.float16
            )
            error = np.abs(
                actual[rows].astype(np.float32) - expected.astype(np.float32)
            )
            maximum = max(maximum, float(error.max()))
            np.testing.assert_allclose(actual[rows], expected, rtol=0.002, atol=0.002)
            checked += len(rows) * w.shape[0]
        begin = end
    np.testing.assert_array_equal(actual[ends[-1] :], 123)
    return {
        "max_abs_error": maximum,
        "checked_elements": checked,
        "full_output": checked == ends[-1] * actual.shape[1],
    }


def run(args):
    from ascendflow.device import health_snapshot

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    health = health_snapshot(args.physical, output)
    if args.build:
        build_grouped(
            args.artifact,
            experts=args.experts,
            k=args.k,
            n=args.n,
            policy=args.policy,
            metadata=args.metadata,
        )

    # Initialize Torch only after the physical mapping and health check.
    import torch
    import torch_npu  # noqa: F401
    from ascendflow import TorchRuntime
    from deepseek_v4_1_kernels.ops.mxfp4_grouped_gemm import MXFP4GroupedGemm, native_policy
    torch.npu.set_device(0)
    rng = np.random.default_rng(31)
    records = []
    with TorchRuntime() as runtime:
        op = MXFP4GroupedGemm(
            runtime,
            logical_k=args.k,
            logical_n=args.n,
            metadata=args.metadata,
            experts=args.experts,
            policy=args.policy,
        )
        e, n, k = op.experts, op.n, op.k

        def compute(x, p, s, gl, out, metadata):
            op(x, p, s, metadata if args.metadata else gl, out=out)

        def metadata_values(ends):
            records, begin = [], 0
            for expert, end in enumerate(ends):
                if end > begin:
                    records += [expert, begin, end - begin, 0]
                begin = end
            values = torch.full((4 * (e + 1),), -1, dtype=torch.int64)
            values[:4] = torch.tensor([len(records) // 4, begin, 0, 1])
            values[4:4 + len(records)] = torch.tensor(records, dtype=torch.int64)
            return values

        codes, exponents = (
            fixture(e, n, k)
            if args.model is None
            else checkpoint(
                args.model,
                np.linspace(0, 383, e, dtype=int),
                projection=args.projection,
            )
        )
        # Infer PK from the actual artifact, including TP K tails.
        policy = native_policy(k, n, policy=args.policy)
        pk = policy["PANEL_K"]
        p_host, s_host = pack_experts(
            zip(codes, exponents), n=n, k=k, count=e, panel_k=pk, storage_n=op.n
        )
        weights = [weight(c, s, k) for c, s in zip(codes, exponents)]
        p, s = torch.from_numpy(p_host).npu(), torch.from_numpy(s_host).npu()
        cases = [([0] * e, 0), ([0] * e, 19)]
        for rows in (1, 6, 33, 129, 513, 1537):
            counts = [rows if j % 3 != 1 else 0 for j in range(e)]
            cases.append((np.cumsum(counts).tolist(), sum(counts) + 7))
        # A single hot expert, with empty experts both before and after it.
        counts = [0] * e
        counts[e // 2] = 65
        cases.append((np.cumsum(counts).tolist(), 65))
        for ends, capacity in cases:
            source = (rng.standard_normal((capacity, k)) / 8).astype(np.float16)
            x = torch.from_numpy(source).npu()
            gl = torch.tensor(ends, dtype=torch.int64, device="npu:0")
            metadata = gl.new_empty(4 * (e + 1))
            metadata.copy_(metadata_values(ends))
            storage = torch.full(
                (capacity * n + 512,), 123, dtype=torch.float16, device="npu:0"
            )
            out = storage[256:-256].view(capacity, n)
            compute(x, p, s, gl, out, metadata)
            result = check(out, source, weights, ends)
            assert bool((storage[:256] == 123).all()) and bool(
                (storage[-256:] == 123).all()
            )
            np.testing.assert_array_equal(x.cpu(), source)
            records.append({"ends": ends, "capacity": capacity, **result})

        # Capture on a non-default stream; preserve every tensor/storage address.
        stream = torch.npu.Stream()
        capacity = 1537 if policy["BM"] >= 128 else 193
        with torch.npu.stream(stream):
            x = torch.empty((capacity, k), dtype=torch.float16, device="npu:0")
            gl = torch.zeros(e, dtype=torch.int64, device="npu:0")
            metadata = gl.new_empty(4 * (e + 1))
            metadata.copy_(metadata_values([0] * e))
            storage = torch.full(
                (capacity * n + 512,), 123, dtype=torch.float16, device="npu:0"
            )
            out = storage[256:-256].view(capacity, n)
            x.zero_()
            compute(x, p, s, gl, out, metadata)
            stream.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                compute(x, p, s, gl, out, metadata)
            addresses = [t.data_ptr() for t in (x, p, s, gl, out)]
            for number in range(4):
                # Both rank payload and S/2 change, as do A and routing boundaries.
                c, ex = fixture(e, n, k, seed=53 + number)
                ph, sh = pack_experts(
                    zip(c, ex), n=n, k=k, count=e, panel_k=pk, storage_n=op.n
                )
                weights = [weight(a, b, k) for a, b in zip(c, ex)]
                p.copy_(torch.from_numpy(ph))
                s.copy_(torch.from_numpy(sh))
                source = (rng.standard_normal((capacity, k)) / 8).astype(np.float16)
                x.copy_(torch.from_numpy(source))
                counts = [0] * e
                counts[number % e] = 0 if number == 3 else (6, 129, capacity)[number]
                ends = np.cumsum(counts).tolist()
                gl.copy_(torch.tensor(ends, dtype=torch.int64))
                metadata.copy_(metadata_values(ends))
                out.fill_(123)
                graph.replay()
                stream.synchronize()
                result = check(out, source, weights, ends)
                assert [t.data_ptr() for t in (x, p, s, gl, out)] == addresses
                assert bool((storage[:256] == 123).all()) and bool(
                    (storage[-256:] == 123).all()
                )
                np.testing.assert_array_equal(p.cpu(), ph)
                np.testing.assert_array_equal(s.cpu(), sh)
                np.testing.assert_array_equal(gl.cpu(), ends)
                records.append(
                    {"graph": number, "capacity": capacity, "ends": ends, **result}
                )
        torch.npu.synchronize()
    record = {
        "status": "passed",
        "health": health,
        "policy": policy,
        "cases": records,
        "checkpoint": str(args.model) if args.model else None,
        "projection": args.projection,
        "graph_weights": "synthetic updates",
    }
    (output / "device.json").write_text(json.dumps(record, indent=2) + "\n")
    print(
        json.dumps({"status": "passed", "cases": len(records), "output": str(output)})
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical", type=int, required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--metadata", action="store_true")
    parser.add_argument("--experts", type=int, default=3)
    parser.add_argument("--k", type=int, default=256)
    parser.add_argument("--n", type=int, default=256)
    parser.add_argument("--policy", choices=("small", "large"), default="small")
    parser.add_argument("--logical-k", type=int)
    parser.add_argument("--logical-n", type=int)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--projection", choices=("gate_up", "down"), default="gate_up")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
