"""Real AICPU GroupList reads, AICore consumption and changing Graph replay."""

from __future__ import annotations

import argparse
import json

import numpy as np


from deepseek_v4_1_kernels.tests.references.grouped_metadata import reference


def run(args):
    from deepseek_v4_1_kernels.runtime.health import health_snapshot

    args.output.mkdir(parents=True, exist_ok=False)
    before = health_snapshot(args.physical, args.output)
    import torch
    import torch_npu  # noqa: F401
    from deepseek_v4_1_kernels.runtime.native import load_library

    torch.npu.set_device(0)
    ops = load_library()
    rng = np.random.default_rng(42)
    records = []
    for experts in (1, 3, 384, 1025):
        stream = torch.npu.Stream()
        with torch.npu.stream(stream):
            ends = torch.zeros(experts, dtype=torch.int32, device="npu:0")
            incoming = torch.zeros_like(ends)
            storage = torch.full(
                (4 * (experts + 1) + 64,), -77, dtype=torch.int32, device="npu:0"
            )
            metadata = storage[32:-32]
            consumed = torch.empty_like(metadata)
            capacity = 1_000_000

            def invoke():
                # An AICore producer and consumer surround the AICPU task.
                ends.copy_(incoming)
                ops.grouped_gemm_metadata(ends, metadata, capacity)
                consumed.copy_(metadata)

            invoke()
            stream.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                invoke()
            addresses = [v.data_ptr() for v in (ends, incoming, metadata, consumed)]
            counts = rng.integers(0, 257, experts, dtype=np.int32)
            sparse = np.zeros(experts, dtype=np.int32)
            sparse[experts // 2] = 6
            cases = [
                np.zeros(experts, dtype=np.int32),
                np.cumsum(sparse),
                np.cumsum(counts),
                np.full(experts, np.iinfo(np.int32).max, dtype=np.int32),
                np.full(experts, -1, dtype=np.int32),
            ]
            if experts > 1:
                cases.append(np.r_[6, np.zeros(experts - 1, dtype=np.int32)])
            for mode in ("eager", "graph"):
                for values in cases:
                    incoming.copy_(torch.from_numpy(values))
                    (invoke if mode == "eager" else graph.replay)()
                    stream.synchronize()
                    expected = reference(values, capacity)
                    valid = 4 * (int(expected[0]) + 1)
                    np.testing.assert_array_equal(
                        consumed.cpu()[:valid], expected[:valid]
                    )
                    assert bool((storage[:32] == -77).all())
                    assert bool((storage[-32:] == -77).all())
                    assert [
                        v.data_ptr() for v in (ends, incoming, metadata, consumed)
                    ] == addresses
                    records.append(
                        {
                            "experts": experts,
                            "mode": mode,
                            "active": int(np.count_nonzero(np.diff(np.r_[0, values]))),
                        }
                    )
    (args.output / "result.json").write_text(
        json.dumps({"health": before, "cases": records}, indent=2) + "\n"
    )
    print(f"PASS: {len(records)} AICPU eager/Graph cases", flush=True)


if __name__ == "__main__":
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args())
