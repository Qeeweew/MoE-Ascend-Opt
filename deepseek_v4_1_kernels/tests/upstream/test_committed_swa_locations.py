"""Unmodified official DSpark committed_swa_locations, independent INT64 oracle.

The wrapper allocates its own output. A second launch of its unchanged Triton
kernel into guarded caller storage verifies canaries without monkey-patching
the official allocator/function. First NPU execution must use timeout300 for
official Triton JIT. --cpu-only never initializes an NPU.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path

import torch
import torch_npu  # noqa: F401
import triton
from sglang.kernels.ops.speculative.dspark.commit_swa import (
    _committed_swa_locations,
    committed_swa_locations,
)

from deepseek_v4_1_kernels.paths import ROOT

CANARY = -174567891
CASES = [(0, 6, torch.int32, torch.int32), (6, 0, torch.int32, torch.int32)]
CASES += [(6, width, torch.int32, torch.int32) for width in (1, 2, 6, 7, 8)]
CASES += [
    (2, 33, torch.int32, torch.int32),
    (43, 6, torch.int32, torch.int32),
    (6, 6, torch.int64, torch.int64),
]


def fixture(batch, width, map_dtype, commit_dtype, generation):
    capacity = 31
    mapping = torch.arange(capacity, dtype=torch.int64) * 17 + generation * 5 + 3
    mapping[0] = -1
    mapping[-1] = 901 + generation
    if map_dtype == torch.int64:
        # Kernel's result ABI casts to int32, including truncation, not clamp.
        mapping[:7] = torch.tensor(
            [-(2**63), 2**63 - 1, -(2**31) - 1, 2**31, 2**32 + 7, -(2**32) + 9, -1]
        )
    mapping = mapping.roll(generation).to(map_dtype)
    choices = [0, min(1, width), width // 2, max(0, width - 1), width, width + 2, -1]
    lengths = torch.tensor(
        [choices[(row + generation) % len(choices)] for row in range(batch)],
        dtype=commit_dtype,
    )
    slots = torch.empty(batch * width, dtype=torch.int64)
    valid = [0, -1, -capacity, capacity - 1, 1, -2, 5, 6]
    for index in range(slots.numel()):
        committed = index % width < int(lengths[index // width])
        slots[index] = (
            valid[(index + generation) % len(valid)]
            if committed
            else (2**63 - 1 if index % 2 else -(2**63))
        )
    return {"cache": slots, "mapping": mapping, "lengths": lengths}, width


def oracle(x, width):
    result = []
    mapping = x["mapping"].tolist()
    for row, length in enumerate(x["lengths"].tolist()):
        for column in range(width):
            if column < length:
                location = int(x["cache"][row * width + column])
                # Python indexing defines the required one-wrap negative rule.
                value = int(mapping[location])
                result.append((value + 2**31) % 2**32 - 2**31)
            else:
                result.append(-1)
    return torch.tensor(result, dtype=torch.int32)


def check_fixture(x, width, expected):
    if width:
        for row, length in enumerate(x["lengths"].tolist()):
            rejected = expected[
                row * width + max(0, min(width, length)) : (row + 1) * width
            ]
            assert bool((rejected == -1).all())
    assert expected.numel() == x["cache"].numel()


def check(actual, guarded, allocation, expected, label, records):
    assert torch.equal(actual.cpu(), expected), label + "/official-wrapper"
    assert torch.equal(guarded.cpu(), expected), (
        label + "/official-kernel-guarded-output"
    )
    assert bool((allocation[:32].cpu() == CANARY).all()), label + "/prefix-canary"
    assert bool((allocation[-32:].cpu() == CANARY).all()), label + "/suffix-canary"
    record = {"case": label, "status": "passed", "elements": expected.numel()}
    records.append(record)
    print(json.dumps(record), flush=True)


def device_case(case, records):
    batch, width, map_dtype, commit_dtype = case
    x, _ = fixture(*case, 0)
    expected = oracle(x, width)
    d = {name: value.npu() for name, value in x.items()}
    count = x["cache"].numel()
    allocation = torch.full((count + 64,), CANARY, dtype=torch.int32, device="npu")
    guarded = allocation[32 : 32 + count]

    def chain():
        wrapper_out = committed_swa_locations(
            d["cache"], d["mapping"], d["lengths"], width
        )
        if count:
            _committed_swa_locations[(triton.cdiv(count, 256),)](
                d["cache"],
                d["mapping"],
                d["lengths"],
                guarded,
                count,
                width,
                d["mapping"].numel(),
                256,
            )
        return wrapper_out

    stream = torch.npu.Stream()
    label = f"B{batch}/W{width}/map{str(map_dtype)}/commit{str(commit_dtype)}"
    print(json.dumps({"starting": label}), flush=True)
    with torch.npu.stream(stream):
        for _ in range(2):
            actual = chain()
    stream.synchronize()
    check(actual, guarded, allocation, expected, label + "/eager", records)
    if (batch, width) not in ((43, 6), (6, 6)):
        return
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        actual = chain()
    tensors = [*d.values(), actual, guarded, allocation]
    addresses = [value.data_ptr() for value in tensors]
    for generation in (1, 2, 5):
        x, _ = fixture(*case, generation)
        expected = oracle(x, width)
        for name, value in d.items():
            value.copy_(x[name])
        torch.npu.synchronize()
        graph.replay()
        torch.npu.synchronize()
        assert addresses == [value.data_ptr() for value in tensors]
        check(
            actual,
            guarded,
            allocation,
            expected,
            label + f"/Graph{generation}",
            records,
        )
    del graph


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cpu-only", action="store_true")
    p.add_argument("--physical", type=int, default=6)
    p.add_argument(
        "--report",
        type=Path,
        default=ROOT / "runs/integration/committed_swa_locations.json",
    )
    args = p.parse_args()
    torch.set_num_threads(4)
    records = []
    source = Path(inspect.getsourcefile(committed_swa_locations)).resolve()
    if args.cpu_only:
        for case in CASES:
            batch, width, map_dtype, commit_dtype = case
            for generation in (0, 1, 2, 5):
                x, _ = fixture(*case, generation)
                expected = oracle(x, width)
                check_fixture(x, width, expected)
                records.append(
                    {
                        "case": f"CPU/B{batch}/W{width}/{map_dtype}/{commit_dtype}/generation{generation}",
                        "status": "passed",
                        "elements": expected.numel(),
                    }
                )
    else:
        assert os.environ.get("ASCEND_RT_VISIBLE_DEVICES") == str(args.physical)
        torch.npu.set_device(0)
        torch.npu.config.allow_internal_format = False
        for case in CASES:
            device_case(case, records)
    report = {
        "status": "cpu-reference-passed" if args.cpu_only else "passed",
        "physical_device": None if args.cpu_only else args.physical,
        "official_source": {
            "path": str(source),
            "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        },
        "scope": "standalone committed-prefix cache→SWA mapping; no scheduler/model wiring",
        "cases": records,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"status": report["status"], "cases": len(records)}), flush=True)


if __name__ == "__main__":
    main()
