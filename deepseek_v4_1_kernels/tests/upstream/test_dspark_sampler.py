"""Unmodified installed sgl-kernel-npu chain sampler: independent fixed coins.

Six requests, six verify rows, real vocab129280. Exercises every accepted
prefix length0..5, rejected-distribution correction, all-accepted final target
sampling, permuted retrieve indices, output canaries and Graph input updates.
This is deterministic operator qualification, not a statistical-quality test.
Run the first NPU invocation under an external 300-second process timeout,
because the installed official sampler uses Triton JIT compilation.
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

from deepseek_v4_1_kernels.paths import ROOT

B, T, V = 6, 6, 129280


def fixture(generation):
    target = torch.zeros(B, T, V)
    draft = torch.zeros(B, T - 1, V)
    candidates = torch.empty(B, T, dtype=torch.int64)
    retrieve = torch.arange(B * T, dtype=torch.int64).roll(7 + generation).reshape(B, T)
    keep = [(b + generation) % T for b in range(B)]
    for b in range(B):
        a, z, other = 2047 + b * 2051, V - 1 - b, 341 + b
        candidates[b, 0] = 17 + b
        for row in range(T - 1):
            token = (1000 + b * 31 + row * 2003 + generation * 11) % V
            assert token not in (a, z, other)
            candidates[b, row + 1] = token
            draft[b, row, token] = 0.5
            draft[b, row, other] = 0.5
            if row == keep[b]:
                target[b, row, token] = 0.125
                target[b, row, a] = 0.375
                target[b, row, z] = 0.5
            else:
                target[b, row, token] = 0.75
                target[b, row, a] = 0.125
                target[b, row, z] = 0.125
        target[b, T - 1, a] = 0.375
        target[b, T - 1, z] = 0.625
    return {
        "candidates": candidates,
        "retrieve": retrieve,
        "target": target,
        "draft": draft,
        "uniform": torch.full((B, T), 0.5),
        "final": torch.tensor([0.02, 0.2, 0.43, 0.61, 0.79, 0.97]).roll(generation),
    }, keep


def oracle(x):
    predicts = torch.full((B * T,), -1, dtype=torch.int32)
    indices = torch.full((B, T), -1, dtype=torch.int32)
    counts = torch.zeros(B, dtype=torch.int32)
    for b in range(B):
        accepted = 0
        indices[b, 0] = x["retrieve"][b, 0].int()
        for row in range(T - 1):
            token = int(x["candidates"][b, row + 1])
            if float(x["uniform"][b, row]) * float(x["draft"][b, row, token]) >= float(
                x["target"][b, row, token]
            ):
                break
            predicts[int(x["retrieve"][b, accepted])] = token
            accepted += 1
            indices[b, accepted] = x["retrieve"][b, accepted].int()
        counts[b] = accepted
        probability = x["target"][b, accepted].double()
        if accepted != T - 1:
            probability = (probability - x["draft"][b, accepted].double()).clamp_min(0)
        point = float(x["final"][b]) * float(probability.sum())
        cdf = probability.cumsum(0)
        selected = torch.nonzero(cdf > point).flatten()
        assert selected.numel(), "positive residual mass and coin strictly below one"
        predicts[int(x["retrieve"][b, accepted])] = int(selected[0])
    return predicts, indices, counts


def guarded(shape):
    count = 1
    for axis in shape:
        count *= axis
    storage = torch.full((count + 64,), -745, dtype=torch.int32, device="npu")
    output = storage[32 : 32 + count].view(shape)
    return output, storage


def check(outputs, storage, x, expected_keep, label, records):
    expected = oracle(x)
    assert expected[2].tolist() == expected_keep
    for actual, reference, guard in zip(outputs, expected, storage):
        assert torch.equal(actual.cpu(), reference), label + "/sampling-result"
        assert bool(
            (guard[:32].cpu() == -745).all() and (guard[-32:].cpu() == -745).all()
        ), label + "/canary"
    record = {"case": label, "status": "passed", "accepted_prefixes": expected_keep}
    records.append(record)
    print(json.dumps(record), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cpu-only", action="store_true")
    p.add_argument("--physical", type=int, default=6)
    p.add_argument(
        "--report", type=Path, default=ROOT / "runs/integration/dspark_sampler.json"
    )
    args = p.parse_args()
    torch.set_num_threads(4)
    records = []
    identity = None
    if args.cpu_only:
        for generation in range(3):
            x, keep = fixture(generation)
            assert oracle(x)[2].tolist() == keep
            assert torch.equal(x["target"].sum(-1), torch.ones(B, T))
            assert torch.equal(x["draft"].sum(-1), torch.ones(B, T - 1))
            records.append(
                {
                    "case": f"CPU/generation{generation}",
                    "status": "passed",
                    "accepted_prefixes": keep,
                }
            )
    else:
        from sgl_kernel_npu.sample import chain_speculative_sampling_triton as sample

        path = Path(inspect.getsourcefile(sample)).resolve()
        identity = {
            "source": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        assert os.environ.get("ASCEND_RT_VISIBLE_DEVICES") == str(args.physical)
        torch.npu.set_device(0)
        torch.npu.config.allow_internal_format = False
        initial, keep = fixture(0)
        device = {key: value.npu() for key, value in initial.items()}
        guards = [guarded(shape) for shape in ((B * T,), (B, T), (B,))]
        outputs = [pair[0] for pair in guards]
        storage = [pair[1] for pair in guards]
        unused = torch.empty(0, dtype=torch.int64, device="npu")

        def chain():
            for out in outputs:
                out.fill_(-1)
            sample(
                predicts=outputs[0],
                accept_index=outputs[1],
                accept_token_num=outputs[2],
                candidates=device["candidates"],
                retrive_index=device["retrieve"],
                retrive_next_token=unused,
                retrive_next_sibling=unused,
                uniform_samples=device["uniform"],
                uniform_samples_for_final_sampling=device["final"],
                target_probs=device["target"],
                draft_probs=device["draft"],
                threshold_single=1.0,
                threshold_acc=1.0,
                deterministic=True,
            )

        stream = torch.npu.Stream()
        with torch.npu.stream(stream):
            for _ in range(2):
                chain()
        stream.synchronize()
        check(outputs, storage, initial, keep, "NPU/eager", records)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            chain()
        pointers = [
            value.data_ptr() for value in (*device.values(), *outputs, *storage)
        ]
        for generation in (1, 2):
            x, keep = fixture(generation)
            for key, value in device.items():
                value.copy_(x[key])
            torch.npu.synchronize()
            graph.replay()
            torch.npu.synchronize()
            assert pointers == [
                value.data_ptr() for value in (*device.values(), *outputs, *storage)
            ]
            check(outputs, storage, x, keep, f"NPU/Graph{generation}", records)
        del graph
    report = {
        "status": "cpu-reference-passed" if args.cpu_only else "passed",
        "physical_device": None if args.cpu_only else args.physical,
        "official_sampler": identity,
        "dimensions": {"requests": B, "verify_rows": T, "vocab": V},
        "scope": "classic linear-chain sampler with fixed coins; no block-verification or scheduler integration",
        "cases": records,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"status": report["status"], "cases": len(records)}), flush=True)


if __name__ == "__main__":
    main()
