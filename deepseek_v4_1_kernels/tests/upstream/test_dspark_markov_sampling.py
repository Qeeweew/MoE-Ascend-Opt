"""Actual SGLang MarkovSampleStep Torch path on 910B, TP1, M6/R256/V129280.

Independent NumPy uint64 Philox uses full 64-bit products rather than SGLang's
split-half multiplication. Fixed seeds/counters, a published zero-counter
known-answer vector, FP32 uniform rounding, Gumbel-max and lowest-ID ties form
the CPU oracle. No SGLang source is modified and no custom kernel is compiled.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401
from sglang.kernels.ops.speculative.dspark.markov_sample import (
    MarkovSampleStep,
    _philox,
)

from deepseek_v4_1_kernels.paths import ROOT
from deepseek_v4_1_kernels.tests.references.dspark_weights import M, R, V, weights

DOMAIN = 0x2D2A9C317E44B1F3  # dspark_draft.py::draft_noise_key
MASK32 = np.uint64(0xFFFFFFFF)


def independent_philox(key, c0, c1, c2, c3):
    """Random123 Philox4x32-10, direct uint64 products; no upstream helper."""
    counter = [np.asarray(x, dtype=np.uint64).copy() & MASK32 for x in (c0, c1, c2, c3)]
    k0, k1 = np.uint64(key & 0xFFFFFFFF), np.uint64((key >> 32) & 0xFFFFFFFF)
    for _ in range(10):
        p0 = counter[0] * np.uint64(0xD2511F53)
        p1 = counter[2] * np.uint64(0xCD9E8D57)
        counter = [
            (p1 >> np.uint64(32)) ^ counter[1] ^ k0,
            p1 & MASK32,
            (p0 >> np.uint64(32)) ^ counter[3] ^ k1,
            p0 & MASK32,
        ]
        k0 = (k0 + np.uint64(0x9E3779B9)) & MASK32
        k1 = (k1 + np.uint64(0xBB67AE85)) & MASK32
    return np.stack(np.broadcast_arrays(*counter), -1)


def probes(step, offset):
    quads = torch.tensor([0, 1, 2, 32767, 65535, 2147483647, 4294967294, 4294967295])
    return (
        quads[None].expand(M, -1).contiguous(),
        torch.arange(M)[:, None].expand(-1, len(quads)).contiguous(),
        torch.full((M, len(quads)), step, dtype=torch.int64),
        torch.full((M, len(quads)), offset & 0xFFFFFFFF, dtype=torch.int64),
    )


def noise_words(key, step, offset, width=V):
    q = np.arange((width + 3) // 4, dtype=np.uint64)[None]
    row = np.arange(M, dtype=np.uint64)[:, None]
    bits = independent_philox(
        key, q, row, np.uint64(step), np.uint64(offset & 0xFFFFFFFF)
    )
    return bits.reshape(M, -1)[:, :width].copy()


def fixture(generation, offset, *, all_greedy=False):
    gen = torch.Generator().manual_seed(425700 + generation)
    base = torch.randn(M, V, generator=gen) * 0.04
    # Keep greedy rows away from near-ties among 129280 small random logits.
    base[torch.arange(M), (torch.arange(M) * 151 + generation * 79) % V] += 0.75
    return {
        "ids": torch.tensor([(generation * 113 + row * 103) % V for row in range(M)]),
        "base": base,
        "temperatures": torch.tensor([0.0, 0.2, 0.7, 1.1, 1.7, 0.0])
        if not all_greedy
        else torch.zeros(M),
        "offset": torch.tensor([offset], dtype=torch.int64),
    }


def select_reference(value, temperatures, bits, *, sampled=True, width=V):
    """FP32 operation boundaries; scalar index selection independent of Torch."""
    v = value.numpy().copy()
    temps = temperatures.numpy()
    uniform = (bits.astype(np.float32) + np.float32(0.5)) * np.float32(2.0**-32)
    with np.errstate(divide="ignore", invalid="ignore"):
        # FP64 transcendental oracle rounded at the FP32 operation handoffs.
        exponential = (-np.log1p(-uniform.astype(np.float64))).astype(np.float32)
        noise = np.log(exponential.astype(np.float64)).astype(np.float32)
        divisor = np.where(temps != 0, temps, np.float32(1))[:, None]
        perturbed = (v / divisor - noise).astype(np.float32)
    scores = np.where((temps != 0)[:, None], perturbed, v) if sampled else v
    scores[:, width:] = -np.inf
    winners, margins = [], []
    for row in range(M):
        nan = np.flatnonzero(np.isnan(scores[row, :width]))
        if nan.size:
            winners.append(int(nan[0]))
            margins.append(None)
            continue
        maximum = np.max(scores[row, :width])
        winners.append(int(np.flatnonzero(scores[row, :width] == maximum)[0]))
        if np.isfinite(maximum):
            top = np.partition(scores[row, :width], -2)[-2:]
            margins.append(float(top[1] - top[0]))
        else:
            margins.append(None)
    return torch.tensor(winners), margins


def reference(w, x, key, step, *, sampled=True):
    embed = torch.stack([w["embedding"][int(index)] for index in x["ids"]])
    bias = (embed.double() @ w["w2"].double().T).float()
    logits = x["base"].float() + bias
    bits = noise_words(key, step, int(x["offset"][0]))
    tokens, margins = select_reference(logits, x["temperatures"], bits, sampled=sampled)
    expected_probe = independent_philox(
        key, *(p.numpy() for p in probes(step, int(x["offset"][0])))
    )
    return {
        "embedding": embed,
        "bias": bias,
        "logits": logits,
        "tokens": tokens,
        "probe": torch.from_numpy(expected_probe.astype(np.int64)),
        "margins": margins,
        "words_sha256": hashlib.sha256(bits.astype("<u4").tobytes()).hexdigest(),
    }


def actual_chain(w, x, key, step, logits, probe, *, sampled=True):
    embed = F.embedding(x["ids"], w["embedding"])
    bias = F.linear(embed.float(), w["w2"])
    tokens = MarkovSampleStep.execute(
        base_logits=x["base"],
        bias=bias,
        temperatures=x["temperatures"],
        key=key,
        offset=x["offset"],
        step=step,
        step_dtype=torch.float32,
        vocab_start=0,
        logits_out=logits,
        has_sampled_rows=None if sampled else False,
    )
    exact_words = torch.stack(torch.broadcast_tensors(*_philox(key, *probe)), -1)
    return {
        "embedding": embed,
        "bias": bias,
        "logits": logits,
        "tokens": tokens,
        "probe": exact_words,
    }


def check(actual, expected, label, records):
    got = {name: tensor.cpu() for name, tensor in actual.items()}
    for name in ("embedding", "tokens", "probe"):
        assert torch.equal(got[name], expected[name]), (
            label,
            name,
            got[name] if name == "tokens" else int((got[name] != expected[name]).sum()),
            expected[name] if name == "tokens" else "",
        )
    for name in ("bias", "logits"):
        torch.testing.assert_close(
            got[name], expected[name], atol=3e-6, rtol=3e-5, msg=label + "/" + name
        )
    margins = [margin for margin in expected["margins"] if margin is not None]
    # The fixtures explicitly avoid unstable numerical decision boundaries.
    assert min(margins) > 1e-4, (label, expected["margins"])
    record = {
        "case": label,
        "status": "passed",
        "tokens": got["tokens"].tolist(),
        "min_winner_margin": min(margins),
        "philox_words_sha256": expected["words_sha256"],
        "bias_max_abs": float((got["bias"] - expected["bias"]).abs().max()),
        "logits_max_abs": float((got["logits"] - expected["logits"]).abs().max()),
    }
    records.append(record)
    print(json.dumps(record), flush=True)


def known_answer(records):
    expected = [0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8]
    actual = independent_philox(0, 0, 0, 0, 0).tolist()
    assert actual == expected
    records.append(
        {
            "case": "Philox4x32-10/zero-key-zero-counter/known-answer",
            "status": "passed",
            "words": [hex(x) for x in actual],
        }
    )


def edge_cases(device, records):
    """Actual official function, finite padding/ties/NaN/Inf and explicit bypass."""
    base = torch.full((M, V), -1.0, dtype=torch.float32)
    bias = torch.zeros(M, V - 3)
    base[0, 0] = base[0, 17] = 3
    base[1, 3] = base[1, 21] = torch.nan
    base[2].fill_(-torch.inf)
    base[3, 9] = base[3, 127] = torch.inf
    base[4, V - 4] = 5
    base[4, V - 3 :] = 1e20
    base[5, 33] = base[5, 41] = 7
    expected = torch.tensor([0, 3, 0, 9, V - 4, 33])
    x, b = base.to(device), bias.to(device)
    temps = torch.ones(M, device=device)
    offset = torch.tensor([-(2**40) + 7], dtype=torch.int64, device=device)
    logits = torch.empty_like(x)
    tokens = MarkovSampleStep.execute(
        base_logits=x,
        bias=b,
        temperatures=temps,
        key=DOMAIN,
        offset=offset,
        step=4,
        step_dtype=torch.float32,
        logits_out=logits,
        has_sampled_rows=False,
    )
    assert torch.equal(tokens.cpu(), expected), (
        "official tie/NaN/Inf/padding/bypass rules"
    )
    assert torch.allclose(logits.cpu(), base, equal_nan=True)
    records.append(
        {
            "case": f"{device}/ties-NaN-Inf-padding-explicit-greedy",
            "status": "passed",
            "tokens": expected.tolist(),
        }
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cpu-only", action="store_true")
    p.add_argument("--physical", type=int, default=6)
    p.add_argument(
        "--report",
        type=Path,
        default=ROOT / "runs/integration/dspark_markov_sampling.json",
    )
    args = p.parse_args()
    torch.set_num_threads(4)
    records = []
    known_answer(records)
    source = Path(inspect.getsourcefile(MarkovSampleStep)).resolve()
    identity = {
        "source": str(source),
        "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "dispatch": "MarkovSampleStep.execute; NPU is_cuda=False selects unmodified Torch path",
    }
    with torch.inference_mode():
        w = {
            name: tensor
            for name, tensor in weights().items()
            if name in ("embedding", "w2")
        }
        cases = [(42, 0, 0), (20261026, 3, 2**32 + 17), (2147483647, 4, -1)]
        if args.cpu_only:
            for generation, (seed, step, offset) in enumerate(cases):
                key = (seed ^ DOMAIN) & 0x7FFFFFFFFFFFFFFF
                x = fixture(generation, offset)
                logits = torch.empty(M, V)
                actual = actual_chain(w, x, key, step, logits, probes(step, offset))
                check(
                    actual,
                    reference(w, x, key, step),
                    f"CPU/seed{seed}/step{step}/offset{offset}",
                    records,
                )
                for replay, next_offset in enumerate((offset + 1, offset + 2**32 + 5)):
                    x = fixture(
                        generation + replay + 7, next_offset, all_greedy=replay == 1
                    )
                    actual = actual_chain(
                        w, x, key, step, logits, probes(step, next_offset)
                    )
                    check(
                        actual,
                        reference(w, x, key, step),
                        f"CPU/seed{seed}/replay-fixture{replay}",
                        records,
                    )
            edge_cases("cpu", records)
        else:
            assert os.environ.get("ASCEND_RT_VISIBLE_DEVICES") == str(args.physical)
            torch.npu.set_device(0)
            torch.npu.config.allow_internal_format = False
            dw = {name: tensor.npu() for name, tensor in w.items()}
            for generation, (seed, step, offset) in enumerate(cases):
                key = (seed ^ DOMAIN) & 0x7FFFFFFFFFFFFFFF
                initial = fixture(generation, offset)
                dx = {name: tensor.npu() for name, tensor in initial.items()}
                probe = tuple(tensor.npu() for tensor in probes(step, offset))
                logits = torch.empty(M, V, dtype=torch.float32, device="npu")
                stream = torch.npu.Stream()
                with torch.npu.stream(stream):
                    for _ in range(2):
                        actual = actual_chain(dw, dx, key, step, logits, probe)
                stream.synchronize()
                check(
                    actual,
                    reference(w, initial, key, step),
                    f"NPU/seed{seed}/eager",
                    records,
                )
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph, stream=stream):
                    actual = actual_chain(dw, dx, key, step, logits, probe)
                tensors = [*dw.values(), *dx.values(), *probe, *actual.values()]
                addresses = [tensor.data_ptr() for tensor in tensors]
                for replay, next_offset in enumerate((offset + 1, offset + 2**32 + 5)):
                    x = fixture(
                        generation + replay + 7, next_offset, all_greedy=replay == 1
                    )
                    for name, tensor in dx.items():
                        tensor.copy_(x[name])
                    for tensor, value in zip(probe, probes(step, next_offset)):
                        tensor.copy_(value)
                    torch.npu.synchronize()
                    graph.replay()
                    torch.npu.synchronize()
                    assert addresses == [tensor.data_ptr() for tensor in tensors]
                    check(
                        actual,
                        reference(w, x, key, step),
                        f"NPU/seed{seed}/Graph{replay}",
                        records,
                    )
                del graph
            edge_cases("npu:0", records)
    report = {
        "status": "cpu-reference-passed" if args.cpu_only else "passed",
        "physical_device": None if args.cpu_only else args.physical,
        "official_function": identity,
        "dimensions": {"queries": M, "markov_rank": R, "vocab": V, "tp": 1},
        "scope": "fixed-seed official Torch Markov sampling; no scheduler or model integration",
        "cases": records,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"status": report["status"], "cases": len(records)}), flush=True)


if __name__ == "__main__":
    main()
