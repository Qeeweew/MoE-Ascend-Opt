"""Smoke-test official Torch-NPU primitives used by DSpark's Torch paths.

Uses checkpoint dimensions (vocab129280, Markov rank256, hidden5120), six
queries, FP32 Markov/confidence statistics and stable-address Graph replay.
Does not import/patch SGLang and does not claim its scheduler or rejection
sampler is integrated. There are no custom kernels and no compilation.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401

from deepseek_v4_1_kernels.paths import ROOT
from deepseek_v4_1_kernels.tests.references.dspark_weights import H, M, R, V, weights


def inputs(generation, keep):
    gen = torch.Generator().manual_seed(80000 + generation)
    base = torch.randn(M, V, generator=gen) * 0.01
    predicted = torch.tensor(
        [(row * 193 + 971 * generation + 77) % V for row in range(M)]
    )
    # A unique maximum with a wide margin, without a near-one probability
    # whose long CPU FP32 reduction obscures the consumer smoke test.
    base[torch.arange(M), predicted] = 1
    candidates = torch.cat((torch.tensor([37]), predicted[:-1])).reshape(1, M)
    if keep < M - 1:
        candidates[0, keep + 1] = (predicted[keep] + 1) % V
    return {
        "ids": torch.tensor([(generation * 713 + row * 103) % V for row in range(M)]),
        "hidden": (torch.randn(M, H, generator=gen) * 0.1).bfloat16(),
        "base": base,
        "temperature": torch.linspace(0.7, 1.3, M),
        "candidates": candidates,
        "prefix": torch.tensor([127 + generation], dtype=torch.int64),
    }


def independent_reference(w, x):
    embed = torch.stack([w["embedding"][int(index)].clone() for index in x["ids"]])
    bias = (embed.double() @ w["w2"].double().T).float()
    logits = x["base"] + bias
    features = torch.cat((x["hidden"], embed), -1).float()
    raw = (
        (
            (features.double() @ w["confidence_weight"].double().T)
            + w["confidence_bias"].double()
        )
        .float()
        .squeeze(-1)
    )
    confidence = torch.sigmoid(raw / w["sts"])
    scaled = logits / x["temperature"][:, None]
    probabilities = scaled.double().softmax(-1).float()
    predicts = logits.argmax(-1).reshape(1, M)
    count = 0
    for row in range(M - 1):
        if int(x["candidates"][0, row + 1]) != int(predicts[0, row]):
            break
        count += 1
    correct = torch.tensor([count], dtype=torch.int32)
    bonus = predicts[0, count].reshape(1)
    commit = correct + 1  # includes current verify token; bonus forward is later
    return {
        "embedding": embed,
        "bias": bias,
        "logits": logits,
        "raw": raw,
        "confidence": confidence,
        "probabilities": probabilities,
        "predicts": predicts,
        "correct": correct,
        "bonus": bonus,
        "commit": commit,
        "new_length": x["prefix"] + commit.long(),
    }


def official_chain(w, x):
    embed = F.embedding(x["ids"], w["embedding"])
    bias = F.linear(embed.float(), w["w2"])
    logits = x["base"] + bias
    features = torch.cat((x["hidden"], embed.to(x["hidden"].dtype)), -1).float()
    raw = F.linear(features, w["confidence_weight"], w["confidence_bias"]).squeeze(-1)
    confidence = torch.sigmoid(raw.float() / w["sts"])
    probabilities = torch.softmax(logits / x["temperature"][:, None], -1)
    predicts = logits.argmax(-1).reshape(1, M)
    matches = x["candidates"][:, 1:] == predicts[:, :-1]
    correct = matches.int().cumprod(1).sum(1).int()
    bonus = predicts.gather(1, correct.long()[:, None]).squeeze(1).long()
    commit = correct + 1
    return {
        "embedding": embed,
        "bias": bias,
        "logits": logits,
        "raw": raw,
        "confidence": confidence,
        "probabilities": probabilities,
        "predicts": predicts,
        "correct": correct,
        "bonus": bonus,
        "commit": commit,
        "new_length": x["prefix"] + commit.long(),
    }


def check(actual, expected, label, records):
    errors = {}
    for name, reference in expected.items():
        value = actual[name].cpu()
        if name in (
            "embedding",
            "predicts",
            "correct",
            "bonus",
            "commit",
            "new_length",
        ):
            assert torch.equal(value, reference), label + "/" + name
        else:
            torch.testing.assert_close(
                value,
                reference,
                atol=1e-9 if name == "probabilities" else 3e-6,
                rtol=2e-4 if name == "probabilities" else 3e-5,
                msg=label + "/" + name,
            )
            errors[name] = float((value - reference).abs().max())
    record = {
        "case": label,
        "status": "passed",
        "max_abs": errors,
        "accepted_draft_tokens": int(expected["correct"][0]),
    }
    records.append(record)
    print(json.dumps(record), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cpu-only", action="store_true")
    p.add_argument("--physical", type=int, default=6)
    p.add_argument(
        "--report",
        type=Path,
        default=ROOT / "runs/integration/dspark_torch_primitives.json",
    )
    args = p.parse_args()
    torch.set_num_threads(4)
    with torch.inference_mode():
        w = weights()
        records = []
        if args.cpu_only:
            for generation, keep in enumerate((0, 2, 5)):
                x = inputs(generation, keep)
                check(
                    official_chain(w, x),
                    independent_reference(w, x),
                    f"CPU/accept{keep}",
                    records,
                )
        else:
            assert os.environ.get("ASCEND_RT_VISIBLE_DEVICES") == str(args.physical)
            torch.npu.set_device(0)
            torch.npu.config.allow_internal_format = False
            dw = {key: value.npu() for key, value in w.items()}
            initial = inputs(0, 0)
            dx = {key: value.npu() for key, value in initial.items()}
            stream = torch.npu.Stream()
            with torch.npu.stream(stream):
                for _ in range(2):
                    actual = official_chain(dw, dx)
            stream.synchronize()
            check(actual, independent_reference(w, initial), "NPU/eager", records)
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                actual = official_chain(dw, dx)
            pointers = [
                value.data_ptr()
                for value in (*dw.values(), *dx.values(), *actual.values())
            ]
            for generation, keep in enumerate((0, 2, 5), start=1):
                x = inputs(generation, keep)
                for key, value in dx.items():
                    value.copy_(x[key])
                torch.npu.synchronize()
                graph.replay()
                torch.npu.synchronize()
                assert pointers == [
                    value.data_ptr()
                    for value in (*dw.values(), *dx.values(), *actual.values())
                ]
                check(
                    actual,
                    independent_reference(w, x),
                    f"NPU/Graph/accept{keep}",
                    records,
                )
            del graph
    record = {
        "status": "cpu-reference-passed" if args.cpu_only else "passed",
        "physical_device": None if args.cpu_only else args.physical,
        "dimensions": {"queries": M, "vocab": V, "markov_rank": R, "hidden": H},
        "scope": "official Torch primitives; no SGLang dispatch/sampler/scheduler integration",
        "cases": records,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
