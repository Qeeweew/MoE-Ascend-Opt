"""Compressed MXFP4 fixtures and numerical error checks for device qualification."""

import torch


def weights(count, h, inter, seed=711):
    rng = torch.Generator().manual_seed(seed)
    result = []
    for _ in range(count):
        expert = []
        for n, k in ((inter, h), (inter, h), (h, inter)):
            expert += [
                torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, generator=rng),
                torch.randint(116, 124, (n, k // 32), dtype=torch.uint8, generator=rng),
            ]
        result.append(expert)
    return result


def engine_for(experts, h, inter, tp=4):
    engine = torch.classes.nanovllm.MXFP4MoE(
        len(experts), h, inter, tp, [], 2, 10.0, True
    )
    for i, expert in enumerate(experts):
        engine.load_expert(i, *expert)
    return engine


def check(actual, expected, label):
    actual = actual.cpu().float()
    expected = expected.float()
    relative = ((actual - expected).norm() / expected.norm().clamp_min(1e-20)).item()
    maximum = (actual - expected).abs().max().item() if actual.numel() else 0.0
    peak = expected.abs().max().item() if expected.numel() else 0.0
    assert relative < 0.008 and maximum < 0.03 + 0.035 * peak, (
        label,
        relative,
        maximum,
    )
    print(
        f"PASS {label}: relative_l2={relative:.6g}, max_abs={maximum:.6g}", flush=True
    )
