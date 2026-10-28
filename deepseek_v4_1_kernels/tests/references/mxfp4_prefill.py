"""Independent E2M1/E8M0 -> BF16 expert reference; no packed-layout helpers."""

import torch


def dequantize(codes, scales):
    nibble = torch.stack((codes & 15, codes >> 4), -1).flatten(1).long()
    # Decode exponent/mantissa independently of the device's slope formula.
    exponent, mantissa = (nibble & 7) >> 1, (nibble & 1).double()
    magnitude = torch.where(
        exponent == 0,
        mantissa * 0.5,
        torch.ldexp(1.0 + mantissa * 0.5, exponent.int() - 1),
    )
    values = magnitude * torch.where(nibble < 8, 1.0, -1.0)
    return (
        (
            values.reshape(*scales.shape, 32)
            * torch.exp2(scales.double() - 127)[..., None]
        )
        .flatten(1)
        .bfloat16()
    )


def reference(x, ids, routes, experts, limit=10.0):
    x, ids, routes = x.cpu().double(), ids.cpu(), routes.cpu().float()
    output = torch.zeros_like(x, dtype=torch.float32)
    for expert, packed in enumerate(experts):
        rows, slots = torch.where(ids == expert)
        if not rows.numel():
            continue
        gate, up, down = [dequantize(*packed[j : j + 2]).double() for j in (0, 2, 4)]
        g, u = (
            (x[rows] @ gate.T).bfloat16().float(),
            (x[rows] @ up.T).bfloat16().float(),
        )
        if limit > 0:
            g, u = g.clamp(max=limit), u.clamp(-limit, limit)
        activated = (torch.nn.functional.silu(g) * u).bfloat16().double()
        y = (activated @ down.T).bfloat16().float() * routes[rows, slots, None]
        for row, value in zip(rows, y):
            output[row] += value
    return output.bfloat16()
