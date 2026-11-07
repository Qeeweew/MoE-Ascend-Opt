"""Independent CPU references for grouped quantization and FIX precision."""

from __future__ import annotations

import torch

GROUP_SIZE = 128
FIX_SCALE = 2.0**-6


def quantize_group(x, group_size=128):
    """Absmax, FP16 stored scales, then FP32 RNE saturated to [-128,127].

    Scale is clamped to the minimum positive FP16 subnormal. Finite source
    groups must have absmax/127 <= 65504 so the requested FP16 scale is finite.
    """
    if group_size not in {128, 256} or x.ndim != 2 or x.shape[1] % group_size:
        raise ValueError("expected [rows,K] with K divisible by group128/256")
    values = x.detach().cpu().float().reshape(x.shape[0], -1, group_size)
    scale = (values.abs().amax(-1) / 127.0).clamp(min=2.0**-24).half()
    if not torch.isfinite(values).all() or not torch.isfinite(scale).all():
        raise ValueError("group scale must be finite and representable in FP16")
    quant = (values / scale.float()[..., None]).round().clamp(-128, 127).to(torch.int8)
    return quant.reshape(x.shape).contiguous(), scale.T.contiguous()


def quantize_group128(x):
    return quantize_group(x, 128)


def grouped_reference(
    a,
    w,
    a_scale,
    w_scale,
    *,
    fix_partial=False,
    fp16_coefficient=False,
    dtype=torch.bfloat16,
    group_size=128,
):
    """INT64 dot per group, optionally round the scaled FIX result.

    The reduction is independent FP64. Scales are consumed after FP16 storage.
    Weight scales already include G/2; activation scales remain raw.
    This oracle does not reproduce the kernel's Vector instruction order.
    """
    a = a.detach().cpu().to(torch.int64)
    w = w.detach().cpu().to(torch.int64)
    sa = a_scale.detach().cpu().half().double()
    sw = w_scale.detach().cpu().half().double()
    if (
        group_size not in {128, 256}
        or a.shape[1] != w.shape[1]
        or a.shape[1] % group_size
    ):
        raise ValueError("group-aligned K shapes must agree")
    compensation = group_size // 2
    if sa.shape != (a.shape[1] // group_size, a.shape[0]) or sw.shape != (
        a.shape[1] // group_size,
        w.shape[0],
    ):
        raise ValueError("group-major scale dimensions disagree")
    total = torch.zeros((a.shape[0], w.shape[0]), dtype=torch.float64)
    for g in range(a.shape[1] // group_size):
        start, stop = g * group_size, (g + 1) * group_size
        dot = a[:, start:stop] @ w[:, start:stop].T
        value = dot.double()
        if fix_partial:
            value = (value / compensation).half().double() * compensation
        coefficient = sa[g, :, None] * sw[g, None, :] / compensation
        if fp16_coefficient:
            if not fix_partial:
                raise ValueError("FP16 coefficients require FIX partial reference")
            coefficient = (
                sa[g, :, None] * sw[g, None, :]
            ).half().double() / compensation
        total.add_(value * coefficient)
    return total.to(dtype)
