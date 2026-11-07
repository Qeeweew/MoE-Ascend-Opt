"""Prepared BF16→group128/256 INT8 GEMM using the public tensor runtime."""

from __future__ import annotations

import math
from dataclasses import dataclass


def w8a8_policy(
    *,
    m,
    n,
    k,
    weight_layout="linear",
    group_size=128,
):
    """Select the qualified geometry; tuning experiments are kept out of this API."""
    if group_size not in {128, 256}:
        raise ValueError("group_size must be 128 or 256")
    if (
        min(m, n, k) <= 0
        or k % group_size
        or n % 128
        or weight_layout not in {"linear", "NZ"}
    ):
        raise ValueError(
            "positive M, group-aligned K, N multiple of 128 and linear/NZ layout required"
        )
    # Reuse a 256x256 macro tile when its whole-device wave stays occupied.
    # K only needs to be group-aligned; it does not select another algorithm.
    cube_groups = 20
    macro_tiles = (m // 256) * (n // 256)
    macro_capacity = ((macro_tiles + cube_groups - 1) // cube_groups) * cube_groups
    tiled = (
        group_size == 256
        and m % 256 == 0
        and n % 256 == 0
        and macro_tiles >= cube_groups
        and macro_tiles * 10 >= macro_capacity * 9
    )
    bm = 128 if m % 128 == 0 else min(64, max(16, ((m + 15) // 16) * 16))
    bn = 128 if bm == 128 or n % 256 else 256
    pack = 4 if bm == 128 else ((4 if bm <= 32 else 2) if bn == 256 else 8)
    # Double-buffered packed panels must fit the physical 512-KiB L1.
    panel_limit = 524288 // (2 * (bm + bn) * group_size)
    pack = min(pack, 1 << (panel_limit.bit_length() - 1))
    if bm == 128:
        # Keep short K in one pipelined loop instead of draining before a tail.
        pack = math.gcd(pack, k // group_size)
    return dict(
        M=m,
        N=n,
        K=k,
        BM=bm,
        BN=bn,
        WEIGHT_LAYOUT=weight_layout,
        PACK=pack,
        PART_SLOTS=2,
        C0_SLOTS=2,
        B0_SLOTS=min(2, 65536 // (group_size * bn)),
        GROUP_SIZE=group_size,
        BRIDGE_SLOTS=4 if tiled else 2,
        IMPLEMENTATION="tiled" if tiled else "blocked",
    )


@dataclass
class PreparedW8A8:
    """Stable-address calls; bind and warm up before NPU Graph capture."""

    input: object
    quantized_input: object
    input_scales: object
    output: object
    quantize: object
    gemm: object

    def __call__(self):
        self.quantize()
        self.gemm()
        return self.output


def w8a8_quant_rows(m, group_size=256):
    """Bound Vector padding without limiting the runtime M or batch count."""
    if m < 1 or group_size not in {128, 256}:
        raise ValueError("positive M and group128/256 required")
    return 8 if m <= 8 else 16 if m <= 16 else 8192 // group_size


class W8A8Group:
    """AF quantization and GEMM with raw A scales and W scales folded by G/2."""

    def __init__(
        self,
        *,
        runtime=None,
        group_size=128,
        weight_layout="linear",
    ):
        self.runtime = runtime
        self.group_size = group_size
        self.weight_layout = weight_layout

    def bind(self, activation, weight, weight_scales, *, out=None, scratch=None):
        """Bind BF16 input, INT8 weights, and pre-folded FP16 weight scales."""
        import torch

        batched = activation.ndim == 3
        if activation.ndim not in (2, 3):
            raise ValueError("activation must be [M,K] or [M,B,K]")
        m, k = activation.shape[0], activation.shape[-1]
        batches = activation.shape[1] if batched else 1
        if weight.ndim != 2 or weight.shape[1] != k:
            raise ValueError("weight must be [N,K] with the activation K")
        if weight.shape[0] % batches:
            raise ValueError("weight rows must divide into complete batches")
        n = weight.shape[0] // batches
        if activation.dtype != torch.bfloat16 or weight.dtype != torch.int8:
            raise ValueError("BF16 input and INT8 weight required")
        p = w8a8_policy(
            m=m,
            n=n,
            k=k,
            group_size=self.group_size,
            weight_layout=self.weight_layout,
        )
        p.pop("M")
        if weight_scales.dtype != torch.float16 or tuple(weight_scales.shape) != (
            k // self.group_size,
            batches * n,
        ):
            raise ValueError(
                f"weight scales must be folded FP16 [K/{self.group_size},B*N]"
            )
        from deepseek_v4_1_kernels.ascendflow_ops.w8a8 import (
            quantize_bf16_batched,
            quantize_bf16_group,
            w8a8_batched,
            w8a8_group,
        )

        quant_entry = quantize_bf16_batched if batched else quantize_bf16_group
        gemm_entry = w8a8_batched if batched else w8a8_group
        quant_parameters = dict(
            K=k,
            ROWS=w8a8_quant_rows(m, self.group_size),
            GROUP_SIZE=self.group_size,
        )
        if batched:
            quant_parameters["BATCHES"] = p["BATCHES"] = batches
            p.pop("IMPLEMENTATION")
            p["BRIDGE_SLOTS"] = 2
            # The same blocked pipeline handles ordinary and batched inputs.
        self.quantize = quant_entry.compile(runtime=self.runtime, **quant_parameters)
        self.gemm = gemm_entry.compile(runtime=self.quantize.runtime, **p)
        qshape = (batches, m, k) if batched else (m, k)
        sshape = (
            (batches, k // self.group_size, m) if batched else (k // self.group_size, m)
        )
        if scratch is None:
            q = torch.empty(qshape, device=activation.device, dtype=torch.int8)
            scale = torch.empty(sshape, device=activation.device, dtype=torch.float16)
        else:
            q, scale = scratch
            if tuple(q.shape) != qshape or tuple(scale.shape) != sshape:
                raise ValueError("quantization scratch shape differs")
        output_shape = (m, batches, n) if batched else (m, n)
        if out is None:
            out = torch.empty(
                output_shape, device=activation.device, dtype=torch.bfloat16
            )
        if tuple(out.shape) != output_shape or out.dtype != torch.bfloat16:
            raise ValueError("output must match the BF16 result shape")
        quant = self.quantize.bind(activation, q, scale)
        gemm = self.gemm.bind(q, weight, scale, weight_scales, out)
        return PreparedW8A8(activation, q, scale, out, quant, gemm)


def fold_weight_scales_(scales, group_size=128):
    """Fold FIX compensation into FP16 [K/G,N] weight scales once at startup.

    Activation quantization always produces raw scales. Only weight scales
    pass through this in-place conversion, before binding or Graph capture.
    """
    import torch

    if (
        group_size not in {128, 256}
        or scales.ndim != 2
        or scales.dtype != torch.float16
    ):
        raise ValueError("FP16 [K/G,N] scales and group128/256 required")
    scales.mul_(group_size // 2)
    if not torch.isfinite(scales).all().item():
        raise ValueError("folded weight scales must be finite FP16")
    return scales


def quantize_weight_group(weight, group_size=128):
    """Offline absmax quantization; preserve FP16 scale before saturated INT8 RNE.

    Quantize using the raw FP16 scale, then fold G/2 into the returned weight
    scales. Returns INT8 [N,K] and folded FP16 scales [K/group_size,N].
    This startup helper is excluded from steady-state inference timings.
    """
    import torch

    if group_size not in {128, 256} or weight.ndim != 2 or weight.shape[1] % group_size:
        raise ValueError("weight must be [N,K] with K divisible by group128/256")
    n, k = weight.shape
    values = weight.float().reshape(n, k // group_size, group_size)
    scale = (values.abs().amax(-1) / 127).clamp(min=2**-24).half()
    if (
        not torch.isfinite(values).all().item()
        or not torch.isfinite(scale).all().item()
    ):
        raise ValueError("finite weights and representable FP16 scales required")
    q = (values / scale.float()[..., None]).round().clamp(-128, 127).to(torch.int8)
    return q.reshape(n, k).contiguous(), fold_weight_scales_(
        scale.T.contiguous(), group_size
    )
