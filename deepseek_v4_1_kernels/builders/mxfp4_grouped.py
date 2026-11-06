"""Offline build and startup-only packing of rank-INT4 local expert weights.

The local packing implementation preserves AscendFlow's v2 rank payload.
No compiler or converter is imported by the inference tensor interface.
"""

from __future__ import annotations

import argparse

import numpy as np

from deepseek_v4_1_kernels.builders.ascendflow import build_operator
from deepseek_v4_1_kernels.ops.mxfp4_grouped_gemm import native_policy

# AscendFlow d594f0c, examples/gemm/mxfp4_format.py, format v2.
# Vendored startup converter; no build/runtime dependency on compiler examples.
_RANK = np.array([0, 1, 2, 3, 4, 5, 6, 7, 0, 15, 14, 13, 12, 11, 10, 9], dtype=np.uint8)
_BYTE_RANK = _RANK[np.arange(256) & 15] | (_RANK[np.arange(256) >> 4] << 4)


def _repack_expert(
    codes,
    exponents,
    *,
    k,
    panel_k,
    block_n=128,
    compact_scales=False,
):
    """Pack complete 64/128-column N-inner blocks, independent of compute BM/M.

    Every scale must admit exact finite nonzero FP16 S/2 (E=104..143).
    K and N are stored exactly, with no padding.
    Conversion writes the final payload using only block-sized temporaries.
    """
    if type(panel_k) is not int or not 32 <= panel_k <= 512 or panel_k % 32:
        raise ValueError("panel_k must be a group32 multiple in [32,512]")
    if block_n not in (64, 128):
        raise ValueError("block_n must be 64 or 128")
    codes, exponents = np.asarray(codes), np.asarray(exponents)
    if type(k) is not int or k <= 0 or k % panel_k:
        raise ValueError("positive K divisible by panel_k required")
    if codes.dtype != np.uint8 or codes.ndim != 2 or codes.shape[1] != (k + 1) // 2:
        raise ValueError("codes must be uint8 [N,ceil(K/2)], low nibble first")
    n = codes.shape[0]
    if n <= 0 or exponents.dtype != np.uint8 or exponents.shape != (n, (k + 31) // 32):
        raise ValueError("scales must be E8M0 uint8 [N,ceil(K/32)]")
    if n % block_n:
        raise ValueError("N must be divisible by block_n")
    panels = k // panel_k
    words = np.empty((n * k // 8,), dtype="<i4")
    scales = np.empty(
        (n * k // 32,),
        dtype=np.uint8 if compact_scales else np.float16,
    )
    for base in range(0, n, block_n):
        stop, width = base + block_n, block_n
        for panel in range(panels):
            start_k, end_k = panel * panel_k, (panel + 1) * panel_k
            tmp = _BYTE_RANK[codes[base:stop, start_k // 2 : end_k // 2]]
            eg = exponents[base:stop, start_k // 32 : (end_k + 31) // 32]
            bad = (eg < 104) | (eg > 143)
            if np.any(bad):
                row, group = np.argwhere(bad)[0]
                raise ValueError(
                    f"inexact FP16 S/2 at row {base + row}, group {start_k // 32 + group}: E={int(eg[row, group])}"
                )
            s2 = np.ldexp(
                np.ones(eg.shape, dtype=np.float64), eg.astype(np.int16) - 128
            )
            converted = s2.astype(np.float16)
            if not np.array_equal(converted.astype(np.float64), s2):
                raise ValueError("scale conversion must be exact")
            if compact_scales:
                # Sign tags subnormals after an exact 2^10 boost into normal
                # FP16. Normal scales keep their original high byte.
                converted = (
                    4 * (eg.astype(np.int16) - 113) + np.where(eg < 114, 168, 0)
                ).astype(np.uint8)
            packed_n = np.empty((panel_k, width // 8), dtype="<u4")
            # Transpose pairs of packed bytes directly: every temporary still
            # holds two 4-bit ranks, with no dense nibble/weight expansion.
            packed_bytes = packed_n.view(np.uint8).reshape(panel_k, width // 2)
            packed_bytes[0::2] = ((tmp[0::2] & 15) | ((tmp[1::2] & 15) << 4)).T
            packed_bytes[1::2] = ((tmp[0::2] >> 4) | (tmp[1::2] & 0xF0)).T
            begin = (panel * n + base) * (panel_k // 8)
            words[begin : begin + packed_n.size] = packed_n.reshape(-1).view(np.int32)
            begin_s = (panel * n + base) * (panel_k // 32)
            flat = converted.T.reshape(-1)
            if compact_scales:
                flat = flat.reshape(-1, 2, 16).transpose(0, 2, 1).reshape(-1)
            scales[begin_s : begin_s + converted.size] = flat
    return words, scales


def pack_experts(
    experts,
    *,
    n,
    k,
    count,
    panel_k=None,
    block_n=None,
    compact_scales=False,
):
    """Pack an iterable of (uint8 codes[N,K/2], E8M0[N,K/32]) pairs.

    The iterable may read one expert at a time from safetensors. Only packed
    final payloads and the plain converter's bounded scratch are retained.
    Returns contiguous P[E,...] int32 and S2[E,...] FP16 numpy arrays.
    compact_scales=True stores interleaved uint8 FP16 high bytes instead;
    subnormals are sign-tagged after an exact 2^10 boost.
    """
    block_n = (128 if n % 128 == 0 else 64) if block_n is None else block_n
    panel_k = (
        native_policy(k, n, block_n=block_n)["PANEL_K"] if panel_k is None else panel_k
    )
    if (
        min(n, k, count) <= 0
        or k % 32
        or n % 64
        or not 32 <= panel_k <= 512
        or panel_k % 32
        or k % panel_k
        or block_n not in (64, 128)
        or n % block_n
    ):
        raise ValueError(
            "positive E, exact group32 K panels and 64/128-column N blocks required"
        )
    panels = k // panel_k
    words = np.empty((count, panels * n * panel_k // 8), dtype=np.int32)
    scales = np.empty(
        (count, panels * n * panel_k // 32),
        dtype=np.uint8 if compact_scales else np.float16,
    )
    seen = 0
    for index, (codes, exponents) in enumerate(experts):
        if (
            index >= count
            or np.shape(codes) != (n, k // 2)
            or np.shape(exponents) != (n, k // 32)
        ):
            raise ValueError(
                "expert count or checkpoint shape differs from local geometry"
            )
        words[index], scales[index] = _repack_expert(
            codes,
            exponents,
            k=k,
            panel_k=panel_k,
            block_n=block_n,
            compact_scales=compact_scales,
        )
        seen += 1
    if seen != count:
        raise ValueError("expert iterator ended before the local expert count")
    return words, scales


def shard_expert(w13, s13, w2, s2, *, tp_rank=0, tp_size=1):
    """Select a TP intermediate shard BEFORE repacking checkpoint bytes.

    w13=[gate,up] has [2I,H/2] bytes, w2=[H,I/2]. Scales have
    [2I,H/32] and [H,I/32] E8M0 bytes. EP selects experts in the caller.
    This is NPU TP; it is independent of the CPU offload NUMA TP setting.
    """
    w13, s13, w2, s2 = (np.asarray(x) for x in (w13, s13, w2, s2))
    if any(x.dtype != np.uint8 or x.ndim != 2 for x in (w13, s13, w2, s2)):
        raise ValueError("checkpoint codes and E8M0 scales must be uint8 matrices")
    intermediate, hidden = w2.shape[1] * 2, w2.shape[0]
    if (
        hidden % 32
        or w13.shape != (2 * intermediate, hidden // 2)
        or s13.shape != (2 * intermediate, hidden // 32)
        or s2.shape != (hidden, intermediate // 32)
    ):
        raise ValueError("inconsistent gate/up/down checkpoint shapes")
    if tp_size <= 0 or not 0 <= tp_rank < tp_size or intermediate % (32 * tp_size):
        raise ValueError("TP must split I into complete 32-element scale groups")
    width = intermediate // tp_size
    start, end = tp_rank * width, (tp_rank + 1) * width
    # Slicing the concatenated 2I axis contiguously would mix gate and up ranks.
    gate_up = np.concatenate(
        (w13[start:end], w13[intermediate + start : intermediate + end])
    )
    gate_up_scale = np.concatenate(
        (s13[start:end], s13[intermediate + start : intermediate + end])
    )
    return (
        (gate_up, gate_up_scale),
        (w2[:, start // 2 : end // 2], s2[:, start // 32 : end // 32]),
    )


def build_grouped(
    output,
    *,
    experts,
    k,
    n,
    policy="small",
    panel_k=None,
    block_n=None,
    force=False,
):
    """Build the task consumer; both routing interfaces use device tile plans."""
    if experts <= 0:
        raise ValueError("positive expert count required")
    parameters = native_policy(k, n, policy=policy, panel_k=panel_k, block_n=block_n)
    return build_operator(
        "mxfp4_grouped_gemm",
        output,
        force=force,
        E=experts,
        **parameters,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--activation-dim", type=int, help="build only FP16-in/out, FP32-compute SwiGLU"
    )
    parser.add_argument("--experts", type=int, default=48)
    parser.add_argument("--k", type=int, default=5120)
    parser.add_argument("--n", type=int, default=4608)
    parser.add_argument("--policy", choices=("small", "large"), default="small")
    parser.add_argument("--panel-k", type=int, choices=range(32, 513, 32))
    parser.add_argument("--block-n", type=int, choices=(64, 128))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.activation_dim is not None:
        if args.activation_dim <= 0 or args.activation_dim % 32:
            parser.error("activation dimension must be a positive multiple of 32")
        from ascendflow.device import ACL

        device = ACL()
        try:
            groups = device.resources.vector_cores
        finally:
            device.close()
        build_operator(
            "clipped_swiglu_packed",
            args.output,
            D=args.activation_dim,
            DTYPE="f16",
            GROUPS=groups,
            force=args.force,
        )
        return
    build_grouped(
        args.output,
        experts=args.experts,
        k=args.k,
        n=args.n,
        policy=args.policy,
        panel_k=args.panel_k,
        block_n=args.block_n,
        force=args.force,
    )


if __name__ == "__main__":
    main()
