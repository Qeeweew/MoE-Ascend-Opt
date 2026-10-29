"""Offline build and startup-only packing of rank-INT4 local expert weights.

The local packing implementation preserves AscendFlow's v2 rank payload.
No compiler or converter is imported by the inference tensor interface.
"""

from __future__ import annotations

import argparse

import numpy as np

from deepseek_v4_1_kernels.builders.ascendflow import build_operator

# AscendFlow d594f0c, examples/gemm/mxfp4_format.py, format v2.
# Vendored startup converter; no build/runtime dependency on compiler examples.
BLOCK_N = 128
_RANK = np.array([0, 1, 2, 3, 4, 5, 6, 7, 0, 15, 14, 13, 12, 11, 10, 9], dtype=np.uint8)
_BYTE_RANK = _RANK[np.arange(256) & 15] | (_RANK[np.arange(256) >> 4] << 4)


def _repack_expert(codes, exponents, *, k, panel_k):
    """Pack fixed 128-column N-inner blocks, independent of compute BM/BN/M.

    Every scale must admit exact finite nonzero FP16 S/2 (E=104..143).
    The final N block uses the existing Npad, with no padding to BLOCK_N.
    Conversion writes the final payload using only block-sized temporaries.
    """
    if type(panel_k) is not int or panel_k not in {256, 512}:
        raise ValueError("panel_k must be 256 or 512")
    codes, exponents = np.asarray(codes), np.asarray(exponents)
    if type(k) is not int or k <= 0:
        raise ValueError("positive K required")
    if codes.dtype != np.uint8 or codes.ndim != 2 or codes.shape[1] != (k + 1) // 2:
        raise ValueError("codes must be uint8 [N,ceil(K/2)], low nibble first")
    n = codes.shape[0]
    if n <= 0 or exponents.dtype != np.uint8 or exponents.shape != (n, (k + 31) // 32):
        raise ValueError("scales must be E8M0 uint8 [N,ceil(K/32)]")
    npad, panels = (n + 15) // 16 * 16, (k + panel_k - 1) // panel_k
    words = np.zeros((panels * npad * panel_k // 8,), dtype="<i4")
    scales = np.ones((panels * npad * panel_k // 32,), dtype=np.float16)
    for base in range(0, n, BLOCK_N):
        stop = min(n, base + BLOCK_N)
        width = min(BLOCK_N, npad - base)
        for panel in range(panels):
            start_k, end_k = panel * panel_k, min(k, (panel + 1) * panel_k)
            byte_count = (end_k - start_k + 1) // 2
            tmp = np.zeros((width, panel_k // 2), dtype=np.uint8)
            tmp[: stop - base, :byte_count] = _BYTE_RANK[
                codes[base:stop, start_k // 2 : (end_k + 1) // 2]
            ]
            if (end_k - start_k) % 2:
                tmp[:, byte_count - 1] &= 15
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
            original = tmp.view(np.uint32)
            packed_n = np.zeros((panel_k, width // 8), dtype=np.uint32)
            for k_lane in range(8):
                ranks = (original >> (4 * k_lane)) & 15
                for n_lane in range(8):
                    packed_n[k_lane::8] |= ranks[n_lane::8].T << (4 * n_lane)
            begin = (panel * npad + base) * (panel_k // 8)
            words[begin : begin + packed_n.size] = packed_n.reshape(-1).view(np.int32)
            scale_block = np.ones((width, panel_k // 32), dtype=np.float16)
            scale_block[: stop - base, : eg.shape[1]] = converted
            begin_s = (panel * npad + base) * (panel_k // 32)
            scales[begin_s : begin_s + scale_block.size] = scale_block.T.reshape(-1)
    return words, scales


def pack_experts(experts, *, n, k, count, panel_k=256, storage_n=None):
    """Pack an iterable of (uint8 codes[N,K/2], E8M0[N,K/32]) pairs.

    The iterable may read one expert at a time from safetensors. Only packed
    final payloads and the plain converter's bounded scratch are retained.
    Returns contiguous P[E,...] int32 and S2[E,...] FP16 numpy arrays.
    """
    if min(n, k, count) <= 0 or n % 16 or k % 32 or panel_k not in (256, 512):
        raise ValueError(
            "positive E, N multiple of 16, K multiple of 32, PK256/512 required"
        )
    storage_n = n if storage_n is None else storage_n
    if storage_n < n or storage_n % 16:
        raise ValueError("storage_n must cover N with complete 16-column blocks")
    panels = (k + panel_k - 1) // panel_k
    words = np.empty((count, panels * storage_n * panel_k // 8), dtype=np.int32)
    scales = np.empty((count, panels * storage_n * panel_k // 32), dtype=np.float16)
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
        if storage_n != n:
            # Startup-only compressed padding, never a dense weight expansion.
            codes = np.pad(codes, ((0, storage_n - n), (0, 0)))
            exponents = np.pad(
                exponents, ((0, storage_n - n), (0, 0)), constant_values=127
            )
        words[index], scales[index] = _repack_expert(
            codes, exponents, k=k, panel_k=panel_k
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
    output, *, experts, k, n, policy="small", panel_k=256, metadata=False, force=False
):
    if min(experts, k, n) <= 0 or k % 32 or n % 16:
        raise ValueError("positive E, K multiple of 32 and N multiple of 16 required")
    if policy not in {"small", "large"} or panel_k != 256:
        raise ValueError(
            "grouped build requires policy small/large and storage panel 256"
        )
    large = policy == "large"
    # The packed format already stores complete K panels. Pad only activations
    # at runtime; pad N in compressed checkpoint space once during startup.
    physical_k = (k + panel_k - 1) // panel_k * panel_k
    physical_n = (n + 127) // 128 * 128
    one_panel = physical_k == panel_k
    if one_panel:
        physical_n = (n + 255) // 256 * 256
    return build_operator(
        "mxfp4_grouped_gemm_metadata" if metadata else "mxfp4_grouped_gemm",
        output,
        force=force,
        E=experts,
        K=physical_k,
        N=physical_n,
        PANEL_K=panel_k,
        BM=(128 if one_panel else 256) if large else 32,
        BN=256 if one_panel else (128 if large or physical_n % 256 else 256),
        CK=64,
        MICRO_K=128 if large and not one_panel else 64,
        DECODE_SLOTS=1,
        OUTPUT_CACHE="bypass" if large else "normal",
        SWIZZLE=8 if large else 1,
        SEARCH_STEPS=experts.bit_length(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--activation-dim", type=int, help="build only FP16-in/out, FP32-compute SwiGLU"
    )
    parser.add_argument("--activation-input-width", type=int)
    parser.add_argument("--activation-output-width", type=int)
    parser.add_argument("--experts", type=int, default=48)
    parser.add_argument("--k", type=int, default=5120)
    parser.add_argument("--n", type=int, default=4608)
    parser.add_argument("--policy", choices=("small", "large"), default="small")
    parser.add_argument("--panel-k", type=int, choices=(256,), default=256)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--metadata", action="store_true", help="consume routing metadata"
    )
    args = parser.parse_args()
    if args.activation_dim is None and (
        args.activation_input_width is not None
        or args.activation_output_width is not None
    ):
        parser.error("activation storage widths require --activation-dim")
    if args.activation_dim is not None:
        if args.activation_dim <= 0 or args.activation_dim % 32:
            parser.error("activation dimension must be a positive multiple of 32")
        input_width = (
            2 * args.activation_dim
            if args.activation_input_width is None
            else args.activation_input_width
        )
        output_width = (
            args.activation_dim
            if args.activation_output_width is None
            else args.activation_output_width
        )
        if (
            input_width < 2 * args.activation_dim
            or output_width < args.activation_dim
            or input_width % 16
            or output_width % 16
        ):
            parser.error(
                "activation storage must cover logical columns in blocks of 16"
            )
        build_operator(
            "mxfp4_swiglu",
            args.output,
            D=args.activation_dim,
            INPUT_PAD=input_width - 2 * args.activation_dim,
            OUTPUT_PAD=output_width - args.activation_dim,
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
        metadata=args.metadata,
        force=args.force,
    )


if __name__ == "__main__":
    main()
