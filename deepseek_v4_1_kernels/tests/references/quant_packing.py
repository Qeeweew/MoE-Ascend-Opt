"""Independent CPU references for compressed INT4/MXFP4 native weight layouts.

Rank encoding originated in AscendFlow d594f0c format v2. These NumPy-only
references generate expected payloads; production packing uses Ascend C.
Panel geometry is supplied by the caller, independently of the kernel planner.
"""

import numpy as np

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
    panel_k,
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


def pack_int4_group32(codes, scales, *, panel_k=256, block_n=128):
    """Repack uint8 [N,K/2] signed nibbles (low K first), FP16 [N,K/32].

    Only panel-sized unpacked temporaries are used. Persistent device weights
    remain four bits. Block width must match min(BN,128) at the GEMM call.
    Scales may be zero, must be finite/nonnegative, and 8*S must fit FP16.
    """
    codes, scales = np.asarray(codes), np.asarray(scales)
    if codes.dtype != np.uint8 or codes.ndim != 2:
        raise ValueError("codes must be uint8 [N,K/2]")
    n, k = codes.shape[0], codes.shape[1] * 2
    if (
        not n
        or not k
        or block_n not in (64, 128)
        or n % block_n
        or not isinstance(panel_k, int)
        or not 32 <= panel_k <= 512
        or panel_k % 32
        or k % panel_k
    ):
        raise ValueError("complete group32 panels and block64/128 columns required")
    if (
        scales.dtype != np.float16
        or scales.shape != (n, k // 32)
        or not np.all(np.isfinite(scales) & (scales >= 0) & (scales <= 8188))
    ):
        raise ValueError("FP16 [N,K/32] scales in [0,8188] required")
    words = np.empty(k * n // 8, dtype=np.int32)
    packed_scales = np.empty(k * n // 32, dtype=np.float16)
    for panel in range(k // panel_k):
        for base in range(0, n, block_n):
            src = codes[
                base : base + block_n, panel * panel_k // 2 : (panel + 1) * panel_k // 2
            ]
            nibble = np.empty((panel_k, block_n), dtype=np.uint8)
            nibble[0::2] = (src & 15).T
            nibble[1::2] = (src >> 4).T
            packed = np.zeros((panel_k, block_n // 8), dtype=np.uint32)
            for lane in range(8):
                packed |= nibble[:, lane::8].astype(np.uint32) << (lane * 4)
            start = (panel * n + base) * (panel_k // 8)
            words[start : start + packed.size] = packed.ravel().view(np.int32)
            start_s = (panel * n + base) * (panel_k // 32)
            packed_scales[start_s : start_s + block_n * panel_k // 32] = scales[
                base : base + block_n,
                panel * panel_k // 32 : (panel + 1) * panel_k // 32,
            ].T.ravel()
    return words, packed_scales
