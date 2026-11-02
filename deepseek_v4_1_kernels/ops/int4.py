"""Standalone INT4 group32 packing and prepared FP16 GEMM; no model patch."""

from __future__ import annotations

import numpy as np

from deepseek_v4_1_kernels.ops.mxfp4_grouped_gemm import MXFP4GroupedGemm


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


class Int4Gemm:
    """JIT once, bind before the hot loop, warm before Graph capture.

    FP16 activations/output, signed INT4 weights, FP16 group32 dequantization,
    FP32 Cube accumulation. Dynamic M includes zero and has no batch limit.
    The shared MXFP4 policy intentionally keeps the initial comparison equal.
    """

    def __init__(
        self,
        runtime=None,
        *,
        k=5120,
        n=4608,
        block_m=16,
        panel_k=None,
        block_n=None,
        weight_format="int4",
        decode_slots=None,
        micro_k=None,
    ):
        from deepseek_v4_1_kernels.ops.mxfp4_grouped_gemm import native_policy

        if weight_format not in ("int4", "mxfp4"):
            raise ValueError("weight_format must be int4 or mxfp4")
        params = native_policy(k, n, block_m=block_m, panel_k=panel_k, block_n=block_n)
        # The plain pipeline streams tiles; use the actual compute panel for packing.
        params["PANEL_K"] = params.pop("STEP_K")
        if decode_slots is not None:
            if decode_slots not in (1, 2):
                raise ValueError("decode_slots must be 1 or 2")
            params["DECODE_SLOTS"] = decode_slots
        if micro_k is not None:
            vk = params["PANEL_K"] // 2 if params["BN"] <= 128 else params["PANEL_K"]
            if type(micro_k) is not int or micro_k < 16 or vk % micro_k or micro_k % 16:
                raise ValueError("micro_k must divide the AIV panel in 16-row units")
            if micro_k != 16 and micro_k % 32:
                raise ValueError("micro_k above 16 must contain whole scale groups")
            params["MICRO_K"] = micro_k
        if weight_format == "int4":
            from deepseek_v4_1_kernels.ascendflow_ops.int4 import int4_gemm

            entry = int4_gemm
        else:
            from deepseek_v4_1_kernels.ascendflow_ops.mxfp4 import mxfp4_gemm

            entry = mxfp4_gemm
        self.params, self.k, self.n = params, k, n
        self.weight_format = weight_format
        self.kernel = entry.compile(runtime=runtime, **params)

    def bind(self, x, packed, scales, *, out):
        """Bind stable tensors without packing, conversion or launch-time allocation."""
        arguments = dict(A=x, P=packed, C=out)
        arguments["S" if self.weight_format == "int4" else "S2"] = scales
        return self.kernel.bind(**arguments)

    def __call__(self, x, packed, scales, *, out=None):
        if out is None:
            out = x.new_empty((x.shape[0], self.n))
        self.bind(x, packed, scales, out=out)()
        return out


class Int4GroupedGemm(MXFP4GroupedGemm):
    """INT4 group32 GMM with the MXFP4 routing policy and prebound Graph API.

    Stack pack_int4_group32 payloads along the expert axis. Scales contain
    actual FP16 S, not MXFP4 S/2. No weight conversion occurs at launch.
    """

    def _compile(self, params, runtime):
        from deepseek_v4_1_kernels.ascendflow_ops.int4 import int4_grouped_gemm

        return int4_grouped_gemm.compile(
            runtime=runtime, E=self.experts, IS_METADATA=self.uses_metadata, **params
        )
