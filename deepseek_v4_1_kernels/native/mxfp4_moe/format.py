"""Startup-only compressed NZ packing for the native 910B MXFP4 GEMM.

Format 1 stores int4 ranks in [N/BN,K/16,BN/16,16N,16K] order, where BN
is 128 when N is divisible by 128 and otherwise 64. The physical
fractal is chosen for FP16, even though each stored element occupies 4 bits.
Scales remain one exact FP16 S/2 per 32 K values, in [N/BN,K/32,BN] order.
No dense weights are retained or required by the inference interface.
"""

from __future__ import annotations

import numpy as np

RANK = np.array([0, 1, 2, 3, 4, 5, 6, 7, 0, 15, 14, 13, 12, 11, 10, 9], np.uint8)
BYTE_RANK = RANK[np.arange(256) & 15] | (RANK[np.arange(256) >> 4] << 4)


def pack_expert(codes, exponents):
    """Convert uint8 checkpoint [N,K/2] and E8M0 [N,K/32] exactly.

    Conversion uses one compressed 16-column fractal at a time. Negative zero
    becomes positive zero, matching signed-int4 rank conversion in the kernel.
    E=104..143 is the finite, nonzero, exact FP16 S/2 storage contract.
    """
    codes, exponents = np.asarray(codes), np.asarray(exponents)
    if codes.dtype != np.uint8 or codes.ndim != 2:
        raise ValueError("codes must be uint8 [N,K/2]")
    n, k = codes.shape[0], codes.shape[1] * 2
    if n <= 0 or k <= 0 or n % 64 or k % 32:
        raise ValueError("positive N multiple of 64 and K multiple of 32 required")
    if exponents.dtype != np.uint8 or exponents.shape != (n, k // 32):
        raise ValueError("E8M0 exponents must be uint8 [N,K/32]")
    if np.any((exponents < 104) | (exponents > 143)):
        raise ValueError("exact finite nonzero FP16 S/2 requires E=104..143")
    block_n = 128 if n % 128 == 0 else 64
    packed = np.empty((n // block_n, k // 16, block_n // 16, 16, 8), dtype=np.uint8)
    for col in range(0, n, 16):
        # Byte transposition preserves both nibbles. There is no nibble or
        # dequantized weight array, including during startup conversion.
        block = BYTE_RANK[codes[col : col + 16]].reshape(16, k // 16, 8)
        packed[col // block_n, :, (col % block_n) // 16] = block.transpose(1, 0, 2)
    scale = np.ldexp(
        np.ones(exponents.shape, np.float64), exponents.astype(np.int16) - 128
    )
    s2 = np.ascontiguousarray(
        scale.reshape(n // block_n, block_n, k // 32).transpose(0, 2, 1),
        dtype=np.float16,
    )
    return packed.reshape(-1).view(np.int32), s2.reshape(-1)


def pack_experts(experts, *, count, k, n):
    """Pack an iterator without retaining checkpoint or expanded weights."""
    if min(count, k, n) <= 0 or k % 32 or n % 64:
        raise ValueError("positive E, K group32 and N block64 required")
    packed = np.empty((count, k * n // 8), np.int32)
    scales = np.empty((count, k * n // 32), np.float16)
    seen = 0
    for expert, (codes, exponents) in enumerate(experts):
        if expert >= count or np.shape(codes) != (n, k // 2):
            raise ValueError("checkpoint dimensions or expert count differ")
        packed[expert], scales[expert] = pack_expert(codes, exponents)
        seen += 1
    if seen != count:
        raise ValueError("expert iterator ended early")
    return packed, scales
