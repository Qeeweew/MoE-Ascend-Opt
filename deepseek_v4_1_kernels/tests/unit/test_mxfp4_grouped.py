"""Packing and TP/EP checkpoint semantics, independently of device arithmetic."""

import numpy as np
import pytest
from deepseek_v4_1_kernels.tests.references.quant_packing import pack_experts, shard_expert
from deepseek_v4_1_kernels.tests.references.mxfp4_grouped import fixture, weight


@pytest.mark.parametrize(
    "k,n", [(1280, 64), (288, 128), (960, 64)]
)
def test_unified_scale_bytes_restore_all_fp16_powers(k, n):
    codes = np.full((n, k // 2), 0x11, dtype=np.uint8)
    exponents = (104 + np.arange(n * k // 32) % 40).astype(np.uint8).reshape(n, k // 32)
    arguments = dict(n=n, k=k, count=1)
    p, reference = pack_experts([(codes, exponents)], **arguments)
    packed, scales = pack_experts([(codes, exponents)], compact_scales=True, **arguments)
    np.testing.assert_array_equal(packed, p)
    assert scales.dtype == np.uint8 and scales.nbytes * 2 == reference.nbytes
    # Decode via numerical FP16 scaling, independent of the exponent formula
    # in the startup converter. Compare every bit, including all subnormals.
    high = scales
    tagged = (high.astype(np.uint16) << 8).view(np.float16).astype(np.float64)
    restored = np.where(tagged < 0, -tagged / 1024, tagged).astype(np.float16)
    np.testing.assert_array_equal(restored.view(np.uint16), reference.view(np.uint16))
    assert np.isfinite(restored).all() and (restored > 0).all()


def unpack(words, scales, n, k):
    # Independent native NZ address formula, signed-rank LUT and FP16 scales.
    words=words.view(np.uint32).reshape(n//16,k,2)
    ranks=((words[...,None] >> (4*np.arange(8,dtype=np.uint32)))&15).reshape(n//16,k,16).astype(np.int8)
    ranks=np.where(ranks>=8,ranks-16,ranks)
    assert not np.any(ranks==-8)
    lookup=np.array([0,1,2,3,4,6,8,12],dtype=np.float16)
    factors=scales.reshape(n//16,k//32,16).repeat(32,axis=1)
    return (lookup[np.abs(ranks)]*np.where(ranks<0,-1,1)*factors).transpose(0,2,1).reshape(n,k).astype(np.float16)


@pytest.mark.parametrize(
    "n,k",
    (
        (64, 32), (128, 64), (192, 96), (192, 128),
        (576, 5120), (5120, 288),
    ),
)
def test_rank_payload_preserves_all_nibbles_and_native_layout(n, k):
    codes, scales = fixture(3, n, k)
    p, s = pack_experts(zip(codes, scales), n=n, k=k, count=3)
    assert p.shape == (3, n * k // 8)
    assert s.shape == (3, n * k // 32)
    for e in range(3):
        np.testing.assert_array_equal(
            unpack(p[e], s[e], n, k), weight(codes[e], scales[e], k)
        )


@pytest.mark.parametrize("tp", (1, 2, 4, 8))
def test_ep_selection_and_tp_gate_up_and_down_shards(tp):
    e, h, i = 3, 128, 256
    c13, s13 = fixture(e, 2 * i, h)
    c2, s2 = fixture(e, h, i, seed=27)
    for expert in (2, 0):  # EP's local order may differ from global expert IDs.
        w13, w2 = weight(c13[expert], s13[expert], h), weight(c2[expert], s2[expert], i)
        for rank in range(tp):
            a, b = shard_expert(
                c13[expert],
                s13[expert],
                c2[expert],
                s2[expert],
                tp_rank=rank,
                tp_size=tp,
            )
            width = i // tp
            p, q = pack_experts([a], n=2 * width, k=h, count=1)
            np.testing.assert_array_equal(
                unpack(p[0], q[0], 2 * width, h),
                np.concatenate(
                    (
                        w13[rank * width : (rank + 1) * width],
                        w13[i + rank * width : i + (rank + 1) * width],
                    )
                ),
            )
            p, q = pack_experts([b], n=h, k=width, count=1)
            np.testing.assert_array_equal(
                unpack(p[0], q[0], h, width),
                w2[:, rank * width : (rank + 1) * width],
            )


@pytest.mark.parametrize("exponent", (0, 103, 144, 255))
def test_inexact_scale_is_rejected_instead_of_silently_clamped(exponent):
    codes = np.zeros((64, 16), dtype=np.uint8)
    scales = np.full((64, 1), exponent, dtype=np.uint8)
    with pytest.raises(ValueError, match="FP16 S/2"):
        pack_experts([(codes, scales)], n=64, k=32, count=1)


def test_expert_count_mismatch_cannot_publish_partial_payload():
    with pytest.raises(ValueError, match="ended"):
        pack_experts([], n=64, k=32, count=2)


def test_padding_is_rejected_for_tp_shards():
    c, s = fixture(2, 576, 288)
    with pytest.raises(ValueError, match="shape differs"):
        pack_experts(zip(c, s), n=640, k=288, count=2)
