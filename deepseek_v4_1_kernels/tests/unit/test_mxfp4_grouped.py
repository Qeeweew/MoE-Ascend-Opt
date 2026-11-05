"""Packing and TP/EP checkpoint semantics, independently of device arithmetic."""

import numpy as np
import pytest
from deepseek_v4_1_kernels.builders.mxfp4_grouped import pack_experts, shard_expert
from deepseek_v4_1_kernels.ops.mxfp4_grouped_gemm import mean_row_policy, native_policy
from deepseek_v4_1_kernels.tests.references.mxfp4_grouped import fixture, weight


@pytest.mark.parametrize(
    "k,n,pk,bn", [(1280, 64, 256, 64), (288, 128, 288, 128), (960, 64, 160, 64)]
)
def test_unified_scale_bytes_restore_all_fp16_powers(k, n, pk, bn):
    codes = np.full((n, k // 2), 0x11, dtype=np.uint8)
    exponents = (104 + np.arange(n * k // 32) % 40).astype(np.uint8).reshape(n, k // 32)
    arguments = dict(n=n, k=k, count=1, panel_k=pk, block_n=bn)
    p, reference = pack_experts([(codes, exponents)], **arguments)
    packed, scales = pack_experts([(codes, exponents)], compact_scales=True, **arguments)
    np.testing.assert_array_equal(packed, p)
    assert scales.dtype == np.uint8 and scales.nbytes * 2 == reference.nbytes
    # Decode via numerical FP16 scaling, independent of the exponent formula
    # in the startup converter. Compare every bit, including all subnormals.
    high = scales.reshape(-1, 16, 2).transpose(0, 2, 1).reshape(scales.shape)
    tagged = (high.astype(np.uint16) << 8).view(np.float16).astype(np.float64)
    restored = np.where(tagged < 0, -tagged / 1024, tagged).astype(np.float16)
    np.testing.assert_array_equal(restored.view(np.uint16), reference.view(np.uint16))
    assert np.isfinite(restored).all() and (restored > 0).all()


def unpack(words, scales, n, k, pk, block_n=None):
    block_n = (128 if n % 128 == 0 else 64) if block_n is None else block_n
    # Decode the public address formula and signed ranks with an independent LUT.
    decoded = np.empty((n, k), dtype=np.float16)
    rank_lut = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=np.float32)
    for panel in range((k + pk - 1) // pk):
        rows = min(pk, k - panel * pk)
        for col in range(0, n, block_n):
            width = min(block_n, n - col)
            offset, soffset = (
                (panel * n + col) * (pk // 8),
                (panel * n + col) * (pk // 32),
            )
            w = (
                words[offset : offset + pk * width // 8]
                .view(np.uint32)
                .reshape(pk, width // 8)
            )
            s = (
                scales[soffset : soffset + pk * width // 32]
                .reshape(pk // 32, width)
                .repeat(32, axis=0)
            )
            ranks = (
                ((w[:, :, None] >> (4 * np.arange(8, dtype=np.uint32))) & 15)
                .reshape(pk, width)
                .astype(np.int8)
            )
            ranks = np.where(ranks >= 8, ranks - 16, ranks)
            assert not np.any(ranks == -8)
            values = (
                rank_lut[np.abs(ranks)]
                * np.where(ranks < 0, -1, 1)
                * (s.astype(np.float32) * 2)
            )
            decoded[col : col + width, panel * pk : panel * pk + rows] = values[:rows].T
    return decoded


@pytest.mark.parametrize(
    "n,k,pk",
    (
        (64, 32, 32),
        (128, 64, 64),
        (192, 96, 96),
        (192, 128, 128),
        (576, 5120, 256),
        (576, 5120, 512),
        (5120, 288, 32),
        (5120, 288, 288),
    ),
)
def test_rank_payload_preserves_all_nibbles_and_native_layout(n, k, pk):
    codes, scales = fixture(3, n, k)
    p, s = pack_experts(zip(codes, scales), n=n, k=k, count=3, panel_k=pk)
    assert p.shape == (3, n * k // 8)
    assert s.shape == (3, n * k // 32)
    for e in range(3):
        np.testing.assert_array_equal(
            unpack(p[e], s[e], n, k, pk), weight(codes[e], scales[e], k)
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
                unpack(p[0], q[0], 2 * width, h, min(h, 256)),
                np.concatenate(
                    (
                        w13[rank * width : (rank + 1) * width],
                        w13[i + rank * width : i + (rank + 1) * width],
                    )
                ),
            )
            p, q = pack_experts([b], n=h, k=width, count=1)
            np.testing.assert_array_equal(
                unpack(p[0], q[0], h, width, min(width, 256)),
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


@pytest.mark.parametrize(
    "mean,bm",
    (
        (0, 16),
        (1, 16),
        (16, 16),
        (16.01, 16),
        (20, 16),
        (31.99, 16),
        (32, 32),
        (32.01, 32),
        (48, 32),
        (64, 64),
        (64.01, 64),
        (100, 64),
        (128, 128),
        (128.01, 128),
        (256, 256),
        (10000, 256),
    ),
)
def test_mean_expert_rows_round_down_and_tile_cap(mean, bm):
    params = mean_row_policy(288, 5120, mean, panel_k=288, block_n=128)
    assert params["BM"] == bm


@pytest.mark.parametrize("bm", (144, 160, 192))
def test_unsupported_bm_rejected(bm):
    with pytest.raises(ValueError, match="block_m"):
        native_policy(288, 5120, block_m=bm)


@pytest.mark.parametrize("tp", (1, 2, 4, 8))
def test_model_shapes_only_select_supported_bm(tp):
    for k, n in ((5120, 4608 // tp), (2304 // tp, 5120)):
        for mean in (1, 20, 48, 100, 256, 10000):
            params = mean_row_policy(k, n, mean)
            assert params["BM"] in (16, 32, 64, 128, 256)
            assert params["BM"] <= max(16, mean)
            assert 4 * params["STEP_K"] * (params["BM"] + params["BN"]) <= 524288
            assert 4 * params["BM"] * params["BN"] <= 131072


def test_tp8_up_bm256_uses_the_same_packable_panel_as_decode():
    small = mean_row_policy(5120, 576, 1)
    large = mean_row_policy(5120, 576, 512)
    assert small["PANEL_K"] == large["PANEL_K"] == 512
    assert small["STEP_K"] == 512
    assert large["STEP_K"] == 256
    assert large["BM"] == 256


@pytest.mark.parametrize("mean", (-1, float("inf"), float("nan")))
def test_invalid_mean_expert_rows_rejected(mean):
    with pytest.raises(ValueError, match="mean expert rows"):
        mean_row_policy(288, 5120, mean)
